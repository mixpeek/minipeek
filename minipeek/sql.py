"""SQL over a namespace with DuckDB. The documents are read from the namespace's .mvs files into memory, and each
collection becomes a table named after it, with the columns Mixpeek's SQL surface gives a collection: document_id,
collection_id, one column per top-level field, metadata, _internal and _vectors (a struct of float[] per vector
index). A bucket's objects are the table bucket_<name>. Nothing is written to disk."""

from __future__ import annotations

import json
from typing import Any


def _plain(v: Any) -> Any:
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _empty_struct(t) -> bool:
    import pyarrow as pa

    if pa.types.is_struct(t):
        return t.num_fields == 0 or any(_empty_struct(t.field(i).type) for i in range(t.num_fields))
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return _empty_struct(t.value_type)
    return False


def _table(rows: list[dict], ident: tuple[str, str]):
    import pyarrow as pa

    lead = list(ident)
    keys = lead + sorted({k for r in rows for k in r if k not in lead and k not in ("metadata", "_internal", "_vectors")})
    keys += [k for k in ("metadata", "_internal", "_vectors") if any(k in r for r in rows)]
    cols = {}
    for k in keys:
        vals = [_plain(r.get(k)) for r in rows]
        if k == "_vectors":
            names = sorted({n for v in vals if v for n in v})
            if not names:
                continue
            cols[k] = pa.array([{n: (v or {}).get(n) for n in names} for v in vals],
                               pa.struct([pa.field(n, pa.list_(pa.float32())) for n in names]))
            continue
        try:
            arr = pa.array(vals)
            if pa.types.is_null(arr.type) and k not in lead:
                continue
            if _empty_struct(arr.type):
                raise pa.ArrowInvalid("a struct with no fields")
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, OverflowError):
            arr = pa.array([json.dumps(v, default=str) if v is not None else None for v in vals], pa.string())
        cols[k] = arr
    return pa.table(cols) if rows else pa.table({c: pa.array([], pa.string()) for c in lead})


def connect(ns):
    try:
        import duckdb
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("minipeek sql needs duckdb and pyarrow: pip install minipeek[sql]") from None
    con = duckdb.connect()
    for c in ns.list("collections"):
        con.register(c["collection_name"], _table(ns.rows("collections", c["collection_id"]), ("document_id", "collection_id")))
    for b in ns.list("buckets"):
        con.register(f"bucket_{b['bucket_name']}", _table(ns.rows("buckets", b["bucket_id"]), ("object_id", "bucket_id")))
    return con


def to_parquet(ns, out_dir) -> dict[str, int]:
    """Each collection (and bucket) as a Parquet file, <out_dir>/<table>.parquet, with the same columns the SQL tables
    have (vectors as lists of floats). Returns {table: rows}."""
    from pathlib import Path

    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = {}
    for c in ns.list("collections"):
        t = _table(ns.rows("collections", c["collection_id"]), ("document_id", "collection_id"))
        pq.write_table(t, out / f"{c['collection_name']}.parquet")
        n[c["collection_name"]] = t.num_rows
    for b in ns.list("buckets"):
        t = _table(ns.rows("buckets", b["bucket_id"]), ("object_id", "bucket_id"))
        pq.write_table(t, out / f"bucket_{b['bucket_name']}.parquet")
        n[f"bucket_{b['bucket_name']}"] = t.num_rows
    return n


_open: list = []


def query(ns, sql: str):
    """The query's relation. Its connection stays open until the next query (a relation dies with its connection)."""
    _open[:] = [connect(ns)]
    return _open[0].sql(sql)
