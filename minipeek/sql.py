"""SQL over a namespace's Parquet files with DuckDB: each collection is a view named after it."""

from __future__ import annotations


def connect(ns):
    try:
        import duckdb
    except ImportError:
        raise SystemExit("minipeek sql needs duckdb: pip install minipeek[sql]") from None
    con = duckdb.connect()
    for c in ns.list("collections"):
        p = ns.dir / "collections" / f"{c['collection_name']}.parquet"
        if p.exists():
            con.execute(f'create view "{c["collection_name"]}" as select * from read_parquet(\'{p}\')')
    for b in ns.list("buckets"):
        p = ns.dir / "buckets" / f"{b['bucket_name']}.parquet"
        if p.exists():
            con.execute(f'create view "bucket_{b["bucket_name"]}" as select * from read_parquet(\'{p}\')')
    return con


def query(ns, sql: str):
    return connect(ns).sql(sql)
