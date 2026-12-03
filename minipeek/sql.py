"""SQL over a namespace's current MVS dataset version with DuckDB. Each collection is a view named after it (its
collections/ table), and the MVS tables are in the `mvs` schema: mvs.assets, mvs.segments, mvs.relations,
mvs.clusters, mvs.labels, and mvs.features_<name> per embedding."""

from __future__ import annotations

import json


def connect(ns):
    try:
        import duckdb
    except ImportError:
        raise SystemExit("minipeek sql needs duckdb: pip install minipeek[sql]") from None
    from .layer1 import current

    d = current(ns)
    if d is None:
        raise SystemExit(f"namespace {ns.name} has no dataset version yet: apply a manifest or run a batch")
    con = duckdb.connect()
    con.execute("create schema mvs")
    man = json.loads((d / "manifest.json").read_text())
    for rel, ent in man["tables"].items():
        p = d / rel
        if ent["role"] == "collection":
            con.execute(f'create view "{rel[len("collections/"):-len(".parquet")]}" as select * from read_parquet(\'{p}\')')
        elif ent["role"] == "features":
            con.execute(f'create view mvs."features_{rel[len("features/"):-len(".parquet")]}" as select * from read_parquet(\'{p}\')')
        else:
            con.execute(f"create view mvs.{ent['role']} as select * from read_parquet('{p}')")
    return con


def query(ns, sql: str):
    return connect(ns).sql(sql)
