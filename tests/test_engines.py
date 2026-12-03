"""An MVS layer-1 dataset written by minipeek, read by engines that know nothing of minipeek: DuckDB, Polars, and
an Iceberg table registered over the same Parquet files (no rewrite)."""

import json

import pytest
import yaml

import minipeek
from conftest import EXAMPLES


@pytest.fixture()
def dataset(home, videos, tmp_path):
    m = yaml.safe_load((EXAMPLES / "ads.manifest.yaml").read_text())
    m["seed"] = [{"bucket": "ads", "objects": [{"blobs": {"video": str(videos[0])}, "asset_id": "A", "title": "Fifty percent off your first box"},
                                               {"blobs": {"video": str(videos[1])}, "asset_id": "B", "title": "How my dog got her energy back, her story"}]}]
    svc = minipeek.local()
    svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
    ns = svc.ns("ads-demo")
    svc.execute_cluster(ns, "segment_looks")
    return minipeek.layer1.export_version(ns, tmp_path / "export", svc.export_manifest(ns, seed=False))


def test_duckdb_joins_the_tables(dataset):
    duckdb = pytest.importorskip("duckdb")
    d = str(dataset)
    rows = duckdb.sql(f"""
        select json_extract_string(a.metadata, '$.asset_id') as ad, s.layer, count(*) as segments
        from '{d}/segments.parquet' s join '{d}/assets.parquet' a using (asset_id)
        where s.start_ms is not null group by 1, 2 order by 1, 2""").fetchall()
    assert rows == [("A", "ad_scenes", 2), ("A", "ad_segments", 3), ("A", "ad_whole", 1),
                    ("B", "ad_scenes", 3), ("B", "ad_segments", 5), ("B", "ad_whole", 1)]
    in_cluster = duckdb.sql(f"""select count(distinct r.src_id) from '{d}/relations.parquet' r
        join '{d}/clusters.parquet' c on r.dst_id = c.cluster_key where r.type = 'member_of_cluster'""").fetchall()[0][0]
    assert in_cluster == 8


def test_polars_reads_and_joins(dataset):
    pl = pytest.importorskip("polars")
    seg = pl.read_parquet(dataset / "segments.parquet")
    m = json.loads((dataset / "manifest.json").read_text())
    for f in m["features"]:
        feat = pl.read_parquet(dataset / f["table"])
        assert seg.join(feat, on="segment_id").height == feat.height
        assert feat["vector"].arr.len().unique().to_list() == [f["dim"]]
    docs = pl.read_parquet(dataset / "collections" / "ad_scenes.parquet")
    assert {"document_id", "collection_id", "_internal", "_vectors"} <= set(docs.columns)


def test_iceberg_table_over_the_same_files(dataset, tmp_path):
    pytest.importorskip("pyiceberg")
    import pyarrow.parquet as pq
    from pyiceberg.catalog.sql import SqlCatalog

    cat = SqlCatalog("local", uri=f"sqlite:///{tmp_path}/catalog.db", warehouse=f"file://{tmp_path}/warehouse")
    cat.create_namespace("mvs")
    counts = {}
    for name in ("assets", "segments", "relations", "labels", "clusters"):
        f = dataset / f"{name}.parquet"
        t = cat.create_table(f"mvs.{name}", schema=pq.read_schema(f))
        t.add_files([str(f)])  # registers the existing file: no copy, no rewrite
        counts[name] = t.scan().to_arrow().num_rows
    m = json.loads((dataset / "manifest.json").read_text())
    assert counts == {k: m["tables"][f"{k}.parquet"]["rows"] for k in counts}


def test_the_mvs_format_validator_accepts_it(dataset):
    mvs_format = pytest.importorskip("mvs_format")
    from mvs_format.validate import validate

    r = validate(str(dataset))
    assert r.ok, r.errors
    assert r.warnings == []
    assert r.rows["segments.parquet"] == 17
