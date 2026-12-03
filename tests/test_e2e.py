"""The local loop end to end: apply a Mixpeek manifest, decompose video into layers, search across them, classify,
cluster, export the manifest, apply the export to a fresh namespace and get the same answers, over HTTP too."""

import json

import pyarrow.parquet as pq
import yaml

import minipeek
import minipeek.layer1
from conftest import EXAMPLES


def seeded(videos):
    text = (EXAMPLES / "ads.manifest.yaml").read_text()
    m = yaml.safe_load(text)
    m["seed"] = [{"bucket": "ads", "objects": [
        {"blobs": {"video": str(videos[0])}, "asset_id": "A", "title": "Fifty percent off your first box"},
        {"blobs": {"video": str(videos[1])}, "asset_id": "B", "title": "How my dog got her energy back, her story"}]}]
    return yaml.safe_dump(m, sort_keys=False)


def test_apply_decomposes_every_layer(home, videos):
    svc = minipeek.local()
    r = svc.apply_manifest(seeded(videos))
    assert r["success"], r["errors"]
    (b,) = r["seed_batches"]
    assert b["status"] == "COMPLETED", b
    assert b["documents_written"] == {"ad_whole": 2, "ad_segments": 8, "ad_scenes": 5, "ad_titles": 2}
    ns = svc.ns("ads-demo")
    segs = sorted((d["asset_id"], d["start_time"], d["end_time"]) for d in ns.rows("collections", "ad_segments"))
    assert segs[:3] == [("A", 0.0, 2.0), ("A", 2.0, 4.0), ("A", 4.0, 6.0)]
    scenes = sorted((d["asset_id"], round(d["start_time"])) for d in ns.rows("collections", "ad_scenes"))
    assert scenes == [("A", 0), ("A", 3), ("B", 0), ("B", 3), ("B", 6)]
    whole = {d["asset_id"]: d for d in ns.rows("collections", "ad_whole")}
    for d in ns.rows("collections", "ad_segments"):  # lineage: every segment's root is its ad's object
        assert d["root_object_id"] == whole[d["asset_id"]]["root_object_id"]
        assert d["_internal"]["embedder"] == "hash"
    tones = {d["asset_id"]: d["tone"]["label"] for d in ns.rows("collections", "ad_titles")}
    assert tones == {"A": "offer", "B": "story"}


def test_retrievers_answer_across_layers(home, videos):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    r = svc.execute(ns, "segment_to_ad", {"inputs": {"query": "a red screen"}})
    assert {d["asset_id"] for d in r["documents"]} == {"A", "B"}
    assert all(d["collection_id"] == ns.get("collections", "ad_whole")["collection_id"] for d in r["documents"])
    assert r["documents"][0]["_evidence"][0]["relation"] == "lineage"
    assert set(r["stage_statistics"]["stages"]) == {"find_segments", "to_the_ad"}
    r = svc.execute(ns, "titles", {"inputs": {"query": "percent off"}})
    assert r["documents"][0]["asset_id"] == "A"
    r = svc.execute(ns, "scenes_after", {"inputs": {"after": 3}})
    assert [round(d["start_time"]) for d in r["documents"]] == [3, 3, 6]


def test_cluster_groups_and_enriches(home, videos):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    run = svc.execute_cluster(ns, "segment_looks")
    assert sum(g["num_members"] for g in run["groups"]) == 8
    assert all("cluster_segment_looks" in d for d in ns.rows("collections", "ad_segments"))


def test_export_round_trips_into_a_new_namespace(home, videos):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    text = svc.export_manifest(svc.ns("ads-demo"))
    m = yaml.safe_load(text)
    assert m["namespaces"][0]["name"] == "${{ params.namespace }}"
    assert {c["name"] for c in m["collections"]} == {"ad_whole", "ad_segments", "ad_scenes", "ad_titles"}
    assert m["collections"][3]["taxonomy_applications"] == [{"taxonomy": "ad_tone", "execution_mode": "materialize"}]
    assert "local-file blobs were left out" in text  # the test videos are files, not URLs
    m2 = yaml.safe_load(seeded(videos))
    m2["parameters"][0]["default"] = "ads-copy"
    exported = yaml.safe_load(text)
    exported["seed"] = m2["seed"]
    exported["parameters"][0]["default"] = "ads-copy"
    r = svc.apply_manifest(yaml.safe_dump(exported, sort_keys=False))
    assert r["success"], r["errors"]
    a = svc.execute(svc.ns("ads-demo"), "titles", {"inputs": {"query": "her story"}})["documents"]
    b = svc.execute(svc.ns("ads-copy"), "titles", {"inputs": {"query": "her story"}})["documents"]
    assert [d["asset_id"] for d in a] == [d["asset_id"] for d in b]
    assert [round(d["score"], 6) for d in a] == [round(d["score"], 6) for d in b]


def test_dry_run_and_create_missing_change_nothing(home, videos):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    r = svc.apply_manifest(seeded(videos).split("\nseed:")[0], dry_run=True)
    assert r["would_create_count"] == 0 and r["dry_run"]
    r = svc.apply_manifest(seeded(videos).split("\nseed:")[0], mode="create_missing")
    assert r["created_count"] == 0
    assert all(x["status"] in ("exists", "updated") for x in r["resources"])


def test_files_are_the_mvs_sql_row_contract(home, videos):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    t = pq.read_table(ns.dir / ".minipeek" / "collections" / "ad_segments.parquet")
    cols = t.column_names
    assert cols[:2] == ["document_id", "collection_id"]
    assert cols[-4:] == ["metadata", "_internal", "_vectors", "_extra"]
    assert "start_time" in cols and "asset_id" in cols
    assert t.schema.field("_vectors").type.field(0).name == "vertex_multimodal_embedding"
    from minipeek.sql import query

    rows = query(ns, "select asset_id, count(*) n from ad_segments group by 1 order by 1").fetchall()
    assert rows == [("A", 3), ("B", 5)]
    rows = query(ns, "select _internal.lineage.root_object_id is not null from ad_scenes limit 1").fetchall()
    assert rows == [(True,)]


def test_http_api_matches_mixpeek_paths(home, videos):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    c = TestClient(create_app(Store()))
    H = {"Authorization": "Bearer local", "X-Namespace": "ads-demo"}
    r = c.post("/v1/manifest/apply", files={"manifest_file": ("m.yaml", seeded(videos))})
    assert r.status_code == 200 and r.json()["success"], r.text
    r = c.post("/v1/retrievers/titles/execute", json={"inputs": {"query": "percent off"}}, headers=H)
    assert r.status_code == 200 and r.json()["documents"][0]["asset_id"] == "A"
    r = c.post("/v1/collections/ad_segments/documents/list", json={"limit": 2, "filters": {"AND": [
        {"field": "asset_id", "operator": "eq", "value": "B"}]}}, headers=H)
    assert r.json()["pagination"]["total"] == 5 and len(r.json()["results"]) == 2
    # the manual path: bucket, object, batch, submit
    c.post("/v1/namespaces", json={"namespace_name": "manual"})
    H2 = {"X-Namespace": "manual"}
    assert c.post("/v1/buckets", json={"bucket_name": "notes", "bucket_schema": {"properties": {"body": {"type": "text"}}}}, headers=H2).status_code == 200
    col = c.post("/v1/collections", json={"collection_name": "notes_text", "source": {"type": "bucket", "bucket_ids": ["notes"]},
                                         "feature_extractor": {"feature_extractor_name": "text_extractor", "version": "v1",
                                                               "input_mappings": {"text": "body"}}}, headers=H2).json()
    assert col["feature_uris"] == ["mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"]
    o = c.post("/v1/buckets/notes/objects", json={"blobs": [{"property": "body", "type": "text", "data": "hello there"}]}, headers=H2).json()
    b = c.post("/v1/buckets/notes/batches", json={"object_ids": [o["object_id"]]}, headers=H2).json()
    s = c.post(f"/v1/buckets/notes/batches/{b['batch_id']}/submit", headers=H2).json()
    assert s["status"] == "COMPLETED"
    assert c.get("/v1/collections/notes_text", headers=H2).json()["document_count"] == 1
    # errors name what's wrong, never an empty 200
    r = c.post("/v1/retrievers", json={"retriever_name": "x", "collection_identifiers": ["notes_text"],
                                      "stages": [{"stage_name": "s", "stage_id": "no_such_stage"}]}, headers=H2)
    assert r.status_code == 422 and "no_such_stage" in r.text
    assert c.post("/v1/retrievers/missing/execute", json={}, headers=H2).status_code == 404
    assert c.post("/v1/collections", json={"collection_name": "y", "source": {"type": "bucket", "bucket_ids": ["notes"]},
                                          "feature_extractor": {"feature_extractor_name": "made_up"}}, headers=H2).status_code == 422
    exp = c.get("/v1/manifest/export", headers=H2)
    assert exp.status_code == 200 and "notes_text" in exp.text


def test_skipped_sections_are_reported(home, videos):
    svc = minipeek.local()
    m = yaml.safe_load(seeded(videos))
    m["alerts"] = [{"name": "a1", "namespace": "ads-demo"}]
    r = svc.apply_manifest(yaml.safe_dump(m))
    sk = [x for x in r["resources"] if x["status"] == "skipped"]
    assert sk and "alerts" in sk[0]["error"]


def test_python_plugin_is_an_extractor(home, videos, tmp_path, monkeypatch):
    plug = tmp_path / "plugins"
    plug.mkdir()
    (plug / "lengths.py").write_text(
        "from minipeek import extractor\n"
        "@extractor('title_stats', 'v1', vectors={'len_vec': 2})\n"
        "def run(row, params, ctx):\n"
        "    t = row.get('title') or ''\n"
        "    return [{'words': len(t.split()), '_vectors': {'len_vec': [float(len(t)), float(len(t.split()))]}}]\n")
    (plug / "minilm.yaml").write_text(
        "name: title_minilm\nversion: v1\nextends: text_extractor/v1\ninput: {field: title}\n"
        "output: {vector_index: {model: all_minilm_l6_v2_v1}}\n")
    from minipeek import plugins

    assert set(plugins.load(plug)) >= {"title_stats@v1", "title_minilm@v1"}
    m = yaml.safe_load(seeded(videos))
    m["collections"].append({"name": "title_stats", "namespace": "ads-demo", "source": {"type": "bucket", "bucket": "ads"},
                             "feature_extractor": {"feature_extractor_name": "title_stats", "version": "v1",
                                                   "field_passthrough": [{"source_path": "asset_id"}]}})
    m["collections"].append({"name": "title_minilm", "namespace": "ads-demo", "source": {"type": "bucket", "bucket": "ads"},
                             "feature_extractor": {"feature_extractor_name": "title_minilm", "version": "v1"}})
    svc = minipeek.local()
    r = svc.apply_manifest(yaml.safe_dump(m))
    assert r["success"], r["errors"]
    ns = svc.ns("ads-demo")
    words = {d["asset_id"]: d["words"] for d in ns.rows("collections", "title_stats")}
    assert words == {"A": 6, "B": 9}
    assert ns.get("collections", "title_minilm")["vector_indexes"][0]["feature_uri"] == "mixpeek://title_minilm@v1/all_minilm_l6_v2_v1"
    assert all(d.get("_vectors", {}).get("all_minilm_l6_v2_v1") for d in ns.rows("collections", "title_minilm"))


def test_unknown_filter_operator_is_refused():
    from minipeek.filters import FilterError, matches
    import pytest

    with pytest.raises(FilterError):
        matches({"a": 1}, {"AND": [{"field": "a", "operator": "almost", "value": 1}]})
    assert matches({"text": [{"role": "header"}, {"role": "cta"}]}, {"field": "text.role", "operator": "eq", "value": "cta"})


def test_mcp_server_lists_and_calls_tools(home, videos):
    import io

    from minipeek.mcp import serve
    from minipeek.store import Store

    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "apply_manifest", "arguments": {"manifest": seeded(videos)}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "execute_retriever", "arguments": {
                "namespace": "ads-demo", "retriever": "titles", "inputs": {"query": "percent off"}}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "execute_retriever", "arguments": {
                "namespace": "ads-demo", "retriever": "nope"}}}]
    out = io.StringIO()
    serve(Store(), io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), out)
    replies = {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}
    assert set(replies) == {1, 2, 3, 4, 5}
    assert replies[1]["result"]["serverInfo"]["name"] == "minipeek"
    assert "execute_retriever" in {t["name"] for t in replies[2]["result"]["tools"]}
    assert json.loads(replies[4]["result"]["content"][0]["text"])["documents"][0]["asset_id"] == "A"
    assert replies[5]["result"]["isError"] and "404" in replies[5]["result"]["content"][0]["text"]


def test_openapi_spec_lists_the_mixpeek_paths(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    spec = TestClient(create_app(Store())).get("/openapi.json").json()
    for p in ("/v1/manifest/apply", "/v1/retrievers/{r}/execute", "/v1/collections/{c}/documents/list", "/v1/buckets/{b}/batches/{bid}/submit"):
        assert p in spec["paths"], p


def test_eval_and_tune_find_a_better_retriever(home, videos):
    from minipeek.evaluate import evaluate, heldout_ids, tune

    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    qs = [{"query_id": f"q{i}", "query_input": {"query": q}, "relevant_documents": rel, "family": fam}
          for i, (q, rel, fam) in enumerate([("percent off your box", ["A"], "offer"), ("fifty percent off", ["A"], "offer"),
                                             ("first box deal", ["A"], "offer"), ("her story", ["B"], "story"),
                                             ("my dog got her energy back", ["B"], "story"), ("energy back story", ["B"], "story")])]
    ds = {"dataset_name": "titles-v1", "relevance_field": "asset_id", "queries": qs}
    assert len(heldout_ids("titles-v1", [q["query_id"] for q in qs])) == 2
    base = evaluate(svc, ns, "titles", ds, k=10)
    assert base["overall"]["recall"] == 1.0 and base["overall"]["precision"] == 0.5  # both ads come back every time
    r = tune(svc, ns, "titles", ds, k=10, log=lambda *_: None)
    assert r["tuning"]["f2"] > base["overall"]["f2"]
    assert r["accepted"] and r["heldout"]["picked"]["f2"] >= r["heldout"]["baseline"]["f2"]
    assert all(s["stage_id"] in ("feature_search", "limit", "score_threshold", "group_by", "traverse_edge") for s in r["body"]["stages"])
    svc.create_retriever(ns, {**r["body"], "retriever_name": "titles_tuned"})
    exported = yaml.safe_load(svc.export_manifest(ns))
    assert "titles_tuned" in {x["name"] for x in exported["retrievers"]}


def test_a_misspelled_section_and_a_missing_stage_id_are_refused(home, videos):
    import pytest

    from minipeek.service import ApiError

    svc = minipeek.local()
    m = yaml.safe_load(seeded(videos))
    m["seeds"] = m.pop("seed")
    with pytest.raises(ApiError, match="seeds"):
        svc.apply_manifest(yaml.safe_dump(m))
    m["seed"] = m.pop("seeds")
    r = svc.apply_manifest(yaml.safe_dump(m), dry_run=True)
    assert any(x["resource_type"] == "seed" and x["status"] == "would_create" for x in r["resources"])
    svc.apply_manifest(yaml.safe_dump(m))
    with pytest.raises(ApiError, match="no stage_id"):
        svc.create_retriever(svc.ns("ads-demo"), {"retriever_name": "x", "collection_identifiers": ["ad_titles"],
                                                  "stages": [{"stage_name": "find", "parameters": {}}]})


def test_a_namespace_is_an_mvs_dataset(home, videos, tmp_path):
    import hashlib

    duckdb = pytest_importorskip("duckdb")
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    svc.execute_cluster(ns, "segment_looks")
    d = minipeek.layer1.current(ns)
    m = json.loads((d / "manifest.json").read_text())
    assert m["format"] == "mvs-dataset" and m["format_version"] == "0.1" and m["required_features"] == []
    assert m["dataset_id"] == "ads-demo" and m["producer"]["name"] == "minipeek" and m["time_unit"] == "ms"
    for rel, f in m["tables"].items():  # every file listed, with the digest of its bytes
        assert hashlib.sha256((d / rel).read_bytes()).hexdigest() == f["sha256"], rel
    assert m["dataset_digest"] == minipeek.layer1.dataset_digest(m["tables"])
    assert {"assets.parquet", "segments.parquet", "relations.parquet", "clusters.parquet", "labels.parquet",
            "collections/ad_segments.parquet"} <= set(m["tables"])
    feat = next(f for f in m["features"] if f["feature_uri"].endswith("vertex_multimodal_embedding"))
    assert feat["kind"] == "dense" and feat["dim"] == 256 and m["tables"][feat["table"]]["role"] == "features"
    con = duckdb.connect()
    n = con.sql(f"select count(*) from '{d}/segments.parquet' s join '{d}/assets.parquet' a using (asset_id)").fetchall()[0][0]
    assert n == m["tables"]["segments.parquet"]["rows"] == 17
    rel = dict(con.sql(f"select type, count(*) from '{d}/relations.parquet' group by 1").fetchall())
    assert rel["derived_from"] == 17 and rel["member_of_cluster"] == 8 and rel["labeled_by"] == 2
    assert con.sql(f"select value from '{d}/labels.parquet' order by value").fetchall() == [("offer",), ("story",)]
    assert str(pq.read_schema(d / feat["table"]).field("vector").type).startswith("fixed_size_list<element: float>")
    assert con.sql(f"select distinct media_type, uri like 'file://%' from '{d}/assets.parquet'").fetchall() == [("video", True)]
    # each checkpoint is a new version, and an earlier one is never rewritten
    first = minipeek.layer1.current(ns)
    before = {p: p.read_bytes() for p in first.rglob("*.parquet")}
    svc.execute_cluster(ns, "segment_looks")
    assert minipeek.layer1.current(ns) != first
    assert {p: p.read_bytes() for p in first.rglob("*.parquet")} == before


def pytest_importorskip(name):
    import pytest

    return pytest.importorskip(name)
