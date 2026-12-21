"""The local loop end to end: apply a Mixpeek manifest, decompose video into layers, search across them, classify,
cluster, export the manifest, apply the export to a fresh namespace and get the same answers, over HTTP too."""

import json

import yaml

import minipeek
import minipeek.mvs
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
    (b,) = [x for x in r["seed_batches"] if not x["bucket"].endswith("-labels")]  # a taxonomy's labels seed first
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
    titles = ns.rows("collections", "ad_titles")
    # As Mixpeek stores a flat taxonomy its inline labels expand into: the label at its target field, the best
    # match's label and score under _internal._taxonomy_<id>_*
    assert {d["asset_id"]: d["tone"] for d in titles} == {"A": "offer", "B": "story"}
    for d in titles:
        it = {k.rsplit("_", 1)[-1]: v for k, v in d["_internal"].items() if k.startswith("_taxonomy_")}
        assert it["label"] == d["tone"] and isinstance(it["score"], float)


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
    # the taxonomy's inline labels export as the label collection they expand into, as Mixpeek exports them
    assert {c["name"] for c in m["collections"]} == {"ad_whole", "ad_segments", "ad_scenes", "ad_titles", "ad_library",
                                                       "ad_tone-labels"}
    assert next(c for c in m["collections"] if c["name"] == "ad_titles")["taxonomy_applications"] == [{"taxonomy": "ad_tone", "execution_mode": "materialize"}]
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


def test_sql_sees_the_collection_row_contract(home, videos):
    pytest_importorskip("duckdb")
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    from minipeek.sql import query

    cols = [c[0] for c in query(ns, "select * from ad_segments limit 1").description]
    assert cols[:2] == ["document_id", "collection_id"]
    assert cols[-2:] == ["_internal", "_vectors"]
    assert "start_time" in cols and "asset_id" in cols
    rows = query(ns, "select asset_id, count(*) n from ad_segments group by 1 order by 1").fetchall()
    assert rows == [("A", 3), ("B", 5)]
    rows = query(ns, "select _internal.lineage.root_object_id is not null from ad_scenes limit 1").fetchall()
    assert rows == [(True,)]
    assert query(ns, "select len(_vectors.vertex_multimodal_embedding) from ad_segments limit 1").fetchall() == [(256,)]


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
    r = c.post("/v1/collections/ad_segments/documents/list?include_total=true", json={"limit": 2, "filters": {"AND": [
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
    # the submit answers at once, PENDING, and the batch runs behind it, as on Mixpeek; the client polls the batch's
    # own task, a UUID distinct from the batch id, and the batch names that task
    assert s["status"] == "PENDING" and s["task_id"] != b["batch_id"] and s["additional_data"]["batch_id"] == b["batch_id"]
    import time

    for _ in range(600):
        t = c.get(f"/v1/tasks/{s['task_id']}").json()
        if t["status"] not in ("PROCESSING", "PENDING"):
            break
        time.sleep(0.05)
    assert t["status"] == "COMPLETED" and t["task_id"] == s["task_id"]
    assert c.get(f"/v1/batches/{b['batch_id']}", headers=H2).json()["task_id"] == s["task_id"]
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


def test_a_namespace_is_an_mvs_v2_namespace(home, videos, tmp_path):
    svc = minipeek.local()
    svc.apply_manifest(seeded(videos))
    ns = svc.ns("ads-demo")
    prefix = home / "store" / "mvs" / "ns" / ns.id
    assert json.loads((prefix / "exists.json").read_text())["format"] == 1
    wal = sorted((prefix / "wal").iterdir())
    assert wal and all(f.name.endswith(".wal") and len(f.name) == 24 for f in wal)
    # newest first in byte order, numbered densely from 1, each one a valid commit object
    nums = [minipeek.mvs.undesc(f.name) for f in wal]
    assert nums == sorted(nums, reverse=True) and sorted(nums) == list(range(1, len(nums) + 1))
    points = {}
    for f in reversed(wal):
        c = minipeek.mvs.decode_commit(f.read_bytes(), expect=minipeek.mvs.undesc(f.name))
        for op in c["ops"]:
            minipeek.mvs.apply(points, op)
    segs = [p for p in points.values() if (p["payload"].get("_internal") or {}).get("collection_name") == "ad_segments"]
    assert len(segs) == 8
    p = segs[0]
    assert p["vectors"]["vertex_multimodal_embedding"].dtype.str == "<f4" and len(p["vectors"]["vertex_multimodal_embedding"]) == 256
    assert p["payload"]["collection_id"] == svc.ns("ads-demo").get("collections", "ad_segments")["collection_id"]
    ads = svc.ns("ads-demo").get("buckets", "ads")["bucket_id"]
    objs = [p for p in points.values() if (p["payload"].get("_internal") or {}).get("collection_id") == f"mvs_bucket_{ads}"]
    assert len(objs) == 2  # the ads; the taxonomy's two labels sit in their own bucket
    # a write commits only what changed, and objects already written never change. A cluster run commits twice:
    # its output collection (centroids and members, as Mixpeek writes a run) and the enrichment of its source
    before = {f.name: f.read_bytes() for f in wal}
    svc.execute_cluster(ns, "segment_looks")
    after = sorted((prefix / "wal").iterdir())
    assert len(after) == len(wal) + 2
    assert {f.name: f.read_bytes() for f in after if f.name in before} == before
    last = minipeek.mvs.decode_commit(after[0].read_bytes())
    assert {op[0] for op in last["ops"]} == {"upsert"} and len(last["ops"]) == 8
    # a second process sees the writes, and the export reads back to the same documents
    from minipeek.service import Service
    from minipeek.store import Store

    other = Service(Store(home / "store"))
    assert sorted(d["document_id"] for d in other.ns("ads-demo").all_documents()) == sorted(d["document_id"] for d in ns.all_documents())
    from minipeek.mvs_import import collections_of, export, locate, read_points

    d = export(ns, svc.export_manifest(ns, seed=False), tmp_path / "out")
    plane, nid = locate(tmp_path / "out")
    assert nid == ns.id and (tmp_path / "out" / "namespace.manifest.yaml").exists()
    groups = collections_of(read_points(plane, nid))
    # a collection with no documents (the library, written only by the replay session) has no points to export
    assert {k: len(v) for k, v in groups.items()} == {c["collection_name"]: len(ns.rows("collections", c["collection_id"]))
                                                      for c in ns.list("collections")
                                                      if ns.rows("collections", c["collection_id"])}
    assert groups["ad_segments"][0]["_vectors"]["vertex_multimodal_embedding"].shape == (256,)
    # a damaged commit is refused
    bad = d / "wal" / after[0].name
    b = bytearray(bad.read_bytes()); b[100] ^= 1
    bad.write_bytes(bytes(b))
    import pytest

    with pytest.raises(Exception, match="digest"):
        read_points(plane, nid)


def pytest_importorskip(name):
    import pytest

    return pytest.importorskip(name)


def test_explore_iterates_until_f2_stops_improving(home, tmp_path, monkeypatch):
    """explore() on text samples with examples: rounds until no change gains, a saved winner, a record the UI reads."""
    import minipeek.explore as ex

    d = tmp_path / "notes"
    d.mkdir()
    m = yaml.safe_load((EXAMPLES / "notes.manifest.yaml").read_text())
    for o in m["seed"][0]["objects"]:
        (d / f"{o['note_id']}.txt").write_text(o["texts"]["body"])
    lab = json.loads((EXAMPLES / "notes.labels.json").read_text())
    (d / "examples.json").write_text(json.dumps([{"query": q["query_input"]["query"], "expect": [f"{x}.txt" for x in q["relevant_documents"]]}
                                                 for q in lab["queries"]]))
    svc = minipeek.local()
    seeded = []
    build = ex.manifest

    def record_manifest(*args, **kwargs):
        text = build(*args, **kwargs)
        doc = yaml.safe_load(text)
        if doc.get("seed"):
            seeded.append((doc["metadata"]["name"], len(doc["seed"][0]["objects"])))
        return text

    monkeypatch.setattr(ex, "manifest", record_manifest)
    rec = ex.explore(svc, "answer questions about my notes", str(d))
    assert seeded == [(rec["namespace"] + "--work", 12), (rec["namespace"], 12)]
    assert rec["status"] == "done" and rec["namespace"] == "answer-questions-about-notes"
    assert rec["examples_from"].endswith("examples.json") and rec["samples"] == {"texts": 12}
    ids = [v["id"] for v in rec["variants"]]
    assert ids[0] == "baseline" and "minilm" in ids and "bm25" in ids and rec["stopped"]
    assert ids.index("bm25") < ids.index("minilm")  # cheapest first: a retriever change before a new layer
    assert all(v.get("profile", {}).get("wall_s") is not None for v in rec["variants"]) and rec["time_to_first_result_s"]
    assert rec["rounds"][0]["round"] == 0 and all("score" in v for v in rec["variants"])
    assert svc.ns(rec["namespace"]).find("retrievers", rec["retriever"]) is not None
    assert [n.name for n in svc.store.namespaces()] == [rec["namespace"]]  # the variants' namespaces are gone
    from minipeek import experiments

    saved = experiments.get(home / "store", rec["id"])
    assert saved["winner"] == rec["winner"] and (home / "store" / "experiments" / f"{rec['id']}.manifest.yaml").exists()
    text = ex.summary(rec)
    assert "| baseline" in text and "#/explore/" + rec["id"] in text and "complete and saved" in text


def test_explore_over_mcp_is_one_call(home, tmp_path):
    import io

    from minipeek import mcp

    d = tmp_path / "s"
    d.mkdir()
    for i, t in enumerate(["The dog sleeps on the kitchen floor.", "Sourdough needs a lively starter.", "Pack a rain jacket for Scotland."]):
        (d / f"n{i}.txt").write_text(t)
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "explore", "arguments": {
                "goal": "find notes", "samples": str(d), "examples": [{"query": "bread", "expect": ["n1.txt"]}]}}}]
    out = io.StringIO()
    mcp.serve(stdin=io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n"), stdout=out)
    msgs = [json.loads(x) for x in out.getvalue().splitlines()]  # every stdout line is protocol: nothing else printed there
    assert "explore" in msgs[0]["result"]["instructions"]
    res = msgs[1]["result"]
    assert not res["isError"] and "| baseline" in res["content"][0]["text"]


def test_explore_over_mcp_takes_the_names_an_agent_guesses(home, tmp_path):
    import io

    from minipeek import mcp

    d = tmp_path / "s"
    d.mkdir()
    for i, t in enumerate(["The dog sleeps on the kitchen floor.", "Sourdough needs a lively starter.", "Pack a rain jacket for Scotland."]):
        (d / f"n{i}.txt").write_text(t)
    q = tmp_path / "q.json"
    q.write_text(json.dumps([{"query": "bread", "expect": ["n1.txt"]}]))
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "explore", "arguments": {
                "goal": "find notes", "samples_path": str(d), "questions_path": str(q)}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "explore", "arguments": {"goal": "x"}}}]
    out = io.StringIO()
    mcp.serve(stdin=io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n"), stdout=out)
    msgs = [json.loads(x) for x in out.getvalue().splitlines()]
    assert not msgs[1]["result"]["isError"] and "example queries" in msgs[1]["result"]["content"][0]["text"]
    assert msgs[2]["result"]["isError"] and "samples is the path" in msgs[2]["result"]["content"][0]["text"]


def test_a_cloud_manifest_with_content_queries_auto_process_and_keyframes_runs_unchanged(home, videos, tmp_path):
    """A Mixpeek guide's shape (deepfake triage): references and keyframes in one image space, keyframes read from
    each segment's thumbnail_url, objects processed by ?auto_process=true, and a retriever queried by content."""
    from fastapi.testclient import TestClient
    from PIL import Image

    from minipeek.server import create_app
    from minipeek.store import Store

    ref = tmp_path / "red.png"
    Image.new("RGB", (64, 64), "red").save(ref)
    man = f"""version: '1.0'
namespaces:
  - name: triage
    feature_extractors: [{{name: image_extractor, version: v1}}, {{name: multimodal_extractor, version: v2}}]
buckets:
  - name: references
    namespace: triage
    schema: {{properties: {{image: {{type: image, required: true}}, label: {{type: string}}}}}}
  - name: incoming-video
    namespace: triage
    schema: {{properties: {{video: {{type: video, required: true}}, case_id: {{type: string}}}}}}
collections:
  - name: reference-embeddings
    namespace: triage
    source: {{type: bucket, bucket: references}}
    feature_extractor: {{name: image_extractor, version: v1, input_mappings: {{image: image}}, field_passthrough: [{{source_path: label}}]}}
  - name: video-segments
    namespace: triage
    source: {{type: bucket, bucket: incoming-video}}
    feature_extractor: {{name: multimodal_extractor, version: v2, input_mappings: {{video: video}}, field_passthrough: [{{source_path: case_id}}]}}
  - name: keyframes
    namespace: triage
    source: {{type: collection, collection: video-segments}}
    feature_extractor: {{name: image_extractor, version: v1, input_mappings: {{image: thumbnail_url}},
                         field_passthrough: [{{source_path: case_id}}, {{source_path: thumbnail_url}}]}}
retrievers:
  - name: nearest-references
    namespace: triage
    collections: [reference-embeddings]
    input_schema: {{query: {{type: text, required: true}}}}
    stages:
      - stage_name: search
        stage_id: feature_search
        parameters:
          searches:
            - feature_uri: "mixpeek://image_extractor@v1/google_siglip_base_v1"
              query: {{input_mode: content, value: "{{{{INPUT.query}}}}"}}
              top_k: 5
          final_top_k: 5
"""
    c = TestClient(create_app(Store()))
    H = {"Authorization": "Bearer local", "X-Namespace": "triage"}
    r = c.post("/v1/manifest/apply", files={"manifest_file": ("m.yaml", man)})
    assert r.status_code == 200 and r.json()["success"], r.text
    o = c.post("/v1/buckets/references/objects?auto_process=true", headers=H,
               json={"label": "real", "blobs": [{"property": "image", "type": "image", "data": str(ref)}]})
    assert o.status_code == 200, o.text
    v = c.post("/v1/buckets/incoming-video/objects?auto_process=true", headers=H,
               json={"case_id": "c1", "blobs": [{"property": "video", "type": "video", "data": str(videos[0])}]})
    assert v.status_code == 200, v.text
    refs = c.post("/v1/collections/reference-embeddings/documents/list", json={"include_total": True}, headers=H).json()
    assert refs["pagination"]["total"] == 1  # auto_process ran the batch in the call
    kf = c.post("/v1/collections/keyframes/documents/list", json={}, headers=H).json()["results"]
    assert kf and all(d.get("thumbnail_url") and "no image" not in str(d.get("_internal")) for d in kf), kf[:1]
    r = c.post("/v1/retrievers/nearest-references/execute", json={"inputs": {"query": kf[0]["thumbnail_url"]}}, headers=H)
    assert r.status_code == 200 and r.json()["documents"][0]["label"] == "real", r.text


def test_a_retriever_whose_collections_name_a_bucket_reads_its_objects(home):
    """Mixpeek lets a retriever's collections name a bucket (rtsp-live-monitoring's match-monitor reads
    bucket camera-segments) and reads its objects; minipeek refused it, "collection 'camera-segments' not found"."""
    man = """version: '1.0'
namespaces:
  - name: cams
buckets:
  - name: camera-segments
    namespace: cams
    schema: {properties: {camera: {type: string}, matched: {type: boolean}}}
retrievers:
  - name: match-monitor
    namespace: cams
    collections: [camera-segments]
    stages:
      - stage_name: matched
        stage_id: attribute_filter
        parameters: {field: matched, operator: eq, value: true}
"""
    svc = minipeek.local()
    r = svc.apply_manifest(man)
    assert r["success"], r["errors"]
    ns = svc.ns("cams")
    svc.create_object(ns, "camera-segments", {"camera": "gate", "matched": True})
    svc.create_object(ns, "camera-segments", {"camera": "lobby", "matched": False})
    docs = svc.execute(ns, "match-monitor", {"inputs": {}})["documents"]
    assert [d["camera"] for d in docs] == ["gate"]
    assert docs[0]["document_id"].startswith("obj")  # the object, read as a document
    exported = yaml.safe_load(svc.export_manifest(ns, seed=False))
    assert exported["retrievers"][0]["collections"] == ["camera-segments"]
    # A name that is neither a collection nor a bucket is still refused, naming both.
    try:
        svc.create_retriever(ns, {"retriever_name": "x", "collections": ["nope"],
                                  "stages": [{"stage_id": "attribute_filter", "stage_name": "f",
                                              "parameters": {"field": "camera", "operator": "eq", "value": "x"}}]})
        raise AssertionError("an unknown scope was accepted")
    except minipeek.service.ApiError as e:
        assert "collection or bucket 'nope' not found" in str(e)


def test_inference_answers_a_realtime_embedding_as_mixpeek_does(home):
    """ux-session-analysis's acceptance step query-embedding-served posts to /v1/inference, which minipeek
    answered 404. It answers the vector under data.embedding, as run_acceptance.py reads it."""
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    c = TestClient(create_app(Store()))
    H = {"Authorization": "Bearer local"}
    body = {"feature_uri": "mixpeek://text_extractor@v1",
            "inputs": {"text": "the participant could not find the checkout button"}}
    r = c.post("/v1/inference", json=body, headers=H)
    assert r.status_code == 200, r.text
    vec = r.json()["data"]["embedding"]
    assert isinstance(vec, list) and len(vec) > 1 and all(isinstance(x, float) for x in vec)
    assert c.post("/v1/inference", json=body, headers=H).json()["data"]["embedding"] == vec
    r = c.post("/v1/inference", json={"feature_uri": "mixpeek://text_extractor@v1", "inputs": {}}, headers=H)
    assert r.status_code == 422 and "inputs" in r.text
