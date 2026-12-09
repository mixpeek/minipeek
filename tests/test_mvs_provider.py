"""The local VectorStoreProvider (Mixpeek's storage port over minipeek's .mvs store, DESIGN.md step 3): its core
methods behave as Mixpeek's product code expects of any provider."""
import asyncio

import pytest

from minipeek.mvs_provider import LocalVectorStoreProvider, Point, VectorQuery
from minipeek.service import Service


def run(c):
    return asyncio.run(c)


def test_core_methods(home):
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: pv}]
buckets: [{name: b, namespace: pv, schema: {properties: {t: {type: string}}}}]
collections:
- {name: c1, namespace: pv, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
- {name: c2, namespace: pv, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
""")["success"]
    ns = svc.ns("pv")
    c1, c2 = (ns.get("collections", n)["collection_id"] for n in ("c1", "c2"))
    pv = LocalVectorStoreProvider(svc.store)
    pts = [Point(id="d1", vectors={"v": [1, 0, 0]}, payload={"collection_id": c1, "text": "red apple pie", "kind": "fruit"}),
           Point(id="d2", vectors={"v": [0.9, 0.1, 0]}, payload={"collection_id": c1, "text": "green apple", "kind": "fruit"}),
           Point(id="d3", vectors={"v": [0, 1, 0]}, payload={"collection_id": c2, "text": "blue car", "kind": "vehicle"})]
    assert run(pv.upsert(ns.id, pts, internal_id="org")).count == 3
    assert run(pv.namespace_exists(ns.id)) and run(pv.count(ns.id)) == 3
    assert run(pv.count(ns.id, filter_={"must": [{"key": "kind", "match": {"value": "fruit"}}]})) == 2
    got = run(pv.get_by_id(ns.id, "d3", with_vectors=True))
    assert got.id == "d3" and got.payload["collection_id"] == c2 and got.vectors["v"] == [0, 1, 0]
    assert [p.id for p in run(pv.get_many(ns.id, ["d3", "nope", "d1"]))] == ["d3", "d1"]
    r = run(pv.search_dense(ns.id, "v", [1, 0, 0], top_k=2))
    assert [p.id for p in r.results] == ["d1", "d2"] and abs(r.results[0].score - 1.0) < 1e-6 and r.total == 3
    r = run(pv.search_dense(ns.id, "v", [1, 0, 0], top_k=5, filter_={"must": [{"key": "collection_id", "match": {"value": c2}}]}))
    assert [p.id for p in r.results] == ["d3"]
    assert [p.id for p in run(pv.search_bm25(ns.id, "text", "apple", top_k=5)).results][:2] in (["d1", "d2"], ["d2", "d1"])
    h = run(pv.hybrid_search(ns.id, [VectorQuery("v", [1, 0, 0]), VectorQuery("v", [0, 1, 0])], top_k=3))
    assert {p.id for p in h.results} == {"d1", "d2", "d3"}
    s = run(pv.scroll(ns.id, sort={"document_id": "desc"}, limit=2))
    assert [d["document_id"] for d in s.documents] == ["d3", "d2"] and s.next_cursor == "2"
    assert {(f.value, f.count) for f in run(pv.facet(ns.id, "kind"))} == {("fruit", 2), ("vehicle", 1)}
    assert run(pv.update_payload(ns.id, "d2", {"kind": "veg"})) and run(pv.get_by_id(ns.id, "d2")).payload["kind"] == "veg"
    assert run(pv.delete_by_filter(ns.id, {"must": [{"key": "kind", "match": {"value": "veg"}}]})) == 1
    assert run(pv.delete(ns.id, ["d3"])) == 1 and run(pv.count(ns.id)) == 1
    # the documents are minipeek's own: the API reads what the provider wrote
    assert [d["document_id"] for d in svc.list_documents(ns, "c1", {})["results"]] == ["d1"]
    with pytest.raises(NotImplementedError, match="tree_traversal"):
        run(pv.tree_traversal(ns.id))


def test_mixpeeks_feature_search_stage_runs_on_the_local_provider():
    """Design step 3's proof: Mixpeek's FeatureSearchStage through Mixpeek's MVSRetrieverAdapter over this provider,
    run in Mixpeek's server environment (skipped without a Mixpeek checkout and its venv)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "mvs" / "providers" / "retriever_adapter.py").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "feature_search_on_local_provider.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MIXPEEK_REPO": str(repo)})
    if not p.stdout.strip():
        if "ModuleNotFoundError" in p.stderr and str(repo) in p.stderr:
            pytest.skip(f"Mixpeek's tree at {repo} does not import (a working tree mid-edit?): {p.stderr.strip().splitlines()[-1]}")
        raise AssertionError(p.stderr[-1500:])
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["ok"] and out["payload_hydrated"] and out["ranked"][0][0] == "d_dog", (out, p.stderr[-800:])
    assert "search_dense" in out["provider_calls"] and "get_many" in out["provider_calls"]


def test_hub_extractor_index_is_named_as_mixpeek_names_it():
    """A source.huggingface extractor writes the index Mixpeek names after the imported model (12-09 proof: a retriever
    naming <extractor>@v1/embedding was refused on Cloud). Both expected names are ones Mixpeek wrote or documents."""
    from minipeek.plugins import cloud_index_name

    assert cloud_index_name("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a") == \
        "hf_baai_bge_small_en_v1_5_5c38ec7c_1_0_0"
    assert cloud_index_name("google/siglip2-so400m-patch14-384", "3f1c2a9b") == \
        "hf_google_siglip2_so400m_patch14_384_3f1c2a9b_1_0_0"
    long = cloud_index_name("org/" + "x" * 80, "abcdef1234")
    assert len(long) <= 64 + len("_1_0_0") and long.endswith("_abcdef12_1_0_0")


def test_transform_stages_match_mixpeeks_own_code():
    """Design step 4: each transform stage run by minipeek and by Mixpeek's stage class (minipeek.shared_core) on the
    same documents gives the same documents in the same order (skipped without a Mixpeek checkout and its venv)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "shared" / "retrievers" / "stages" / "registry.py").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "stage_parity.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MINIPEEK_MIXPEEK_REPO": str(repo)})
    out = json.loads(p.stdout.strip().splitlines()[-1])
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    bad = {k: v for k, v in out["stages"].items() if not v.get("equal")}
    assert not bad, bad


def test_a_retriever_routes_a_stage_through_mixpeeks_code(home, monkeypatch):
    """MINIPEEK_SHARED_STAGES=score_threshold: minipeek's retriever execute runs that stage through Mixpeek's class
    (needs Mixpeek's server package importable in this interpreter; skipped otherwise)."""
    import os
    from pathlib import Path

    from minipeek import shared_core

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    monkeypatch.setenv("MINIPEEK_MIXPEEK_REPO", str(repo))
    monkeypatch.setattr(shared_core, "_READY", None)
    if not shared_core.available():
        pytest.skip("Mixpeek's server package is not importable here (run under its venv with MIXPEEK_REPO)")
    monkeypatch.setenv("MINIPEEK_SHARED_STAGES", "score_threshold")
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: sc}]
buckets: [{name: b, namespace: sc, schema: {properties: {t: {type: string}, s: {type: number}}}}]
collections: [{name: c, namespace: sc, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: t}, {source_path: s}]}}]
""")["success"]
    ns = svc.ns("sc")
    svc.create_objects(ns, "b", [{"t": f"x{i}", "s": i / 10} for i in range(6)])
    svc.create_batch(ns, "b", {"auto_submit": True})
    svc.create_retriever(ns, {"retriever_name": "r", "collection_identifiers": ["c"], "input_schema": {}, "stages": [
        {"stage_name": "all", "stage_id": "attribute_filter", "stage_type": "filter",
         "parameters": {"field": "s", "operator": "gte", "value": 0}},
        {"stage_name": "keep", "stage_id": "score_threshold", "stage_type": "reduce",
         "parameters": {"score_field": "s", "min_score": 0.3}}]})
    out = svc.execute(ns, "r", {"inputs": {}})
    assert sorted(d["t"] for d in out["documents"]) == ["x3", "x4", "x5"]
