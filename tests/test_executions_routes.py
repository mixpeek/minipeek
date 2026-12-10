"""A retriever's stored executions (detail, status, profile) and batch execution, on Cloud's routes and answers."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: ex}]
buckets: [{name: n, namespace: ex, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: ex, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
retrievers:
- {name: find, namespace: ex, collections: [nc], input_schema: {q: {type: text}}, stages: [{stage_name: s, stage_id: feature_search,
   stage_type: filter, parameters: {final_top_k: 5, searches: [{feature_uri: "mixpeek://text_extractor@v1", query: {input_mode: text, value: "{{INPUT.q}}"}, top_k: 5}]}}]}
"""


def test_executions_and_batch(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ex")
    svc.create_objects(ns, "n", [{"text": t} for t in ("red shoe", "blue shoe", "green hat")])
    svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "ex"}
    e = c.post("/v1/retrievers/find/execute", headers=H, json={"inputs": {"q": "shoe"}}).json()["execution_id"]
    d = c.get(f"/v1/retrievers/find/executions/{e}", headers=H).json()
    assert d["total_returned"] == 3 and d["documents"] == [] and d["documents_retained"] is False
    assert list(d["stage_statistics"]["stages"]) == ["s"]
    assert c.get(f"/v1/retrievers/find/executions/{e}/status", headers=H).json()["completed_stages"] == ["s"]
    assert "s" in c.get(f"/v1/retrievers/find/executions/{e}/profile", headers=H).json()["stages"]
    assert c.get("/v1/retrievers/find/executions/exe_nope", headers=H).status_code == 404
    b = c.post("/v1/retrievers/find/execute/batch", headers=H,
               json={"queries": [{"inputs": {"q": "shoe"}}, {"inputs": {"q": "hat"}}], "settings": {"limit": 1}}).json()
    assert (b["total_queries"], b["completed"], b["failed"]) == (2, 2, 0)
    assert [len(x["documents"]) for x in b["results"]] == [1, 1] and all(x["execution_id"] for x in b["results"])
    assert c.post("/v1/retrievers/find/execute/batch", headers=H, json={"queries": [{"inputs": {}}] * 17}).status_code == 422


def test_explain(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ex")
    svc.create_objects(ns, "n", [{"text": t} for t in ("red shoe", "blue shoe", "green hat")])
    svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "ex"}
    c.post("/v1/retrievers/find/execute", headers=H, json={"inputs": {"q": "shoe"}})
    x = c.post("/v1/retrievers/find/execute/explain", headers=H, json={"inputs": {"q": "shoe"}}).json()
    st = x["execution_plan"][0]
    assert (st["stage_name"], st["estimated_input"], st["estimated_output"]) == ("s", 3, 3)
    assert x["estimated_cost"]["total_credits"] == 0.0 and x["total_estimated_stages"] == 1


def test_adhoc_executions_and_batch_by_id(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ex")
    svc.create_objects(ns, "n", [{"text": "red shoe"}])
    bt = svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "ex"}
    assert c.get(f"/v1/batches/{bt['batch_id']}", headers=H).json()["batch_id"] == bt["batch_id"]
    c.post("/v1/retrievers/execute", headers=H, json={"collection_identifiers": ["nc"], "inputs": {"q": "shoe"}, "stages": [
        {"stage_name": "s", "stage_id": "feature_search", "stage_type": "filter", "parameters": {"final_top_k": 2, "searches": [
            {"feature_uri": "mixpeek://text_extractor@v1", "query": {"input_mode": "text", "value": "{{INPUT.q}}"}, "top_k": 2}]}}]})
    c.post("/v1/retrievers/find/execute", headers=H, json={"inputs": {"q": "shoe"}})  # a saved retriever's run is not ad hoc
    r = c.post("/v1/retrievers/executions/list", headers=H, json={}).json()
    assert r["total"] == 1 and r["results"][0]["query_summary"] == "shoe"
    assert c.post("/v1/retrievers/executions/list", headers=H, json={"count_only": True}).json()["results"] == []
