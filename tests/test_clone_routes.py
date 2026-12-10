"""Cloud's clone routes for collections and retrievers, and namespace PUT."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: cl}]
buckets: [{name: n, namespace: cl, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: cl, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
retrievers:
- {name: find, namespace: cl, collections: [nc], input_schema: {q: {type: text}}, stages: [{stage_name: s, stage_id: feature_search,
   stage_type: filter, parameters: {final_top_k: 5, searches: [{feature_uri: "mixpeek://text_extractor@v1", query: {input_mode: text, value: "{{INPUT.q}}"}, top_k: 5}]}}]}
"""


def test_clones_and_put(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "cl"}
    cc = c.post("/v1/collections/nc/clone", headers=H, json={"collection_name": "nc2", "description": "variant"}).json()
    assert cc["collection"]["collection_name"] == "nc2" and cc["collection"]["description"] == "variant"
    assert cc["collection"]["feature_extractor"]["feature_extractor_name"] == "text_extractor"
    assert cc["source_collection_id"] != cc["collection"]["collection_id"]
    rc = c.post("/v1/retrievers/find/clone", headers=H, json={"retriever_name": "find2", "collection_identifiers": ["nc2"]}).json()
    assert rc["retriever"]["retriever_name"] == "find2" and rc["retriever"]["collection_ids"] == [cc["collection"]["collection_id"]]
    assert c.post("/v1/retrievers/find/clone", headers=H, json={}).status_code == 422
    p = c.put("/v1/namespaces/cl", json={"payload_indexes": [{"field_name": "text", "type": "keyword"}]}).json()
    assert [{k: v for k, v in x.items() if k in ("field_name", "type")} for x in p["payload_indexes"]] == [
        {"field_name": "text", "type": "keyword"}]  # with Cloud's field_schema and is_protected beside them
    c.post("/v1/namespaces", json={"namespace_name": "taken"})
    assert c.put("/v1/namespaces/cl", json={"namespace_name": "taken"}).status_code == 409
    assert c.put("/v1/namespaces/cl", json={"description": "x"}).status_code == 422
