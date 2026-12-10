"""Cloud's taxonomy routes: PATCH (name, description, metadata only), versions, clone, delete."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: tx}]
buckets: [{name: n, namespace: tx, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: tx, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
taxonomies:
- {name: topic, namespace: tx, match_on: "mixpeek://text_extractor@v1", labels: [{label: animals}, {label: finance}]}
"""


def test_taxonomy_routes(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "tx"}
    assert c.patch("/v1/taxonomies/topic", headers=H, json={"description": "topics"}).json()["description"] == "topics"
    assert c.patch("/v1/taxonomies/topic", headers=H, json={"config": {}}).status_code == 422
    v2 = c.post("/v1/taxonomies/topic/versions", headers=H, json={"config": {"top_k": 2}}).json()
    assert v2["version"] == 2 and v2["config"]["top_k"] == 2  # beside Cloud's config defaults, filled
    vs = c.get("/v1/taxonomies/topic/versions", headers=H).json()
    assert [r["version"] for r in vs["results"]] == [2, 1] and vs["total_count"] == 2
    assert c.get("/v1/taxonomies/topic", headers=H, params={"version": 1}).json()["config"].get("top_k") != 2
    cl = c.post("/v1/taxonomies/topic/clone", headers=H, json={"taxonomy_name": "topic2"}).json()
    assert cl["taxonomy"]["taxonomy_name"] == "topic2" and cl["source_taxonomy_id"] != cl["taxonomy"]["taxonomy_id"]
    assert c.delete("/v1/taxonomies/topic2", headers=H).json()["success"]
    assert c.get("/v1/taxonomies/topic2", headers=H).status_code == 404
