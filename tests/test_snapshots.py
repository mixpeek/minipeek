"""Namespace snapshots and clone, on Cloud's routes: a snapshot holds the configuration, objects and documents with
digests; restore into a new namespace or in place gives back the same records; clone copies a namespace."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: sn}]
buckets: [{name: n, namespace: sn, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: sn, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: text}]}}
retrievers:
- {name: find, namespace: sn, collections: [nc], input_schema: {q: {type: text}}, stages: [{stage_name: s, stage_id: feature_search,
   stage_type: filter, parameters: {final_top_k: 5, searches: [{feature_uri: "mixpeek://text_extractor@v1", query: {input_mode: text, value: "{{INPUT.q}}"}, top_k: 5}]}}]}
"""


def _texts(c, ns):
    return sorted(d["text"] for d in c.post("/v1/retrievers/find/execute", headers={"X-Namespace": ns},
                                            json={"inputs": {"q": "shoe"}}).json()["documents"])


def test_snapshot_restore_and_clone(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("sn")
    svc.create_objects(ns, "n", [{"text": t} for t in ("red shoe", "blue shoe")])
    svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    s = c.post("/v1/namespaces/sn/snapshots", json={}).json()
    sid = s["snapshot_id"]
    assert c.post("/v1/namespaces/sn/snapshots/list", json={}).json()["total_count"] == 1
    assert c.get(f"/v1/namespaces/sn/snapshots/{sid}").json()["manifest"]["collections"] == {"nc": 2}
    v = c.get(f"/v1/namespaces/sn/snapshots/{sid}/verify").json()
    assert v["restorable"] and v["digests_verified"] == 3
    r = c.post(f"/v1/namespaces/sn/snapshots/{sid}/restore", json={"target_namespace_name": "sn_copy"}).json()
    assert r["target_namespace_id"] and _texts(c, "sn_copy") == ["blue shoe", "red shoe"]
    svc.create_objects(ns, "n", [{"text": "green shoe"}])
    svc.create_batch(ns, "n", {"auto_submit": True})
    assert len(_texts(c, "sn")) == 3
    assert c.post(f"/v1/namespaces/sn/snapshots/{sid}/restore", json={}).status_code == 422
    r = c.post(f"/v1/namespaces/sn/snapshots/{sid}/restore", json={"confirm_in_place": True}).json()
    assert r["target_namespace_id"] == ns.id and _texts(c, "sn") == ["blue shoe", "red shoe"]
    assert c.post("/v1/namespaces/sn/snapshots/list", json={}).json()["total_count"] == 1  # kept through the restore
    cl = c.post("/v1/namespaces/sn/clone", json={"namespace_name": "sn_clone"}).json()
    assert cl["cloned_resources"]["documents"] == 2 and _texts(c, "sn_clone") == ["blue shoe", "red shoe"]
    assert c.post("/v1/namespaces/sn/clone", json={"namespace_name": "x", "mode": "branch"}).status_code == 422
    assert c.delete(f"/v1/namespaces/sn/snapshots/{sid}").json()["snapshot_id"] == sid
