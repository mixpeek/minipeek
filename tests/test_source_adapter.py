"""A bucket's pull source adapters on Cloud's routes: a collection adapter turns documents into objects with
source_details, a bucket adapter copies objects; a second refresh copies only what is new."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: sa}]
buckets: [{name: a, namespace: sa, schema: {properties: {text: {type: string}}}}]
collections:
- {name: ac, namespace: sa, source: {type: bucket, bucket: a}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
"""


def test_pull_adapters(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("sa")
    svc.create_objects(ns, "a", [{"text": "one"}, {"text": "two"}])
    svc.create_batch(ns, "a", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "sa"}
    cid = ns.find("collections", "ac")["collection_id"]
    aid = ns.find("buckets", "a")["bucket_id"]
    fromc = c.post("/v1/buckets", headers=H, json={"bucket_name": "fromc", "bucket_schema": {"properties": {"text": {"type": "string"}}},
                                                  "source_adapter": {"adapter_type": "collection", "source_collection_id": cid}}).json()
    r = c.post(f"/v1/buckets/{fromc['bucket_id']}/source-adapter/refresh", headers=H).json()
    assert (r["status"], r["demoted"], r["skipped_already_demoted"], len(r["batch_ids"])) == ("refreshed", 2, 0, 1)
    objs = c.post(f"/v1/buckets/{fromc['bucket_id']}/objects/list", headers=H, json={}).json()["results"]
    assert sorted(o["text"] for o in objs) == ["one", "two"] and objs[0]["source_details"][0]["source_collection_id"] == cid
    assert c.post(f"/v1/buckets/{fromc['bucket_id']}/source-adapter/refresh", headers=H).json()["demoted"] == 0
    st = c.get(f"/v1/buckets/{fromc['bucket_id']}/source-adapter/status", headers=H).json()
    assert st["adapter_type"] == "collection" and st["events_processed_24h"] == 2 and "_adapter_state" not in fromc
    fromb = c.post("/v1/buckets", headers=H, json={"bucket_name": "fromb", "bucket_schema": {"properties": {"text": {"type": "string"}}},
                                                  "source_adapter": {"adapter_type": "bucket", "source_bucket_ids": [aid]}}).json()
    r = c.post(f"/v1/buckets/{fromb['bucket_id']}/source-adapter/refresh", headers=H).json()
    assert r["fanned"] == 2 and r["per_source"][aid]["objects"] == 2
    hook = c.post("/v1/buckets", headers=H, json={"bucket_name": "hook", "source_adapter": {"adapter_type": "mux"}}).json()
    assert c.post(f"/v1/buckets/{hook['bucket_id']}/source-adapter/refresh", headers=H).status_code == 400
    assert c.get(f"/v1/buckets/{aid}/source-adapter/status", headers=H).status_code == 400
