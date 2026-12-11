"""A batch's life after create, on Cloud's routes: add objects to a draft, patch, submit-all, bulk-submit in chunks,
cancel, failed-documents and retry, resubmit, delete."""
import time

from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: bo}]
buckets: [{name: n, namespace: bo, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: bo, source: {type: bucket, bucket: n},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
"""


def _wait(c, path, H):
    for _ in range(200):
        bt = c.get(path, headers=H).json()
        if bt["status"] not in ("PROCESSING", "QUEUED", "PENDING"):
            return bt
        time.sleep(0.02)
    raise AssertionError("batch did not finish")


def test_batch_lifecycle(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("bo")
    objs = svc.create_objects(ns, "n", [{"text": f"t{i}"} for i in range(5)])
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "bo"}
    bid = ns.find("buckets", "n")["bucket_id"]
    B = f"/v1/buckets/{bid}/batches"
    d = c.post(B, headers=H, json={"object_ids": [objs[0]["object_id"]]}).json()
    d = c.post(f"{B}/{d['batch_id']}/objects", headers=H, json={"object_ids": [objs[1]["object_id"]]}).json()
    assert len(d["object_ids"]) == 2
    assert c.post(f"{B}/{d['batch_id']}/objects", headers=H, json={"object_ids": ["obj_nope"]}).status_code == 404
    md = c.patch(f"{B}/{d['batch_id']}", headers=H, json={"metadata": {"run": 1}}).json()["metadata"]
    assert md["run"] == 1 and {k for k, v in md.items() if v is not None} == {"run"}  # plus Cloud's metadata fields, null
    sa = c.post(f"{B}/submit-all", headers=H).json()
    assert sa["submitted"] == [d["batch_id"]] and sa["total"] == 1
    assert _wait(c, f"{B}/{d['batch_id']}", H)["status"] == "COMPLETED"
    assert c.post(f"{B}/{d['batch_id']}/objects", headers=H, json={"object_ids": []}).status_code == 400
    assert c.post(f"{B}/{d['batch_id']}/retry", headers=H, json={}).status_code == 400  # nothing failed
    bs = c.post(f"{B}/bulk-submit", headers=H, json={"chunk_size": 2}).json()
    assert (bs["total_objects"], bs["total_batches"]) == (5, 3)
    for x in bs["batches"]:
        _wait(c, f"{B}/{x['batch_id']}", H)
    r = c.post(f"{B}/{d['batch_id']}/resubmit", headers=H, params={"auto_submit": "false"}).json()
    assert r["status"] == "DRAFT" and r["submitted"] is False
    cx = c.post(f"{B}/{d['batch_id']}/cancel", headers=H, params={"reason": "stop"}).json()
    assert cx["status"] == "CANCELED" and cx["cancellation"] == {"ray_jobs_requested": 0, "ray_jobs_accepted": 0,
                                                                  "ray_jobs_refused": 0}  # no Ray job to stop
    fd = c.get(f"{B}/{d['batch_id']}/failed-documents", headers=H).json()
    assert fd["total_failures"] == 0 and fd["failed_documents"] == []
    cid = ns.find("collections", "nc")["collection_id"]
    before = len(ns.rows("collections", cid))
    dd = c.delete(f"{B}/{d['batch_id']}/documents", headers=H).json()
    assert dd["deleted"] == 2 and len(ns.rows("collections", cid)) == before - 2  # its 2 objects' documents
    assert c.delete(f"{B}/{d['batch_id']}", headers=H).json()["success"]
    assert c.get(f"{B}/{d['batch_id']}", headers=H).status_code == 404
