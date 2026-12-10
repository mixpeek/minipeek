"""Storage connections and bucket syncs against a real S3-compatible store (a local MinIO): create the connection,
sync a prefix into a bucket, skip unchanged files, update a changed one in place, send a failing file to the
dead-letter queue, and answer in Mixpeek's models (checked against openapi.json when MIXPEEK_REPO is set)."""
import os
import shutil
import socket
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.store import Store

boto3 = pytest.importorskip("boto3")
pytestmark = pytest.mark.skipif(not shutil.which("minio"), reason="needs the minio server binary")


@pytest.fixture()
def s3(tmp_path):
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    env = {**os.environ, "MINIO_ROOT_USER": "minitest", "MINIO_ROOT_PASSWORD": "minitest-secret"}
    p = subprocess.Popen(["minio", "server", str(tmp_path / "s3"), "--address", f"127.0.0.1:{port}", "--console-address",
                          "127.0.0.1:0"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    cl = boto3.client("s3", endpoint_url=url, aws_access_key_id="minitest", aws_secret_access_key="minitest-secret",
                      region_name="us-east-1")
    for _ in range(100):
        try:
            cl.create_bucket(Bucket="media")
            break
        except Exception:
            time.sleep(0.1)
    yield url, cl
    p.terminate()
    p.wait(10)


def _wait(c, path, H):
    for _ in range(200):
        j = c.get(path, headers=H).json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("the sync job did not finish")


def test_sync_a_prefix_into_a_bucket(tmp_path, s3):
    url, cl = s3
    for k, body in (("notes/a.txt", b"alpha"), ("notes/b.txt", b"beta"), ("notes/skip.bin", b"x"), ("other/c.txt", b"c")):
        cl.put_object(Bucket="media", Key=k, Body=body)
    c = TestClient(create_app(Store(tmp_path / "store")))
    c.post("/v1/namespaces", json={"namespace_name": "sy"})
    H = {"X-Namespace": "sy"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "docs", "bucket_schema": {"properties": {
        "file": {"type": "text"}, "topic": {"type": "string"}}}}).json()
    conn = c.post("/v1/organizations/connections", json={
        "name": "local-s3", "provider_type": "s3", "test_before_save": True,
        "provider_config": {"provider_type": "s3", "endpoint_url": url, "bucket_name": "media",
                            "credentials": {"type": "access_key", "access_key_id": "minitest", "secret_access_key": "minitest-secret"}}})
    assert conn.status_code == 200, conn.text
    conn = conn.json()
    assert conn["provider_config"]["credentials"]["secret_access_key"] == "********"
    assert c.post(f"/v1/organizations/connections/{conn['connection_id']}/test").json()["success"]
    assert c.get(f"/v1/organizations/connections/{conn['connection_id']}/files", params={"path": "notes/"}).json()["total"] == 3
    sync = c.post(f"/v1/buckets/{b['bucket_id']}/syncs", headers=H, json={
        "connection_id": conn["connection_id"], "source_path": "notes/", "file_filters": {"include_patterns": ["*.txt"]},
        "schema_mapping": {"mappings": {"file": {"target_type": "blob", "source": {"type": "file"}, "blob_type": "text"},
                                        "topic": {"target_type": "field", "source": {"type": "folder_path", "segment": 0}}}}}).json()
    base = f"/v1/buckets/{b['bucket_id']}/syncs/{sync['sync_config_id']}"
    t = c.post(base + "/trigger", headers=H).json()
    assert t["status"] == "running" and t["sync_job_id"]
    job = _wait(c, f"{base}/jobs/{t['sync_job_id']}", H)
    assert (job["status"], job["total_files"], job["files_synced"]) == ("completed", 2, 2), job
    objs = c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H, json={}).json()["results"]
    assert sorted(o["topic"] for o in objs) == ["notes", "notes"]
    assert {o["metadata"]["source_url"] for o in objs} == {"s3://media/notes/a.txt", "s3://media/notes/b.txt"}
    # unchanged files are skipped; a changed one updates its object in place
    cl.put_object(Bucket="media", Key="notes/a.txt", Body=b"alpha, edited")
    job = _wait(c, f"{base}/jobs/{c.post(base + '/trigger', headers=H).json()['sync_job_id']}", H)
    assert job["files_synced"] == 1
    objs2 = c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H, json={}).json()["results"]
    assert {o["object_id"] for o in objs2} == {o["object_id"] for o in objs}
    # a file that can't be mapped goes to the dead-letter queue; requeue makes the next run try it again
    c.patch(base, headers=H, json={"schema_mapping": {"mappings": {
        "file": {"target_type": "blob", "source": {"type": "file"}},
        "topic": {"target_type": "field", "source": {"type": "filename_regex", "pattern": "^zzz"}, "required": True}}}})
    cl.put_object(Bucket="media", Key="notes/new.txt", Body=b"new")
    job = _wait(c, f"{base}/jobs/{c.post(base + '/trigger', headers=H).json()['sync_job_id']}", H)
    assert job["files_failed"] == 1
    dl = c.post(base + "/dlq", headers=H, json={}).json()
    assert dl["total"] == 1 and dl["results"][0]["file_path"] == "s3://media/notes/new.txt"
    assert c.post(base + "/dlq/requeue", headers=H, json={}).json() == {"requeued": 1}
    m = c.get(base + "/metrics", headers=H).json()
    assert m["sync_run_counter"] == 3 and m["total_files_failed"] == 1 and m["dlq_total"] == 0
    assert c.post(base + "/pause", headers=H).json()["paused"]
    assert c.post(base + "/trigger", headers=H).status_code == 409
    assert c.post(base + "/resume", headers=H).json()["paused"] is False
    assert c.post(base + "/unlock", headers=H).json()["status"] == "no_lock"
    assert c.post(f"/v1/buckets/{b['bucket_id']}/syncs/list", headers=H, json={}).json()["total"] == 1
    assert c.post(base + "/jobs", headers=H, json={}).json()["total"] == 3
    spec = os.environ.get("MIXPEEK_REPO")
    if spec:
        import json as _json
        from pathlib import Path

        import importlib.util

        sp = importlib.util.spec_from_file_location("route_shapes", Path(__file__).parent / "test_route_shapes.py")
        rs = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(rs)
        check = rs.check
        oa = _json.loads((Path(spec) / "server" / "openapi.json").read_text())
        for meth, path, r in (("GET", base, c.get(base, headers=H)), ("GET", base + "/metrics", c.get(base + "/metrics", headers=H)),
                              ("POST", base + "/jobs", c.post(base + "/jobs", headers=H, json={})),
                              ("POST", f"/v1/buckets/{b['bucket_id']}/syncs/list", c.post(f"/v1/buckets/{b['bucket_id']}/syncs/list", headers=H, json={})),
                              ("GET", f"/v1/organizations/connections/{conn['connection_id']}", c.get(f"/v1/organizations/connections/{conn['connection_id']}")),
                              ("POST", "/v1/organizations/connections/list", c.post("/v1/organizations/connections/list", json={})),
                              ("POST", base + "/dlq", c.post(base + "/dlq", headers=H, json={}))):
            check(oa, meth, path, r)
