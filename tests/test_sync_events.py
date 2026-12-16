"""What a customer's live bucket needs from a sync, against a real S3-compatible store: a role instead of keys, a change
reported mid-run, a file whose event never came, a deleted file, and an API key on a server others can reach."""
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from minipeek import connections as cx
from minipeek import syncs
from minipeek.server import create_app
from minipeek.store import Store
from test_syncs import _wait, pytestmark, s3  # noqa: F401 - the MinIO fixture and its skip

KEYS = {"type": "access_key", "access_key_id": "minitest", "secret_access_key": "minitest-secret"}


def _sync(tmp_path, url, **body):
    c = TestClient(create_app(Store(tmp_path / "store")))
    c.post("/v1/namespaces", json={"namespace_name": "sy"})
    H = {"X-Namespace": "sy"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "docs", "bucket_schema": {"properties": {"file": {"type": "text"}}}}).json()
    conn = c.post("/v1/organizations/connections", json={"name": "lib", "provider_type": "s3", "provider_config": {
        "provider_type": "s3", "bucket_name": "media", "endpoint_url": url, "credentials": KEYS}}).json()
    base = f"/v1/buckets/{b['bucket_id']}/syncs"
    sid = c.post(base, headers=H, json={"connection_id": conn["connection_id"], "source_path": "notes/", **body}).json()["sync_config_id"]
    return c, H, b, f"{base}/{sid}", sid


def _objects(c, H, b):
    return c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H, json={}).json()["results"]


def _until(fn, s=10):
    t = time.time()
    while time.time() - t < s:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_a_change_reported_during_a_run_is_taken_by_one_follow_up(tmp_path, s3, monkeypatch):
    url, cl = s3
    cl.put_object(Bucket="media", Key="notes/a.txt", Body=b"alpha")
    c, H, b, path, sid = _sync(tmp_path, url, sync_mode="initial_only")
    real = cx.fetch

    def slow(*a, **k):
        time.sleep(0.6)
        return real(*a, **k)

    monkeypatch.setattr(cx, "fetch", slow)
    assert c.post(path + "/trigger", headers=H).json()["status"] == "running"
    time.sleep(0.3)  # past the listing
    cl.put_object(Bucket="media", Key="notes/late.txt", Body=b"late")
    assert [c.post(path + "/trigger", headers=H).json()["status"] for _ in range(3)] == ["queued_follow_up"] * 3
    assert _until(lambda: len(_objects(c, H, b)) == 2)
    time.sleep(1.0)
    jobs = c.post(path + "/jobs", headers=H, json={}).json()["results"]
    assert sorted(j["trigger"] for j in jobs) == ["manual", "queued_follow_up"]


def test_the_poll_finds_a_file_whose_event_never_came(tmp_path, s3):
    url, cl = s3
    c, H, b, path, sid = _sync(tmp_path, url, polling_interval_seconds=60)
    cl.put_object(Bucket="media", Key="notes/a.txt", Body=b"alpha")
    svc = c.app.state.svc
    assert syncs.tick(svc) == []  # its interval has not passed
    assert syncs.tick(svc, time.time() + 61) == [sid]
    assert _until(lambda: len(_objects(c, H, b)) == 1)
    assert _until(lambda: not c.get(path, headers=H).json()["locked"])
    c.post(path + "/pause", headers=H, json={})
    assert syncs.tick(svc, time.time() + 999) == []


def test_a_deleted_file_leaves_only_when_the_sync_says_so(tmp_path, s3):
    url, cl = s3
    for k in ("a", "b"):
        cl.put_object(Bucket="media", Key=f"notes/{k}.txt", Body=k.encode())
    for on_delete, left in ((False, 2), (True, 1)):
        c, H, b, path, sid = _sync(tmp_path / str(on_delete), url, reconcile={"on_delete": on_delete}, sync_mode="initial_only")
        _wait(c, f"{path}/jobs/{c.post(path + '/trigger', headers=H).json()['sync_job_id']}", H)
        assert len(_objects(c, H, b)) == 2
        cl.delete_object(Bucket="media", Key="notes/b.txt")
        _wait(c, f"{path}/jobs/{c.post(path + '/trigger', headers=H).json()['sync_job_id']}", H)
        assert len(_objects(c, H, b)) == left
        cl.put_object(Bucket="media", Key="notes/b.txt", Body=b"b")


def test_a_role_is_assumed_with_its_external_id_and_renewed(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    calls = []

    class Sts:
        def assume_role(self, **k):
            calls.append(k)
            life = timedelta(seconds=30) if len(calls) == 1 else timedelta(hours=1)  # the first is about to expire
            return {"Credentials": {"AccessKeyId": f"AK{len(calls)}", "SecretAccessKey": "s", "SessionToken": "t",
                                    "Expiration": datetime.now(timezone.utc) + life}}

    real = boto3.client
    monkeypatch.setattr(boto3, "client", lambda name, *a, **k: Sts() if name == "sts" else real(name, *a, **k))
    cx._ROLES.clear()
    c = {"provider_type": "s3", "provider_config": {"bucket_name": "x", "credentials": {
        "type": "iam_role", "role_arn": "arn:aws:iam::123456789012:role/read", "external_id": "ext-1"}}}
    cred = cx.client(c)._request_signer._credentials
    assert cred.get_frozen_credentials().access_key == "AK2"
    assert calls[0]["RoleArn"].endswith("role/read") and {k["ExternalId"] for k in calls} == {"ext-1"}
    del c["provider_config"]["credentials"]["external_id"]
    with pytest.raises(cx.ConnectionError_, match="external_id"):
        cx.client(c)


def test_the_api_key_guards_every_route_but_health(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_API_KEY", "k-1")
    c = TestClient(create_app(Store(tmp_path)))
    assert c.get("/healthz").status_code == 200
    assert c.post("/v1/namespaces", json={"namespace_name": "n"}).status_code == 401
    assert c.post("/v1/namespaces", json={"namespace_name": "n"}, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/v1/namespaces", json={"namespace_name": "n"}, headers={"Authorization": "Bearer k-1"}).status_code < 300
