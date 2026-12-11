"""Manifest -> local file upload -> processed -> searchable, over HTTP, the way the UI's Upload page does it."""

import yaml

from conftest import EXAMPLES


def _client():
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    return TestClient(create_app(Store()))


def test_upload_creates_processes_and_searches(home, videos):
    c = _client()
    m = yaml.safe_load((EXAMPLES / "ads.manifest.yaml").read_text())
    m.pop("seed", None)  # an empty namespace: the files come in through Upload
    r = c.post("/v1/manifest/apply", content=yaml.safe_dump(m), headers={"Content-Type": "application/x-yaml"})
    assert r.status_code == 200 and r.json()["success"], r.text
    H = {"X-Namespace": "ads-demo"}

    u = c.post("/v1/buckets/ads/uploads", json={"filename": videos[1].name, "content_type": "video/mp4"}, headers=H)
    assert u.status_code == 200, u.text
    u = u.json()
    assert u["upload_id"].startswith("upl_") and u["status"] == "PENDING" and u["blob_property"] == "video"

    # the "presigned" URL is this server's own PUT, and it carries the namespace so a bare PUT works
    url = u["presigned_url"].split("://", 1)[1].split("/", 1)[1]
    assert c.put("/" + url, content=videos[1].read_bytes()).json()["status"] == "UPLOADED"

    done = c.post(f"/v1/buckets/ads/uploads/{u['upload_id']}/confirm", json={"auto_submit_batch": True}, headers=H).json()
    assert done["status"] == "COMPLETED" and done["object_id"] and done["batch_id"], done
    assert c.get(f"/v1/batches/{done['batch_id']}", headers=H).json()["status"] == "COMPLETED"
    scenes = c.post("/v1/collections/ad_scenes/documents/list?include_total=true", json={}, headers=H).json()
    assert scenes["pagination"]["total"] == 3, scenes  # green, white, black
    # the blob as Mixpeek answers it: the stored file under properties.url, its details from the upload
    blob = c.get(f"/v1/buckets/ads/objects/{done['object_id']}", headers=H).json()["blobs"][0]
    assert blob["blob_id"].startswith("blob_") and blob["properties"]["url"].startswith("file://") and "data" not in blob
    assert blob["details"]["filename"] == videos[1].name and blob["details"]["size_bytes"] == videos[1].stat().st_size
    # the required unique key it was not given takes the file name
    obj = c.get(f"/v1/buckets/ads/objects/{done['object_id']}", headers=H).json()
    assert obj["asset_id"] == videos[1].stem

    hits = c.post("/v1/retrievers/segment_to_ad/execute", json={"inputs": {"query": "a black screen"}}, headers=H)
    assert hits.status_code == 200 and hits.json()["documents"], hits.text
    assert hits.json()["documents"][0]["asset_id"] == videos[1].stem

    # confirming twice does not make a second object
    again = c.post(f"/v1/buckets/ads/uploads/{u['upload_id']}/confirm", json={"auto_submit_batch": True}, headers=H).json()
    assert again["object_id"] == done["object_id"] and again["message"] == "already confirmed"


def test_upload_errors_say_what_is_wrong(home):
    c = _client()
    c.post("/v1/namespaces", json={"namespace_name": "t"})
    H = {"X-Namespace": "t"}
    c.post("/v1/buckets", json={"bucket_name": "notes", "bucket_schema": {"properties": {"body": {"type": "text"}}}}, headers=H)
    r = c.post("/v1/buckets/notes/uploads", json={"filename": "clip.mp4"}, headers=H)
    assert r.status_code == 422 and "body (text)" in r.text
    u = c.post("/v1/buckets/notes/uploads", json={"filename": "note.txt"}, headers=H).json()
    r = c.post(f"/v1/buckets/notes/uploads/{u['upload_id']}/confirm", json={}, headers=H)
    assert r.status_code == 409 and "PUT" in r.text
    assert c.get("/v1/buckets/notes/uploads/upl_nope", headers=H).status_code == 404


def test_root_keeps_the_manifest_link(home):
    c = _client()
    r = c.get("/?manifest=https://example.com/m.yaml", follow_redirects=False)
    assert r.headers["location"] == "/ui/?manifest=https://example.com/m.yaml"
