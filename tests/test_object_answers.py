"""Objects answer as Cloud's ObjectResponse (matched against Cloud's own answers, replay probe 12-10): PENDING until
a batch processes them, then COMPLETED; document_count on reads; the create-time consistency note; no empty
metadata; and the list's page and cursor pagination, total only with include_total, and stats."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.store import Store


def test_object_answers_and_paging(tmp_path):
    c = TestClient(create_app(Store(tmp_path / "s")))
    c.post("/v1/namespaces", json={"namespace_name": "ob"})
    H = {"X-Namespace": "ob"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "n", "bucket_schema": {"properties": {"text": {"type": "string"}}}}).json()
    c.post("/v1/collections", headers=H, json={"collection_name": "nc", "source": {"type": "bucket", "bucket_ids": [b["bucket_id"]]},
                                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                                     "field_passthrough": [{"source_path": "text"}]}})
    o = c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H, json={"text": "one"}).json()
    assert o["status"] == "PENDING" and o["document_count"] is None and "metadata" not in o
    assert o["consistency"]["poll"]["endpoint"] == f"GET /v1/buckets/{b['bucket_id']}/objects/{o['object_id']}"
    for t in ("two", "three"):
        c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H, json={"text": t})
    got = c.get(f"/v1/buckets/{b['bucket_id']}/objects/{o['object_id']}", headers=H).json()
    assert got["document_count"] == 0 and "consistency" not in got or got["consistency"] is None
    p1 = c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H, params={"limit": 2}, json={}).json()
    assert [r["text"] for r in p1["results"]] == ["one", "two"] and p1["pagination"]["total"] is None
    assert p1["pagination"]["next_page"] == 2 and p1["stats"]["objects_by_status"] == {"PENDING": 3}
    p2 = c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H,
                params={"limit": 2, "cursor": p1["pagination"]["next_cursor"], "include_total": "true"}, json={}).json()
    assert [r["text"] for r in p2["results"]] == ["three"] and p2["pagination"]["total"] == 3
    assert p2["pagination"]["next_cursor"] is None and p2["pagination"]["previous_page"] == 1
    bt = c.post(f"/v1/buckets/{b['bucket_id']}/batches", headers=H, json={"object_ids": [o["object_id"]]}).json()
    c.post(f"/v1/buckets/{b['bucket_id']}/batches/{bt['batch_id']}/submit", headers=H)
    import time
    for _ in range(100):
        got = c.get(f"/v1/buckets/{b['bucket_id']}/objects/{o['object_id']}", headers=H).json()
        if got["status"] != "PENDING":
            break
        time.sleep(0.05)
    assert got["status"] == "COMPLETED" and got["document_count"] == 1 and got["last_batch_id"] == bt["batch_id"]


def test_exported_seed_carries_bucket_properties_only(home):
    """An object's status, last_batch_id and updated_at (set when a batch runs) are record fields; an exported
    manifest's seed must not carry them, or Cloud refuses the apply (lifecycle round trip, 12-11)."""
    import yaml

    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: ex}]
buckets: [{name: n, namespace: ex, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: ex, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
""")["success"]
    ns = svc.ns("ex")
    svc.create_objects(ns, "n", [{"text": "one"}])
    svc.create_batch(ns, "n", {"auto_submit": True})
    assert ns.rows("buckets", ns.find("buckets", "n")["bucket_id"])[0]["status"] == "COMPLETED"
    seed = yaml.safe_load(svc.export_manifest(ns))["seed"][0]["objects"]
    assert seed == [{"text": "one"}]


def test_a_required_string_field_sent_as_a_blob_is_refused_as_mixpeek_refuses_it(tmp_path):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    c = TestClient(create_app(Store(tmp_path)))
    c.post("/v1/namespaces", json={"namespace_name": "o"})
    H = {"X-Namespace": "o"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "ads", "bucket_schema": {"properties": {
        "video": {"type": "video"}, "asset_id": {"type": "string", "required": True}}}}).json()
    r = c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H,
               json={"blobs": [{"property": "asset_id", "type": "text", "data": "ad-1"}]})
    assert r.status_code == 422 and "send it at the root of the object" in r.text
    assert c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H, json={"asset_id": "ad-1"}).status_code == 200


def test_a_long_text_blob_is_text_not_a_file_name(tmp_path):
    """A text blob's data is the text: an abstract of 300 to 1000 characters once raised 'File name too long' when
    its document was built, because the data was taken for a path."""
    from minipeek.service import Service
    from minipeek.store import Store

    svc = Service(Store(tmp_path))
    svc.create_namespace({"namespace_name": "lt"})
    ns = svc.ns("lt")
    svc.create_bucket(ns, {"bucket_name": "abs", "bucket_schema": {"properties": {"text": {"type": "text"}}}})
    svc.create_collection(ns, {"collection_name": "abs_c", "source": {"type": "bucket", "bucket_ids": ["abs"]},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"}})
    long = "Cancer survivors are often highly motivated to seek information about food. " * 8
    svc.create_objects(ns, "abs", [{"blobs": [{"property": "text", "type": "text", "data": long}]}])
    svc.create_batch(ns, "abs", {"auto_submit": True})
    (d,) = ns.rows("collections", ns.find("collections", "abs_c")["collection_id"])
    assert d["_internal"]["modality"] == "text"
