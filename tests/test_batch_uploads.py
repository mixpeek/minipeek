"""Mixpeek's batch upload routes: POST /v1/buckets/{b}/uploads/batch and /uploads/confirm/batch.

They are the practical route on Mixpeek's free plan, and minipeek had only the one-file routes, so code written for
one needed a second path for the other. The shapes are Mixpeek's BatchUploadRequest/Response and
BatchConfirmRequest/Response; the confirm's task lists each object_id in outputs, as Cloud's does.
"""

import json
from pathlib import Path

from test_uploads import _client

MODELS = json.loads((Path(__file__).resolve().parents[1] / "minipeek/contract/response_models.json").read_text())


def _has_mixpeeks_fields(route: str, body: dict) -> None:
    """Every field Mixpeek's response model for this route requires, from the contract refresh_contract.py writes."""
    name = MODELS["routes"][route]["$ref"].rsplit("/", 1)[-1]
    required = set(MODELS["components"][name].get("required") or [])
    assert required and required <= set(body), (name, required - set(body))


def _put(c, upload: dict, data: bytes) -> None:
    url = upload["presigned_url"].split("://", 1)[1].split("/", 1)[1]
    assert c.put("/" + url, content=data).json()["status"] == "UPLOADED"


def _bucket(c) -> dict:
    c.post("/v1/namespaces", json={"namespace_name": "t"})
    H = {"X-Namespace": "t"}
    c.post("/v1/buckets", json={"bucket_name": "notes", "bucket_schema": {"properties": {"body": {"type": "text"}}}},
           headers=H)
    return H


def test_three_files_upload_and_confirm_in_two_calls_each(home):
    c = _client()
    H = _bucket(c)
    files = {f"note{i}.txt": f"note number {i}".encode() for i in range(3)}
    names = list(files)

    first = c.post("/v1/buckets/notes/uploads/batch", headers=H, json={
        "uploads": [{"filename": n, "content_type": "text/plain"} for n in names[:2]],
        "shared_metadata": {"source": "takeout"}})
    second = c.post("/v1/buckets/notes/uploads/batch", headers=H,
                    json={"uploads": [{"filename": names[2], "content_type": "text/plain"}]})
    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    assert first.json()["total"] == 2 and second.json()["total"] == 1
    assert set(first.json()) == {"uploads", "total", "credits_charged"}
    _has_mixpeeks_fields("POST /v1/buckets/{}/uploads/batch", first.json())
    ups = first.json()["uploads"] + second.json()["uploads"]
    assert all(u["upload_id"].startswith("upl_") and u["status"] == "PENDING" for u in ups)
    assert first.json()["uploads"][0]["metadata"] == {"source": "takeout"}
    for u in ups:
        _put(c, u, files[u["filename"]])

    confirms = [
        c.post("/v1/buckets/notes/uploads/confirm/batch", headers=H,
               json={"confirmations": [{"upload_id": u["upload_id"]} for u in part]})
        for part in (ups[:2], ups[2:])
    ]
    object_ids = []
    for r in confirms:
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) >= {"task_id", "status", "confirmations_count", "task", "message"}
        _has_mixpeeks_fields("POST /v1/buckets/{}/uploads/confirm/batch", body)
        assert body["status"] == "COMPLETED"
        task = c.get(f"/v1/tasks/{body['task_id']}").json()
        assert task["status"] == "COMPLETED" and task["task_type"] == "api_buckets_uploads_batch_confirm"
        object_ids += [o["object_id"] for o in task["outputs"]]
    assert len(set(object_ids)) == 3
    for oid in object_ids:
        assert c.get(f"/v1/buckets/notes/objects/{oid}", headers=H).status_code == 200

    # one batch for all three, as the signup's next steps teach
    bt = c.post("/v1/buckets/notes/batches", headers=H, json={"object_ids": object_ids})
    assert bt.status_code == 200 and len(bt.json()["object_ids"]) == 3, bt.text


def test_a_failed_confirm_fails_the_task_and_names_the_upload(home):
    c = _client()
    H = _bucket(c)
    ups = c.post("/v1/buckets/notes/uploads/batch", headers=H, json={
        "uploads": [{"filename": "a.txt"}, {"filename": "b.txt"}]}).json()["uploads"]
    _put(c, ups[0], b"a")  # b.txt never gets its bytes
    r = c.post("/v1/buckets/notes/uploads/confirm/batch", headers=H,
               json={"confirmations": [{"upload_id": u["upload_id"]} for u in ups]}).json()
    assert r["status"] == "FAILED"
    task = c.get(f"/v1/tasks/{r['task_id']}").json()
    assert len(task["outputs"]) == 1
    assert task["additional_data"]["failed_uploads"][0]["upload_id"] == ups[1]["upload_id"]


def test_batch_size_is_bounded_as_on_mixpeek(home):
    c = _client()
    H = _bucket(c)
    assert c.post("/v1/buckets/notes/uploads/batch", headers=H, json={"uploads": []}).status_code == 422
    too_many = [{"filename": f"{i}.txt"} for i in range(101)]
    assert c.post("/v1/buckets/notes/uploads/batch", headers=H, json={"uploads": too_many}).status_code == 422
    assert c.post("/v1/buckets/notes/uploads/confirm/batch", headers=H, json={"confirmations": []}).status_code == 422
