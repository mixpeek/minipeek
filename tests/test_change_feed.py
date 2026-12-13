"""GET /v1/events answers Mixpeek's change feed (ListEventsResponse): ascending seq after a cursor, a namespace's own
events, the lifecycle events Mixpeek records for the calls minipeek serves, and a next_cursor that resumes."""
from fastapi.testclient import TestClient

from minipeek.server import create_app

MANIFEST = """
version: "1.0"
namespaces: [{name: feed}]
buckets:
  - {name: b, namespace: feed, schema: {properties: {text: {type: text}}}}
collections:
  - {name: c, namespace: feed, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
seed:
  - {bucket: b, namespace: feed, objects: [{texts: {text: hello}}, {texts: {text: world}}]}
"""


def test_feed_orders_resumes_and_carries_lifecycle_events(monkeypatch, tmp_path):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    c = TestClient(create_app())
    assert c.post("/v1/manifest/apply", content=MANIFEST, headers={"content-type": "application/x-yaml"}).json()["success"]
    h = {"X-Namespace": "feed"}
    page = c.get("/v1/events", params={"limit": 2}, headers=h).json()
    assert set(page) >= {"results", "next_cursor", "has_more", "missing_seqs"} and page["has_more"]
    first = page["results"]
    assert first[0]["event_type"] == "collection.created" and first[0]["operation"] == "insert"
    assert first[0]["payload"]["collection_name"] == "c" and first[0]["resource_type"] == "collection"
    rest = c.get("/v1/events", params={"cursor": page["next_cursor"]}, headers=h).json()["results"]
    seqs = [e["seq"] for e in first + rest]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    kinds = [e["event_type"] for e in first + rest]
    assert kinds.count("object.created") == 2 and "collection.documents.written" in kinds
    wrote = next(e for e in rest if e["event_type"] == "collection.documents.written"
                 and e["payload"]["batch_id"] != "system_collection_import")["payload"]
    assert wrote["count"] == 2 and wrote["operation"] == "upsert"
    # each object: its point in the bucket's system collection, the object, the bucket's ingest, in Mixpeek's order
    i = kinds.index("object.created")
    assert kinds[i - 1:i + 2] == ["collection.documents.written", "object.created", "resource.executed"]
    assert (first + rest)[i + 1]["resource_type"] == "bucket"
    assert c.get("/v1/events", params={"cursor": "nope"}, headers=h).status_code == 400
