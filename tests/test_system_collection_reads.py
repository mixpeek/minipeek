"""Every collection the collections list names reads back, a bucket's system collection included: its documents are
the bucket's objects, keyed by object id. mvs-format's lifecycle check lists each collection's documents, and got a
404 from the first system collection once the list began to name them."""
from fastapi.testclient import TestClient

from minipeek.server import create_app

MANIFEST = """
version: "1.0"
namespaces: [{name: sysc}]
buckets:
  - {name: b, namespace: sysc, schema: {properties: {text: {type: text}}}}
collections:
  - {name: c, namespace: sysc, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
seed:
  - {bucket: b, namespace: sysc, objects: [{texts: {text: hello}}, {texts: {text: world}}]}
"""


def test_every_listed_collection_reads_back(monkeypatch, tmp_path):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    c = TestClient(create_app())
    assert c.post("/v1/manifest/apply", content=MANIFEST, headers={"content-type": "application/x-yaml"}).json()["success"]
    h = {"X-Namespace": "sysc"}
    cols = c.post("/v1/collections/list?include_system=true", json={}, headers=h).json()["results"]
    system = [x for x in cols if x["collection_name"].startswith("mvs_bucket_")]
    assert len(system) == 1 and len(cols) == 2
    for col in cols:
        r = c.post(f"/v1/collections/{col['collection_id']}/documents/list", json={"limit": 100}, headers=h)
        assert r.status_code == 200, (col["collection_name"], r.text)
        assert len(r.json()["results"]) == col["document_count"] == 2
        g = c.get(f"/v1/collections/{col['collection_id']}", headers=h)
        assert g.status_code == 200 and g.json()["collection_id"] == col["collection_id"]
    sysid, bucket = system[0]["collection_id"], system[0]["source"]["bucket_ids"][0]
    docs = c.post(f"/v1/collections/{sysid}/documents/list", json={"limit": 100}, headers=h).json()["results"]
    objs = c.post(f"/v1/buckets/{bucket}/objects/list", json={"limit": 100}, headers=h).json()["results"]
    assert {d["document_id"] for d in docs} == {o["object_id"] for o in objs}
    assert {d["collection_id"] for d in docs} == {sysid}
    # by its name too, and a filter narrows it as it does any collection's
    by_name = c.post(f"/v1/collections/{system[0]['collection_name']}/documents/list", json={}, headers=h)
    assert by_name.status_code == 200 and len(by_name.json()["results"]) == 2
    one = objs[0]["object_id"]
    f = {"filters": {"AND": [{"field": "object_id", "operator": "eq", "value": one}]}}
    hit = c.post(f"/v1/collections/{sysid}/documents/list", json=f, headers=h).json()["results"]
    assert [d["document_id"] for d in hit] == [one]
    # an id that is neither a collection nor a bucket's system collection is still a 404
    assert c.post("/v1/collections/col_nope/documents/list", json={}, headers=h).status_code == 404
