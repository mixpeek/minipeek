"""Object writes on Cloud's semantics: PUT merges metadata into the object's own metadata or its root, DELETE takes
the object's documents with it, bulk soft-delete keeps records and takes them out of retrieval, and objects
aggregate as documents do."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: oo}]
buckets: [{name: n, namespace: oo, schema: {properties: {text: {type: string}, kind: {type: string}}}}]
collections:
- {name: nc, namespace: oo, source: {type: bucket, bucket: n},
   feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: kind}]}}
retrievers:
- {name: find, namespace: oo, collections: [nc], input_schema: {q: {type: text}}, stages: [{stage_name: s, stage_id: feature_search,
   stage_type: filter, parameters: {final_top_k: 10, searches: [{feature_uri: "mixpeek://text_extractor@v1", query: {input_mode: text, value: "{{INPUT.q}}"}, top_k: 10}]}}]}
"""


def test_object_writes(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("oo")
    objs = svc.create_objects(ns, "n", [{"text": t, "kind": k, "metadata": {"src": "x"}} for t, k in
                                        (("red shoe", "a"), ("blue shoe", "a"), ("green hat", "b"))])
    svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "oo"}
    bid = ns.find("buckets", "n")["bucket_id"]
    o = c.put(f"/v1/buckets/{bid}/objects/{objs[0]['object_id']}", headers=H, json={"metadata": {"src": "y", "kind": "z"}}).json()
    assert o["metadata"] == {"src": "y"} and o["kind"] == "z"
    agg = c.post(f"/v1/buckets/{bid}/objects/aggregate", headers=H,
                 json={"group_by": [{"field": "kind"}], "aggregations": [{"function": "count", "alias": "n"}]}).json()
    assert sorted((r["group"]["kind"], r["metrics"]["n"]) for r in agg["results"]) == [("a", 1), ("b", 1), ("z", 1)]
    ex = lambda: [d["document_id"] for d in c.post("/v1/retrievers/find/execute", headers=H, json={"inputs": {"q": "shoe"}}).json()["documents"]]
    assert len(ex()) == 3
    sd = c.post(f"/v1/buckets/{bid}/objects/bulk-soft-delete", headers=H, json={"object_ids": [objs[1]["object_id"]], "reason": "scope"}).json()
    assert sd == {"soft_deleted": 1, "requested": 1, "collections": 1}
    assert len(ex()) == 2  # retrieval leaves the soft-deleted object's document out; the record stays
    assert len(ns.rows("collections", ns.find("collections", "nc")["collection_id"])) == 3
    assert c.delete(f"/v1/buckets/{bid}/objects/{objs[2]['object_id']}", headers=H).status_code == 204
    assert len(ns.rows("collections", ns.find("collections", "nc")["collection_id"])) == 2 and len(ex()) == 1
    assert c.get(f"/v1/buckets/{bid}/objects", headers=H).json()["pagination"]["page_size"] == 10



def test_the_search_matrix_is_rebuilt_after_a_write_that_keeps_the_row_count(home):
    """A soft-delete leaves the collection's row count unchanged. The cached matrix was keyed on the row list's id()
    and length, and a new list can land on the old one's address: the deleted document was then still found."""
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("oo")
    objs = svc.create_objects(ns, "n", [{"text": t, "kind": "a"} for t in ("red shoe", "blue shoe", "green shoe")])
    svc.create_batch(ns, "n", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "oo"}
    bid = ns.find("buckets", "n")["bucket_id"]
    found = lambda: len(c.post("/v1/retrievers/find/execute", headers=H, json={"inputs": {"q": "shoe"}}).json()["documents"])  # noqa: E731
    for n, o in enumerate(objs[:2]):  # twice: whatever address the rebuilt list gets, the key must still move
        assert found() == 3 - n
        r = c.post(f"/v1/buckets/{bid}/objects/bulk-soft-delete", headers=H, json={"object_ids": [o["object_id"]], "reason": "scope"})
        assert r.json()["soft_deleted"] == 1
        assert found() == 2 - n
