"""Lineage and the decomposition tree on Mixpeek's routes: ancestors root first without the document itself,
descendants one tier down, the lineage chain and depth, an object's documents by collection, and the tree by depth."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: ln}]
buckets: [{name: ads, namespace: ln, schema: {properties: {text: {type: string}}}}]
collections:
- {name: ads_c, namespace: ln, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
- {name: parts, namespace: ln, source: {type: collection, collection: ads_c},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
"""
H = {"X-Namespace": "ln"}


def test_lineage_routes(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ln")
    [oid] = [o["object_id"] for o in svc.create_objects(ns, "ads", [{"text": "an ad"}])]
    svc.create_batch(ns, "ads", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    top = next(d for d in ns.rows("collections", ns.find("collections", "ads_c")["collection_id"]))
    part = next(d for d in ns.rows("collections", ns.find("collections", "parts")["collection_id"]))
    anc = c.get(f"/v1/collections/parts/documents/{part['document_id']}/ancestors", headers=H).json()
    assert [a["document_id"] for a in anc] == [top["document_id"]]
    assert c.get(f"/v1/collections/ads_c/documents/{top['document_id']}/ancestors", headers=H).json() == []
    desc = c.get(f"/v1/collections/ads_c/documents/{top['document_id']}/descendants", headers=H).json()
    assert [d["document_id"] for d in desc] == [part["document_id"]]
    lin = c.get(f"/v1/collections/parts/documents/{part['document_id']}/lineage", headers=H).json()
    assert lin["depth"] == 2 and lin["total_steps"] == 2 and lin["lineage"]["root_object_id"] == oid
    assert lin["lineage"]["source_type"] == "collection" and lin["lineage"]["source_document_id"] == top["document_id"]
    assert [s["document_id"] for s in lin["lineage"]["lineage_chain"]] == [top["document_id"], part["document_id"]]
    od = c.get(f"/v1/objects/{oid}/documents", headers=H).json()
    assert od["total_documents"] == 2 and len(od["collections"]) == 2
    tree = c.get(f"/v1/objects/{oid}/decomposition-tree", params={"include_document_ids": True}, headers=H).json()
    # as Cloud answers it: the object's own point in its bucket's system collection comes first (replay probe 12-10)
    assert tree["max_depth"] == 2 and tree["total_documents"] == 3
    assert tree["collections"][0]["is_bucket_collection"] and tree["collections"][0]["document_ids"] == [oid]
    assert [(e["collection_name"], e["depth"]) for e in tree["collections"][1:]] == [("ads_c", 1), ("parts", 2)]
    assert tree["collections"][2]["parent_collection_id"] == ns.find("collections", "ads_c")["collection_id"]
    assert tree["collections"][2]["document_ids"] == [part["document_id"]]
    assert c.get("/v1/objects/obj_nope/decomposition-tree", headers=H).status_code == 404
    assert c.get(f"/v1/collections/parts/documents/doc_nope/lineage", headers=H).status_code == 404
