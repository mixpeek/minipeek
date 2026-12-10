"""A document selection promoted into a flat taxonomy, as Cloud builds it (node collection, vector retriever, flat
taxonomy): applying it labels documents with the nearest node; a second node joins through nodes/from-documents."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: tp}]
buckets: [{name: n, namespace: tp, schema: {properties: {text: {type: string}}}}]
collections:
- {name: nc, namespace: tp, source: {type: bucket, bucket: n}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: text}]}}
"""


def test_promote_selection(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tp")
    svc.create_objects(ns, "n", [{"text": t} for t in ("red shoe", "red boot", "stock market", "bond prices")])
    svc.create_batch(ns, "n", {"auto_submit": True})
    cid = ns.find("collections", "nc")["collection_id"]
    by = {d["text"]: d["document_id"] for d in ns.rows("collections", cid)}
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "tp"}
    r = c.post("/v1/taxonomies/from-documents", headers=H, json={
        "taxonomy_name": "topic", "node_label": "footwear",
        "documents": [{"collection_id": cid, "document_id": by[t]} for t in ("red shoe", "red boot")] +
                     [{"collection_id": cid, "document_id": "doc_missing"}]}).json()
    assert r["taxonomy_created"] and r["documents_used"] == 2 and len(r["documents_skipped"]) == 1 and r["retriever_id"]
    n2 = c.post(f"/v1/taxonomies/{r['taxonomy_id']}/nodes/from-documents", headers=H, json={
        "node_label": "finance", "documents": [{"collection_id": cid, "document_id": by[t]} for t in ("stock market", "bond prices")]}).json()
    assert n2["taxonomy_created"] is False and n2["node_collection_id"] == r["node_collection_id"]
    assert c.post(f"/v1/collections/{cid}/apply-taxonomy", headers=H, json={"taxonomy_id": r["taxonomy_id"]}).status_code == 200
    labels = {d["text"]: d.get("topic_label") for d in ns.rows("collections", cid)}
    assert labels["red shoe"] == "footwear" and labels["bond prices"] == "finance"
