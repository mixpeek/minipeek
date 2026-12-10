"""Promote a document selection, or a whole cluster run, into a flat taxonomy, on Mixpeek's routes and answers
(POST /v1/taxonomies/from-documents and /v1/taxonomies/{t}/nodes/from-documents). As Cloud builds it, from
ordinary resources and stored vectors only (no re-embedding):

1. a node collection, whose documents are the nodes: `label`, any node_fields, the anchor vector (the centroid of
   the selected documents' stored vectors, or a cluster's stored centroid) and metadata.promotion;
2. a vector-search retriever over it, taking a document's stored embedding as its input;
3. a flat taxonomy wired to both: input_mappings map the incoming document's vector onto the retriever, and the
   nearest node's `label` is written to enrichment_target_field (default <taxonomy_name>_label).
"""
from __future__ import annotations

import secrets

import numpy as np


class PromoteError(ValueError):
    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


def _vector_name(ns, refs: list[dict], explicit: str | None) -> tuple[str, list[np.ndarray], list[dict]]:
    vecs, skipped, name = [], [], explicit
    for ref in refs:
        c = ns.find("collections", ref.get("collection_id") or "")
        d = next((x for x in ns.rows("collections", c["collection_id"]) if x.get("document_id") == ref.get("document_id")),
                 None) if c else None
        vs = (d or {}).get("_vectors") or {}
        if d is None:
            skipped.append({**ref, "reason": "document not found"})
            continue
        if name is None and vs:
            name = next(iter(vs))
        if name not in vs:
            skipped.append({**ref, "reason": f"no stored vector {name!r}"})
            continue
        vecs.append(np.asarray(vs[name], dtype=np.float32))
    if not vecs:
        raise PromoteError("no document contributes a stored vector: " + "; ".join(s["reason"] for s in skipped[:3]))
    return name, vecs, skipped


def _centroid(vecs: list[np.ndarray]) -> list[float]:
    m = np.mean(np.stack(vecs), axis=0)
    n = float(np.linalg.norm(m)) or 1.0
    return (m / n).tolist()


def _node(label: str, vec: list[float], name: str, fields: dict | None, provenance: dict | None) -> dict:
    return {"document_id": f"doc_node_{secrets.token_hex(6)}", "label": label, **(fields or {}),
            "metadata": {"promotion": provenance or {}}, "_vectors": {name: vec}}


def _answer(tax, node_coll, nodes, name, used, skipped, created, retriever_id, target):
    first = nodes[0]
    return {"taxonomy_id": tax["taxonomy_id"], "taxonomy_name": tax.get("taxonomy_name"),
            "node_document_id": first["document_id"], "node_collection_id": node_coll["collection_id"],
            "node_label": first["label"], "vector_name": name, "vector_dimensions": len(first["_vectors"][name]),
            "documents_used": used, "documents_skipped": skipped, "taxonomy_created": created,
            "retriever_id": retriever_id,
            "enrichment_hint": (f"Attach the taxonomy to a collection (taxonomy_applications) or call POST "
                                f"/v1/collections/{{collection_id}}/apply-taxonomy; documents get the nearest node's "
                                f"label at {target}"),
            "nodes": [{"node_document_id": n["document_id"], "node_label": n["label"]} for n in nodes]}


def from_documents(svc, ns, body: dict) -> dict:
    name = body.get("taxonomy_name")
    if not name:
        raise PromoteError("taxonomy_name is required")
    if bool(body.get("documents")) == bool(body.get("cluster_run")):
        raise PromoteError("give documents (with node_label) or cluster_run, one of them")
    if svc.ns(ns.id).find("taxonomies", name):
        raise PromoteError(f"a taxonomy named '{name}' already exists", 409)
    target = body.get("enrichment_target_field") or f"{name}_label"
    if body.get("documents"):
        if not body.get("node_label"):
            raise PromoteError("node_label is required with documents")
        vname, vecs, skipped = _vector_name(ns, body["documents"], body.get("vector_name"))
        nodes = [_node(body["node_label"], _centroid(vecs), vname, body.get("node_fields"), body.get("provenance"))]
        used, src_coll = len(vecs), body["documents"][0]["collection_id"]
    else:
        run = body["cluster_run"]
        cl = svc._get(ns, "clusters", run.get("cluster_id") or "")
        last = cl.get("last_run") or {}
        if run.get("run_id") and last.get("run_id") != run["run_id"]:
            raise PromoteError(f"cluster '{cl['cluster_id']}' has no run '{run['run_id']}' (its last is {last.get('run_id')})", 404)
        from . import embed

        vname = body.get("vector_name") or embed.parse_uri(cl.get("feature_uri") or "")[2]
        groups, cents = last.get("groups") or [], last.get("centroids") or []
        if not groups or len(cents) != len(groups):
            raise PromoteError("the cluster run has no stored centroids to anchor nodes on")
        nodes = [_node(g.get("label") or g["cluster_id"], (np.asarray(c) / (np.linalg.norm(c) or 1)).tolist(), vname,
                       body.get("node_fields"), {**(body.get("provenance") or {}), "cluster_id": cl["cluster_id"],
                                                 "run_id": last.get("run_id"), "group": g["cluster_id"]})
                 for g, c in zip(groups, cents)]
        used, skipped = sum(int(g.get("num_members") or 0) for g in groups), []
        src_coll = (cl.get("collection_ids") or [None])[0]
    src = svc._get(ns, "collections", src_coll)
    node_coll = svc.create_collection(ns, {
        "collection_name": f"{name}_nodes", "description": f"Nodes of taxonomy {name}",
        "source": {"type": "collection", "collection_ids": [src["collection_id"]]},
        "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"}})
    svc.upsert_documents(ns, node_coll["collection_id"], nodes)
    fe = src.get("feature_extractor") or {}
    uri = f"mixpeek://{fe.get('feature_extractor_name')}@{fe.get('version', 'v1')}/{vname}"
    ret = svc.create_retriever(ns, {
        "retriever_name": f"{name}_nodes_search", "collection_identifiers": [node_coll["collection_id"]],
        "input_schema": {"embedding": {"type": "array"}},
        "stages": [{"stage_name": "nearest_node", "stage_id": "feature_search", "stage_type": "filter",
                    "parameters": {"final_top_k": 1, "searches": [{"feature_uri": uri, "top_k": 1, "query": {
                        "input_mode": "vector", "value": "{{INPUT.embedding}}"}}]}}]})
    tax = svc.create_taxonomy(ns, {
        "taxonomy_name": name, "description": body.get("description"),
        "config": {"taxonomy_type": "flat", "retriever_id": ret["retriever_id"],
                   "input_mappings": [{"input_key": "embedding", "source_type": "vector", "path": vname}],
                   "source_collection": {"collection_id": node_coll["collection_id"],
                                         "enrichment_fields": [{"field_path": "label", "target_field": target}]}}})
    return _answer(tax, node_coll, nodes, vname, used, skipped, True, ret["retriever_id"], target)


def add_node(svc, ns, taxonomy: str, body: dict) -> dict:
    tax = svc._get(ns, "taxonomies", taxonomy)
    cfg = tax.get("config") or {}
    node_cid = (cfg.get("source_collection") or {}).get("collection_id")
    if not node_cid or (cfg.get("taxonomy_type") or "flat") != "flat":
        raise PromoteError("nodes/from-documents adds a node to a flat taxonomy built on a node collection; for "
                           "a hierarchical taxonomy each node is a whole collection")
    if not body.get("node_label") or not body.get("documents"):
        raise PromoteError("node_label and documents are required")
    fixed = (cfg.get("input_mappings") or [{}])[0].get("path")
    vname, vecs, skipped = _vector_name(ns, body["documents"], body.get("vector_name") or fixed)
    node = _node(body["node_label"], _centroid(vecs), vname, body.get("node_fields"), body.get("provenance"))
    svc.upsert_documents(ns, node_cid, [node])
    target = ((cfg.get("source_collection") or {}).get("enrichment_fields") or [{}])[0].get("target_field") or "label"
    return _answer(tax, svc._get(ns, "collections", node_cid), [node], vname, len(vecs), skipped, False,
                   cfg.get("retriever_id"), target)
