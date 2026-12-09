"""Clusters promoted to a taxonomy (VISION: clusters -> taxonomies), the way Mixpeek does it: a cluster run writes an
output collection of centroid documents, and a flat taxonomy whose retriever searches those centroids labels new
documents at ingest."""
from minipeek import integrity
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: ct, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets: [{name: notes, namespace: ct, schema: {properties: {text: {type: text}}}}]
collections:
- {name: notes_c, namespace: ct, source: {type: bucket, bucket: notes}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: text}]}}
"""
URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"


def test_clusters_become_a_taxonomy_that_labels_new_documents(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ct")
    texts = [f"dogs and puppies {i}" for i in range(6)] + [f"stock market prices {i}" for i in range(6)]
    svc.create_objects(ns, "notes", [{"text": t} for t in texts])
    svc.create_batch(ns, "notes", {"auto_submit": True})
    cl = svc.create_cluster(ns, {"cluster_name": "topics", "collection_ids": ["notes_c"], "feature_uri": URI,
                                 "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    run = svc.execute_cluster(ns, cl["cluster_id"])
    out = ns.find("collections", "topics")
    rows = ns.rows("collections", out["collection_id"])
    cents = [r for r in rows if r["is_centroid"]]
    assert len(cents) == 2 and sum(r["member_count"] for r in cents) == 12 and run["output_collection_id"] == out["collection_id"]
    # the output collection is derived: exported as .mvs, but not declared in the manifest
    import yaml

    m = yaml.safe_load(svc.export_manifest(ns, seed=False))
    assert "topics" not in [c["name"] for c in m["collections"]] and [x["name"] for x in m["clusters"]] == ["topics"]
    assert "topics" in integrity.of_namespace(ns, system=True)["collections"]
    svc.create_retriever(ns, {"retriever_name": "nearest_topic", "collection_identifiers": ["topics"],
                              "input_schema": {"query": {"type": "text"}},
                              "stages": [{"stage_name": "s", "stage_id": "feature_search", "stage_type": "filter",
                                          "parameters": {"final_top_k": 1, "searches": [{"feature_uri": URI, "top_k": 5,
                                                         "query": {"input_mode": "text", "value": "{{INPUT.query}}"}}]}},
                                         {"stage_name": "c", "stage_id": "attribute_filter", "stage_type": "filter",
                                          "parameters": {"field": "is_centroid", "operator": "eq", "value": True}}]})
    tax = svc.create_taxonomy(ns, {"taxonomy_name": "topic", "config": {
        "taxonomy_type": "flat", "retriever_id": "nearest_topic", "top_k": 1,
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "topics", "enrichment_fields": [{"field_path": "cluster_label"}]}}})
    c = ns.find("collections", "notes_c")
    c["taxonomy_applications"] = [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]
    ns.put("collections", c)
    svc.create_objects(ns, "notes", [{"text": "a puppy learning to sit"}])
    svc.create_batch(ns, "notes", {"auto_submit": True})
    new = [d for d in ns.rows("collections", c["collection_id"]) if d.get("text") == "a puppy learning to sit"][0]
    pre = "_taxonomy_" + tax["taxonomy_id"][4:].lower() + "_"
    dog_cluster = next(r["cluster_label"] for r in rows if not r["is_centroid"] and "dogs" in
                       next(d for d in ns.rows("collections", c["collection_id"]) if d["document_id"] == r["source_document_id"])["text"])
    assert new["_internal"][pre + "label"] == dog_cluster
