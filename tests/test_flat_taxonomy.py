"""A flat taxonomy over a source collection, materialised at ingest with top_k: the fields Mixpeek writes
(engine/taxonomies/processors.materialized_assignment_fields), so write-time matching (the learned flag's score-list
features, 12-08) runs the same primitive locally and on Mixpeek."""
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: tx, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets:
- {name: videos, namespace: tx, schema: {properties: {title: {type: text}}}}
- {name: articles, namespace: tx, schema: {properties: {text: {type: text}}}}
collections:
- {name: vids, namespace: tx, source: {type: bucket, bucket: videos}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: title}, field_passthrough: [{source_path: title}]}}
retrievers:
- {name: match_videos, namespace: tx, collections: [vids], input_schema: {query: {type: text}}, stages: [{stage_name: s,
   stage_id: feature_search, stage_type: filter, parameters: {final_top_k: 10, searches: [{feature_uri:
   "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1", query: {input_mode: text, value: "{{INPUT.query}}"}, top_k: 10}]}}]}
"""


def test_a_flat_taxonomy_materialises_ranked_matches_at_ingest(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"title": t} for t in ("dog training tips", "stock market news", "cooking pasta")])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    tax = svc.create_taxonomy(ns, {"taxonomy_name": "video_match", "config": {
        "taxonomy_type": "flat", "retriever_id": "match_videos", "top_k": 3,
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "vids", "enrichment_fields": [{"field_path": "title"}]}}})
    svc.create_collection(ns, {"collection_name": "arts", "source": {"type": "bucket", "bucket": "articles"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                               "taxonomy_applications": [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]})
    svc.create_objects(ns, "articles", [{"text": "how to train your dog"}])
    svc.create_batch(ns, "articles", {"auto_submit": True})
    [doc] = svc.list_documents(ns, "arts", {"limit": 5, "return_vectors": False})["results"]
    it = doc["_internal"]
    pre = "_taxonomy_" + tax["taxonomy_id"][4:].lower() + "_"
    a = it[pre + "assignments"]
    assert len(a) == 3 and [x["score"] for x in a] == sorted([x["score"] for x in a], reverse=True)
    assert it[pre + "label"] == a[0]["label"] and it[pre + "score"] == a[0]["score"]
    # enrichment fields land at the document's top level, as Mixpeek merges them (replace: the best match's value)
    assert doc["title"] == "dog training tips"
