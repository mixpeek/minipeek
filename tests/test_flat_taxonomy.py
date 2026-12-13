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


def test_an_export_reapplies_with_its_taxonomy_refs_and_extractors(home):
    """Training spec G16 and G17: the export writes a taxonomy's retriever and source collection by name (as Mixpeek's
    exporter does) and the manifest's extractors: block; applied as another namespace, the taxonomy resolves and runs,
    and a new process registers the extractor again from the namespace."""
    import yaml

    from minipeek import embed

    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"title": t} for t in ("dog training tips", "stock market news")])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    tax = svc.create_taxonomy(ns, {"taxonomy_name": "video_match", "config": {
        "taxonomy_type": "flat", "retriever_id": "match_videos", "top_k": 1,
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "vids", "enrichment_fields": [{"field_path": "title"}]}}})
    svc.create_collection(ns, {"collection_name": "arts", "source": {"type": "bucket", "bucket": "articles"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                               "taxonomy_applications": [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]})
    r = svc.apply_manifest("""version: '1.0'
namespaces: [{name: tx}]
extractors:
- {name: my_student, version: v1, namespace: tx, source: {huggingface: {repo: cross-encoder/ms-marco-MiniLM-L6-v2, task: score}}}
""")
    assert r["success"], r
    m = yaml.safe_load(svc.export_manifest(ns, seed=False))
    cfg = next(t for t in m["taxonomies"] if t["name"] == "video_match")["config"]
    assert cfg["retriever"] == "match_videos" and "retriever_id" not in cfg
    assert cfg["source_collection"]["collection"] == "vids" and "collection_id" not in cfg["source_collection"]
    assert [x["name"] for x in m["extractors"]] == ["my_student"]
    # into another namespace, and through a new process
    out = svc.apply_manifest(yaml.safe_dump(m), params={"namespace": "tx2"})
    assert out["success"], out["errors"]
    embed.HF_RERANKERS.pop("my_student_v1", None)
    fresh = Service(svc.store)
    ns2 = fresh.ns("tx2")
    assert "my_student_v1" in embed.HF_RERANKERS
    t2 = ns2.find("taxonomies", "video_match")
    assert t2["config"]["retriever_id"] == ns2.find("retrievers", "match_videos")["retriever_id"]
    assert ns2.find("collections", "arts")["taxonomy_applications"][0]["taxonomy_id"] == t2["taxonomy_id"]
