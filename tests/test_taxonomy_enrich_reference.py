"""taxonomy_enrich against a taxonomy whose nodes are a collection (a blocklist of faces, a set of example shots).
The stage used to return every document unchanged, so a blocklist check passed everything."""
from minipeek.service import Service
from test_flat_taxonomy import M


def _setup():
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"title": t} for t in ("dog training tips", "stock market news")])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    svc.create_taxonomy(ns, {"taxonomy_name": "video_match", "config": {
        "taxonomy_type": "flat", "retriever_id": "match_videos",
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "vids", "enrichment_fields": [{"field_path": "title"}]}}})
    svc.create_collection(ns, {"collection_name": "arts", "source": {"type": "bucket", "bucket": "articles"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                     "field_passthrough": [{"source_path": "text"}]}})
    svc.create_objects(ns, "articles", [{"text": "dog training tips"}, {"text": "quarterly tax form"}])
    svc.create_batch(ns, "articles", {"auto_submit": True})
    return svc, ns


def _run(svc, ns, **params):
    return svc.execute_adhoc(ns, {"collections": ["arts"], "stages": [
        {"stage_name": "all", "stage_id": "attribute_filter", "parameters": {"field": "text", "operator": "exists", "value": True}},
        {"stage_name": "match", "stage_id": "taxonomy_enrich", "parameters": {
            "taxonomy_id": "video_match", "top_k": 1,
            "fields": [{"field_path": "title", "target_field": "blocked_as", "merge_mode": "replace"}], **params}}]})["documents"]


def test_a_reference_collection_match_is_written_and_min_score_holds(home):
    svc, ns = _setup()
    near = {d["text"]: d.get("blocked_as") for d in _run(svc, ns, min_score=0.97)}
    assert near == {"dog training tips": "dog training tips", "quarterly tax form": None}
    assert all(d.get("blocked_as") for d in _run(svc, ns, min_score=0.0))


def test_when_skips_documents(home):
    svc, ns = _setup()
    docs = _run(svc, ns, min_score=0.0, when={"AND": [{"field": "text", "operator": "eq", "value": "quarterly tax form"}]})
    assert {d["text"]: bool(d.get("blocked_as")) for d in docs} == {"dog training tips": False, "quarterly tax form": True}
