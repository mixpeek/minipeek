"""The learned flag on real minipeek primitives (mxp-presales' review of fccf6b0): each signal is a flat taxonomy over
its OWN collection, so assignment ids differ across signals and agreement must compare a shared key (the vid lists the
taxonomies' append enrichment writes); the IAB match compares the article's label with the top video's (the rank
taxonomy's replace enrichment). Then the read path, existing stages only: the article document, json_transform
(p_match), score_threshold, unwind the ranked vids, document_enrich from the videos collection."""
from minipeek import flag
from minipeek.service import Service

URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"


def _ret(name, col):
    return (f"- {{name: {name}, namespace: tx, collections: [{col}], input_schema: {{query: {{type: text}}}}, stages: "
            f"[{{stage_name: s, stage_id: feature_search, stage_type: filter, parameters: {{final_top_k: 5, searches: "
            f"[{{feature_uri: '{URI}', query: {{input_mode: text, value: '{{{{INPUT.query}}}}'}}, top_k: 5}}]}}}}]}}\n")


M = """version: '1.0'
namespaces: [{name: tx, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets:
- {name: videos, namespace: tx, schema: {properties: {title: {type: text}, vid: {type: text}, iab1: {type: text}}}}
- {name: articles, namespace: tx, schema: {properties: {text: {type: text}, url: {type: text}, iab1: {type: text}}}}
collections:
- {name: meta, namespace: tx, source: {type: bucket, bucket: videos}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: title}, field_passthrough: [{source_path: title}, {source_path: vid}, {source_path: iab1}]}}
- {name: speech, namespace: tx, source: {type: bucket, bucket: videos}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: title}, field_passthrough: [{source_path: vid}]}}
retrievers:
""" + _ret("by_meta", "meta") + _ret("by_speech", "speech")

VIDEOS = [("v1", "dog training tips", "pets"), ("v2", "stock market news", "finance"), ("v3", "cooking pasta", "food")]


def test_shared_keys_iab_match_and_the_read_path(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"vid": v, "title": t, "iab1": i} for v, t, i in VIDEOS])
    svc.create_batch(ns, "videos", {"auto_submit": True})

    def tax(name, ret, col, enrich):
        return svc.create_taxonomy(ns, {"taxonomy_name": name, "config": {
            "taxonomy_type": "flat", "retriever_id": ret, "top_k": 3,
            "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
            "source_collection": {"collection_id": col, "enrichment_fields": enrich}}})["taxonomy_id"]

    t_rank = tax("rank", "by_meta", "meta", [{"field_path": "vid", "target_field": "rank_vids", "merge_mode": "append"},
                                              {"field_path": "iab1", "target_field": "top_iab1"}])
    t_sp = tax("sp", "by_speech", "speech", [{"field_path": "vid", "target_field": "sp_vids", "merge_mode": "append"}])
    svc.create_collection(ns, {"collection_name": "arts", "source": {"type": "bucket", "bucket": "articles"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                               "taxonomy_applications": [{"taxonomy_id": t, "execution_mode": "materialize"} for t in (t_rank, t_sp)]})
    svc.create_objects(ns, "articles", [{"text": "how to train your dog", "url": "a1", "iab1": "pets"}])
    svc.create_batch(ns, "articles", {"auto_submit": True})
    [doc] = svc.list_documents(ns, "arts", {"limit": 5})["results"]
    pr, ps = t_rank[4:].lower(), t_sp[4:].lower()
    assert doc["rank_vids"][0] == "v1" and doc["sp_vids"][0] == "v1" and doc["top_iab1"] == "pets"
    # the bug the review found: assignment ids are each collection's own document ids, so they never agree
    assert flag.assignments(doc, pr)[0]["id"] != flag.assignments(doc, ps)[0]["id"]
    assert flag.features(doc, pr, [ps])[f"{ps}.agrees"] == 0.0
    keys = {pr: "rank_vids", ps: "sp_vids"}
    spec = {"rank": pr, "signals": [ps], "rerankers": [], "fields": [], "matches": [["iab1", "top_iab1"]], "keys": keys}
    f = flag.features(doc, pr, [ps], [], [], [("iab1", "top_iab1")], keys)
    assert f[f"{ps}.agrees"] == 1.0 and f["agree_count"] == 1 and f["match:iab1=top_iab1"] == 1.0
    assert f[f"{ps}.top_minus_max"] == 0.0

    names = list(f)
    model = {"spec": spec, "features": names, "mean": [0.0] * len(names), "sd": [1.0] * len(names),
             "weights": [0.0] * len(names), "intercept": 0.0, "cutoff": 0.5}
    model["weights"][names.index("agree_count")] = 2.0  # p_match = sigmoid(2 * agree_count) = 0.88 here
    st = flag.stages(model)
    read = [{"stage_name": "article", "stage_id": "attribute_filter", "stage_type": "filter",
             "parameters": {"field": "url", "operator": "eq", "value": "{{INPUT.url}}"}}, *st,
            {"stage_name": "candidates", "stage_id": "unwind", "stage_type": "apply",
             "parameters": {"field": "rank_vids", "output_field": "vid", "include_array_index": "rank"}},
            {"stage_name": "videos", "stage_id": "document_enrich", "stage_type": "enrich",
             "parameters": {"target_collection_id": "meta", "source_field": "vid", "target_field": "vid",
                            "fields_to_merge": ["title"], "strategy": "join"}}]
    svc.create_retriever(ns, {"retriever_name": "playlist", "collection_identifiers": ["arts"], "stages": read,
                              "input_schema": {"url": {"type": "string"}}})
    out = svc.execute(ns, "playlist", {"inputs": {"url": "a1"}})["documents"]
    # a bare condition under conditions is refused, as Mixpeek refuses it
    import pytest

    from minipeek.service import ApiError

    with pytest.raises(ApiError, match="LogicalOperator"):
        svc.create_retriever(ns, {"retriever_name": "bad", "collection_identifiers": ["arts"], "stages": [
            {"stage_name": "a", "stage_id": "attribute_filter", "stage_type": "filter",
             "parameters": {"conditions": {"field": "url", "operator": "eq", "value": "x"}}}]})
    assert [d["vid"] for d in out][:1] == ["v1"] and out[0]["title"] == "dog training tips"
    assert abs(out[0]["p_match"] - 1 / (1 + 2.718281828459045 ** -2)) < 1e-9 and len(out) == 3
    # the flag drops the article (no candidates served) when the cutoff is above p_match
    model["cutoff"] = 0.95
    svc.create_retriever(ns, {"retriever_name": "playlist2", "collection_identifiers": ["arts"],
                              "stages": [read[0], *flag.stages(model), *read[3:]], "input_schema": {"url": {"type": "string"}}})
    assert svc.execute(ns, "playlist2", {"inputs": {"url": "a1"}})["documents"] == []


def test_seed_rules_and_taxonomy_names_match_mixpeek(home):
    import pytest
    import yaml

    from minipeek.service import ApiError

    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"vid": v, "title": t, "iab1": i} for v, t, i in VIDEOS])
    # export: a text property's value goes under texts (Mixpeek refuses flat fields alone on a bucket with text)
    m = yaml.safe_load(svc.export_manifest(ns))
    objs = next(s for s in m["seed"] if s["bucket"] == "videos")["objects"]
    assert all(set(o["texts"]) == {"title", "vid", "iab1"} for o in objs)
    # apply refuses the flat form before creating anything, as Mixpeek's manifest check does
    bad = M.replace("namespaces: [{name: tx", "namespaces: [{name: tx2").replace("namespace: tx,", "namespace: tx2,") + \
        "seed:\n- {bucket: videos, namespace: tx2, objects: [{title: dog, vid: v9, iab1: pets}]}\n"
    with pytest.raises(ApiError, match="inline text under texts"):
        svc.apply_manifest(bad)
    # a taxonomy names its retriever and source collection by name; they are stored as ids
    t = svc.create_taxonomy(ns, {"taxonomy_name": "byname", "config": {"taxonomy_type": "flat", "retriever_id": "by_meta",
                                                                       "source_collection": {"collection_id": "meta"}}})
    assert t["config"]["retriever_id"].startswith("ret_") and t["config"]["source_collection"]["collection_id"].startswith("col_")
    with pytest.raises(ApiError):
        svc.create_taxonomy(ns, {"taxonomy_name": "missing", "config": {"retriever_id": "nope"}})


def test_a_taxonomy_stores_its_retrievers_final_scores(home):
    """As Mixpeek Cloud does (measured 12-09, scripts/cloud_taxonomy_rerank_check.py): a flat taxonomy runs its whole
    retriever, and with a rerank stage writing score_field: score the stored assignments carry the reranker's scores
    in its order, equal to the retriever run directly."""
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"vid": v, "title": t, "iab1": i} for v, t, i in VIDEOS])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    stages = [{"stage_name": "s", "stage_id": "feature_search", "stage_type": "filter", "parameters": {
        "final_top_k": 5, "searches": [{"feature_uri": URI, "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 5}]}},
              {"stage_name": "rr", "stage_id": "rerank", "stage_type": "sort", "parameters": {
                  "inference_name": "BAAI__bge_reranker_v2_m3", "query": "{{INPUT.query}}", "document_field": "title",
                  "score_field": "score"}}]
    r = svc.create_retriever(ns, {"retriever_name": "rr", "collection_identifiers": ["meta"], "stages": stages,
                                  "input_schema": {"query": {"type": "string"}}})
    t = svc.create_taxonomy(ns, {"taxonomy_name": "m", "config": {
        "taxonomy_type": "flat", "retriever_id": r["retriever_id"], "top_k": 3,
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "meta", "enrichment_fields": [{"field_path": "vid", "target_field": "rv", "merge_mode": "append"}]}}})
    svc.create_collection(ns, {"collection_name": "arts", "source": {"type": "bucket", "bucket": "articles"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                               "taxonomy_applications": [{"taxonomy_id": t["taxonomy_id"], "execution_mode": "materialize"}]})
    text = "how to train your dog"
    svc.create_objects(ns, "articles", [{"text": text, "url": "a1", "iab1": "pets"}])
    svc.create_batch(ns, "articles", {"auto_submit": True})
    [doc] = svc.list_documents(ns, "arts", {"limit": 5})["results"]
    a = flag.assignments(doc, t["taxonomy_id"][4:].lower())
    direct = svc.execute(ns, "rr", {"inputs": {"query": text}})["documents"][:3]
    assert [round(x["score"], 6) for x in a] == [round(d["score"], 6) for d in direct]
    assert doc["rv"] == [d["vid"] for d in direct]


def test_a_lexical_only_search_needs_no_feature_uri(home):
    """As Mixpeek (MF-5281, 08b880d28b8): a feature_search whose only search is lexical names no feature_uri, and
    manifest apply accepts it."""
    svc = Service()
    r = svc.apply_manifest("""version: '1.0'
namespaces: [{name: lx}]
buckets: [{name: b, namespace: lx, schema: {properties: {text: {type: string}}}}]
collections: [{name: c, namespace: lx, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}]
retrievers:
- {name: lex, namespace: lx, collections: [c], input_schema: {query: {type: string}}, stages: [{stage_name: s,
   stage_id: feature_search, stage_type: filter, parameters: {final_top_k: 5, searches: [{lexical: true, lexical_field: text,
   query: {input_mode: text, value: "{{INPUT.query}}"}, top_k: 5}]}}]}
""")
    assert r["success"] and not r.get("errors")
    ns = svc.ns("lx")
    svc.create_objects(ns, "b", [{"text": t} for t in ("red apple pie", "green apple", "blue car")])
    svc.create_batch(ns, "b", {"auto_submit": True})
    got = [d["text"] for d in svc.execute(ns, "lex", {"inputs": {"query": "apple"}})["documents"]]
    assert sorted(got) == ["green apple", "red apple pie"]
