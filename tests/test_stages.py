"""Every stage that needs no model provider, run on small fixtures and checked by hand, plus a multi-tier
decomposition (a layer cut from another layer) searched by a multi-stage retriever."""

import json
import shutil

import pytest
import yaml

import minipeek
from minipeek import catalog
from minipeek.stages import STAGES, Ctx, StageError, render
from conftest import EXAMPLES

DOCS = [
    {"document_id": "d1", "collection_id": "c", "root_object_id": "o1", "source_object_id": "o1", "score": 0.9, "content": "red fox jumps",
     "brand": "Acme", "price": 10, "created": "2026-12-01T10:00:00Z", "tags": ["a", "b"], "_vectors": {"v": [1.0, 0.0]}},
    {"document_id": "d2", "collection_id": "c", "root_object_id": "o1", "source_object_id": "o1", "score": 0.7, "content": "red fox jumps",
     "brand": "acme", "price": 30, "created": "2026-12-02T10:00:00Z", "tags": [], "_vectors": {"v": [0.9, 0.1]}},
    {"document_id": "d3", "collection_id": "c", "root_object_id": "o2", "source_object_id": "o2", "score": 0.4, "content": "blue whale sings",
     "brand": "Beta", "price": 20, "created": "2026-12-09T10:00:00Z", "tags": ["c"], "_vectors": {"v": [0.0, 1.0]}},
]


class FakeNs:
    def rows(self, *_):
        return []

    def find(self, *_):
        return None

    def all_documents(self):
        return DOCS


def run(stage, params, docs=None, inputs=None):
    ctx = Ctx(FakeNs(), {}, inputs or {"query": "red fox"}, [])
    ctx.first = False
    # as the service runs a stage: Mixpeek's defaults filled in, then {{INPUT.x}} rendered
    p = render(catalog.resolve(stage, params), ctx.inputs)
    return STAGES[stage]([dict(d) for d in (DOCS if docs is None else docs)], p, ctx), ctx


def ids(docs):
    return [d["document_id"] for d in docs]


def test_filters_and_sorts():
    assert ids(run("attribute_filter", {"field": "brand", "operator": "eq", "value": "acme", "case_insensitive": True})[0]) == ["d1", "d2"]
    assert ids(run("attribute_filter", {"conditions": {"OR": [{"field": "price", "operator": "gte", "value": 25},
                                                               {"field": "tags", "operator": "eq", "value": "c"}]}})[0]) == ["d2", "d3"]
    assert ids(run("sort_attribute", {"field": "price", "direction": "asc"})[0]) == ["d1", "d3", "d2"]
    boosted = run("sort_attribute", {"score_boosts": [{"function": "match", "weight": 1.0,
                                                       "condition": {"field": "brand", "operator": "eq", "value": "Beta"}}]})[0]
    assert ids(boosted)[0] == "d3" and boosted[0]["score"] == pytest.approx(1.4)
    assert ids(run("sort_relevance", {"direction": "asc"})[0]) == ["d3", "d2", "d1"]
    n = run("score_normalize", {"method": "min_max"})[0]
    assert [round(d["score"], 3) for d in n] == [1.0, 0.6, 0.0]
    sm = run("score_normalize", {"method": "softmax", "output_field": "scores.p"})[0]
    assert sum(d["scores"]["p"] for d in sm) == pytest.approx(1.0) and sm[0]["score"] == 0.9


def test_reduces():
    assert ids(run("limit", {"limit": 2, "offset": 1})[0]) == ["d2", "d3"]
    assert ids(run("score_threshold", {"min_score": 0.7})[0]) == ["d1", "d2"]
    assert ids(run("score_threshold", {"min_score": 0.7, "comparison": "gt"})[0]) == ["d1"]
    assert ids(run("group_by", {"group_by_field": "root_object_id", "max_per_group": 1})[0]) == ["d1", "d3"]
    assert ids(run("group_by", {"group_by_field": "root_object_id", "output_mode": "first"})[0]) == ["d1", "d3"]
    assert ids(run("deduplicate", {"strategy": "field", "fields": ["content"]})[0]) == ["d1", "d3"]
    assert ids(run("deduplicate", {"strategy": "content", "similarity_threshold": 0.9, "keep": "last"})[0]) == ["d2", "d3"]
    s = run("sample", {"count": 2, "seed": 7, "preserve_top_k": 1})[0]
    assert len(s) == 2 and s[0]["document_id"] == "d1" and all(x["_sampled"] for x in s)
    docs, ctx = run("aggregate", {"aggregations": [{"function": "avg", "field": "price"}, {"function": "count"}], "group_by": "root_object_id"})
    assert docs == [] and {r["root_object_id"]: r["avg_price"] for r in ctx.meta["aggregations"]} == {"o1": 20.0, "o2": 20.0}
    groups = run("aggregate", {"aggregations": [{"function": "sum", "field": "price"}], "emit_groups": True})[0]
    assert groups[0]["sum_price"] == 60 and groups[0]["document_id"] == "grp_all"
    _, ctx = run("temporal", {"time_field": "created", "window": "week", "aggregations": [{"function": "count"}]})
    assert [w["count"] for w in ctx.meta["windows"]] == [2, 1]
    m = run("moment_group", {"parent_field": "root_object_id", "time_field": "chunks"},
            [{**DOCS[0], "start_time": 1.0, "end_time": 2.0}, {**DOCS[1], "start_time": 2.5, "end_time": 4.0}])[0]
    assert len(m) == 1 and m[0]["moments"][0]["start_ms"] == 1000 and m[0]["moments"][0]["end_ms"] == 4000
    cl = run("cluster", {"algorithm": "kmeans", "n_clusters": 2})[0]
    assert sorted(c["member_count"] for c in cl) == [1, 2] and all(c["_is_cluster_output"] for c in cl)
    lab = run("cluster", {"algorithm": "kmeans", "n_clusters": 2, "output_mode": "labeled"})[0]
    assert lab[0]["cluster_id"] == lab[1]["cluster_id"] != lab[2]["cluster_id"]


def test_reorders():
    mm = run("mmr", {"lambda_": 0.5, "top_k": 3})[0]
    assert ids(mm) == ["d1", "d3", "d2"] and mm[0]["mmr_rank"] == 0  # the near-duplicate d2 falls behind d3
    rr, ctx = run("rerank", {"query": "blue whale", "document_field": "content"})
    assert ids(rr)[0] == "d3" and "scores" in rr[0]
    # as Mixpeek reads them: a candidate with no text under the field leaves, `text` stands in for the default
    # `content`, and a window where none has text is refused
    mixed = [{"document_id": "img", "title": "blue whale photo"}, {"document_id": "t1", "text": "a blue whale"},
             {"document_id": "t2", "text": "red fox"}]
    rr, ctx = run("rerank", {"query": "blue whale"}, mixed)
    assert ids(rr) == ["t1", "t2"] and any("left the results" in w for w in ctx.warnings)
    with pytest.raises(ValueError, match="none carry the field 'text'"):
        run("rerank", {"query": "blue whale", "document_field": "text", "max_candidates": 1}, mixed)
    ms = run("maxsim_rerank", {"feature_uri": "mixpeek://x@v1/v", "query_vectors": [[0.0, 1.0]]})[0]
    assert ids(ms)[0] == "d3"


def test_applies():
    u = run("unwind", {"field": "tags", "include_array_index": "i"})[0]
    assert [(d["document_id"], d["tags"], d["i"]) for d in u] == [("d1", "a", 0), ("d1", "b", 1), ("d3", "c", 0)]
    assert len(run("unwind", {"field": "tags", "preserve_null_and_empty": True})[0]) == 4
    j = run("json_transform", {"template": '{"document_id": "{{ DOC.document_id }}", "p2": {{ DOC.price * 2 }}}'})[0]
    assert j[0] == {"document_id": "d1", "p2": 20}
    rag = run("rag_prepare", {"max_tokens": 10})[0]
    assert rag[0]["document_id"] == "rag_context" and rag[0]["citations"][0]["document_id"] == "d1"
    cc = run("cross_compare", {"reference_collection_id": "refs", "reference_texts": ["red fox jumps"], "output_mode": "enrich",
                               "match_tiers": [{"type": "exact"}, {"type": "fuzzy", "threshold": 0.6}]})[0]
    assert cc[0]["comparison_results"][0]["match_tier"] == "exact"
    assert cc[2]["comparison_results"][0]["label"] == "no_match"


def test_code_execution_runs_locally_with_a_timeout():
    out = run("code_execution", {"code": "result = [{'words': len(d['content'].split())} for d in documents]"})[0]
    assert [d["payload"]["computed"]["words"] for d in out] == [3, 3, 3]
    with pytest.raises(StageError):
        run("code_execution", {"code": "import time\ntime.sleep(5)\nresult = []", "timeout_ms": 300, "on_error": "raise"})
    kept, ctx = run("code_execution", {"code": "result = [1]"})  # wrong length: skipped, documents unchanged, warned
    assert ids(kept) == ["d1", "d2", "d3"] and ctx.warnings


def test_sql_lookup_reads_a_local_database(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    db = tmp_path / "shop.duckdb"
    con = duckdb.connect(str(db))
    con.execute("create table brands(name text, country text)")
    con.execute("insert into brands values ('Acme', 'US'), ('Beta', 'DE')")
    con.close()
    monkeypatch.setenv("MINIPEEK_SQL_SHOP", str(db))
    out = run("sql_lookup", {"connection_id": "shop", "query": "select country from brands where name = $b",
                             "parameters": {"b": "{{DOC.brand}}"}})[0]
    assert [ (d["sql_result"] or {}).get("country") for d in out] == ["US", None, "DE"]


def test_model_stages_refuse_without_a_provider():
    for stage, p in [("llm_enrich", {"prompt": "x"}), ("llm_filter", {"criteria": "x"}), ("summarize", {}),
                     ("agentic_enrich", {"system_prompt": "x", "output_schema": {"type": "object"}})]:
        with pytest.raises(StageError, match="provider|GEMINI|OPENAI"):
            run(stage, p, DOCS[:1])
    with pytest.raises(StageError, match="marketplace"):
        run("subscribed_listing", {"listing": "x", "input_map": {}})


def test_every_mixpeek_stage_id_is_registered():
    cat = json.load(open(EXAMPLES.parent / "minipeek" / "contract" / "stage_catalog.json"))
    assert {s["stage_id"] for s in cat["stages"]} <= set(STAGES)


def test_multi_tier_decomposition_and_multi_stage_retrieval(home, videos):
    m = yaml.safe_load((EXAMPLES / "ads.manifest.yaml").read_text())
    # tier 2: each scene cut again into 1 s windows, so a window's lineage runs window -> scene -> ad
    m["collections"].append({"name": "scene_windows", "namespace": "${{ params.namespace }}", "source": {"type": "collection", "collection": "ad_scenes"},
                             "feature_extractor": {"feature_extractor_name": "multimodal_extractor", "version": "v1",
                                                   "field_passthrough": [{"source_path": "asset_id"}],
                                                   "parameters": {"split_method": "time", "time_split_interval": 1, "run_multimodal_embedding": True}}})
    m["retrievers"].append({"name": "windows_to_ads", "namespace": "${{ params.namespace }}", "collections": ["scene_windows"],
                            "input_schema": {"query": {"type": "text"}},
                            "stages": [
                                {"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter", "parameters": {"searches": [
                                    {"feature_uri": "mixpeek://multimodal_extractor@v1/vertex_multimodal_embedding",
                                     "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50}], "final_top_k": 50}},
                                {"stage_name": "late_only", "stage_id": "attribute_filter", "stage_type": "filter",
                                 "parameters": {"field": "start_time", "operator": "gte", "value": 3}},
                                {"stage_name": "one_per_ad", "stage_id": "group_by", "stage_type": "reduce",
                                 "parameters": {"group_by_field": "root_object_id", "max_per_group": 1}},
                                {"stage_name": "to_ad", "stage_id": "traverse_edge", "stage_type": "apply",
                                 "parameters": {"follow": "lineage", "target_collection_id": "ad_scenes", "include_evidence": True}},
                                {"stage_name": "rank", "stage_id": "sort_attribute", "stage_type": "sort", "parameters": {"field": "asset_id", "direction": "asc"}}]})
    m["seed"] = [{"bucket": "ads", "objects": [{"blobs": {"video": str(videos[0])}, "asset_id": "A", "title": "a"},
                                               {"blobs": {"video": str(videos[1])}, "asset_id": "B", "title": "b"}]}]
    svc = minipeek.local()
    r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
    assert r["success"], r["errors"]
    b = [x for x in r["seed_batches"] if not x["bucket"].endswith("-labels")][0]
    assert b["documents_written"]["scene_windows"] == 15  # A: 3+3, B: 3+3+3 one-second windows
    ns = svc.ns("ads-demo")
    scenes = {d["document_id"]: d for d in ns.rows("collections", "ad_scenes")}
    for w in ns.rows("collections", "scene_windows"):
        parent = scenes[w["source_document_id"]]
        assert w["root_object_id"] == parent["root_object_id"]
        assert parent["start_time"] <= w["start_time"] < parent["end_time"]  # the window keeps the ad's clock
    out = svc.execute(ns, "windows_to_ads", {"inputs": {"query": "a white screen"}})
    assert [d["asset_id"] for d in out["documents"]] == ["A", "B"]
    st = out["stage_statistics"]["stages"]
    assert st["find"]["output_count"] == 15 and st["late_only"]["output_count"] == 9 and st["one_per_ad"]["output_count"] == 2
    assert out["documents"][0]["_evidence"][0]["relation"] == "lineage"
    assert shutil.which("ffmpeg")


def test_grouped_multi_vector_search_is_refused_as_mixpeek_refuses_it():
    two = [{"feature_uri": "mixpeek://x@v1/v", "query": {"input_mode": "vector", "value": [1.0, 0.0]}},
           {"feature_uri": "mixpeek://x@v1/v", "query": {"input_mode": "vector", "value": [0.0, 1.0]}}]
    with pytest.raises(StageError, match="Multi-vector .hybrid. grouped search is not yet supported"):
        run("feature_search", {"searches": two, "group_by": {"field": "brand"}})
    out, _ = run("feature_search", {"searches": two[:1], "group_by": {"field": "root_object_id"}})
    assert ids(out) == ["d1", "d3"]


def test_lexical_search_is_bm25_and_fuses_with_dense():
    docs = [dict(d) for d in DOCS]
    lex = {"feature_uri": "mixpeek://x@v1/v", "lexical": True, "query": {"input_mode": "text", "value": "whale"}}
    out, _ = run("feature_search", {"searches": [lex]}, docs)
    assert ids(out) == ["d3"]  # only documents holding a query term come back
    out, _ = run("feature_search", {"searches": [{**lex, "query": {"input_mode": "text", "value": "red fox"}}]}, docs)
    assert ids(out)[:2] in (["d1", "d2"], ["d2", "d1"]) and "d3" not in ids(out)
    out, _ = run("feature_search", {"searches": [{**lex, "lexical_field": "brand", "query": {"input_mode": "text", "value": "beta"}}]}, docs)
    assert ids(out) == ["d3"]
    dense = {"feature_uri": "mixpeek://x@v1/v", "query": {"input_mode": "vector", "value": [0.0, 1.0]}}
    out, _ = run("feature_search", {"searches": [dense, {**lex, "query": {"input_mode": "text", "value": "red fox"}}]}, docs)
    assert set(ids(out)) == {"d1", "d2", "d3"}
    with pytest.raises(StageError, match="lexical_field"):
        run("feature_search", {"searches": [{**dense, "lexical_field": "brand"}]}, docs)


def test_a_feature_no_document_carries_is_named_not_answered_empty():
    """A template's gemini-embedding-2 search answered 200 with 0 results and no warning, read as "nothing
    matched". When the collections hold documents and none carries the feature's vector, the search says so."""
    q = {"input_mode": "vector", "value": [1.0, 0.0]}
    docs, ctx = run("feature_search", {"searches": [
        {"feature_uri": "mixpeek://multimodal_extractor@v2/gemini-embedding-2", "query": q, "top_k": 5}]})
    assert docs == []
    assert any("gemini-embedding-2" in w and "did not embed" in w for w in ctx.warnings), ctx.warnings
    # Control: a feature the documents carry answers and adds no warning.
    docs, ctx = run("feature_search", {"searches": [{"feature_uri": "mixpeek://x@v1/v", "query": q, "top_k": 5}]})
    assert ids(docs)[0] == "d1" and not ctx.warnings


def test_json_transform_compiles_a_template_once():
    """A learned flag's json_transform template takes ~180 ms to compile and well under 1 ms to render; compiling it
    per request put a customer's playlist read at 80 ms p50 against a 30 ms target. The compiled template is reused."""
    from minipeek import stages_all
    stages_all._template.cache_clear()
    p = {"template": '{"document_id": "{{ DOC.document_id }}", "n": {{ DOC.n + 1 }}}'}
    for n in range(3):
        out = stages_all.json_transform([{"document_id": "d", "n": n}], p, Ctx(None, {}, {}, []))
        assert out[0]["n"] == n + 1
    info = stages_all._template.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_an_index_that_cannot_read_the_query_sits_out_and_says_so_but_a_model_that_failed_stops_the_search(monkeypatch):
    """A face index given a picture with no face sits the search out, and the result names it. A model that could not
    load is not that case: dropping its index would change the ranking with nothing to show for it. It raised a plain
    ValueError (a library's version check), which used to be swallowed the same way."""
    from minipeek import stages
    from minipeek.faces import FaceError

    real = stages._query_vec
    two = [{"feature_uri": "mixpeek://x@v1/v", "query": {"input_mode": "vector", "value": [1.0, 0.0]}},
           {"feature_uri": "mixpeek://faces@v1/f", "query": {"input_mode": "vector", "value": [1.0, 0.0]}}]

    def no_face(q, out, ctx):
        if out == "f":
            raise FaceError("no face found in the query image")
        return real(q, out, ctx)

    monkeypatch.setattr(stages, "_query_vec", no_face)
    out, ctx = run("feature_search", {"searches": two})
    assert ids(out) and any("faces@v1/f sat this query out: no face found" in w for w in ctx.warnings)

    def cannot_load(q, out, ctx):
        if out == "f":
            raise ValueError("Due to a serious vulnerability issue in `torch.load` ... upgrade torch to at least v2.6")
        return real(q, out, ctx)

    monkeypatch.setattr(stages, "_query_vec", cannot_load)
    with pytest.raises(StageError, match="faces@v1/f: the query could not be embedded, so this search did not run"):
        run("feature_search", {"searches": two})
