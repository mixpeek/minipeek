"""explore with criteria models: none (minipeek/explore_zero.py): the climb never runs a model, and says so."""
import json

import pytest
import yaml

from minipeek import explore_zero as Z
from minipeek.explore import explore, parse_criteria
from minipeek.service import ApiError, Service

ROWS = [
    {"key": "m:minilm", "kind": "model", "runnable": True, "size_mb": 91.0, "cpu_ok": True,
     "card": "MiniLM small fast english text embedding sentences cpu", "name_text": "MiniLM text embedder",
     "task_text": "embedding text sentences vectors"},
    {"key": "m:e5", "kind": "model", "runnable": True, "size_mb": 1120.0, "cpu_ok": True,
     "card": "E5 multilingual text embedding transcripts documents many languages", "name_text": "Multilingual E5 large",
     "task_text": "embedding text multilingual vectors"},
    {"key": "m:siglip", "kind": "model", "runnable": True, "size_mb": 813.0, "cpu_ok": True,
     "card": "SigLIP image embedding photos products visual search text to image", "name_text": "SigLIP base image",
     "task_text": "embedding image photos vectors"},
    {"key": "m:whisper", "kind": "model", "runnable": True, "size_mb": 1618.0, "cpu_ok": False,
     "card": "Whisper speech to text transcription audio podcasts calls", "name_text": "Whisper large v3 turbo",
     "task_text": "transcription audio speech"},
    {"key": "m:yolo", "kind": "model", "runnable": False, "size_mb": 50.0, "cpu_ok": True,
     "card": "YOLO object detection boxes photos fast", "name_text": "YOLO detector",
     "task_text": "detection image boxes objects"},
    {"key": "m:dfine", "kind": "model", "runnable": True, "size_mb": 126.0, "cpu_ok": True,
     "card": "D-FINE object detection boxes photos real time", "name_text": "D-FINE detector",
     "task_text": "detection image boxes objects"},
    {"key": "s:limit", "kind": "stage", "runnable": True, "size_mb": None, "cpu_ok": True,
     "card": "limit stage truncate results to a maximum count top k", "name_text": "limit stage",
     "task_text": "reduce truncate results"},
    {"key": "s:group_by", "kind": "stage", "runnable": True, "size_mb": None, "cpu_ok": True,
     "card": "group_by stage one result per video or product group documents by field", "name_text": "group by stage",
     "task_text": "reduce group documents"},
]
QS = [
    {"q": "small text embedding for cpu", "expect": ["m:minilm"], "inputs": {"max_size_mb": 200}, "family": "size"},
    {"q": "multilingual text embedding", "expect": ["m:e5"], "family": "task"},
    {"q": "embed product photos", "expect": ["m:siglip"], "family": "task"},
    {"q": "transcribe podcasts", "expect": ["m:whisper"], "family": "task"},
    {"q": "object detection boxes", "expect": ["m:dfine"], "family": "task"},
    {"q": "detect objects in photos", "expect": ["m:dfine"], "family": "task"},
    {"q": "keep the top results only", "expect": ["s:limit"], "inputs": {"kind": "stage"}, "family": "stage"},
    {"q": "one result per product", "expect": ["s:group_by"], "inputs": {"kind": "stage"}, "family": "stage"},
    {"q": "speech to text", "expect": ["m:whisper"], "family": "task"},
]


def test_plain_words_and_dict_ask_for_no_models():
    assert parse_criteria("no models, zero cost")["models"] == "none"
    assert parse_criteria("must not need ray serve: no ray serve")["models"] == "none"
    assert parse_criteria({"models": "none"})["models"] == "none"
    assert parse_criteria("favor recall")["models"] is None
    with pytest.raises(ValueError):
        parse_criteria({"models": "some"})


def test_models_used_names_every_way_a_manifest_costs_inference():
    m = {"namespaces": [{"name": "n", "feature_extractors": [{"name": "text_extractor"}]}],
         "collections": [{"name": "c", "feature_extractor": {"feature_extractor_name": "text_extractor"}}],
         "retrievers": [{"name": "r", "stages": [
             {"stage_name": "s", "stage_id": "feature_search", "parameters": {"searches": [{"feature_uri": "mixpeek://text_extractor@v1/e5"}]}},
             {"stage_name": "rr", "stage_id": "rerank", "parameters": {}},
             {"stage_name": "nl", "stage_id": "attribute_filter", "parameters": {"natural_language": "cheap ones"}},
             {"stage_name": "sum", "stage_id": "summarize", "parameters": {}}]}]}
    used = " ".join(Z.models_used(m))
    for w in ("text_extractor", "dense search", "rerank", "natural language", "summarize"):
        assert w in used
    free = {"namespaces": [{"name": "n", "feature_extractors": [{"name": "passthrough_extractor"}]}],
            "collections": [{"name": "c", "feature_extractor": {"feature_extractor_name": "passthrough_extractor"}}],
            "retrievers": [{"name": "r", "stages": [
                {"stage_name": "s", "stage_id": "feature_search", "parameters": {"searches": [{"feature_uri": "bm25", "lexical": True}]}},
                {"stage_name": "f", "stage_id": "attribute_filter", "parameters": {"field": "x", "operator": "eq", "value": 1}},
                {"stage_name": "t", "stage_id": "json_transform", "parameters": {"template": "{}"}}]}]}
    assert Z.models_used(free) == []


def test_the_climb_runs_no_model_and_beats_its_baseline(home, tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    rec = explore(Service(), "find models and stages", str(rows), QS, name="zt", criteria="no models")
    assert rec["criteria"]["models"] == "none"
    assert rec["models_used"] == []
    m = yaml.safe_load(rec["manifest"])
    assert Z.models_used(m) == []
    assert {c["feature_extractor"]["feature_extractor_name"] for c in m["collections"]} == {"passthrough_extractor"}
    searches = m["retrievers"][0]["stages"][0]["parameters"]["searches"]
    assert searches and all(s["lexical"] for s in searches)
    # every variant the climb ran was checked first: none ran with a model
    assert all("refused" not in v for v in rec["variants"])
    tune_keys = ("hit3", "f2_5")
    assert tuple(rec["winner_tune"][k] for k in tune_keys) >= tuple(rec["baseline_tune"][k] for k in tune_keys)
    assert rec["filters"]["max_size_mb"] == ["size_mb", "lte"] and rec["filters"]["kind"] == ["kind", "eq"]


def test_a_variant_naming_a_model_is_refused(monkeypatch, home, tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    real = Z.manifest

    def with_rerank(*a, **k):
        m = real(*a, **k)
        if a[1].get("k") == 3:  # one neighbor sneaks in a cross-encoder
            m["retrievers"][0]["stages"].insert(1, {"stage_name": "rr", "stage_id": "rerank", "parameters": {}})
        return m
    monkeypatch.setattr(Z, "manifest", with_rerank)
    rec = Z.run(Service(), "g", str(rows), QS, name="zr", max_rounds=1)
    refused = [v for v in rec["variants"] if "refused" in v]
    assert refused and "rerank" in " ".join(refused[0]["refused"])


def test_run_if_skips_a_filter_and_a_missing_input_is_refused(home):
    svc = Service()
    m = Z.manifest("rif", {"arms": (("card", 1.0),), "fusion": "rrf", "filters": ("max_size_mb",), "fixed": ("runnable",),
                           "child": None, "k": 5, "shape": "short"},
                   ROWS, "key", Z.field_roles(ROWS, "key"), {"max_size_mb": ("size_mb", "lte")}, "g")
    assert svc.apply_manifest(yaml.safe_dump(m))["success"]
    ns = svc.ns("rif")
    all_ = svc.execute(ns, "search", {"inputs": {"query": "object detection boxes photos"}})
    got = [d["key"] for d in all_["documents"]]
    assert got[0] == "m:dfine" and "m:yolo" not in got  # yolo is not runnable; no size given, so no size filter
    assert all_["stage_statistics"]["stages"]["by_max_size_mb"]["skipped"] == "run_if"
    small = svc.execute(ns, "search", {"inputs": {"query": "text embedding", "max_size_mb": 200}})
    assert [d["key"] for d in small["documents"]] == ["m:minilm"]
    # json_transform keeps the document's id (MF-5282); execute adds what every retrieved document carries on Mixpeek
    execute_fields = {"_evidence", "score", "feature_uri", "edges", "vector_hydration_incomplete", "document_blobs"}
    assert set(small["documents"][0]) - execute_fields <= {"key", "kind", "subject_id", "name", "availability", "category",
                                                           "summary", "license", "size_mb", "cpu_ok", "commercial_use",
                                                           "document_id"}
    bad = yaml.safe_load(yaml.safe_dump(m))
    bad["retrievers"][0]["stages"][1].pop("run_if")
    bad["retrievers"][0]["name"] = "norunif"
    svc.apply_manifest(yaml.safe_dump(bad))
    with pytest.raises(ApiError) as e:
        svc.execute(ns, "norunif", {"inputs": {"query": "text"}})
    assert "max_size_mb" in str(e.value)
