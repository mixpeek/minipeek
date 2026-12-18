"""A filter stage's pre_filters narrow what it searches, as on Mixpeek. They were accepted and never read, so a search
asking for ads at or above a return answered with every ad."""
import pytest
import yaml
from conftest import EXAMPLES

import minipeek

URI = "mixpeek://multimodal_extractor@v1/vertex_multimodal_embedding"
ROAS = {"field": "roas", "operator": "gte", "value": "{{INPUT.min_roas}}"}


def _find(name, pre, **extra):
    return {"name": name, "namespace": "${{ params.namespace }}", "collections": ["ad_scenes"],
            "input_schema": {"query": {"type": "text"}, "min_roas": {"type": "float"}},
            "stages": [{"stage_name": "find", "stage_id": "feature_search", "pre_filters": pre, "parameters": {
                "searches": [{"feature_uri": URI, "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50}],
                "final_top_k": 50}, **extra}]}


@pytest.fixture()
def search(home, videos):
    m = yaml.safe_load((EXAMPLES / "ads.manifest.yaml").read_text())
    next(b for b in m["buckets"] if b["name"] == "ads")["schema"]["properties"]["roas"] = {"type": "float"}
    next(c for c in m["collections"] if c["name"] == "ad_scenes")["feature_extractor"]["field_passthrough"].append({"source_path": "roas"})
    m["retrievers"] += [
        _find("by_roas", {"AND": [ROAS]}),
        _find("bare", ROAS),
        _find("early_or", {"AND": [ROAS, {"field": "start_time", "operator": "lt", "value": 2}]}),
    ]
    late = _find("second_stage", {"AND": [{"field": "start_time", "operator": "lt", "value": 2}]})
    late["stages"].insert(0, {"stage_name": "a_only", "stage_id": "attribute_filter",
                              "parameters": {"field": "asset_id", "operator": "eq", "value": "A"}})
    m["retrievers"].append(late)
    m["seed"] = [{"bucket": "ads", "objects": [{"blobs": {"video": str(videos[0])}, "asset_id": "A", "title": "a", "roas": 4.2},
                                               {"blobs": {"video": str(videos[1])}, "asset_id": "B", "title": "b", "roas": 1.0}]}]
    svc = minipeek.local()
    r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
    assert r["success"], r["errors"]
    ns = svc.ns("ads-demo")
    return lambda name, **inputs: svc.execute(ns, name, {"inputs": {"query": "a red screen", **inputs}})


def _assets(out):
    return sorted({d["asset_id"] for d in out["documents"]})


def test_pre_filters_narrow_a_search(search):
    assert _assets(search("by_roas", min_roas=0)) == ["A", "B"]
    assert _assets(search("by_roas", min_roas=2)) == ["A"]
    assert _assets(search("by_roas", min_roas=99)) == []
    assert _assets(search("bare", min_roas=2)) == ["A"]  # a condition without AND is one, as on Mixpeek
    assert [d["start_time"] for d in search("early_or", min_roas=2)["documents"]] == [0.0]


def test_pre_filters_narrow_a_later_stage_s_input(search):
    out = search("second_stage", min_roas=0)
    assert _assets(out) == ["A"] and [d["start_time"] for d in out["documents"]] == [0.0]


def test_a_condition_on_an_input_not_passed_is_dropped_and_named(search):
    out = search("by_roas")
    assert _assets(out) == ["A", "B"]
    assert "min_roas" in str(out)
