"""No inference anywhere on the registry listing's path (Ethan, 12-08 11:47: "there shouldn't be any inference here").

The listing's manifest, the native sync spec and, when a key is set, what Mixpeek actually runs for the listing must
name no model, no extractor that runs one and no Ray Serve app. Each check has a negative control: the same input
with one model added must fail.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "registry" / "marketplace"
sys.path.insert(0, str(M))

import no_inference as N  # noqa: E402


def _manifest() -> dict:
    return yaml.safe_load((M / "manifest.yaml").read_text())


def _spec() -> dict:
    return json.loads((M / "native_sync.json").read_text())


def test_listing_manifest_runs_no_model():
    assert N.check_manifest(_manifest()) == []


def test_native_sync_runs_no_model():
    assert N.check_sync(_spec()) == []


@pytest.mark.parametrize("mutate, expect", [
    (lambda m: m["namespaces"][0]["feature_extractors"].append({"name": "text_extractor", "version": "v1"}), "text_extractor"),
    (lambda m: m["retrievers"][0]["stages"].append({"stage_name": "r", "stage_id": "rerank", "parameters": {}}), "rerank"),
    (lambda m: m["retrievers"][0]["stages"][0].setdefault("parameters", {}).setdefault("searches", [{}]).append(
        {"feature_uri": "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"}), "not lexical"),
    (lambda m: m["retrievers"][0]["stages"][0].setdefault("parameters", {}).update(inference_name="e5"), "inference_name"),
    (lambda m: m["retrievers"][0]["stages"].append({"stage_name": "f", "stage_id": "attribute_filter",
                                                     "parameters": {"natural_language": "cheap models"}}), "natural language"),
])
def test_a_model_in_the_manifest_is_caught(mutate, expect):
    m = copy.deepcopy(_manifest())
    mutate(m)
    found = N.check_manifest(m)
    assert found and any(expect in p for p in found), found


@pytest.mark.parametrize("mutate, expect", [
    (lambda s: s["sources"][0].update(path="https://example.com/models"), "not the discovery API"),
    (lambda s: s["sources"][0].update(feature_extractor={"feature_extractor_name": "text_extractor"}), "feature_extractor"),
    (lambda s: s.update(serve_app="e5"), "serve_app"),
])
def test_a_model_in_the_sync_is_caught(mutate, expect):
    s = copy.deepcopy(_spec())
    mutate(s)
    found = N.check_sync(s)
    assert found and any(expect in p for p in found), found


def test_what_mixpeek_runs_for_the_listing_is_model_free():
    key = os.environ.get("MIXPEEK_API_KEY")
    if not key:
        pytest.skip("MIXPEEK_API_KEY unset: the live listing is not checked")
    try:
        found = N.check_live(os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"), key)
    except OSError as e:
        pytest.skip(f"Mixpeek unreachable: {e}")
    except RuntimeError as e:  # publish.call: a refused key cannot read the listing, so nothing is checked
        if " -> 401" in str(e) or " -> 403" in str(e):
            pytest.skip(f"key refused: {str(e)[:60]}")
        raise
    assert found == [], found
