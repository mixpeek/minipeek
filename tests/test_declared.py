"""declared: what a collection's documents carry, by the rules Mixpeek's collection create declares an output schema
with, and the refusal of a mapping to a field the source does not declare. The registry here is a made-up one."""
import json

import pytest
import yaml

from minipeek import declared
from minipeek.manifest_check import validate
from minipeek.service import ApiError, Service

PLUGS = [{"name": "keep", "version": "v1", "reads": {}, "writes": {}},
         {"name": "ask", "version": "v1", "reads": {}, "writes": {}, "parameters": {"prompt": None, "output_schema": None}},
         {"name": "cut", "version": "v1", "code": "x", "reads": {"video": "video"}, "writes": {"video": "video"},
          "pieces": True, "writes_schema": "entry_schema", "parameters": {"entry_schema": None}},
         {"name": "shots", "version": "v1", "code": "x", "reads": {"video": "video|audio"}, "writes": {"span": "spans"}, "pieces": True},
         {"name": "stems", "version": "v1", "code": "x", "reads": {"video": "video"}, "writes": {"audio": "audio", "span": "spans"},
          "pieces": True}]


@pytest.fixture
def catalog(home, monkeypatch):
    f = home / "models.json"
    f.write_text(json.dumps({"models": [], "plugins": PLUGS,
                             "file_fields": {"by_type": {"audio": "audio_url", "image": "thumbnail_url", "video": "video_segment_url"},
                                             "root": "source_video_url", "span": ["start_time", "end_time"]}}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    return f


SRC = {"clip": {"type": "video"}, "ad": {"type": "string"}}


def test_a_piece_of_a_video_inherits_its_file_its_picture_and_its_root(catalog):
    got = declared.output_properties({"feature_extractor_name": "shots", "input_mappings": {"video": "clip"}}, SRC)
    assert {"video_segment_url", "thumbnail_url", "source_video_url", "start_time", "end_time", "chunk_index"} <= set(got)
    assert "audio_url" not in got and got["video_segment_url"]["span_of_source"] is True


def test_a_record_that_writes_its_own_sound_inherits_nothing(catalog):
    got = declared.output_properties({"feature_extractor_name": "stems", "input_mappings": {"video": "clip"}}, SRC)
    assert "audio_url" in got and not {"video_segment_url", "thumbnail_url", "source_video_url"} & set(got)


def test_a_store_only_collection_carries_a_file_under_its_conventional_name_too(catalog):
    got = declared.output_properties({"feature_extractor_name": "keep"}, SRC)
    assert got["video_segment_url"]["type"] == "video" and "clip" in got and "ad" in got
    # two fields of one type name no single file
    assert "video_segment_url" not in declared.output_properties({"feature_extractor_name": "keep"},
                                                                 {**SRC, "other": {"type": "video"}})


def test_a_model_step_declares_its_answer_and_writes_schema_its_parameters_schema(catalog):
    got = declared.output_properties({"feature_extractor_name": "ask", "parameters": {"output_schema": {
        "properties": {"mood": {"type": "string"}, "score": {"type": "number"}}}}}, SRC)
    assert got["mood"] == {"type": "string"} and got["score"] == {"type": "number"}
    got = declared.output_properties({"feature_extractor_name": "cut", "input_mappings": {"video": "clip"},
                                      "parameters": {"entry_schema": {"properties": {"hook": {"type": "string"}}}}}, SRC)
    assert "hook" in got


def test_an_extractor_minipeek_cannot_describe_declares_nothing_known(catalog):
    assert declared.output_properties({"feature_extractor_name": "_defined_in_code_here"}, SRC) is None


M = """
namespaces: [{name: dq}]
buckets: [{name: ads, namespace: dq, schema: {properties: {clip: {type: video}, ad: {type: string}}}}]
collections:
- {name: mix, namespace: dq, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: stems, version: v1, input_mappings: {video: clip}}}
- {name: mix__audio, namespace: dq, source: {type: collection, collection: mix},
   feature_extractor: {feature_extractor_name: keep, version: v1, input_mappings: {video: FIELD}}}
"""


def test_validate_refuses_a_mapping_to_a_field_the_source_does_not_declare(catalog):
    bad = validate(Service(), M.replace("FIELD", "video_segment_url"))
    assert not bad["valid"] and any("mix__audio" in e and "video_segment_url" in e for e in bad["errors"])
    good = validate(Service(), M.replace("FIELD", "audio_url"))
    assert not any("not found" in e for e in good["errors"]), good["errors"]


def test_collection_create_refuses_it_too(catalog):
    svc = Service()
    assert svc.apply_manifest(yaml.safe_dump({"namespaces": [{"name": "dc"}], "buckets": [
        {"name": "ads", "namespace": "dc", "schema": {"properties": SRC}}]}))["success"]
    ns = svc.ns("dc")
    svc.create_collection(ns, {"collection_name": "kept", "source": {"type": "bucket", "bucket": "ads"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"}})
    with pytest.raises(ApiError, match="not found in collection schema"):
        svc.create_collection(ns, {"collection_name": "r1", "source": {"type": "collection", "collection": "kept"},
                                   "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                         "input_mappings": {"video": "nope"}}})
    # the stored file's conventional name resolves through the store-only collection
    svc.create_collection(ns, {"collection_name": "r2", "source": {"type": "collection", "collection": "kept"},
                               "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                     "input_mappings": {"video": "video_segment_url"}}})


def test_a_taxonomy_attaches_only_by_a_vector_the_collection_stores(home):
    """Mixpeek's attach reads a collection's vector by name, so a taxonomy whose vector input is the generic
    "embedding" is refused, and one naming the collection's own vector attaches."""
    from minipeek import plugins

    @plugins.extractor("_dv", "v1", vectors={"words_v1": 2})
    def _dv(row, params, ctx):
        return [{"_vectors": {"words_v1": [1.0, 0.0]}}]

    svc = Service()
    m = {"namespaces": [{"name": "dt"}],
         "buckets": [{"name": "rows", "namespace": "dt", "schema": {"properties": {"t": {"type": "string"}}}}],
         "collections": [{"name": "items", "namespace": "dt", "source": {"type": "bucket", "bucket": "rows"},
                          "feature_extractor": {"feature_extractor_name": "_dv", "version": "v1"}}],
         "retrievers": [{"name": "near", "namespace": "dt", "collections": ["items"],
                         "input_schema": {"query_embedding": {"type": "array"}},
                         "stages": [{"stage_name": "s", "stage_type": "filter", "stage_id": "feature_search", "parameters": {
                             "searches": [{"feature_uri": "mixpeek://_dv@v1/words_v1", "top_k": 1,
                                           "query": {"input_mode": "vector", "value": "{{INPUT.query_embedding}}"}}]}}]}]}
    assert svc.apply_manifest(yaml.safe_dump(m))["success"]
    ns = svc.ns("dt")
    for path, ok in (("embedding", False), ("words_v1", True)):
        tax = svc.create_taxonomy(ns, {"taxonomy_name": f"t_{path}", "config": {
            "taxonomy_type": "flat", "retriever_id": "near",
            "input_mappings": [{"input_key": "query_embedding", "source_type": "vector", "path": path}],
            "source_collection": {"collection_id": "items", "enrichment_fields": [{"field_path": "t"}]}}})
        apps = [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]
        if ok:
            svc.patch_collection(ns, "items", {"taxonomy_applications": apps})
        else:
            with pytest.raises(ApiError, match="Vector path 'embedding' not found"):
                svc.patch_collection(ns, "items", {"taxonomy_applications": apps})
