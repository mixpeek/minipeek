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


BUILT = """
namespaces: [{name: NS}]
buckets: [{name: ads, namespace: NS, schema: {properties: {clip: {type: video}, ad: {type: string}}}}]
collections:
- {name: kept, namespace: NS, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
- {name: lists, namespace: NS, source: {type: collection, collection: kept},
   retriever_transform: {retriever_id: pick, write_back_fields: [{source_field: ad, target_field: pieces}]}}
- {name: made, namespace: NS, source: {type: collection, collection: lists},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, input_mappings: {pieces: FIELD}}}
retrievers:
- {name: pick, namespace: NS, collections: [kept], input_schema: {}, stages: [
    {stage_name: s, stage_type: filter, stage_id: attribute_filter, parameters: {field: ad, operator: eq, value: x}}]}
"""


def test_a_collection_a_retriever_builds_declares_what_it_writes_back(catalog):
    """A template whose cut lists a retriever writes (pieces) was refused at apply: the lists were read as carrying
    their source's fields, which they do not."""
    built = {"retriever_transform": {"retriever_id": "r", "write_back_fields": [
        {"source_field": "a", "target_field": "pieces"}, {"source_field": "n", "target_field": "n", "type": "number"}]}}
    assert declared.collection_properties(built, SRC) == {"pieces": {"type": "string"}, "n": {"type": "number"}}
    assert declared.collection_properties({"retriever_transform": {"retriever_id": "r"}}, SRC) == SRC

    for ns, field, ok in (("tw", "pieces", True), ("ts", "ad", False)):
        text = BUILT.replace("NS", ns).replace("FIELD", field)
        said = [e for e in validate(Service(), text)["errors"] if "not found in collection schema" in e]
        assert bool(said) is not ok, said
        assert Service().apply_manifest(text)["success"] is ok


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


GROUPED = """
namespaces: [{name: NS}]
buckets: [{name: b, namespace: NS, schema: {properties: {brand: {type: string}, n: {type: number}}}}]
collections:
- {name: rows, namespace: NS, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name:
    passthrough_extractor, version: v1, field_passthrough: [{source_path: brand}, {source_path: n}]}}
- {name: view, namespace: NS, source: {type: collection, collection: rows}, retriever_transform: {retriever_id: roll,
    unique_id_field: name, write_back_fields: [{source_field: name, target_field: name}, {source_field: takes, target_field: takes}]}}
- {name: after, namespace: NS, source: {type: collection, collection: view}, feature_extractor: {feature_extractor_name:
    passthrough_extractor, version: v1, field_passthrough: [{source_path: name}, {source_path: takes}]}}
retrievers:
- {name: roll, namespace: NS, collections: [rows], input_schema: {least: {type: number, default: 2}}, stages: [
    {stage_name: keep, stage_type: filter, stage_id: attribute_filter, parameters: {field: n, operator: gte, value: "{{INPUT.least}}"}},
    {stage_name: shape, stage_type: apply, stage_id: json_transform, parameters: {
      template: '{"name": {{ DOC.brand | tojson }}, "takes": {{ DOC.n }}, "document_id": {{ DOC.document_id | tojson }}}'}}]}
seed:
- {bucket: b, objects: [{brand: a, n: 1}, {brand: a, n: 2}, {brand: b, n: 3}, {brand: c, n: 4}]}
"""


def test_a_retriever_builds_a_collection_and_the_next_one_reads_it(home):
    """minipeek dropped retriever_transform, so the collection held copies of its source and nothing said so."""
    import yaml

    svc = Service()
    done = svc.apply_manifest(GROUPED.replace("NS", "tb"))
    assert done["success"], done
    ns = svc.ns("tb")
    def held(name):
        return sorted((d["name"], d["takes"]) for d in ns.rows("collections", ns.find("collections", name)["collection_id"]))
    want = [("a", 2), ("b", 3), ("c", 4)]  # n 1 is under the input's default
    assert held("view") == want and held("after") == want
    view = ns.find("collections", "view")
    ids = {d["document_id"] for d in ns.rows("collections", view["collection_id"])}
    assert "brand" not in ns.rows("collections", view["collection_id"])[0]  # write_back_fields alone are written

    # building again updates the same documents; more of them than one page of an execute (10) are all written
    bucket = ns.find("buckets", "b")
    objects = [svc.create_object(ns, "b", {"brand": f"x{i}", "n": 9})["object_id"] for i in range(15)]
    svc.submit_batch(ns, "b", svc.create_batch(ns, bucket["bucket_id"], {"object_ids": objects})["batch_id"])
    after = {d["document_id"] for d in ns.rows("collections", view["collection_id"])}
    assert ids < after and len(after) == 18

    out = yaml.safe_load(svc.export_manifest(ns))
    spec = next(c for c in out["collections"] if c["name"] == "view")
    assert spec["retriever_transform"]["retriever_id"] == "roll" and "feature_extractor" not in spec
    assert out["namespaces"][0]["feature_extractors"] == [{"name": "passthrough_extractor", "version": "v1"}]

    missing = GROUPED.replace("NS", "tm").replace("retriever_id: roll", "retriever_id: nobody")
    assert not Service().apply_manifest(missing)["success"]


CHAIN = """
namespaces: [{name: ch}]
buckets: [{name: ads, namespace: ch, schema: {properties: {video: {type: video}}}}]
collections:
- {name: spans, namespace: ch, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: ask, version: v1, parameters: {prompt: parts, output_schema:
     {type: object, properties: {parts: {type: array}}}}}}
- {name: parts, namespace: ch, source: {type: collection, collection: spans},
   feature_extractor: {feature_extractor_name: clip_cut, version: v1, field_passthrough: [{source_path: asset_id}],
     parameters: {spans_field: parts, entry_schema: {type: object, properties: {text: {type: string}}}}}}
- {name: parts__text, namespace: ch, source: {type: collection, collection: parts},
   feature_extractor: {feature_extractor_name: keep, version: v1, input_mappings: {text: text}}}
"""


def test_a_clip_over_model_spans_carries_its_entry_schema_text_to_a_text_index(home, monkeypatch):
    """A span clip whose record comes as a model record's function (Mixpeek's catalog publishes writes_schema in the
    function contract): its pieces carry the entry_schema's fields, so a text index over them applies, as on Cloud.
    The catalog used to leave the key out of the contract, and the same manifest was refused ("'text' not found")."""
    fn = {"name": "clip_cut", "version": "v1", "contract": {"reads": ["video", "span"], "writes": {"video": "video",
          "span": "spans"}, "pieces": True, "writes_schema": "entry_schema"},
          "params": {"spans_field": None, "entry_schema": None}}
    f = home / "models.json"
    f.write_text(json.dumps({"models": [{"id": "clip-cut", "function": fn}], "plugins": PLUGS,
                             "file_fields": {"by_type": {"audio": "audio_url", "image": "thumbnail_url",
                                                         "video": "video_segment_url"},
                                             "root": "source_video_url", "span": ["start_time", "end_time"]}}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    got = validate(Service(), CHAIN)
    assert not any("not found" in e for e in got["errors"]), got["errors"]
    # without the key in the contract the text is unknown and the index is refused, which is the old behaviour
    del fn["contract"]["writes_schema"]
    f.write_text(json.dumps({"models": [{"id": "clip-cut", "function": fn}], "plugins": PLUGS}))
    assert any("parts__text" in e and "'text'" in e for e in validate(Service(), CHAIN)["errors"])
