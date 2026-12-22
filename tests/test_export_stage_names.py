"""An exported manifest names the collections inside a retriever's stages, as Mixpeek's exporter does: apply stores
a stage's collection names as ids, and an export that wrote those ids back could not apply to a fresh namespace,
where the ids do not exist."""
import yaml

import minipeek

M = """
version: "1.0"
parameters: [{name: namespace, default: notes}]
namespaces: [{name: "${{ params.namespace }}"}]
buckets:
- {name: notes, namespace: "${{ params.namespace }}", schema: {properties: {text: {type: string}}}}
collections:
- {name: notes_c, namespace: "${{ params.namespace }}", source: {type: bucket, bucket: notes},
   feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text},
                       field_passthrough: [{source_path: text}]}}
retrievers:
- name: find
  namespace: "${{ params.namespace }}"
  collections: [notes_c]
  input_schema: {query: {type: text, required: true}}
  stages:
  - stage_name: find
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches:
      - feature_uri: mixpeek://text_extractor@v1
        collection_identifiers: [notes_c]
        query: {input_mode: text, value: "{{INPUT.query}}"}
        top_k: 5
seed:
- bucket: notes
  objects: [{text: a red bicycle in the rain}, {text: quarterly tax filing deadline}]
"""


def test_an_export_names_stage_collections_and_applies_to_a_fresh_namespace(home, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    svc = minipeek.local()
    r = svc.apply_manifest(M)
    assert r["success"], r["errors"]
    stored = svc.ns("notes").get("retrievers", "find")["stages"][0]["parameters"]["searches"][0]["collection_identifiers"]
    assert stored[0].startswith("col_")  # apply stores the id, as Mixpeek does
    exported = yaml.safe_load(svc.export_manifest(svc.ns("notes")))
    (ret,) = exported["retrievers"]
    assert ret["stages"][0]["parameters"]["searches"][0]["collection_identifiers"] == ["notes_c"]
    exported["parameters"][0]["default"] = "notes-copy"
    exported["seed"] = yaml.safe_load(M)["seed"]
    r = svc.apply_manifest(yaml.safe_dump(exported, sort_keys=False))
    assert r["success"], r["errors"]
    got = svc.execute(svc.ns("notes-copy"), "find", {"inputs": {"query": "bicycle"}})["documents"]
    assert got, "the copy's retriever returns results"
