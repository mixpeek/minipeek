"""As Mixpeek's render_stage_parameters: every stage's parameters read an earlier stage's output_alias documents through
{{CONTEXT.<alias>}}. minipeek rendered only {{INPUT.*}} there, so a search that names the document an earlier stage found
got the template text and failed. The case: find pages, then search them with the first page's stored vector
(input_mode document), so no model runs at read time."""
from minipeek import plugins
from minipeek.service import Service
from minipeek.stages import render


@plugins.extractor("_cv", "v1", vectors={"v": 2})
def _cv(row, params, ctx):
    return [{"_vectors": {"v": row["vec"]}}]


M = """
namespaces: [{name: NS}]
buckets: [{name: pages, namespace: NS, schema: {properties: {url: {type: string}, vec: {type: array}}}}]
collections:
- {name: docs, namespace: NS, source: {type: bucket, bucket: pages},
   feature_extractor: {feature_extractor_name: _cv, version: v1, field_passthrough: [{source_path: url}]}}
retrievers:
- name: near
  namespace: NS
  collections: [docs]
  input_schema: {urls: {type: array, required: true}}
  stages:
  - {stage_name: pages, stage_id: attribute_filter, stage_type: filter, output_alias: page,
     parameters: {field: url, operator: in, value: "{{INPUT.urls}}"}}
  - stage_name: like_it
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches: [{feature_uri: "mixpeek://_cv@v1/v", collection_identifiers: [docs],
                  query: {input_mode: document, value: "{{CONTEXT.page[0].document_id}}"}, top_k: 3}]
      final_top_k: 3
seed:
- bucket: pages
  namespace: NS
  objects:
  - {url: a, vec: [1.0, 0.0]}
  - {url: b, vec: [0.0, 1.0]}
  - {url: c, vec: [0.9, 0.44]}
"""


def test_a_search_uses_the_document_an_earlier_stage_found(home):
    svc = Service()
    assert svc.apply_manifest(M.replace("NS", "cx"))["success"]
    docs = svc.execute(svc.ns("cx"), "near", {"inputs": {"urls": ["a", "b", "c"]}})["documents"]
    assert [d["url"] for d in docs] == ["a", "c", "b"]


def test_a_context_template_renders_only_when_a_context_is_passed():
    assert render("{{CONTEXT.page[0].document_id}}", {}) == "{{CONTEXT.page[0].document_id}}"
    assert render("{{CONTEXT.page[0].document_id}}", {}, {"page": [{"document_id": "d1"}]}) == "d1"


def test_a_json_transform_template_reaches_the_stage_unrendered(home):
    from minipeek.service import DEFERRED_PARAMS

    assert {"template", "prompt", "criteria"} <= set(DEFERRED_PARAMS)
