"""A document query in Mixpeek's documented form, {input_mode: document, document_ref: {collection_id, document_id}}.

minipeek read the document from `value` alone, so this form embedded nothing and the search answered completed with 0
results, while Mixpeek ranks by the referenced document's stored vector (the document itself first, as Mixpeek
does not leave it out). A reference to a document in another collection, or a document query with no document_ref,
is refused; a reference whose slots rendered empty is an empty input, as on Mixpeek.
"""
import pytest

from minipeek import plugins
from minipeek.service import Service
from minipeek.service import ApiError


@plugins.extractor("_docref_v", "v1", vectors={"v": 2})
def _docref_v(row, params, ctx):
    return [{"_vectors": {"v": row["vec"]}}]


M = """
namespaces: [{name: NS}]
buckets: [{name: pages, namespace: NS, schema: {properties: {url: {type: string}, vec: {type: array}}}}]
collections:
- {name: docs, namespace: NS, source: {type: bucket, bucket: pages},
   feature_extractor: {feature_extractor_name: _docref_v, version: v1, field_passthrough: [{source_path: url}]}}
retrievers:
- name: like
  namespace: NS
  collections: [docs]
  input_schema: {collection_id: {type: string}, document_id: {type: string}}
  stages:
  - stage_name: like_it
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches: [{feature_uri: "mixpeek://_docref_v@v1/v", collection_identifiers: [docs], top_k: 3,
                  query: {input_mode: document,
                          document_ref: {collection_id: "{{INPUT.collection_id}}",
                                         document_id: "{{INPUT.document_id}}"}}}]
      final_top_k: 3
- name: no_ref
  namespace: NS
  collections: [docs]
  stages:
  - stage_name: like_it
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches: [{feature_uri: "mixpeek://_docref_v@v1/v", collection_identifiers: [docs], top_k: 3,
                  query: {input_mode: document}}]
      final_top_k: 3
seed:
- bucket: pages
  namespace: NS
  objects:
  - {url: a, vec: [1.0, 0.0]}
  - {url: b, vec: [0.0, 1.0]}
  - {url: c, vec: [0.9, 0.44]}
"""


def _setup(name):
    svc = Service()
    assert svc.apply_manifest(M.replace("NS", name))["success"]
    ns = svc.ns(name)
    docs = {d["url"]: d for d in ns.all_documents()}
    return svc, ns, docs


def _run(svc, ns, retriever, inputs):
    return svc.execute(ns, retriever, {"inputs": inputs})


def test_a_document_ref_ranks_by_the_referenced_document(home):
    svc, ns, docs = _setup("dr1")
    a = docs["a"]
    out = _run(svc, ns, "like", {"collection_id": a["collection_id"], "document_id": a["document_id"]})
    assert [d["url"] for d in out["documents"]] == ["a", "c", "b"]


def test_the_collection_may_be_named(home):
    svc, ns, docs = _setup("dr2")
    out = _run(svc, ns, "like", {"collection_id": "docs", "document_id": docs["b"]["document_id"]})
    assert [d["url"] for d in out["documents"]][0] == "b"


def test_a_document_in_another_collection_is_refused(home):
    svc, ns, docs = _setup("dr3")
    with pytest.raises(ApiError, match="not in collection col_elsewhere"):
        _run(svc, ns, "like", {"collection_id": "col_elsewhere", "document_id": docs["a"]["document_id"]})


def test_a_document_query_with_no_document_ref_is_refused(home):
    svc, ns, _ = _setup("dr4")
    with pytest.raises(ApiError, match="names its document in document_ref"):
        _run(svc, ns, "no_ref", {})
