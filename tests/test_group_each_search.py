"""feature_search with group_by each_search: every search ranks its own hits and keeps each group's best one, and the
searches are then fused over groups. A group with many pieces in one search no longer crowds out a group that does
well in several."""
import pytest

from minipeek import plugins
from minipeek.service import ApiError, Service


@plugins.extractor("_v1", "v1", vectors={"a": 2})
def _v1(row, params, ctx):
    return [{"_vectors": {"a": row["va"]}}] if row.get("va") else []


@plugins.extractor("_v2", "v1", vectors={"b": 2})
def _v2(row, params, ctx):
    return [{"_vectors": {"b": row["vb"]}}] if row.get("vb") else []


M = """
namespaces: [{name: ge}]
buckets: [{name: pieces, namespace: ge, schema: {properties: {ad: {type: string}, va: {type: array}, vb: {type: array}}}}]
collections:
- {name: one, namespace: ge, source: {type: bucket, bucket: pieces},
   feature_extractor: {feature_extractor_name: _v1, version: v1, field_passthrough: [{source_path: ad}]}}
- {name: two, namespace: ge, source: {type: bucket, bucket: pieces},
   feature_extractor: {feature_extractor_name: _v2, version: v1, field_passthrough: [{source_path: ad}]}}
retrievers:
- name: ads
  namespace: ge
  collections: [one, two]
  input_schema: {q: {type: array}}
  stages:
  - stage_name: find
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches:
      - {feature_uri: "mixpeek://_v1@v1/a", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      - {feature_uri: "mixpeek://_v2@v1/b", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      fusion: rrf
      final_top_k: 10
      group_by: {field: ad, each_search: true}
seed:
- bucket: pieces
  namespace: ge
  objects:
  # in the first space ad A has five close pieces and ad B one a little further; in the second, C is closest, then B
  - {ad: A, va: [1.0, 0.00]}
  - {ad: A, va: [1.0, 0.01]}
  - {ad: A, va: [1.0, 0.02]}
  - {ad: A, va: [1.0, 0.03]}
  - {ad: A, va: [1.0, 0.04]}
  - {ad: B, va: [1.0, 0.30]}
  - {ad: C, vb: [1.0, 0.00]}
  - {ad: B, vb: [1.0, 0.20]}
"""


def test_each_search_ranks_groups_before_the_searches_are_fused(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    docs = svc.execute(svc.ns("ge"), "ads", {"inputs": {"q": [1.0, 0.0]}})["documents"]
    assert [d["ad"] for d in docs][0] == "B" and sorted(d["ad"] for d in docs) == ["A", "B", "C"]  # one document per ad
    score = {d["ad"]: round(d["score"], 6) for d in docs}
    assert score == {"A": round(1 / 60, 6), "C": round(1 / 60, 6), "B": round(2 / 61, 6)}  # B is second in both searches


def test_without_each_search_several_searches_and_a_group_are_refused_as_mixpeek_refuses_them(home):
    svc = Service()
    assert svc.apply_manifest(M.replace(", each_search: true", "").replace("name: ge", "name: gf").replace("namespace: ge", "namespace: gf"))["success"]
    with pytest.raises(ApiError):
        svc.execute(svc.ns("gf"), "ads", {"inputs": {"q": [1.0, 0.0]}})
