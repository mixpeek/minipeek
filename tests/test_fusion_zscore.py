"""feature_search fusion zscore: each search's scores are standardised over everything that search could return, and a
document is placed by its best standing. An index whose scores barely differ for a query puts nothing on top, where
rank fusion gives every index's best hit the same weight."""
from minipeek import plugins
from minipeek.service import Service


@plugins.extractor("_za", "v1", vectors={"a": 2})
def _za(row, params, ctx):
    return [{"_vectors": {"a": row["va"]}}] if row.get("va") else []


@plugins.extractor("_zb", "v1", vectors={"b": 2})
def _zb(row, params, ctx):
    return [{"_vectors": {"b": row["vb"]}}] if row.get("vb") else []


M = """
namespaces: [{name: NS}]
buckets: [{name: pieces, namespace: NS, schema: {properties: {ad: {type: string}, va: {type: array}, vb: {type: array}}}}]
collections:
- {name: sharp, namespace: NS, source: {type: bucket, bucket: pieces},
   feature_extractor: {feature_extractor_name: _za, version: v1, field_passthrough: [{source_path: ad}]}}
- {name: flat, namespace: NS, source: {type: bucket, bucket: pieces},
   feature_extractor: {feature_extractor_name: _zb, version: v1, field_passthrough: [{source_path: ad}]}}
retrievers:
- name: ads
  namespace: NS
  collections: [sharp, flat]
  input_schema: {q: {type: array}}
  stages:
  - stage_name: find
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches:
      - {feature_uri: "mixpeek://_za@v1/a", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      - {feature_uri: "mixpeek://_zb@v1/b", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      fusion: FUSION
      final_top_k: 10
seed:
- bucket: pieces
  namespace: NS
  objects:
  # the first index tells its pieces apart on this query: one stands far out. The second barely does: all are close.
  - {ad: right, va: [1.0, 0.0]}
  - {ad: other1, va: [0.0, 1.0]}
  - {ad: other2, va: [0.1, 1.0]}
  - {ad: other3, va: [0.0, 0.9]}
  - {ad: noise, vb: [1.0, 0.50]}
  - {ad: other1, vb: [1.0, 0.52]}
  - {ad: other2, vb: [1.0, 0.54]}
  - {ad: right, vb: [1.0, 0.56]}
"""


def _top(fusion, ns):
    svc = Service()
    assert svc.apply_manifest(M.replace("NS", ns).replace("FUSION", fusion))["success"]
    return [d["ad"] for d in svc.execute(svc.ns(ns), "ads", {"inputs": {"q": [1.0, 0.0]}})["documents"]]


def test_zscore_places_a_hit_by_how_far_it_stands_out_in_its_own_index(home):
    assert _top("zscore", "zs")[0] == "right"
    # rank fusion gives the flat index's best hit the same weight as the sharp one's, so the two tie for first
    assert set(_top("rrf", "zr")[:2]) == {"right", "noise"}


def test_a_filtered_search_keeps_the_unfiltered_spread(home):
    """A search's spread is its collection scope: a filter narrows which documents are scored, never the mean and
    deviation a score is standardised by, so a hit's fused score is the same with or without the filter."""
    m = M.replace("NS", "zf").replace("FUSION", "zscore")
    svc = Service()
    assert svc.apply_manifest(m)["success"]
    whole = {d["ad"]: d["score"] for d in svc.execute(svc.ns("zf"), "ads", {"inputs": {"q": [1.0, 0.0]}})["documents"]}
    filt = m.replace("top_k: 50}", "top_k: 50, filters: {AND: [{field: ad, operator: in, value: [right, other1]}]}}")
    svc2 = Service()
    assert svc2.apply_manifest(filt.replace("zf", "zg"))["success"]
    got = {d["ad"]: d["score"] for d in svc2.execute(svc2.ns("zg"), "ads", {"inputs": {"q": [1.0, 0.0]}})["documents"]}
    assert set(got) == {"right", "other1"}
    for ad in got:
        assert abs(got[ad] - whole[ad]) < 1e-5
