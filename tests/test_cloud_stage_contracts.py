"""Two stage contracts minipeek kept differently from Mixpeek (gtm-competition, 2026-12-20).

1. feature_search fuse_on source_object: each search counts an object once, at its best hit, and the scores sum. minipeek
   fused per document and then kept each object's best, so an object found by an image search and a text search over
   the same bucket scored max(a, b).
2. code_execution: the catalog's code reads `docs` and later stages read output_field by its path; minipeek defined only
   `documents` and wrote only payload.<output_field>, so code written from the catalog failed (skipped, with a warning)
   and the next stage found no field.
"""
from minipeek import catalog, plugins
from minipeek.service import Service
from minipeek.stages import STAGES, Ctx, render


@plugins.extractor("_fa", "v1", vectors={"a": 2})
def _fa(row, params, ctx):
    return [{"_vectors": {"a": row["va"]}}] if row.get("va") else []


@plugins.extractor("_fb", "v1", vectors={"b": 2})
def _fb(row, params, ctx):
    return [{"_vectors": {"b": row["vb"]}}] if row.get("vb") else []


M = """
namespaces: [{name: NS}]
buckets: [{name: things, namespace: NS, schema: {properties: {name: {type: string}, va: {type: array}, vb: {type: array}}}}]
collections:
- {name: pics, namespace: NS, source: {type: bucket, bucket: things},
   feature_extractor: {feature_extractor_name: _fa, version: v1, field_passthrough: [{source_path: name}]}}
- {name: words, namespace: NS, source: {type: bucket, bucket: things},
   feature_extractor: {feature_extractor_name: _fb, version: v1, field_passthrough: [{source_path: name}]}}
retrievers:
- name: find
  namespace: NS
  collections: [pics, words]
  input_schema: {q: {type: array}}
  stages:
  - stage_name: s
    stage_id: feature_search
    stage_type: filter
    parameters:
      searches:
      - {feature_uri: "mixpeek://_fa@v1/a", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      - {feature_uri: "mixpeek://_fb@v1/b", query: {input_mode: vector, value: "{{INPUT.q}}"}, top_k: 50}
      fusion: dbsf
      fuse_on: source_object
      final_top_k: 10
seed:
- bucket: things
  namespace: NS
  objects:
  - {name: only_pic, va: [1.0, 0.0]}
  - {name: only_word, vb: [1.0, 0.0]}
  - {name: both, va: [0.9, 0.44], vb: [0.9, 0.44]}
  - {name: far, va: [0.0, 1.0], vb: [0.0, 1.0]}
"""


def test_fuse_on_source_object_sums_each_searchs_best_hit(home):
    svc = Service()
    assert svc.apply_manifest(M.replace("NS", "fo"))["success"]
    docs = svc.execute(svc.ns("fo"), "find", {"inputs": {"q": [1.0, 0.0]}})["documents"]
    names = [d["name"] for d in docs]
    # one result per object; "both" is second in each search (dbsf ~0.9 in each) and first once they add up
    assert names[0] == "both" and len(names) == len(set(names))
    top = {d["name"]: d["score"] for d in docs}
    assert top["both"] > 1.5 and top["only_pic"] == top["only_word"] == 1.0


DOCS = [{"document_id": f"d{i}", "score": s, "content": c} for i, (s, c) in
        enumerate([(0.9, "red fox"), (0.5, "a blue whale sings"), (0.1, "cat")])]


def _run(stage, params, docs, ctx):
    return STAGES[stage]([dict(d) for d in docs], render(catalog.resolve(stage, params), ctx.inputs), ctx)


def test_code_written_from_the_catalog_runs_and_the_next_stage_reads_its_field():
    ctx = Ctx(None, {}, {}, [])
    ctx.first = False
    out = _run("code_execution", {"code": "result = [len(d['content'].split()) for d in docs]",
                                  "output_field": "words"}, DOCS, ctx)
    assert not ctx.warnings
    assert [d["words"] for d in out] == [2, 4, 1]
    assert [d["payload"]["words"] for d in out] == [2, 4, 1]
    ranked = _run("sort_attribute", {"field": "words", "direction": "desc"}, out, ctx)
    assert [d["document_id"] for d in ranked] == ["d1", "d0", "d2"]


ALIAS = M.replace("      final_top_k: 10\n", """      final_top_k: 10
    output_alias: found
  - {stage_name: one, stage_id: limit, stage_type: reduce, parameters: {limit: 1}}
  - stage_name: shape
    stage_id: json_transform
    stage_type: apply
    parameters:
      fail_on_error: true
      template: '{"names": [{%- for d in CONTEXT.found %}{{ d.name | tojson }}{{ "" if loop.last else "," }}{%- endfor %}]}'
""")


def test_a_later_stage_reads_an_earlier_stages_output_alias_through_CONTEXT(home):
    # as Mixpeek: a stage with output_alias publishes its documents to CONTEXT.<alias>; a json_transform after a
    # limit still reads all of them (creative-remix's cut list is built this way)
    svc = Service()
    assert svc.apply_manifest(ALIAS.replace("NS", "al"))["success"]
    docs = svc.execute(svc.ns("al"), "find", {"inputs": {"q": [1.0, 0.0]}})["documents"]
    assert len(docs) == 1
    assert docs[0]["names"][0] == "both" and len(docs[0]["names"]) >= 3
