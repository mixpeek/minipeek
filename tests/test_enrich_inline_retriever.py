"""document_enrich with an inline retriever_config, as Mixpeek runs it: stages in the API shape, scoped to
target_collection_id, with {{DOC.x}} filled in from the document being enriched, and only the top match kept."""
from minipeek.service import Service
from test_flat_taxonomy import M

LOOKUP = """- name: other_title
  namespace: tx
  collections: [vids]
  input_schema: {}
  stages:
  - {stage_name: a, stage_id: attribute_filter, stage_type: filter, parameters: {field: title, operator: exists, value: true}}
  - stage_name: look
    stage_id: document_enrich
    stage_type: enrich
    parameters:
      target_collection_id: notes
      retriever_config:
        stages:
        - {stage_name: same, stage_type: filter, config: {stage_id: attribute_filter, parameters: {field: title, operator: eq, value: "{{DOC.title}}"}}}
        - {stage_name: marked, stage_type: filter, config: {stage_id: attribute_filter, parameters: {field: mark, operator: exists, value: true}}}
      fields_to_merge: [mark]
      output_field: found
      allow_missing: true
"""


def test_the_lookup_reads_the_target_collection_for_each_document(home):
    text = M + LOOKUP
    text = text.replace("collections:\n", """collections:
- {name: notes, namespace: tx, source: {type: bucket, bucket: notes_in}, feature_extractor: {feature_extractor_name: passthrough_extractor,
   version: v1, field_passthrough: [{source_path: title}, {source_path: mark}]}}
""", 1).replace("buckets:\n", """buckets:
- {name: notes_in, namespace: tx, schema: {properties: {title: {type: string}, mark: {type: string}}}}
""", 1)
    svc = Service()
    r = svc.apply_manifest(text)
    assert r["success"], r
    ns = svc.ns("tx")
    svc.create_objects(ns, "notes_in", [{"title": "dogs"}, {"title": "dogs", "mark": "held"}, {"title": "cats"}])
    svc.create_batch(ns, "notes_in", {"auto_submit": True})
    svc.create_objects(ns, "videos", [{"title": t} for t in ("dogs", "cats")])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    docs = svc.execute(ns, "other_title", {"inputs": {}})["documents"]
    assert {d["title"]: (d.get("found") or {}).get("mark") for d in docs} == {"dogs": "held", "cats": None}
