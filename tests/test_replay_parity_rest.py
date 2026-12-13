"""Answers Mixpeek gives that the replay of a recorded session found minipeek giving differently (12-13): the error
envelope, a namespace's place in a manifest diff, stage collection names stored as ids, collection creation order,
a batch task's inputs, and a batch's tiers sorted by collection id."""
from fastapi.testclient import TestClient

from minipeek import manifest as M
from minipeek import manifest_check
from minipeek.server import create_app
from minipeek.service import Service, error_envelope
from minipeek.store import Store

MANIFEST = """
version: "1.0"
namespaces: [{name: rp}]
buckets:
  - {name: b, namespace: rp, schema: {properties: {text: {type: text}}}}
collections:
  - {name: zeta, namespace: rp, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
  - {name: alpha, namespace: rp, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
retrievers:
  - name: hop
    namespace: rp
    collections: [alpha]
    stages:
      - {stage_name: find, stage_type: filter, config: {stage_id: attribute_filter, parameters: {field: x, operator: eq, value: 1}}}
      - {stage_name: hop, stage_type: apply, config: {stage_id: traverse_edge, parameters: {follow: lineage, target_collection_id: zeta}}}
"""


def test_error_envelope_names_type_code_and_help_url():
    e = error_envelope(404, "bucket not found")["error"]
    assert e == {"message": "bucket not found", "type": "NotFoundError", "code": "not_found_error",
                 "help_url": "https://mixpeek.com/docs/resources/errors#not-found-error", "details": {}}
    c = TestClient(create_app())
    r = c.get("/v1/tasks/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found_error"


def test_apply_order_ids_and_diff(tmp_path):
    svc = Service(Store(tmp_path))
    M.apply(svc, MANIFEST)
    ns = svc.ns("rp")
    assert [c["collection_name"] for c in ns.list("collections") if not c.get("system")][:2] == ["alpha", "zeta"]
    (r,) = ns.list("retrievers")
    hop = r["stages"][1]
    params = (hop.get("config") or hop)["parameters"]
    assert params["target_collection_id"] == ns.find("collections", "zeta")["collection_id"]
    d = manifest_check.diff(svc, MANIFEST.replace("{name: rp}", "{name: rp}, {name: rq}"))
    assert {"resource_type": "namespace", "name": "rq", "namespace": "rq", "action": "create", "details": None} in d["to_create"]
