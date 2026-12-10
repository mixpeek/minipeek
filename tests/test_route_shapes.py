"""minipeek's responses against Mixpeek's own response models: each body is validated with jsonschema against the
schema Mixpeek's server/openapi.json declares for that route and status (Draft 2020-12, as OpenAPI 3.1 is), so a
route minipeek serves answers in Mixpeek's shape, not only at Mixpeek's path. Needs MIXPEEK_REPO (or ../mixpeek)."""
import io
import json
import os
import re
import tarfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minipeek import embed
from minipeek.server import create_app
from minipeek.service import Service

ROOT = Path(__file__).resolve().parents[1]
SPEC = Path(os.environ.get("MIXPEEK_REPO") or ROOT.parent / "mixpeek") / "server" / "openapi.json"
pytestmark = pytest.mark.skipif(not SPEC.exists(), reason="needs Mixpeek's server/openapi.json (MIXPEEK_REPO)")


@pytest.fixture(scope="module")
def openapi():
    return json.loads(SPEC.read_text())


def check(openapi, method: str, path: str, resp):
    """Validate resp's body against the schema openapi declares for (method, path, status)."""
    import jsonschema

    def fits(tpl: str) -> bool:  # a concrete path, or a template, against the spec's template
        if re.sub(r"\{[^}]+\}", "{}", tpl) == re.sub(r"\{[^}]+\}", "{}", path):
            return True
        return re.fullmatch(re.sub(r"\\{[^}]+\\}", "[^/]+", re.escape(tpl)), path) is not None
    keys = [p for p in openapi["paths"] if fits(p) and method.lower() in openapi["paths"][p]]
    assert keys, f"{method} {path} is not in Mixpeek's openapi.json"
    key = min(keys, key=lambda p: p.count("{"))  # a literal segment (models/available) over a parameter
    op = openapi["paths"][key][method.lower()]
    r = op["responses"].get(str(resp.status_code)) or op["responses"].get("200") or op["responses"].get("201")
    schema = (r.get("content") or {}).get("application/json", {}).get("schema")
    assert resp.status_code < 300, resp.text
    if not schema:
        return
    jsonschema.Draft202012Validator({**schema, "components": openapi["components"]}).validate(resp.json())


M = """version: '1.0'
namespaces: [{name: sh}]
buckets: [{name: ads, namespace: sh, schema: {properties: {text: {type: string}}}}]
collections:
- {name: ads_c, namespace: sh, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
- {name: parts, namespace: sh, source: {type: collection, collection: ads_c},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
"""
H = {"X-Namespace": "sh"}


def _archive() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, body in (("./config.json", b"{}"), ("./model.safetensors", b"\0")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def test_lineage_models_and_triggers_answer_in_mixpeeks_shapes(home, openapi, monkeypatch):
    monkeypatch.setattr(embed, "register_reranker", lambda *a, **k: None)
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("sh")
    [oid] = [o["object_id"] for o in svc.create_objects(ns, "ads", [{"text": "an ad"}])]
    svc.create_batch(ns, "ads", {"auto_submit": True})
    c = TestClient(create_app(svc.store))
    part = next(d for d in ns.rows("collections", ns.find("collections", "parts")["collection_id"]))
    top = next(d for d in ns.rows("collections", ns.find("collections", "ads_c")["collection_id"]))
    check(openapi, "POST", "/v1/collections/{collection_identifier}/documents/aggregate",
          c.post("/v1/collections/ads_c/documents/aggregate", headers=H,
                 json={"group_by": [{"field": "text"}], "aggregations": [{"function": "count", "alias": "n"}]}))
    check(openapi, "POST", "/v1/collections/{collection_identifier}/documents/distinct",
          c.post("/v1/collections/ads_c/documents/distinct", headers=H, json={"field": "text"}))
    check(openapi, "PATCH", "/v1/collections/{collection_identifier}/documents/bulk",
          c.patch("/v1/collections/ads_c/documents/bulk", headers=H, json={"update_data": {"metadata": {"seen": True}}}))
    check(openapi, "POST", "/v1/collections/{collection_identifier}/documents/batch",
          c.post("/v1/collections/ads_c/documents/batch", headers=H,
                 json={"updates": [{"document_id": top["document_id"], "update_data": {"note": "x"}}]}))
    check(openapi, "PUT", "/v1/collections/{collection_identifier}/documents/{document_id}",
          c.put(f"/v1/collections/ads_c/documents/{top['document_id']}", headers=H, json={"text": "an ad", "note": "y"}))
    check(openapi, "POST", "/v1/collections/{collection_identifier}/documents/schema/validate",
          c.post("/v1/collections/ads_c/documents/schema/validate", headers=H, json={"text": "x"}))
    c.patch("/v1/collections/ads_c", headers=H, json={"document_schema": {"type": "object", "properties":
                                                       {"text": {"type": "string"}}, "required": ["text"]},
                                                       "schema_validation": "strict"})
    v = c.post("/v1/collections/ads_c/documents/schema/validate", headers=H, json={"text": 3, "metadata": {"a": 1}}).json()
    assert v == {"valid": False, "violations": ["text: 3 is not of type 'string'"], "schema_validation_mode": "strict"}
    assert c.post("/v1/collections/ads_c/documents/schema/validate", headers=H, json={"text": "ok"}).json()["valid"]
    c.patch("/v1/collections/ads_c", headers=H, json={"document_schema": None})
    check(openapi, "GET", "/v1/collections/{collection_identifier}", c.get("/v1/collections/ads_c", headers=H))
    check(openapi, "PATCH", "/v1/collections/{collection_identifier}",
          c.patch("/v1/collections/ads_c", headers=H, json={"description": "ads"}))
    check(openapi, "POST", "/v1/documents/list", c.post("/v1/documents/list", headers=H, json={}))
    check(openapi, "POST", "/v1/documents/list/batch", c.post("/v1/documents/list/batch", headers=H, json={"queries": [{"key": "a", "request": {}}]}))
    check(openapi, "GET", "/v1/documents/{document_id}", c.get(f"/v1/documents/{top['document_id']}", headers=H))
    check(openapi, "PATCH", "/v1/documents/{document_id}",
          c.patch(f"/v1/documents/{top['document_id']}", headers=H, json={"note": "z"}))
    for path in (f"/v1/collections/parts/documents/{part['document_id']}/ancestors",
                 f"/v1/collections/ads_c/documents/{top['document_id']}/descendants",
                 f"/v1/collections/parts/documents/{part['document_id']}/lineage",
                 f"/v1/objects/{oid}/documents", f"/v1/objects/{oid}/decomposition-tree"):
        check(openapi, "GET", path, c.get(path, headers=H))
    form = {"name": "stu", "version": "1", "model_format": "huggingface", "framework": "sentence-transformers",
            "task_type": "score"}
    check(openapi, "POST", "/v1/namespaces/{namespace_id}/models",
          c.post("/v1/namespaces/sh/models", data=form, files={"file": ("m.tar.gz", _archive())}))
    check(openapi, "POST", "/v1/namespaces/{namespace_id}/models/{model_id}/deploy",
          c.post("/v1/namespaces/sh/models/stu_1/deploy"))
    for path in ("/v1/namespaces/sh/models", "/v1/namespaces/sh/models/stu_1", "/v1/namespaces/sh/models/available"):
        check(openapi, "GET", path, c.get(path))
    svc.create_cluster(ns, {"cluster_name": "k", "collection_ids": ["ads_c"],
                            "feature_uri": "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"})
    t = c.post("/v1/triggers", headers=H, json={"action_type": "cluster", "action_config": {"cluster_id": "k"},
                                                "trigger_type": "cron", "schedule_config": {"cron_expression": "0 2 * * *"}})
    check(openapi, "POST", "/v1/triggers", t)
    tid = t.json()["trigger_id"]
    check(openapi, "GET", "/v1/triggers/{trigger_id}", c.get(f"/v1/triggers/{tid}", headers=H))
    check(openapi, "POST", "/v1/triggers/list", c.post("/v1/triggers/list", headers=H, json={}))
    check(openapi, "GET", "/v1/triggers/{trigger_id}/history", c.get(f"/v1/triggers/{tid}/history", headers=H))
