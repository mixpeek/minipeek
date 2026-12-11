"""x-compare in a collection's document_schema (minipeek/doc_schema.py), as Mixpeek has it: two fields of one object
compared; an absent field skips the rule; values that cannot be ordered are a violation, never an exception; eq and
ne compare any kinds; a malformed rule is refused when the schema is saved. With MINIPEEK_MIXPEEK_REPO set, Mixpeek's
own test file for the validator runs against minipeek's module too."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minipeek.doc_schema import schema_error, validate_document_schema
from minipeek.server import create_app
from minipeek.store import Store

SCENE = {"type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
         "x-compare": [{"left": "start", "op": "lt", "right": "end"}]}


def test_rules_hold_fail_skip_and_never_raise():
    assert validate_document_schema({"start": 1.5, "end": 4}, SCENE) == (True, [])
    assert validate_document_schema({"start": 9, "end": 4}, SCENE) == (
        False, ["(root): start (9) must be less than end (4)"])
    assert validate_document_schema({"start": 9}, SCENE) == (True, [])  # end absent: the rule is skipped
    ok, v = validate_document_schema({"start": "9", "end": 4}, {"x-compare": SCENE["x-compare"]})
    assert not ok and "cannot be compared" in v[0]
    nested = {"x-compare": [{"left": "beat.start", "op": "gte", "right": "section.start", "message": "beat early"}]}
    assert validate_document_schema({"beat": {"start": 1}, "section": {"start": 2}}, nested) == (
        False, ["(root): beat early"])
    assert validate_document_schema({"a": "1", "b": 1}, {"x-compare": [{"left": "a", "op": "ne", "right": "b"}]})[0]


def test_malformed_rules_are_named():
    assert schema_error({"x-compare": []}) == "(root).x-compare must be a non-empty list of rules"
    assert "op must be one of" in schema_error({"properties": {"s": {"x-compare": [{"left": "a", "op": "lt2",
                                                                                     "right": "b"}]}}})
    assert schema_error(SCENE) is None


def test_routes_refuse_a_bad_rule_and_report_a_broken_one(tmp_path):
    c = TestClient(create_app(Store(tmp_path)))
    c.post("/v1/namespaces", json={"namespace_name": "s"})
    H = {"X-Namespace": "s"}
    col = c.post("/v1/collections", headers=H, json={
        "collection_name": "scenes", "source": {"type": "none"},
        "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"}}).json()
    cid = col["collection_id"]
    bad = c.patch(f"/v1/collections/{cid}", headers=H,
                  json={"document_schema": {"x-compare": [{"left": "a", "op": "before", "right": "b"}]}})
    assert bad.status_code == 422 and "Invalid document_schema" in bad.text
    assert c.patch(f"/v1/collections/{cid}", headers=H, json={"document_schema": SCENE}).status_code == 200
    r = c.post(f"/v1/collections/{cid}/documents/schema/validate", headers=H, json={"start": 9, "end": 4}).json()
    assert r["valid"] is False and r["violations"] == ["(root): start (9) must be less than end (4)"]


def test_mixpeeks_own_validator_tests_pass_here(tmp_path):
    repo = os.environ.get("MINIPEEK_MIXPEEK_REPO")
    src = Path(repo or "-") / "server/tests/unit/shared/collection/test_document_schema_validation.py"
    if not repo or not src.exists():
        pytest.skip("set MINIPEEK_MIXPEEK_REPO to a Mixpeek checkout to run its validator tests here")
    shim = tmp_path / "shared" / "collection"
    shim.mkdir(parents=True)
    (tmp_path / "shared" / "__init__.py").write_text("")
    (shim / "__init__.py").write_text("")
    (shim / "document_schema_validation.py").write_text(
        "from minipeek.doc_schema import *  # noqa\nfrom minipeek.doc_schema import SYSTEM_FIELDS, MAX_COMPARE_RULES, "
        "extract_user_fields, validate_document_schema, validate_json_schema_itself  # noqa\n")
    (tmp_path / "test_mixpeek_dsv.py").write_text(src.read_text())
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path / "test_mixpeek_dsv.py")],
                       env={**os.environ, "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
