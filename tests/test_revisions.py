"""An applied manifest is a numbered revision, in Mixpeek's shape, and a manifest can be compared with one."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml
from fastapi.testclient import TestClient

from minipeek import revisions
from minipeek.server import create_app
from minipeek.store import Store


@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    return TestClient(create_app(Store(tmp_path)))


def body(*buckets, name="rev", **more):
    return yaml.safe_dump({"version": "1.0", "namespaces": [{"name": name}], "buckets": [
        {"name": b, "namespace": name, "schema": {"properties": {"title": {"type": "string"}}}} for b in buckets], **more})


def apply(http, text, **q):
    r = http.post("/v1/manifest/apply", content=text, headers={"content-type": "application/x-yaml"}, params=q)
    assert r.status_code == 200, r.text
    return r.json()


def diff(http, text, n):
    return http.post("/v1/manifest/diff", content=text, headers={"content-type": "application/x-yaml"},
                     params={"against_revision": n})


def test_each_apply_is_the_next_revision_and_a_dry_run_is_none(http):
    assert apply(http, body("a"), dry_run=True)["revisions"] is None
    assert apply(http, body("a"))["revisions"] == {"rev": 1}
    assert apply(http, body("a", "b"))["revisions"] == {"rev": 2}


def test_a_manifest_is_compared_with_a_revision_and_not_with_what_is_live(http):
    apply(http, body("a"))
    apply(http, body("a", "b"))
    one = diff(http, body("a", "b"), 1).json()
    assert [x["name"] for x in one["to_create"]] == ["b"] and not one["in_system_only"] and not one["differences"]
    assert diff(http, body("a", "b"), 2).json() == {"to_create": [], "in_system_only": [], "differences": []}
    assert [x["name"] for x in diff(http, body("a"), 2).json()["in_system_only"]] == ["b"]


def test_what_cannot_be_compared_is_refused(http):
    apply(http, body("a"))
    assert diff(http, body("a"), 9).status_code == 404
    two = yaml.safe_dump({"version": "1.0", "namespaces": [{"name": "rev"}, {"name": "other"}]})
    assert diff(http, two, 1).status_code == 400
    assert diff(http, body("a"), 0).status_code == 422


def test_no_secret_value_is_kept_and_a_reference_is(tmp_path):
    m = {"namespaces": [{"name": "n"}], "x": {"api_key": "sk-1", "token": "${secrets.T}", "deep": [{"password": "p"}]}}
    assert revisions.record(tmp_path, m) == {"n": 1}
    got = revisions.get(tmp_path, "n", 1)["x"]
    assert got == {"api_key": revisions.REDACTED, "token": "${secrets.T}", "deep": [{"password": revisions.REDACTED}]}
    assert b"sk-1" not in b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())


def test_two_applies_at_once_get_two_numbers_and_a_name_is_never_a_path(tmp_path):
    m = {"namespaces": [{"name": "../up/n"}]}
    with ThreadPoolExecutor(8) as ex:
        got = [r["../up/n"] for r in ex.map(lambda _: revisions.record(tmp_path / "s", m), range(24))]
    assert sorted(got) == list(range(1, 25)) and revisions.latest(tmp_path / "s", "../up/n") == 24
    assert [p.name for p in tmp_path.iterdir()] == ["s"] and not list(tmp_path.rglob("*.tmp"))


def test_a_trial_is_an_applied_revision_and_the_score_of_what_it_wrote(tmp_path, monkeypatch, capsys):
    """Apply a manifest, score its collection against a key, change nothing but the pieces, and score again."""
    import json

    from minipeek import cli

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    fields = {"asset": "string", "start_time": "number", "end_time": "number", "role": "string"}
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"dataset": "roles", "version": 1, "truth": "person", "objects": {
        "v1": {"length": 10, "spans": [{"start": 0, "end": 4, "label": "a"}, {"start": 4, "end": 10, "label": "b"}]}}}))
    for n, cut in ((1, 9), (2, 4)):
        rows = [{"asset": "v1", "start_time": 0, "end_time": cut, "role": "a"},
                {"asset": "v1", "start_time": cut, "end_time": 10, "role": "b"}]
        f = tmp_path / "m.yaml"
        f.write_text(yaml.safe_dump({"version": "1.0", "namespaces": [{"name": "trial"}], "buckets": [
            {"name": f"in{n}", "namespace": "trial", "schema": {"properties": {k: {"type": t} for k, t in fields.items()}}}],
            "collections": [{"name": f"pieces{n}", "namespace": "trial", "source": {"type": "bucket", "bucket": f"in{n}"},
                             "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                   "field_passthrough": [{"source_path": k} for k in fields]}}],
            "seed": [{"bucket": f"in{n}", "objects": rows}]}))
        assert cli.main(["apply", str(f)]) == 0
        capsys.readouterr()
        assert cli.main(["measure", str(key), "--namespace", "trial", "--collection", f"pieces{n}", "--match", "asset",
                         "--label-field", "role"]) == 0
        got = json.loads(capsys.readouterr().out)
        assert got["revision"] == n and got["measures"]["cut_f1"] == (1.0 if n == 2 else 0.0)
