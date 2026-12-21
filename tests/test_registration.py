"""An extractor trial is local unless explicitly registered. Approval comes from a fresh registry read."""
import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from minipeek import cloud, experiments, plugins, registration

REF = "short_text@v1"
YAML = b"""name: short_text
version: v1
extends: text_extractor/v1
input: {field: opening}
output: {vector_index: {model: test, dimensions: 4}}
"""
MANIFEST = """collections:
- feature_extractor: {feature_extractor_name: short_text, version: v1}
seed: [{objects: [{texts: {opening: private}}]}]
"""


@pytest.fixture()
def scored(home, monkeypatch):
    monkeypatch.setenv("MIXPEEK_API_KEY", "local-test-key")
    monkeypatch.setattr(plugins, "REGISTRY", {})
    path = home / "plugins"
    path.mkdir()
    (path / "text.yaml").write_bytes(YAML)
    plugins.load(path)
    data = {"dataset_name": "private", "relevance_field": "sku", "metadata": {"heldout_ids": ["q2"]},
                "queries": [{"query_id": "q1"}, {"query_id": "q2"}]}
    svc = SimpleNamespace(store=SimpleNamespace(root=home), ns=lambda n: n,
                          export_manifest=lambda n: MANIFEST if n == "best" else "collections: []")
    trial = experiments.ExtractorTrial(svc, home / "trial", "private", "lookup", data, minimum=.8)

    def score(svc, ns, *args, **kwargs):
        value = int(ns == "best")
        return {"queries": [{"query_id": "q2", "f2": value}], "overall": {"f2": value}}

    monkeypatch.setattr(experiments, "evaluate", score)
    trial.score("base", "first")
    trial.score("best", "second")
    assert trial.confirm() == "best"
    return trial


def test_register_only_yaml_then_recheck(scored, monkeypatch):
    calls, rows, uploads = [], [], []
    sid = "sub_trial_1"

    def http(api, method, path, key, body, timeout):
        assert key == "local-test-key" and "private" not in json.dumps(body)
        calls.append((method, path))
        if path.endswith("/submissions"):
            return 200, {"submissions": rows}
        if path.endswith("/uploads"):
            assert body["name"] == "short_text" and body["version"] == "v1"
            return 201, {"submission_id": sid, "presigned_url": "https://blob.amazonaws.com/key?signature=hidden"}
        if path.endswith("/confirm"):
            assert body["file_size_bytes"] == len(uploads[0])
            rows.append({"extractor_name": "short_text", "version": "v1", "submission_id": sid})
            return 202, {"status": "validating"}
        assert method == "GET" and path.endswith("/" + sid)
        row = dict(**rows[0], status="approved", manifest_valid=True, kind="registry_backed", extractor_id="test",
                   code_hash=hashlib.sha256(uploads[0]).hexdigest(), verdict_token="secret",
                   validation={"embedding_dim": 4, "digest": {"manifest": hashlib.sha256(YAML).hexdigest()}})
        return 200, {"submission": row}

    monkeypatch.setattr(cloud, "_http", http)
    monkeypatch.setattr(registration, "_put", lambda url, raw: uploads.append(raw))
    receipt = registration.register(scored, REF)
    assert receipt["submission_id"] == sid and receipt["status"] == "approved"
    with zipfile.ZipFile(io.BytesIO(uploads[0])) as z:
        assert z.namelist() == ["plugin.yaml"] and z.read("plugin.yaml") == YAML
    kept = json.dumps(experiments.get(scored.root, scored.id))
    assert "secret" not in kept and "signature" not in kept
    calls.clear()
    assert registration.register(scored, REF) == receipt
    assert [m for m, _ in calls] == ["GET", "GET"] and len(uploads) == 1
    monkeypatch.setattr(cloud, "_http", lambda *a, **kw: (503, {}))
    with pytest.raises(ValueError, match="503"):
        registration.register(scored, REF)
    assert "registry" not in scored.report and scored.report["status"] == "local"
    assert scored.report["progress"][-1]["phase"] == "Registry" and scored.report["progress"][-1]["state"] == "failed"
    monkeypatch.setattr(cloud, "_http", http)  # the registry is back: the same trial registers
    assert registration.register(scored, REF) == receipt


@pytest.mark.parametrize("change", ["quality", "dataset", "manifest", "file", "plugin", "other"])
def test_fail_before_sending(scored, monkeypatch, change):
    monkeypatch.setattr(cloud, "_http", lambda *a, **kw: pytest.fail("unverified upload"))
    if change == "quality":
        scored.report["candidates"]["best"]["heldout"]["overall"]["f2"] = 0
    if change == "dataset":
        (scored.out / "dataset.json").write_text("{}")
    if change == "manifest":
        scored.svc.export_manifest = lambda name: "collections: []"
    if change == "file":
        (scored.out.parent / "plugins" / "text.yaml").write_bytes(YAML + b"# changed")
    if change == "plugin":
        plugins.REGISTRY[REF]["kind"] = "python"
    with pytest.raises(ValueError):
        registration.register(scored, "other@v1" if change == "other" else REF)


@pytest.mark.parametrize("case", ["duplicate", "pending", "rejected", "wrong_id", "wrong_archive", "wrong_plugin",
                                  "wrong_dim", "truncated", "missing"])
def test_reject_incomplete_or_different_records(scored, monkeypatch, case):
    _, stamp, data = registration._candidate(scored, REF)
    one = {"extractor_name": "short_text", "version": "v1", "submission_id": "sub_demo"}
    row = dict(**one, kind="registry_backed", status="approved", extractor_id="ok", manifest_valid=True,
               code_hash=hashlib.sha256(data).hexdigest(), validation={"digest": {"manifest": stamp}, "embedding_dim": 4})
    listing = {"submissions": [one]}
    if case == "duplicate":
        listing["submissions"].append(one)
    elif case == "pending":
        row["status"] = "validating"
    elif case == "rejected":
        row["status"] = "rejected"
    elif case == "wrong_id":
        row["submission_id"] = "sub_different"
    elif case == "wrong_archive":
        row["code_hash"] = "changed"
    elif case == "wrong_plugin":
        row["validation"]["digest"]["manifest"] = "changed"
    elif case == "wrong_dim":
        row["validation"]["embedding_dim"] = 128
    elif case == "truncated":
        listing = {"submissions": [], "total": 101}
    elif case == "missing":
        listing = {}

    def http(api, method, path, *args, **kwargs):
        assert method == "GET"
        return 200, listing if path.endswith("/submissions") else {"submission": row}

    monkeypatch.setattr(cloud, "_http", http)
    with pytest.raises(ValueError):
        registration.register(scored, REF, timeout=0)
    assert scored.report["progress"][-1]["state"] == "failed" and "registry" not in scored.report


def test_reject_unexpected_storage():
    with pytest.raises(ValueError, match="host"):
        registration._put("https://example.org/file?signature=hidden", YAML)
