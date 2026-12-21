"""A retriever-built field is selected on tuning cases, confirmed locally and replayed after import."""
import json
import sys
from pathlib import Path

import pytest
import yaml

from minipeek import cli, cloud, registry
from minipeek.evaluate import heldout_ids
from minipeek.experiments import passes
from minipeek.service import Service
from minipeek.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extractor_trial as trial  # noqa: E402
sys.path.pop(0)


def test_find_extractor(home, monkeypatch, capsys):
    cards = [{"kind": "extractor", "subject_id": "face_identity_extractor@v1", "modalities_in": ["image", "video"]},
             {"kind": "plugin", "subject_id": "speaker_segments@v1", "modalities_in": ["audio"], "local": "yes",
              "function_writes": "speaker: text", "use": "sample"}]
    monkeypatch.delenv("MINIPEEK_REGISTRY_CATALOG", raising=False)
    monkeypatch.setattr(registry, "_extractor_cards", lambda: cards)
    record = registry.find("speaker segments", kind="extractor", local_only=True)["items"][0]
    assert record["subject_id"] == "speaker_segments@v1" and record["use"] == "sample"
    assert registry.find("speaker", kind="extractor", modality="image")["items"] == []
    assert [c["subject_id"] for c in registry.find("face_identity_extractor@v1", kind="extractor")["items"]] == ["face_identity_extractor@v1"]
    assert registry.find("face_identity_extractor@v2", kind="extractor")["items"] == []
    assert cli.main(["registry", "find", "face", "--kind", "extractor"]) == 0
    item = json.loads(capsys.readouterr().out)["items"][0]
    assert item["subject_id"] == "face_identity_extractor@v1" and item["modalities_in"] == ["image", "video"]


def test_trial_offline_and_roundtrip(home, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("a local trial tried to call Cloud")

    monkeypatch.setattr(cloud, "_http", offline)
    out = home / "trial"
    assert trial.run(out)
    report = json.loads((out / "trial.json").read_text())
    assert report["accepted"]
    base, winner = report["candidates"].values()
    assert base["heldout"]["overall"]["f2"] == 0.75
    assert winner["heldout"]["overall"]["f2"] == 1
    tuning, held = [set(q["query_id"] for q in winner[s]["queries"]) for s in ("tuning", "heldout")]
    assert len(tuning) == 8 and len(held) == 4 and tuning.isdisjoint(held)
    assert trial.digest((out / "dataset.json").read_text()) == report["dataset_sha256"]
    name = next(n for n in report["candidates"] if not n.endswith("-base"))
    raw = (out / f"{name}.yaml").read_text()
    assert trial.digest(raw) == winner["manifest_sha256"]
    assert "_retriever_transform" not in raw and "retriever_transform:" in raw
    assert len(yaml.safe_load(raw)["seed"][0]["objects"]) == 9
    svc = Service(Store(home / "clean"))
    assert svc.apply_manifest(raw)["success"]
    assert svc.execute(svc.ns(name), "by_code", {"inputs": {"query": "AB-1"}})["documents"][0]["sku"] == "p1"
    kinds = [json.loads(line)["kind"] for line in (out / "store/events.jsonl").read_text().splitlines()]
    assert kinds.count("candidate") == 2 and kinds.count("decision") == 1
    with pytest.raises(FileExistsError):
        trial.run(out)


def test_a_candidate_whose_stage_cannot_run_is_refused_before_scoring(home, monkeypatch):
    """Without the template library the retriever that builds the second collection cannot run. Both candidates
    used to score the same empty collection and tie at 0.25; now the first one is refused, naming the stage."""
    monkeypatch.setattr(cloud, "_http", lambda *a, **k: pytest.fail("a local trial tried to call Cloud"))
    monkeypatch.setitem(sys.modules, "jinja2", None)  # `import jinja2` now raises ImportError
    out = home / "trial"
    with pytest.raises(ValueError, match="did not build.*jinja2"):
        trial.run(out)
    report = json.loads((out / "trial.json").read_text())
    assert report["status"] == "failed" and not any("tuning" in c for c in report["candidates"].values())


def test_gate():
    def result(scores):
        return {"overall": {"f2": sum(scores) / len(scores)},
                "queries": [{"query_id": str(i), "f2": s} for i, s in enumerate(scores)]}

    base = result([1, 0, 0])
    assert passes(base, result([1, 1, 0]), 0.6)
    assert not passes(base, result([1, 1, 0]), 0.8)
    assert not passes(base, result([0, 1, 1]), 0.6)
    assert not passes(base, base, 0.0)
    assert not passes(base, result([1, 1]), 0.0)


def test_named_holdout_is_frozen_for_scoring_and_replay(home, monkeypatch):
    from minipeek.experiments import ExtractorTrial

    monkeypatch.setenv("MIXPEEK_API_KEY", "test")
    svc = Service(Store(home / "named"))
    data = trial.dataset()
    data["metadata"] = {"heldout_ids": ["q2", "q11"]}
    run = ExtractorTrial(svc, home / "named-report", "Find a product", "by_code", data, minimum=1.0)
    for name, upper in (("original", False), ("normalized", True)):
        assert svc.apply_manifest(trial.manifest(name, upper))["success"]
        run.score(name, name)
    assert run.confirm() == "normalized"
    assert run.report["heldout_count"] == 2
    for candidate in run.report["candidates"].values():
        assert not {"q2", "q11"}.intersection(q["query_id"] for q in candidate["tuning"]["queries"])
        assert [q["query_id"] for q in candidate["heldout"]["queries"]] == ["q2", "q11"]

    def execute(api, method, path, key, body, ns, timeout):
        return 200, svc.execute(svc.ns(ns), "by_code", body)

    monkeypatch.setattr(cloud, "_http", execute)
    result = cloud.replay_heldout(svc, "normalized", "by_code", data, k=1)
    assert result["same"] and [q["query_id"] for q in result["queries"]] == ["q2", "q11"]
    for invalid in ([], ["unknown"], [q["query_id"] for q in data["queries"]]):
        data["metadata"]["heldout_ids"] = invalid
        with pytest.raises(ValueError, match="heldout_ids"):
            ExtractorTrial(svc, home / "invalid", "Find a product", "by_code", data, minimum=1.0)
    assert not (home / "invalid").exists()


@pytest.mark.parametrize("failure", ["wrong_id", "missing_id", "degraded", "empty_body", "error", "partial", None])
def test_replay(home, monkeypatch, failure):
    monkeypatch.setenv("MIXPEEK_API_KEY", "test")
    svc = Service(Store(home / "local"))
    assert svc.apply_manifest(trial.manifest("products", True))["success"]
    data = trial.dataset()
    seen = []

    def execute(api, method, path, key, body, ns, timeout):
        assert ns == "fresh" and path == "/v1/retrievers/by_code/execute"
        assert set(body) == {"inputs", "limit"} and body["limit"] == 1
        seen.append(body["inputs"]["query"])
        docs = svc.execute(svc.ns("products"), "by_code", body)["documents"]
        if not docs and failure == "degraded":
            return 200, {"documents": [], "degraded": [{"reason": "unavailable"}]}
        if failure == "wrong_id":
            return 200, {"documents": [{"sku": "wrong"}]}
        if failure == "missing_id":
            return 200, {"documents": [{}]}
        if failure == "empty_body":
            return 200, {}
        if failure == "partial":
            return 200, {"documents": docs, "partial": True}
        if failure == "error":
            return 503, {}
        return 200, {"documents": docs}

    monkeypatch.setattr(cloud, "_http", execute)
    report = cloud.replay_heldout(svc, "products", "by_code", data, k=1, target="fresh")
    assert report["same"] is (failure is None)
    assert {r["query_id"] for r in report["queries"]} == heldout_ids(data["dataset_name"], [q["query_id"] for q in data["queries"]])
    assert seen == ["AB-1", "AB-3", "AB-6", "AB-10"]


@pytest.mark.parametrize("quote", [{}, {"index_usd": 0.01, "unpriced_collections": ["product_codes"]}])
def test_capped_push_needs_a_complete_quote(home, monkeypatch, quote):
    monkeypatch.setenv("MIXPEEK_API_KEY", "test")
    svc = Service(Store(home / "local"))
    assert svc.apply_manifest(trial.manifest("products", True))["success"]

    def estimate(api, method, path, *args, **kwargs):
        assert path == "/v1/organizations/billing/estimate"
        return 200, {"manifest_quote": quote}

    monkeypatch.setattr(cloud, "_http", estimate)
    code, result = cloud.push(svc, "products", max_usd=1)
    assert code == cloud.REFUSED and result["status"] == "incomplete_quote"


@pytest.mark.parametrize("revision,failure", [(1, False), (None, False), (1, True)])
def test_trial_requires_revision_and_matching_replay(home, monkeypatch, revision, failure):
    monkeypatch.setenv("MIXPEEK_API_KEY", "test")
    out = home / "trial"
    remote = Service(Store(home / "remote"))
    calls = []

    def http(api, method, path, key, body=None, raw=None, query="", ns=None, **kwargs):
        calls.append(path)
        if path.endswith("/estimate"):
            return 200, {"manifest_quote": {"index_usd": 0.05, "unpriced_collections": []}}
        if path.endswith("/validate"):
            return 200, {"valid": True}
        if path.endswith("/apply"):
            assert "mode=create_only" in query
            if "dry_run=true" in query:
                return 200, {"success": True}
            assert "wait_for_seed=true" in query
            text = raw.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0].decode()
            name = yaml.safe_load(text)["parameters"][0]["default"]
            assert text == (out / f"{name}.yaml").read_text()
            assert remote.apply_manifest(text)["success"]
            return 200, {"success": True, "revisions": {name: revision},
                         "seed_batches": [{"status": "COMPLETED", "failed_objects": 0}]}
        if path.startswith("/v1/namespaces/"):
            return 200, {"namespace_id": "synthetic"}
        assert path.endswith("/execute")
        return 200, {"documents": []} if failure else remote.execute(remote.ns(ns), "by_code", body)

    monkeypatch.setattr(cloud, "_http", http)
    assert trial.run(out, push=True, max_usd=0.05) is (revision == 1 and not failure)
    assert calls.count("/v1/manifest/apply") == 2
    assert calls.count("/v1/retrievers/by_code/execute") == (4 if revision else 0)


def test_trial_cli_and_ui_share_the_experiment(home, capsys):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app

    svc = Service(Store(home / "store"))
    for name, upper in [("raw", False), ("better", True), ("equal", True)]:
        assert svc.apply_manifest(trial.manifest(name, upper))["success"]
    labels = home / "labels.json"
    labels.write_text(json.dumps(trial.dataset()))
    assert cli.main(["trial", "by_code", str(labels), "raw", "better", "equal", "--minimum", "0.9",
                     "--out", str(home / "report"), "--metric", "f1", "--goal", "Find codes"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["accepted"] and result["winner"] == "better"
    with TestClient(create_app(svc.store)) as client:
        data = client.get("/ui/experiments").json()["results"][0]
        assert data["kind"] == "extractor" and data["metric"] == "f1" and data["score"] == 1
        assert data["variants"] == 3 and data["id"] == result["id"]
        run = client.get("/ui/experiments/" + data["id"]).json()
        assert "heldout" not in run["candidates"]["equal"]
        assert run["progress"][-1]["phase"] == "Held-out"
        assert "query_input" not in json.dumps(run)
        assert client.get("/ui/static/trials.js").is_success


def test_registration_stops_on_tuning_tie(home, monkeypatch):
    svc = Service(Store(home / "store"))
    for name in ("base", "equal"):
        assert svc.apply_manifest(trial.manifest(name, True))["success"]
    labels = home / "labels.json"
    labels.write_text(json.dumps(trial.dataset()))
    monkeypatch.setattr(cloud, "_http", lambda *a, **kw: pytest.fail("unexpected registry request"))
    assert cli.main(["trial", "by_code", str(labels), "base", "equal", "--minimum", "0.9",
                     "--out", str(home / "report"), "--register", "short_text@v1"]) == 2


def test_tie_keeps_baseline_and_never_looks_at_holdout(home):
    from minipeek.experiments import ExtractorTrial

    svc = Service(Store(home / "store"))
    job = ExtractorTrial(svc, home / "out", "Codes", "by_code", trial.dataset(), minimum=0.8)
    for name in ("base", "tie"):
        assert svc.apply_manifest(trial.manifest(name, True))["success"]
        job.score(name, name)
    assert job.confirm() is None
    assert all("heldout" not in entry for entry in job.report["candidates"].values())
    with pytest.raises(ValueError):
        job.score("third", "retry")


def test_changed_manifest_cannot_be_promoted(home):
    from minipeek.experiments import ExtractorTrial

    svc = Service(Store(home / "store"))
    job = ExtractorTrial(svc, home / "out", "Codes", "by_code", trial.dataset(), minimum=0.8)
    for name in ("base", "next"):
        assert svc.apply_manifest(trial.manifest(name, name == "next"))["success"]
        job.score(name, name)
    svc.create_bucket(svc.ns("next"), {"bucket_name": "later"})
    with pytest.raises(ValueError, match="manifest changed"):
        job.confirm()
    assert job.report["status"] == "failed"


def test_progress_is_per_task_and_excludes_private_paths(home):
    from minipeek.experiments import save_progress

    item = {"id": "ingest/codes", "status": "running", "artifact_path": "/private/path",
            "history": [{"kind": "trial", "after": 0, "change": "test", "api_key": "never copy"}]}
    from minipeek.experiments import get

    p = save_progress(home, "codes", "Product extraction", [item])
    first = get(home, p)
    assert first["candidates"]["ingest/codes"]["history"][0]["after"] == 0
    assert "never copy" not in json.dumps(first) and "private/path" not in json.dumps(first)
    item["status"] = "verified"
    assert save_progress(home, "codes", "Product extraction", [item]) == p
    second = get(home, p)
    assert second["created_at"] == first["created_at"] and second["status"] == "stopped"
    with pytest.raises(ValueError):
        save_progress(home, "codes", "Product extraction", [item, item])
    with pytest.raises(ValueError):
        save_progress(home, "../escape", "Product extraction", [item])


def test_registry_uses_a_configured_local_catalog_without_calling_cloud(home, monkeypatch):
    catalog = home / "catalog.json"
    catalog.write_text(json.dumps({"plugins": [{"name": "code_extractor", "version": "v2",
                                                "reads": {"raw": "text"}, "writes": {"code": "string"}}]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(catalog))
    monkeypatch.setattr(registry, "_extractor_cards", lambda: pytest.fail("unexpected network"))
    result = registry.find("code", kind="extractor")
    assert result["source"] == "local" and result["items"][0]["subject_id"] == "code_extractor@v2"
