"""Before a release is attempted, preflight says every reason the registry would refuse it: a truth or basis the
target validator does not list, a score.yaml it cannot read, a code hash of another version, a record its loader
refuses. It reports; it never renames a basis."""
import os
import subprocess
import types
from pathlib import Path

import pytest
import yaml

from minipeek import preflight
from test_publish import target_report


def _rec(tmp_path, report):
    rec = tmp_path / "rec"
    rec.mkdir(exist_ok=True)
    (rec / "plugin.yaml").write_text("name: cut_fn\nversion: v1\nvisibility: public\n")
    (rec / "run.py").write_text("def run(item, params): ...\n")
    (rec / "score.yaml").write_text(yaml.safe_dump(report))
    return rec


def _key(tmp_path, truth="person", groups=20, **kw):
    objs = {f"o{i}": {"source": f"s{i % groups}", "values": {"n": i}} for i in range(groups * 3)}
    k = {"dataset": "d", "version": 1, "truth": truth, "objects": objs, **kw}
    p = tmp_path / f"key-{truth}-{groups}.yaml"
    p.write_text(yaml.safe_dump(k))
    return p


@pytest.fixture(autouse=True)
def _no_checkout(monkeypatch):
    monkeypatch.delenv("MINIPEEK_MIXPEEK_REPO", raising=False)


def test_a_report_the_target_lists_has_no_problems(tmp_path):
    out = preflight.record_problems(_rec(tmp_path, target_report()), public=True)
    assert out["problems"] == [] and "35d684c5f49" in out["validators"][0]


@pytest.mark.parametrize("change, says", [
    ({"test": {**target_report()["test"], "truth": "model", "basis": "model_labels"}}, "model_labels' is not one"),
    ({"test": {**target_report()["test"], "basis": "synthetic_data"}}, "synthetic_data' is not one"),
    ({"commit": "abc"}, "full commit id"),
    ({"code_hash": None}, "no code_hash"),
    ({"candidates": {"a": {"kind": "mine", "items": {"s0/a": 1.0}}}}, "kind must be one of"),
    ({"not_tried": []}, "not_tried"),
])
def test_what_the_target_refuses_is_named_before_sending(tmp_path, change, says):
    out = preflight.record_problems(_rec(tmp_path, target_report(**change)), public=True)
    assert any(says in p for p in out["problems"]), out["problems"]


def test_the_basis_is_reported_never_renamed(tmp_path):
    rep = target_report(test={**target_report()["test"], "truth": "model", "basis": "model_labels"})
    rec = _rec(tmp_path, rep)
    preflight.record_problems(rec, public=True)
    assert yaml.safe_load((rec / "score.yaml").read_text())["test"]["basis"] == "model_labels"


def test_the_target_loader_and_code_hash_when_its_environment_imports(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(load_record=lambda folder: object(), code_hash=lambda spec: "d" * 64)
    monkeypatch.setattr(preflight, "target_records", lambda repo: fake)
    out = preflight.record_problems(_rec(tmp_path, target_report()), public=True)
    assert any("not this record's" in p for p in out["problems"])

    def refuse(folder):
        raise ValueError("plugin.yaml: supersedes is a version name")
    monkeypatch.setattr(preflight, "target_records", lambda repo: types.SimpleNamespace(load_record=refuse))
    out = preflight.record_problems(_rec(tmp_path, target_report()), public=False)
    assert out["problems"] == ["the target's record loader refuses it: plugin.yaml: supersedes is a version name"]


def test_at_the_start_a_key_says_whether_its_score_could_list(tmp_path):
    assert preflight.key_problems(_key(tmp_path, groups=60))["problems"] == []  # a third held out: 20 groups
    lab = {"model": "m", "family": "f", "prompt_version": "v1", "passes": 2, "agreement": {"values": 0.9}}
    got = preflight.key_problems(_key(tmp_path, truth="model", groups=60, labelling=lab))
    assert got["basis"] == "model_labels" and any("not one the target accepts" in p for p in got["problems"])
    assert any("at least 20" in p for p in preflight.key_problems(_key(tmp_path, groups=9))["problems"])
    assert preflight.key_problems(_key(tmp_path, groups=9), public=False)["problems"] == []


def test_the_copy_matches_a_reachable_target_validator(tmp_path):
    """minipeek's copy of the target's rules agrees with Mixpeek's bar.py on main, read from a checkout's committed
    bytes (MINIPEEK_MIXPEEK_REPO or ~/Dev/mixpeek); skipped where no checkout is reachable."""
    repo = Path(os.environ.get("MINIPEEK_MIXPEEK_REPO_FOR_TESTS") or Path.home() / "Dev" / "mixpeek")
    if not (repo / ".git").exists():
        pytest.skip("no Mixpeek checkout to compare with")
    got = subprocess.run(["git", "-C", str(repo), "show", "origin/main:server/shared/plugins/bar.py"],
                         capture_output=True, text=True)
    if got.returncode:
        pytest.skip("the checkout has no origin/main bar.py")
    (tmp_path / "server" / "shared" / "plugins").mkdir(parents=True)
    (tmp_path / "server" / "shared" / "plugins" / "bar.py").write_text(got.stdout)
    r = preflight.rules(tmp_path)
    for k in ("bases", "basis_of_truth", "min_sources", "kinds"):
        assert r[k] == preflight.TARGET[k], f"Mixpeek's bar.py changed {k}: update preflight.TARGET and its commit"
    assert preflight.target_bar(tmp_path).problems(target_report(), "c" * 64) == []
