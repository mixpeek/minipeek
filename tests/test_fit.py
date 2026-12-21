"""minipeek fit: a genuine weight update on the tuning split, kept in MVS, read back by a new process, scored on
held-out labels a person made."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from minipeek import cli, fit, measure, mvs, trials, tune_extractor
from minipeek.store import Store

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fit_demo", REPO / "scripts" / "fit_demo.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


@pytest.fixture
def key(tmp_path, home):
    return demo.make_key(tmp_path / "data")


def _fit(key, version="1", **kw):
    return fit.fit(key, target="topic", name="topics", version=version, embed="text", **kw)


def test_the_demo_trains_restarts_clean_from_mvs_and_beats_the_majority_on_person_labels(tmp_path, monkeypatch):
    for k, v in {"MINIPEEK_EMBEDDINGS": "hash", "MINIPEEK_HOME": str(tmp_path / "x"), "HF_HUB_OFFLINE": "1",
                 "MINIPEEK_REGISTRY": "off"}.items():
        monkeypatch.setenv(k, v)  # demo() sets these; monkeypatch puts them back
    out = demo.demo(tmp_path / "demo")
    assert out["weights_moved_l2"] > 0 and out["final_loss"] < out["initial_loss"] / 10
    assert out["heldout_value_accuracy"] >= 0.8 and out["majority_baseline"] <= 0.4
    assert out["wins"]


def test_linear_moves_the_weights_and_lowers_the_loss_and_never_sees_held_out(key):
    got = _fit(key)
    assert got["fit"]["weights_moved_l2"] > 0
    assert got["fit"]["final_loss"] < got["fit"]["initial_loss"]
    m = fit.Model.load("topics@1")
    k = measure.load_key(key)
    held = set(measure.split_ids(k, "heldout"))
    assert set(m.card["training_ids"]) <= set(measure.split_ids(k, "tuning"))
    assert not held & set(m.card["training_ids"])
    assert m.card["key"]["truth"] == "person" and m.card["key"]["labelled_by"] == "reviewer-1"
    assert m.card["key"]["key_sha256"] == measure._sha(k) and m.card["seed"] == 0
    assert set(m.tensors) == {"W", "b", "mean", "scale"} and m.tensors["W"].dtype == np.float32


def test_a_fit_never_reads_a_held_out_objects_media(key, monkeypatch):
    k = measure.load_key(key)
    held = set(measure.split_ids(k, "heldout"))
    seen = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: seen.append(self.stem) or real(self))
    _fit(key)
    assert seen and not held & set(seen)


def test_the_same_seed_gives_the_same_weights(key):
    _fit(key, "1")
    _fit(key, "2")
    a, b = fit.Model.load("topics@1"), fit.Model.load("topics@2")
    assert np.array_equal(a.tensors["W"], b.tensors["W"])


def test_the_model_lives_in_one_mvs_namespace_a_card_row_and_one_row_per_tensor(key):
    _fit(key)
    plane = Store().plane
    rows = {}
    for c in plane.read("model-topics-1"):
        for op in c["ops"]:
            rows[op[1]] = op
    card = rows.pop("card")[3]
    assert card["kind"] == "card" and card["learner"] == "linear" and card["hyperparameters"]["lr"] == 0.5
    assert {"dataset", "version", "key_sha256", "licence", "use"} <= set(card["key"])
    assert card["created_at"] and card["metrics"]["tuning"]["value_accuracy"] > 0.9
    shapes = {op[3]["name"]: (op[3]["shape"], len(op[2]["w"])) for op in rows.values()}
    assert shapes["W"][0] == [256, 3] and shapes["W"][1] == 768


def test_a_version_is_never_overwritten(key):
    _fit(key)
    before = list(Store().plane.read("model-topics-1"))
    with pytest.raises(fit.FitError, match="never overwritten"):
        _fit(key)
    with pytest.raises(fit.FitError, match="never overwritten"):
        fit.save(Store().plane, {"name": "topics", "version": "1"}, {"W": np.zeros(2)})
    assert len(list(Store().plane.read("model-topics-1"))) == len(before)


def test_a_writer_that_loses_the_race_for_a_version_writes_nothing(home, monkeypatch):
    """Another process takes commit 1 between this writer's exists() check and its first commit."""
    plane = Store().plane
    ns = fit.namespace("race", "1")
    real_create = plane.create

    def create_then_lose(n):
        real_create(n)
        other = {"kind": "card", "name": "race", "version": "1", "tensors": []}
        assert plane.commit_at(n, 1, [("upsert", fit.CARD, {}, other, mvs._json_bytes(other))])

    monkeypatch.setattr(plane, "create", create_then_lose)
    with pytest.raises(fit.FitError, match="same time"):
        fit.save(plane, {"name": "race", "version": "1"}, {"W": np.ones(3)})
    commits = list(plane.read(ns))
    assert len(commits) == 1 and all(op[1] == fit.CARD for op in commits[0]["ops"])


def test_every_fit_is_a_trial_on_the_board_tagged_with_the_model(key):
    got = _fit(key)
    t = trials.load(Store().root, "topics-demo")[-1]
    assert t["n"] == got["trial"] and t["tags"]["model"] == "topics@1"
    assert t["note"].startswith("fit linear") and t["result"]["split"] == "tuning"


def test_predict_in_a_new_process_reads_mvs_only_and_measure_scores_it(key, tmp_path):
    _fit(key)
    env = {**os.environ, "PYTHONPATH": str(REPO), "HF_HUB_OFFLINE": "1"}
    preds = tmp_path / "preds.json"
    p = subprocess.run([sys.executable, "-m", "minipeek", "predict", "--model", "topics@1", "--key", str(key),
                        "-o", str(preds)], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    got = json.loads(preds.read_text())
    k = measure.load_key(key)
    assert sorted(got) == measure.split_ids(k, "heldout")
    r = measure.run(k, got, {"majority": demo.majority(key)}, split="heldout")
    assert r["measures"]["value_accuracy"] > r["baselines"]["majority"]["measures"]["value_accuracy"] + 0.3


def test_a_cut_short_or_tampered_model_is_refused(key):
    plane = Store().plane
    plane.create("model-broken-1")
    plane.commit("model-broken-1", [("upsert", "tensor-00000", {"w": np.ones(3, np.float32)},
                                     {"kind": "tensor", "name": "W", "shape": [3], "dtype": "float32", "sha256": "x"})])
    with pytest.raises(fit.FitError, match="no card"):
        fit.Model.load("broken@1")


def test_a_teacher_labelled_key_trains_but_cannot_make_a_score_report(tmp_path, home):
    key = demo.make_key(tmp_path / "teacher", truth="model")
    got = fit.fit(key, target="topic", name="student", version="1", embed="text")
    assert got["teacher_labels"]
    assert fit.Model.load("student@1").card["key"]["truth"] == "model"
    preds, _ = fit.predict("student@1", key, "heldout")
    k = measure.load_key(key)
    r = json.loads(json.dumps(measure.run(k, preds, split="heldout")))
    facts = {"code_hash": "x", "commit": "x", "cost_per_item_usd": 0, "not_tried": [], "looked_at": []}
    with pytest.raises(measure.MeasureError, match="may train, never score"):
        measure.score_report(r, preds, facts, {"frozen_at": "x", "key_sha256": r["key_sha256"], "first_trial_at": "x"})


def test_features_from_a_function_and_labels_as_the_target(tmp_path, home, monkeypatch):
    # numeric features: each object's file holds two numbers; the label is which is larger
    rng = np.random.default_rng(1)
    media, objects, paths = tmp_path / "m", {}, {}
    media.mkdir()
    for i in range(45):
        a, b = rng.uniform(0, 1, 2)
        (media / f"o{i}.json").write_text(json.dumps({"a": a, "b": b}))
        objects[f"o{i}"] = {"length": 10.0, "spans": [{"start": 0, "end": 10.0, "label": "a" if a > b else "b"}]}
        paths[f"o{i}"] = f"m/o{i}.json"
    k = tmp_path / "ab.key.yaml"
    k.write_text(yaml.safe_dump({"dataset": "ab", "version": 1, "truth": "source", "objects": objects}))
    (tmp_path / "ab.key.yaml.sources.json").write_text(json.dumps({"media": paths}))
    rec = tmp_path / "feats"
    rec.mkdir()
    (rec / "run.py").write_text("import json\n\ndef features(item):\n    return json.load(open(item['path']))\n")
    got = fit.fit(k, target="labels", name="ab", version="1", features=str(rec), epochs=500)
    assert got["tuning"]["label_accuracy"] >= 0.9
    preds, errors = fit.predict("ab@1", k, "heldout")
    assert not errors and all(p["spans"][0]["end"] == 10.0 for p in preds.values())
    assert measure.run(measure.load_key(k), preds, split="heldout")["measures"]["label_accuracy"] >= 0.8


def test_the_exported_record_runs_like_any_extractor(key, tmp_path):
    _fit(key)
    folder = fit.export_record("topics@1", tmp_path / "rec")
    doc = yaml.safe_load((folder / "plugin.yaml").read_text())
    assert doc["name"] == "topics" and doc["weights"]["mvs_namespace"] == "model-topics-1"
    fn, name = tune_extractor.load_function(folder)
    assert name == "topics@1"
    k = measure.load_key(key)
    media = tune_extractor.media_of(f"{key}.sources.json")
    preds = {i: tune_extractor.prediction(fn({"path": media[i], "id": i}, {})) for i in measure.split_ids(k, "heldout")}
    assert measure.run(k, preds, split="heldout")["measures"]["value_accuracy"] >= 0.8
    from minipeek import publish

    assert publish.plan(folder)["name"] == "topics"


def test_the_cli_fits_and_refuses_a_second_write(key, capsys):
    args = ["fit", str(key), "--target", "topic", "--embed", "text", "--name", "topics", "--version", "1"]
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "topics@1" and out["fit"]["final_loss"] < out["fit"]["initial_loss"]
    assert cli.main(args) == 2
    assert "never overwritten" in capsys.readouterr().err


def test_sklearn_logistic_is_stored_and_run_like_linear(key):
    pytest.importorskip("sklearn")
    got = _fit(key, learner="sklearn-logistic")
    assert got["tuning"]["value_accuracy"] >= 0.9
    preds, _ = fit.predict("topics@1", key)
    assert measure.run(measure.load_key(key), preds, split="heldout")["measures"]["value_accuracy"] >= 0.8


def test_mlp_trains_with_torch_and_predicts_without_it(key):
    pytest.importorskip("torch")
    got = _fit(key, learner="mlp", epochs=150, hidden=16)
    assert got["fit"]["weights_moved_l2"] > 0 and got["fit"]["final_loss"] < got["fit"]["initial_loss"]
    assert set(fit.Model.load("topics@1").tensors) == {"W1", "b1", "W2", "b2", "mean", "scale"}


def test_finetune_a_small_local_model_when_one_is_given(key):
    """Needs torch, transformers and a small text classification model in a local folder, named by
    MINIPEEK_FIT_TEST_BASE. Without them it is skipped: no test downloads a model."""
    base = os.environ.get("MINIPEEK_FIT_TEST_BASE")
    if not base or not Path(base).is_dir():
        pytest.skip("set MINIPEEK_FIT_TEST_BASE to a local model folder to fine-tune one")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    got = fit.fit(key, target="topic", name="ft", version="1", learner="finetune", embed="text", base=base, epochs=2)
    assert got["fit"]["weights_moved_l2"] > 0
    preds, errors = fit.predict("ft@1", key)
    assert not errors and len(preds) == len(measure.split_ids(measure.load_key(key), "heldout"))
