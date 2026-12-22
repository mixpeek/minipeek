"""A key a model labelled may score a publication when it declares so: the model, its family, the prompt version, two or
more independent passes and their agreement per label list. score.yaml then names the basis model_drafted (the word
Mixpeek's publishing check knows) with the labelling beside it, every candidate says its family and one of the
labeller's family is reported as not independent, choose calls a win win_on_model_labels, and publish sends it to the
publisher's own org only. An undeclared model key stays a proxy."""
import json

import pytest
import yaml

from minipeek import choose, cli, measure, publish, trials
from minipeek.measure import MeasureError, load_key
from minipeek.publish import PushError

S = lambda a, b: {"start": a, "end": b}  # noqa: E731
LAB = {"model": "labeller-x", "family": "fam-a", "prompt_version": "v3", "passes": 2, "agreement": {"cuts": 0.93}}
FACTS = {"code_hash": "sha256:" + "a" * 64, "commit": "b" * 40, "cost_per_item_usd": 0.0, "not_tried": [],
         "looked_at": {"by": "a", "built_by": "b", "sources": ["v1"]}}


def _key(n=22, tune=2, **over):
    return {"dataset": "cuts", "version": 1, "truth": "model", "labelling": LAB, "measures": ["cut_f1"], "tolerance_s": 0.1,
            "heldout_ids": [f"v{i}" for i in range(n)],
            "objects": {f"v{i}": {"length": 10, "spans": [S(0, 5), S(5, 10)]} for i in range(n + tune)}, **over}


@pytest.mark.parametrize("change, says", [
    ({"truth": "person"}, "describes a model's labels"),
    ({"labelling": {**LAB, "passes": 1}}, "2 or more"),
    ({"labelling": {k: v for k, v in LAB.items() if k != "family"}}, "labelling.family"),
    ({"labelling": {**LAB, "agreement": {}}}, "agreement"),
    ({"labelling": {**LAB, "agreement": {"cuts": 1.4}}}, "agreement"),
    ({"labelling": {**LAB, "by_hand": True}}, "unknown field"),
])
def test_a_labelling_block_that_says_too_little_is_refused(change, says):
    with pytest.raises(MeasureError, match=says):
        load_key(_key(**change))


def test_the_listing_says_a_model_labelled_it_and_never_a_person():
    words = measure.basis_words(load_key(_key()))
    assert "labeller-x" in words and "2 independent passes" in words and "v3" in words and "0.93" in words
    assert "not a person's" in words
    assert measure.basis_words({"truth": "model"}) == "a model's labels, a stand-in for truth"


def _report(tmp_path, monkeypatch, key, facts):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    right = {o: {"spans": v["spans"]} for o, v in key["objects"].items()}
    kf, out = p("key.json", key), str(tmp_path / "score.yaml")
    args = ["measure", kf, p("best.json", right), "--baseline", f"kin={p('kin.json', right)}", "--split", "heldout",
            "--rerun", p("again.json", right), "--score-report", out, "--facts", p("facts.json", facts)]
    assert cli.main(["measure", "--freeze", kf]) == 0
    return cli.main(args), out


def test_score_yaml_names_the_basis_and_flags_a_candidate_of_the_labellers_family(tmp_path, monkeypatch, capsys):
    code, out = _report(tmp_path, monkeypatch, _key(), {**FACTS, "families": {"candidate": "fam-b", "kin": "FAM-A"},
                                                        "models": {"candidate": [], "kin": ["kin-model"]}})
    assert code == 0, capsys.readouterr().err
    rep = yaml.safe_load(open(out))
    assert rep["test"]["truth"] == "model" and rep["test"]["basis"] == "model_labels"
    assert rep["test"]["basis_words"] == "labelled by a model, not checked by a person"
    assert rep["test"]["labelling"] == LAB
    assert rep["candidates"]["candidate"]["independent"] is True and rep["candidates"]["candidate"]["family"] == "fam-b"
    kin = rep["candidates"]["kin"]
    assert kin["independent"] is False and "fam-a" in kin["not_independent"]
    assert rep["candidates"]["candidate"]["models"] == [] and kin["models"] == ["kin-model"]   # a rule's [] is stated


def test_a_model_labelled_report_needs_every_candidates_family(tmp_path, monkeypatch, capsys):
    code, _ = _report(tmp_path, monkeypatch, _key(), {**FACTS, "families": {"candidate": None},
                                                      "models": {"candidate": [], "kin": []}})
    assert code == 2 and "missing kin" in capsys.readouterr().err


def test_a_model_labelled_report_needs_every_candidates_models_and_one_running_the_labeller_is_not_independent(
        tmp_path, monkeypatch, capsys):
    fam = {"candidate": "fam-b", "kin": None}
    code, _ = _report(tmp_path, monkeypatch, _key(), {**FACTS, "families": fam, "models": {"candidate": []}})
    assert code == 2 and "missing kin" in capsys.readouterr().err
    again = tmp_path / "again"
    again.mkdir()
    code, out = _report(again, monkeypatch, _key(), {**FACTS, "families": fam, "models": {"candidate": ["Labeller-X"], "kin": []}})
    assert code == 0, capsys.readouterr().err
    cand = yaml.safe_load(open(out))["candidates"]["candidate"]
    assert cand["independent"] is False and "labeller's own model" in cand["not_independent"]


def test_an_undeclared_model_key_still_cannot_score_a_publication(tmp_path, monkeypatch, capsys):
    key = {k: v for k, v in _key().items() if k != "labelling"}
    code, _ = _report(tmp_path, monkeypatch, key, FACTS)
    assert code == 2 and "unless the key declares them" in capsys.readouterr().err


def test_choose_calls_it_a_win_on_model_labels_and_publish_keeps_it_in_the_org(tmp_path):
    assert choose.basis(load_key(_key())) == "model-labelled"
    assert choose.basis(load_key({k: v for k, v in _key().items() if k != "labelling"})) == "proxy"
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "plugin.yaml").write_text("name: cut_fn\nversion: v1\n")
    (rec / "run.py").write_text("def run(item, params): ...\n")
    (rec / "choice.json").write_text(json.dumps({"outcome": "win_on_model_labels", "promotable": True, "kept": True,
                                                 "heldout": {"board": "x", "measure_wins": True}}))
    assert publish.plan(rec)["visibility"] == "private"
    (rec / "plugin.yaml").write_text("name: cut_fn\nversion: v1\nvisibility: public\n")
    good = {"winner": "cut", "verdict": {"wins": True}, "rerun": {"a/a": 1.0}, "cost_per_item_usd": 0.0,
            "looked_at": {"by": "a"}, "candidates": {"cut": {"independent": True, "models": []}},
            "test": {"truth": "model", "basis": "model_labels", "labelling": LAB}}
    (rec / "score.yaml").write_text(yaml.safe_dump(good))
    publish.public_score(rec)  # minipeek's own rules for a model-labelled score hold
    # the registry's validator (Mixpeek bar.py at the commit preflight.TARGET names) lists only a person's labels or a
    # fact from the source: refused before anything is sent, with the basis kept as measured
    with pytest.raises(PushError, match="basis 'model_labels' is not one the target accepts"):
        publish.plan(rec, public=True)
    for bad, says in ((dict(good, test={**good["test"], "basis": "model_drafted"}), "measure it again"),
                      (dict(good, test={**good["test"], "labelling": {**LAB, "passes": 1}}), "two or more"),
                      (dict(good, test={**good["test"], "labelling": {**LAB, "agreement": {}}}), "agreement"),
                      (dict(good, candidates={"cut": {"independent": False, "models": []}}), "labeller's own model family"),
                      (dict(good, candidates={"cut": {"models": []}}), "not stated as independent"),
                      (dict(good, candidates={"cut": {"independent": True}}), "lists no models"),
                      (dict(good, candidates={"cut": {"independent": True, "models": ["labeller-x"]}}), "labeller's own model"),
                      (dict(good, winner=None), "names no winner"),
                      (dict(good, verdict={"wins": False}), "names no winner"),
                      ({k: v for k, v in good.items() if k != "rerun"}, "rerun")):
        (rec / "score.yaml").write_text(yaml.safe_dump(bad))
        with pytest.raises(PushError, match=says):
            publish.plan(rec, public=True)


def test_the_trials_board_names_the_declared_basis():
    assert "basis_words" in open(trials.__file__).read()


def test_score_yaml_names_no_winner_when_measure_says_no_win(tmp_path, monkeypatch, capsys):
    key = _key()
    right = {o: {"spans": v["spans"]} for o, v in key["objects"].items()}
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    kf, out = p("key.json", key), str(tmp_path / "score.yaml")
    assert cli.main(["measure", "--freeze", kf]) == 0
    args = ["measure", kf, p("same.json", right), "--baseline", f"kin={p('kin.json', right)}", "--split", "heldout",
            "--rerun", p("again.json", right), "--score-report", out,
            "--facts", p("facts.json", {**FACTS, "families": {"candidate": None, "kin": None},
                                        "models": {"candidate": [], "kin": []}})]
    assert cli.main(args) == 0, capsys.readouterr().err
    rep = yaml.safe_load(open(out))
    assert rep["winner"] is None and rep["measured"] == "candidate" and rep["verdict"]["wins"] is False   # a tie
