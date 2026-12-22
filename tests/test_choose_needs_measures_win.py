"""choose said kept and promotable on the margin alone while measure's verdict on the same held-out read was no win
(a consumer's case: 0.4783 against 0.3448 over 8 sources, the paired interval's lower end -0.0921). score.yaml named a
winner in that same run. Now kept needs measure's verdict too, the comparator's family and independence are named, a
finalist of the labeller's family is not promotable, score.yaml names no winner without a win, and publish reads
measure's verdict from choice.json."""
import json

import pytest

from minipeek import choose as ch, publish
from minipeek.publish import PushError


def _row(basis="model-labelled", base_family="gem", fin_family=None):
    return {"run": "r", "declared_at": "t", "stop": "done", "baseline_tuning": {"score": 0.3},
            "declaration": {"extractor": "e", "code_hash": "c", "key": "k@1", "key_sha256": "s", "basis": basis,
                            "metric": "span_f1", "direction": "max", "margin": 0.02,
                            "baseline": {"name": "base", "params": {}, "family": base_family},
                            "candidates": [{"name": "fin", "params": {}, "family": fin_family}]},
            "trials": [{"name": "fin", "params": {}, "score": 0.5, "gain": 0.2, "board": 1, "kept": True}]}


def _held(lower, wins=None):
    h = {"finalist_score": 0.4783, "baseline_score": 0.3448, "board": 2, "objects": 8, "at": "t",
         "interval": {"lower_end": lower}}
    return {**h, **({"measure_wins": wins} if wins is not None else {})}


def test_a_margin_win_that_measure_does_not_call_a_win_is_not_kept():
    out = ch.verdict(_row(), _held(-0.0921, wins=False), "gem")
    assert out["heldout"]["beats_by_margin"] and not out["heldout"]["measure_wins"]
    assert not out["kept"] and not out["promotable"] and out["outcome"] == "no_win_keep_baseline" and out["chosen"] == "base"
    old = ch.verdict(_row(), _held(-0.0921), "gem")   # a read stored before measure_wins was kept: judged by its lower end
    assert not old["kept"] and not old["promotable"]


def test_the_comparator_is_named_with_its_family_and_independence():
    out = ch.verdict(_row(), _held(0.05, wins=True), "GEM")
    assert out["kept"] and out["promotable"] and out["outcome"] == "win_on_model_labels"
    assert out["heldout"]["comparator"] == {"name": "base", "family": "gem", "independent": False}


def test_a_finalist_of_the_labellers_family_is_not_promotable():
    out = ch.verdict(_row(fin_family="gem", base_family=None), _held(0.05, wins=True), "gem")
    assert out["kept"] and not out["promotable"] and "labeller's own model family" in out["not_promotable"]


def test_publish_reads_measures_verdict_from_choice_json(tmp_path):
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "plugin.yaml").write_text("name: cut_fn\nversion: v1\n")
    (rec / "run.py").write_text("def run(item, params): ...\n")
    said = {"outcome": "win_on_model_labels", "promotable": True, "kept": True,
            "heldout": {"board": 2, "interval_lower_end": -0.0921}}   # what the old choose wrote
    (rec / "choice.json").write_text(json.dumps(said))
    with pytest.raises(PushError, match="no win"):
        publish.plan(rec)
    (rec / "choice.json").write_text(json.dumps({**said, "heldout": {"board": 2, "interval_lower_end": 0.03}}))
    assert publish.plan(rec)["name"] == "cut_fn"
