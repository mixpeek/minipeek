"""Made-up representative data, for inputs that cannot be read yet: a key marked use: synthetic says how it was made,
scores under the basis synthetic_data, is never shown as real or as a person's labels, is published privately only,
and when a real key replaces it the made-up score is kept as history."""
import json

import pytest
import yaml

from minipeek import choose, measure, publish
from test_model_labelled_key import FACTS, _key, _report

MADE = {"how": "ad account records written to match the fields and ranges of the real export", "by": "a loop",
        "made_at": "2026-12-22"}


def _synthetic(**over):
    k = _key(**over)
    k.pop("labelling")
    return {**k, "truth": "source", "use": "synthetic", "made_up": MADE}


def test_a_made_up_key_writes_its_basis_and_how_it_was_made(tmp_path, monkeypatch, capsys):
    code, out = _report(tmp_path, monkeypatch, _synthetic(), FACTS)
    assert code == 0, capsys.readouterr().err
    test = yaml.safe_load(open(out))["test"]
    assert test["basis"] == "synthetic_data" and test["made_up"] == MADE and "not real" in test["basis_words"]
    assert choose.basis(measure.load_key(_synthetic())) == "synthetic"


def test_a_made_up_key_must_say_how(tmp_path):
    with pytest.raises(measure.MeasureError, match="says how it was made"):
        measure.load_key({**_synthetic(), "made_up": {}})
    with pytest.raises(measure.MeasureError, match="use: synthetic"):
        measure.load_key({**_synthetic(), "use": "publish"})


def test_a_real_key_replacing_it_keeps_the_made_up_score_as_history(tmp_path, monkeypatch, capsys):
    code, out = _report(tmp_path, monkeypatch, _synthetic(), FACTS)
    first = yaml.safe_load(open(out))
    real = _synthetic()
    real.pop("made_up")
    real.pop("use")
    real["version"] = 2
    again = tmp_path / "again"
    again.mkdir()
    (again / "score.yaml").write_text(open(out).read())
    code, out2 = _report(again, monkeypatch, real, FACTS)
    assert code == 0, capsys.readouterr().err
    rep = yaml.safe_load(open(out2))
    assert rep["test"].get("basis") != "synthetic_data" and rep["history"][0]["test"] == first["test"]


def test_public_refuses_made_up_data_private_takes_it(tmp_path):
    f = tmp_path / "rec"
    f.mkdir()
    (f / "score.yaml").write_text(yaml.safe_dump({"test": {"basis": "synthetic_data"}, "winner": "a",
                                                  "verdict": {"wins": True}, "rerun": {"x": 1}, "cost_per_item_usd": 0,
                                                  "looked_at": {"by": "a"}}))
    with pytest.raises(publish.PushError, match="made-up data"):
        publish.public_score(f)
    (f / "choice.json").write_text(json.dumps({"outcome": "win_on_synthetic_data", "kept": True, "promotable": True,
                                               "heldout": {"board": 3, "measure_wins": True}}))
    publish.chosen(f)
    with pytest.raises(publish.PushError, match="never public"):
        publish.chosen(f, public=True)
