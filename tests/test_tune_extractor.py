"""minipeek tune-extractor: a search over a declared space, on the tuning split only, every trial on the board."""
import json
import sys
import time

import pytest
import yaml

from minipeek import cli, measure, trials, tune_extractor as te

# each object's media is a text file holding a level; an object is loud when its level is above 5
LEVELS = {"o1": 1, "o2": 2, "o3": 3, "o4": 7, "o5": 8, "o6": 9, "h1": 4, "h2": 6, "h3": 5}
HELD = ["h1", "h2", "h3"]
SPACE = {"threshold": {"type": "float", "low": 0, "high": 10}, "fixed": {"unit": "level"}}

RUN_PY = '''from pathlib import Path


def run(item, params):
    assert params["unit"] == "level"
    return [{"loud": float(Path(item["path"]).read_text()) > params["threshold"]}]
'''


@pytest.fixture
def key(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    for oid, lv in LEVELS.items():
        (media / f"{oid}.txt").write_text(str(lv))
    k = tmp_path / "loud.key.yaml"
    k.write_text(yaml.safe_dump({"dataset": "loud", "version": 1, "truth": "source", "heldout_ids": HELD,
                                 "objects": {o: {"values": {"loud": lv > 5}} for o, lv in LEVELS.items()}}))
    (tmp_path / "loud.key.yaml.sources.json").write_text(json.dumps({"media": {o: f"media/{o}.txt" for o in LEVELS}}))
    return k


def spy(seen, fail=()):
    def run(item, params):
        seen.append(item["path"])
        if item["id"] in fail:
            raise RuntimeError("cannot decode")
        lv = float(open(item["path"]).read())
        return [{"loud": lv > params["threshold"]}]
    return run


def test_the_search_finds_the_right_region_and_never_touches_held_out(tmp_path, key):
    seen = []
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy(seen), key, space, tmp_path / "home", fixed=fixed, n_trials=12, seed=1, name="loud")
    assert out["metric"] == "value_accuracy" and out["split"] == "tuning" and out["objects"] == 6
    assert out["best"]["score"] == 1.0 and 3 <= out["best"]["params"]["threshold"] < 7
    assert seen and not {p for p in seen if any(f"{h}.txt" in p for h in HELD)}
    assert {p.rsplit("/", 1)[1] for p in seen} == {f"o{i}.txt" for i in range(1, 7)}
    assert "--split heldout" in out["confirm"] and str(key) in out["confirm"]


def test_every_trial_is_on_the_board_with_its_params(tmp_path, key):
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy([]), key, space, tmp_path / "home", fixed=fixed, n_trials=5, seed=0, use_optuna=False)
    log = trials.load(tmp_path / "home", "loud")
    assert len(log) == out["trials"] == 5
    assert all(t["setting"] == "isolated" and t["result"]["split"] == "tuning" and t["seconds"] is not None for t in log)
    assert [t["tags"]["trial"] for t in log] == [1, 2, 3, 4, 5] and {t["tags"]["search"] for t in log} == {"random"}
    assert all(json.loads(t["note"]) == t["tags"]["params"] and t["tags"]["params"]["unit"] == "level" for t in log)
    assert all(not set(t["result"]["per_object"]) & set(HELD) for t in log)
    b = trials.board(tmp_path / "home", "loud")["tables"][0]
    assert b["best"] == out["best"]["board"]


def test_the_time_box_stops_new_trials(tmp_path, key):
    def slow(item, params):
        time.sleep(0.03)
        return [{"loud": True}]
    space, _ = te.load_space({"threshold": SPACE["threshold"]})
    out = te.tune(slow, key, space, tmp_path / "home", n_trials=200, minutes=0.3 / 60, use_optuna=False)
    assert out["stopped"] == "minutes" and 1 <= out["trials"] < 200
    assert len(trials.load(tmp_path / "home", "loud")) == out["trials"]


def test_an_object_that_raises_counts_as_wrong(tmp_path, key):
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy([], fail={"o4"}), key, space, tmp_path / "home", fixed=fixed, n_trials=8, seed=1, use_optuna=False)
    assert out["best"]["score"] == round(5 / 6, 4) and out["best"]["errors"] == 1
    t = trials.load(tmp_path / "home", "loud")[0]
    assert "1 object(s) raised" in t["note"] and "cannot decode" in t["tags"]["errors"]["o4"]
    assert t["result"]["missing"] == ["o4"]


def test_a_trial_where_every_object_raised_is_not_scored(tmp_path, key):
    """Six "nothing loud" answers would match half the key; a setting that ran nothing must not score that."""
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy([], fail=set(LEVELS)), key, space, tmp_path / "home", fixed=fixed, n_trials=3, seed=1,
                  use_optuna=False)
    assert out["best"] is None and out["confirm"] is None
    assert [r["score"] for r in out["history"]] == [None] * 3 and all(r["errors"] == 6 for r in out["history"])
    assert trials.load(tmp_path / "home", "loud") == []


def test_random_fallback_when_optuna_is_absent(tmp_path, key, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)  # `import optuna` now raises ImportError
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy([]), key, space, tmp_path / "home", fixed=fixed, n_trials=10, seed=3)
    assert out["search"] == "random" and out["best"]["score"] == 1.0
    again = te.tune(spy([]), key, space, tmp_path / "again", fixed=fixed, n_trials=10, seed=3)
    assert [h["params"] for h in again["history"]] == [h["params"] for h in out["history"]]  # seeded
    with pytest.raises(te.TuneError, match="minipeek\\[tune\\]"):
        te.searcher(space, 0, True, use_optuna=True)


def test_optuna_when_installed(tmp_path, key):
    pytest.importorskip("optuna")
    space, fixed = te.load_space(dict(SPACE))
    out = te.tune(spy([]), key, space, tmp_path / "home", fixed=fixed, n_trials=12, seed=0)
    assert out["search"] == "optuna" and out["best"]["score"] == 1.0
    assert {t["tags"]["search"] for t in trials.load(tmp_path / "home", "loud")} == {"optuna"}


def test_the_space_and_int_and_categorical(tmp_path):
    space, _ = te.load_space({"n": {"type": "int", "low": 1, "high": 64, "log": True},
                              "how": {"type": "categorical", "choices": ["a", "b"]}})
    s = te._Random(space, 0, True)
    for _ in range(50):
        p = s.ask()[1]
        assert isinstance(p["n"], int) and 1 <= p["n"] <= 64 and p["how"] in ("a", "b")
    for bad, says in [({"x": {"type": "str"}}, "type is one of"), ({"x": {"type": "float", "low": 2, "high": 1}}, "low"),
                      ({"x": {"type": "float", "low": 0, "high": 1, "log": True}}, "log"),
                      ({"x": {"type": "categorical", "choices": []}}, "choices"),
                      ({"x": {"type": "float", "low": 0, "high": 1, "step": 2}}, "unknown"),
                      ({"fixed": {"a": 1}}, "no parameter")]:
        with pytest.raises(te.TuneError, match=says):
            te.load_space(bad)


def test_pieces_become_a_prediction():
    assert te.prediction([{"start": 0, "end": 1, "label": "a", "conf": 0.3}, {"start": 1, "end": 2, "conf": 0.9},
                          {"bpm": 120}, {"text": "hi"}]) == {
        "spans": [{"start": 0, "end": 1, "label": "a"}, {"start": 1, "end": 2}], "values": {"bpm": 120}, "text": "hi"}
    with pytest.raises(te.TuneError, match="different values"):
        te.prediction([{"bpm": 1}, {"bpm": 2}])


def test_the_command_runs_a_record_and_says_how_to_confirm(tmp_path, key, capsys):
    rec = tmp_path / "loud_extractor" / "v1"
    rec.mkdir(parents=True)
    (rec / "plugin.yaml").write_text("name: loud_extractor\nversion: 1\n")
    (rec / "run.py").write_text(RUN_PY)
    space = tmp_path / "space.yaml"
    space.write_text(yaml.safe_dump(SPACE))
    out = tmp_path / "best.json"
    assert cli.main(["--home", str(tmp_path / "home"), "tune-extractor", str(rec), "--key", str(key), "--space",
                     str(space), "--trials", "10", "--seed", "1", "--search", "random", "--out", str(out)]) == 0
    printed, err = capsys.readouterr()
    best = json.loads(printed)
    assert best["best"]["score"] == 1.0 and best["confirm"].startswith("minipeek measure ")
    assert "--split heldout" in err and json.loads(out.read_text())["history"]
    assert trials.board(tmp_path / "home", "loud")["tables"][0]["trials"][0]["name"] == "loud_extractor@1"
    # no --split: tune has no way to be pointed at held-out objects
    with pytest.raises(SystemExit):
        cli.main(["--home", str(tmp_path / "home"), "tune-extractor", str(rec), "--key", str(key), "--space",
                  str(space), "--split", "heldout"])


def test_a_tuning_object_without_media_is_refused(tmp_path, key):
    side = tmp_path / "other.json"
    side.write_text(json.dumps({"media": {"o1": "media/o1.txt"}}))
    with pytest.raises(te.TuneError, match="no media for 5"):
        te.tune(spy([]), key, te.load_space(dict(SPACE))[0], tmp_path / "home", media=side)
    assert measure.split_ids(measure.load_key(key), "heldout") == HELD


def test_an_explicit_list_of_candidates_is_tried_in_order(tmp_path, key):
    cands, fixed = te.load_candidates({"fixed": {"unit": "level"},
                                       "candidates": [{"name": "high", "params": {"threshold": 8}}, {"threshold": 4}]})
    assert fixed == {"unit": "level"} and [c["name"] for c in cands] == ["high", "candidate-2"]
    seen = []
    out = te.tune(spy(seen), key, {}, tmp_path / "home", candidates=cands, n_trials=20)
    assert out["search"] == "list" and out["trials"] == 2 and [r["candidate"] for r in out["history"]] == ["high", "candidate-2"]
    assert out["best"]["params"] == {"unit": "level", "threshold": 4} and out["best"]["score"] == 1.0
    with pytest.raises(te.TuneError, match="named"):
        te.load_candidates([{"name": "a", "params": {}}, {"name": "a", "params": {}}])
    with pytest.raises(te.TuneError, match="one of them"):
        te.tune(spy([]), key, dict(SPACE), tmp_path / "home", candidates=cands)


def test_patience_stops_after_trials_with_no_gain(tmp_path, key):
    cands, _ = te.load_candidates([{"threshold": 4}, {"threshold": 4.5}, {"threshold": 3.5}, {"threshold": 9}])
    out = te.tune(spy([]), key, {}, tmp_path / "home", candidates=cands, patience=2, min_gain=0.01)
    assert out["stopped"] == "patience" and out["trials"] == 3


def test_the_command_takes_a_candidates_file(tmp_path, key, capsys):
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "plugin.yaml").write_text("name: loud\nversion: v1\n")
    (rec / "run.py").write_text(RUN_PY)
    c = tmp_path / "c.yaml"
    c.write_text(yaml.safe_dump({"fixed": {"unit": "level"}, "candidates": [{"threshold": 9}, {"threshold": 4}]}))
    assert cli.main(["--home", str(tmp_path / "home"), "tune-extractor", str(rec), "--key", str(key),
                     "--candidates", str(c)]) == 0
    assert json.loads(capsys.readouterr().out)["best"]["params"]["threshold"] == 4
    assert cli.main(["--home", str(tmp_path / "home"), "tune-extractor", str(rec), "--key", str(key)]) == 2
