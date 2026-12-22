"""minipeek choose: candidates against a baseline, a declared margin, held-out once, resumable, one writer."""
import json
import socket
import subprocess
import sys

import pytest
import yaml

from minipeek import choose as ch, cli, publish, state, trials
from minipeek.push import PushError

# each object's media is a text file holding a level; an object is loud when its level is above 5
LEVELS = {"o1": 1, "o2": 2, "o3": 3, "o4": 7, "o5": 8, "o6": 9, "h1": 4, "h2": 6, "h3": 5, "h4": 8,
          "h5": 2, "h6": 7, "h7": 3, "h8": 9}  # 8 held out: a 4-object win is inside the noise, and measure says so
HELD = ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8"]


def make_key(tmp_path, name="loud", truth="source", use=None, levels=LEVELS):
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    for oid, lv in levels.items():
        (media / f"{oid}.txt").write_text(str(lv))
    k = tmp_path / f"{name}.key.yaml"
    doc = {"dataset": name, "version": 1, "truth": truth, "heldout_ids": HELD,
           "objects": {o: {"values": {"loud": lv > 5}} for o, lv in levels.items()}}
    if use:
        doc["use"] = use
    k.write_text(yaml.safe_dump(doc))
    (tmp_path / f"{name}.key.yaml.sources.json").write_text(json.dumps({"media": {o: f"media/{o}.txt" for o in levels}}))
    return k


@pytest.fixture
def key(tmp_path):
    return make_key(tmp_path)


def counting(calls, stop_at=None):
    """run(item, params): loud when the level is above the threshold. Raises KeyboardInterrupt (a kill) on call
    number `stop_at`."""
    def run(item, params):
        calls.append((item["id"], params["threshold"]))
        if stop_at is not None and len(calls) == stop_at:
            raise KeyboardInterrupt("killed")
        return [{"loud": float(open(item["path"]).read()) > params["threshold"]}]
    return run


BASE = {"name": "base", "params": {"threshold": 0.5}}  # calls everything loud: tuning 3 of 6, held-out 2 of 4
CANDS = [{"name": "t9", "params": {"threshold": 9.5}},  # tuning 3/6: ties the baseline
         {"name": "t5", "params": {"threshold": 5}},    # tuning 6/6, held-out 4/4
         {"name": "t7", "params": {"threshold": 7.5}}]  # tuning 4/6


def go(tmp_path, key, fn, cands=CANDS, base=BASE, margin=0.02, **kw):
    return ch.choose(fn, "loud-fn", "code-1", key, cands, base, margin, tmp_path / "home", **kw)


def tuning_calls(calls):
    return [c for c in calls if not c[0].startswith("h")]


def test_a_candidate_is_kept_only_by_the_margin(tmp_path, key):
    out = go(tmp_path, key, counting([]))
    assert out["outcome"] == "win" and out["kept"] and out["promotable"] and out["chosen"] == "t5"
    assert out["margin"] == 0.02 and out["metric"] == "value_accuracy" and out["basis"] == "held-out"
    row = state.table(tmp_path / "home", ch.TABLE).get(f"run:{out['run']}")
    assert row["declaration"]["margin"] == 0.02 and row["declared_at"] <= row["final"]["heldout"]["at"]
    assert {x["name"]: x["kept"] for x in row["trials"]} == {"t9": False, "t5": True, "t7": True}
    # the same candidates under a margin above what held-out gives: the finalist is not kept
    out2 = go(tmp_path, key, counting([]), margin=0.6)
    assert out2["tuning_finalist"] is None and not out2["kept"] and out2["outcome"] == "no_win_keep_baseline"
    with pytest.raises(ch.Refused, match="read once"):  # the same store: held-out of this key was read already
        go(tmp_path, key, counting([]), margin=0.4)
    out3 = go(tmp_path / "fresh", key, counting([]), margin=0.4)  # a fresh store: tuning gain 0.5 >= 0.4; held-out too
    assert out3["kept"] and out3["heldout"]["gain"] == 0.5


def test_a_tie_is_a_loss(tmp_path, key):
    same = [{"name": "same", "params": {"threshold": 0.4}}]  # the baseline's answers exactly
    out = go(tmp_path, key, counting([]), cands=same, margin=0.0)
    assert out["tuning_finalist"] is None and out["kept"] is False and out["outcome"] == "no_win_keep_baseline"
    assert ch.beats(0.5, 0.5, True, 0.0) is False and ch.beats(0.52, 0.5, True, 0.02) is True
    assert ch.beats(0.4, 0.5, False, 0.1) is True and ch.beats(0.5, 0.5, False, 0.0) is False


def test_held_out_tie_is_a_loss(tmp_path):
    # held-out objects are all quiet, so any threshold above 4 answers them all right
    levels = {**{o: v for o, v in LEVELS.items() if not o.startswith("h")}, "h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 1, "h6": 2, "h7": 3, "h8": 4}
    key = make_key(tmp_path, levels=levels)
    out = go(tmp_path, key, counting([]), base={"name": "base", "params": {"threshold": 4.5}}, margin=0.0,
             cands=[{"name": "t5", "params": {"threshold": 5}}])
    # t5 ties the baseline on tuning too (both 6/6): never a finalist
    assert out["tuning_finalist"] is None and not out["kept"]
    out = go(tmp_path, key, counting([]), base={"name": "base", "params": {"threshold": 7.5}}, margin=0.0,
             cands=[{"name": "t5", "params": {"threshold": 5}}])
    assert out["tuning_finalist"]["name"] == "t5" and out["heldout"]["gain"] == 0
    assert out["kept"] is False and out["outcome"] == "no_win_keep_baseline" and out["chosen"] == "base"


def test_a_killed_run_resumes_without_running_finished_trials(tmp_path, key):
    calls = []
    # 6 tuning objects per trial: the baseline is calls 1-6, t9 7-12, t5 13-18; die inside t5
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path, key, counting(calls, stop_at=15))
    t = state.table(tmp_path / "home", ch.TABLE)
    run = next(r for i, r in t.rows("run:").items())
    assert [x["name"] for x in run["trials"]] == ["t9"] and run["status"] == "running"
    # a SIGKILL leaves the lock behind; its process is gone
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    t.put({f"lock:{run['run']}": {"token": "old", "pid": dead.pid, "host": socket.gethostname(), "at": "then"}})
    calls2 = []
    out = go(tmp_path, key, counting(calls2))
    assert {p for _, p in tuning_calls(calls2)} == {5, 7.5}  # baseline and t9 were not run again
    run = t.get(f"run:{out['run']}")
    assert [x["name"] for x in run["trials"]] == ["t9", "t5", "t7"] and len(run["launches"]) == 2
    assert run["launches"][1]["tried_before"] == 1 and out["kept"]
    assert t.get(f"lock:{out['run']}") is None


def test_a_second_writer_is_refused(tmp_path, key):
    calls = []
    run_id = "one-run"
    ch.claim(tmp_path / "home", run_id, "first-writer")
    with pytest.raises(ch.Refused, match=f"held by pid {__import__('os').getpid()}"):
        go(tmp_path, key, counting(calls), run=run_id)
    assert calls == [] and state.table(tmp_path / "home", ch.TABLE).get(f"run:{run_id}") is None
    ch.release(tmp_path / "home", run_id, "first-writer")
    assert go(tmp_path, key, counting(calls), run=run_id)["kept"]


def test_a_repeated_trial_returns_the_recorded_result(tmp_path, key):
    calls = []
    twice = [*CANDS, {"name": "t5-again", "params": {"threshold": 5}}]
    out = go(tmp_path, key, counting(calls), cands=twice)
    assert len(tuning_calls(calls)) == 6 * 4  # baseline and three distinct params; t5-again was not run
    row = state.table(tmp_path / "home", ch.TABLE).get(f"run:{out['run']}")
    again = next(x for x in row["trials"] if x["name"] == "t5-again")
    first = next(x for x in row["trials"] if x["name"] == "t5")
    assert again["reused"] and again["board"] == first["board"] and again["hash"] == first["hash"]
    # another run (a new margin) over the same inputs runs nothing on tuning, and may not read held-out again
    calls2 = []
    with pytest.raises(ch.Refused, match="read once"):
        go(tmp_path, key, counting(calls2), margin=0.1)
    assert calls2 == []
    k = yaml.safe_load(key.read_text())
    assert ch.trial_hash("code-1", {"threshold": 5}, k, "tuning") != ch.trial_hash("code-2", {"threshold": 5}, k, "tuning")


def test_held_out_is_scored_once(tmp_path, key):
    from minipeek import measure

    out = go(tmp_path, key, counting([]))
    n = len(trials.load(tmp_path / "home", "loud"))
    assert sum(1 for t in trials.load(tmp_path / "home", "loud") if t["result"]["split"] == "heldout") == 1
    # the same run again: nothing to do, held-out not read again
    calls = []
    assert go(tmp_path, key, counting(calls)) == out and calls == []
    k = measure.load_key(key)
    with pytest.raises(ch.Refused, match=f"board trial {out['heldout']['board']}"):
        ch.score_heldout(tmp_path / "home", out["run"], k, counting([]), {}, {"name": "t5", "params": {"threshold": 5}},
                         BASE, "value_accuracy", "loud-fn")
    assert len(trials.load(tmp_path / "home", "loud")) == n


def test_a_new_run_of_the_same_extractor_does_not_read_held_out_again(tmp_path, key):
    """A changed record (here a new code hash) is a new run, and still gets no second look at held-out."""
    go(tmp_path, key, counting([]))
    calls = []
    with pytest.raises(ch.Refused, match="read once.*Freeze a new key version"):
        ch.choose(counting(calls), "loud-fn", "code-2", key, CANDS, BASE, 0.02, tmp_path / "home")
    assert not [c for c in calls if c[0].startswith("h")]


def test_a_trial_that_raised_is_run_again_after_the_fix(tmp_path, key):
    """The failure was the environment (an import), which the input hash cannot see: the trial is not cached."""
    from minipeek import measure

    k, home = measure.load_key(key), tmp_path / "home"
    paths = {o: str(tmp_path / "media" / f"{o}.txt") for o in LEVELS}
    ids = measure.split_ids(k, "tuning")

    def broken(item, params):
        raise ImportError("no module named the_dependency")
    rec, reused = ch.run_trial(home, broken, "code-1", k, paths, ids, set(HELD), CANDS[1], "value_accuracy", {})
    assert rec["errors"] == len(ids) and rec["score"] is None and not reused
    calls = []
    rec, reused = ch.run_trial(home, counting(calls), "code-1", k, paths, ids, set(HELD), CANDS[1], "value_accuracy", {})
    assert not reused and len(calls) == len(ids) and rec["score"] == 1.0


def test_held_out_where_every_object_raised_may_be_read_again_and_both_attempts_are_kept(tmp_path, key):
    fixed = {"yes": False}

    def run(item, params):
        if item["id"].startswith("h") and not fixed["yes"]:
            raise ImportError("no module named the_dependency")
        return [{"loud": float(open(item["path"]).read()) > params["threshold"]}]
    with pytest.raises(ch.ChooseError, match="may be tried again"):
        go(tmp_path, key, run)
    fixed["yes"] = True
    out = go(tmp_path, key, run)
    assert out["heldout"]["finalist"] == 1.0
    row = state.table(tmp_path / "home", ch.TABLE).get("heldout:loud-fn:loud@1")
    assert row["status"] == "scored" and [a["status"] for a in row["attempts"]] == ["raised"]


def test_patience_stops_early(tmp_path, key):
    calls = []
    flat = [{"name": f"f{i}", "params": {"threshold": 9.5 + i}} for i in range(5)] + [CANDS[1]]
    out = go(tmp_path, key, counting(calls), cands=flat, patience=2)
    row = state.table(tmp_path / "home", ch.TABLE).get(f"run:{out['run']}")
    assert [x["name"] for x in row["trials"]] == ["f0", "f1"] and out["stop"].startswith("patience")
    assert out["tuning_finalist"] is None and out["heldout"] is None


def test_the_time_box_counts_every_launch(tmp_path, key):
    tick = iter(range(0, 10_000, 30))  # each clock read is 30 s later
    out = go(tmp_path, key, counting([]), minutes=1, clock=lambda: next(tick))
    assert out["stop"].startswith("minutes") and out["trials"] < len(CANDS)


def test_a_proxy_key_is_at_most_a_win_on_proxy_and_publish_refuses(tmp_path):
    for use, truth in (("proxy", "source"), ("fixture", "source"), ("explore", "source"), (None, "model")):
        d = tmp_path / f"{use}-{truth}"
        d.mkdir()
        out = go(d, make_key(d, use=use, truth=truth), counting([]))
        assert out["kept"] and out["outcome"] == "win_on_proxy" and not out["promotable"] and out["chosen"] == "base"
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "plugin.yaml").write_text("name: loud_fn\nversion: v1\n")
    (rec / "run.py").write_text("def run(item, params): ...\n")
    (rec / "choice.json").write_text(json.dumps(out))
    with pytest.raises(PushError, match="win_on_proxy"):
        publish.plan(rec)
    (rec / "choice.json").write_text(json.dumps(go(tmp_path, make_key(tmp_path), counting([]))))
    assert publish.plan(rec)["name"] == "loud_fn"


def test_the_final_record_has_both_results(tmp_path, key):
    out = go(tmp_path, key, counting([]))
    fin, held = out["tuning_finalist"], out["heldout"]
    assert fin["name"] == "t5" and fin["score"] == 1.0 and fin["status"] == "tuning only" and fin["board"]
    assert held["finalist"] == 1.0 and held["baseline"] == 0.5 and held["board"] != fin["board"]
    assert out["baseline"]["tuning"] == 0.5 and out["kept"] == ch.beats(held["finalist"], held["baseline"], True, 0.02)
    assert "a tuning finalist is not a held-out win" in out["rule"]


def test_the_command(tmp_path, key, capsys):
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "plugin.yaml").write_text("name: loud_fn\nversion: v1\n")
    (rec / "run.py").write_text("def run(item, params):\n    return [{'loud': float(open(item['path']).read()) > "
                                "params['threshold']}]\n")
    c = tmp_path / "c.yaml"
    c.write_text(yaml.safe_dump([BASE, *CANDS]))
    args = ["--home", str(tmp_path / "home"), "choose", str(rec), "--key", str(key), "--candidates", str(c),
            "--baseline", "base", "--margin", "0.02", "--patience", "3"]
    assert cli.main(args) == 0
    said = capsys.readouterr().out
    assert said.startswith("win: tuning finalist t5") and "kept true" in said
    assert json.loads((rec / "choice.json").read_text())["promotable"] is True
    assert publish.plan(rec)["name"] == "loud_fn"
    assert cli.main(args + ["--margin", "-1"]) == 2
