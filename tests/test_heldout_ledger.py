"""The final test is read once per test set and task across every home that shares the coordinator's ledger: an
atomic reservation before scoring, a stable test-set identity (its held-out answers), a retry or an interrupted read
of the same frozen submission resumes, and a candidate box works from a development key with no held-out answers."""
import json
import multiprocessing as mp

import pytest
import yaml

from minipeek import choose, ledger, measure, state, verdict_files

HELD_JOBS = {14, 15, 16, 17, 18, 19}


def _key(**kw):
    objs = {f"x{i}": {"source": f"job{i % 20}", "values": {"odd": bool(i % 2)}} for i in range(60)}
    return {"dataset": "integer-demo", "version": 1, "truth": "source", "objects": objs,
            "heldout_ids": [i for i, o in objs.items() if int(o["source"][3:]) in HELD_JOBS], **kw}


def _work(tmp_path, key=None, task="odd-1", rule_bias=False):
    key = key or _key()
    (tmp_path / "key.yaml").write_text(yaml.safe_dump(key))
    k = measure.load_key(key)
    for split in ("tuning", "heldout"):
        ids = measure.split_ids(k, split)
        for name, right in (("rule", True), ("constant", False)):
            pred = {i: {"values": {"odd": (k["objects"][i]["values"]["odd"] ^ (rule_bias and i == ids[0])) if right
                                   else False}} for i in ids}
            (tmp_path / f"{name}.{split}.json").write_text(json.dumps(pred))
    e = lambda n: {"name": n, "tuning": f"{n}.tuning.json", "heldout": f"{n}.heldout.json"}  # noqa: E731
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({"name": "parity-demo", "key": "key.yaml", "margin": 0.01, "task": task,
                                    "candidates": [e("rule")], "baselines": [e("constant")]}))
    return spec, k


def _judge(spec, home, led=None, tuning=False):
    try:
        return verdict_files.judge(spec, home, no_heldout=tuning, python_env=False, ledger_dir=led)
    except choose.Refused as err:
        return {"outcome": "refused", "why": str(err)}


def test_without_a_ledger_a_home_guards_only_itself(tmp_path):
    spec, _ = _work(tmp_path)
    assert _judge(spec, tmp_path / "A", tuning=True)["outcome"] == "tuning_finalist_only"
    assert _judge(spec, tmp_path / "A")["outcome"] == "win"
    assert _judge(spec, tmp_path / "A")["outcome"] == "refused"
    assert _judge(spec, tmp_path / "B")["outcome"] == "win"  # documented: a separate home cannot see A's read


def test_under_the_ledger_a_second_home_gets_the_stored_read_or_is_refused(tmp_path):
    spec, k = _work(tmp_path)
    led = tmp_path / "ledger"
    with pytest.raises(choose.Refused, match="not registered"):
        verdict_files.judge(spec, tmp_path / "A", python_env=False, ledger_dir=led)
    ledger.register(led, k, "odd-1")
    first = _judge(spec, tmp_path / "A", led)
    assert first["outcome"] == "win" and first["ledger"]["task"] == "odd-1"
    again = _judge(spec, tmp_path / "B", led)  # the same frozen submission: the recorded result, no new look
    assert again["ledger"]["replayed"] and again["heldout"] == first["heldout"]
    spec2, _ = _work(tmp_path / "other" if (tmp_path / "other").mkdir() is None else tmp_path, rule_bias=True)
    assert _judge(spec2, tmp_path / "C", led)["outcome"] == "refused"  # a changed submission is a second look


def test_a_renamed_key_version_is_the_same_test_set(tmp_path):
    led = tmp_path / "ledger"
    spec, k = _work(tmp_path)
    ledger.register(led, k, "odd-1")
    assert _judge(spec, tmp_path / "A", led)["outcome"] == "win"
    renamed = tmp_path / "r"
    renamed.mkdir()
    spec_r, k_r = _work(renamed, key=_key(version=2, dataset="integer-demo-renamed"), rule_bias=True)
    assert ledger.test_set_id(k_r) == ledger.test_set_id(k)
    ledger.register(led, k_r, "odd-1")
    assert "already scored" in _judge(spec_r, tmp_path / "B", led)["why"]


def _race(args):
    led, key, attempt = args
    try:
        ledger.reserve(led, key, "odd-1", attempt)
        return attempt
    except ledger.Refused:
        return None


def test_concurrent_submissions_one_reservation(tmp_path):
    led = tmp_path / "ledger"
    k = measure.load_key(_key())
    ledger.register(led, k, "odd-1")
    with mp.get_context("spawn").Pool(6) as pool:
        won = [w for w in pool.map(_race, [(led, k, f"at-{n}") for n in range(12)]) if w]
    assert len(won) == 1


def test_two_concurrent_judges_one_scores(tmp_path):
    led = tmp_path / "ledger"
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    spec_a, k = _work(a)
    spec_b, _ = _work(b, rule_bias=True)
    ledger.register(led, k, "odd-1")
    with mp.get_context("spawn").Pool(2) as pool:
        out = pool.starmap(_judge, [(spec_a, tmp_path / "homeA", led), (spec_b, tmp_path / "homeB", led)])
    assert sorted(o["outcome"] == "refused" for o in out) == [False, True]


def test_an_interrupted_read_resumes_and_a_retry_replays(tmp_path, monkeypatch):
    led = tmp_path / "ledger"
    spec, k = _work(tmp_path)
    ledger.register(led, k, "odd-1")
    real = verdict_files.trials.record

    def crash(*a, **kw):  # the box is lost after the reservation, while the held-out read is being recorded
        if "held-out" in kw.get("note", ""):
            raise KeyboardInterrupt("box lost")
        return real(*a, **kw)

    monkeypatch.setattr(verdict_files.trials, "record", crash)
    with pytest.raises(KeyboardInterrupt):
        verdict_files.judge(spec, tmp_path / "A", python_env=False, ledger_dir=led)
    st = ledger.status(led, k)
    assert st["reads"]["odd-1"]["state"] == "reserved"
    monkeypatch.setattr(verdict_files.trials, "record", real)
    done = _judge(spec, tmp_path / "A", led)  # same home, same frozen bytes: resumes the reserved attempt
    assert done["outcome"] == "win" and ledger.status(led, k)["reads"]["odd-1"]["state"] == "scored"
    assert _judge(spec, tmp_path / "A", led)["ledger"]["replayed"]
    rows = state.table(tmp_path / "A", choose.TABLE).get(choose.heldout_id("parity-demo", k))
    assert rows["status"] == "scored"


def test_a_candidate_box_needs_only_the_development_key(tmp_path):
    spec, k = _work(tmp_path)
    dev = ledger.development_key(k, "sha")
    assert not set(dev["objects"]) & set(measure.split_ids(k, "heldout"))
    dk = measure.load_key(dev)  # its own validation split, whole groups, from development only
    assert measure.split_ids(dk, "heldout") and dk["development_of"]["dataset"] == "integer-demo"
    box = tmp_path / "box"
    box.mkdir()
    (box / "key.yaml").write_text(yaml.safe_dump(dev))
    for split in ("tuning", "heldout"):
        ids = measure.split_ids(dk, split)
        for n, right in (("rule", True), ("constant", False)):
            (box / f"{n}.{split}.json").write_text(json.dumps(
                {i: {"values": {"odd": dk["objects"][i]["values"]["odd"] if right else False}} for i in ids}))
    (box / "spec.yaml").write_text(spec.read_text())
    assert _judge(box / "spec.yaml", box / "home", tuning=True)["outcome"] == "tuning_finalist_only"
    with pytest.raises(verdict_files.JudgeError, match="development key"):
        verdict_files.judge(box / "spec.yaml", box / "home", python_env=False)
