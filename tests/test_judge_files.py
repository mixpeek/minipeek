"""minipeek judge: predictions any code made, scored by minipeek's rules. A consumer's loop had to reshape every method
into a command minipeek runs; now it hands over prediction files, and the code, command and environment are recorded."""
import json
from types import SimpleNamespace

import pytest
import yaml

from minipeek import choose, publish
from minipeek import verdict_files as judge

ODD = {f"o{i}": bool(i % 2) for i in range(30)}
HELD = [f"o{i}" for i in range(20, 30)]


def _write(tmp_path, name, answer):
    for split, ids in (("tuning", [o for o in ODD if o not in HELD]), ("heldout", HELD)):
        (tmp_path / f"{name}.{split}.json").write_text(json.dumps({o: {"values": {"odd": answer(o)}} for o in ids}))


@pytest.fixture
def spec(tmp_path, home):
    key = tmp_path / "k.yaml"
    key.write_text(yaml.safe_dump({"dataset": "odd", "version": 1, "truth": "source", "measures": ["value_accuracy"],
                                   "heldout_ids": HELD, "objects": {o: {"values": {"odd": v}} for o, v in ODD.items()}}))
    _write(tmp_path, "good", lambda o: ODD[o])
    _write(tmp_path, "half", lambda o: ODD[o] if int(o[1:]) % 4 < 2 else not ODD[o])
    _write(tmp_path, "never", lambda o: False)
    (tmp_path / "train.py").write_text("print('any method')\n")
    doc = {"name": "odd_finder", "key": "k.yaml", "margin": 0.05,
           "candidates": [{"name": "half", "tuning": "half.tuning.json", "heldout": "half.heldout.json"},
                          {"name": "good", "tuning": "good.tuning.json", "heldout": "good.heldout.json",
                           "code": "train.py", "command": "python train.py", "models": []}],
           "baselines": [{"name": "never", "tuning": "never.tuning.json", "heldout": "never.heldout.json"}]}
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


def test_no_heldout_stops_at_the_tuning_finalist_and_reads_nothing_held_out(spec, home, tmp_path):
    rec = judge.judge(spec, tmp_path / "st", no_heldout=True, python_env=False)
    assert rec["finalist"] == "good" and rec["outcome"] == "tuning_finalist_only" and rec["heldout"] is None
    assert rec["made_by"]["good"]["code_sha256"] and rec["made_by"]["good"]["heldout_sealed_from_code"] is False
    again = judge.judge(spec, tmp_path / "st", python_env=False)  # the one held-out look is still there to take
    assert again["outcome"] == "win" and again["promotable"]


def test_a_win_is_read_once_and_publish_takes_its_choice(spec, tmp_path):
    rec = judge.judge(spec, tmp_path / "st", python_env=False)
    assert rec["heldout"]["measure_wins"] and rec["heldout"]["interval_lower_end"] > 0
    folder = tmp_path / "rec"
    folder.mkdir()
    (folder / "choice.json").write_text(json.dumps(rec))
    publish.chosen(folder)  # no refusal
    with pytest.raises(choose.Refused, match="read once"):
        judge.judge(spec, tmp_path / "st", python_env=False)


def test_every_baseline_must_be_beaten(spec, tmp_path):
    doc = yaml.safe_load(spec.read_text())
    doc["baselines"].append({"name": "oracle", "tuning": "good.tuning.json", "heldout": "good.heldout.json"})
    spec.write_text(yaml.safe_dump(doc))
    rec = judge.judge(spec, tmp_path / "st", python_env=False)
    assert rec["outcome"] == "no_win_keep_baseline" and not rec["promotable"]
    assert rec["heldout"]["lower_end_by_baseline"]["oracle"] <= 0


def test_a_tuning_file_with_held_out_objects_is_refused(spec, tmp_path):
    bad = json.loads((tmp_path / "good.tuning.json").read_text()) | {"o25": {"values": {"odd": True}}}
    (tmp_path / "good.tuning.json").write_text(json.dumps(bad))
    with pytest.raises(judge.JudgeError, match="held-out"):
        judge.judge(spec, tmp_path / "st", python_env=False)


def test_the_environment_is_recorded():
    env = judge.environment()
    assert env["version"] and len(env["packages_sha256"]) == 64 and any(p.lower().startswith("pyyaml") for p in env["packages"])


def test_the_command(spec, tmp_path, capsys):
    a = SimpleNamespace(spec=str(spec), home=str(tmp_path / "home2"), no_heldout=True, out=None, json=False)
    assert judge.main(a) == 0 and "tuning_finalist_only: finalist good" in capsys.readouterr().out



def test_strategies_keep_every_way_with_its_extractors_cost_and_time(spec, home, tmp_path):
    doc = yaml.safe_load(spec.read_text())
    doc["candidates"][0].update(steps=[{"name": "cuts"}, {"name": "roles"}], cost_usd_per_item=0.002, seconds_per_item=1.5)
    doc["baselines"][0].update(one_shot=True, cost_usd_per_item=0.05)
    spec.write_text(yaml.safe_dump(doc))
    rec = judge.judge(spec, home, python_env=False)
    rows = {r["name"]: r for r in judge.strategies(judge.load_spec(spec), rec)}
    assert rows["good"]["role"] == "finalist" and rows["half"]["steps"] == ["cuts", "roles"] and not rows["half"]["one_shot"]
    assert rows["half"]["heldout"] == rec["heldout"]["also_read"]["half"] and rows["half"]["cost_usd_per_item"] == 0.002
    assert rows["never"]["one_shot"] and rows["never"]["heldout"] == rec["heldout"]["baseline_scores"]["never"]
    text = judge.table(list(rows.values()), "value_accuracy")
    assert "cuts -> roles" in text and "one call" in text and "USD per item" in text



def test_the_route_to_ship_follows_the_tie_rule():
    row = lambda name, h, cost, secs, models, steps=(): {"name": name, "heldout": h, "cost_usd_per_item": cost,  # noqa: E731
                                                         "seconds_per_item": secs, "depends_on": models, "steps": list(steps)}
    rows = [row("recipe", 0.85, 0.07, 15.0, ["m"]), row("plain", 0.84, 0.07, 10.0, ["m"]), row("student", 0.71, 0.0, 1.0, []),
            row("unread", None, 0.0, 0.0, [])]
    s = judge.ship(rows, 0.02)
    assert s["route"] == "plain" and s["tied_within_margin"] == ["recipe"] and s["best_heldout"] == 0.85  # same cost: the faster
    assert judge.ship(rows, 0.2)["route"] == "student"  # a wide margin makes the local model a tie, and it costs nothing
    assert judge.ship(rows, 0.001)["route"] == "recipe" and judge.ship([row("x", None, 0, 0, [])], 0.02) is None
