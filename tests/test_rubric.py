"""`minipeek rubric`: the path to a state-of-the-art extractor, each stage pass or fail with its evidence."""
import json

import yaml

from minipeek import defaults, rubric


def case(tmp_path, groups=24, **more):
    objects = {f"o{i}": {"values": {"n": i % 3}, "source": f"s{i % groups}"} for i in range(groups * 2)}
    (tmp_path / "key.yaml").write_text(yaml.safe_dump({"dataset": "counts", "version": 1, "truth": "person",
                                                       "measures": ["value_accuracy"], "objects": objects}))
    vendors = list(defaults.get("llm.hosted")["vendors"])
    away = vendors[-1]
    choice = {"metric": "value_accuracy", "finalist": "mine", "tuning": {"mine": {"score": 0.9}},
              "baselines": ["today", "paper"] + [f"hosted-{v}" for v in vendors[:-1]], "basis": "held-out",
              "outcome": "win", "kept": True, "promotable": True,
              "heldout": {"finalist_score": 0.88, "baseline_scores": {"today": 0.5, "paper": 0.7}, "interval_lower_end": 0.05}}
    (tmp_path / "choice.json").write_text(json.dumps({**choice, **more.pop("choice", {})}))
    (tmp_path / "rivals.yaml").write_text(yaml.safe_dump({"table_as_of": defaults.get("llm.hosted")["as_of"],
                                                          "absent": [{"vendor": away, "reason": more.pop("away", "every call failed: refused")}]}))
    (tmp_path / "CRITERIA.md").write_text("value accuracy, exact; rivals: today, paper, every vendor")
    (tmp_path / "research.json").write_text(json.dumps({"considered": [
        {"what": "a paper", "kind": "paper", "decision": "in", "why": "the closest published method"},
        {"what": "a model", "kind": "model", "decision": "out", "why": "its licence forbids commercial use"}]}))
    (tmp_path / "rec").mkdir(exist_ok=True)
    (tmp_path / "rec" / "plugin.yaml").write_text("name: mine\n")
    (tmp_path / "case.yaml").write_text(yaml.safe_dump({"name": "mine", "criteria": "CRITERIA.md", "research": "research.json",
                                                        "key": "key.yaml", "record": "rec", "choice": "choice.json",
                                                        "hosted": "rivals.yaml", "incumbent": "today", "specialist": "paper", **more}))
    return tmp_path / "case.yaml"


def stages(r):
    return {s: x["status"] for s, x in r["stages"].items()}


def test_every_stage_is_checked_in_order_and_a_full_case_passes_up_to_publish(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    r = rubric.check(case(tmp_path))
    assert list(r["stages"]) == list(rubric.STAGES) and r["state_of_the_art"], rubric.words(r)
    assert "absent with a reason" in r["stages"]["rivals"]["found"]
    assert "every stage passes" in rubric.words(r)


def test_a_missing_rival_a_vendor_with_no_key_and_a_stale_table_each_fail_the_rivals_stage(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    r = rubric.check(case(tmp_path, incumbent="something-else"))
    assert stages(r)["rivals"] == "fail" and "incumbent" in r["stages"]["rivals"]["found"] and r["first_open_stage"] == "rivals"
    r = rubric.check(case(tmp_path, away="no key: set A_KEY"))
    assert stages(r)["rivals"] == "fail" and "was not measured" in r["stages"]["rivals"]["found"]
    c = case(tmp_path)
    (tmp_path / "rivals.yaml").write_text(yaml.safe_dump({"table_as_of": "2020-01-01", "absent": [
        {"vendor": list(defaults.get("llm.hosted")["vendors"])[-1], "reason": "refused"}]}))
    assert "days old" in rubric.check(c)["stages"]["rivals"]["found"]
    assert stages(rubric.check(case(tmp_path, specialist={"none": "nothing published on this task"})))["rivals"] == "pass"


def test_too_few_groups_a_tuning_only_result_and_changed_criteria_fail_their_stages(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": ["score.yaml is missing"], "validators": ["copied rules"]})
    r = rubric.check(case(tmp_path, groups=6, choice={"heldout": None, "outcome": "tuning_finalist_only", "kept": False}))
    s = stages(r)
    assert s["key"] == "fail" and "a claim needs 20 groups" in r["stages"]["key"]["found"]
    assert s["decision"] == "fail" and "tuning result only" in r["stages"]["decision"]["found"]
    assert s["publish"] == "fail" and s["criteria"] == "pass" and not r["state_of_the_art"]
    (tmp_path / "CRITERIA.md").write_text("a different measure, picked after the results")
    r = rubric.check(tmp_path / "case.yaml")
    assert stages(r)["criteria"] == "fail" and r["first_open_stage"] == "criteria"
    assert stages(rubric.check(tmp_path / "case.yaml", refix=True))["criteria"] == "pass"
    assert "replacing an earlier version" in rubric.check(tmp_path / "case.yaml")["stages"]["criteria"]["found"]


def test_a_vendor_cut_short_by_an_empty_account_fails_the_rivals_stage(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    c = case(tmp_path)
    vendors = list(defaults.get("llm.hosted")["vendors"])
    (tmp_path / "rivals.yaml").write_text(yaml.safe_dump({
        "table_as_of": defaults.get("llm.hosted")["as_of"],
        "baselines": [{"name": f"hosted-{vendors[0]}", "incomplete": "the key is out of credit"}],
        "absent": [{"vendor": vendors[-1], "reason": "every call failed: 402", "fixable": True}]}))
    found = rubric.check(c)["stages"]["rivals"]["found"]
    assert "answered only in part" in found and f"hosted vendor {vendors[-1]} was not measured" in found


def test_init_writes_a_case_to_fill_in_and_keeps_what_is_there(tmp_path):
    r = rubric.init(tmp_path / "c", "mine")
    assert sorted(r["wrote"]) == ["CRITERIA.md", "case.yaml", "research.json"]
    (tmp_path / "c" / "CRITERIA.md").write_text("my own")
    assert rubric.init(tmp_path / "c", "mine")["wrote"] == [] and (tmp_path / "c" / "CRITERIA.md").read_text() == "my own"
    got = rubric.check(tmp_path / "c" / "case.yaml")
    assert got["first_open_stage"] == "research" and not got["state_of_the_art"]  # an empty reason is no research



def test_a_vendor_left_out_on_purpose_passes_with_its_reason_shown(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    away = list(defaults.get("llm.hosted")["vendors"])[-1]
    assert stages(rubric.check(case(tmp_path, away="no key: set A_KEY")))["rivals"] == "fail"
    r = rubric.check(case(tmp_path, away="no key: set A_KEY", excluded={away: "the owner stopped this model"}))
    assert stages(r)["rivals"] == "pass" and "excluded: the owner stopped this model" in r["stages"]["rivals"]["found"]



def test_an_incumbent_that_cannot_run_on_this_input_is_said_with_its_reason(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    r = rubric.check(case(tmp_path, incumbent={"none": "today's method names the role of a span it is handed; it cannot divide an ad"}))
    assert stages(r)["rivals"] == "pass" and "no incumbent: today's method" in r["stages"]["rivals"]["found"]
    assert "names no incumbent" in rubric.check(case(tmp_path, incumbent=None))["stages"]["rivals"]["found"]



def test_a_vendor_counts_as_measured_when_a_strategy_ran_its_model_by_any_route(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    vendors = defaults.get("llm.hosted")["vendors"]
    first = list(vendors)[0]
    model = vendors[first]["aggregated"].split("/")[-1]
    others = [f"hosted-{v}" for v in list(vendors)[1:-1]]
    c = case(tmp_path, choice={"baselines": ["today", "paper", *others]})
    assert f"hosted vendor {first} was not measured" in rubric.check(c)["stages"]["rivals"]["found"]
    c = case(tmp_path, choice={"baselines": ["today", "paper", *others],
                               "strategies": [{"name": "plain", "depends_on": [model]}]})
    assert stages(rubric.check(c))["rivals"] == "pass"



def test_when_nothing_beats_the_baseline_the_decision_passes_only_for_the_route_the_tie_rule_picked(tmp_path, monkeypatch):
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})
    lost = {"kept": False, "promotable": False, "outcome": "no_win_keep_baseline",
            "ship": {"route": "plain", "heldout": 0.84, "best_heldout": 0.85, "tied_within_margin": ["recipe"]},
            "strategies": [{"name": "plain", "heldout": 0.84}, {"name": "recipe", "heldout": 0.85}, {"name": "student", "heldout": 0.71}]}
    r = rubric.check(case(tmp_path, choice=lost))
    assert stages(r)["decision"] == "fail" and "the route to run is plain" in r["stages"]["decision"]["found"]
    r = rubric.check(case(tmp_path, choice=lost, ships="plain"))
    found = r["stages"]["decision"]["found"]
    assert stages(r)["decision"] == "pass" and "the baseline ships: plain 0.84" in found and "next behind: student 0.71" in found
    assert stages(rubric.check(case(tmp_path, choice=lost, ships="recipe")))["decision"] == "fail"  # not the route the rule picked
