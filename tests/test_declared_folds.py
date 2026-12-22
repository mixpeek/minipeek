"""A coordinator's frozen split, enforced from the key through fitting, tuning and scoring. Invented data shaped like a
real one: 20 items in 7 production families, two of which (family-05 and family-06) share a template and so are one
independent group; five development folds; eight items retired after an earlier exposure; and no blind test."""
import json

import pytest
import yaml

from minipeek import fit, ledger, measure, preflight, verdict_files

FAMILIES = {"family-01": [1, 2], "family-02": [3, 9, 14], "family-03": [4, 5, 6, 7], "family-04": [8, 10, 16, 18],
            "family-05": [11, 13], "family-06": [12, 15, 17], "family-07": [19, 20]}
FOLDS = {"fold-1": ["family-01"], "fold-2": ["family-02", "family-07"], "fold-3": ["family-03"],
         "fold-4": ["family-04"], "fold-5": ["family-05", "family-06"]}
RETIRED = ["item-02", "item-04", "item-07", "item-09", "item-12", "item-14", "item-17", "item-19"]
LINKS = [["family-05", "family-06"]]


def _id(n):
    return f"item-{n:02d}"


def _key(**kw):
    objs = {_id(n): {"family": f, "values": {"odd": bool(n % 2)}} for f, ns in FAMILIES.items() for n in ns}
    return {"dataset": "split-demo", "version": 2, "truth": "person", "measures": ["value_accuracy"],
            "objects": objs, **kw}


def _manifest(**kw):
    folds = {name: {"families": fams, "ads": [_id(n) for f in fams for n in FAMILIES[f]]} for name, fams in FOLDS.items()}
    return {"development_folds": folds, "test": None, "retired_old_test": RETIRED, **kw}


def _split(**kw):
    return measure.apply_split(_key(), _manifest(**kw), LINKS)


def test_the_supplied_split_loads_with_six_independent_groups():
    key = measure.load_key(_split())
    s = ledger.summary(key)
    assert s["independent_groups"] == 6 and s["blind_test"] is None and sorted(s["retired"]) == RETIRED
    assert set(s["folds"]) == set(FOLDS) and s["folds"]["fold-5"]["groups"] == ["family-05+family-06"]
    assert measure.group_of(key, "item-11") == measure.group_of(key, "item-12") == "family-05+family-06"
    assert not set(measure.split_ids(key, "tuning")) & set(RETIRED)
    # resampling and source counting draw the independent group, not the family
    items = measure.items(key, {"per_object": {i: {"m": 1.0} for i in key["objects"]}}, "m")
    assert {k.split("/")[0] for k in items} == {"family-01", "family-02", "family-03", "family-04",
                                                "family-05+family-06", "family-07"}


def test_disjoint_ids_of_one_group_cannot_sit_in_two_folds():
    out = _split()
    out["objects"]["item-05"]["fold"] = "fold-1"  # a sibling cut of family-03, with its own id, in another fold
    with pytest.raises(measure.MeasureError, match="family-03 in fold-1, fold-3"):
        measure.load_key(out)


def test_linked_template_families_are_one_group():
    folds = dict(FOLDS, **{"fold-4": ["family-04", "family-05"], "fold-5": ["family-06"]})
    man = {"development_folds": {n: {"families": fs, "ads": [_id(x) for f in fs for x in FAMILIES[f]]}
                                 for n, fs in folds.items()}, "test": None, "retired_old_test": RETIRED}
    with pytest.raises(measure.MeasureError, match="family-05\\+family-06 in fold-4, fold-5"):
        measure.load_key(measure.apply_split(_key(), man, LINKS))
    measure.load_key(measure.apply_split(_key(), man, None))  # unlinked, the same folds are legal


@pytest.mark.parametrize("break_it, says", [
    (lambda m: m["development_folds"]["fold-1"].update(families=["family-02"]), "key and the manifest disagree"),
    (lambda m: m["development_folds"]["fold-3"]["ads"].append("item-04"), "is in fold"),
    (lambda m: m["development_folds"]["fold-3"]["ads"].remove("item-05"), "in no fold"),
    (lambda m: m["development_folds"]["fold-3"]["ads"].append("item-99"), "no object of the key"),
    (lambda m: m.update(retired_old_test=["item-99"]), "does not hold"),
])
def test_an_inconsistent_manifest_is_refused(break_it, says):
    m = _manifest()
    break_it(m)
    with pytest.raises(measure.MeasureError, match=says):
        measure.apply_split(_key(), m, LINKS)


def test_swapped_family_assignments_in_the_key_are_refused():
    k = _key()
    k["objects"]["item-01"]["family"], k["objects"]["item-03"]["family"] = "family-02", "family-01"
    with pytest.raises(measure.MeasureError, match="disagree"):
        measure.apply_split(k, _manifest(), LINKS)


@pytest.mark.parametrize("row, says", [
    ("item-05", "in fold fold-3"),        # a development item of the fold being scored
    ("item-04", "retired"),               # a retired item admitted to training
    ("item-99", "no object"),
])
def test_ineligible_training_rows_are_refused_before_running(row, says):
    key = measure.load_key(_split())
    ok = [i for f, ids in measure.folds(key).items() if f != "fold-3" for i in ids]
    measure.check_training(key, "fold-3", ok)
    with pytest.raises(measure.MeasureError, match=says):
        measure.check_training(key, "fold-3", ok + [row])


def test_development_only_evaluation_works_and_every_final_score_fails_closed(tmp_path):
    key = measure.load_key(_split())
    tune = measure.split_ids(key, "tuning")
    assert len(tune) == 12 and measure.score(key, {i: {"values": {"odd": key["objects"][i]["values"]["odd"]}}
                                                    for i in tune}, "tuning")["measures"]["value_accuracy"] == 1.0
    with pytest.raises(measure.MeasureError, match="no blind test"):
        measure.split_ids(key, "heldout")
    with pytest.raises(measure.MeasureError, match="no blind test"):
        ledger.test_set_id(key)
    (tmp_path / "key.yaml").write_text(yaml.safe_dump(_split()))
    for n, right in (("rule", True), ("const", False)):
        (tmp_path / f"{n}.json").write_text(json.dumps({i: {"values": {"odd": key["objects"][i]["values"]["odd"] if right
                                                                       else False}} for i in tune}))
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump({
        "name": "split-demo", "key": "key.yaml", "margin": 0.01,
        "candidates": [{"name": "rule", "tuning": "rule.json", "heldout": "rule.json"}],
        "baselines": [{"name": "const", "tuning": "const.json", "heldout": "const.json"}]}))
    dev = verdict_files.judge(tmp_path / "spec.yaml", tmp_path / "home", no_heldout=True, python_env=False)
    assert dev["outcome"] == "tuning_finalist_only" and dev["finalist"] == "rule"
    with pytest.raises(measure.MeasureError, match="no blind test"):
        verdict_files.judge(tmp_path / "spec.yaml", tmp_path / "home", python_env=False)
    got = preflight.key_problems(tmp_path / "key.yaml")
    assert any("no blind test" in p for p in got["problems"])
    with pytest.raises(measure.MeasureError, match="contradicts"):
        measure.load_key({**_split(), "heldout_ids": ["item-01"]})


def signal(item):
    return [1.0 if int(item["id"].split("-")[1]) % 2 else -1.0, 0.25]


def test_fit_scores_each_declared_fold_with_the_other_folds_only(tmp_path, home):
    k = tmp_path / "k.yaml"
    k.write_text(yaml.safe_dump(_split()))
    out = fit.fit(k, target="odd", name="s", version="1", features="test_declared_folds:signal", folds="by-source")
    assert out["folds"] == {"by": "declared", "count": 5, "groups": 6}
    assert out["training_objects"] == 12 and out["tuning"]["value_accuracy"] == 1.0
    card = fit.Model.load("s@1").card
    assert sorted(card["retired_excluded"]) == RETIRED and not set(card["training_ids"]) & set(RETIRED)
