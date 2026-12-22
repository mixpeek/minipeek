"""An extractor's output against an answer key: each measure, what is refused, the verdict and the evidence item."""
import copy
import json

import pytest
import yaml

from minipeek import cli, measure
from minipeek.measure import MeasureError, load_key

S = lambda a, b, label=None: {"start": a, "end": b, **({"label": label} if label else {})}  # noqa: E731
KEY = {"dataset": "cuts", "version": 1, "truth": "person", "heldout_ids": ["v2"],
       "objects": {"v1": {"length": 10, "spans": [S(0, 4, "a"), S(4, 10, "b")]},
                   "v2": {"length": 8, "spans": [S(0, 2, "a"), S(2, 8, "b")]}}}
RIGHT = {k: {"spans": v["spans"]} for k, v in KEY["objects"].items()}


def scored(pred, key=KEY, **kw):
    return measure.score(load_key(key), pred, **kw)


def test_a_right_answer_scores_full_and_every_measure_the_key_answers_is_reported():
    m = scored(RIGHT)["measures"]
    assert set(m) == {*measure.SPAN, *measure.LABEL}
    assert all(v == (0.0 if k in measure.LOWER else 1.0) for k, v in m.items())


def test_the_measures_by_hand():
    m = scored({"v1": {"spans": [S(0, 5, "a"), S(5, 10, "a")]}, "v2": {"spans": [S(0, 8, "b")]}})["measures"]
    # v1: 0-5 on 0-4 is 0.8, 5-10 on 4-10 is 0.83; v2: 0-8 on 2-8 is 0.75, so 3 of 3 predicted and 3 of 4 in the key
    assert (m["span_precision"], m["span_recall"], m["span_f1"]) == (1.0, 0.75, round(6 / 7, 4))
    assert m["labelled_span_f1"] == round(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5), 4)
    # v1's cut is 1 s out; v2 has no cut, which costs its whole length
    assert (m["boundary_error_mean_s"], m["cut_f1"]) == (4.5, 0.0)
    assert m["label_seconds"] == round((4 + 6) / 18, 4)
    assert m["label_accuracy"] == 0.5


def test_one_predicted_span_matches_one_span_of_the_key():
    key = {**KEY, "heldout_ids": None, "iou": 0.3, "objects": {"v": {"length": 10, "spans": [S(0, 5), S(5, 10)]}}}
    assert scored({"v": {"spans": [S(0, 10)]}}, key)["measures"]["span_recall"] == 0.5


def test_a_match_is_the_most_pairs_there_are():
    # the best pair first (key 1 with prediction 0) would leave key 0 with none
    assert measure._pairs([[0], [0, 1]], 2) == 2 and measure._pairs([[0, 1], [0]], 2) == 2


def test_a_second_covered_twice_counts_once():
    key = {**KEY, "allow_overlap": True}
    m = scored({"v1": {"spans": [S(0, 4, "a"), S(1, 4, "a")]}}, key)["measures"]
    assert m["label_seconds"] == round(4 / 18, 4)


def test_a_prediction_that_cannot_be_scored_is_refused_and_costs_its_object():
    for bad in (S(4, 4), S(-1, 3), S(3, 11), S(3, float("nan")), S(None, 3)):
        r = scored({**RIGHT, "v1": {"spans": [bad]}})
        assert list(r["refused"]) == ["v1"] and r["measures"]["span_recall"] == 0.5, bad
    r = scored({**RIGHT, "v1": {"spans": [S(0, 6), S(5, 10)]}})
    assert "overlap" in r["refused"]["v1"][0]
    assert not scored({**RIGHT, "v1": {"spans": [S(0, 6), S(5, 10)]}}, {**KEY, "allow_overlap": True})["refused"]


def test_a_missing_object_is_named_and_costs():
    r = scored({"v1": RIGHT["v1"]})
    assert r["missing"] == ["v2"] and r["measures"]["span_recall"] == 0.5
    assert r["per_object"]["v1"]["span_f1"] == 1.0


def test_predictions_with_other_ids_are_an_error_never_a_zero():
    with pytest.raises(MeasureError, match="no prediction is for any"):
        scored({"v1.mp4": RIGHT["v1"]})


def test_nothing_there_is_an_answer_and_no_answer_is_not():
    objs = {**KEY["objects"], "empty": {"length": 5, "spans": []}, "unlabelled": {"length": 5}}
    extra = {"empty": {"spans": [S(0, 1)]}, "unlabelled": {"spans": [S(0, 1)]}}
    m = scored({**RIGHT, **extra}, {**KEY, "objects": objs})["measures"]
    assert m["span_precision"] == 0.8  # the piece in `empty` is wrong; the one in `unlabelled` is not judged


def test_values_and_presence():
    key = {"dataset": "d", "version": 1, "truth": "source", "number_tolerance": 0.1, "objects": {
        "a": {"values": {"bpm": 100, "key": "C"}, "windows": [{**S(0, 1), "present": True}, {**S(2, 3), "present": False}]},
        "b": {"values": {"bpm": 100}, "windows": [{**S(0, 1), "present": True}]}}}
    r = scored({"a": {"values": {"bpm": 109, "key": "D"}, "spans": [S(0, 3)]}, "b": {"values": {"bpm": True}}}, key)
    assert r["measures"] == {"value_accuracy": round(1 / 3, 4), "presence_f1": 0.5}


def test_f2_weighs_recall_and_is_scored_only_when_named():
    # 3 of 3 predicted right, 3 of 4 in the key: precision 1, recall 0.75
    pred = {"v1": {"spans": [S(0, 5, "a"), S(5, 10, "a")]}, "v2": {"spans": [S(0, 8, "b")]}}
    assert "span_f2" not in scored(pred)["measures"]  # a key that does not name it keeps its measures
    r = scored(pred, {**KEY, "measures": ["span_f1", "span_f2"], "primary": "span_f2"})
    assert r["measures"] == {"span_f1": round(6 / 7, 4), "span_f2": round(5 * 0.75 / (4 + 0.75), 4)}
    assert r["measures"]["span_f2"] < r["measures"]["span_f1"]  # recall is the weak side, and F2 weighs it
    assert r["per_object"]["v1"]["span_f2"] == 1.0 and r["per_object"]["v2"]["span_f2"] == round(5 * 0.5 / 4.5, 9)
    assert measure.run(load_key({**KEY, "primary": "span_f2"}), pred)["verdict"]["measure"] == "span_f2"


def test_presence_f2_and_a_nothing_here_window():
    key = {"dataset": "d", "version": 1, "truth": "source", "measures": ["presence_f1", "presence_f2"], "objects": {
        "a": {"windows": [{**S(0, 1), "present": True}, {**S(2, 3), "present": True}, {**S(4, 5), "present": False}]},
        "b": {"windows": [{**S(0, 1), "present": False}]}}}
    # a: one of two present windows seen and nothing else marked, so precision 1 and recall 0.5; b: nothing predicted
    r = scored({"a": {"spans": [S(0, 1)]}, "b": {}}, key)
    assert r["measures"] == {"presence_f1": round(2 / 3, 4), "presence_f2": round(5 * 0.5 / (4 + 0.5), 4)}
    assert r["per_object"]["b"]["presence_f2"] == 1.0
    with pytest.raises(MeasureError, match="no answers"):
        load_key({**KEY, "measures": ["presence_f2"]})


@pytest.mark.parametrize("change, says", [
    ({"tolerence": 1}, "unknown field"), ({"truth": "me"}, "truth is one of"), ({"version": None}, "needs version"),
    ({"measures": ["f9"]}, "unknown measure"), ({"measures": ["value_accuracy"]}, "no answers"),
    ({"heldout_ids": ["v9"]}, "does not hold"), ({"heldout_ids": ["v1", "v2"]}, "nothing to tune on"),
    ({"objects": {"v1": {"length": 3, "spans": [S(0, 4)]}}}, "key itself"),
    ({"objects": {"v1": {"spans": [S(0, 1), S(1, 2)]}}, "heldout_ids": None, "measures": ["boundary_error_mean_s"]}, "no answers")])
def test_a_key_that_says_something_wrong_is_refused(change, says):
    with pytest.raises(ValueError, match=says):
        load_key({**KEY, **change})


def test_the_split_is_the_declared_one_or_the_hash():
    from minipeek.evaluate import heldout_ids

    assert measure.split_ids(load_key(KEY), "heldout") == ["v2"] and measure.split_ids(load_key(KEY), "tuning") == ["v1"]
    k = load_key({**KEY, "heldout_ids": None})
    assert set(measure.split_ids(k, "heldout")) == heldout_ids("cuts", ["v1", "v2"])


def many(cut_at, n=24):
    """n sources of one object each, a cut at 5 in the key and at cut_at(i) in the prediction."""
    key = {"dataset": "many", "version": 1, "truth": "person", "measures": ["cut_f1", "span_f1"], "tolerance_s": 0.1, "objects": {
        f"v{i}": {"length": 10, "spans": [S(0, 5), S(5, 10)]} for i in range(n)}}
    return load_key(key), {f"v{i}": {"spans": [S(0, cut_at(i)), S(cut_at(i), 10)]} for i in range(n)}


def test_a_win_is_more_than_a_higher_total():
    k, best = many(lambda i: 5)
    wins = lambda a, b: measure.run(k, a, {"b": b}, "cut_f1")["verdict"]  # noqa: E731
    one_off, most_off = many(lambda i: 5 if i else 6)[1], many(lambda i: 6 if i % 4 else 5)[1]
    assert not wins(best, best)["wins"]
    v = wins(best, one_off)  # better on one source of 24: the total is higher and it is still a tie
    assert v["score"] > v["baselines"]["b"]["score"] and v["baselines"]["b"]["lower_end"] == 0 and not v["wins"]
    assert wins(best, most_off)["wins"] and not wins(most_off, best)["wins"]
    assert not measure.run(k, best)["verdict"]["wins"]  # nothing to beat
    assert not wins({**best, "v1": {"spans": [S(9, 1)]}}, most_off)["wins"]  # something refused
    assert v["sources"] == 24


def test_a_measure_in_seconds_cannot_pick_the_winner():
    with pytest.raises(MeasureError, match="in seconds"):
        load_key({**KEY, "primary": "boundary_error_mean_s"})
    with pytest.raises(MeasureError, match="0 to 1"):
        measure.run(load_key(KEY), RIGHT, primary="boundary_error_median_s")


def test_every_candidate_has_the_same_items_and_nothing_can_be_the_right_answer():
    key = load_key({"dataset": "d", "version": 1, "truth": "person", "objects": {
        "a": {"source": "film", "length": 9, "spans": [S(0, 2, "x"), S(2, 9, "y")], "windows": [{**S(0, 1), "present": True}], "text": "hello"},
        "none": {"source": "film", "length": 9, "spans": [], "windows": [{**S(0, 1), "present": False}], "text": ""},
        "one": {"length": 9, "spans": [S(0, 9)]}}})
    quiet = measure.score(key, {"none": {}, "one": {"spans": [S(0, 9)]}})
    loud = measure.score(key, {"none": {"spans": [{**S(0, 1), "text": "noise"}]}, "one": {"spans": [S(0, 4), S(4, 9)]}})
    for m in key["measures"]:
        assert measure.items(key, quiet, m).keys() == measure.items(key, loud, m).keys()
    for m in ("span_f1", "span_precision", "span_recall", "cut_f1", "presence_f1", "word_accuracy"):
        assert (quiet["per_object"]["none"][m], loud["per_object"]["none"][m] if m != "cut_f1" else 0) == (1.0, 0.0), m
    assert quiet["per_object"]["one"]["cut_f1"] == 1.0 and loud["per_object"]["one"]["cut_f1"] == 0.0
    # a missing or refused object is 0 even where nothing was the right answer
    bad = measure.score(key, {"none": {"spans": [S(3, 1)]}, "one": {}})
    assert bad["per_object"]["none"]["span_f1"] == 0.0 and bad["per_object"]["a"]["word_accuracy"] == 0.0
    assert set(measure.items(key, quiet, "span_f1")) == {"film/a", "film/none", "one/one"}


def test_word_accuracy():
    key = load_key({"dataset": "d", "version": 1, "truth": "person", "objects": {
        "a": {"text": "It's a well-known 3.5% rate, OK?"}, "b": {"text": "one two"}}})
    assert measure.words("It\u2019s a well-known 3.5% rate, OK?") == ["its", "a", "well", "known", "3.5", "rate", "ok"]
    r = measure.score(key, {"a": {"spans": [{**S(3, 4), "text": "3.5 rates ok"}, {**S(0, 3), "text": "its a well known"}]},
                            "b": {"text": "one and two more things here"}})
    assert r["word_errors"] == {"substitutions": 1, "deletions": 0, "insertions": 4, "reference_words": 9}
    assert r["measures"] == {"word_accuracy": round(1 - 5 / 9, 4)}
    assert r["per_object"]["b"] == {"word_accuracy": 0.0}  # more errors than words is 0, never less
    assert measure.word_errors("a b c d".split(), "a c x d".split()) == (0, 1, 1)


FACTS = {"code_hash": "sha256:" + "a" * 64, "commit": "b" * 40, "cost_per_item_usd": 0.0, "not_tried": ["a larger one"],
         "looked_at": {"by": "a", "built_by": "b", "sources": ["v1", "v2", "v3"]}, "kinds": {"strong": "published"}}


def test_the_score_report_holds_every_item_and_the_freeze_is_real(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    key, best = many(lambda i: 5)
    weak, strong = many(lambda i: 6)[1], many(lambda i: 6 if i % 2 else 5)[1]
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    raw = {**{k: v for k, v in key.items() if k != "heldout_ids"}, "heldout_ids": [f"v{i}" for i in range(22)]}
    kf, out = p("key.json", raw), str(tmp_path / "score.yaml")
    args = ["measure", kf, p("best.json", best), "--baseline", f"weak={p('weak.json', weak)}", "--baseline",
            f"strong={p('strong.json', strong)}", "--split", "heldout", "--score-report", out, "--facts", p("facts.json", FACTS)]
    assert cli.main(args) == 2 and "--rerun" in capsys.readouterr().err
    args += ["--rerun", p("again.json", best)]
    assert cli.main(["measure", "--freeze", kf]) == 0 and cli.main(args) == 0
    rep = yaml.safe_load(open(out))
    assert rep["test"]["frozen_at"] < rep["test"]["first_trial_at"] and rep["winner"] == "candidate"
    assert {n: c["kind"] for n, c in rep["candidates"].items()} == {"candidate": "ours", "weak": "baseline", "strong": "published"}
    assert len(rep["rerun"]) == 22 and rep["rerun"] == rep["candidates"]["candidate"]["items"] and rep["rerun"]["v3/v3"] == 1.0
    p("facts.json", {k: v for k, v in FACTS.items() if k != "cost_per_item_usd"})
    capsys.readouterr()
    assert cli.main(args) == 2 and "needs cost_per_item_usd" in capsys.readouterr().err
    p("facts.json", FACTS)
    p("key.json", {**raw, "tolerance_s": 5})
    assert cli.main(args) == 2 and "changed since" in capsys.readouterr().err


def test_a_key_frozen_after_a_trial_says_so_and_one_never_frozen_makes_no_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    kf, pred, facts = p("k.json", KEY), p("p.json", RIGHT), p("f.json", {**FACTS, "kinds": {}})
    args = ["measure", kf, pred, "--split", "heldout", "--rerun", pred, "--facts", facts, "--score-report", str(tmp_path / "s.yaml")]
    assert cli.main(args) == 2 and "never frozen" in capsys.readouterr().err
    assert cli.main(["measure", "--freeze", kf]) == 0 and cli.main(args) == 0
    t = yaml.safe_load((tmp_path / "s.yaml").read_text())["test"]
    assert t["frozen_at"] > t["first_trial_at"]


def test_documents_become_predictions():
    docs = [{"asset": "v1", "start_time": 0, "end_time": 4, "role": "a", "n": 2},
            {"asset": "v1", "start_time": 4, "end_time": 10, "role": "b", "n": 2}, {"start_time": 1, "end_time": 2}]
    got = measure.from_documents(docs, "asset", label="role", values=["n"])
    assert got == {"v1": {"spans": KEY["objects"]["v1"]["spans"], "values": {"n": 2}}}
    with pytest.raises(MeasureError, match="two values"):
        measure.from_documents([{"asset": 1, "n": 1}, {"asset": 1, "n": 2}], "asset", values=["n"])
    with pytest.raises(MeasureError, match="match field"):
        measure.from_documents(docs, "asset_id")


def result(**kw):
    worse = {"v1": RIGHT["v1"], "v2": {"spans": [S(0, 8, "a")]}}
    return json.loads(json.dumps(measure.run(load_key(kw.pop("key", KEY)), kw.pop("pred", RIGHT), {"old": worse, "older": {"v2": {}}},
                                             "span_f1", kw.pop("split", "heldout"))))


def test_a_saved_result_computes_again_and_a_changed_one_does_not():
    r = result()
    assert measure.check(r) == []
    for path in (("measures", "span_f1"), ("verdict", "score")):
        bad = copy.deepcopy(r)
        bad[path[0]][path[1]] = 0.123
        assert measure.check(bad) == [path[0]]


def test_evidence_is_mixpeeks_item_and_only_from_a_result_that_can_stand():
    item = measure.evidence(result(), "evals/cuts.json")
    assert item == {"dataset": "cuts@1", "metric": "span_f1", "score": 1.0, "held_out": True, "date": item["date"],
                    "source": "evals/cuts.json", "n_queries": 1, "baseline": "old", "baseline_score": 0.6667}
    forged = result()
    forged["measures"]["span_f1"] = forged["verdict"]["score"] = 0.99
    for r, says in ((result(split="all"), "held-out"), (result(key={**KEY, "truth": "model"}), "a model wrote"),
                    (result(pred={"v2": {"spans": [S(3, 1)]}}), "refused"), (forged, "compute again")):
        with pytest.raises(MeasureError, match=says):
            measure.evidence(r, "x")


RECORD = """# a comment that stays
name: cutter
evidence:
  unmeasured: true

# about the reads
reads: [video]   # kept
"""


@pytest.mark.parametrize("text", [RECORD, "name: cutter   # kept\nreads: [video]\n",
                                  "name: c   # kept\nevidence:\n  items:\n  - {dataset: d, metric: f1, score: 0.1, date: 2026-01-02}\n",
                                  # Mixpeek's records also write evidence as a bare list: it crashed with 'list' has no .get
                                  "name: c   # kept\nevidence:\n- {dataset: d, metric: f1, score: 0.1, date: 2026-01-02}\n"])
def test_evidence_goes_into_a_record_once_and_nothing_else_moves(tmp_path, text):
    f = tmp_path / "r.yaml"
    f.write_text(text)
    item = measure.evidence(result(), "evals/cuts.json")
    measure.add_evidence(f, item)
    measure.add_evidence(f, item)
    doc = yaml.safe_load(f.read_text())
    items = doc["evidence"] if isinstance(doc["evidence"], list) else doc["evidence"]["items"]
    assert isinstance(doc["evidence"], list) == ("evidence:\n-" in text)                   # the file keeps its shape
    assert [json.loads(json.dumps(x, default=str)) for x in items].count(item) == 1
    assert len(items) == (2 if "0.1" in text else 1) and "unmeasured" not in doc["evidence"]
    assert "# kept" in f.read_text() and ("# about the reads" in f.read_text()) == (text is RECORD)


def test_the_command_scores_writes_and_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    key, pred, old = p("key.json", KEY), p("pred.json", RIGHT), p("old.json", {"v2": {"spans": [S(0, 8)]}})
    (tmp_path / "r.yaml").write_text(RECORD)
    out = str(tmp_path / "result.json")
    args = ["measure", key, pred, "--baseline", f"old={old}", "--primary", "span_f1", "--split", "heldout", "-o", out]
    assert cli.main([*args, "--evidence", str(tmp_path / "r.yaml"), "--source", "evals/x.json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"]["wins"] is True
    assert yaml.safe_load((tmp_path / "r.yaml").read_text())["evidence"]["items"][0]["source"] == "evals/x.json"
    assert cli.main(["measure", "--check", out]) == 0
    r = json.loads(open(out).read())
    r["measures"]["span_f1"] = 0.5
    p("result.json", r)
    assert cli.main(["measure", "--check", out]) == 1
    assert cli.main(["measure", key]) == 2 and cli.main([*args, "--evidence", str(tmp_path / "r.yaml")]) == 2
