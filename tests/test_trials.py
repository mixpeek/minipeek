import json

import pytest
from fastapi.testclient import TestClient

from minipeek import cli, trials
from minipeek.measure import MeasureError, load_key, run
from minipeek.server import create_app
from minipeek.service import Service
from minipeek.store import Store

N = 24


def key(truth="person"):
    return load_key({"dataset": "a/cuts", "version": 1, "truth": truth, "primary": "cut_f1", "tolerance_s": 0.1, "objects": {
        f"v{i}": {"length": 10, "spans": [{"start": 0, "end": 5}, {"start": 5, "end": 10}]} for i in range(N)}})


def pred(wrong):
    """Every object's cut in the right place, but for the first `wrong`."""
    return {f"v{i}": {"spans": [{"start": 0, "end": c}, {"start": c, "end": 10}]} for i in range(N) for c in [7 if i < wrong else 5]}


def add(root, name, wrong, k=None, **kw):
    return trials.record(root, json.loads(json.dumps(run(k or key(), pred(wrong), {"weak": pred(N)}, candidate=name))), **kw)


def test_the_cheapest_and_fastest_must_tie_with_the_best(tmp_path):
    add(tmp_path, "big", 0, cost_usd=0.02, seconds=9)
    add(tmp_path, "small", 1, cost_usd=0.001, seconds=2, note="a smaller model")  # one source of 24 worse: a tie
    add(tmp_path, "free", 12, cost_usd=0, seconds=0.1)  # half wrong: cheapest of all, and no tie
    add(tmp_path, "unknown", 1)  # ties, and nobody measured what it costs
    t = trials.board(tmp_path, "a/cuts")["tables"][0]
    assert (t["best"], t["cheapest"], t["fastest"]) == (1, 2, 2)
    assert [r["ties_best"] for r in t["trials"]] == [True, True, False, True]
    assert t["trials"][1]["note"] == "a smaller model" and t["trials"][3]["cost_usd"] is None and t["trials"][0]["wins"]


def test_only_like_is_compared_with_like(tmp_path):
    add(tmp_path, "a", 0, setting="isolated")
    add(tmp_path, "b", 3, setting="chained")
    add(tmp_path, "c", 6, key("model"))
    b = trials.board(tmp_path, "a/cuts")
    assert [(t["setting"], t["best"], t["truth"]) for t in b["tables"]] == [(None, 3, "model"), ("chained", 2, "person"), ("isolated", 1, "person")]
    assert "stand-in" in b["tables"][0]["basis"]
    with pytest.raises(MeasureError, match="rank on one of"):
        trials.board(tmp_path, "a/cuts", "boundary_error_median_s")
    with pytest.raises(MeasureError, match="setting"):
        add(tmp_path, "d", 0, setting="other")
    with pytest.raises(MeasureError, match="cost"):
        add(tmp_path, "d", 0, cost_usd=float("nan"))


def test_a_refused_trial_is_kept_and_never_the_best(tmp_path):
    p = {**pred(0), "v3": {"spans": [{"start": 9, "end": 1}]}}
    trials.record(tmp_path, json.loads(json.dumps(run(key(), p, candidate="broken"))))
    t = trials.board(tmp_path, "a/cuts")["tables"][0]
    assert t["best"] is None and t["trials"][0]["refused"] == 1
    worst = trials.objects(tmp_path, "a/cuts", 1, "cut_f1")[0]
    assert worst["object"] == "v3" and worst["score"] == 0 and worst["why"]
    assert trials.listing(tmp_path)[0]["best"] is None


def test_the_command_scores_a_retriever_in_the_same_trial_and_the_page_shows_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    monkeypatch.setenv("MINIPEEK_EMBEDDER", "hash")
    svc = Service(Store(tmp_path))  # the store the command opens from MINIPEEK_HOME
    svc.apply_manifest(open("examples/notes.manifest.yaml").read())
    p = lambda n, x: (tmp_path / n).write_text(json.dumps(x)) and str(tmp_path / n)  # noqa: E731
    k = {x: v for x, v in key().items() if x != "heldout_ids"}
    args = ["measure", p("k.json", k), p("p.json", pred(0)), "--name", "one", "--note", "first <b>", "--cost", "0.001", "--seconds", "2",
            "--setting", "chained", "--tag", "run=r1", "--next", "try audio", "--namespace", "notes-demo", "--retriever", "search"]
    assert cli.main(args) == 2 and "go together" in capsys.readouterr().err
    assert cli.main([*args, "--searches", "examples/notes.labels.json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["trial"] == 1 and out["search"]["n"] > 0
    c = TestClient(create_app(svc.store))
    assert c.get("/ui/trials").json()["results"][0]["dataset"] == "a/cuts"
    b = c.get("/ui/trials/board", params={"dataset": "a/cuts", "by": "search_ndcg10"}).json()
    row = b["tables"][0]["trials"][0]
    assert row["score"] == out["search"]["ndcg10"] and row["search"]["stages"] and row["tags"] == {"run": "r1"} and row["next"] == "try audio"
    assert len(c.get("/ui/trials/objects", params={"dataset": "a/cuts", "n": 1, "by": "search_ndcg10"}).json()["results"]) == out["search"]["n"]
    assert c.get("/ui/trials/board", params={"dataset": "../x"}).status_code == 404
    assert cli.main(["board"]) == 0 and cli.main(["board", "a/cuts", "--by", "search_f2"]) == 0
    assert "best, cheapest, fastest" in capsys.readouterr().out
