"""A split fixed with the dataset, and a search that says why it stopped."""
import pytest

from minipeek import evaluate as ev
from minipeek.eval_datasets import DatasetError, create

QS = [{"query_id": f"q{i}", "query_input": {"query": "x"}, "relevant_documents": ["d"]} for i in range(6)]


def test_the_declared_split_is_used_and_a_wrong_one_is_refused():
    ds = {"dataset_name": "d", "queries": QS}
    assert ev.held_of(ds) == ev.heldout_ids("d", [q["query_id"] for q in QS])
    assert ev.held_of({**ds, "metadata": {"heldout_ids": ["q1", "q4"]}}) == {"q1", "q4"}
    for bad in (["q9"], [], [q["query_id"] for q in QS], "q1"):
        with pytest.raises(ValueError, match="heldout_ids"):
            ev.held_of({**ds, "metadata": {"heldout_ids": bad}})
        with pytest.raises(DatasetError, match="heldout_ids"):
            create(type("N", (), {"id": "n", "list": lambda s, k: []})(), {**ds, "metadata": {"heldout_ids": bad}})


@pytest.fixture
def search(monkeypatch):
    def go(f2s, **kw):
        tried = []

        def score(svc, ns, body, ds, k=10, split="all"):
            f2 = body.get("f2", 0.5)
            if split == "tuning":
                tried.append(f2)
            return {"overall": {"f2": f2, "f2_se": 0.0, "ndcg10": 0, "n": 4}, "families": {}}

        monkeypatch.setattr(ev, "evaluate", score)
        monkeypatch.setattr(ev, "_body", lambda *a: {"stages": []})
        monkeypatch.setattr(ev, "_cutoffs", lambda *a: {})
        monkeypatch.setattr(ev, "candidates", lambda *a: [(f"c{i}", {"stages": [], "f2": x}) for i, x in enumerate(f2s)])
        monkeypatch.setattr("minipeek.events.emit", lambda *a, **k: None)
        r = ev.tune(None, type("N", (), {"name": "n"})(), "r", {"queries": QS}, log=lambda *_: None, **kw)
        return tried[1:], r

    return go


def test_without_patience_every_variant_of_a_round_is_tried(search):
    tried, r = search([0.4, 0.4, 0.4, 0.9], rounds=2)
    assert len(tried) == 8 and r["stopped"].startswith("no change helped in round 2") and r["picked"] == "c3"


def test_patience_stops_after_that_many_small_gains_in_a_row(search):
    tried, r = search([0.505, 0.4, 0.51, 0.9], patience=3, min_gain=0.01)
    assert len(tried) == 3 and r["stopped"].startswith("patience: 3")
    assert r["picked"] == "c0+c2"  # a small gain is kept, it only does not reset the count


def test_a_gain_of_the_size_asked_for_starts_the_count_again(search):
    tried, r = search([0.4, 0.4, 0.6, 0.4, 0.4, 0.7], rounds=1, patience=3, min_gain=0.01)
    assert len(tried) == 6 and r["stopped"] == "rounds: 1 done" and r["picked"] == "c2+c5"
    with pytest.raises(ValueError):
        search([0.4], patience=0)
