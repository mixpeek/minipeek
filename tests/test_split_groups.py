"""A held-out object is unseen only if nothing of its group was tuned on: sibling cuts of one job, translations and
paraphrases share a source or a family, and minipeek refuses a split that puts a group on both sides, explicit or
hashed, before anything is fitted or scored. The ordinary key with no groups keeps its split."""
import pytest

from minipeek import evaluate, measure


def _key(**kw):
    objs = {f"x{i}": {"source": f"job{i % 20}", "values": {"odd": bool(i % 2)}} for i in range(60)}
    return {"dataset": "integer-demo", "version": 1, "truth": "source", "objects": objs, **kw}


def test_an_explicit_split_sharing_source_groups_is_refused():
    k = _key(heldout_ids=[f"x{i}" for i in range(40, 60)])  # the review's control: all 20 jobs on both sides
    with pytest.raises(measure.MeasureError, match="20 source group.*both sides"):
        measure.load_key(k)


def test_siblings_with_distinct_ids_are_grouped_by_family():
    objs = {f"cut{i}": {"source": f"cut{i}", "family": f"job{i // 3}", "values": {"n": i}} for i in range(18)}
    k = {"dataset": "fam", "version": 1, "truth": "source", "objects": objs}
    held = set(measure.split_ids(measure.load_key(k), "heldout"))
    tuned = set(measure.split_ids(measure.load_key(k), "tuning"))
    fam = lambda ids: {objs[i]["family"] for i in ids}  # noqa: E731
    assert held and tuned and not fam(held) & fam(tuned)
    with pytest.raises(measure.MeasureError, match="job0"):
        measure.load_key({**k, "heldout_ids": ["cut0"]})  # cut1 and cut2 are its family, tuned on
    assert measure.load_key({**k, "heldout_ids": ["cut0", "cut1", "cut2"]})


def test_the_hash_split_holds_out_whole_groups():
    k = measure.load_key(_key())
    held, tuned = measure.split_ids(k, "heldout"), measure.split_ids(k, "tuning")
    g = lambda ids: {k["objects"][i]["source"] for i in ids}  # noqa: E731
    assert held and tuned and not g(held) & g(tuned)


def test_a_key_with_no_groups_keeps_its_split():
    objs = {f"o{i}": {"values": {"n": i}} for i in range(30)}
    k = measure.load_key({"dataset": "plain", "version": 1, "truth": "source", "objects": objs})
    assert set(measure.split_ids(k, "heldout")) == evaluate.heldout_ids("plain", sorted(objs))


def test_one_group_cannot_be_split():
    objs = {f"o{i}": {"source": "one", "values": {"n": i}} for i in range(9)}
    with pytest.raises(measure.MeasureError, match="one source group"):
        measure.load_key({"dataset": "one", "version": 1, "truth": "source", "objects": objs})


def test_fit_folds_and_the_bootstrap_use_the_family():
    objs = {f"c{i}": {"source": f"c{i}", "family": f"j{i // 2}", "values": {"n": i}} for i in range(12)}
    k = measure.load_key({"dataset": "f", "version": 1, "truth": "source", "objects": objs})
    assert {measure.group_of(k, i) for i in objs} == {f"j{n}" for n in range(6)}
    assert all(x.split("/")[0].startswith("j") for x in measure.items(k, {"per_object": {i: {"m": 1} for i in objs}}, "m"))


def test_retrieval_query_groups_stay_on_one_side():
    qs = [{"query_id": f"q{i}", "group": f"need{i // 2}", "family": "topic"} for i in range(12)]
    held = evaluate.held_of({"dataset_name": "r", "queries": qs})
    fam = lambda ids: {f"need{int(i[1:]) // 2}" for i in ids}  # noqa: E731
    assert held and not fam(held) & fam({q["query_id"] for q in qs} - held)
    with pytest.raises(ValueError, match="both sides"):
        evaluate.held_of({"dataset_name": "r", "queries": qs, "metadata": {"heldout_ids": ["q0"]}})
