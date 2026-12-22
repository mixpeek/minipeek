"""fit --folds by-source: a fitted candidate's tuning score was in sample (the model scored the objects it learned),
so a model that only memorised read as perfect, and a consumer ran one fit per fold by hand (322 fits for one
function). Out of fold, each source is predicted by a model trained on the other sources only."""
import pytest
import yaml

from minipeek import fit, measure

N = 24  # objects, three per source


def ident(item):  # a feature only memorising can use: one dimension per object
    v = [0.0] * N
    v[int(item["id"][1:])] = 1.0
    return v


def signal(item):  # a feature that carries the answer
    return [1.0 if int(item["id"][1:]) % 2 else -1.0, 0.3]


def _key(tmp_path):
    objs = {f"o{i}": {"source": f"ad{i // 3}", "values": {"odd": bool(i % 2)}} for i in range(N)}
    objs["h0"] = {"source": "adh", "values": {"odd": False}}
    objs["h1"] = {"source": "adh", "values": {"odd": True}}
    k = tmp_path / "k.yaml"
    k.write_text(yaml.safe_dump({"dataset": "odd", "version": 1, "truth": "source", "measures": ["value_accuracy"],
                                 "heldout_ids": ["h0", "h1"], "objects": objs}))
    return k


def test_out_of_fold_shows_memorising_and_keeps_a_real_signal(tmp_path, home):
    k = _key(tmp_path)
    memo_in = fit.fit(k, target="odd", name="m", version="1", features="test_fit_folds:ident")
    memo = fit.fit(k, target="odd", name="m", version="2", features="test_fit_folds:ident", folds="by-source")
    real = fit.fit(k, target="odd", name="r", version="1", features="test_fit_folds:signal", folds="by-source")
    assert memo_in["tuning"]["value_accuracy"] == 1.0 and memo_in["tuning_is"] == "in_sample"
    assert memo["tuning"]["value_accuracy"] <= 0.6 and memo["tuning_is"] == "out_of_fold_by_source"
    assert memo["folds"] == {"by": "source", "count": 8}
    assert real["tuning"]["value_accuracy"] == 1.0
    card = fit.Model.load("r@1").card
    assert card["metrics"]["tuning_is"] == "out_of_fold_by_source" and len(card["training_ids"]) == N  # stored: all


def test_folds_need_two_sources(tmp_path, home):
    k = _key(tmp_path)
    doc = yaml.safe_load(k.read_text())
    for o in doc["objects"].values():
        o["source"] = "one"
    k.write_text(yaml.safe_dump(doc))
    # a key of one source cannot be split without the held-out objects sharing it: refused when the key loads
    with pytest.raises((fit.FitError, measure.MeasureError), match="2 or more sources|source group"):
        fit.fit(k, target="odd", name="x", version="1", features="test_fit_folds:signal", folds="by-source")


def test_finetune_folds_by_source_when_a_local_model_is_given(tmp_path, home):
    import os

    base = os.environ.get("MINIPEEK_FIT_TEST_BASE")
    if not base:
        pytest.skip("set MINIPEEK_FIT_TEST_BASE to a local model folder to fine-tune one")
    k = _key(tmp_path)
    doc = yaml.safe_load(k.read_text())
    media = tmp_path / "m"
    media.mkdir()
    for oid in doc["objects"]:
        (media / f"{oid}.txt").write_text("odd number" if doc["objects"][oid]["values"]["odd"] else "even number")
    (tmp_path / "k.yaml.sources.json").write_text(__import__("json").dumps(
        {"media": {o: f"m/{o}.txt" for o in doc["objects"]}}))
    got = fit.fit(k, target="odd", name="ft", version="1", learner="finetune", embed="text", base=base, epochs=1,
                  folds="by-source")
    assert got["tuning_is"] == "out_of_fold_by_source" and got["folds"]["count"] == 8
