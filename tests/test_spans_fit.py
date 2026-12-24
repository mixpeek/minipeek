"""`minipeek fit --target spans`: a trained model that writes several labelled spans per object, with no outside call."""
import numpy as np
import yaml

from minipeek import fit, measure, spans_fit


def span(a, b, label):
    return {"start": float(a), "end": float(b), "label": label}


def key_file(tmp_path, n=14):
    rng = np.random.default_rng(0)
    objects = {}
    for i in range(n):
        length = float(rng.integers(20, 40))
        a = float(rng.integers(2, 5))            # an intro of a few seconds
        b = length - float(rng.integers(3, 6))   # a close of a few seconds
        objects[f"o{i:02d}"] = {"length": length, "source": f"s{i}", "spans": [span(0, a, "intro"), span(a, b, "body"), span(b, length, "close")]}
    held = [f"o{i:02d}" for i in range(n - 4, n)]
    p = tmp_path / "k.yaml"
    p.write_text(yaml.safe_dump({"dataset": "clips", "version": 1, "truth": "person", "iou": 0.5, "heldout_ids": held, "objects": objects}))
    return p


def test_a_span_model_learns_order_and_lengths_and_predicts_from_the_store(tmp_path, home):
    k = key_file(tmp_path)
    out = spans_fit.fit(k, name="sections", version="v1", home=home, pictures=False)
    assert out["labels"] == ["body", "close", "intro"] and out["training_objects"] == 10 and out["tuning_is"] == "out_of_fold_by_source"
    assert out["tuning"]["labelled_span_f1"] >= 0.8, out["tuning"]
    preds, errors = fit.predict("sections@v1", k, "heldout", home)
    assert not errors and len(preds) == 4
    key = measure.load_key(k)
    for oid, p in preds.items():
        assert [s["label"] for s in p["spans"]] == ["intro", "body", "close"], p  # the order the training objects had
        assert p["spans"][0]["start"] == 0.0 and p["spans"][-1]["end"] == key["objects"][oid]["length"]
    assert measure.score(key, preds, "heldout")["measures"]["labelled_span_f1"] >= 0.8
    card = fit.Model.load("sections@v1", home).card
    assert card["learner"] == "span-steps" and not set(card["training_ids"]) & measure.heldout_set(key)


def test_a_transition_never_seen_in_training_is_never_predicted():
    labels = ["a", "b", "c"]
    shape = {"trans": np.array([[0, 5, 0], [0, 0, 5], [0, 0, 0]], float), "starts": np.array([5, 0, 0], float),
             "durs": np.array([[4, 2], [4, 2], [4, 2]], float)}
    logp = np.log(np.full((12, 3), 1 / 3))
    logp[:4, 2] = 0.0   # the steps look like c first, which no training object started with
    logp[4:8, 0] = 0.0  # then like a, which never followed c
    got = [s["label"] for s in spans_fit.decode(logp, shape, 12.0, 1.0, labels)]
    assert got in (["a", "b", "c"], ["a", "b"], ["a"]) and got[0] == "a"



def test_a_files_step_vectors_are_made_once_and_read_back(tmp_path, monkeypatch):
    from minipeek import embed, media

    monkeypatch.setenv("MINIPEEK_CACHE", str(tmp_path / "cache"))
    made = []

    class Fake:
        def image(self, frames):
            made.append(len(frames))
            return np.ones((len(frames), 4), np.float32)

    monkeypatch.setattr(embed, "embedder", lambda output: Fake())
    monkeypatch.setattr(media, "frames_at", lambda path, times, width=224: [b"f"] * len(times))
    f = tmp_path / "a.mp4"
    f.write_bytes(b"one video")
    item = {"id": "a", "path": str(f), "length": 6.0}
    first = spans_fit.raw_features(item, 1.0, "some_output")
    again = spans_fit.raw_features(item, 1.0, "some_output")
    assert made == [6] and np.array_equal(first[1], again[1])
    spans_fit.raw_features(item, 2.0, "some_output")  # another step is another set of vectors
    f.write_bytes(b"another video")
    spans_fit.raw_features(item, 1.0, "some_output")  # another file too
    assert made == [6, 3, 6]


def test_a_learning_curve_is_read_before_labels_are_bought(tmp_path, home):
    k = key_file(tmp_path, n=24)
    out = spans_fit.curve(k, pictures=False, epochs=150, draws=2, folds=4)
    assert out["metric"] == "labelled_span_f1" and len(out["points"]) >= 3
    assert [p["objects"] for p in out["points"]] == sorted(p["objects"] for p in out["points"])
    assert out["reading"] in ("flat", "rising") and str(out["points"][-1]["objects"]) in out["words"]
    held = set(yaml.safe_load(k.read_text())["heldout_ids"])
    assert out["points"][-1]["objects"] < 24 - len(held)   # held-out objects are never drawn


def test_a_curve_reads_flat_or_rising_from_its_second_half():
    pts = lambda *s: [{"objects": 10 * (j + 1), "score": x, "draws": [x - 0.01, x + 0.01]} for j, x in enumerate(s)]
    assert spans_fit.reading(pts(0.5, 0.6, 0.70, 0.71, 0.70))["reading"] == "flat"
    assert spans_fit.reading(pts(0.4, 0.5, 0.60, 0.70, 0.80))["reading"] == "rising"
    assert spans_fit.reading(pts(0.4, 0.5))["reading"] == "too_few_points"
