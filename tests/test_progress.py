"""A loop over many extractors gave no progress for an hour: each trial, fold and object now appends a line to a
progress file anyone can tail."""
import json

from minipeek import progress, tune_extractor as te
from test_fit_folds import _key
from minipeek import fit


def test_every_trial_fold_and_object_leaves_a_line(tmp_path, home, monkeypatch):
    f = tmp_path / "run" / "progress.jsonl"
    monkeypatch.setenv("MINIPEEK_PROGRESS", str(f))
    fit.fit(_key(tmp_path), target="odd", name="p", version="1", features="test_fit_folds:signal", folds="by-source")
    te.predict(lambda item, params: [{"odd": True}], {"a": "x", "b": "y"}, ["a", "b"], {})
    lines = [json.loads(x) for x in f.read_text().splitlines()]
    steps = [x["step"] for x in lines]
    assert steps.count("fit fold") == 8 and steps.count("trial") == 1 and steps.count("object") == 2
    trial = next(x for x in lines if x["step"] == "trial")
    assert trial["extractor"] == "p@1" and trial["score"]["value_accuracy"] == 1.0 and trial["at"].endswith("Z")


def test_no_file_when_unset_and_no_root(monkeypatch):
    monkeypatch.delenv("MINIPEEK_PROGRESS", raising=False)
    assert progress.path(None) is None
    progress.note("x")  # writes nothing, raises nothing
