"""A key whose inputs were built so their answers are known had no honest score report: use: fixture was refused, so
a built test went in as truth: source. use: built_test writes test.basis built_test, the word Mixpeek's publishing
check reads, and never calls it a source fact."""
import pytest
import yaml

from minipeek import measure
from test_model_labelled_key import FACTS, _key, _report


def _built(**over):
    k = _key(**over)
    k.pop("labelling")
    return {**k, "truth": "source", "use": "built_test"}


def test_a_built_test_writes_its_own_basis(tmp_path, monkeypatch, capsys):
    code, out = _report(tmp_path, monkeypatch, _built(), FACTS)
    assert code == 0, capsys.readouterr().err
    test = yaml.safe_load(open(out))["test"]
    assert test["basis"] == "built_test" and "built so its answers are known" in test["basis_words"]
    assert measure.basis_words(measure.load_key(_built())) == measure.BUILT_BASIS_WORDS


def test_a_fixture_still_scores_no_publication_and_a_built_test_is_not_a_models(tmp_path, monkeypatch, capsys):
    code, _ = _report(tmp_path, monkeypatch, {**_built(), "use": "fixture"}, FACTS)
    assert code == 2 and "use: fixture" in capsys.readouterr().err
    with pytest.raises(measure.MeasureError, match="source or person"):
        measure.load_key({**_built(), "truth": "model"})
