"""minipeek dataset: rows into an answer key; the licence decides whether it may ever score a publication."""
import json

import pytest

from minipeek import cli, datasets, measure

ROWS = [{"meeting": f"m{i}", "words": f"hello there number {i}", "turns": [{"start": 0, "end": 2, "label": "a"},
                                                                           {"start": 1, "end": 3, "label": "b"}],
         "len": 10} for i in range(9)]


def _file(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in ROWS))
    return str(p)


def test_a_commercial_licence_makes_a_key_that_can_publish(tmp_path):
    key, side = datasets.key(_file(tmp_path), dataset="talks", truth="person", id_field="meeting", licence="CC-BY-4.0",
                             text="words", spans="turns", length="len")
    assert key["use"] == "publish" and side["licence_given_by"] == "the importer"
    key["allow_overlap"] = "across_labels"  # speakers overlap; one speaker's turns do not
    k = measure.load_key(key)
    assert k["objects"]["m0"]["text"].startswith("hello") and set(k["heldout_ids"]) < set(k["objects"])


def test_no_licence_or_a_research_one_is_refused_unless_exploring(tmp_path):
    with pytest.raises(datasets.DatasetError, match="explore-only"):
        datasets.key(_file(tmp_path), dataset="t", truth="person", id_field="meeting")
    with pytest.raises(datasets.DatasetError):
        datasets.key(_file(tmp_path), dataset="t", truth="person", id_field="meeting", licence="cc-by-nc-4.0")
    key, _ = datasets.key(_file(tmp_path), dataset="t", truth="person", id_field="meeting", licence="cc-by-nc-4.0",
                          explore_only=True, text="words")
    k = measure.load_key(key)
    pred = {o: {"text": v["text"]} for o, v in k["objects"].items()}
    result = measure.run(k, pred, split="heldout")
    assert result["use"] == "explore"
    with pytest.raises(measure.MeasureError, match="exploring only"):
        measure.score_report(result, pred, {}, {"frozen_at": "x", "key_sha256": result["key_sha256"]})


def test_overlap_within_one_label_is_refused():
    assert measure.problems({"spans": [{"start": 0, "end": 2, "label": "a"}, {"start": 1, "end": 3, "label": "b"}]},
                            10, "across_labels") == []
    assert measure.problems({"spans": [{"start": 0, "end": 2, "label": "a"}, {"start": 1, "end": 3, "label": "a"}]},
                            10, "across_labels")


def test_the_command_writes_key_and_sidecar_and_never_rewrites(tmp_path, capsys):
    k = str(tmp_path / "k.yaml")
    args = ["dataset", _file(tmp_path), "--key", k, "--dataset", "talks", "--truth", "person", "--id", "meeting",
            "--licence", "cc0-1.0", "--text", "words"]
    assert cli.main(args) == 0 and json.loads(capsys.readouterr().out)["use"] == "publish"
    with pytest.raises(SystemExit):
        cli.main(args)
