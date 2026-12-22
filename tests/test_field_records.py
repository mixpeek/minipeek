"""A record that reads fields and no file (a segment, a box, lists of lines) could not be run: tuning handed run() a
path and an id only, and a registry function in a manifest had to find a video or audio file first ("the row has no
video or audio to read"). A sidecar entry may now be the object's fields (with its own params), and a function whose
reads are all fields runs on a row's fields, through the collection's input_mappings."""
import json
import sys
from types import SimpleNamespace

from minipeek import cards, plugins, tune_extractor as te
from test_cards import record, registry  # noqa: F401


def test_a_sidecar_entry_of_fields_is_the_item_and_its_params_are_that_objects(tmp_path):
    side = tmp_path / "k.sources.json"
    side.write_text(json.dumps({"media": {"a": "a.mp4", "b": {"lines": ["one", "two"], "params": {"min": 2}},
                                          "c": {"box": [0, 0, 1, 1], "path": "c.png"}}}))
    every = te.media_of(side)
    seen = []

    def run(item, params):
        seen.append((item, params))
        return [{"n": len(item.get("lines") or [])}]

    preds, errors, _ = te.predict(run, every, ["a", "b", "c"], {"min": 1})
    assert not errors
    assert seen[0] == ({"path": str(tmp_path / "a.mp4"), "id": "a"}, {"min": 1})
    assert seen[1] == ({"lines": ["one", "two"], "id": "b"}, {"min": 2})                    # its own params win
    assert seen[2][0] == {"box": [0, 0, 1, 1], "path": str(tmp_path / "c.png"), "id": "c"}
    assert preds["b"] == {"values": {"n": 2}}


def test_a_function_of_fields_alone_runs_in_a_manifest_through_its_mapping(registry, monkeypatch, tmp_path):  # noqa: F811
    src = "def run(item, params):\n    return [{'count': len(item['lines']), 'first': item['lines'][0]}]\n"
    rec = record("count-lines", ["lines"], {"count": "number", "first": "text"}, False, "count lines", source=src)
    (tmp_path / "models.json").write_text(json.dumps({"models": [rec]}))
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    spec = cards.register_card("count_lines", "v1", "count-lines")
    ctx = SimpleNamespace(collection={"feature_extractor": {"input_mappings": {"lines": "transcript_lines"}}}, collections=[])
    (doc,) = plugins.REGISTRY["count_lines@v1"]["fn"]({"transcript_lines": ["hi", "there"], "start_time": 1.0,
                                                       "end_time": 4.0}, {}, ctx)
    assert doc["count"] == 2 and doc["first"] == "hi" and (doc["start_time"], doc["end_time"]) == (1.0, 4.0)
    assert spec["reads"] == ["lines"]
