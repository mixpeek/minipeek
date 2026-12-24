"""`minipeek routes`: extractors fit by the types they read and write, and a route is found from those types alone."""
import importlib.util

import pytest
import yaml

from minipeek import routes


def catalog(tmp_path, **more):
    for name, reads, writes, body in (
            ("cutter", {"video": "file"}, {"cuts": "json"}, "return {'cuts': [1.0, 2.0]}"),
            ("words", {"video": "file"}, {"words": "json"}, "return {'words': ['a', 'b']}"),
            ("namer", {"cuts": "json", "words": "json"}, {"spans": "json"},
             "return {'spans': [{'start': 0.0, 'end': c, 'label': w} for c, w in zip(item['cuts'], item['words'])]}")):
        d = tmp_path / "rec" / name / "v1"
        d.mkdir(parents=True)
        (d / "plugin.yaml").write_text(yaml.safe_dump({"name": name, "reads": reads, "writes": writes}))
        (d / "run.py").write_text(f"def run(item, params=None):\n    {body}\n")
    doc = {
        "representations": {"video": {"fields": {"video": "file"}}, "timeline": {"fields": {"cuts": "json", "words": "json"}},
                            "sections": {"fields": {"spans": "json"}}, "hooks": {"fields": {"hook": "json"}}},
        "extractors": {
            "cutter": {"record": "rec/cutter/v1", "cost_usd_per_item": 0.001, "seconds_per_item": 0.4},
            "words": {"record": "rec/words/v1", "cost_usd_per_item": 0.002, "seconds_per_item": 3.0},
            "namer": {"record": "rec/namer/v1", "cost_usd_per_item": 0.004, "seconds_per_item": 1.0},
            "reader": {"reads": {"video": "file"}, "writes": {"spans": "json"}, "cost_usd_per_item": 0.045,
                       "seconds_per_item": 8, "one_shot": True},
            "hooker": {"reads": {"cuts": "json", "words": "json"}, "writes": {"hook": "json"}, "cost_usd_per_item": 0.003},
            "wrong_type": {"reads": {"cuts": "string"}, "writes": {"spans": "json"}}},
        "pipelines": {"timeline_builder": ["cutter", "words"]}, **more}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(doc))
    return routes.load(tmp_path / "catalog.yaml")


def test_routes_are_found_from_types_and_the_one_call_is_one_of_them(tmp_path):
    cat = catalog(tmp_path)
    found = routes.find(cat, ["video"], ["sections"])
    steps = [r["steps"] for r in found]
    assert steps[0] == ["reader"] and found[0]["one_shot"] and found[0]["cost_usd_per_item"] == 0.045
    assert ["timeline_builder", "namer"] in steps and any(set(s) == {"cutter", "words", "namer"} for s in steps)
    assert not any("wrong_type" in s for s in steps)  # it reads cuts as another type
    by_three = next(r for r in found if set(r["steps"]) == {"cutter", "words", "namer"})
    assert by_three["cost_usd_per_item"] == 0.007 and by_three["seconds_per_item"] == 4.4
    assert routes.find(cat, ["timeline"], ["video"]) == []


def test_a_pipeline_is_one_extractor_and_readers_follow_from_types(tmp_path):
    cat = catalog(tmp_path)
    p = cat["extractors"]["timeline_builder"]
    assert p["reads"] == {"video": "file"} and p["writes"] == {"cuts": "json", "words": "json"} and p["cost_usd_per_item"] == 0.003
    assert routes.readers(cat, "timeline") == ["hooker", "namer"]
    assert routes.readers(cat, "video") == ["cutter", "reader", "timeline_builder", "words"]
    with pytest.raises(routes.RouteError, match="no representation named"):
        routes.readers(cat, "nothing")
    with pytest.raises(routes.RouteError, match="contains itself"):
        catalog(tmp_path / "loop", pipelines={"a": ["b"], "b": ["a"]})


def test_a_shared_intermediate_is_counted_once(tmp_path):
    cat = catalog(tmp_path)
    cat["extractors"].pop("reader")  # leave only the routes through the timeline
    s = routes.shared(cat, ["video"], ["sections", "hooks"])
    assert s["shared_steps"] == ["cutter", "words"] and s["steps_run_once"] == ["cutter", "hooker", "namer", "words"]
    assert s["cost_usd_per_item_apart"] == 0.013 and s["cost_usd_per_item_shared"] == 0.01


def test_a_route_is_written_as_one_record_that_runs_its_steps(tmp_path):
    cat = catalog(tmp_path)
    made = routes.compose(cat, ["timeline_builder", "namer"], tmp_path / "out", "sections_by_timeline")
    assert made["steps"] == ["cutter", "words", "namer"] and made["reads"] == {"video": "file"}
    spec = importlib.util.spec_from_file_location("composed", made["record"] + "/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.run({"video": "a.mp4"})["spans"] == [{"start": 0.0, "end": 1.0, "label": "a"}, {"start": 0.0, "end": 2.0, "label": "b"}]
    with pytest.raises(routes.RouteError, match="name none"):
        routes.compose(cat, ["reader"], tmp_path / "out", "x")
