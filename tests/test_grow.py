"""minipeek grow: a tree three levels deep comes out of the registry and the keys alone, every piece keeps its lineage
and its own clip, and a search over every level rolls up to any ancestor."""
import hashlib
import json
import shutil
import subprocess
import sys

import pytest
import yaml

from minipeek import cards

SHOTS = '''def run(item, params):
    a, b = float(item["start"] or 0), float(item["end"] if item["end"] is not None else 2.0)
    m = (a + b) / 2
    return [{"start": a, "end": m}, {"start": m, "end": b}]
'''
HALVES = '''def run(item, params):
    a, b = float(item["start"] or 0), float(item["end"] if item["end"] is not None else 2.0)
    return [{"start": a, "end": b, "label": "mark"}]
'''
WHOLE = '''def run(item, params):
    a, b = float(item["start"] or 0), float(item["end"] if item["end"] is not None else 2.0)
    return [{"start": a, "end": b}]
'''
COLOUR = '''def run(item, params):
    return [{"colour": "red" if float(item["start"] or 0) < 0.5 else "blue"}]
'''


def rec(id, reads, writes, pieces, best_at, source):
    return {"id": id, "identity": {"display_name": id}, "task": {"category": "temporal_segmentation", "best_at": best_at},
            "function": {"contract": {"reads": reads, "writes": writes, "pieces": pieces}, "requirements": [], "tools": [],
                         "params": {}, "source": source, "sha256": hashlib.sha256(source.encode()).hexdigest()}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    recs = [rec("halver", ["video"], {"span": "spans"}, True, "shot boundaries halves", SHOTS),
            rec("whole", ["video"], {"span": "spans"}, True, "the whole span as one piece", WHOLE),
            rec("marker", ["video"], {"label": "text", "span": "spans"}, True, "marks in a shot", HALVES),
            rec("painter", ["label"], {"colour": "text"}, False, "the colour of a mark", COLOUR)]
    (tmp_path / "models.json").write_text(json.dumps({"models": recs}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(tmp_path / "models.json"))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("minipeek.registry.find", lambda q, **k: {"source": "registry", "items": []})
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    videos = tmp_path / "videos"
    videos.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=64x64:rate=10",
                    "-pix_fmt", "yuv420p", str(videos / "v1.mp4")], check=True)
    shutil.copy(videos / "v1.mp4", videos / "v2.mp4")  # two videos: a key of four items, so one item is not the margin
    one = {"shots": [[0, 1], [1, 2]],
           "mark_windows": [{"start": 0, "end": 1, "present": True}, {"start": 1, "end": 2, "present": True}],
           "colours": [{"start": 0, "end": 1, "label": "red"}, {"start": 1, "end": 2, "label": "blue"}]}
    truth = {"videos": {"v1": one, "v2": one}}
    (tmp_path / "truth.yaml").write_text(yaml.safe_dump(truth))
    goal = {"truth": {"file": "truth.yaml", "objects": "videos", "match": "asset_id"},
            "wants": {"shots": {"truth": "shots", "score": "cuts", "tolerance_s": 0.2, "words": "shot boundaries"},
                      "marks": {"truth": "mark_windows", "score": "presence", "field": "label", "words": "marks"},
                      "colours": {"truth": "colours", "score": "label", "field": "colour", "words": "colour of a mark"}}}
    (tmp_path / "goal.yaml").write_text(yaml.safe_dump(goal))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_grow_finds_a_three_level_chain_measures_each_level_and_logs_every_try(world):
    from minipeek.grow import grow
    from minipeek.service import Service

    r = grow(str(world / "goal.yaml"), str(world / "videos"), "t", log=lambda m: None)
    assert r["kept"]["shots"]["chain"] == "halver" and r["kept"]["shots"]["score"]["quality"] == 1.0
    assert r["kept"]["colours"]["chain"] == "halver > marker > painter"  # three levels, found, not specified
    assert r["kept"]["colours"]["score"]["quality"] == 1.0
    trail = [json.loads(x) for x in (world / "t.grow.jsonl").read_text().splitlines()]
    assert any(t.get("want") == "shots" and t.get("chain") == "marker" and t["kept"] is False for t in trail)  # tried, scored, dropped
    m = yaml.safe_load((world / "t.manifest.yaml").read_text())
    assert {e["source"]["catalog"] for e in m["extractors"]} == {"halver", "marker", "painter"}

    # the manifest alone re-creates every level in a fresh home, with lineage and own clips at every depth
    import os
    os.environ["MINIPEEK_HOME"] = str(world / "fresh")
    from minipeek import manifest as mf
    from minipeek.cli import _seeded, tree_lines

    svc = Service()
    mf.apply(svc, _seeded((world / "t.manifest.yaml").read_text(), str(world / "videos")), params={"namespace": "t"})
    ns = svc.ns("t")
    rows = {c["collection_name"]: ns.rows("collections", c["collection_id"]) for c in ns.list("collections")}
    deep = rows["halver_marker"]
    assert len(rows["halver"]) == 4 and len(deep) == 4
    shot_ids = {d["document_id"] for d in rows["halver"]}
    for d in deep:
        assert d["depth"] == 2 and d["ancestors"]["halver"] in shot_ids and d["root_object_id"]
        assert d["video_segment_url"] and d["start_time"] in (0.0, 1.0)
    painted = next(v for k, v in rows.items() if k.endswith("painter"))
    assert sorted(d["colour"] for d in painted) == ["blue", "blue", "red", "red"]
    assert all(d["ancestors"].get("halver_marker") for d in painted)
    lines = tree_lines(ns)
    assert any("halver_marker" in x and "4 documents" in x for x in lines)


def test_rollup_keeps_one_result_per_ancestor():
    from minipeek.service import Service

    out = {"documents": [{"document_id": "a", "root_object_id": "r1", "ancestors": {"shot": "s1"}},
                         {"document_id": "b", "root_object_id": "r1", "ancestors": {"shot": "s2"}},
                         {"document_id": "c", "root_object_id": "r2", "ancestors": {"shot": "s3"}},
                         {"document_id": "s4", "root_object_id": "r2", "level": "shot"}]}
    by_root = Service._rollup(out, {"settings": {"rollup": "root"}})["documents"]
    assert [d["document_id"] for d in by_root] == ["a", "c"]
    by_shot = Service._rollup(out, {"settings": {"rollup": "shot"}})["documents"]
    assert [d["rollup"]["id"] for d in by_shot] == ["s1", "s2", "s3", "s4"]


def test_an_asked_split_carries_its_values_to_its_pieces():
    """A want scored on pieces with a field (cuts with role) can be met by an LLM question: its split level holds the field."""
    from minipeek.resolve import ask_function, llm_functions

    fns = llm_functions({"llm_functions": [ask_function("sections", {"question": "Where are the sections?",
                                                                     "field": "role", "list": ["Hook", "CTA"]}, "m")]})
    split = next(f for f in fns if f.kind == "makes")
    assert split.name == "sections_clips" and split.writes["role"] == "text" and split.writes["span"] == "spans"


def test_a_want_within_another_is_met_by_nested_pieces_and_reported_with_its_depth(world):
    """marks alone are met flat (marker on the whole file scores 1.0); within: shots they must come from shot pieces.
    A want with no key is unmeasured and chosen by how the wants within it score."""
    from minipeek.grow import grow

    goal = yaml.safe_load((world / "goal.yaml").read_text())
    goal["wants"] = {
        "shots": goal["wants"]["shots"],
        "marks": {**goal["wants"]["marks"], "within": "shots"},
        "parts": {"holds": ["span"], "words": "the whole span as one piece"},
        "colours": {**goal["wants"]["colours"], "within": "parts"},
    }
    (world / "nested.yaml").write_text(yaml.safe_dump(goal))
    r = grow(str(world / "nested.yaml"), str(world / "videos"), "n", log=lambda m: None)
    rep = r["report"]
    assert rep["marks"]["chain"] == "halver > marker" and rep["marks"]["depth"] == 2 and rep["marks"]["within"] == "shots"
    assert rep["marks"]["met"] and rep["marks"]["score"]["quality"] == 1.0
    meta = yaml.safe_load((world / "n.manifest.yaml").read_text())["metadata"]["wants"]
    assert meta["marks"] == {"collection": "halver_marker", "depth": 2, "within": "shots", "met": True, "score": 1.0}
    assert rep["parts"]["measured"] is False and rep["parts"]["met"]
    run = json.loads((world / "n.run.json").read_text())
    assert run["videos"] == 2 and run["max_depth"] is None and run["report"]["marks"]["met"]
    assert rep["colours"]["within"] == "parts" and rep["colours"]["chain"].startswith(rep["parts"]["chain"])
    assert rep["colours"]["depth"] >= rep["parts"]["depth"] + 1


GATE = '''def run(item, params):
    a, b = float(item["start"] or 0), float(item["end"] if item["end"] is not None else 2.0)
    return [{"start": a, "end": b, "label": "mark"}] if float(params.get("gain", 0)) > 0.5 else []
'''
NEEDY = '''def run(item, params):
    if not params.get("labels"):
        raise ValueError("params.labels is required: what to look for")
    return []
'''


def test_category_required_params_where_and_tune(world):
    """Only functions of the want's category make its pieces; a function needing a parameter the want does not give is
    not tried; where reads only the parent's matching pieces (source_filters in the manifest); tune finds a value."""
    from minipeek.grow import grow

    reg = json.loads((world / "models.json").read_text())
    reg["models"] += [rec("gate", ["video"], {"label": "text", "span": "spans"}, True, "marks gated", GATE),
                      rec("needy", ["video"], {"label": "text", "span": "spans"}, True, "marks needy", NEEDY)]
    reg["models"][-2]["task"]["category"] = "detection"
    reg["models"][-1]["task"]["category"] = "detection"
    (world / "models.json").write_text(json.dumps(reg))
    goal = yaml.safe_load((world / "goal.yaml").read_text())
    goal["wants"] = {
        "shots": goal["wants"]["shots"],
        "marks": {**goal["wants"]["marks"], "category": "detection", "tune": {"gain": [1.0]}},
        "first_marks": {**goal["wants"]["marks"], "within": "shots", "where": {"span_index": 0}},
        "gated": {**goal["wants"]["marks"], "category": "detection", "target": 0.9},  # gate is off by default
    }
    (world / "g2.yaml").write_text(yaml.safe_dump(goal))
    r = grow(str(world / "g2.yaml"), str(world / "videos"), "g", log=lambda m: None)
    rep = r["report"]
    assert rep["marks"]["chain"].startswith("gate") and "gain=1.0" in rep["marks"]["chain"]  # marker is not detection
    assert rep["marks"]["score"]["quality"] == 1.0
    tries = [json.loads(x) for x in (world / "g.grow.jsonl").read_text().splitlines()]
    chains = [t.get("chain", "") for t in tries if t.get("want") == "marks"]
    assert chains and not any("needy" in c for c in chains)  # needs labels the want does not give: never run
    assert not any(c.split(" (")[0].split(" > ")[-1] == "marker" for c in chains)  # marker is not a detector
    every = [t.get("chain", "") for t in tries if t.get("chain")]
    assert not any("gate > " in c for c in every)  # nothing is made inside a detection: it cannot hold pieces
    assert rep["first_marks"]["score"]["recall"] == 0.5  # only the first shot's marks
    assert not rep["gated"]["met"] and "a detection function" in rep["gated"]["unreachable"]["missing"]
    assert "gate" in rep["gated"]["unreachable"]["tried"]
    m = yaml.safe_load((world / "g.manifest.yaml").read_text())
    scoped = [c for c in m["collections"] if c["source"].get("source_filters")]
    assert scoped and scoped[0]["source"]["source_filters"]["AND"][0] == {"field": "span_index", "operator": "eq", "value": 0}
