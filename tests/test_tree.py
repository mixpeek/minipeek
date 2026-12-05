"""Decompositions as trees: text split into passages, rows that point at several files, tiers under tiers."""

import json
import shutil
import subprocess

import pytest

from minipeek import explore as ex
from minipeek.extract import split_text


def test_split_text_counts_in_the_strategys_own_unit():
    t = "One. Two! Three? Four. Five."
    assert split_text(t, {"split_by": "sentences", "chunk_size": 2}) == ["One. Two!", "Three? Four.", "Five."]
    assert split_text(t, {"split_by": "sentence", "chunk_size": 2, "chunk_overlap": 1})[:2] == ["One. Two!", "Two! Three?"]
    assert split_text("a\n\nb\n\nc", {"split_by": "paragraphs", "chunk_size": 1}) == ["a", "b", "c"]
    assert split_text("p1\fp2", {"split_by": "pages", "chunk_size": 1}) == ["p1", "p2"]
    assert split_text(t, {}) == [t]


def test_a_row_with_several_files_is_one_source(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"y")
    (tmp_path / "rows.jsonl").write_text(json.dumps({"id": "sofa", "title": "a red sofa", "images": ["a.jpg", "b.jpg"]}) + "\n")
    objs = ex.read_samples(str(tmp_path))
    assert {o["source"] for o in objs["images"]} == {"sofa"}
    assert len({o["key"] for o in objs["images"]}) == 2  # two objects, one answer
    assert objs["texts"][0]["source"] == "sofa"


def test_layers_form_a_tree_and_every_tier_passes_the_source_down():
    objs = {"videos": [{"source": "v.mp4", "file": "v.mp4"}], "texts": [{"source": "t", "text": "x " * 200}]}
    cfg = {**ex.baseline_config(objs), "video": ("scenes",), "frames": True, "ocr": True, "text_split": "paragraphs"}
    layers = ex.layers_for(cfg, objs)
    by = {l["name"]: l for l in layers}
    assert by["video_scenes_frames"]["parent"] == "video_scenes"
    assert by["video_scenes_frames_ocr"]["parent"] == "video_scenes_frames"
    assert by["text_e5_paragraphs"]["fe"]["parameters"]["split_by"] == "paragraphs"
    assert ex._depth(layers) == 3
    assert "videos > video_scenes > video_scenes_frames > video_scenes_frames_ocr" in ex.tree_text(layers)
    for l in layers:
        assert {"source_path": "source"} in l["fe"]["field_passthrough"]
    m = ex.manifest("t", {**objs, "videos": [{"source": "v.mp4", "key": "v.mp4", "title": "v", "file": "v.mp4"}],
                          "texts": [{"source": "t", "key": "t", "title": "t", "text": "x"}]},
                    {"layers": layers, "fusion": "rrf"}, 5, "goal")
    assert "type: collection" in m and "collection: video_scenes_frames" in m


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_explore_builds_a_tier_under_one_built_earlier(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i, cs in enumerate((("red", "blue"), ("green", "white"), ("yellow", "black"))):
        args = []
        for c in cs:
            args += ["-f", "lavfi", "-i", f"color=c={c}:s=64x48:d=2:r=5"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-pix_fmt", "yuv420p",
                        str(s / f"c{i}.mp4")], check=True)
    svc = Service(Store(str(tmp_path / "home")))
    rec = ex.explore(svc, "find clips by colour", str(s), [{"query": "red", "expect": ["c0.mp4"]}, {"query": "green", "expect": ["c1.mp4"]}],
                     max_rounds=2)
    framed = [v for v in rec["variants"] if v["config"].get("frames")]
    assert framed and all("error" not in v for v in framed), [v.get("error") for v in framed]
    assert all(sum(v["documents"].values()) > 0 for v in framed)
    assert framed[0]["depth"] == 2


def test_a_spent_time_budget_keeps_the_best_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i, t in enumerate(("red apples in a bowl", "a blue car on a road", "green trees by a lake")):
        (s / f"n{i}.txt").write_text(t)
    rec = ex.explore(Service(Store(str(tmp_path / "home"))), "find notes", str(s),
                     [{"query": "apples", "expect": ["n0.txt"]}], criteria={"max_minutes": 0.0})
    assert rec["status"] == "done" and "budget" in rec["stopped"]
    assert [v["id"] for v in rec["variants"]] == ["baseline"]


def test_a_path_one_character_off_is_used_and_reported(tmp_path):
    d = tmp_path / "trial_ex_abc"
    d.mkdir()
    (d / "q.json").write_text("[]")
    assert ex.resolve_path(str(tmp_path / "trial-ex_abc" / "q.json")) == d / "q.json"
    assert "used" in ex.TYPO_FIXES.pop()
    import pytest as _pt
    with _pt.raises(FileNotFoundError):
        ex.resolve_path(str(tmp_path / "nothing-like-it" / "q.json"))
