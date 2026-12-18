"""minipeek.cards and resolve's spec: functions come from the registry, with nothing built in."""
import hashlib
import json
import sys

import pytest
import yaml

from minipeek import cards
from minipeek.resolve import Planner, spec_functions, to_manifest

SHOTS = '''def run(item, params):
    a, b = item["start"] or 0.0, item["end"] or 9.0
    step = float(params.get("every", 3))
    out, t = [], a
    while t < b:
        out.append({"start": t, "end": min(t + step, b)})
        t += step
    return out
'''


def record(id, reads, writes, pieces, best_at, source=SHOTS, params=None):
    return {"id": id, "identity": {"display_name": id}, "task": {"category": "temporal_segmentation", "best_at": best_at},
            "function": {"contract": {"reads": reads, "writes": writes, "pieces": pieces}, "requirements": ["x==1"],
                         "tools": [], "params": params or {}, "source": source,
                         "sha256": hashlib.sha256(source.encode()).hexdigest()}}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    recs = [record("shots-a", ["video"], {"span": "spans"}, True, "shot boundaries in edited video"),
            record("lines-b", ["video|audio"], {"text": "text", "span": "spans"}, True, "speech transcription lines"),
            record("ocr-c", ["video"], {"text": "text", "span": "spans"}, True, "on-screen text OCR"),
            record("tempo-d", ["audio"], {"tempo_bpm": "number"}, False, "tempo beat tracking"),
            {"id": "an-embedder", "task": {"category": "embedding"}}]
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": recs}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(path))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("minipeek.registry.find", lambda q, **k: {"source": "registry", "items": []})
    return recs


def test_discover_matches_the_contract_and_ranks_by_the_levels_words(registry):
    assert [r["id"] for r in cards.discover("video", ["spans"], True)] == ["shots-a"]
    assert [r["id"] for r in cards.discover("video", ["text", "spans"], True, "speech transcription")] == ["lines-b", "ocr-c"]
    assert [r["id"] for r in cards.discover("video", ["text", "spans"], True, "on-screen text OCR")] == ["ocr-c", "lines-b"]
    assert [r["id"] for r in cards.discover("audio", "number", False)] == ["tempo-d"]
    assert cards.discover("image", ["boxes"], True) == []


def test_a_level_nothing_in_the_registry_fits_is_unmet_with_no_fallback(registry):
    fns, targets = spec_functions({"levels": {"mask": {"need": {"reads": "image", "writes": ["boxes"], "pieces": True}}}})
    assert fns == []
    P = Planner(fns)
    P.expand()
    assert [t for t, _ in P.plan(targets)[2]] == ["mask"]


def test_the_manifest_names_each_function_by_its_registry_record(registry):
    spec = {"levels": {"scene": {"need": {"reads": "video", "writes": ["spans"], "pieces": True}},
                       "line": {"need": {"reads": "video", "writes": ["text", "spans"], "pieces": True}, "words": "speech"}}}
    fns, targets = spec_functions(spec)
    P = Planner(fns)
    P.expand()
    steps, indexes, unmet = P.plan(targets)
    m = to_manifest(steps, indexes, "t")
    assert not unmet
    assert {(e["name"], e["source"]["catalog"]) for e in m["extractors"]} == {("scene_shots_a", "shots-a"), ("line_lines_b", "lines-b")}
    assert {c["feature_extractor"]["feature_extractor_name"] for c in m["collections"]} == {"scene_shots_a", "line_lines_b"}


def test_a_question_needs_an_llm_named_in_the_spec(registry):
    with pytest.raises(ValueError, match="names no llm"):
        spec_functions({"levels": {"beat": {"ask": {"question": "Split it into beats."}}}})


def test_the_runner_refuses_code_that_does_not_match_its_hash(registry, tmp_path):
    bad = dict(registry[0])
    bad["function"] = {**bad["function"], "source": SHOTS + "\nimport os\n"}
    (tmp_path / "models.json").write_text(json.dumps({"models": [bad]}))
    with pytest.raises(cards.CardError, match="sha256"):
        cards.record("shots-a")


def test_the_runner_runs_the_records_code_with_its_parameters_and_caches_it(registry, monkeypatch):
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    got = cards.call("shots-a", {"path": "v.mp4", "start": 0.0, "end": 7.0}, {"every": 3})
    assert got == [{"start": 0.0, "end": 3.0}, {"start": 3.0, "end": 6.0}, {"start": 6.0, "end": 7.0}]
    monkeypatch.setattr(cards.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran twice")))
    assert cards.call("shots-a", {"path": "v.mp4", "start": 0.0, "end": 7.0}, {"every": 3}) == got


def test_a_manifest_declares_a_registry_function_under_extractors(registry, monkeypatch, tmp_path):
    from minipeek import manifest, plugins

    video = tmp_path / "v.dat"  # not a video, so no clip is cut
    video.write_bytes(b"")
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    out = manifest.declare_extractors([{"name": "shots", "version": "v1", "source": {"catalog": "shots-a"}},
                                       {"name": "nope", "version": "v1", "source": {"catalog": "an-embedder"}}])
    assert out[0] == ("shots", "created", None) and out[1][1] == "failed"
    spec = plugins.REGISTRY["shots@v1"]
    assert spec["card"] == "shots-a" and spec["pieces"] == "shots"
    docs = spec["fn"]({"source_video_url": str(video), "start_time": 2.0, "end_time": 5.0}, {"every": 2}, None)
    assert [(d["start_time"], d["end_time"]) for d in docs] == [(2.0, 4.0), (4.0, 5.0)]
    assert {"name": "shots", "version": "v1", "source": {"catalog": "shots-a"}} in plugins.declared()
    yaml.safe_dump(plugins.declared())


def test_apply_seeds_a_manifest_from_a_folder_by_its_buckets_blob_type(tmp_path):
    from minipeek.cli import _seeded

    (tmp_path / "a.mp4").write_bytes(b"")
    (tmp_path / "b.MOV").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not a video")
    m = yaml.safe_dump({"buckets": [{"name": "videos", "schema": {"properties": {"clip": {"type": "video"}, "asset_id": {"type": "string"}}}}]})
    seed = yaml.safe_load(_seeded(m, str(tmp_path)))["seed"][0]
    assert seed["bucket"] == "videos"
    assert sorted(o["asset_id"] for o in seed["objects"]) == ["a", "b"]
    assert all(set(o["blobs"]) == {"clip"} for o in seed["objects"])
    with pytest.raises(SystemExit, match="no file"):
        _seeded(yaml.safe_dump({"buckets": [{"name": "imgs", "schema": {"properties": {"img": {"type": "image"}}}}]}), str(tmp_path))


def test_a_function_with_no_requirements_gets_a_plain_environment(tmp_path, monkeypatch):
    from minipeek import cards

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    py = cards.environment({"requirements": [], "tools": []})
    from pathlib import Path

    assert Path(py).exists()


def test_discover_ranks_a_function_record_the_listing_found_as_a_variant_and_matches_word_stems(registry, monkeypatch):
    hit = {"kind": "model", "subject_id": "lines-fast", "variants": "lines-b"}  # a sibling with no function block
    monkeypatch.setattr("minipeek.registry.find", lambda q, **k: {"source": "registry", "items": [hit]})
    assert [r["id"] for r in cards.discover("video", ["text", "spans"], True, "overlays")][0] == "lines-b"
    monkeypatch.setattr("minipeek.registry.find", lambda q, **k: {"source": "registry", "items": []})
    assert [r["id"] for r in cards.discover("video", ["spans"], True, "boundary")][0] == "shots-a"  # boundary ~ boundaries


def test_a_piece_stays_inside_the_span_it_came_from(registry, monkeypatch, tmp_path):
    """A function that stamps a frame's centre past a short span gives a piece clamped to that span; an empty span is
    not read at all."""
    from minipeek import plugins

    calls = []
    monkeypatch.setattr(cards, "call", lambda cid, item, params, rec: calls.append(item) or [{"start": 9.5, "end": 10.5}])
    monkeypatch.setattr(cards, "clip", lambda *a: "c.mp4")
    monkeypatch.setattr(cards, "still", lambda *a: "s.jpg")
    spec = cards.register_card("shots_a", "v1", "shots-a")
    (tmp_path / "v.mp4").write_bytes(b"")
    row = {"source_video_url": str(tmp_path / "v.mp4"), "start_time": 9.0, "end_time": 9.3}
    (d,) = spec["fn"](row, {}, None)
    assert (d["start_time"], d["end_time"]) == (9.0, 9.3)
    assert spec["fn"]({**row, "end_time": 9.0}, {}, None) == [] and len(calls) == 1
    plugins.REGISTRY.pop("shots_a@v1", None)


def test_seeding_from_a_folder_keeps_the_manifests_own_seeds_first(tmp_path):
    """A taxonomy's label rows are a seed in the manifest; the folder's files come after them, so they are labelled."""
    from minipeek.cli import _seeded

    (tmp_path / "a.mp4").write_bytes(b"")
    m = yaml.safe_dump({"buckets": [{"name": "videos", "schema": {"properties": {"clip": {"type": "video"}}}},
                                    {"name": "tone-labels", "schema": {"properties": {"content": {"type": "text"}}}}],
                        "seed": [{"bucket": "tone-labels", "objects": [{"texts": {"content": "offer"}}]}]})
    seeds = yaml.safe_load(_seeded(m, str(tmp_path)))["seed"]
    assert [s["bucket"] for s in seeds] == ["tone-labels", "videos"]
