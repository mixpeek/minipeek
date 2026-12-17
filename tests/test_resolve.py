"""minipeek resolve: a decomposition planned from target keys, chosen by measured weights, written as a manifest."""
from minipeek.resolve import BUILTINS, CLIP, Fn, Planner, to_manifest


def fns(weights=None):
    w = weights or {}
    out = [Fn(b["name"], "makes" if b.get("makes") else "index", b["reads"], b.get("writes", {}), b.get("makes") or b.get("index"),
              b["extractor"], b.get("inputs", {}), b.get("params", {}), b.get("only_on"), b.get("vector"), b.get("query")) for b in BUILTINS]
    out += [
        Fn("good_scenes", "makes", ["video"], dict(CLIP), "scene", "good_scenes"),
        Fn("faces", "makes", ["video"], {"image": "image", "span": "spans"}, "face", "faces"),
        Fn("lines", "makes", ["video"], {"video": "video", "text": "text", "span": "spans"}, "line", "lines"),
        Fn("read_beats", "adds", ["video"], {"beat_spans": "spans"}, None, "multimodal_extractor"),
        Fn("beat_clips", "makes", ["beat_spans", "video"], dict(CLIP), "beat", "span_clips"),
    ]
    for f in out:
        f.weight = w.get(f.name, {})
    return out


def plan(targets, weights=None):
    p = Planner(fns(weights))
    p.expand()
    return p.plan(targets)


def test_the_better_splitter_carries_every_level_under_it():
    steps, _, unmet = plan(["scene>face"], {"mm_scenes": {"quality": 0.9}, "good_scenes": {"quality": 0.99}})
    assert not unmet
    assert [c.fn.name for c in steps] == ["good_scenes", "faces"]
    steps, _, _ = plan(["scene>face"], {"mm_scenes": {"quality": 0.99}, "good_scenes": {"quality": 0.9}})
    assert [c.fn.name for c in steps] == ["mm_scenes", "faces"]


def test_equal_quality_takes_the_cheaper():
    steps, _, _ = plan(["scene"], {"mm_scenes": {"quality": 0.9, "seconds_per_min": 1}, "good_scenes": {"quality": 0.9, "seconds_per_min": 5}})
    assert [c.fn.name for c in steps] == ["mm_scenes"]


def test_an_extra_step_never_makes_a_chain_better():
    # unweighted steps count 0.5; a chain through two model readings must not beat one through none
    steps, _, _ = plan(["line"], {"lines": {"quality": 1.0}})
    assert [c.fn.name for c in steps] == ["lines"]


def test_two_target_sets_write_two_manifests():
    a = to_manifest(*plan(["beat>line", "beat@clap", "beat>line@text"])[:2], namespace="a")
    b = to_manifest(*plan(["scene>face@face", "scene@image"])[:2], namespace="b")
    names = lambda m: sorted(c["name"] for c in m["collections"])  # noqa: E731
    assert names(a) == ["beat", "beat__clap", "beat_line", "beat_line__text", "videos_read_beats"]
    assert "scene_face__face" in names(b) and "scene__image" in names(b) and "beat" not in names(b)


def test_an_index_is_a_collection_over_its_pieces_never_a_level():
    steps, indexes, _ = plan(["beat@clap"])
    assert [c.fn.name for c in steps] == ["read_beats", "beat_clips"]
    m = to_manifest(steps, indexes)
    clap = next(c for c in m["collections"] if c["name"] == "beat__clap")
    assert clap["source"] == {"type": "collection", "collection": "beat"}
    assert clap["feature_extractor"]["input_mappings"] == {"video": "video_segment_url"}
    assert m["retrievers"][0]["collections"] == ["beat__clap"]


def test_an_index_needs_its_key_on_the_pieces():
    _, indexes, unmet = plan(["face@clap", "face@face", "scene@face"])
    assert [i[1].name for i in indexes] == ["face_index"]  # faces have no clip for CLAP; ArcFace indexes faces only
    assert {t for t, _ in unmet} == {"face@clap", "scene@face"}


def test_unreachable_target_is_reported():
    _, _, unmet = plan(["sound"])
    assert unmet and unmet[0][0] == "sound"
