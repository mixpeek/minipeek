"""minipeek resolve: what is reachable from the keys you have, and a manifest planned from the keys you pick."""
from minipeek.resolve import BUILTINS, CLIP, Fn, Planner, llm_functions, to_manifest

HOOK = {"name": "hook_type", "reads": ["transcription", "ocr_text"], "prompt": "Said {transcription}, shown {ocr_text}",
        "output_schema": {"type": "object", "properties": {"hook_type": {"type": "string"}}}}
BEATS = {"name": "read_beats", "reads": ["video"], "prompt": "beats",
         "output_schema": {"type": "object", "properties": {"beats": {"type": "array", "items": {"type": "object", "properties": {
             "start": {"type": "number"}, "end": {"type": "number"}}}}}},
         "pieces": {"from": "beats", "level": "beat"}}
OFFER = {"name": "offer_terms", "reads": ["ocr_text", "transcription"], "prompt": "offer?",
         "output_schema": {"type": "object", "properties": {"has_offer": {"type": "boolean"}}}}


def fns(weights=None, extra=()):
    w = weights or {}
    out = []
    for b in BUILTINS:
        kind = "makes" if b.get("makes") else ("adds" if b.get("adds") else "index")
        out.append(Fn(b["name"], kind, b["reads"], b.get("writes", {}), b.get("makes") or b.get("index"), b["extractor"],
                      b.get("inputs", {}), b.get("params", {}), b.get("only_on"), b.get("vector"), b.get("query")))
    out += [
        Fn("good_scenes", "makes", ["video"], dict(CLIP), "scene", "good_scenes"),
        Fn("faces", "makes", ["video"], {"image": "image", "span": "spans"}, "face", "faces"),
        Fn("lines", "makes", ["video"], {"video": "video", "text": "text", "transcription": "text", "span": "spans"}, "line", "lines"),
    ]
    out += llm_functions({"llm_functions": [HOOK, BEATS, *extra]})
    for f in out:
        f.weight = w.get(f.name, {})
    return out


def planner(weights=None, start=("video",), extra=()):
    p = Planner(fns(weights, extra), start=start)
    p.expand()
    return p


def names(steps):
    return [c.fn.name for c in steps]


def test_the_better_splitter_carries_every_level_under_it():
    steps, _, unmet = planner({"mm_scenes": {"quality": 0.9}, "good_scenes": {"quality": 0.99}}).plan(["scene>face"])
    assert not unmet and names(steps) == ["good_scenes", "faces"]
    steps, _, _ = planner({"mm_scenes": {"quality": 0.99}, "good_scenes": {"quality": 0.9}}).plan(["scene>face"])
    assert names(steps) == ["mm_scenes", "faces"]


def test_equal_quality_takes_the_cheaper():
    w = {"mm_scenes": {"quality": 0.9, "seconds_per_min": 1}, "good_scenes": {"quality": 0.9, "seconds_per_min": 5}}
    assert names(planner(w).plan(["scene"])[0]) == ["mm_scenes"]


def test_a_function_with_two_inputs_gets_both():
    steps, _, unmet = planner().plan(["file.hook_type"])
    assert not unmet
    assert set(names(steps)) == {"transcribe", "ocr", "hook_type"} and names(steps)[-1] == "hook_type"


def test_a_key_already_held_is_not_made_again():
    steps, _, _ = planner(start=("video", "transcription")).plan(["file.hook_type"])
    assert names(steps) == ["ocr", "hook_type"]  # no transcription step
    steps, _, _ = planner().plan(["line.hook_type"])
    assert "transcribe" not in names(steps)  # a line is its own transcript


def test_two_inputs_both_missing_means_unreachable():
    p = Planner([f for f in fns() if f.name != "ocr"])
    p.expand()
    _, _, unmet = p.plan(["file.hook_type"])
    assert unmet and unmet[0][0] == "file.hook_type"


def test_a_new_llm_function_adds_keys_to_the_offer():
    before = {(o["level"], k) for o in planner().offer() for k in o["keys"]}
    after = {(o["level"], k) for o in planner(extra=[OFFER]).offer() for k in o["keys"]}
    new = after - before
    assert ("file", "has_offer") in new and ("scene", "has_offer") in new and all(k == "has_offer" for _, k in new)


def test_a_models_spans_become_a_level():
    steps, _, unmet = planner().plan(["beat>face"])
    assert not unmet and names(steps) == ["read_beats", "beat_clips", "faces"]


def test_two_target_sets_write_two_manifests():
    p = planner()
    a = to_manifest(*p.plan(["beat>line", "beat@clap", "beat>line@text"])[:2], namespace="a")
    b = to_manifest(*planner().plan(["scene>face@face", "scene@image"])[:2], namespace="b")
    n = lambda m: sorted(c["name"] for c in m["collections"])  # noqa: E731
    assert n(a) == ["beat", "beat__clap", "beat_line", "beat_line__text", "videos_read_beats"]
    assert "scene_face__face" in n(b) and "scene__image" in n(b) and "beat" not in n(b)


def test_an_added_key_step_keeps_what_its_source_holds():
    m = to_manifest(*planner().plan(["scene.hook_type"])[:2])
    hook = next(c for c in m["collections"] if c["name"] == "scene_hook_type")
    kept = {f["source_path"] for f in hook["feature_extractor"]["field_passthrough"]}
    assert {"transcription", "ocr_text", "video_segment_url", "start_time"} <= kept
    assert hook["feature_extractor"]["feature_extractor_name"] == "llm_function"


def test_an_index_is_a_collection_over_its_pieces_never_a_level():
    steps, indexes, _ = planner().plan(["beat@clap"])
    m = to_manifest(steps, indexes)
    clap = next(c for c in m["collections"] if c["name"] == "beat__clap")
    assert clap["source"] == {"type": "collection", "collection": "beat"}
    assert clap["feature_extractor"]["input_mappings"] == {"video": "video_segment_url"}


def test_an_index_needs_its_key_on_the_pieces():
    _, indexes, unmet = planner().plan(["face@clap", "face@face", "scene@face"])
    assert [i[1].name for i in indexes] == ["face_index"]
    assert {t for t, _ in unmet} == {"face@clap", "scene@face"}


def test_llm_function_fills_the_prompt_and_keeps_the_piece(monkeypatch):
    from minipeek import llm, plugins
    seen = {}

    def gen(prompt, **kw):
        seen["prompt"] = prompt
        return "", {"hook_type": "question"}

    monkeypatch.setattr(llm, "generate", gen)
    fn = plugins.resolve("llm_function", "v1")["fn"]
    out = fn({"transcription": "hi", "ocr_text": "50% off", "start_time": 1.0, "end_time": 2.0, "video_segment_url": "/c.mp4"},
             {"prompt": HOOK["prompt"], "reads": HOOK["reads"], "output_schema": HOOK["output_schema"]}, None)
    assert seen["prompt"] == "Said hi, shown 50% off"
    assert out == [{"hook_type": "question", "start_time": 1.0, "end_time": 2.0, "video_segment_url": "/c.mp4"}]
