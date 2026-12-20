"""minipeek.cards: functions come from the registry, with nothing built in."""
import hashlib
import json
import sys

import pytest
import yaml

from minipeek import cards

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


def test_the_cache_keeps_apart_two_calls_that_differ_in_any_input(registry, monkeypatch, tmp_path):
    """Two stems of one file over the same span are two calls: the second must not be answered with the first's result."""
    src = "def run(item, params):\n    return [{'heard': item['audio']}]\n"
    rec = record("hear-e", ["audio"], {"heard": "text"}, False, "listening", source=src)
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    span = {"path": "v.mp4", "start": 0.0, "end": 7.0}
    assert cards.call("hear-e", {**span, "audio": "voice.wav"}, {}, rec) == [{"heard": "voice.wav"}]
    assert cards.call("hear-e", {**span, "audio": "music.wav"}, {}, rec) == [{"heard": "music.wav"}]


def test_a_record_that_reads_video_or_audio_gets_a_rows_stem_as_its_path(registry, monkeypatch, tmp_path):
    """Mixpeek gives a record its media as item["path"] only, so a separated source's stem goes there."""
    from minipeek import plugins

    src = "def run(item, params):\n    return [{'text': item['path'], 'start': 0.0, 'end': 1.0}]\n"
    rec = record("speak-f", ["video|audio"], {"text": "text", "span": "spans"}, True, "speech", source=src)
    (tmp_path / "models.json").write_text(json.dumps({"models": [rec]}))
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    video, stem = tmp_path / "v.dat", tmp_path / "vocals.wav"
    video.write_bytes(b"")
    stem.write_bytes(b"")
    cards.register_card("speak", "v1", "speak-f")
    docs = plugins.REGISTRY["speak@v1"]["fn"]({"source_video_url": str(video), "audio_url": str(stem),
                                               "start_time": 4.0, "end_time": 9.0}, {}, None)
    plugins.REGISTRY.pop("speak@v1")
    assert [d["text"] for d in docs] == [str(stem)]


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
    # the old spelling (source.catalog) is still read; what is written back names the record by its own name
    assert {"name": "shots", "version": "v1", "source": {"marketplace": "shots_a"}} in plugins.declared()
    plugins.REGISTRY.pop("shots@v1")
    assert manifest.declare_extractors([{"name": "shots", "version": "v1", "source": {"marketplace": "shots_a"}}]) == [("shots", "created", None)]
    assert plugins.REGISTRY["shots@v1"]["card"] == "shots-a"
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


# ---- a record's own image ----------------------------------------------------------------------------------------
IMG = "registry.example/plugin@sha256:" + "a" * 64


def test_image_runtime_picks_and_refuses(registry, tmp_path, monkeypatch):
    fn = cards.record("ocr-c")["function"]
    monkeypatch.delenv("MINIPEEK_FUNCTION_IMAGES", raising=False)
    assert cards.runtime_image("ocr-c", fn) is None  # no image named: this machine's tools
    m = tmp_path / "images.json"
    m.write_text(json.dumps({"ocr-c": "registry.example/plugin:latest"}))
    monkeypatch.setenv("MINIPEEK_FUNCTION_IMAGES", str(m))
    with pytest.raises(cards.CardError, match="not pinned by digest"):
        cards.runtime_image("ocr-c", fn)
    m.write_text(json.dumps({"ocr-c": IMG}))
    monkeypatch.setattr(cards, "_IMAGE_OK", {IMG: "docker is not installed"})
    assert cards.runtime_image("ocr-c", fn) is None  # auto: the image cannot run here, so this machine's tools
    monkeypatch.setenv("MINIPEEK_FUNCTION_RUNTIME", "image")
    with pytest.raises(cards.CardError, match="cannot run here"):
        cards.runtime_image("ocr-c", fn)
    monkeypatch.setenv("MINIPEEK_FUNCTION_RUNTIME", "host")
    assert cards.runtime_image("ocr-c", fn) is None
    monkeypatch.setenv("MINIPEEK_FUNCTION_RUNTIME", "auto")
    monkeypatch.setattr(cards, "_IMAGE_OK", {IMG: None})
    monkeypatch.setattr(cards, "_image_arch", lambda img: "amd64")
    monkeypatch.setattr(cards.platform, "machine", lambda: "arm64")
    assert cards.runtime_image("ocr-c", fn) == IMG
    assert any("under emulation" in s and "slower" in s for s in cards._SAID)  # it says so, and names the slowdown


def test_image_call_maps_paths_and_reads_the_answer(registry, tmp_path, monkeypatch):
    m = tmp_path / "images.json"
    m.write_text(json.dumps({"ocr-c": IMG}))
    monkeypatch.setenv("MINIPEEK_FUNCTION_IMAGES", str(m))
    monkeypatch.setattr(cards, "_IMAGE_OK", {IMG: None})
    monkeypatch.setattr(cards, "_image_arch", lambda img: None)
    video = tmp_path / "media" / "ad.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")
    seen = {}

    def fake_run(cmd, input=None, **kw):
        seen["cmd"], seen["req"] = cmd, json.loads(input)
        if cmd[0] == sys.executable:
            class H:
                returncode, stdout, stderr = 0, "[]", ""
            return H()
        out = json.dumps({"pieces": [{"text": "SALE", "thumbnail_url": "/out/f1.png", "src": "/in/0/ad.mp4"}]})

        class P:
            returncode, stdout, stderr = 0, "ready\n" + out + "\n", ""
        return P()

    monkeypatch.setattr(cards.subprocess, "run", fake_run)
    got = cards.call("ocr-c", {"path": str(video), "start": 0.0, "end": 2.0})
    cmd = " ".join(seen["cmd"])
    assert "--network none" in cmd and "--read-only" in cmd and f"{video.parent}:/in/0:ro" in cmd and IMG in cmd
    assert seen["req"]["item"]["path"] == "/in/0/ad.mp4" and seen["req"]["item"]["out_dir"] == "/out"
    assert got[0]["text"] == "SALE" and got[0]["src"] == str(video)
    assert got[0]["thumbnail_url"].endswith("/f1.png") and not got[0]["thumbnail_url"].startswith("/out")
    # the image's answer is never read back as this machine's: host mode runs again under its own key
    monkeypatch.setenv("MINIPEEK_FUNCTION_RUNTIME", "host")
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    seen.clear()
    cards.call("ocr-c", {"path": str(video), "start": 0.0, "end": 2.0})
    assert seen["cmd"][0] == sys.executable  # it ran again, on this machine's tools


def test_image_error_is_raised(registry, tmp_path, monkeypatch):
    m = tmp_path / "images.json"
    m.write_text(json.dumps({"ocr-c": IMG}))
    monkeypatch.setenv("MINIPEEK_FUNCTION_IMAGES", str(m))
    monkeypatch.setattr(cards, "_IMAGE_OK", {IMG: None})
    monkeypatch.setattr(cards, "_image_arch", lambda img: None)

    class P:
        returncode, stdout, stderr = 0, 'ready\n{"error": "Traceback: boom"}\n', ""
    monkeypatch.setattr(cards.subprocess, "run", lambda *a, **k: P())
    with pytest.raises(cards.CardError, match="failed in its image: Traceback: boom"):
        cards.call("ocr-c", {"path": None, "start": 0.0, "end": 1.0})


def test_host_path_fetches_and_checks_the_model_records_weights(tmp_path, monkeypatch):
    """The model records wired to a function's plugin give it their listed files, each checked by sha256, as params.weights_dir."""
    good, bad = b"onnx bytes", b"tampered"
    src = """import os
def run(item, params):
    p = os.path.join(params["weights_dir"], "face-detector", "det.onnx")
    flat = os.path.join(params["weights_dir"], "det.onnx")  # a one-model plugin may read its model's own folder
    return [{"bytes": open(p, "rb").read().decode(), "flat": open(flat, "rb").read().decode()}]
"""
    rec = record("faces-e", ["video"], {"box": "json"}, True, "faces", source=src)
    rec["function"]["requirements"] = []
    model = {"id": "face-detector", "refs": ["hf://someone/detector@" + "c" * 40],
             "run": {"files": {"det.onnx": hashlib.sha256(good).hexdigest()}},
             "mixpeek_wiring": {"extractors": [{"extractor": "faces_e@v1", "selected_by": "fixed"}]}}
    other = {"id": "unrelated", "refs": ["hf://someone/else@" + "d" * 40], "run": {"files": {"x.bin": "0" * 64}},
             "mixpeek_wiring": {"extractors": [{"extractor": "something_else@v1", "selected_by": "fixed"}]}}
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [rec, model, other]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(path))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MINIPEEK_FUNCTION_RUNTIME", "host")
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    served = {"body": good, "urls": []}

    class R:
        def __init__(self, body):
            self.body = body
        def read(self, n):
            b, self.body = self.body[:n], self.body[n:]
            return b
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        served["urls"].append(req.full_url)
        return R(served["body"])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    got = cards.call("faces-e", {"path": "x.mp4", "start": 0.0, "end": 1.0})
    assert got == [{"bytes": "onnx bytes", "flat": "onnx bytes"}]
    assert served["urls"] == ["https://huggingface.co/someone/detector/resolve/" + "c" * 40 + "/det.onnx"]
    # a file whose bytes do not match the record is refused, and nothing is kept
    served["body"] = bad
    (tmp_path / "home" / ".cache" / "functions" / "weights" / "face-detector" / "det.onnx").unlink()
    with pytest.raises(cards.CardError, match="sha256"):
        cards.call("faces-e", {"path": "y.mp4", "start": 0.0, "end": 1.0})
    assert not (tmp_path / "home" / ".cache" / "functions" / "weights" / "face-detector" / "det.onnx").exists()


def test_two_model_plugin_gets_the_layout_folder(tmp_path, monkeypatch):
    """With more than one model there is no single model folder: weights_dir is the /plugin/weights layout."""
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    a, b = b"aa", b"bb"
    mk = lambda mid, data: {"id": mid, "refs": ["hf://x/" + mid + "@" + "e" * 40],
                            "run": {"files": {"w.bin": hashlib.sha256(data).hexdigest()}},
                            "mixpeek_wiring": {"extractors": [{"extractor": "two_models@v1", "selected_by": "fixed"}]}}
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [mk("first", a), mk("second", b)]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(path))
    bodies = {"first": a, "second": b}

    class R:
        def __init__(self, body):
            self.body = body
        def read(self, n):
            x, self.body = self.body[:n], self.body[n:]
            return x
        def __enter__(self):
            return self
        def __exit__(self, *e):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: R(bodies[req.full_url.split("/")[4].split("@")[0]]))
    root = cards.weights("two-models")
    assert open(f"{root}/first/w.bin", "rb").read() == a and open(f"{root}/second/w.bin", "rb").read() == b
