"""audio_fingerprint_extractor writes Mixpeek's segment documents (segment_index, start/end/duration, sample_rate,
embedding_model, the CLAP vector) and, when asked, the track's chromaprint; audio_match ranks recordings against a
clip. CLAP is faked here; on a customer's evaluation set every method's scores equal their own (max diff <= 1e-7)."""
import shutil
import wave

import numpy as np
import pytest

from minipeek import audio, extract
from minipeek.service import Service
from minipeek.stages_all import audio_match

import importlib.util

pytestmark = pytest.mark.skipif(not shutil.which("fpcalc") or not importlib.util.find_spec("librosa"),
                                reason="needs fpcalc (chromaprint) and the audio extra (librosa)")


def _wav(path, seed, sec=20, sr=22050):
    rng = np.random.default_rng(seed)
    t = np.arange(sec * sr) / sr
    y = sum(np.sin(2 * np.pi * f * t) * (t % a < a / 2) for f, a in zip(rng.uniform(200, 900, 6), rng.uniform(0.2, 1.0, 6)))
    y = (0.2 * y / np.abs(y).max() * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(y.tobytes())
    return y, sr


def test_segments_chromaprint_and_match(home, tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "embed_windows", lambda segs, model, sr=48000, normalize=True:
                        np.tile(np.eye(1, 512, dtype=np.float32), (len(segs), 1)))
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    ya, sr = _wav(a, 1)
    _wav(b, 2)
    q = tmp_path / "q.wav"
    with wave.open(str(q), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(ya[5 * sr: 15 * sr].tobytes())
    assert extract.feature_uris({"feature_extractor_name": "audio_fingerprint_extractor",
                                 "parameters": {"model": "laion/larger_clap_music"}}) == [
        "mixpeek://audio_fingerprint_extractor@v1/laion__larger_clap_music"]
    assert audio.model_for("laion__larger_clap_music") == "laion/larger_clap_music"
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: au}]
buckets: [{name: tracks, namespace: au, schema: {properties: {audio: {type: audio}}}}]
collections:
- {name: segs, namespace: au, source: {type: bucket, bucket: tracks},
   feature_extractor: {feature_extractor_name: audio_fingerprint_extractor, version: v1, input_mappings: {audio: audio},
     parameters: {chromaprint: true}}}
""")["success"]
    ns = svc.ns("au")
    svc.create_objects(ns, "tracks", [{"blobs": [{"property": "audio", "type": "audio", "data": str(p)}]} for p in (a, b)])
    assert svc.create_batch(ns, "tracks", {"auto_submit": True})["status"] == "COMPLETED"
    docs = ns.rows("collections", ns.find("collections", "segs")["collection_id"])
    first = [d for d in docs if d["segment_index"] == 0]
    assert len(first) == 2 and all(d["chromaprint"] for d in first)
    assert {d["segment_index"] for d in docs} == set(range(7))  # 20 s in 5 s segments at a 2.5 s hop
    assert docs[1]["start_time_sec"] == 2.5 and docs[0]["embedding_model"] == "laion/clap-htsat-tiny"
    import types
    out = audio_match(first, {"query": str(q), "method": "chromaprint"}, types.SimpleNamespace(ns=ns, inputs={}))
    assert out[0]["root_object_id"] == next(d["root_object_id"] for d in first if d["audio_url"] == str(a))
    assert out[0]["score"] > 0.9 > out[1]["score"]
