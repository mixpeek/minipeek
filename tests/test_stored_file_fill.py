"""A collection that only stores fields fills the file names it declares, and a row with nothing at its mapped
input fails by name with no document written.

Before: a bucket's `video` was declared as video_segment_url on the storing collection and never written on its
documents, so an audio index mapping video: video_segment_url wrote one empty document per row with a warning and
looked built. The sound model is faked here; the windows are cut from a tone ffmpeg makes."""
import importlib.util
import shutil
import subprocess

import numpy as np
import pytest

from minipeek import audio, declared, extract
from minipeek.service import Service

needs_audio = pytest.mark.skipif(not shutil.which("ffmpeg") or not importlib.util.find_spec("librosa"),
                                 reason="needs ffmpeg and the audio extra (librosa)")

MANIFEST = """version: '1.0'
namespaces: [{name: fill}]
buckets: [{name: clips, namespace: fill, schema: {properties: {video: {type: video}, title: {type: string}}}}]
collections:
- {name: stored, namespace: fill, source: {type: bucket, bucket: clips},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
- {name: sound, namespace: fill, source: {type: collection, collection: stored},
   feature_extractor: {feature_extractor_name: audio_fingerprint_extractor, version: v1,
     input_mappings: {video: video_segment_url}, parameters: {segment_duration_sec: 5, segment_hop_sec: 2.5}}}
"""


def _tone_video(path, sec=10):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=red:s=160x120:d={sec}:r=10",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={sec}", "-shortest", "-pix_fmt", "yuv420p",
                    str(path)], check=True)
    return path


def _rows(ns, name):
    return ns.rows("collections", ns.find("collections", name)["collection_id"])


def _fake_model(monkeypatch):
    monkeypatch.setattr(audio, "embed_windows", lambda segs, model, sr=48000, normalize=True:
                        np.tile(np.eye(1, 512, dtype=np.float32), (len(segs), 1)))


@needs_audio
def test_a_stored_video_is_filled_under_its_declared_name_and_the_audio_index_cuts_windows(home, tmp_path, monkeypatch):
    _fake_model(monkeypatch)
    clip = _tone_video(tmp_path / "tone.mp4")
    svc = Service()
    assert svc.apply_manifest(MANIFEST)["success"]
    ns = svc.ns("fill")
    svc.create_objects(ns, "clips", [{"blobs": [{"property": "video", "type": "video", "data": str(clip)}]}])
    batch = svc.create_batch(ns, "clips", {"auto_submit": True})
    assert batch["status"] == "COMPLETED", batch
    stored = _rows(ns, "stored")
    assert len(stored) == 1 and stored[0]["video"] == str(clip)
    assert stored[0]["video_segment_url"] == stored[0]["video"]
    sound = _rows(ns, "sound")
    assert [d["segment_index"] for d in sound] == [0, 1, 2]  # 10 s in 5 s windows at a 2.5 s hop
    assert all(d.get("_vectors") and d["audio_url"] == str(clip) for d in sound)
    assert not any((d.get("_internal") or {}).get("warnings") for d in sound)


def test_the_fill_keeps_a_value_already_there_and_writes_no_name_the_schema_does_not_declare(home):
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: fill}]
buckets:
- {name: one, namespace: fill, schema: {properties: {video: {type: video}, video_segment_url: {type: video}}}}
- {name: two, namespace: fill, schema: {properties: {a: {type: video}, b: {type: video}, cover: {type: image}}}}
collections:
- {name: kept, namespace: fill, source: {type: bucket, bucket: one},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
- {name: two_videos, namespace: fill, source: {type: bucket, bucket: two},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
""")["success"]
    ns = svc.ns("fill")
    svc.create_objects(ns, "one", [{"video": "whole.mp4", "video_segment_url": "own.mp4"}, {"video": "only.mp4"}])
    svc.create_objects(ns, "two", [{"a": "a.mp4", "b": "b.mp4", "cover": "c.jpg"}])
    svc.create_batch(ns, "one", {"auto_submit": True})
    svc.create_batch(ns, "two", {"auto_submit": True})
    kept = {d["video"]: d["video_segment_url"] for d in _rows(ns, "kept")}
    assert kept == {"whole.mp4": "own.mp4", "only.mp4": "only.mp4"}
    (two,) = _rows(ns, "two_videos")
    assert "video_segment_url" not in two  # two fields hold a video: the schema declares no one name for them
    assert two["thumbnail_url"] == "c.jpg"


@needs_audio
def test_a_declared_file_name_that_holds_nothing_fails_the_row_and_writes_no_document(home, tmp_path, monkeypatch):
    """Documents stored before the fill: the name is declared, the bucket requires the file, the field is empty."""
    _fake_model(monkeypatch)
    clip = _tone_video(tmp_path / "tone.mp4", sec=6)
    svc = Service()
    assert svc.apply_manifest(MANIFEST.replace("video: {type: video}", "video: {type: video, required: true}"))["success"]
    ns = svc.ns("fill")
    svc.create_objects(ns, "clips", [{"blobs": [{"property": "video", "type": "video", "data": str(clip)}]}])
    monkeypatch.setattr(declared, "stored_file_fill", lambda fe, source: {})
    batch = svc.create_batch(ns, "clips", {"auto_submit": True})
    (stored,) = _rows(ns, "stored")
    assert "video_segment_url" not in stored
    assert _rows(ns, "sound") == []
    seen = svc.batch_view(ns, svc._batch(ns, batch["batch_id"]))
    assert seen["status"] != "COMPLETED", seen
    for part in ("MappedInputMissing", "'sound'", "video → 'video_segment_url'", "collection 'stored'", stored["document_id"]):
        assert part in str(seen), (part, seen)


def _text_index(svc, body="{type: text, required: true}"):
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: fill}]
buckets: [{name: notes, namespace: fill, schema: {properties: {body: BODY, title: {type: string}}}}]
collections:
- {name: words, namespace: fill, source: {type: bucket, bucket: notes},
   feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: body}}}
""".replace("BODY", body))["success"]
    return svc.ns("fill")


def test_a_row_with_nothing_at_its_mapped_input_fails_by_name_and_writes_no_document(home):
    svc = Service()
    ns = _text_index(svc)
    made = svc.create_objects(ns, "notes", [{"body": "a red kettle"}, {"body": ""}])
    empty = next(o["object_id"] for o in made if not o.get("body"))
    batch = svc.create_batch(ns, "notes", {"auto_submit": True})
    docs = _rows(ns, "words")
    assert [d["text"] for d in docs] == ["a red kettle"] and docs[0].get("_vectors")
    (err,) = svc.batch_view(ns, svc._batch(ns, batch["batch_id"]))["failed_objects"]
    assert err["object_id"] == empty
    for part in ("MappedInputMissing", "'words'", "text → 'body'", "bucket 'notes'", empty):
        assert part in err["error"], err["error"]


def test_an_index_whose_every_row_has_no_input_is_an_error_with_no_documents(home):
    svc = Service()
    ns = _text_index(svc)
    svc.create_objects(ns, "notes", [{"body": ""}, {"body": ""}])
    batch = svc.create_batch(ns, "notes", {"auto_submit": True})
    assert _rows(ns, "words") == []
    assert batch["status"] != "COMPLETED", batch
    seen = str(svc.batch_view(ns, svc._batch(ns, batch["batch_id"])))
    assert "2 of 2 rows" in seen and "text → 'body'" in seen


def test_a_field_the_bucket_leaves_optional_may_be_absent_and_the_row_keeps_its_document(home):
    svc = Service()
    ns = _text_index(svc, body="{type: text}")
    svc.create_objects(ns, "notes", [{"body": "a red kettle"}, {"title": "no body"}])
    assert svc.create_batch(ns, "notes", {"auto_submit": True})["status"] == "COMPLETED"
    docs = _rows(ns, "words")
    assert sorted(str(d["text"]) for d in docs) == ["None", "a red kettle"]
    (blank,) = [d for d in docs if not d["text"]]
    assert blank["_internal"]["warnings"] == ["no text at the mapped input"] and not blank.get("_vectors")


def test_extract_run_refuses_the_row_itself(home):
    coll = {"collection_id": "col_x", "collection_name": "words", "source": {"type": "bucket", "bucket_ids": ["bkt_1"]},
            "feature_extractor": {"feature_extractor_name": "text_extractor", "version": "v1",
                                  "input_mappings": {"text": "body"}}}
    with pytest.raises(extract.MappedInputMissing, match="words.*text → 'body'.*obj_1"):
        extract.run(None, coll, [{"object_id": "obj_1", "title": "no body"}], False)
