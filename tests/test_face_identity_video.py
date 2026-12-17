"""face_identity_extractor on a video, as Mixpeek reads one: frames sampled at video_sampling_fps, every face found,
and the same face seen again deduplicated by its embedding (video_deduplication_threshold). One document per distinct
face, with its first timestamp, how often it was seen and a crop with a margin. A piece of another collection with no
clip of its own is read at its span of the source video. The detector is faked; the sampling and dedupe are real."""
import subprocess

import numpy as np
import pytest

from minipeek import faces, media
from minipeek.service import Service

M = """
namespaces: [{name: fv}]
buckets: [{name: vids, namespace: fv, schema: {properties: {video: {type: video}}}}]
collections:
- {name: people, namespace: fv, source: {type: bucket, bucket: vids},
   feature_extractor: {feature_extractor_name: face_identity_extractor, version: v1, input_mappings: {video: video},
     parameters: {video_sampling_fps: 1}}}
- {name: halves, namespace: fv, source: {type: bucket, bucket: vids},
   feature_extractor: {feature_extractor_name: multimodal_extractor, version: v1, input_mappings: {video: video},
     parameters: {split_method: time, time_split_interval: 2, run_multimodal_embedding: false}}}
- {name: half_people, namespace: fv, source: {type: collection, collection: halves},
   feature_extractor: {feature_extractor_name: face_identity_extractor, version: v1, input_mappings: {video: video_segment_url}}}
"""


@pytest.fixture
def clip(tmp_path):
    f = tmp_path / "four.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=4", "-r", "25", "-pix_fmt", "yuv420p", str(f)], check=True)
    return f


def test_distinct_faces_over_time(home, clip, monkeypatch):
    a, b = np.zeros(512, np.float32), np.zeros(512, np.float32)
    a[0], b[1] = 1, 1
    calls = {"n": 0}

    def fake(data, params=None):  # person a in every frame, person b from the third second on
        i = calls["n"]
        calls["n"] += 1
        box = lambda x, w: {"x1": x, "y1": 10, "x2": x + w, "y2": 10 + w, "width": w, "height": w}  # noqa: E731
        out = [{"bbox": box(10, 40 + i), "detection_score": 0.9, "landmarks": {}, "_vector": a}]
        if i % 4 >= 2:
            out.append({"bbox": box(150, 30), "detection_score": 0.9, "landmarks": {}, "_vector": b})
        return out

    monkeypatch.setattr(faces, "faces", fake)
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("fv")
    svc.create_objects(ns, "vids", [{"blobs": [{"property": "video", "type": "video", "data": str(clip)}]}])
    bt = svc.create_batch(ns, "vids", {"auto_submit": True})
    assert bt["status"] == "COMPLETED", bt.get("errors")
    people = sorted(ns.rows("collections", ns.find("collections", "people")["collection_id"]), key=lambda d: d["first_timestamp"])
    assert [(d["appearances"], d["first_timestamp"]) for d in people] == [(4, 0.5), (2, 2.5)]
    assert people[0]["bbox"]["width"] == 43  # the best (largest) view of a is kept
    assert all(media.probe(d["face_crop_url"]) is not None or d["face_crop_url"] for d in people)
    half = ns.rows("collections", ns.find("collections", "half_people")["collection_id"])
    assert sorted(round(d["first_timestamp"], 1) for d in half) == [0.5, 2.5, 2.5]  # read at each half's span
