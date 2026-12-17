"""split_windows_field: a collection that reads a collection cuts each document's own list of spans (a model's beats,
a transcript's segments) into pieces, each with its own clip and sound, the element's fields and lineage to the
document the list came from."""
import subprocess

import pytest

from minipeek import media
from minipeek.service import Service

M = """
namespaces: [{name: sp, feature_extractors: [{name: multimodal_extractor, version: v1}]}]
buckets: [{name: videos, namespace: sp, schema: {properties: {video: {type: video, required: true}}}}]
collections:
- {name: readings, namespace: sp, source: {type: bucket, bucket: videos},
   feature_extractor: {feature_extractor_name: multimodal_extractor, version: v1, input_mappings: {video: video},
                       field_passthrough: [{source_path: beats}],
                       parameters: {split_method: whole, run_multimodal_embedding: false}}}
- {name: beat, namespace: sp, source: {type: collection, collection: readings},
   feature_extractor: {feature_extractor_name: multimodal_extractor, version: v1, input_mappings: {video: video_segment_url},
                       parameters: {split_method: windows, split_windows_field: beats, run_multimodal_embedding: false}}}
"""


@pytest.fixture
def clip(tmp_path):
    f = tmp_path / "six.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=6", "-f", "lavfi", "-i", "sine=d=6",
                    "-r", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(f)], check=True)
    return f


def test_each_span_becomes_a_piece_with_its_own_clip(home, clip):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("sp")
    beats = [{"start": 0, "end": 2.5, "function": "Hook"}, {"start": 2.5, "end": 5.8, "function": "Offer"},
             {"start": 5.8, "end": 6.0, "function": "too short"}]
    svc.create_objects(ns, "videos", [{"blobs": [{"property": "video", "type": "video", "data": str(clip)}], "beats": beats}])
    assert svc.create_batch(ns, "videos", {"auto_submit": True})["status"] == "COMPLETED"
    reading = ns.rows("collections", ns.find("collections", "readings")["collection_id"])[0]
    pieces = sorted(ns.rows("collections", ns.find("collections", "beat")["collection_id"]), key=lambda d: d["start_time"])
    assert [(p["start_time"], p["end_time"], p["function"]) for p in pieces] == [(0.0, 2.5, "Hook"), (2.5, 5.8, "Offer")]
    for p in pieces:
        assert p["source_document_id"] == reading["document_id"]
        assert p["video_segment_url"] != reading["video_segment_url"]
        info = media.probe(p["video_segment_url"])
        assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"}  # the piece keeps its sound
        assert abs(float(info["format"]["duration"]) - (p["end_time"] - p["start_time"])) < 0.2
