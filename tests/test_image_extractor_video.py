"""image_extractor over a video, and a picture as the query (the reverse-video-search template, run locally)."""
import base64
import io
import subprocess

import pytest
from PIL import Image

from minipeek import media
from minipeek.service import Service

M = """
namespaces: [{name: rv, feature_extractors: [{name: image_extractor, version: v1}]}]
buckets: [{name: videos, namespace: rv, schema: {properties: {video: {type: video, required: true}}}}]
collections:
- {name: frames, namespace: rv, source: {type: bucket, bucket: videos},
   feature_extractor: {name: image_extractor, version: v1, input_mappings: {image: video}}}
retrievers:
- name: find
  namespace: rv
  collections: [frames]
  input_schema: {image: {type: image, required: true}}
  stages:
  - stage_name: search
    stage_id: feature_search
    parameters:
      searches:
      - feature_uri: "mixpeek://image_extractor@v1/google_siglip_base_v1"
        query: {input_mode: content, value: "{{INPUT.image}}"}
      final_top_k: 60
"""


@pytest.fixture
def clip(tmp_path):
    """Six seconds: three of one test pattern, then three of another."""
    f = tmp_path / "two.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "smptebars=s=320x240:d=3", "-f", "lavfi", "-i",
                    "mandelbrot=s=320x240:r=25", "-filter_complex", "[1]trim=duration=3,loop=74:1:0,trim=duration=3[b];"
                    "[0][b]concat=n=2:v=1", "-r", "25", "-pix_fmt", "yuv420p", str(f)], check=True)
    return f


def test_a_video_is_its_distinct_frames_and_a_picture_finds_one(home, clip):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("rv")
    svc.create_objects(ns, "videos", [{"blobs": [{"property": "video", "type": "video", "data": str(clip)}]}])
    assert svc.create_batch(ns, "videos", {"auto_submit": True})["status"] == "COMPLETED"
    docs = ns.rows("collections", ns.find("collections", "frames")["collection_id"])
    assert len(docs) >= 2 and all(d["_vectors"] for d in docs)
    assert docs[0]["start_time"] == 0.0 and docs[0]["end_time"] == docs[1]["start_time"] == 3.0
    assert len({d["root_object_id"] for d in docs}) == 1
    frame = "data:image/jpeg;base64," + base64.b64encode(open(docs[0]["thumbnail_url"], "rb").read()).decode()
    got = svc.execute(ns, "find", {"inputs": {"image": frame}})
    assert (got.get("documents") or got.get("results"))[0]["document_id"] == docs[0]["document_id"]


def test_a_still_is_a_picture_with_or_without_pillow(tmp_path, monkeypatch):
    b = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(b, "JPEG")
    f = tmp_path / "a.jpg"
    f.write_bytes(b.getvalue())
    monkeypatch.setitem(__import__("sys").modules, "PIL", None)
    assert media.is_picture(f) and not media.is_video(f)
    with pytest.raises(ValueError, match="Pillow"):
        media._dhash(f.read_bytes())
