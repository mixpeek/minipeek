"""embedding_frames: a video segment's vector is the mean of frames across it, not its middle frame alone."""
import subprocess

import numpy as np

from minipeek import embed
from minipeek.service import Service

M = """
namespaces: [{name: ef, feature_extractors: [{name: multimodal_extractor, version: v1}]}]
buckets: [{name: v, namespace: ef, schema: {properties: {video: {type: video}}}}]
collections:
- {name: mid, namespace: ef, source: {type: bucket, bucket: v},
   feature_extractor: {feature_extractor_name: multimodal_extractor, version: v1, input_mappings: {video: video},
     parameters: {split_method: whole}}}
- {name: pooled, namespace: ef, source: {type: bucket, bucket: v},
   feature_extractor: {feature_extractor_name: multimodal_extractor, version: v1, input_mappings: {video: video},
     parameters: {split_method: whole, embedding_frames: 4}}}
"""


def test_pooled_vector_differs_from_the_middle_frame_and_is_unit(home, tmp_path, monkeypatch):
    f = tmp_path / "two.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "smptebars=s=128x128:d=2", "-f", "lavfi", "-i", "mandelbrot=s=128x128:r=25",
                    "-filter_complex", "[1]trim=duration=2[b];[0][b]concat=n=2:v=1", "-r", "25", "-pix_fmt", "yuv420p", str(f)], check=True)
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ef")
    svc.create_objects(ns, "v", [{"blobs": [{"property": "video", "type": "video", "data": str(f)}]}])
    assert svc.create_batch(ns, "v", {"auto_submit": True})["status"] == "COMPLETED"
    vec = lambda c: np.asarray(next(iter(ns.rows("collections", ns.find("collections", c)["collection_id"])[0]["_vectors"].values())))  # noqa: E731
    a, b = vec("mid"), vec("pooled")
    assert abs(np.linalg.norm(b) - 1.0) < 1e-4
    assert float(a @ b) < 0.999  # frames across both halves, not the middle frame
