"""face_identity_extractor writes Mixpeek's documents: one per face, with face_index, bbox {x1, y1, x2, y2, width,
height}, detection_score, landmarks and the ArcFace vector at mixpeek://face_identity_extractor@v1/insightface__arcface.
The detector is faked here; real images were checked against insightface directly (identical vectors)."""
import base64
import io

import numpy as np
from PIL import Image

from minipeek import extract, faces
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: fc}]
buckets: [{name: pics, namespace: fc, schema: {properties: {image: {type: image}}}}]
collections:
- {name: faces_c, namespace: fc, source: {type: bucket, bucket: pics},
   feature_extractor: {feature_extractor_name: face_identity_extractor, version: v1, input_mappings: {image: image},
     parameters: {min_face_size: 10}}}
"""


def test_one_document_per_face(home, monkeypatch):
    def fake(data, params=None):
        v = np.zeros(512, np.float32)
        v[0] = 1
        out = [{"bbox": {"x1": 0, "y1": 0, "x2": 40, "y2": 50, "width": 40, "height": 50}, "detection_score": 0.9,
                "landmarks": {k: [1.0, 2.0] for k in faces.LANDMARKS}, "_vector": v, "face_index": 0},
               {"bbox": {"x1": 50, "y1": 0, "x2": 70, "y2": 20, "width": 20, "height": 20}, "detection_score": 0.8,
                "landmarks": {k: [1.0, 2.0] for k in faces.LANDMARKS}, "_vector": v, "face_index": 1}]
        return out
    monkeypatch.setattr(faces, "faces", fake)
    assert extract.feature_uris({"feature_extractor_name": "face_identity_extractor"}) == [
        "mixpeek://face_identity_extractor@v1/insightface__arcface"]
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("fc")
    b = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(b, "PNG")
    svc.create_objects(ns, "pics", [{"blobs": [{"property": "image", "type": "image",
                                                "data": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}]}])
    bt = svc.create_batch(ns, "pics", {"auto_submit": True})
    assert bt["status"] == "COMPLETED", bt.get("errors")
    docs = ns.rows("collections", ns.find("collections", "faces_c")["collection_id"])
    assert [d["face_index"] for d in docs] == [0, 1]
    assert set(docs[0]["bbox"]) == {"x1", "y1", "x2", "y2", "width", "height"} and docs[0]["detection_score"] == 0.9
    assert len(docs[0]["_vectors"]["insightface__arcface"]) == 512 and docs[0]["root_object_id"]
