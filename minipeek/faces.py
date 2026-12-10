"""face_identity_extractor, as Mixpeek's (engine/extractors/face_identity_extractor/v1): SCRFD finds the faces, ArcFace
r100 embeds each one (512-d, L2-normalized), one document per face with face_index, bbox {x1, y1, x2, y2, width,
height}, detection_score and landmarks {left_eye, right_eye, nose, left_mouth, right_mouth}; the vector is
mixpeek://face_identity_extractor@v1/insightface__arcface.

Runs insightface's antelopev2 pack (SCRFD-10G detection, glintr100 recognition) at det_size 640, the settings a
customer's evaluation measured (mxp-presales, 12-10). Parameters as Cloud's: detection_threshold (0.5),
min_face_size (20 px), max_faces_per_image, output_mode per_face (or per_image: the largest face only).
detection_model names Cloud's SCRFD sizes; minipeek runs scrfd_10g for every one (docs/PARITY.md).
A query image is embedded by its largest face, so feature_search with an image input finds that person.
"""
from __future__ import annotations

import io
from functools import lru_cache

import numpy as np

OUTPUT = "insightface__arcface"
EXTRACTOR = "face_identity_extractor"
LANDMARKS = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")


class FaceError(ValueError):
    pass


@lru_cache(maxsize=4)
def _app(det_thresh: float = 0.5, det_size: int = 640):
    try:
        from insightface.app import FaceAnalysis
    except ImportError:  # pragma: no cover - an optional extra
        raise FaceError("face_identity_extractor needs insightface (pip install insightface onnxruntime)") from None
    app = FaceAnalysis(name="antelopev2", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=(det_size, det_size))
    return app


def _bgr(data: bytes) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return rgb[:, :, ::-1].copy()


def faces(data: bytes, params: dict | None = None) -> list[dict]:
    """Every face in an image, largest first, as Cloud's documents carry it, with its vector under OUTPUT."""
    p = params or {}
    app = _app(float(p.get("detection_threshold", 0.5)), int(p.get("det_size", 640)))
    found = app.get(_bgr(data))
    out = []
    for f in found:
        x1, y1, x2, y2 = (float(v) for v in f.bbox)
        w, h = x2 - x1, y2 - y1
        if min(w, h) < float(p.get("min_face_size", 20)):
            continue
        kps = f.kps.tolist() if getattr(f, "kps", None) is not None else []
        out.append({"bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": w, "height": h},
                    "detection_score": float(f.det_score),
                    "landmarks": {k: [float(a) for a in v] for k, v in zip(LANDMARKS, kps)},
                    "_vector": np.asarray(f.normed_embedding, dtype=np.float32)})
    out.sort(key=lambda x: -x["bbox"]["width"] * x["bbox"]["height"])
    if (p.get("output_mode") or "per_face") == "per_image":
        out = out[:1]
    if p.get("max_faces_per_image"):
        out = out[: int(p["max_faces_per_image"])]
    for i, f in enumerate(out):
        f["face_index"] = i
    return out


class FaceEmbedder:
    """The query side: an image's largest face as its ArcFace vector."""

    name = "insightface/antelopev2"

    def image(self, images: list[bytes]) -> np.ndarray:
        rows = []
        for data in images:
            fs = faces(data)
            if not fs:
                raise FaceError("no face found in the query image")
            rows.append(fs[0]["_vector"])
        return np.stack(rows)

    def text(self, texts, role: str = "document"):
        raise FaceError("face_identity_extractor searches by a face image, not by text")
