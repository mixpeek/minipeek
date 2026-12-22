"""face_identity_extractor, as Mixpeek's (engine/extractors/face_identity_extractor/v1): a detector finds the faces, a
recognition model embeds each one (512-d, L2-normalized), one document per face with face_index, bbox {x1, y1, x2, y2, width,
height}, detection_score and landmarks {left_eye, right_eye, nose, left_mouth, right_mouth}; the vector is
mixpeek://face_identity_extractor@v1/<the face vector's name>.

Which face library and which of its model packs run is data (contract/local.json, faces). It runs at det_size 640, the settings a
customer's evaluation measured (12-10). Parameters as Cloud's: detection_threshold (0.5),
min_face_size (20 px), max_faces_per_image, output_mode per_face (or per_image: the largest face only).
detection_model names Cloud's detector sizes; minipeek runs its one pack for every one (docs/PARITY.md).
A query image is embedded by its largest face, so feature_search with an image input finds that person.
"""
from __future__ import annotations

from . import defaults

import io
from functools import lru_cache

import numpy as np

OUTPUT = defaults.get("outputs.face")
EXTRACTOR = "face_identity_extractor"
LANDMARKS = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")


class FaceError(ValueError):
    pass


@lru_cache(maxsize=4)
def _app(det_thresh: float = 0.5, det_size: int = 640):
    try:
        FaceAnalysis = defaults.lib("faces.library")
    except ImportError:  # pragma: no cover - an optional extra
        raise FaceError(f"face_identity_extractor needs its face library (pip install {defaults.get('faces.pip')})") from None
    kw = {"name": defaults.get("faces.pack"), "allowed_modules": ["detection", "recognition"], "providers": ["CPUExecutionProvider"]}
    try:
        app = FaceAnalysis(**kw)
    except AssertionError:  # the pack's archive unpacked into a folder of its own name, so the library found no model
        if not _flatten(kw["name"]):
            raise
        app = FaceAnalysis(**kw)
    app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=(det_size, det_size))
    return app


def _flatten(pack: str) -> bool:
    """Move a pack's models up out of a folder named after the pack inside its own folder. True when it moved any."""
    import os
    import shutil

    top = os.path.join(os.path.expanduser(defaults.get("faces.models_dir")), pack)
    inner = os.path.join(top, pack)
    if not os.path.isdir(inner):
        return False
    moved = 0
    for f in os.listdir(inner):
        if not os.path.exists(os.path.join(top, f)):
            shutil.move(os.path.join(inner, f), os.path.join(top, f))
            moved += 1
    return moved > 0


def _bgr(data: bytes) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return rgb[:, :, ::-1].copy()


def models() -> dict:
    """The face models a manifest can name beside the default pack, by the name their vectors carry (data)."""
    return defaults.get("faces.models") or {}


def _named(params: dict | None) -> str | None:
    """The face model a collection names, if it names one other than the default pack. A name minipeek does not serve
    raises: storing the default pack's vectors under a request for another model would be a silent swap."""
    m = (params or {}).get("model")
    if not m or m == OUTPUT:
        return None
    if m not in models():
        raise ValueError(f"no face model serves {m!r}: name one of {sorted(models())} (contract/local.json, "
                         f"faces.models) or leave model unset for the default pack ({OUTPUT})")
    return m


def output(params: dict | None = None) -> str:
    """The name a face vector is stored under: the model a plugin names, else the default pack's."""
    return _named(params) or OUTPUT


def embedder_name(params: dict | None = None) -> str:
    m = _named(params)
    return models()[m]["embedder_name"] if m else defaults.get("faces.embedder_name")


def _file(spec: dict) -> str:
    """A model file at the commit the data pins, checked against its sha256."""
    import hashlib

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:  # pragma: no cover - an optional extra
        raise FaceError("this face model's files come from the Hub (pip install huggingface_hub)") from None
    path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != spec["sha256"]:
        raise FaceError(f"{spec['repo']}/{spec['file']}@{spec['revision']}: sha256 {got}, expected {spec['sha256']}")
    return path


@lru_cache(maxsize=4)
def _pair(name: str, threshold: float):
    """A detector and a recogniser of one library, each made from its own pinned file."""
    import importlib

    spec = models()[name]
    try:
        lib = importlib.import_module(spec["library"]["module"])
    except ImportError:  # pragma: no cover - an optional extra
        raise FaceError(f"this face model needs its library (pip install {spec['pip']})") from None
    det = getattr(lib, spec["detector"]["attr"]).create(_file(spec["detector"]), "", (320, 320), threshold, 0.3, 5000)
    return det, getattr(lib, spec["identity"]["attr"]).create(_file(spec["identity"]), "")


def _faces_pair(data: bytes, p: dict) -> list[dict]:
    """Every face in an image by a detector file and a recogniser file: the detector's rows are a box (x, y, width,
    height), five landmarks and a score; the recogniser aligns each face by its landmarks and embeds it."""
    spec = models()[p["model"]]
    det, rec = _pair(p["model"], float(p.get("detection_threshold") or spec["detection_threshold"]))
    img = _bgr(data)
    det.setInputSize((img.shape[1], img.shape[0]))
    _, rows = det.detect(img)
    out = []
    for f in rows if rows is not None else []:
        x1, y1, w, h = (float(v) for v in f[:4])
        if min(w, h) < float(p.get("min_face_size", 20)):
            continue
        v = np.asarray(rec.feature(rec.alignCrop(img, f)), dtype=np.float32).flatten()
        out.append({"bbox": {"x1": x1, "y1": y1, "x2": x1 + w, "y2": y1 + h, "width": w, "height": h}, "detection_score": float(f[14]),
                    "landmarks": {k: [float(f[4 + 2 * i]), float(f[5 + 2 * i])] for i, k in enumerate(LANDMARKS)},
                    "_vector": v / (float(np.linalg.norm(v)) or 1.0)})
    return out


def faces(data: bytes, params: dict | None = None) -> list[dict]:
    """Every face in an image, largest first, as Cloud's documents carry it, with its vector under output(params)."""
    p = params or {}
    if p.get("model") in models():
        out = _faces_pair(data, p)
    else:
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
    """The query side: an image's largest face as its identity vector."""

    name = defaults.get("faces.embedder_name")

    def __init__(self, model: str | None = None):
        self.model = model if model in models() else None
        if self.model:
            self.name = models()[self.model]["embedder_name"]

    def image(self, images: list[bytes]) -> np.ndarray:
        rows = []
        for data in images:
            fs = faces(data, {"model": self.model} if self.model else None)
            if not fs:
                raise FaceError("no face found in the query image")
            rows.append(fs[0]["_vector"])
        return np.stack(rows)

    def text(self, texts, role: str = "document"):
        raise FaceError("face_identity_extractor searches by a face image, not by text")


def video_faces(path: str, start: float, end: float, params: dict | None = None) -> list[dict]:
    """The distinct faces in a span of a video, as Mixpeek's face_identity_extractor reads a video: frames sampled at
    video_sampling_fps (1.0), at most max_video_length seconds (60), every face found, and with video_deduplication
    (on) a face whose embedding is at least video_deduplication_threshold (0.8) similar to one already kept is the same
    face seen again. Each kept face is the best view of it: the largest box, its timestamp, and a crop with a margin
    round the box (_crop), so a face index run on the crop finds the face again."""
    from . import media

    p = params or {}
    fps = float(p.get("video_sampling_fps") or 1.0)
    end = min(end, start + float(p.get("max_video_length") or 60))
    n = max(1, int((end - start) * fps))
    ts = [start + (i + 0.5) / fps for i in range(n) if start + (i + 0.5) / fps < end]
    dedup = p.get("video_deduplication", True) is not False
    thr = float(p.get("video_deduplication_threshold") or (models().get(p.get("model")) or {}).get("same_face") or 0.8)
    kept: list[dict] = []
    for t, jpg in zip(ts, media.frames_at(path, ts, width=int(p.get("frame_width") or 960))):
        for f in faces(jpg, {**p, "output_mode": "per_face"}):
            same = next((k for k in kept if float(k["_vector"] @ f["_vector"]) >= thr), None) if dedup else None
            area = f["bbox"]["width"] * f["bbox"]["height"]
            if same is not None:
                same["appearances"] += 1
                same["last_timestamp"] = round(t, 3)
                if area <= same["bbox"]["width"] * same["bbox"]["height"]:
                    continue
                f = {**f, "appearances": same["appearances"], "first_timestamp": same["first_timestamp"]}
                kept[kept.index(same)] = f
            else:
                f = {**f, "appearances": 1, "first_timestamp": round(t, 3)}
                kept.append(f)
            f["timestamp"] = round(t, 3)
            f["last_timestamp"] = round(t, 3)
            f["_crop"] = _crop_with_margin(jpg, f["bbox"])
    for i, f in enumerate(kept):
        f["face_index"] = i
        f["start_time"], f["end_time"] = f["first_timestamp"], min(end, f["last_timestamp"] + 1.0 / fps)
    return kept


def _crop_with_margin(jpg: bytes, bbox: dict, margin: float = 0.6) -> bytes:
    from PIL import Image

    im = Image.open(io.BytesIO(jpg)).convert("RGB")
    mx, my = bbox["width"] * margin, bbox["height"] * margin
    box = (max(0, int(bbox["x1"] - mx)), max(0, int(bbox["y1"] - my)), min(im.width, int(bbox["x2"] + mx)), min(im.height, int(bbox["y2"] + my)))
    out = io.BytesIO()
    im.crop(box).save(out, "JPEG", quality=90)
    return out.getvalue()
