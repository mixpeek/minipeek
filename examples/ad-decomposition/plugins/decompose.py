"""Extractors for decomposing a video into a tree of pieces, as minipeek Python plugins with typed reads and writes
for minipeek resolve.

Every piece these write carries its own clip (video_segment_url, with sound), its span on the root video's clock
(start_time, end_time) and the root video (source_video_url), so any extractor can run on it next: a scene's faces,
a beat's spoken lines. They write no vectors: an index on a level is chosen separately (resolve's @ targets).

    clip_scenes    video > scenes      PySceneDetect's content detector, a clip per scene
    clip_faces     clip  > faces       SCRFD + ArcFace on 1 frame a second, one piece per distinct face
    clip_objects   clip  > objects     Grounding DINO names objects on the middle frame, SAM 2.1 tracks each through the clip
    speech_lines   clip  > lines       Whisper large-v3-turbo, a clip per spoken line
    span_clips     a list of spans on a document > one piece per span, cut from the document's video

span_clips is the one with no Mixpeek cloud equivalent: cloud can unwind a list into text rows, and can cut windows
from a fixed list in the collection's config, but cannot cut each document's own spans into clips.
"""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from minipeek import extractor, media


def _clip(path: str, start: float, end: float) -> str:
    """[start, end) of a video as its own file, with its sound, cached by content."""
    key = hashlib.sha256(f"{path}:{start:.3f}:{end:.3f}:a".encode()).hexdigest()[:24]
    dest = media.cache_dir() / f"clip_{key}.mp4"
    if not dest.exists():
        tmp = str(dest) + ".part.mp4"
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", path, "-t", f"{max(end - start, 0.05):.3f}",
                            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", tmp], capture_output=True, timeout=600)
        if p.returncode != 0:
            raise ValueError(f"could not cut {start:.2f}-{end:.2f} s of {path}: {p.stderr.decode()[:200]}")
        os.replace(tmp, dest)
    return str(dest)


def _root(row) -> tuple[str, float, float]:
    """The root video and this row's span on its clock."""
    src = row.get("source_video_url") or row.get("video")
    path = str(media.local_path(src))
    if row.get("start_time") is not None and row.get("end_time") is not None:
        return path, float(row["start_time"]), float(row["end_time"])
    return path, 0.0, float(media.video_info(path)["duration"])


def _piece(root, a, b, **kw):
    thumb = media.frames_at(root, [(a + b) / 2], width=512)[0]
    return {"start_time": round(a, 3), "end_time": round(b, 3), "source_video_url": root, "video_segment_url": _clip(root, a, b),
            "thumbnail_url": str(media.keep_bytes(thumb, ".jpg")), "_thumb": thumb, **kw}


def _embed_thumbs(docs):
    """Pieces carry no vectors: an index on a level is its own choice (minipeek resolve), so only the thumb goes."""
    for d in docs:
        d.pop("_thumb", None)
    return docs


@extractor("clip_scenes", "v1", reads=["video"], pieces="scene",
           writes={"video": "video", "image": "image", "span": "spans"}, description="Scenes with PySceneDetect, a clip each")
def clip_scenes(row, params, ctx):
    from scenedetect import ContentDetector, detect
    root, a, b = _root(row)
    cuts = [a] + [s[0].seconds for s in detect(root, ContentDetector(threshold=float(params.get("threshold", 27)), min_scene_len=8),
                                                start_time=a, end_time=b)[1:] if a < s[0].seconds < b] + [b]
    return _embed_thumbs([_piece(root, x, y, scene_index=i) for i, (x, y) in enumerate(zip(cuts, cuts[1:])) if y - x > 0.05])


@lru_cache(maxsize=1)
def _faces_app():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="antelopev2", allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_thresh=0.5, det_size=(640, 640))
    return app


def _frames(path, a, b, fps, width=960):
    n = max(1, int((b - a) * fps))
    ts = [a + (i + 0.5) / fps for i in range(n) if a + (i + 0.5) / fps < b]
    return list(zip(ts, media.frames_at(path, ts, width=width))) if ts else []


@extractor("clip_faces", "v1", reads=["video"], pieces="face",
           writes={"image": "image", "span": "spans"}, description="Distinct faces in a clip, SCRFD + ArcFace at 1 fps")
def clip_faces(row, params, ctx):
    from PIL import Image
    app = _faces_app()
    root, a, b = _root(row)
    seen = []
    for t, jpg in _frames(root, a, b, float(params.get("fps", 1))):
        img = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
        for f in app.get(img[:, :, ::-1].copy()):
            x1, y1, x2, y2 = (int(v) for v in f.bbox)
            if f.det_score < float(params.get("min_detection", 0.7)) or min(x2 - x1, y2 - y1) < int(params.get("min_px", 48)):
                continue
            v = f.normed_embedding
            m = next((s for s in seen if float(s["v"] @ v) >= 0.5), None)
            # keep a margin round the face: a crop cut at the box has no context, and a face detector run on it
            # again (an ArcFace index on these pieces) finds nothing
            mx, my = int((x2 - x1) * 0.6), int((y2 - y1) * 0.6)
            crop = Image.fromarray(img[max(0, y1 - my):min(img.shape[0], y2 + my), max(0, x1 - mx):min(img.shape[1], x2 + mx)])
            buf = io.BytesIO()
            crop.save(buf, "JPEG", quality=88)
            area = (x2 - x1) * (y2 - y1)
            if m is None:
                seen.append({"v": v, "ts": [t], "area": area, "jpg": buf.getvalue(), "score": float(f.det_score)})
            else:
                m["ts"].append(t)
                if area > m["area"]:
                    m.update(v=v, area=area, jpg=buf.getvalue(), score=float(f.det_score))
    return [{"face_index": i, "start_time": round(min(s["ts"]), 2), "end_time": round(min(max(s["ts"]) + 1, b), 2), "appearances": len(s["ts"]),
             "detection_score": round(s["score"], 3), "thumbnail_url": str(media.keep_bytes(s["jpg"], ".jpg")), "source_video_url": root}
            for i, s in enumerate(seen)]


LABELS = ["a dog", "a person", "a bowl of dog food", "a food package", "a hand"]


@lru_cache(maxsize=1)
def _det_sam():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2VideoModel, Sam2VideoProcessor
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    dm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to(dev).eval()
    sp = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-small")
    sm = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval()
    return dev, dp, dm, sp, sm


@extractor("clip_objects", "v1", reads=["video"], pieces="object",
           writes={"image": "image", "text": "text", "span": "spans"},
           description="Objects named by Grounding DINO on the clip's middle frame, each tracked by SAM 2.1 through the clip")
def clip_objects(row, params, ctx):
    import torch
    from PIL import Image
    dev, dp, dm, sp, sm = _det_sam()
    root, a, b = _root(row)
    fps = float(params.get("fps", 4))
    fr = _frames(root, a, b, fps, width=640)
    if not fr:
        return []
    imgs = [Image.open(io.BytesIO(j)).convert("RGB") for _, j in fr]
    mid = len(imgs) // 2
    labels = params.get("labels") or LABELS
    with torch.no_grad():
        inp = dp(images=[imgs[mid]], text=[". ".join(labels) + "."], return_tensors="pt").to(dev)
        res = dp.post_process_grounded_object_detection(dm(**inp), inp.input_ids, threshold=float(params.get("min_score", 0.35)),
                                                        text_threshold=0.3, target_sizes=[imgs[mid].size[::-1]])[0]
        dets = [(str(l), float(s), [float(v) for v in bx]) for l, s, bx in zip(res.get("text_labels") or res["labels"], res["scores"], res["boxes"])][:10]
        if not dets:
            return []
        sess = sp.init_video_session(video=[np.asarray(im) for im in imgs], inference_device=dev, dtype=torch.float32)
        # every box in one call: added one at a time, the earlier objects lose their conditioning memory
        sp.add_inputs_to_inference_session(sess, frame_idx=mid, obj_ids=list(range(1, len(dets) + 1)), input_boxes=[[bx for _, _, bx in dets]])
        sm(inference_session=sess, frame_idx=mid)
        masks = {}
        for rev in (False, True):
            for o in sm.propagate_in_video_iterator(sess, start_frame_idx=mid, reverse=rev):
                m = sp.post_process_masks([o.pred_masks], original_sizes=[[sess.video_height, sess.video_width]], binarize=True)[0]
                for j, oid in enumerate(sess.obj_ids):
                    mm = (m[j][0] if m[j].dim() == 3 else m[j]).cpu().numpy()
                    if mm.mean() > 0.002:
                        masks.setdefault(oid, {})[o.frame_idx] = mm
    out = []
    for oid, frs in masks.items():
        label, score, _ = dets[oid - 1]
        k = max(frs, key=lambda i: frs[i].sum())
        mm = frs[k]
        ys, xs = np.where(mm)
        im = np.asarray(imgs[k]).copy()
        im[~mm] = 255
        buf = io.BytesIO()
        Image.fromarray(im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).save(buf, "JPEG", quality=88)
        ks = sorted(frs)
        out.append({"label": label.replace("a ", "", 1), "text": label.replace("a ", "", 1), "detection_score": round(score, 3), "start_time": round(fr[ks[0]][0] - 0.5 / fps, 2),
                    "end_time": round(fr[ks[-1]][0] + 0.5 / fps, 2), "frames_tracked": len(ks),
                    "mask_area": round(float(np.mean([frs[i].mean() for i in ks])), 4), "source_video_url": root,
                    "thumbnail_url": str(media.keep_bytes(buf.getvalue(), ".jpg")), "_thumb": buf.getvalue()})
    return _embed_thumbs(out)


@lru_cache(maxsize=1)
def _whisper(name):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=8)


@extractor("speech_lines", "v1", reads=["video|audio"], pieces="line",
           writes={"video": "video", "text": "text", "transcription": "text", "span": "spans"}, description="Spoken lines with Whisper, a clip each")
def speech_lines(row, params, ctx):
    root, a, b = _root(row)
    src = _clip(root, a, b) if (a, b) != (0.0, float(media.video_info(root)["duration"])) else root
    segs, _ = _whisper(params.get("model", "large-v3-turbo")).transcribe(src, language=params.get("language", "en"), word_timestamps=True, vad_filter=True)
    lines = []
    for i, s in enumerate(segs):
        t = s.text.strip()
        if not t:
            continue
        x, y = a + s.start, min(a + s.end, b)
        lines.append({"line_index": i, "text": t, "transcription": t, "start_time": round(x, 2), "end_time": round(y, 2), "source_video_url": root,
                      "video_segment_url": _clip(root, x, y), "words": [{"word": w.word.strip(), "start": round(a + w.start, 2), "end": round(a + w.end, 2)} for w in s.words or []]})
    return lines


def _get(row, path):
    cur = row
    for k in path.split("."):
        cur = cur.get(k) if isinstance(cur, dict) else None
    return cur


@extractor("span_clips", "v1", reads=["spans", "video"], pieces="span",
           writes={"video": "video", "image": "image", "span": "spans"},
           description="One piece per span listed on the document (a model's beats, sections, overlays), cut from its video")
def span_clips(row, params, ctx):
    root, a, b = _root(row)
    spans = _get(row, params["field"]) or []
    out = []
    for i, s in enumerate(spans):
        try:
            x, y = a + float(s["start"]), min(a + float(s["end"]), b)
        except (KeyError, TypeError, ValueError):
            continue
        if y - x < float(params.get("min_seconds", 0.3)):
            continue
        out.append(_piece(root, x, y, span_index=i, **{k: v for k, v in s.items() if k not in ("start", "end")}))
    return _embed_thumbs(out)
