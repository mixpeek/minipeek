"""Label media by hand, and turn the labels into an answer key (truth: person) that `minipeek measure` scores against.

    minipeek annotate TASK.yaml [--port 8088]       # the page /ui/annotate, on this task's objects
    minipeek annotate TASK.yaml --export KEY.yaml   # the stored labels as an answer key; never overwrites one

A task file:

    dataset: scene-cuts            # the key's dataset name; the labels are stored under it
    version: 1
    by: reviewer-1                 # who is labelling: the key's labelled_by and each annotation's actor_id
    key: scene-cuts.key.yaml       # where --export writes when no path is given (relative to the task file)
    namespace: annotate            # where the labels are stored (default: annotate); made if it is missing
    labels: [intro, product, outro]          # span labels
    values: {beats: number, mood: [calm, tense], notes: text}   # named values: number, text, or a list of choices
    transcribe: false              # true shows a box for the object's text (a transcript)
    allow_overlap: false           # as in the key: true, false or across_labels
    instructions: Mark each scene.
    heldout_ids: [b]               # optional; without it a stable hashed third is held out
    media: [clips/a.mp4, clips/b.mp4]        # a list (each id is the file's stem), or {id: path}
    # or sidecar: other.key.yaml.sources.json   (its media map, as `minipeek dataset --media` writes it)
    # or source: {namespace: NS, bucket: B} or {namespace: NS, collection: C}   (the objects or documents there)

Each object's labels are one annotation through Mixpeek's annotation API, in the task's namespace:
document_id the object id, label "labelled", actor_id the labeller, metadata {task: dataset}, and
payload {spans: [{start, end, label}], values: {...}, text, length}. Saving again PATCHes that annotation, so every
edit keeps a version. An object saved with no spans is labelled too: it says nothing is there.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from . import annotations as an
from .measure import problems

LABEL = "labelled"
VIDEO = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}
AUDIO = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
IMAGE = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
TEXT = {".txt", ".md"}
VALUE_TYPES = ("number", "text")


class AnnotateError(ValueError):
    pass


def kind_of(path: str, declared: str | None = None) -> str:
    if declared in ("video", "audio", "image", "text"):
        return declared
    ext = Path(str(path).split("?")[0]).suffix.lower()
    for k, exts in (("video", VIDEO), ("audio", AUDIO), ("image", IMAGE), ("text", TEXT)):
        if ext in exts:
            return k
    return "video"


def load_task(path: str | Path) -> dict:
    """The task file, checked, with its media paths made absolute and its objects listed."""
    p = Path(path).expanduser().resolve()
    try:
        t = yaml.safe_load(p.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise AnnotateError(f"could not read the task at {path}: {e}".splitlines()[0]) from None
    if not isinstance(t, dict):
        raise AnnotateError("a task is a YAML mapping")
    for f in ("dataset", "by"):
        if not t.get(f):
            raise AnnotateError(f"the task needs {f}")
    labels = t.get("labels") or []
    if not isinstance(labels, list) or not all(isinstance(x, str) and x for x in labels):
        raise AnnotateError("labels is a list of span label names")
    values = t.get("values") or {}
    if not isinstance(values, dict):
        raise AnnotateError("values maps a name to number, text or a list of choices")
    for n, v in values.items():
        if not (v in VALUE_TYPES or (isinstance(v, list) and v)):
            raise AnnotateError(f"value {n}: its type is number, text or a list of choices")
    if t.get("allow_overlap", False) not in (True, False, "across_labels"):
        raise AnnotateError("allow_overlap is true, false or across_labels")
    base = p.parent
    objects: list[dict] = []
    sources = [k for k in ("media", "sidecar", "source") if t.get(k)]
    if len(sources) != 1:
        raise AnnotateError("the task names its objects with one of media, sidecar or source")
    if t.get("media") or t.get("sidecar"):
        if t.get("sidecar"):
            import json

            side = json.loads((base / str(t["sidecar"])).expanduser().read_text())
            media = side.get("media") if isinstance(side, dict) else None
            if not isinstance(media, dict) or not media:
                raise AnnotateError(f"{t['sidecar']} has no media map {{id: path}}")
            sbase = (base / str(t["sidecar"])).parent
        else:
            media, sbase = t["media"], base
        if isinstance(media, list):
            media = {Path(str(m)).stem: m for m in media}
        if not isinstance(media, dict):
            raise AnnotateError("media is a list of files or a mapping {id: path}")
        for oid, m in media.items():
            oid = str(oid).replace("/", "_")
            f = Path(str(m)).expanduser()
            f = f if f.is_absolute() or str(m).startswith(("http://", "https://")) else (sbase / f).resolve()
            objects.append({"id": oid, "kind": kind_of(str(f)), "path": str(f)})
        if len({o["id"] for o in objects}) != len(objects):
            raise AnnotateError("two media files share an id (a file's stem): name them with {id: path}")
    else:
        src = t["source"]
        if not isinstance(src, dict) or not src.get("namespace") or not (src.get("bucket") or src.get("collection")):
            raise AnnotateError("source is {namespace, bucket} or {namespace, collection}")
    return {**t, "version": t.get("version", 1), "namespace": (t.get("source") or {}).get("namespace") or t.get("namespace")
            or "annotate", "labels": labels, "values": values, "objects": objects, "path": str(p),
            "key": str((base / str(t["key"])).resolve()) if t.get("key") else None}


def namespace_objects(svc, ns_name: str, bucket: str | None = None, collection: str | None = None) -> list[dict]:
    """A bucket's objects or a collection's documents, with the media ref /ui/media serves for each."""
    ns = svc.ns(ns_name)
    out = []
    if bucket:
        b = ns.get("buckets", bucket)
        for o in ns.rows("buckets", b["bucket_id"]):
            blob = next((bl for bl in o.get("blobs") or [] if bl.get("type") in ("video", "audio", "image")), None) \
                or next(iter(o.get("blobs") or []), None)
            if blob is None:
                continue
            data = str(blob.get("data"))
            k = kind_of(data, blob.get("type"))
            out.append({"id": o["object_id"], "kind": k, **({"text": data} if k == "text" else {"ref": data})})
    elif collection:
        c = ns.get("collections", collection)
        for d in ns.rows("collections", c["collection_id"]):
            ref = next((d.get(k) for k in ("video_segment_url", "source_video_url", "image_url") if d.get(k)), None)
            if ref:
                o = {"id": d["document_id"], "kind": kind_of(str(ref), "image" if ref == d.get("image_url") else None),
                     "ref": str(ref)}
                if d.get("start_time") is not None and d.get("end_time") is not None and ref == d.get("source_video_url"):
                    o.update({"start": d["start_time"], "end": d["end_time"]})
                out.append(o)
            elif isinstance(d.get("text"), str):
                out.append({"id": d["document_id"], "kind": "text", "text": d["text"]})
    return out


def page_task(svc, task: dict) -> dict:
    """What the page needs: the label set and the objects, each with a URL it can load."""
    from urllib.parse import quote

    if task.get("source"):
        src = task["source"]
        objs = namespace_objects(svc, src["namespace"], src.get("bucket"), src.get("collection"))
    else:
        ensure_namespace(svc, task["namespace"])
        objs = []
        for o in task["objects"]:
            if o["kind"] == "text":
                try:
                    objs.append({"id": o["id"], "kind": "text", "text": Path(o["path"]).read_text(errors="replace")})
                except OSError as e:
                    objs.append({"id": o["id"], "kind": "text", "text": f"(could not read the file: {e})"})
            else:
                objs.append({"id": o["id"], "kind": o["kind"], "url": "/ui/annotate/media?id=" + quote(o["id"])})
    for o in objs:
        if o.get("ref"):
            o["url"] = f"/ui/media?ns={quote(task['namespace'])}&ref={quote(o.pop('ref'))}"
    keep = ("dataset", "version", "by", "namespace", "labels", "values", "transcribe", "allow_overlap", "instructions")
    return {**{k: task.get(k) for k in keep}, "collection_id": (task.get("source") or {}).get("collection"),
            "objects": objs}


def ensure_namespace(svc, name: str) -> None:
    if svc.store.find_namespace(name) is None:
        svc.create_namespace({"namespace_name": name, "description": "labels made with minipeek annotate"})


def stored(ns, dataset: str, by: str | None) -> dict[str, dict]:
    """The latest labels annotation per object for this task and labeller."""
    rows = an.listing(ns, {"label": LABEL}, 0, 10**9)["results"]
    out: dict[str, dict] = {}
    for a in rows:
        if (a.get("metadata") or {}).get("task") != dataset or (by and a.get("actor_id") != by):
            continue
        cur = out.get(a["document_id"])
        if cur is None or an.ts(a.get("updated_at")) > an.ts(cur.get("updated_at")):
            out[a["document_id"]] = a
    return out


def _value(name: str, kind: Any, v: Any) -> Any:
    if v in (None, ""):
        return None
    if kind == "number":
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise AnnotateError(f"value {name}: {v!r} is no number") from None
        return int(f) if f.is_integer() else f
    return str(v)


def key(svc, task: dict) -> tuple[dict, dict]:
    """(answer key, sidecar) from the stored labels. Refuses when a span cannot be scored, naming each."""
    ns = svc.ns(task["namespace"])
    got = stored(ns, task["dataset"], task["by"])
    ids = [o["id"] for o in task["objects"]] if task["objects"] else sorted(got)
    objects, bad = {}, []
    for oid in ids:
        a = got.get(oid)
        if a is None:
            continue
        p = a.get("payload") or {}
        o: dict[str, Any] = {}
        if isinstance(p.get("length"), (int, float)) and p["length"] > 0:
            o["length"] = round(float(p["length"]), 3)
        spans = [{"start": s.get("start"), "end": s.get("end"), "label": s.get("label")} for s in p.get("spans") or []]
        spans = [{k: v for k, v in s.items() if v is not None} for s in spans]
        if spans:
            o["spans"] = sorted(spans, key=lambda s: (s.get("start") or 0, s.get("end") or 0))
        vals = {}
        for n, v in (p.get("values") or {}).items():
            if n in task["values"]:
                v = _value(n, task["values"][n], v)
                if v is not None:
                    vals[n] = v
        if vals:
            o["values"] = vals
        if isinstance(p.get("text"), str) and p["text"].strip():
            o["text"] = p["text"]
        bad += [f"{oid}: {why}" for why in problems(o, o.get("length"), task.get("allow_overlap", False))]
        unknown = sorted({s.get("label") for s in spans} - set(task["labels"])) if task["labels"] else []
        bad += [f"{oid}: span label {x!r} is not in the task's labels" for x in unknown]
        objects[oid] = o
    if bad:
        raise AnnotateError("these spans cannot be scored, fix them on the page first: " + "; ".join(bad))
    if not objects:
        raise AnnotateError(f"nothing is labelled yet for {task['dataset']} by {task['by']}")
    out = {"dataset": task["dataset"], "version": task["version"], "truth": "person", "labelled_by": task["by"]}
    if task.get("description") or task.get("instructions"):
        out["description"] = str(task.get("description") or task.get("instructions"))
    if task.get("allow_overlap"):
        out["allow_overlap"] = task["allow_overlap"]
    out["objects"] = objects
    if task.get("heldout_ids"):
        from .evaluate import check_split

        try:
            held = sorted(check_split([str(x) for x in task["heldout_ids"]], list(objects)))
        except ValueError as e:
            raise AnnotateError(str(e)) from None
    else:  # a stable third held out by hash, as `minipeek dataset` does
        held = sorted(i for i in objects if int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 1 / 3)
    if held:
        out["heldout_ids"] = held
    side = {"source": "minipeek annotate", "labelled_by": task["by"], "namespace": task["namespace"],
            "media": {o["id"]: o["path"] for o in task["objects"] if o["id"] in objects},
            "annotations": {oid: got[oid]["annotation_id"] for oid in objects},
            "unlabelled": [i for i in ids if i not in objects]}
    return out, side
