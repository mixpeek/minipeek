"""Measure every function that can fill a target, on your samples, against your key: the weights resolve plans by.

    minipeek resolve SPEC.yaml --measure VIDEOS.json [--weights-out weights.json] [-o manifest.yaml]

resolve picks, for each target, the best chain of functions by measured weights. This module measures them. For each
target level that the key covers, every function that can make that level is run on the samples on its own: the
planner is given the catalog with the level's other makers taken out, so the chain it plans to that level is the
candidate's. The pieces are scored against the key, and the run's wall time and model spend are recorded per minute
of video.

VIDEOS.json is a list of {"path", <the match field>, "duration_s"?, ...}. KEYS.yaml says where the truth is:

    file: answers.yaml          # relative to KEYS.yaml
    objects: ads                # a mapping of id -> entry in that file
    match: asset_id             # the object field that equals the mapping's id
    only: {confidence: [high]}  # optional: entries to keep
    targets:
      scene:   {spans: scenes, tolerance_s: 0.5}
      beat:    {spans: beats, tolerance_s: 1.0}
      section: {spans: zones, tolerance_s: 1.0}

A target's spans are a list of [start, end] or of {start, end}. Quality is cut F1: the cuts between consecutive spans,
matched one to one within the tolerance, summed over every object the key keeps.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml


def load_keys(path, base: Path | None = None) -> dict:
    """The truth to measure against: a KEYS.yaml path, or the spec's truth: block (relative to base)."""
    spec = path if isinstance(path, dict) else (yaml.safe_load(open(path)) or {})
    base = base or (Path(path).parent if not isinstance(path, dict) else Path("."))
    src = base / spec["file"]
    doc = yaml.safe_load(open(src)) or {}
    entries = doc[spec["objects"]] if spec.get("objects") else doc
    if isinstance(entries, list):
        entries = {e[spec["match"]]: e for e in entries}
    only = spec.get("only") or {}
    keep = {k: e for k, e in entries.items() if all(e.get(f) in (v if isinstance(v, list) else [v]) for f, v in only.items())}
    return {"match": spec["match"], "entries": keep, "targets": spec.get("levels") or spec.get("targets") or {}}


def _spans(xs) -> list[tuple[float, float]]:
    out = []
    for x in xs or []:
        a, b = (x[0], x[1]) if isinstance(x, (list, tuple)) else (x.get("start"), x.get("end"))
        if a is not None and b is not None:
            out.append((float(a), float(b)))
    return sorted(out)


def cuts(spans) -> list[float]:
    return [a for a, _ in sorted(spans)[1:]]


def matched(pred: list[float], gold: list[float], tol: float) -> int:
    used, tp = set(), 0
    for g in gold:
        c = [i for i, p in enumerate(pred) if i not in used and abs(p - g) <= tol]
        if c:
            used.add(min(c, key=lambda i: abs(pred[i] - g)))
            tp += 1
    return tp


def cut_f1(pred_by: dict, gold_by: dict, tol: float) -> dict:
    tp = np = ng = 0
    for k, gold in gold_by.items():
        p, g = cuts(pred_by.get(k, [])), cuts(gold)
        tp, np, ng = tp + matched(p, g, tol), np + len(p), ng + len(g)
    prec, rec = (tp / np if np else 0.0), (tp / ng if ng else 0.0)
    return {"f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "precision": round(prec, 3),
            "recall": round(rec, 3), "cuts": np, "key_cuts": ng, "objects": len(gold_by)}


def _duration(v: dict) -> float:
    if v.get("duration_s"):
        return float(v["duration_s"])
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v["path"]],
                       capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return 0.0


def candidates(fns, level: str):
    return [f for f in fns if f.kind == "makes" and f.level == level]


def run_chain(svc, manifest: dict, videos: list[dict], namespace: str) -> tuple[float, float]:
    """Apply a manifest with the videos as its seed; the wall seconds and the model USD it took."""
    from . import manifest as mf
    from . import profile

    m = dict(manifest)
    m["seed"] = [{"bucket": "videos", "objects": [{"blobs": {"video": v["path"]}, **{k: x for k, x in v.items() if k != "path"}}
                                                for v in videos]}]
    usd0 = float(profile.COUNTS.get("llm_usd", 0.0))
    t0 = time.time()
    mf.apply(svc, yaml.safe_dump(m, sort_keys=False), params={"namespace": namespace})
    return time.time() - t0, float(profile.COUNTS.get("llm_usd", 0.0)) - usd0


def pieces_by(svc, namespace: str, collection: str, match: str) -> dict:
    ns = svc.ns(namespace)
    c = next((c for c in ns.list("collections") if c["collection_name"] == collection), None)
    out: dict = {}
    for d in ns.rows("collections", c["collection_id"]) if c else []:
        a, b = d.get("start_time"), d.get("end_time")
        if a is not None and b is not None:
            out.setdefault(d.get(match), []).append((float(a), float(b)))
    return out


def _overlap(a, b) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _norm(x) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(x or "").lower()).strip()


def score_presence(pred: dict, gold: dict, field: str | None, value) -> dict:
    """Windows the key marks present or absent; a window is predicted present when a piece overlaps it (with field equal
    to value, when one is named). F1 over every window."""
    tp = fp = fn = 0
    for k, wins in gold.items():
        for w in wins:
            span = (float(w["start"]), float(w["end"]))
            # a piece counts only when it holds what is wanted: the field (when one is named), with the value (when
            # one is named); a piece of some other kind is a non-detection
            hit = any(_overlap(span, (d["start_time"], d["end_time"])) > 0
                      and (field is None or d.get(field) not in (None, "", []))
                      and (value is None or _norm(d.get(field)) == _norm(value) or _norm(value) in _norm(d.get(field)))
                      for d in pred.get(k, []))
            tp, fp, fn = tp + (hit and w["present"]), fp + (hit and not w["present"]), fn + (not hit and w["present"])
    p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    return {"quality": round(2 * p * r / (p + r), 3) if p + r else 0.0, "precision": round(p, 3), "recall": round(r, 3),
            "windows": sum(len(w) for w in gold.values())}


def score_label(pred: dict, gold: dict, field: str, mapping: dict | None) -> dict:
    """Items the key labels, each matched to the piece that overlaps it most (and, when both hold text, reads most like
    it); the share whose field equals the key's label (after the key's map)."""
    right = n = missed = 0
    for k, items in gold.items():
        for it in items:
            span = (float(it["start"]), float(it["end"]))
            cands = [d for d in pred.get(k, []) if _overlap(span, (d["start_time"], d["end_time"])) > 0]
            if it.get("text"):
                from difflib import SequenceMatcher
                cands.sort(key=lambda d: -SequenceMatcher(None, _norm(it["text"]), _norm(d.get("text"))).ratio())
            else:
                cands.sort(key=lambda d: -_overlap(span, (d["start_time"], d["end_time"])))
            n += 1
            if not cands:
                missed += 1
                continue
            want = (mapping or {}).get(it["label"], it["label"])
            right += _norm(cands[0].get(field)) == _norm(want)
    return {"quality": round(right / n, 3) if n else 0.0, "items": n, "unmatched": missed}


def score_number(pred: dict, gold: dict, field: str, tolerance: float, count: bool = False) -> dict:
    """A value per object: the pieces' field (or, with count, how many distinct values the field takes), within a
    relative tolerance."""
    right = n = 0
    for k, want in gold.items():
        docs = pred.get(k, [])
        if count:
            got = len({d.get(field) for d in docs if d.get(field) is not None})
        else:
            vals = [float(d[field]) for d in docs if isinstance(d.get(field), (int, float)) and d.get(field)]
            got = max(vals) if vals else 0.0
        n += 1
        right += abs(got - float(want)) <= tolerance * max(abs(float(want)), 1e-9) if not count else got == int(want)
    return {"quality": round(right / n, 3) if n else 0.0, "objects": n}


def rows_by(svc, namespace: str, collection: str, match: str) -> dict:
    ns = svc.ns(namespace)
    c = next((c for c in ns.list("collections") if c["collection_name"] == collection), None)
    out: dict = {}
    for d in ns.rows("collections", c["collection_id"]) if c else []:
        if d.get("start_time") is not None and d.get("end_time") is not None:
            d = {**d, "start_time": float(d["start_time"]), "end_time": float(d["end_time"])}
        out.setdefault(d.get(match), []).append(d)
    return out


def measure(fns, targets: list[str], videos: list[dict], keys: dict, start=("video",), log=print) -> dict:
    """Weights for every candidate of every target: {name: {quality, usd_per_min, seconds_per_min, metric, ...}}.

    A target is a level at any depth (clip>picture>face) or a key on one (stem.tempo_bpm). Its candidates are the
    functions that can be its last step; each runs on the videos on its own (the planner gets the catalog with that
    target's other candidates taken out) and is scored against the key the truth names for the level: cuts (spans),
    presence (windows present or absent), label (labelled items), number or count (a value per video). A target with no
    key is reported unmeasured, and its candidates keep the registry's order."""
    from .resolve import Planner, to_manifest
    from .service import Service

    svc = Service()
    match = keys["match"]
    vids = [v for v in videos if v.get(match) in keys["entries"]] or videos
    minutes = sum(_duration(v) for v in vids) / 60.0 or 1.0
    weights: dict = {}
    for t in targets:
        path, _, key = t.partition("@")[0].partition(".")
        level = path.split(">")[-1]
        # a key's candidates: functions that add it to the level, and functions that make the level already holding it
        cands = [f for f in fns if key in f.writes and (f.kind == "adds" or f.level == level)] if key else candidates(fns, level)
        spec = keys["targets"].get(f"{level}.{key}" if key else level) or (None if key else None)
        if not spec:
            for fn in cands:
                weights[fn.name] = {**weights.get(fn.name, {}), "metric": "unmeasured: no key for this level"}
            log(f"measure {t}: unmeasured, no key ({len(cands)} candidates keep the registry's order)")
            continue
        kind = spec.get("score", "cuts")
        field = spec.get("field") or key
        gold = {k: e[spec["truth"]] for k, e in keys["entries"].items() if e.get(spec["truth"]) not in (None, [], {})} \
            if spec.get("truth") else {k: _spans(e.get(spec["spans"])) for k, e in keys["entries"].items() if e.get(spec["spans"])}
        for fn in cands:
            others = [f for f in fns if f is fn or f not in cands]
            P = Planner(others, start=start)
            P.expand()
            steps, _, unmet = P.plan([t.partition("@")[0]])
            if unmet or not steps:
                log(f"measure {t} by {fn.name}: unreachable ({unmet[0][1] if unmet else 'no steps'})")
                continue
            ns = re.sub(r"[^a-z0-9-]+", "-", f"measure-{t}-{fn.name}".lower())[:80]
            try:
                secs, usd = run_chain(svc, to_manifest(steps, [], ns), vids, ns)
            except Exception as e:  # a candidate that fails is recorded, never fatal to the others
                log(f"measure {t} by {fn.name}: failed: {type(e).__name__}: {str(e)[:200]}")
                weights[fn.name] = {"quality": 0.0, "metric": "failed", "error": str(e)[:200]}
                continue
            got = rows_by(svc, ns, steps[-1].name, match)
            if kind == "cuts":
                c = cut_f1({k: [(d["start_time"], d["end_time"]) for d in got.get(k, [])] for k in gold}, gold,
                           float(spec.get("tolerance_s", 1.0)))
                res, metric = {"quality": c.pop("f1"), **c}, f"cut F1 within {spec.get('tolerance_s', 1.0)} s"
            elif kind == "presence":
                res, metric = score_presence(got, gold, spec.get("field"), spec.get("value")), "presence F1 over windows"
            elif kind == "label":
                res, metric = score_label(got, gold, field, spec.get("map")), f"{field} accuracy"
            elif kind in ("number", "count"):
                res = score_number(got, gold, field, float(spec.get("tolerance", 0.05)), count=kind == "count")
                metric = f"{field} {'count' if kind == 'count' else 'within ' + str(spec.get('tolerance', 0.05))} accuracy"
            else:
                raise ValueError(f"truth for {level}: unknown score {kind!r} (cuts, presence, label, number or count)")
            weights[fn.name] = {**res, "usd_per_min": round(usd / minutes, 5), "seconds_per_min": round(secs / minutes, 1),
                                "metric": metric, "chain": [c.fn.name for c in steps]}
            log(f"measure {t} by {fn.name}: {metric} {res['quality']}, "
                f"{weights[fn.name]['seconds_per_min']} s and ${weights[fn.name]['usd_per_min']} per minute")
    return weights


VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".m4v")


def videos_from_folder(folder: str) -> list[dict]:
    """Every video in a folder, named by its file name (asset_id), the way apply --seed-folder names them."""
    return [{"path": str(p.resolve()), "asset_id": p.stem} for p in sorted(Path(folder).expanduser().iterdir())
            if p.suffix.lower() in VIDEO_SUFFIXES]


def videos_from(path: str) -> list[dict]:
    vs = json.load(open(path))
    for v in vs:
        v["path"] = str((Path(path).parent / v["path"]).resolve()) if not os.path.isabs(v["path"]) else v["path"]
    return vs
