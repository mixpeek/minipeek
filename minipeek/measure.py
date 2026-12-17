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


def measure(fns, targets: list[str], videos: list[dict], keys: dict, start=("video",), log=print) -> dict:
    """Weights for every function that can make a keyed target level: {name: {quality, usd_per_min, seconds_per_min, ...}}."""
    from .resolve import Planner, to_manifest
    from .service import Service

    svc = Service()
    match = keys["match"]
    vids = [v for v in videos if v.get(match) in keys["entries"]] or videos
    minutes = sum(_duration(v) for v in vids) / 60.0 or 1.0
    weights: dict = {}
    for t in targets:
        level = t.partition("@")[0].partition(".")[0].split(">")[-1]
        spec = keys["targets"].get(level)
        if not spec:
            log(f"measure {t}: no key for {level}; its functions keep their given weights")
            continue
        gold = {k: _spans(e.get(spec["spans"])) for k, e in keys["entries"].items() if e.get(spec["spans"])}
        for fn in candidates(fns, level):
            others = [f for f in fns if not (f.kind == "makes" and f.level == level and f is not fn)]
            P = Planner(others, start=start)
            P.expand()
            steps, _, unmet = P.plan([level])
            if unmet or not steps:
                log(f"measure {level} by {fn.name}: unreachable ({unmet[0][1] if unmet else 'no steps'})")
                continue
            ns = f"measure-{level}-{fn.name}".replace("_", "-")
            try:
                secs, usd = run_chain(svc, to_manifest(steps, [], ns), vids, ns)
            except Exception as e:  # a candidate that fails is recorded, never fatal to the others
                log(f"measure {level} by {fn.name}: failed: {type(e).__name__}: {str(e)[:200]}")
                weights[fn.name] = {"quality": 0.0, "metric": "failed", "error": str(e)[:200]}
                continue
            pred = pieces_by(svc, ns, steps[-1].name, match)
            s = cut_f1({k: pred.get(k, []) for k in gold}, gold, float(spec.get("tolerance_s", 1.0)))
            weights[fn.name] = {"quality": s["f1"], "usd_per_min": round(usd / minutes, 5), "seconds_per_min": round(secs / minutes, 1),
                                "metric": f"cut F1 within {spec.get('tolerance_s', 1.0)} s", **{k: v for k, v in s.items() if k != "f1"},
                                "chain": [c.fn.name for c in steps]}
            log(f"measure {level} by {fn.name}: F1 {s['f1']} ({s['cuts']} cuts vs {s['key_cuts']}), "
                f"{weights[fn.name]['seconds_per_min']} s and ${weights[fn.name]['usd_per_min']} per minute")
    return weights


def videos_from(path: str) -> list[dict]:
    vs = json.load(open(path))
    for v in vs:
        v["path"] = str((Path(path).parent / v["path"]).resolve()) if not os.path.isabs(v["path"]) else v["path"]
    return vs
