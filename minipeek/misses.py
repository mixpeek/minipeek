"""`minipeek misses`: what kind of mistakes a set of span predictions makes, before deciding how to improve it.

    minipeek misses KEY.yaml PREDICTIONS.json [--split tuning|heldout|all] [--slices slices.json] [--json]

A score says how many spans were wrong. This says how. Every span of the key is one of:

    right         a predicted span overlaps it by the key's IoU and has its label
    wrong_label   a predicted span overlaps it by the key's IoU with another label (which one is counted)
    merged        a predicted span of its label covers it and at least one other key span of that label: the
                  prediction did not cut where the key cuts
    split         two or more predicted spans of its label lie inside it: the prediction cut where the key does not
    boundary      a predicted span of its label overlaps it, short of the IoU: an edge is in the wrong place
    missing       no predicted span of its label touches it

and every predicted span that matched nothing is `extra`, counted apart when most of it lies where the key has no
span (time the key left unlabelled). `--slices` is {object id: slice name}; the same counts are given per slice.

Reading it: mostly wrong_label means the naming is the problem; mostly merged means the key cuts by something the
method was not asked for; boundary means edges; missing means evidence the method did not have. docs/METHOD.md says
what to try for each.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from . import measure

KINDS = ("right", "wrong_label", "merged", "split", "boundary", "missing")


def _inter(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _iou(a: dict, b: dict) -> float:
    u = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return _inter(a, b) / u if u else 0.0


def of_object(want: list[dict], got: list[dict], iou: float) -> tuple[list[tuple], list[dict]]:
    """Each key span with its kind (and the label it was given, for wrong_label), and the predicted spans left over."""
    # one predicted span answers one key span: pairs are taken best overlap first, as the score pairs them
    pairs = sorted(((_iou(s, g), i, j) for i, s in enumerate(want) for j, g in enumerate(got) if _iou(s, g) >= iou), reverse=True)
    match, used = {}, set()
    for _, i, j in pairs:
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    out = []
    for i, s in enumerate(want):
        if i in match:
            g = got[match[i]]
            same = g.get("label") == s.get("label")
            out.append((s, "right" if same else "wrong_label", None if same else g.get("label")))
            continue
        mine = [j for j, g in enumerate(got) if g.get("label") == s.get("label") and _inter(s, g) > 0]
        length = s["end"] - s["start"]
        if not mine:
            kind = "missing"
        elif any(_inter(s, got[j]) >= 0.5 * length and sum(
                1 for o in want if o.get("label") == s.get("label") and _inter(o, got[j]) >= 0.5 * (o["end"] - o["start"])) > 1 for j in mine):
            kind = "merged"
        elif sum(1 for j in mine if _inter(s, got[j]) >= 0.5 * (got[j]["end"] - got[j]["start"])) > 1:
            kind = "split"
        else:
            kind = "boundary"
        out.append((s, kind, None))
    return out, [g for j, g in enumerate(got) if j not in used]


def breakdown(key: dict, preds: dict, split: str = "all", slices: dict | None = None) -> dict:
    ids = sorted(key["objects"]) if split == "all" else measure.split_ids(key, split)
    total, by_label, by_slice = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    given, examples = collections.Counter(), collections.defaultdict(list)
    for oid in ids:
        want = key["objects"][oid].get("spans") or []
        got = (preds.get(oid) or {}).get("spans") or []
        rows, left = of_object(want, got, key["iou"])
        sl = (slices or {}).get(oid)
        for s, kind, other in rows:
            for c in (total, by_label[str(s.get("label"))], *([by_slice[sl]] if sl is not None else [])):
                c[kind] += 1
                c["key_spans"] += 1
            if other is not None:
                given[f"{s.get('label')} -> {other}"] += 1
            if kind != "right" and len(examples[kind]) < 5:
                examples[kind].append({"object": oid, "label": s.get("label"), "start": s["start"], "end": s["end"]})
        for g in left:
            covered = sum(_inter(g, s) for s in want) / max(1e-9, g["end"] - g["start"])
            total["extra_in_unlabelled_time" if covered < 0.5 else "extra"] += 1
    tidy = lambda c: {k: c.get(k, 0) for k in ("key_spans", *KINDS)}  # noqa: E731
    worst = max((k for k in KINDS if k != "right"), key=lambda k: total.get(k, 0))
    return {"objects": len(ids), **tidy(total), "extra": total.get("extra", 0),
            "extra_in_unlabelled_time": total.get("extra_in_unlabelled_time", 0),
            "most_common_miss": worst if total.get(worst) else None,
            "by_label": {k: tidy(v) for k, v in sorted(by_label.items())},
            **({"by_slice": {k: tidy(v) for k, v in sorted(by_slice.items())}} if by_slice else {}),
            "labels_given_instead": dict(given.most_common(10)), "examples": dict(examples)}


def words(r: dict) -> str:
    n = max(1, r["key_spans"])
    lines = [f"{r['key_spans']} key spans in {r['objects']} objects"]
    lines += [f"  {k:<12} {r[k]:>4}  {100 * r[k] / n:5.1f}%" for k in KINDS]
    lines.append(f"  extra predicted spans: {r['extra']} (and {r['extra_in_unlabelled_time']} where the key has no span)")
    if r["most_common_miss"]:
        lines.append(f"most common miss: {r['most_common_miss']}")
    for label, c in r["by_label"].items():
        lines.append(f"  {label}: " + ", ".join(f"{k} {c[k]}" for k in KINDS if c[k]) + f" of {c['key_spans']}")
    for name, c in (r.get("by_slice") or {}).items():
        lines.append(f"  slice {name}: " + ", ".join(f"{k} {c[k]}" for k in KINDS if c[k]) + f" of {c['key_spans']}")
    return "\n".join(lines)


def add_parser(sub) -> None:
    p = sub.add_parser("misses", help="what kind of mistakes span predictions make: wrong label, merged, split, boundary, missing")
    p.add_argument("key")
    p.add_argument("predictions")
    p.add_argument("--split", choices=["tuning", "heldout", "all"], default="tuning")
    p.add_argument("--slices", help="a JSON file {object id: slice name}: the same counts per slice")
    p.add_argument("--json", action="store_true")


def main(a) -> int:
    key = measure.load_key(a.key)
    preds = json.loads(Path(a.predictions).read_text())
    r = breakdown(key, preds, a.split, json.loads(Path(a.slices).read_text()) if a.slices else None)
    print(json.dumps(r, indent=1) if a.json else words(r))
    return 0
