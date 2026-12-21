"""Score what an extractor wrote against an answer key, for any extractor: spans, labels, values, presence.

    minipeek measure KEY.yaml PREDICTED.json [--baseline OTHER.json ...] [--primary span_f1] [--split heldout] [-o RESULT.json]
    minipeek measure KEY.yaml --namespace NS --collection C --match asset_id --label-field role     # what a run wrote
    minipeek measure --check RESULT.json                # compute it all again and compare

evaluations.py scores a retriever by the documents it ranks. This scores an extractor by the pieces it writes, one
answer key entry per object. The key says what to measure, so nothing here knows one task from another:

    dataset: scene-cuts
    version: 1
    truth: person                 # person (labels someone made), source (a fact read from the file) or model
    measures: [span_f1, boundary_error_mean_s]     # default: every measure the key has answers for
    primary: span_f1              # the one a winner is picked on, named before the first trial
    heldout_ids: [v7, v8]         # optional; without it the hash's third is held out, as in evaluate.py
    iou: 0.5                      # overlap over union at which two spans match
    tolerance_s: 0.5              # how far a cut may be from the key's
    number_tolerance: 0.0         # relative
    allow_overlap: false          # true when the task's spans may overlap (speakers, objects)
    objects:
      v1: {length: 31.2, spans: [{start: 0, end: 4.1, label: intro}, ...]}
      v2: {length: 12.0, windows: [{start: 1, end: 3, present: true}], values: {beats: 5}}

A prediction is {object id: {spans: [{start, end, label}], values: {name: value}}}, or a collection's documents.

Measures, over the objects together:
  span_f1, span_precision, span_recall   one-to-one matches at `iou`; labels are not looked at
  labelled_span_f1                       the same, and the labels must be equal
  cut_f1                                 the starts of every span but the first, matched one to one within tolerance_s
  boundary_error_mean_s, _median_s       seconds from each of the key's cuts to the nearest predicted one; an object with
                                         none predicted counts its whole length. Lower is better
  label_seconds                          share of the key's labelled seconds carrying the right label, each second once
  label_accuracy                         share of the key's labelled spans whose most overlapping piece has the label
  value_accuracy                         share of the key's values that are right (numbers within number_tolerance)
  presence_f1                            windows marked present or absent, against whether any piece overlaps them

A prediction that cannot be scored (a span outside 0 <= start < end <= length, or two that overlap when they may not)
is refused by name and scores as if the object were missing, which costs it: a bad output never raises a score. An
object with no prediction scores the same way and is listed in `missing`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from .evaluate import check_split, heldout_ids

LOWER = ("boundary_error_mean_s", "boundary_error_median_s")
SPAN = ("span_f1", "span_precision", "span_recall", "cut_f1", *LOWER)
LABEL = ("labelled_span_f1", "label_seconds", "label_accuracy")
MEASURES = (*SPAN, *LABEL, "value_accuracy", "presence_f1")
TRUTHS = ("person", "source", "model")
EPS = 0.05  # seconds two neighbours may share, or a span may pass the end, before it counts
KEY_FIELDS = {"dataset", "version", "truth", "measures", "primary", "heldout_ids", "iou", "tolerance_s",
              "number_tolerance", "allow_overlap", "objects", "description"}


class MeasureError(ValueError):
    pass


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _by_start(spans: list[dict]) -> list[dict]:
    return sorted(spans, key=lambda s: (s["start"], s["end"]))


def problems(pred: dict, length: float | None = None, allow_overlap: bool = False) -> list[str]:
    """Why a prediction cannot be scored; empty when it can."""
    out, good = [], []
    for s in pred.get("spans") or []:
        a, b = s.get("start"), s.get("end")
        if not (_num(a) and _num(b)):
            out.append(f"a span whose start or end is no finite number ({a!r}, {b!r})")
        elif not 0 <= a < b or (length is not None and b > length + EPS):
            out.append(f"span {a}-{b} is not inside 0 <= start < end" + (f" <= {length}" if length is not None else ""))
        else:
            good.append(s)
    if not allow_overlap:
        good = _by_start(good)
        out += [f"spans {a['start']}-{a['end']} and {b['start']}-{b['end']} overlap"
                for a, b in zip(good, good[1:]) if a["end"] > b["start"] + EPS]
    return out


def load_key(source: str | Path | dict) -> dict:
    """An answer key, checked: anything it says that is not understood is refused, never ignored."""
    key = dict(source) if isinstance(source, dict) else yaml.safe_load(Path(source).read_text())
    if not isinstance(key, dict) or not isinstance(key.get("objects"), dict) or not key["objects"]:
        raise MeasureError("an answer key is a mapping with a non-empty objects: {id: {...}}")
    unknown = sorted(set(key) - KEY_FIELDS)
    if unknown:
        raise MeasureError(f"unknown field(s) in the answer key: {', '.join(unknown)}")
    for f in ("dataset", "version", "truth"):
        if key.get(f) in (None, ""):
            raise MeasureError(f"the answer key needs {f}")
    if key["truth"] not in TRUTHS:
        raise MeasureError(f"truth is one of {', '.join(TRUTHS)}: who made the answers")
    key = {"iou": 0.5, "tolerance_s": 0.5, "number_tolerance": 0.0, "allow_overlap": False, **key,
           "objects": {str(k): v or {} for k, v in key["objects"].items()}}
    for oid, o in key["objects"].items():
        extra = sorted(set(o) - {"length", "spans", "windows", "values"})
        if extra:
            raise MeasureError(f"object {oid}: unknown field(s) {', '.join(extra)}")
        if o.get("length") is not None and not (_num(o["length"]) and o["length"] > 0):
            raise MeasureError(f"object {oid}: length is a positive number of seconds")
        bad = problems(o, o.get("length"), key["allow_overlap"]) + problems({"spans": o.get("windows")}, o.get("length"), True)
        if bad:
            raise MeasureError(f"object {oid}: the key itself cannot be scored against: {'; '.join(bad[:3])}")
        if any(not isinstance(w.get("present"), bool) for w in o.get("windows") or []):
            raise MeasureError(f"object {oid}: each window says present: true or false")
    can = _answerable(key)
    named = list(dict.fromkeys([*(key.get("measures") or []), *([key["primary"]] if key.get("primary") else [])]))
    for m in named:
        if m not in MEASURES:
            raise MeasureError(f"unknown measure {m!r}: choose from {', '.join(MEASURES)}")
        if m not in can:
            raise MeasureError(f"{m} has no answers in this key")
    key["measures"] = named if key.get("measures") else can
    if any(m in LOWER for m in key["measures"]) and any(o.get("length") is None for o in key["objects"].values() if o.get("spans")):
        raise MeasureError("a boundary error needs each object's length, which is what an object with no cut predicted costs")
    if key.get("heldout_ids") is not None:
        key["heldout_ids"] = [str(x) for x in key["heldout_ids"]]
        check_split(key["heldout_ids"], list(key["objects"]))
    return key


def _answerable(key: dict) -> list[str]:
    obj = key["objects"].values()
    spans = [o["spans"] for o in obj if o.get("spans")]
    out = list(SPAN[:3]) if spans else []
    if any(len(s) > 1 for s in spans):  # one span has no cut
        out += ["cut_f1", *(LOWER if all(o.get("length") is not None for o in obj if o.get("spans")) else ())]
    if any(x.get("label") is not None for s in spans for x in s):
        out += LABEL
    if any(o.get("values") for o in obj):
        out.append("value_accuracy")
    if any(w["present"] for o in obj for w in o.get("windows") or []):
        out.append("presence_f1")
    return out


def _overlap(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _iou(a: dict, b: dict) -> float:
    return _overlap(a, b) / (max(a["end"], b["end"]) - min(a["start"], b["start"]))


def _pairs(edges: list[list[int]], right: int) -> int:
    """The most one-to-one pairs, edges[i] being what left i may pair with. Taking the best pair first can use up the
    only partner of another, so paths are augmented."""
    owner: list[int | None] = [None] * right

    def place(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if owner[j] is None or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(place(i, set()) for i in range(len(edges)))


def cuts(spans: list[dict]) -> list[float]:
    return sorted({round(s["start"], 3) for s in _by_start(spans)[1:]})


def _prf(tp: int, n_pred: int, n_key: int) -> tuple[float, float, float]:
    p, r = (tp / n_pred if n_pred else 0.0), (tp / n_key if n_key else 0.0)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _label_seconds(want: list[dict], got: list[dict]) -> tuple[float, float]:
    right = total = 0.0
    for t in want:
        if t.get("label") is None:
            continue
        total += t["end"] - t["start"]
        at = t["start"]
        for p in _by_start([p for p in got if p.get("label") == t["label"]]):
            a, b = max(at, p["start"]), min(t["end"], p["end"])
            if b > a:
                right, at = right + b - a, b
    return right, total


def _same(got: Any, want: Any, tol: float) -> bool:
    if _num(want):
        return _num(got) and abs(got - want) <= tol * abs(want) + 1e-9
    return got is not None and got == want


def _compute(key: dict, ids: list[str], preds: dict) -> dict[str, float]:
    tp = tpl = n_p = n_t = ctp = cn_p = cn_t = l_ok = l_n = v_ok = v_n = w_tp = w_p = w_t = 0
    sec_ok = sec_n = 0.0
    errs: list[float] = []
    for oid in ids:
        o, p = key["objects"][oid], preds.get(oid) or {}
        want, got = o.get("spans") or [], p.get("spans") or []
        if "spans" in o:  # an object whose key says spans: [] is a true "nothing here"; one with no spans is unlabelled
            hits = [[j for j, g in enumerate(got) if _iou(t, g) >= key["iou"]] for t in want]
            tp += _pairs(hits, len(got))
            tpl += _pairs([[j for j in h if got[j].get("label") == t.get("label")] for t, h in zip(want, hits)], len(got))
            n_p, n_t = n_p + len(got), n_t + len(want)
            c_want, c_got = cuts(want), cuts(got)
            ctp += _pairs([[j for j, g in enumerate(c_got) if abs(c - g) <= key["tolerance_s"] + 1e-9] for c in c_want], len(c_got))
            cn_p, cn_t = cn_p + len(c_got), cn_t + len(c_want)
            errs += [min((abs(c - g) for g in c_got), default=o.get("length") or 0.0) for c in c_want]
            a, b = _label_seconds(want, got)
            sec_ok, sec_n = sec_ok + a, sec_n + b
            for t in (t for t in want if t.get("label") is not None):
                best = max(got, key=lambda g: _overlap(t, g), default=None)
                l_n += 1
                l_ok += best is not None and _overlap(t, best) > 0 and best.get("label") == t["label"]
        for name, v in (o.get("values") or {}).items():
            v_n += 1
            v_ok += _same((p.get("values") or {}).get(name), v, key["number_tolerance"])
        for w in o.get("windows") or []:
            seen = any(_overlap(w, g) > 0 for g in got)
            w_p, w_t, w_tp = w_p + seen, w_t + w["present"], w_tp + (seen and w["present"])
    p, r, f = _prf(tp, n_p, n_t)
    out = {"span_f1": f, "span_precision": p, "span_recall": r, "labelled_span_f1": _prf(tpl, n_p, n_t)[2]}
    if cn_t:
        out["cut_f1"] = _prf(ctp, cn_p, cn_t)[2]
        out["boundary_error_mean_s"], out["boundary_error_median_s"] = statistics.mean(errs), statistics.median(errs)
    if sec_n:
        out["label_seconds"], out["label_accuracy"] = sec_ok / sec_n, l_ok / l_n
    if v_n:
        out["value_accuracy"] = v_ok / v_n
    if w_t:
        out["presence_f1"] = _prf(w_tp, w_p, w_t)[2]
    return {m: round(out[m], 4) for m in key["measures"] if m in out}


def split_ids(key: dict, split: str) -> list[str]:
    if split not in ("all", "tuning", "heldout"):
        raise MeasureError("split is all, tuning or heldout")
    ids = sorted(key["objects"])
    held = set(key["heldout_ids"]) if key.get("heldout_ids") else heldout_ids(str(key["dataset"]), ids)
    return ids if split == "all" else [i for i in ids if (i in held) == (split == "heldout")]


def score(key: dict, predicted: dict, split: str = "all") -> dict:
    """{measures, objects, missing, refused, per_object} for one set of predictions; `key` comes from load_key."""
    ids = split_ids(key, split)
    if not ids:
        raise MeasureError(f"the {split} split holds no object")
    predicted = {str(k): v or {} for k, v in predicted.items()}
    if not set(ids) & set(predicted):
        raise MeasureError(f"no prediction is for any of the {len(ids)} objects scored; the key's ids look like {ids[0]!r}"
                           + (f" and the predictions' like {sorted(predicted)[0]!r}" if predicted else ""))
    refused = {i: why for i in ids if i in predicted
               and (why := problems(predicted[i], key["objects"][i].get("length"), key["allow_overlap"]))}
    good = {i: predicted[i] for i in ids if i in predicted and i not in refused}
    return {"measures": _compute(key, ids, good), "objects": len(ids), "missing": [i for i in ids if i not in predicted],
            "refused": refused, "per_object": {i: _compute(key, [i], good) for i in ids}}


def better(measure: str, a: float, b: float) -> bool:
    return a < b if measure in LOWER else a > b


def verdict(measure: str, candidate: dict, baselines: dict[str, dict]) -> dict:
    """Whether the candidate beats every baseline on `measure`. A tie is not a win, nor is a run with anything refused."""
    got = candidate["measures"][measure]
    against = {n: s["measures"][measure] for n, s in baselines.items()}
    return {"measure": measure, "score": got, "baselines": against, "refused": len(candidate["refused"]),
            "wins": bool(against) and not candidate["refused"] and all(better(measure, got, b) for b in against.values())}


def from_documents(docs: list[dict], match: str, start: str = "start_time", end: str = "end_time",
                   label: str | None = None, values: list[str] | None = None) -> dict:
    """A collection's documents as predictions, by the field that holds the key's object id."""
    from .filters import get

    out: dict[str, dict] = {}
    for d in docs:
        oid = get(d, match)
        if oid is None:
            continue
        o = out.setdefault(str(oid), {"spans": [], "values": {}})
        a, b = get(d, start), get(d, end)
        if a is not None or b is not None:
            o["spans"].append({"start": a, "end": b, **({"label": get(d, label)} if label else {})})
        for v in values or []:
            if (x := get(d, v)) is not None:
                if v in o["values"] and o["values"][v] != x:
                    raise MeasureError(f"object {oid} has two values for {v}: {o['values'][v]!r} and {x!r}")
                o["values"][v] = x
    if not out:
        raise MeasureError(f"none of the {len(docs)} documents has the match field {match!r}")
    return out


def _sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def run(key: dict, predicted: dict, baselines: dict[str, dict] | None = None, primary: str | None = None,
        split: str = "all", candidate: str = "candidate", revision: int | None = None) -> dict:
    """One trial's result: every score, the verdict on the primary measure, and all it was computed from, so `check`
    can compute it again."""
    primary = primary or key.get("primary") or key["measures"][0]
    if primary not in key["measures"]:
        raise MeasureError(f"{primary} is not one of the key's measures ({', '.join(key['measures'])})")
    baselines = baselines or {}
    if candidate in baselines:
        raise MeasureError(f"a baseline is also named {candidate!r}")
    mine, theirs = score(key, predicted, split), {n: score(key, p, split) for n, p in baselines.items()}
    return {"dataset": key["dataset"], "version": key["version"], "truth": key["truth"], "split": split,
            "candidate": candidate, "revision": revision, "date": dt.date.today().isoformat(), **mine,
            "baselines": theirs, "verdict": verdict(primary, mine, theirs), "key_sha256": _sha(key),
            "inputs": {"key": key, "predicted": predicted, "baselines": baselines}}


def check(result: dict) -> list[str]:
    """What differs when a saved result is computed again from the inputs it kept; empty when nothing does."""
    i = result["inputs"]
    again = run(load_key(i["key"]), i["predicted"], i["baselines"], result["verdict"]["measure"], result["split"],
                result["candidate"], result["revision"])
    return [k for k in again if k != "date" and json.loads(json.dumps(again[k])) != result.get(k)]


def evidence(result: dict, source: str) -> dict:
    """The item a registry record's `evidence.items` takes (Mixpeek's EvidenceItem), from a held-out result. The dataset
    is named with its version. The best baseline is the one named. What the run cost has no field there: it stays in the
    record's approval."""
    if result["split"] != "heldout":
        raise MeasureError("a record's evidence is a held-out score: measure with --split heldout")
    if result["truth"] == "model":
        raise MeasureError("a model wrote these answers; a record's evidence needs a person's labels or a fact of the source")
    if result["refused"]:
        raise MeasureError(f"{len(result['refused'])} prediction(s) were refused; evidence needs a run with none")
    if wrong := check(result):
        raise MeasureError(f"the result does not compute again ({', '.join(wrong)})")
    v = result["verdict"]
    item = {"dataset": f"{result['dataset']}@{result['version']}", "metric": v["measure"], "score": v["score"],
            "held_out": True, "date": result["date"], "source": source, "n_queries": result["objects"]}
    if v["baselines"]:
        pick = min if v["measure"] in LOWER else max
        name = pick(v["baselines"], key=v["baselines"].get)
        item.update(baseline=name, baseline_score=v["baselines"][name])
    return item


def add_evidence(record: str | Path, item: dict) -> None:
    """Add the item to a record's YAML, leaving every other line as it is. One already there is not added twice."""
    import os

    p = Path(record)
    text = p.read_text()
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise MeasureError(f"{p} is not a record")
    have = doc.get("evidence") or {}
    if item in json.loads(json.dumps(have.get("items") or [], default=str)):
        return
    lines, start = text.splitlines(), None
    for i, ln in enumerate(lines):
        if ln.startswith("evidence:"):
            start = i
    block = {"evidence": {"items": [*json.loads(json.dumps(have.get("items") or [], default=str)), item]}}
    new = yaml.safe_dump(block, sort_keys=False, allow_unicode=True, width=1000).splitlines()
    if start is None:
        lines += new
    else:
        end = next((j for j in range(start + 1, len(lines)) if lines[j].strip() and lines[j][0] not in " \t-#"), len(lines))
        # the block's last own line: blank lines and comments after it belong to what follows
        stop = 1 + max(j for j in range(start, end) if j == start or lines[j].strip() and lines[j][0] in " \t-")
        lines[start:stop] = new
    out = "\n".join(lines) + "\n"
    want = {**doc, **block}
    if json.dumps(yaml.safe_load(out), sort_keys=True, default=str) != json.dumps(want, sort_keys=True, default=str):
        raise MeasureError(f"{p}: could not add the evidence without changing something else; add it by hand")
    tmp = p.with_name(p.name + ".new")
    tmp.write_text(out)
    os.replace(tmp, p)
