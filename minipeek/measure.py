"""Score what an extractor wrote against an answer key, for any extractor: spans, labels, values, presence.

    minipeek measure KEY.yaml PREDICTED.json [--baseline OTHER.json ...] [--primary span_f1] [--split heldout] [-o RESULT.json]
    minipeek measure KEY.yaml --namespace NS --collection C --match asset_id --label-field role     # what a run wrote
    minipeek measure --check RESULT.json                # compute it all again and compare
    minipeek measure --freeze KEY.yaml                  # before the first trial: the answers are final

evaluations.py scores a retriever by the documents it ranks. This scores an extractor by the pieces it writes, one
answer key entry per object. The key says what to measure, so nothing here knows one task from another:

    dataset: scene-cuts
    version: 1
    truth: person                 # person (labels someone made), source (a fact read from the file) or model
    labelled_by: reviewer-1       # optional; who made a person's labels (`minipeek annotate` writes it)
    labelling:                    # truth: model only, and needed before a model's labels may score a publication
      model: <model id>           # the model that labelled
      family: <family>            # its family: a candidate of the same family is reported as not independent
      prompt_version: v3          # the labelling prompt's version (prompt_sha256 optional)
      passes: 2                   # independent labelling passes, 2 or more
      agreement: {roles: 0.94}    # the passes' agreement per label list, 0 to 1
      resolved_by: <how>          # optional: how the passes' disagreements were settled
    measures: [span_f1, boundary_error_mean_s]     # default: every measure the key has answers for
    primary: span_f1              # the one a winner is picked on, named before the first trial; never one in seconds
    heldout_ids: [v7, v8]         # optional; without it the hash's third is held out, as in evaluate.py
    iou: 0.5                      # overlap over union at which two spans match
    tolerance_s: 0.5              # how far a cut may be from the key's
    number_tolerance: 0.0         # relative
    # an object may add within: {value name: absolute tolerance}, e.g. half of its own frame in seconds
    allow_overlap: false          # true when the task's spans may overlap (speakers, objects); across_labels: only spans of
                                  # different labels may overlap, two of one label may not
    use: publish                  # explore when the data's licence forbids commercial use: it can never feed score.yaml.
                                  # proxy (answers that stand in for the real ones) and fixture (made-up test data)
                                  # can never feed it either, and `minipeek choose` calls a win on them a win on proxy
    licence: cc-by-4.0            # the data's licence, as `minipeek dataset` recorded it
    objects:
      v1: {length: 31.2, spans: [{start: 0, end: 4.1, label: intro}, ...]}
      v2: {length: 12.0, windows: [{start: 1, end: 3, present: true}], values: {beats: 5}}
      v3: {source: film-9, text: "what is said"}      # source: the file it was cut from, when several share one
      v4: {source: film-9-cutdown, family: film-9, ...}  # family: the wider group (footage, project, translation,
                                                      # paraphrase) a source belongs to; groups by it when given

Declared folds and a development-only key (no blind test), as a coordinator freezes them:

    test: null                    # no blind test exists: development folds only; every final-score path refuses
    links: [[family-05, family-06]]   # families that are one independent group (a shared template, footage, script)
    objects:
      a1: {family: family-01, fold: fold-1, ...}
      a2: {family: family-01, fold: fold-1, retired: true, ...}   # exposed earlier: diagnostic, never trained on

An object's group is its family's linked group, else its family, else its source, else itself: the unit of splitting,
folding, counting sources and resampling. With folds declared, every object names one, every group sits in one fold,
and a fitted step scores a fold only with a model trained on the other folds' development objects. A retired object is
never in training or a final score; `split diagnostic` scores it apart.

Every object of one group (its family, else its source, else itself) sits on one side of the split. A heldout_ids that
puts a group on both sides is refused, and the hash split holds out whole groups (for a key with no sources or
families, the same third as before).

A prediction is {object id: {spans: [{start, end, label, text}], values: {name: value}, text: "..."}}, or a collection's
documents. Without a text of its own, its spans' texts are joined in time order. An empty answer is {}: an object that
is not there at all counts as failed.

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
  span_f2, presence_f2                   F-beta at beta 2 from the same counts: recall weighs four times precision.
                                         Scored only when the key names them, so a key that does not keeps its
                                         measures and its hash
  word_accuracy                          1 minus the word error rate, never below 0: lowercase, punctuation out, a hyphen a
                                         space, numbers as written. word_errors counts each kind

A winner is not picked on those totals. Each object also gets its own score (`per_object`), and the candidate wins only
when the lower end of the 95% interval of the paired difference, drawing whole sources, is above zero against every
baseline: Mixpeek's rule for publishing an extractor (shared/plugins/bar.py). Anything less is a tie.

A prediction that cannot be scored (a span outside 0 <= start < end <= length, or two that overlap when they may not)
is refused by name and scores as if the object were missing, which costs it: a bad output never raises a score. An
object with no prediction scores the same way and is listed in `missing`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
import re
import statistics
import unicodedata
from pathlib import Path
from typing import Any

import yaml

from .evaluate import check_split, heldout_ids

LOWER = ("boundary_error_mean_s", "boundary_error_median_s")
SPAN = ("span_f1", "span_precision", "span_recall", "cut_f1", *LOWER)
LABEL = ("labelled_span_f1", "label_seconds", "label_accuracy")
# scored when a key names them in measures or primary, never by default: a key that does not name them keeps its
# measures, and so its hash, which a frozen key is checked against
F2 = {"span_f2": "span_f1", "presence_f2": "presence_f1"}
MEASURES = (*SPAN, *LABEL, "value_accuracy", "presence_f1", "word_accuracy", *F2)
TRUTHS = ("person", "source", "model")
LABELLING = {"model", "family", "prompt_version", "prompt_sha256", "passes", "agreement", "resolved_by", "labelled_at"}
#: the basis a declared model-labelled key's score.yaml names, the word Mixpeek's publishing check reads for a model's
#: frozen, multi-pass labels; the labelling detail goes beside it in test.labelling
MODEL_BASIS = "model_labels"
MODEL_BASIS_WORDS = "labelled by a model, not checked by a person"
USES = ("publish", "explore", "proxy", "fixture", "built_test", "synthetic")  # publish, built_test, synthetic score one
#: made-up data built to be representative of inputs that cannot be read yet (no access): it scores under its own
#: basis, with how it was made beside it, and is never shown as real or as a person's labels. A real key replaces it.
SYNTHETIC_BASIS = "synthetic_data"
SYNTHETIC_BASIS_WORDS = "made-up data built to be representative, not real and not labelled by a person"
MADE_UP = {"how", "by", "made_at", "generator", "generator_sha256", "represents"}
#: a key whose inputs were built so their answers are known (a clip cut at a set second, a list written to test a
#: rule): it scores a publication under its own basis, the word Mixpeek's publishing check reads, never as a source fact
BUILT_BASIS = "built_test"
BUILT_BASIS_WORDS = "a test built so its answers are known, not real data"
EPS = 0.05  # seconds two neighbours may share, or a span may pass the end, before it counts
KEY_FIELDS = {"development_of", "links", "test", "made_up", "dataset", "version", "truth", "measures", "primary", "heldout_ids", "iou", "tolerance_s",
              "number_tolerance", "allow_overlap", "objects", "description", "use", "licence", "labelled_by", "labelling"}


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
    if allow_overlap is not True:
        kinds: dict = {}
        for s in good:
            kinds.setdefault(s.get("label") if allow_overlap == "across_labels" else None, []).append(s)
        for group in kinds.values():
            group = _by_start(group)
            out += [f"spans {a['start']}-{a['end']} and {b['start']}-{b['end']} overlap"
                    + (f" (both {a.get('label')})" if allow_overlap == "across_labels" else "")
                    for a, b in zip(group, group[1:]) if a["end"] > b["start"] + EPS]
    return out


def _check_labelling(key: dict) -> None:
    lab = key["labelling"]
    if key["truth"] != "model":
        raise MeasureError("labelling: describes a model's labels; this key's truth is " + str(key["truth"]))
    if not isinstance(lab, dict):
        raise MeasureError("labelling: is a mapping (model, family, prompt_version, passes, agreement)")
    if extra := sorted(set(lab) - LABELLING):
        raise MeasureError(f"labelling: unknown field(s) {', '.join(extra)}")
    for f in ("model", "family", "prompt_version"):
        if not isinstance(lab.get(f), str) or not lab[f].strip():
            raise MeasureError(f"labelling.{f} is needed: the {f.replace('_', ' ')} the labels came from")
    if isinstance(lab.get("passes"), bool) or not isinstance(lab.get("passes"), int) or lab["passes"] < 2:
        raise MeasureError("labelling.passes is the number of independent labelling passes, 2 or more")
    agree = lab.get("agreement")
    if not isinstance(agree, dict) or not agree or any(not _num(v) or not 0 <= v <= 1 for v in agree.values()):
        raise MeasureError("labelling.agreement gives the passes' agreement for each label list, a number from 0 to 1")


def model_labelled(key: dict) -> bool:
    """A key whose answers a model labelled, declared: which model, its family, the prompt version, two or more passes and
    their agreement. Such a key may score a publication, and everything that shows the score says a model labelled it."""
    return key.get("truth") == "model" and isinstance(key.get("labelling"), dict)


def basis_words(key: dict) -> str:
    """How a listing names a key's truth. A model's labels are never called a person's or exact."""
    if model_labelled(key):
        lab = key["labelling"]
        agree = ", ".join(f"{k} {v:.2f}" for k, v in lab["agreement"].items())
        return (f"labels the model {lab['model']} made in {lab['passes']} independent passes (prompt {lab['prompt_version']}; "
                f"agreement {agree}), not a person's")
    if key.get("use") == "built_test":
        return BUILT_BASIS_WORDS
    if key.get("use") == "synthetic":
        return SYNTHETIC_BASIS_WORDS
    return {"person": "a person's labels", "source": "a fact in the source",
            "model": "a model's labels, a stand-in for truth"}[key["truth"]]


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
    if "labelling" in key:
        _check_labelling(key)
    if key.get("use", "publish") not in USES:
        raise MeasureError("use is publish, explore for data whose licence forbids commercial use, proxy for answers "
                           "that stand in for the real ones, fixture for made-up test data, or built_test for inputs "
                           "built so their answers are known")
    if key.get("use") == "synthetic":
        mu = key.get("made_up")
        if not isinstance(mu, dict) or not str(mu.get("how") or "").strip():
            raise MeasureError("a key of made-up data (use: synthetic) says how it was made: made_up: {how: ..., by, made_at, "
                               "generator, represents}")
        if extra := sorted(set(mu) - MADE_UP):
            raise MeasureError(f"made_up: unknown field(s) {', '.join(extra)}; it takes {', '.join(sorted(MADE_UP))}")
    elif "made_up" in key:
        raise MeasureError("made_up describes a key of made-up data: mark it use: synthetic")
    if key.get("use") == "built_test" and key["truth"] == "model":
        raise MeasureError("a built test's answers are known by how it was built: its truth is source or person")
    if key.get("allow_overlap", False) not in (True, False, "across_labels"):
        raise MeasureError("allow_overlap is true, false or across_labels")
    key = {"iou": 0.5, "tolerance_s": 0.5, "number_tolerance": 0.0, "allow_overlap": False, **key,
           "objects": {str(k): v or {} for k, v in key["objects"].items()}}
    for oid, o in key["objects"].items():
        extra = sorted(set(o) - {"length", "spans", "windows", "values", "within", "text", "source", "family", "fold",
                                 "retired"})
        if extra:
            raise MeasureError(f"object {oid}: unknown field(s) {', '.join(extra)}")
        if o.get("length") is not None and not (_num(o["length"]) and o["length"] > 0):
            raise MeasureError(f"object {oid}: length is a positive number of seconds")
        bad = problems(o, o.get("length"), key["allow_overlap"]) + problems({"spans": o.get("windows")}, o.get("length"), True)
        if bad:
            raise MeasureError(f"object {oid}: the key itself cannot be scored against: {'; '.join(bad[:3])}")
        if any(not isinstance(w.get("present"), bool) for w in o.get("windows") or []):
            raise MeasureError(f"object {oid}: each window says present: true or false")
        within = o.get("within") or {}
        if not isinstance(within, dict) or any(n not in (o.get("values") or {}) or not _num(t) or t < 0 for n, t in within.items()):
            raise MeasureError(f"object {oid}: within maps a value it has to a tolerance of 0 or more")
        if o.get("text") is not None and not isinstance(o["text"], str):
            raise MeasureError(f"object {oid}: text is a string")
        if "/" in str(o.get("source") or oid) or "/" in str(o.get("family") or ""):
            raise MeasureError(f"object {oid}: its source and family ({o.get('source') or oid}, {o.get('family')}) may "
                               "not hold a slash")
    can = _answerable(key)
    named = list(dict.fromkeys([*(key.get("measures") or []), *([key["primary"]] if key.get("primary") else [])]))
    for m in named:
        if m not in MEASURES:
            raise MeasureError(f"unknown measure {m!r}: choose from {', '.join(MEASURES)}")
        if m not in can and F2.get(m) not in can:
            raise MeasureError(f"{m} has no answers in this key")
    if key.get("primary") in LOWER:
        raise MeasureError(f"{key['primary']} is in seconds, and a winner is picked on a score from 0 to 1")
    key["measures"] = named if key.get("measures") else [*can, *(m for m in named if m in F2)]
    if any(m in LOWER for m in key["measures"]) and any(o.get("length") is None for o in key["objects"].values() if o.get("spans")):
        raise MeasureError("a boundary error needs each object's length, which is what an object with no cut predicted costs")
    if "test" in key and key["test"] is not None:
        raise MeasureError("test is null (no blind test exists) or absent; a blind test is named by heldout_ids")
    if "test" in key and key.get("heldout_ids"):
        raise MeasureError("test: null says no blind test exists, and heldout_ids names one: the key contradicts itself")
    if key.get("heldout_ids") is not None:
        key["heldout_ids"] = [str(x) for x in key["heldout_ids"]]
        check_split(key["heldout_ids"], list(key["objects"]))
    _check_links(key)
    _check_folds(key)
    check_groups(key)
    return key


def no_blind_test(key: dict) -> bool:
    return "test" in key and key["test"] is None


def _check_links(key: dict) -> None:
    links = key.get("links")
    if links is None:
        return
    fams = {str(o["family"]) for o in key["objects"].values() if o.get("family")}
    if not isinstance(links, list) or any(not isinstance(g, list) or len(g) < 2 for g in links):
        raise MeasureError("links is a list of family lists, each naming two or more families that are one group")
    seen: set[str] = set()
    for g in links:
        for f in map(str, g):
            if f not in fams:
                raise MeasureError(f"links names family {f}, which no object of the key belongs to")
            if f in seen:
                raise MeasureError(f"family {f} is in two links: merge them into one")
            seen.add(f)


def _check_folds(key: dict) -> None:
    objs = key["objects"]
    for oid, o in objs.items():
        if "retired" in o and not isinstance(o["retired"], bool):
            raise MeasureError(f"object {oid}: retired is true or false")
        if o.get("fold") is not None and ("/" in str(o["fold"]) or not str(o["fold"]).strip()):
            raise MeasureError(f"object {oid}: fold is a name with no slash")
    named = [i for i, o in objs.items() if o.get("fold") is not None]
    if not named:
        return
    if lost := sorted(set(objs) - set(named)):
        raise MeasureError(f"folds are declared, and {len(lost)} object(s) name none: {', '.join(lost[:10])}")
    where: dict[str, set[str]] = {}
    for i in objs:
        where.setdefault(group_of(key, i), set()).add(str(objs[i]["fold"]))
    if split := sorted(g for g, f in where.items() if len(f) > 1):
        raise MeasureError(f"{len(split)} group(s) span more than one fold, so a fold is scored by a model trained on "
                           f"its siblings: " + "; ".join(f"{g} in {', '.join(sorted(where[g]))}" for g in split[:5]))
    if len({str(o["fold"]) for o in objs.values()}) < 2:
        raise MeasureError("folds are declared and every object is in one: nothing could be trained for it")
    held = heldout_set(key)
    if bad := sorted(i for i in held if objs[i].get("retired")):
        raise MeasureError(f"retired object(s) are in the blind test: {', '.join(bad[:10])}; an exposed object is "
                           "diagnostic only")


def fold_of(key: dict, oid: str) -> str | None:
    f = key["objects"][oid].get("fold")
    return None if f is None else str(f)


def folds(key: dict) -> dict[str, list[str]]:
    """{fold: its development objects (not retired, not held out)}, when the key declares folds."""
    held = heldout_set(key)
    out: dict[str, list[str]] = {}
    for i in sorted(key["objects"]):
        o = key["objects"][i]
        if o.get("fold") is not None and not o.get("retired") and i not in held:
            out.setdefault(str(o["fold"]), []).append(i)
    return out


def check_training(key: dict, fold: str | None, train_ids) -> None:
    """Refuse, before anything runs, a training set that is not eligible to score `fold` (or, with fold None, to
    train at all): an unknown, held-out or retired object, an object of that fold, or one sharing a group with it."""
    objs, held = key["objects"], heldout_set(key)
    train = [str(i) for i in train_ids]
    if unknown := sorted(set(train) - set(objs)):
        raise MeasureError(f"{len(unknown)} training row(s) are no object of the key: {', '.join(unknown[:5])}")
    if leak := sorted(set(train) & held):
        raise MeasureError(f"{len(leak)} training row(s) are in the blind test: {', '.join(leak[:5])}")
    if old := sorted(i for i in train if objs[i].get("retired")):
        raise MeasureError(f"{len(old)} training row(s) are retired (exposed, diagnostic only): {', '.join(old[:5])}")
    if fold is None:
        return
    mine = [i for i in objs if fold_of(key, i) == str(fold)]
    if not mine:
        raise MeasureError(f"the key has no fold {fold}")
    if same := sorted(i for i in train if fold_of(key, i) == str(fold)):
        raise MeasureError(f"{len(same)} training row(s) are in fold {fold}, the fold being scored: {', '.join(same[:5])}")
    groups = {group_of(key, i) for i in mine}
    if sib := sorted(i for i in train if group_of(key, i) in groups):
        raise MeasureError(f"{len(sib)} training row(s) share a group with fold {fold}: {', '.join(sib[:5])}")


def apply_split(key: dict, manifest: dict, links: list[list[str]] | None = None) -> dict:
    """The key with a coordinator's split written in: folds, retired objects, test, links. The manifest is
    {folds: {name: {families: [...], objects: [...]}}, retired: [...], test: null | [ids], links: [[...]]}
    (development_folds, ads and retired_old_test are read as folds, objects and retired). Refused when it and the key
    disagree: an object in two folds or none, a fold's family that is not its objects' family, an unknown id."""
    folds_ = manifest.get("folds") or manifest.get("development_folds")
    if not isinstance(folds_, dict) or not folds_:
        raise MeasureError("the split manifest names no folds")
    objs = {k: dict(v or {}) for k, v in key["objects"].items()}
    seen: dict[str, str] = {}
    for name, f in folds_.items():
        members = [str(x) for x in (f.get("objects") or f.get("ads") or [])]
        fams = {str(x) for x in f.get("families") or []}
        for i in members:
            if i not in objs:
                raise MeasureError(f"fold {name} names {i}, which is no object of the key")
            if i in seen:
                raise MeasureError(f"{i} is in fold {seen[i]} and fold {name}")
            seen[i] = name
            fam = objs[i].get("family")
            if fams and str(fam) not in fams:
                raise MeasureError(f"the manifest puts {i} (family {fam} in the key) in fold {name}, whose families "
                                   f"are {', '.join(sorted(fams))}: the key and the manifest disagree")
            objs[i]["fold"] = name
    if lost := sorted(set(objs) - set(seen)):
        raise MeasureError(f"{len(lost)} object(s) of the key are in no fold of the manifest: {', '.join(lost[:10])}")
    retired = [str(x) for x in (manifest.get("retired") or manifest.get("retired_old_test") or [])]
    if unknown := sorted(set(retired) - set(objs)):
        raise MeasureError(f"the manifest retires {', '.join(unknown[:5])}, which the key does not hold")
    for i in retired:
        objs[i]["retired"] = True
    out = {k: v for k, v in key.items() if k not in ("objects", "heldout_ids", "test", "links")}
    out["objects"] = objs
    test = manifest.get("test", "absent")
    if test is None:
        out["test"] = None
    elif isinstance(test, list):
        out["heldout_ids"] = [str(x) for x in test]
    elif test != "absent":
        raise MeasureError("the manifest's test is null or a list of object ids")
    if links := links if links is not None else manifest.get("links"):
        out["links"] = [[str(x) for x in g] for g in links]
    return out


def group_of(key: dict, oid: str) -> str:
    """The independent group an object is split, folded, counted and bootstrapped by: its family's linked group (the
    linked families joined by +), else its family, else its source, else itself."""
    o = key["objects"][oid]
    fam = o.get("family")
    if fam is not None:
        for g in key.get("links") or []:
            if str(fam) in map(str, g):
                return "+".join(sorted(map(str, g)))
    return str(fam or o.get("source") or oid)


def heldout_set(key: dict) -> set[str]:
    """The held-out objects: heldout_ids when the key names them, else whole groups picked by the hash (a third of the
    groups; with no sources or families that is the same third of the objects evaluate.py picks)."""
    if no_blind_test(key):
        return set()
    if key.get("heldout_ids"):
        return set(key["heldout_ids"])
    ids = sorted(key["objects"])
    groups = {i: group_of(key, i) for i in ids}
    if all(g == i for i, g in groups.items()):
        return heldout_ids(str(key["dataset"]), ids)
    held = heldout_ids(str(key["dataset"]), sorted(set(groups.values())))
    if len(held) >= len(set(groups.values())):  # one group: nothing could be tuned on
        raise MeasureError("every object is in one source group, so no split can keep the held-out ones unseen; give "
                           "the objects their own sources, or more sources")
    return {i for i in ids if groups[i] in held}


def check_groups(key: dict) -> None:
    """Refuse a split that puts one source group on both sides: a held-out object whose sibling (another cut of the
    same footage, a translation, a paraphrase) was tuned on is not unseen."""
    held = heldout_set(key)
    sides: dict[str, set[bool]] = {}
    for i in key["objects"]:
        sides.setdefault(group_of(key, i), set()).add(i in held)
    both = sorted(g for g, s in sides.items() if len(s) == 2)
    if both:
        raise MeasureError(f"{len(both)} source group(s) are on both sides of the split, so the held-out objects are not "
                           f"unseen: {', '.join(both[:10])}{' ...' if len(both) > 10 else ''}. Name whole groups in "
                           "heldout_ids (or leave it out and the hash holds out whole groups)")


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
    if any(words(o.get("text")) for o in obj):
        out.append("word_accuracy")
    return out


def words(text: str | None) -> list[str]:
    text = re.sub(r"[-\u2010-\u2015/]", " ", unicodedata.normalize("NFKC", text or "").lower())
    text = re.sub(r"(?<=\d)([.,])(?=\d)|[^\w\s]|_", lambda m: m.group(1) or "", text)
    return text.split()


def word_errors(want: list[str], got: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of the alignment with the fewest errors."""
    row = [(j, 0, 0, j) for j in range(len(got) + 1)]  # total, substitutions, deletions, insertions
    for i, w in enumerate(want, 1):
        prev, row = row, [(i, 0, i, 0)]
        for j, g in enumerate(got, 1):
            t, s, d, n = prev[j - 1]
            best = (t, s, d, n) if w == g else (t + 1, s + 1, d, n)
            t, s, d, n = prev[j]
            best = min(best, (t + 1, s, d + 1, n))
            t, s, d, n = row[j - 1]
            row.append(min(best, (t + 1, s, d, n + 1)))
    return row[-1][1:]


def _text(p: dict) -> str:
    if p.get("text") is not None:
        return str(p["text"])
    return " ".join(str(s["text"]) for s in _by_start(p.get("spans") or []) if s.get("text"))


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


def _prf(tp: int, n_pred: int, n_key: int, beta: float = 1.0) -> tuple[float, float, float]:
    """(precision, recall, F-beta). Beta 1 is F1; beta 2 weighs recall four times precision."""
    p, r = (tp / n_pred if n_pred else 0.0), (tp / n_key if n_key else 0.0)
    b2 = beta * beta
    return p, r, ((1 + b2) * p * r / (b2 * p + r) if p + r else 0.0)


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
    tp = tpl = n_p = n_t = ctp = cn_p = cn_t = l_ok = l_n = v_ok = v_n = w_tp = w_p = w_t = e_n = e_t = 0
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
            got_v, near = (p.get("values") or {}).get(name), (o.get("within") or {}).get(name)
            v_ok += (_num(got_v) and abs(got_v - v) <= near + 1e-9) if near is not None else _same(got_v, v, key["number_tolerance"])
        for w in o.get("windows") or []:
            seen = any(_overlap(w, g) > 0 for g in got)
            w_p, w_t, w_tp = w_p + seen, w_t + w["present"], w_tp + (seen and w["present"])
        if o.get("text") is not None and "word_accuracy" in key["measures"]:
            ref = words(o["text"])
            e_t, e_n = e_t + sum(word_errors(ref, words(_text(p)))), e_n + len(ref)
    p, r, f = _prf(tp, n_p, n_t)
    out = {"span_f1": f, "span_precision": p, "span_recall": r, "labelled_span_f1": _prf(tpl, n_p, n_t)[2],
           "span_f2": _prf(tp, n_p, n_t, 2)[2]}
    if cn_t:
        out["cut_f1"] = _prf(ctp, cn_p, cn_t)[2]
        out["boundary_error_mean_s"], out["boundary_error_median_s"] = statistics.mean(errs), statistics.median(errs)
    if sec_n:
        out["label_seconds"], out["label_accuracy"] = sec_ok / sec_n, l_ok / l_n
    if v_n:
        out["value_accuracy"] = v_ok / v_n
    if w_t:
        out["presence_f1"], out["presence_f2"] = _prf(w_tp, w_p, w_t)[2], _prf(w_tp, w_p, w_t, 2)[2]
    if e_n:
        out["word_accuracy"] = max(0.0, 1 - e_t / e_n)
    return {m: out[m] for m in key["measures"] if m in out}


def _one(key: dict, oid: str, pred: dict | None) -> dict[str, float]:
    """One object's own score on each measure its key entry answers, whatever was predicted, so two candidates always
    have the same items. Where the answer is "nothing here", predicting nothing is right (1) and anything else wrong
    (0); an object that is missing or refused is 0."""
    o, got = key["objects"][oid], (pred or {}).get("spans") or []
    pooled = _compute(key, [oid], {oid: pred or {}})
    out = {}
    for m in key["measures"]:
        if m in LOWER:
            if not (o.get("spans") and cuts(o["spans"])):
                continue
        elif m in ("label_seconds", "label_accuracy"):
            if not any(s.get("label") is not None for s in o.get("spans") or []):
                continue
        elif m in SPAN or m in ("labelled_span_f1", "span_f2"):
            if o.get("spans") is None:
                continue
            here = cuts if m == "cut_f1" else list
            if not here(o["spans"]):
                pooled[m] = float(not here(got))
        elif m in ("presence_f1", "presence_f2"):
            if not o.get("windows"):
                continue
            if not any(w["present"] for w in o["windows"]):
                pooled[m] = float(not any(_overlap(w, g) > 0 for w in o["windows"] for g in got))
        elif m == "value_accuracy":
            if not o.get("values"):
                continue
        elif o.get("text") is None:
            continue
        elif not words(o["text"]):
            pooled[m] = float(not words(_text(pred or {})))
        out[m] = pooled[m] if pred is not None or m in LOWER else 0.0
    return out


def split_ids(key: dict, split: str) -> list[str]:
    """all, tuning (development objects: not held out, not retired), heldout (the blind test; refused when the key
    says test: null, so no final score can be made without one) or diagnostic (retired objects)."""
    if split not in ("all", "tuning", "heldout", "diagnostic"):
        raise MeasureError("split is all, tuning, heldout or diagnostic")
    ids = sorted(key["objects"])
    if split == "heldout" and no_blind_test(key):
        raise MeasureError(f"{key['dataset']}@{key['version']} has no blind test (test: null): development folds only. "
                           "A final score needs a blind holdout frozen as a new key version")
    held = heldout_set(key)
    if split == "all":
        return ids
    if split == "diagnostic":
        return [i for i in ids if key["objects"][i].get("retired")]
    if split == "heldout":
        return [i for i in ids if i in held]
    return [i for i in ids if i not in held and not key["objects"][i].get("retired")]


def score(key: dict, predicted: dict, split: str = "all") -> dict:
    """{measures, objects, missing, refused, per_object} for one set of predictions; `key` comes from load_key. The
    measures are over all the objects' pieces together; per_object is each object's own."""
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
    out = {"measures": {m: round(v, 4) for m, v in _compute(key, ids, good).items()}, "objects": len(ids),
           "missing": [i for i in ids if i not in predicted], "refused": refused,
           "per_object": {i: {m: round(v, 9) for m, v in _one(key, i, good.get(i)).items()} for i in ids}}
    if "word_accuracy" in key["measures"]:
        n = [word_errors(words(key["objects"][i]["text"]), words(_text(good.get(i) or {}))) for i in ids
             if key["objects"][i].get("text") is not None]
        out["word_errors"] = {k: sum(x[j] for x in n) for j, k in enumerate(("substitutions", "deletions", "insertions"))}
        out["word_errors"]["reference_words"] = sum(len(words(key["objects"][i].get("text"))) for i in ids)
    return out


def items(key: dict, scored: dict, measure: str) -> dict[str, float]:
    """Each object's score as `<group>/<object>` (the group: its family, else its source): the form Mixpeek's publishing
    check reads, which draws whole groups."""
    return {f"{group_of(key, i)}/{i}": v[measure] for i, v in scored["per_object"].items() if measure in v}


def lower_end(difference: dict[str, float], draws: int = 2000) -> float:
    """The lower end of the 95% interval of a mean paired difference, drawing whole sources, since what comes from one
    file fails together. The same draws as shared/plugins/bar.py, so a win here is a win there."""
    by: dict[str, list[float]] = {}
    for k in sorted(difference):
        by.setdefault(k.split("/", 1)[0], []).append(difference[k])
    groups = [(sum(g), len(g)) for g in by.values()]
    draw = random.Random(0)
    means = []
    for _ in range(draws):
        got = draw.choices(groups, k=len(groups))
        means.append(sum(g[0] for g in got) / sum(g[1] for g in got))
    return sorted(means)[int(0.025 * draws)]


def verdict(key: dict, measure: str, candidate: dict, baselines: dict[str, dict]) -> dict:
    """Whether the candidate beats every baseline on `measure`, object by object. A tie is not a win, nor is a run with
    anything refused."""
    mine = items(key, candidate, measure)
    against = {}
    for n, s in baselines.items():
        theirs = items(key, s, measure)
        against[n] = {"score": s["measures"][measure], "lower_end": round(lower_end({k: mine[k] - theirs[k] for k in mine}), 4)}
    return {"measure": measure, "score": candidate["measures"][measure], "baselines": against,
            "sources": len({k.split("/", 1)[0] for k in mine}), "refused": len(candidate["refused"]),
            "wins": bool(against) and not candidate["refused"] and all(b["lower_end"] > 0 for b in against.values())}


def from_documents(docs: list[dict], match: str, start: str = "start_time", end: str = "end_time",
                   label: str | None = None, values: list[str] | None = None, text: str | None = None) -> dict:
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
            o["spans"].append({"start": a, "end": b, **({"label": get(d, label)} if label else {}),
                               **({"text": get(d, text)} if text else {})})
        elif text and get(d, text) is not None:
            o["text"] = f"{o['text']} {get(d, text)}" if o.get("text") else str(get(d, text))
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
    primary = primary or key.get("primary") or next((m for m in key["measures"] if m not in LOWER), None)
    if primary is None or primary in LOWER:
        raise MeasureError("a winner is picked on a score from 0 to 1: name one in the key's measures, never one in seconds")
    if primary not in key["measures"]:
        raise MeasureError(f"{primary} is not one of the key's measures ({', '.join(key['measures'])})")
    baselines = baselines or {}
    if candidate in baselines:
        raise MeasureError(f"a baseline is also named {candidate!r}")
    mine, theirs = score(key, predicted, split), {n: score(key, p, split) for n, p in baselines.items()}
    return {"dataset": key["dataset"], "version": key["version"], "truth": key["truth"], "use": key.get("use", "publish"),
            "split": split,
            "candidate": candidate, "revision": revision, "date": dt.date.today().isoformat(), **mine,
            "baselines": theirs, "verdict": verdict(key, primary, mine, theirs), "key_sha256": _sha(key),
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
    if result["truth"] == "model":  # a record's evidence item has no field for its basis, so it would read as a person's
        raise MeasureError("a model wrote these answers; a record's evidence needs a person's labels or a fact of the source "
                           "(a declared model-labelled key scores a publication through score.yaml, which names its basis)")
    if result["refused"]:
        raise MeasureError(f"{len(result['refused'])} prediction(s) were refused; evidence needs a run with none")
    if wrong := check(result):
        raise MeasureError(f"the result does not compute again ({', '.join(wrong)})")
    v = result["verdict"]
    item = {"dataset": f"{result['dataset']}@{result['version']}", "metric": v["measure"], "score": v["score"],
            "held_out": True, "date": result["date"], "source": source, "n_queries": result["objects"]}
    if v["baselines"]:
        name = max(v["baselines"], key=lambda n: v["baselines"][n]["score"])
        item.update(baseline=name, baseline_score=v["baselines"][name]["score"])
    return item


def keep_history(path: str | Path, new: dict) -> dict:
    """A score.yaml written over another keeps the earlier one under history (newest first): a score on made-up data
    stays readable after a real key replaces it, and is never shown as the current score."""
    p = Path(path)
    if not p.is_file():
        return new
    try:
        old = yaml.safe_load(p.read_text())
    except yaml.YAMLError:
        return new
    if not isinstance(old, dict) or not old.get("test"):
        return new
    past = list(old.pop("history", None) or [])
    if json.dumps(old, sort_keys=True, default=str) == json.dumps({k: v for k, v in new.items() if k != "history"},
                                                                    sort_keys=True, default=str):
        return {**new, **({"history": past} if past else {})}
    return {**new, "history": [old, *past]}


def add_evidence(record: str | Path, item: dict) -> None:
    """Add the item to a record's YAML, leaving every other line as it is. One already there is not added twice."""
    import os

    p = Path(record)
    text = p.read_text()
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise MeasureError(f"{p} is not a record")
    have = doc.get("evidence") or {}
    # Mixpeek's records write evidence as a bare list as often as {items: [...]}: keep whichever shape the file has
    flat = isinstance(have, list)
    if not flat and not isinstance(have, dict):
        raise MeasureError(f"{p}: evidence is neither a list nor a mapping with items")
    old_items = json.loads(json.dumps(have if flat else have.get("items") or [], default=str))
    if item in old_items:
        return
    lines, start = text.splitlines(), None
    for i, ln in enumerate(lines):
        if ln.startswith("evidence:"):
            start = i
    block = {"evidence": [*old_items, item] if flat else {"items": [*old_items, item]}}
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


FACTS = {"code_hash", "commit", "cost_per_item_usd", "not_tried", "looked_at", "kinds", "families", "models"}


def _sidecar(key_path: str | Path) -> Path:
    p = Path(key_path)
    return p.with_name(p.name + ".trials.json")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _key_row(key: dict) -> str:
    return f"key:{key['dataset']}@{key['version']}"


def _keys(root: str | Path | None, key_path: str | Path, key: dict) -> tuple[Any, str]:
    """The store's `keys` table and the key's row. An older minipeek kept the record in <key>.trials.json beside the key:
    it is imported the first time the key is read and the file renamed to .imported."""
    from . import state

    t, rid = state.table(root, "keys"), _key_row(key)
    f = _sidecar(key_path)
    if f.exists():
        state.import_rows(t, {rid: json.loads(f.read_text())})
        state.mark_imported(f)
    return t, rid


def times(key_path: str | Path, root: str | Path | None = None) -> dict:
    """What is on record for a key: {key_sha256, frozen_at, first_trial_at}, a row of the store's `keys` table named
    by the key's dataset and version (a new version is a new key)."""
    t, rid = _keys(root, key_path, load_key(key_path))
    return dict(t.get(rid) or {})


def _keep(key_path: str | Path, key: dict, fn, root: str | Path | None) -> dict:
    """Write fn(record) as the key's record, read and written as one compare-and-set."""
    t, rid = _keys(root, key_path, key)
    got = {}

    def change(tb):
        got["rec"] = fn(dict(tb.get(rid) or {}))
        return {rid: got["rec"]}
    t.update(change)
    return got["rec"]


def _unchanged(key: dict, rec: dict) -> None:
    if rec.get("frozen_at") and rec["key_sha256"] != _sha(key):
        raise MeasureError(f"{key['dataset']} version {key['version']} was frozen {rec['frozen_at']} and has changed since; "
                           "new answers are a new version, in a file of their own")


def freeze(key_path: str | Path, root: str | Path | None = None) -> dict:
    """Mark the answers final. Doing it after the first trial is recorded as just that, and publishing then refuses."""
    key = load_key(key_path)

    def mark(rec):
        _unchanged(key, rec)
        return rec if rec.get("frozen_at") else {**rec, "key_sha256": _sha(key), "frozen_at": _now()}
    return _keep(key_path, key, mark, root)


def trial(key_path: str | Path, key: dict, root: str | Path | None = None) -> dict:
    """Note that a candidate is being scored against this key: the first one's time is kept."""
    def mark(rec):
        _unchanged(key, rec)
        return rec if rec.get("first_trial_at") else {**rec, "first_trial_at": _now()}
    return _keep(key_path, key, mark, root)


def score_report(result: dict, rerun: dict, facts: dict, when: dict) -> dict:
    """score.yaml, the report Mixpeek's publishing check reads (shared/plugins/bar.py): every candidate's score on every
    held-out object, the winner's second run, and when the answers were frozen. That check decides, so a tie is written
    down as it is. What nobody told this command (the code's hash, the cost, who looked at outputs) is asked for by name
    and never filled in."""
    if result["split"] != "heldout":
        raise MeasureError("score.yaml holds held-out scores: measure with --split heldout")
    if result.get("use") == "explore" or result["inputs"]["key"].get("use") == "explore":
        raise MeasureError("this key is for exploring only (its data's licence forbids commercial use): it cannot score a publication")
    built = result["inputs"]["key"].get("use") == "built_test"
    made_up = result["inputs"]["key"].get("made_up") if result["inputs"]["key"].get("use") == "synthetic" else None
    if (use := result["inputs"]["key"].get("use", "publish")) not in ("publish", "built_test", "synthetic"):
        raise MeasureError(f"this key is marked use: {use}: its answers stand in for real ones and cannot score a publication")
    labelled = model_labelled(result["inputs"]["key"])
    if result["truth"] == "model" and not labelled:
        raise MeasureError("a model's labels may train, never score a publication, unless the key declares them: add "
                           "labelling: (model, family, prompt_version, passes of 2 or more, agreement per label list) "
                           "before freezing it")
    lost, extra = sorted(FACTS - {"kinds", "families", "models"} - set(facts)), sorted(set(facts) - FACTS)
    if lost or extra:
        raise MeasureError("the facts file " + "; ".join([f"needs {', '.join(lost)}"] * bool(lost)
                                                       + [f"has unknown {', '.join(extra)}"] * bool(extra)))
    if wrong := check(result):
        raise MeasureError(f"the result does not compute again ({', '.join(wrong)})")
    if not when.get("frozen_at"):
        raise MeasureError("the answer key was never frozen: run `minipeek measure --freeze KEY` before the first trial")
    key, m, name, v = load_key(result["inputs"]["key"]), result["verdict"]["measure"], result["candidate"], result["verdict"]
    if when["key_sha256"] != result["key_sha256"]:
        raise MeasureError("the result was scored against other answers than the frozen ones")
    kinds = {name: "ours", **{n: "baseline" for n in result["baselines"]}, **(facts.get("kinds") or {})}
    if odd := sorted(set(kinds) - {name, *result["baselines"]}):
        raise MeasureError(f"kinds names candidates that were not scored: {', '.join(odd)}")
    scored = {name: result, **result["baselines"]}
    fam = facts.get("families") or {}
    if labelled:  # every candidate says its family, so one the labeller's family favours is never scored silently
        if not isinstance(fam, dict) or (lost := sorted(set(scored) - set(fam))):
            raise MeasureError("a model labelled this key: the facts file's families: names each scored candidate's model "
                               f"family (null for one with no model); missing {', '.join(lost) if isinstance(fam, dict) else 'all'}")
        if odd := sorted(set(fam) - set(scored)):
            raise MeasureError(f"families names candidates that were not scored: {', '.join(odd)}")
    runs = facts.get("models") or {}
    if not isinstance(runs, dict) or any(not isinstance(v, list) or any(not isinstance(x, str) or not x for x in v)
                                         for v in runs.values()):
        raise MeasureError("the facts file's models: maps each candidate to the list of model ids it runs ([] for a rule)")
    if odd := sorted(set(runs) - set(scored)):
        raise MeasureError(f"models names candidates that were not scored: {', '.join(odd)}")
    if labelled and (lost := sorted(set(scored) - set(runs))):
        raise MeasureError("a model labelled this key: the facts file's models: lists every model each scored candidate "
                           f"runs, by id ([] stated for a rule); missing {', '.join(lost)}")
    lab = result["inputs"]["key"].get("labelling") or {}

    def entry(n, s):
        out = {"kind": kinds[n], "items": items(key, s, m)}
        if n in runs:
            out["models"] = list(runs[n])
        if labelled:
            same = fam.get(n) is not None and str(fam[n]).strip().lower() == lab["family"].strip().lower()
            uses = lab["model"].strip().lower() in {x.strip().lower() for x in runs.get(n) or []}
            why = (f"the same model family as the labeller ({lab['family']})" if same
                   else f"it runs the labeller's own model ({lab['model']})" if uses else None)
            out.update(family=fam.get(n), independent=why is None, **({"not_independent": why} if why else {}))
        return out

    test = {"name": result["dataset"], "version": result["version"], "measure": m, "truth": result["truth"],
            "frozen_at": when["frozen_at"], "first_trial_at": when["first_trial_at"]}
    if labelled:
        test.update(basis=MODEL_BASIS, basis_words=MODEL_BASIS_WORDS, labelling=lab)
    elif built:
        test.update(basis=BUILT_BASIS, basis_words=BUILT_BASIS_WORDS)
    elif made_up is not None:
        test.update(basis=SYNTHETIC_BASIS, basis_words=SYNTHETIC_BASIS_WORDS, made_up=made_up)
    return {"code_hash": facts["code_hash"], "commit": facts["commit"], "date": result["date"],
            "cost_per_item_usd": facts["cost_per_item_usd"],
            "test": test,
            # a winner only when measure's verdict is a win: a reader of score.yaml alone never sees one otherwise
            "winner": name if v["wins"] else None, "measured": name,
            "verdict": {"wins": v["wins"], "measure": v["measure"],
                        "lower_end": {b: x["lower_end"] for b, x in v["baselines"].items()}},
            "candidates": {n: entry(n, s) for n, s in scored.items()},
            "rerun": items(key, score(key, rerun, "heldout"), m), "not_tried": facts["not_tried"],
            "looked_at": facts["looked_at"]}
