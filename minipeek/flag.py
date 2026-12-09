"""The learned no-match flag, teachers and their consensus: the Primis training spec (docs/TRAINING.md), general.

A query (Primis: an article) has a ranked list of candidates. The flag answers one question per query: does the top
candidate fit? It is a logistic regression over features that the query's flat taxonomies wrote at ingest
(_internal._taxonomy_<prefix>_assignments, top_k ranked {id, label, score}), scored by the contract: a query with a
relevant candidate passes when the flag keeps it and the top is relevant, and a query with none passes when the flag
drops it. It ships as two existing retriever stages, json_transform (p_match) and score_threshold, so it needs no API.

Teachers label the queries without human labels. Each teacher answers {best, relevant[]} per query (or best None for
"none fit"); it is gated on the human-labelled queries, and the gated teachers' consensus is the training truth.
"""
from __future__ import annotations

import json
import math
import random
from typing import Any, Iterable

import numpy as np


# ---- features from taxonomy assignments ----------------------------------------------------------------------------

def assignments(doc: dict, prefix: str) -> list[dict]:
    return ((doc.get("_internal") or {}).get(f"_taxonomy_{prefix}_assignments")
            or doc.get(f"_taxonomy_{prefix}_assignments") or [])


def shape(scores: list[float]) -> list[float]:
    """top, top1-top2, top1-top5, top1-mean of top 10, spread of top 10 (a short list is padded with its last score)."""
    s = sorted((float(x) for x in scores if x is not None), reverse=True) or [0.0]
    s = s + [s[-1]] * max(0, 10 - len(s))
    return [s[0], s[0] - s[1], s[0] - s[4], s[0] - float(np.mean(s[:10])), float(np.std(s[:10]))]


SHAPE = ("top", "gap2", "gap5", "gap_mean10", "std10")


def features(doc: dict, rank: str, signals: Iterable[str] = (), rerankers: Iterable[str] = (),
             fields: Iterable[str] = ()) -> dict[str, float]:
    """rank: the taxonomy prefix whose top pick is served. signals: other taxonomies (score shape, whether their top
    pick agrees with rank's, and rank-top's score minus their max). rerankers: taxonomies whose retriever reranks (max,
    and rank-top's score). fields: numeric document fields taken as they are (an IAB match, say)."""
    r = assignments(doc, rank)
    top = r[0]["id"] if r else None
    f = {f"{rank}.{k}": v for k, v in zip(SHAPE, shape([a.get("score") for a in r]))}
    agree = 0
    for s in signals:
        a = assignments(doc, s)
        sc = [x.get("score") or 0.0 for x in a]
        f.update({f"{s}.{k}": v for k, v in zip(SHAPE, shape(sc))})
        same = float(bool(a) and a[0]["id"] == top)
        agree += same
        f[f"{s}.agrees"] = same
        mine = next((x.get("score") for x in a if x["id"] == top), min(sc) if sc else 0.0)
        f[f"{s}.top_minus_max"] = (mine or 0.0) - (max(sc) if sc else 0.0)
    f["agree_count"] = agree
    for s in rerankers:
        a = assignments(doc, s)
        sc = [x.get("score") or 0.0 for x in a]
        f[f"{s}.max"] = max(sc) if sc else 0.0
        f[f"{s}.top"] = next((x.get("score") or 0.0 for x in a if x["id"] == top), min(sc) if sc else 0.0)
    for k in fields:
        v = doc
        for part in k.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        f[k] = float(v or 0.0)
    return f


# ---- teachers ------------------------------------------------------------------------------------------------------

def gate_teacher(answers: dict[str, dict], gold: dict[str, set], min_best: float = 0.9, max_none: int = 1) -> dict:
    """answers {qid: {best, relevant}}; gold {qid: relevant ids} on the human-labelled queries (an empty set means none
    fit). Passes when best is gold-relevant on at least min_best of the matched gold queries and the teacher says none
    on at most max_none of them."""
    matched = [q for q, g in gold.items() if g and q in answers]
    good = sum(answers[q].get("best") in gold[q] for q in matched)
    said_none = sum(answers[q].get("best") is None for q in matched)
    return {"best_relevant": good, "of": len(matched), "said_none": said_none,
            "passed": bool(matched) and good >= math.ceil(min_best * len(matched)) and said_none <= max_none}


def consensus(teachers: dict[str, dict[str, dict]], queries: Iterable[str]) -> dict:
    """No match when every teacher says none; otherwise relevant is the union of their relevant lists and best picks.
    Queries where they disagree on match-or-none are kept (as the union) and listed."""
    labels, split = {}, []
    for q in queries:
        ans = [t[q] for t in teachers.values() if q in t]
        if not ans:
            continue
        nones = [a.get("best") is None for a in ans]
        if all(nones):
            labels[q] = set()
        else:
            labels[q] = {v for a in ans for v in list(a.get("relevant") or []) + [a.get("best")] if v}
            if any(nones):
                split.append(q)
    return {"labels": labels, "disagreements": split}


# ---- the flag ------------------------------------------------------------------------------------------------------

def contract(p: np.ndarray, cut: float, hit: np.ndarray, match: np.ndarray, idx) -> float:
    return float(np.mean([(p[i] >= cut and hit[i]) if match[i] else p[i] < cut for i in idx]))


def best_cut(p, hit, match, idx) -> float:
    return max(sorted(set(p[idx])), key=lambda t: contract(p, t, hit, match, idx))


def splits(match: np.ndarray, reps: int = 25, seed: int = 5):
    """2-fold x reps, stratified by match and no match."""
    rng = random.Random(seed)
    for _ in range(reps):
        E = [i for i in range(len(match)) if match[i]]
        N = [i for i in range(len(match)) if not match[i]]
        rng.shuffle(E)
        rng.shuffle(N)
        a = E[: len(E) // 2] + N[: len(N) // 2]
        b = E[len(E) // 2:] + N[len(N) // 2:]
        yield a, b
        yield b, a


def _fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y)


def cross_validate(X: np.ndarray, truths: dict[str, tuple], train_on: str, C: float = 0.1, reps: int = 25,
                   subsets: dict[str, list[int]] | None = None, raw: np.ndarray | None = None, seed: int = 5) -> dict:
    """truths {name: (hit, match)}: hit[i] says the served top is relevant, match[i] that any candidate is. The flag
    trains on train_on's hit; the cutoff is picked on the training fold's train_on contract; every truth is scored on
    the held-out fold (and on each subset of it). raw: a score to threshold instead of a model (the baseline)."""
    hit_t, match_t = truths[train_on]
    out: dict[str, Any] = {}
    rows = {name: [] for name in truths}
    sub = {f"{name}@{s}": [] for name in truths for s in (subsets or {})}
    for tr, te in splits(match_t, reps, seed):
        if raw is None:
            if len(set(hit_t[tr])) < 2:
                continue
            sc, m = _fit(X[tr], hit_t[tr], C)
            p = m.predict_proba(sc.transform(X))[:, 1]
        else:
            p = raw
        cut = best_cut(p, hit_t, match_t, tr)
        for name, (h, mt) in truths.items():
            rows[name].append(contract(p, cut, h, mt, te))
            for s, members in (subsets or {}).items():
                te_s = [i for i in te if i in set(members)]
                if te_s:
                    sub[f"{name}@{s}"].append(contract(p, cut, h, mt, te_s))
    for k, v in {**rows, **sub}.items():
        if v:
            out[k] = {"pass_rate": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4), "folds": len(v)}
    return out


def fit(X: np.ndarray, names: list[str], hit: np.ndarray, match: np.ndarray, C: float = 0.1,
        spec: dict | None = None) -> dict:
    """The flag fitted on every query: standardisation, weights, intercept and cutoff, as stored and deployed. spec
    (rank, signals, rerankers, fields: the features() arguments) is kept so stages() can rebuild the features."""
    sc, m = _fit(X, hit, C)
    p = m.predict_proba(sc.transform(X))[:, 1]
    cut = best_cut(p, hit, match, list(range(len(X))))
    return {"spec": spec, "features": names, "mean": sc.mean_.round(8).tolist(), "sd": sc.scale_.round(8).tolist(),
            "weights": m.coef_[0].round(8).tolist(), "intercept": round(float(m.intercept_[0]), 8),
            "cutoff": round(float(cut), 8), "C": C, "train_contract": round(contract(p, cut, hit, match, range(len(X))), 4)}


def _jinja_features(spec: dict) -> tuple[str, dict[str, str]]:
    """Jinja that computes features() from the document's taxonomy assignments, and each feature's expression."""
    rank, signals = spec["rank"], list(spec.get("signals") or [])
    rerankers, fields = list(spec.get("rerankers") or []), list(spec.get("fields") or [])
    pre, ex = [], {}
    for i, pfx in enumerate([rank] + signals + rerankers):
        key = f"_taxonomy_{pfx}_assignments"
        pre.append(f"{{% set A{i} = ((DOC.get('_internal') or {{}}).get('{key}') or DOC.get('{key}') or []) %}}"
                   f"{{% set R{i} = A{i} | map(attribute='score') | map('float') | list %}}"
                   f"{{% set R{i} = R{i} if R{i} else [0.0] %}}"
                   f"{{% set P{i} = R{i} | sort(reverse=true) %}}{{% set P{i} = P{i}[:10] + [P{i}[:10][-1]] * (10 - (P{i}[:10] | length)) %}}"
                   f"{{% set M{i} = (P{i} | sum) / 10 %}}{{% set V{i} = namespace(x=0.0) %}}"
                   f"{{% for q in P{i} %}}{{% set V{i}.x = V{i}.x + (q - M{i}) ** 2 %}}{{% endfor %}}")
        if i == 0:
            pre.append("{% set TOP = A0[0].id if A0 else none %}")
        shape = {"top": f"P{i}[0]", "gap2": f"(P{i}[0] - P{i}[1])", "gap5": f"(P{i}[0] - P{i}[4])",
                 "gap_mean10": f"(P{i}[0] - M{i})", "std10": f"((V{i}.x / 10) ** 0.5)"}
        mine = f"(A{i} | selectattr('id', 'equalto', TOP) | map(attribute='score') | map('float') | first | default(R{i} | min))"
        if i == 0 or pfx in signals and i <= len(signals):
            ex.update({f"{pfx}.{k}": v for k, v in shape.items()})
        if 1 <= i <= len(signals):
            ex[f"{pfx}.agrees"] = f"(1.0 if (A{i} and A{i}[0].id == TOP) else 0.0)"
            ex[f"{pfx}.top_minus_max"] = f"({mine} - (R{i} | max))"
        if i > len(signals):
            ex[f"{pfx}.max"] = f"(R{i} | max)"
            ex[f"{pfx}.top"] = mine
    ex["agree_count"] = "(" + " + ".join(ex[f"{x}.agrees"] for x in signals) + ")" if signals else "0"
    for k in fields:
        ex[k] = "((DOC" + "".join(f"[{part!r}]" for part in k.split(".")) + ") | float)"
    return "".join(pre), ex


def stages(model: dict, field: str = "p_match") -> list[dict]:
    """The flag as two existing retriever stages, which is all it needs to run on Mixpeek Cloud unchanged:
    json_transform computes the features from the taxonomy assignments stored at ingest and writes p_match on the
    document, and score_threshold keeps documents at or above the cutoff (all_below_threshold is the no-match flag)."""
    pre, ex = _jinja_features(model["spec"])
    terms = " + ".join(f"({w!r}) * ({ex[n]} - ({mu!r})) / ({sd!r})"
                       for n, w, mu, sd in zip(model["features"], model["weights"], model["mean"], model["sd"]))
    z = f"({model['intercept']!r}) + {terms}" if terms else repr(model["intercept"])
    tmpl = (pre + "{% set z = " + z + " %}{% set d = DOC | tojson %}"
            "{{ d[:-1] }}{% if d != '{}' %}, {% endif %}\"" + field + "\": {{ 1 / (1 + 2.718281828459045 ** (-z)) }}}")
    return [{"stage_name": "match_flag", "stage_type": "apply", "stage_id": "json_transform",
             "parameters": {"template": tmpl, "fail_on_error": False}},
            {"stage_name": "no_match_cutoff", "stage_type": "reduce", "stage_id": "score_threshold",
             "parameters": {"score_field": field, "min_score": model["cutoff"]}}]


def to_json(model: dict) -> str:
    return json.dumps(model, indent=1)
