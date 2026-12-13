"""The learned no-match flag, teachers and their consensus: a customer's training spec (docs/TRAINING.md), general.

A query (for example an article) has a ranked list of candidates. The flag answers one question per query: does the top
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


def path(doc: dict, p: str):
    v = doc
    for part in p.split("."):
        v = v.get(part) if isinstance(v, dict) else None
    return v


def key_path(keys, prefix: str) -> str | None:
    """keys: a template ("{prefix}_vids") or {prefix: field}; -> the field holding prefix's ranked shared keys."""
    if not keys:
        return None
    return keys.get(prefix) if isinstance(keys, dict) else keys.format(prefix=prefix)


def keys_of(doc: dict, prefix: str, keys) -> list:
    """The ranked shared keys of a taxonomy's matches. Each signal is its own taxonomy over its own collection, so an
    assignment's id (that collection's document_id) never matches across signals. `keys` names the document field
    holding the ranked shared key (a template like "{prefix}_vids", written by the taxonomy's enrichment_fields
    {field_path: vid, target_field: <prefix>_vids, merge_mode: append}); without it, assignment ids are used, which
    is right only when every signal searches the same collection."""
    kp = key_path(keys, prefix)
    if not kp:
        return [x.get("id") for x in assignments(doc, prefix)]
    v = path(doc, kp)
    return list(v) if isinstance(v, list) else ([] if v is None else [v])


def shape(scores: list[float]) -> list[float]:
    """top, top1-top2, top1-top5, top1-mean of top 10, spread of top 10 (a short list is padded with its last score)."""
    s = sorted((float(x) for x in scores if x is not None), reverse=True) or [0.0]
    s = s + [s[-1]] * max(0, 10 - len(s))
    return [s[0], s[0] - s[1], s[0] - s[4], s[0] - float(np.mean(s[:10])), float(np.std(s[:10]))]


SHAPE = ("top", "gap2", "gap5", "gap_mean10", "std10")


def features(doc: dict, rank: str, signals: Iterable[str] = (), rerankers: Iterable[str] = (),
             fields: Iterable[str] = (), matches: Iterable[tuple[str, str]] = (), keys=None) -> dict[str, float]:
    """rank: the taxonomy prefix whose top pick is served. signals: other taxonomies (score shape, whether their top
    pick is rank's top, and rank-top's score in them minus their max). rerankers: taxonomies whose retriever reranks
    (max, and rank-top's score). fields: numeric document fields as they are. matches: (a, b) field pairs, 1 when
    equal (the query's category tier-1 against the top candidate's, which the rank taxonomy's enrichment_fields with
    merge_mode replace writes on the article). keys: see keys_of."""
    r = assignments(doc, rank)
    rk = keys_of(doc, rank, keys)
    top = rk[0] if rk else None
    f = {f"{rank}.{k}": v for k, v in zip(SHAPE, shape([a.get("score") for a in r]))}

    def mine(sc, ks):
        if top in ks and ks.index(top) < len(sc):
            return sc[ks.index(top)]
        return min(sc) if sc else 0.0

    agree = 0
    for s in signals:
        sc = [x.get("score") or 0.0 for x in assignments(doc, s)]
        ks = keys_of(doc, s, keys)
        f.update({f"{s}.{k}": v for k, v in zip(SHAPE, shape(sc))})
        same = float(bool(ks) and top is not None and ks[0] == top)
        agree += same
        f[f"{s}.agrees"] = same
        f[f"{s}.top_minus_max"] = mine(sc, ks) - (max(sc) if sc else 0.0)
    f["agree_count"] = agree
    for s in rerankers:
        sc = [x.get("score") or 0.0 for x in assignments(doc, s)]
        f[f"{s}.max"] = max(sc) if sc else 0.0
        f[f"{s}.top"] = mine(sc, keys_of(doc, s, keys))
    for k in fields:
        f[k] = float(path(doc, k) or 0.0)
    for x, y in matches:
        vx, vy = path(doc, x), path(doc, y)
        f[f"match:{x}={y}"] = float(vx is not None and vx == vy)
    return f


# ---- teachers ------------------------------------------------------------------------------------------------------

def gate_teacher(answers: dict[str, dict], gold: dict[str, set], min_best: float = 0.9, max_none: int = 1,
                 min_overlap: int = 0) -> dict:
    """answers {qid: {best, relevant}}; gold {qid: relevant ids} on the human-labelled queries (an empty set means none
    fit). Passes when best is gold-relevant on at least min_best of the matched gold queries and the teacher says none
    on at most max_none of them. With fewer than min_overlap matched gold queries the teacher is not judged (passed
None, unjudged says why). gold_missing lists the matched gold queries it has no answer for, to label next."""
    matched = [q for q, g in gold.items() if g and q in answers]
    good = sum(answers[q].get("best") in gold[q] for q in matched)
    said_none = sum(answers[q].get("best") is None for q in matched)
    out = {"best_relevant": good, "of": len(matched), "said_none": said_none,
           "gold_missing": sorted(q for q, g in gold.items() if g and q not in answers),
           "passed": bool(matched) and good >= math.ceil(min_best * len(matched)) and said_none <= max_none}
    if len(matched) < min_overlap:  # too few gold answers to judge: 3 of 4 is not evidence (training spec G14)
        out.update(passed=None, unjudged=f"{len(matched)} gold answers, under min_overlap {min_overlap}")
    return out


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


def _fit(X, y, C, w=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y, sample_weight=w)


def agreed(teachers: dict[str, dict[str, dict]], queries, top: dict[str, str | None], min_teachers: int = 2) -> dict:
    """Round 17's teacher truth: for each query, does the served top fit? Kept only where at least min_teachers
    teachers answered and every one of them agrees; -> {qid: True/False}. A fit is the teacher's best or any of its
    relevant ids."""
    out = {}
    for q in queries:
        ans = [t[q] for t in teachers.values() if q in t]
        if len(ans) < min_teachers or top.get(q) is None:
            continue
        v = {top[q] in (set(a.get("relevant") or []) | ({a.get("best")} - {None})) for a in ans}
        if len(v) == 1:
            out[q] = v.pop()
    return out


def _parts(t: tuple, n: int):
    """A truth is (hit, match) or (hit, match, labelled): labelled[i] says this source labelled query i at all."""
    hit, match = t[0], t[1]
    lab = t[2] if len(t) > 2 else np.ones(n, bool)
    return np.asarray(hit, bool), np.asarray(match, bool), np.asarray(lab, bool)


def cross_validate(X: np.ndarray, truths: dict[str, tuple], train_on, C: float = 0.1, reps: int = 25,
                   subsets: dict[str, list[int]] | None = None, raw: np.ndarray | None = None, seed: int = 5,
                   extra=None, score_on: str | None = None, teacher_weight: float = 1.0, on_fold=None) -> dict:
    """truths {name: (hit, match[, labelled])}: hit[i] says the served top is relevant, match[i] that any candidate
    is, labelled[i] that the source labelled query i. raw: a score to threshold instead of a model (the baseline).
    extra(tr, te) -> an (n, k) array of features made for that split alone, appended to X: a student reranker's
    scores, out of fold (train.oof_student), so the flag never fits on scores a student saw in training.

    With score_on unset, every truth is split, trained and scored as before: train_on's hit trains the flag, its
    contract picks the cutoff on the training fold, and every truth is scored on the held-out fold.

    With score_on set (the rule: human labels score, teacher labels only train): the folds are 2 x reps over the
    queries score_on labelled, stratified by its match. train_on is a truth name or a list of them in priority order
    (["human", "consensus"]: a query's human label when it has one, else the teachers'). The flag trains on every
    query those sources labelled except the held-out fold, with weight teacher_weight on a row whose label is not
    score_on's. The cutoff is picked on the training half of the score_on queries (round 17's rule), and only the
    held-out fold's score_on labels are scored. Truths other than score_on are reported on the held-out fold too,
    where they labelled it."""
    n = len(X) if X is not None else len(raw)
    if score_on is None:
        name = train_on if isinstance(train_on, str) else train_on[0]
        hit_t, match_t, _ = _parts(truths[name], n)
        folds = splits(match_t, reps, seed)
        lab_t = np.ones(n, bool)
    else:
        names = [train_on] if isinstance(train_on, str) else list(train_on)
        hit_t, match_t, lab_t = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        for nm in reversed(names):  # the first name wins where several labelled a query
            h, m, lab = _parts(truths[nm], n)
            hit_t = np.where(lab, h, hit_t)
            match_t = np.where(lab, m, match_t)
            lab_t = lab_t | lab
        hs, ms, ls = _parts(truths[score_on], n)
        scored = [i for i in range(n) if ls[i]]
        weight = np.where(ls, 1.0, float(teacher_weight)) if score_on in names else np.full(n, float(teacher_weight))
        folds = ([[scored[j] for j in a], [scored[j] for j in b]] for a, b in splits(ms[scored], reps, seed))
    out: dict[str, Any] = {}
    rows = {name: [] for name in truths}
    sub = {f"{name}@{s}": [] for name in truths for s in (subsets or {})}
    cuts = []
    for tr, te in folds:
        cut_on = tr  # the score_on training half picks the cutoff (unset: the training fold, as before)
        if score_on is not None:
            held = set(te)
            tr = [i for i in range(n) if lab_t[i] and i not in held]
        if raw is None:
            if len(set(hit_t[tr])) < 2:
                continue
            Xs = X if extra is None else np.hstack([X, np.asarray(extra(tr, te), dtype=float)])
            sc, m = _fit(Xs[tr], hit_t[tr], C, None if score_on is None else weight[tr])
            p = m.predict_proba(sc.transform(Xs))[:, 1]
        else:
            p = raw
        cut = best_cut(p, hs, ms, cut_on) if score_on is not None else best_cut(p, hit_t, match_t, tr)
        cuts.append(cut)
        if on_fold is not None and raw is None and extra is None:  # each fold's model, for scoring it elsewhere (R6)
            on_fold(list(te), sc, m, cut)
        for name, t in truths.items():
            h, mt, lab = _parts(t, n)
            te_n = list(te) if score_on is None else [i for i in te if lab[i]]  # unset: as before, every query
            if te_n:
                rows[name].append(contract(p, cut, h, mt, te_n))
            for s, members in (subsets or {}).items():
                te_s = [i for i in te_n if i in set(members)]
                if te_s:
                    sub[f"{name}@{s}"].append(contract(p, cut, h, mt, te_s))
    for k, v in {**rows, **sub}.items():
        if v:
            out[k] = {"pass_rate": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4), "folds": len(v)}
    if cuts:  # how stable the threshold is across training folds, beside the in-sample deploy cutoff
        out["cutoff"] = {"mean": round(float(np.mean(cuts)), 6), "sd": round(float(np.std(cuts)), 6),
                         "min": round(float(np.min(cuts)), 6), "max": round(float(np.max(cuts)), 6)}
    if score_on is not None:
        out["scored_on"], out["trained_on"] = score_on, names
    return out


def fit(X: np.ndarray, names: list[str], hit: np.ndarray, match: np.ndarray, C: float = 0.1,
        spec: dict | None = None, w: np.ndarray | None = None, cut_rows: list[int] | None = None) -> dict:
    """The flag fitted on every query: standardisation, weights, intercept and cutoff, as stored and deployed. spec
    (rank, signals, rerankers, fields: the features() arguments) is kept so stages() can rebuild the features."""
    sc, m = _fit(X, hit, C, w)
    p = m.predict_proba(sc.transform(X))[:, 1]
    cut = best_cut(p, hit, match, cut_rows if cut_rows is not None else list(range(len(X))))  # cut_rows: the human rows
    return {"spec": spec, "features": names, "mean": sc.mean_.round(8).tolist(), "sd": sc.scale_.round(8).tolist(),
            "weights": m.coef_[0].round(8).tolist(), "intercept": round(float(m.intercept_[0]), 8),
            "cutoff": round(float(cut), 8), "C": C, "train_contract": round(contract(p, cut, hit, match, range(len(X))), 4)}


def _jpath(p: str) -> str:
    out = "DOC"
    for part in p.split("."):
        out = f"(({out} or {{}}).get({part!r}))"
    return out


def _jinja_features(spec: dict) -> tuple[str, dict[str, str]]:
    """Jinja that computes features() from the document's stored taxonomy fields, and each feature's expression."""
    rank, signals = spec["rank"], list(spec.get("signals") or [])
    rerankers, fields = list(spec.get("rerankers") or []), list(spec.get("fields") or [])
    keys = spec.get("keys")
    pre, ex = [], {}
    for i, pfx in enumerate([rank] + signals + rerankers):
        key = f"_taxonomy_{pfx}_assignments"
        pre.append(f"{{% set A{i} = ((DOC.get('_internal') or {{}}).get('{key}') or DOC.get('{key}') or []) %}}"
                   f"{{% set R{i} = A{i} | map(attribute='score') | map('float') | list %}}"
                   f"{{% set R{i} = R{i} if R{i} else [0.0] %}}"
                   f"{{% set P{i} = R{i} | sort(reverse=true) %}}{{% set P{i} = P{i}[:10] + [P{i}[:10][-1]] * (10 - (P{i}[:10] | length)) %}}"
                   f"{{% set M{i} = (P{i} | sum) / 10 %}}{{% set V{i} = namespace(x=0.0) %}}"
                   f"{{% for q in P{i} %}}{{% set V{i}.x = V{i}.x + (q - M{i}) ** 2 %}}{{% endfor %}}")
        if key_path(keys, pfx):
            kp = _jpath(key_path(keys, pfx))
            pre.append(f"{{% set K{i} = {kp} %}}{{% set K{i} = (K{i} if K{i} is sequence and K{i} is not string "
                       f"else ([] if K{i} is none else [K{i}])) | list %}}")
        else:
            pre.append(f"{{% set K{i} = A{i} | map(attribute='id') | list %}}")
        if i == 0:
            pre.append("{% set TOP = K0[0] if K0 else none %}")
        shape = {"top": f"P{i}[0]", "gap2": f"(P{i}[0] - P{i}[1])", "gap5": f"(P{i}[0] - P{i}[4])",
                 "gap_mean10": f"(P{i}[0] - M{i})", "std10": f"((V{i}.x / 10) ** 0.5)"}
        raw = "(A{i} | map(attribute='score') | map('float') | list)".format(i=i)
        mine = (f"({raw}[K{i}.index(TOP)] if (TOP is not none and TOP in K{i} and K{i}.index(TOP) < ({raw} | length)) "
                f"else (R{i} | min))")
        if i == 0 or 1 <= i <= len(signals):
            ex.update({f"{pfx}.{k}": v for k, v in shape.items()})
        if 1 <= i <= len(signals):
            ex[f"{pfx}.agrees"] = f"(1.0 if (K{i} and TOP is not none and K{i}[0] == TOP) else 0.0)"
            ex[f"{pfx}.top_minus_max"] = f"({mine} - (R{i} | max))"
        if i > len(signals):
            ex[f"{pfx}.max"] = f"(R{i} | max)"
            ex[f"{pfx}.top"] = mine
    ex["agree_count"] = "(" + " + ".join(ex[f"{x}.agrees"] for x in signals) + ")" if signals else "0"
    for k in fields:
        ex[k] = f"({_jpath(k)} | float)"
    for x, y in spec.get("matches") or []:
        ex[f"match:{x}={y}"] = f"(1.0 if ({_jpath(x)} is not none and {_jpath(x)} == {_jpath(y)}) else 0.0)"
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
