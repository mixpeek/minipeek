"""Measure and improve retrievers against labels: the loop Mixpeek's manifest builder runs, on your laptop.

Labels are a Mixpeek evaluation dataset (the body of POST /v1/retrievers/evaluations/datasets):

    {"dataset_name": "ads-v1", "relevance_field": "asset_id",
     "queries": [{"query_id": "q1", "query_input": {"query": "a dog running"}, "relevant_documents": ["A", "C"],
                  "family": "visual"}]}

`relevance_field` grades a result by a field instead of its document id (an ad's asset_id, say), so labels survive a
rebuild that mints new ids. `family` is optional; scores are also reported per family, and a candidate that makes
any family worse is flagged.

evaluate() scores one retriever: precision, recall, F1 and F2 at k, and NDCG@10, per query, per family and overall.

tune() searches variants of a retriever and keeps the best by F2 minus half its standard error on the tuning
queries, then confirms it on the held-out third (the lowest third of queries by sha256(dataset_name:query_id), the
same rule as Mixpeek's builder). It returns the winner and its retriever body, ready to save or export. Nothing is
replaced unless the winner also beats the baseline on held-out and no family gets worse.

Variants come from what the namespace already has: each vector index of the searched collections, a search over
every layer fused, k cutoffs, a relative score cutoff, one result per root object, and a hop to a parent layer.
"""

from __future__ import annotations

import copy
import hashlib
import math
import statistics
from typing import Any

from .filters import get


def heldout_ids(name: str, ids: list[str]) -> set[str]:
    order = sorted(ids, key=lambda q: hashlib.sha256(f"{name}:{q}".encode()).hexdigest())
    return set(order[: math.ceil(len(order) / 3)])


def held_of(dataset: dict) -> set[str]:
    """The dataset's held-out queries: the ids its metadata.heldout_ids names (a split fixed before the first trial),
    else the third the hash picks. A named id that is no query of the dataset is refused, since a typo there would put
    a held-out query among the tuning ones."""
    ids = [q["query_id"] for q in dataset["queries"]]
    named = (dataset.get("metadata") or {}).get("heldout_ids")
    # a query's group (paraphrases, translations, the same need asked again): whole groups sit on one side. `family`
    # is a query's reporting category (a topic), which a split does not follow.
    fam = {q["query_id"]: str((q.get("metadata") or {}).get("group") or q.get("group") or q["query_id"])
           for q in dataset["queries"]}
    if named is None:
        if all(f == i for i, f in fam.items()):
            return heldout_ids(dataset.get("dataset_name", "dataset"), ids)
        held_f = heldout_ids(dataset.get("dataset_name", "dataset"), sorted(set(fam.values())))
        return {i for i in ids if fam[i] in held_f}
    held = check_split(named, ids)
    both = sorted({fam[i] for i in held} & {fam[i] for i in ids if i not in held})
    if both:
        raise ValueError(f"{len(both)} query group(s) are on both sides of the split, so the held-out queries are not "
                         f"unseen: {', '.join(both[:10])}")
    return held


def check_split(named, ids) -> set[str]:
    if not isinstance(named, (list, tuple)) or not named:
        raise ValueError("heldout_ids must be a non-empty list of ids")
    lost = sorted(set(map(str, named)) - set(map(str, ids)))
    if lost:
        raise ValueError(f"heldout_ids names ids the dataset does not hold: {', '.join(lost[:10])}")
    if len(set(named)) >= len(set(ids)):
        raise ValueError("heldout_ids holds every id, which leaves nothing to tune on")
    return set(named)


def _key(d: dict, field: str | None):
    return get(d, field) if field else d.get("document_id")


def score_query(ranked: list, relevant: set, k: int) -> dict:
    top = list(dict.fromkeys(x for x in ranked if x is not None))[:k]
    hit = len(set(top) & relevant)
    if not relevant:  # a no-answer query: right when nothing comes back
        ok = 1.0 if not top else 0.0
        return {"precision": ok, "recall": ok, "f1": ok, "f2": ok, "ndcg10": ok, "mrr": ok, "returned": len(top), "relevant": 0}
    p = hit / len(top) if top else 0.0
    r = hit / len(relevant)
    f = lambda b: (1 + b * b) * p * r / (b * b * p + r) if p + r else 0.0  # noqa: E731
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(top[:10]) if x in relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    rr = next((1.0 / (i + 1) for i, x in enumerate(top) if x in relevant), 0.0)
    return {"precision": p, "recall": r, "f1": f(1), "f2": f(2), "ndcg10": dcg / idcg if idcg else 0.0, "mrr": rr,
            "returned": len(top), "relevant": len(relevant)}


# Mixpeek's metric calculators (api/retrievers/evaluations/metrics/), for the evaluation runs in evaluations.py:
# the same definitions, so a minipeek run and a Mixpeek run of one dataset report the same numbers.
METRICS = ("precision", "recall", "f1", "f2", "hit", "map", "ndcg", "mrr")


def metric(name: str, retrieved: list, relevant: list, k: int | None = None, scores: dict | None = None) -> float:
    if not relevant or not retrieved:
        return 0.0
    top = retrieved[:k] if k is not None else list(retrieved)
    rel = set(relevant)
    if name == "hit":  # HitAtK: 1 when any relevant document is in the top k
        return 1.0 if any(d in rel for d in top) else 0.0
    if name in ("precision", "recall", "f1", "f2"):
        hit = sum(1 for x in top if x in rel)
        p = hit / len(top) if top else 0.0
        r = hit / len(rel)
        if name == "precision":
            return p
        if name == "recall":
            return r
        b2 = 1.0 if name == "f1" else 4.0
        return (1 + b2) * p * r / (b2 * p + r) if b2 * p + r else 0.0
    if name == "map":
        seen, total = 0, 0.0
        for i, x in enumerate(top, 1):
            if x in rel:
                seen += 1
                total += seen / i
        return total / len(relevant) if seen else 0.0
    if name == "mrr":
        return next((1.0 / i for i, x in enumerate(top, 1) if x in rel), 0.0)
    if name == "ndcg":
        def g(d):
            return scores.get(d, 0) if scores else (1.0 if d in rel else 0.0)
        dcg = sum(g(d) / math.log2(i + 1) for i, d in enumerate(top, 1))
        ideal = (sorted(scores, key=lambda d: scores[d], reverse=True) if scores else list(relevant))[: len(top)]
        idcg = sum(g(d) / math.log2(i + 1) for i, d in enumerate(ideal, 1))
        return dcg / idcg if idcg else 0.0
    raise ValueError(f"unknown metric '{name}': one of {', '.join(METRICS)}")


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    out = {m: round(statistics.fmean(r[m] for r in rows), 4) for m in ("precision", "recall", "f1", "f2", "ndcg10", "mrr")}
    out["n"] = len(rows)
    out["f2_se"] = round(statistics.stdev([r["f2"] for r in rows]) / math.sqrt(len(rows)), 4) if len(rows) > 1 else 0.0
    out["p95_ms"] = round(sorted(r["ms"] for r in rows)[max(0, math.ceil(0.95 * len(rows)) - 1)], 2)
    return out


def evaluate(svc, ns, retriever: str | dict, dataset: dict, k: int = 10, split: str = "all") -> dict:
    """Scores for one retriever (a name, or an unsaved retriever body) on the dataset's queries."""
    field = dataset.get("relevance_field")
    qs = dataset["queries"]
    held = held_of(dataset)
    if split == "tuning":
        qs = [q for q in qs if q["query_id"] not in held]
    elif split == "heldout":
        qs = [q for q in qs if q["query_id"] in held]
    rows = []
    from . import events

    for q in qs:
        res = _run(svc, ns, retriever, q.get("query_input") or {"query": q.get("text")})
        s = score_query([_key(d, field) for d in res["documents"]], set(q.get("relevant_documents") or []), k)
        s.update({"query_id": q["query_id"], "family": q.get("family") or "all", "ms": res["stage_statistics"]["total_duration_ms"]})
        rows.append(s)
    fams: dict[str, list] = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    out = {"overall": _agg(rows), "families": {f: _agg(v) for f, v in sorted(fams.items())}, "queries": rows, "k": k,
           "split": split}
    if isinstance(retriever, str):
        events.emit("eval", ns.name, retriever=retriever, split=split, **{m: out["overall"].get(m) for m in ("f2", "ndcg10", "n")})
    return out


def _run(svc, ns, retriever, inputs) -> dict:
    if isinstance(retriever, str):
        return svc.execute(ns, retriever, {"inputs": inputs})
    tmp = dict(retriever)
    tmp.setdefault("retriever_name", "_candidate")
    from .stages import STAGES, Ctx, render
    import time

    ctx = Ctx(ns, tmp, inputs, [ns.get("collections", c)["collection_id"] for c in tmp.get("collection_identifiers") or []])
    ctx.svc = svc
    docs: list[dict] = []
    t0 = time.perf_counter()
    for s in tmp["stages"]:
        docs = STAGES[s["stage_id"]](docs, render(s.get("parameters") or {}, inputs), ctx)
        ctx.first = False
    return {"documents": docs, "stage_statistics": {"total_duration_ms": round((time.perf_counter() - t0) * 1000, 2)}}


def _body(svc, ns, name: str) -> dict:
    from .stages import scope_name

    r = ns.get("retrievers", name)
    return {"retriever_name": r["retriever_name"], "description": r.get("description"),
            "collection_identifiers": [scope_name(ns, c) for c in r["collection_ids"]],
            "stages": copy.deepcopy(r["stages"]), "input_schema": r.get("input_schema") or {}}


def candidates(svc, ns, base: dict, cutoffs: dict | None = None) -> list[tuple[str, dict]]:
    """Variants of a retriever built from what the namespace has."""
    out: list[tuple[str, dict]] = []
    stages = base["stages"]
    fs_i = next((i for i, s in enumerate(stages) if s["stage_id"] == "feature_search"), None)
    colls = {c["collection_name"]: c for c in ns.list("collections")}
    if fs_i is not None:
        fs = stages[fs_i]
        q = fs["parameters"]["searches"][0]["query"]
        # each vector index of each collection, alone, and every index fused
        uris = [(n, v["feature_uri"]) for n, c in colls.items() for v in c.get("vector_indexes") or []
                if (v["feature_uri"].rsplit("/", 1)[-1] != "" and colls[n]["collection_id"])]
        for cname, uri in uris:
            b = copy.deepcopy(base)
            b["collection_identifiers"] = [cname]
            b["stages"][fs_i]["parameters"]["searches"] = [{"feature_uri": uri, "query": q, "top_k": 100}]
            out.append((f"layer:{cname}", b))
        if len(uris) > 1:
            b = copy.deepcopy(base)
            b["collection_identifiers"] = sorted({c for c, _ in uris})
            b["stages"][fs_i]["parameters"]["searches"] = [{"feature_uri": u, "query": q, "top_k": 100} for _, u in sorted(set(uris), key=lambda x: x[1])]
            out.append(("fused:all_layers", b))
    for k in (1, 3, 5, 10):
        b = copy.deepcopy(base)
        b["stages"].append({"stage_name": f"top_{k}", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": k}})
        out.append((f"limit_{k}", b))
    b = copy.deepcopy(base)
    b["stages"].append({"stage_name": "one_per_root", "stage_id": "group_by", "stage_type": "reduce",
                        "parameters": {"group_by_field": "root_object_id", "max_per_group": 1}})
    out.append(("one_per_root", b))
    for qtl, cut in (cutoffs or {}).items():
        b = copy.deepcopy(base)
        b["stages"].append({"stage_name": f"cutoff_q{qtl}", "stage_id": "score_threshold", "stage_type": "reduce",
                            "parameters": {"min_score": round(cut, 6)}})
        out.append((f"cutoff_q{qtl}", b))
    if not any(s["stage_id"] == "traverse_edge" for s in stages):
        roots = [n for n, c in colls.items() if (c.get("feature_extractor") or {}).get("parameters", {}).get("split_method") == "whole"
                 or c["source"]["type"] == "bucket" and not (c.get("feature_extractor") or {}).get("parameters", {}).get("split_method")]
        for parent in roots[:2]:
            b = copy.deepcopy(base)
            b["stages"].append({"stage_name": f"to_{parent}", "stage_id": "traverse_edge", "stage_type": "apply",
                                "parameters": {"follow": "lineage", "target_collection_id": parent, "include_evidence": True}})
            out.append((f"to_parent:{parent}", b))
    return out


def objective(s: dict) -> float:
    return s["f2"] - 0.5 * s.get("f2_se", 0.0)


def tune(svc, ns, retriever: str, dataset: dict, k: int = 10, rounds: int = 2, log=print,
         patience: int | None = None, min_gain: float = 0.0) -> dict:
    """Search variants for `rounds` rounds (each round extends the best so far), confirm on held-out.

    The search ends when a round finds nothing better, or, with `patience`, once that many variants in a row each gain
    less than `min_gain` (of the objective) over the best before them. `stopped` says which ended it. A smaller gain
    is still kept; it only does not reset the count."""
    if patience is not None and patience < 1:
        raise ValueError("patience is 1 or more")
    from . import events

    base = _body(svc, ns, retriever)
    base_t = evaluate(svc, ns, base, dataset, k, "tuning")
    events.emit("candidate", ns.name, retriever=retriever, candidate="baseline", round=0, best=True,
                stages=[s["stage_id"] for s in base["stages"]], body=base, **{m: base_t["overall"].get(m) for m in ("f2", "f2_se", "ndcg10", "n")})
    log(f"baseline {retriever}: tuning F2 {base_t['overall']['f2']} (n={base_t['overall']['n']})")
    best_name, best, best_s = "baseline", base, base_t["overall"]
    tried = [{"candidate": "baseline", "round": 0, **base_t["overall"]}]
    flat, stopped = 0, f"rounds: {rounds} done"
    for rnd in range(1, rounds + 1):
        improved = False
        for name, body in candidates(svc, ns, best, _cutoffs(svc, ns, best, dataset)):
            label = name if best_name == "baseline" else f"{best_name}+{name}"
            try:
                s = evaluate(svc, ns, body, dataset, k, "tuning")["overall"]
            except Exception as e:  # a candidate that can't run is recorded, the search goes on
                tried.append({"candidate": label, "round": rnd, "error": f"{type(e).__name__}: {e}"})
                continue
            tried.append({"candidate": label, "round": rnd, **s})
            log(f"  round {rnd} {label}: F2 {s['f2']} ± {s['f2_se']}  NDCG@10 {s['ndcg10']}")
            gain = objective(s) - objective(best_s)
            wins = gain > 1e-9
            flat = 0 if wins and gain >= min_gain else flat + 1
            if wins:
                best_name, best, best_s, improved = label, body, s, True
            events.emit("candidate", ns.name, retriever=retriever, candidate=label, round=rnd, best=wins,
                        stages=[x["stage_id"] for x in body["stages"]], collections=body.get("collection_identifiers"), body=body,
                        **{m: s.get(m) for m in ("f2", "f2_se", "ndcg10", "n")})
            if patience is not None and flat >= patience:
                break
        if patience is not None and flat >= patience:
            stopped = f"patience: {flat} variants in a row gained less than {min_gain}"
            break
        if not improved:
            stopped = f"no change helped in round {rnd}"
            break
    base_h = evaluate(svc, ns, base, dataset, k, "heldout")
    win_h = evaluate(svc, ns, best, dataset, k, "heldout") if best_name != "baseline" else base_h
    worse = [f for f, v in win_h["families"].items() if v.get("n") and v["f2"] + 1e-9 < base_h["families"].get(f, {}).get("f2", 0)]
    accepted = best_name != "baseline" and win_h["overall"]["f2"] > base_h["overall"]["f2"] and not worse
    log(f"picked {best_name}: held-out F2 {win_h['overall']['f2']} vs baseline {base_h['overall']['f2']}"
        + (f"; worse families: {', '.join(worse)}" if worse else "") + ("; accepted" if accepted else "; kept the baseline"))
    best = {k2: v for k2, v in best.items() if k2 != "retriever_name"}
    events.emit("decision", ns.name, retriever=retriever, picked=best_name, accepted=accepted,
                heldout_baseline=base_h["overall"].get("f2"), heldout_picked=win_h["overall"].get("f2"), worse_families=worse)
    return {"retriever": retriever, "picked": best_name, "accepted": accepted, "tuning": best_s,
            "heldout": {"baseline": base_h["overall"], "picked": win_h["overall"]},
            "families": {"baseline": base_h["families"], "picked": win_h["families"]}, "worse_families": worse,
            "body": best, "tried": tried, "stopped": stopped}


def _cutoffs(svc, ns, body: dict, dataset: dict) -> dict[int, float]:
    """Score cutoffs at quantiles of the scores this retriever returns on the tuning queries (a Mixpeek
    score_threshold takes an absolute score, so the candidates are absolute too)."""
    held = held_of(dataset)
    scores = []
    for q in dataset["queries"]:
        if q["query_id"] in held:
            continue
        for d in _run(svc, ns, body, q.get("query_input") or {"query": q.get("text")})["documents"][:20]:
            if d.get("score") is not None:
                scores.append(float(d["score"]))
    if len(scores) < 5:
        return {}
    scores.sort()
    return {qt: scores[int(qt / 100 * (len(scores) - 1))] for qt in (25, 50, 75, 90)}


__all__ = ["evaluate", "tune", "candidates", "heldout_ids", "held_of", "score_query", "metric", "METRICS", "Any"]
