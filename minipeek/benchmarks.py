"""Retriever benchmarks (backtests) on Mixpeek's API and shapes (api/retrievers/benchmarks/, shared/retrievers/benchmarks/):

    POST   /v1/retrievers/benchmarks                   CreateBenchmarkRequest -> BenchmarkResponse
    GET    /v1/retrievers/benchmarks/{benchmark_id}    -> BenchmarkResponse
    GET    /v1/retrievers/benchmarks?retriever_id&status&page&page_size -> BenchmarkListResponse
    DELETE /v1/retrievers/benchmarks/{benchmark_id}    -> 204

A benchmark replays recorded sessions (an execution of a retriever, with the interactions people had with its
results) through a baseline retriever and each candidate, and scores how well each ranks what people acted on: NDCG
and recall at 5, 10 and 20 against interaction-weighted relevance, the paired t-test on per-session NDCG@10, and
latency. The metric and comparison code is a port of Mixpeek's engine/retrievers/benchmarks/metrics.py and replay.py.
Mixpeek runs it as a task and answers `pending`; minipeek runs it inside the request and answers with the finished
benchmark. Records live in the namespace's mxp_retriever_benchmarks.

To compare two retriever configs on a labelled dataset instead of interactions, run an evaluation with candidates
(POST /v1/retrievers/{retriever_id}/evaluations), as on Mixpeek.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
from typing import Any

from . import signal_store as ss

BENCHMARKS = "mxp_retriever_benchmarks"
STATUSES = ("pending", "building_sessions", "replaying", "computing_metrics", "completed", "failed")
K_VALUES = (5, 10, 20)
DEFAULT_WEIGHTS = {"click": 1.0, "purchase": 3.0}


class BenchmarkError(ValueError):
    pass


# ---- metrics (engine/retrievers/benchmarks/metrics.py) -----------------------------------------------------------

def _relevance(interactions: list[dict], weights: dict[str, float]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for i in interactions:
        w = max([weights.get(t.lower(), 1.0) for t in i["interaction_types"]] or [0.0]) or 0.5
        scores[i["feature_id"]] = max(scores.get(i["feature_id"], 0), w)
    return scores


def _ndcg(ranking: list[str], rel: dict[str, float], k: int) -> float:
    dcg = sum(rel.get(f, 0.0) / math.log2(i + 2) for i, f in enumerate(ranking[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _mean_rank(pos: dict[str, int], items: set, max_rank: int) -> float | None:
    if not items:
        return None  # Mixpeek: float("inf"), which JSON can't carry
    return _mean([pos.get(f, max_rank) for f in items])


def alignment(ranking: list[str], interactions: list[dict], weights: dict[str, float]) -> dict:
    pos = {f: i for i, f in enumerate(ranking)}
    interacted = {i["feature_id"] for i in interactions}
    clicked = {i["feature_id"] for i in interactions if any(t.lower() in ("click", "long_view") for t in i["interaction_types"])}
    bought = {i["feature_id"] for i in interactions if any(t.lower() == "purchase" for t in i["interaction_types"])}
    deltas = [pos[i["feature_id"]] - i["position"] for i in interactions if i["feature_id"] in pos]
    rel = _relevance(interactions, weights)
    # keys are strings, as the JSON of Mixpeek's dict[int, float] reads
    return {"ndcg_at_k": {str(k): _ndcg(ranking, rel, k) for k in K_VALUES},
            "recall_at_k": {str(k): (len(set(ranking[:k]) & interacted) / len(interacted) if interacted else 0.0) for k in K_VALUES},
            "mean_rank_clicked": _mean_rank(pos, clicked, len(ranking)),
            "mean_rank_purchased": _mean_rank(pos, bought, len(ranking)) if bought else None,
            "avg_position_delta": _mean(deltas), "items_promoted": sum(1 for d in deltas if d < 0),
            "items_demoted": sum(1 for d in deltas if d > 0), "sessions_improved": 0, "sessions_degraded": 0,
            "sessions_neutral": 0}


def aggregate(rows: list[dict], baseline: list[dict] | None = None) -> dict:
    if not rows:
        return {"ndcg_at_k": {}, "mean_rank_clicked": 0.0, "mean_rank_purchased": None, "recall_at_k": {},
                "avg_position_delta": 0.0, "items_promoted": 0, "items_demoted": 0, "sessions_improved": 0,
                "sessions_degraded": 0, "sessions_neutral": 0}
    ks = list(rows[0]["ndcg_at_k"])
    clicked = [r["mean_rank_clicked"] for r in rows if r["mean_rank_clicked"] is not None]
    bought = [r["mean_rank_purchased"] for r in rows if r["mean_rank_purchased"] is not None]
    out = {"ndcg_at_k": {k: _mean([r["ndcg_at_k"].get(k, 0) for r in rows]) for k in ks},
           "recall_at_k": {k: _mean([r["recall_at_k"].get(k, 0) for r in rows]) for k in ks},
           "mean_rank_clicked": _mean(clicked), "mean_rank_purchased": _mean(bought) if bought else None,
           "avg_position_delta": _mean([r["avg_position_delta"] for r in rows]),
           "items_promoted": sum(r["items_promoted"] for r in rows), "items_demoted": sum(r["items_demoted"] for r in rows),
           "sessions_improved": 0, "sessions_degraded": 0, "sessions_neutral": 0}
    if baseline and len(baseline) == len(rows):
        k = "10" if "10" in ks else ks[0]
        for cur, base in zip(rows, baseline):
            c, b = cur["ndcg_at_k"].get(k, 0), base["ndcg_at_k"].get(k, 0)
            key = "sessions_improved" if c > b + 0.01 else "sessions_degraded" if c < b - 0.01 else "sessions_neutral"
            out[key] += 1
    return out


def _pct(xs: list[float], p: int) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    rank = p / 100 * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (rank - lo) * (xs[hi] - xs[lo])


def latency(ms: list[float]) -> dict:
    xs = sorted(ms)
    return {"p50_ms": _pct(xs, 50), "p90_ms": _pct(xs, 90), "p99_ms": _pct(xs, 99), "mean_ms": _mean(xs),
            "stage_latencies": {}}


# Student's t without scipy: the regularized incomplete beta by its continued fraction (Numerical Recipes betacf).
def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    return _ibeta(df / 2.0, 0.5, df / (df + t * t))


def _t_crit(df: int, p: float = 0.05) -> float:
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def significance(cand: list[float], base: list[float]) -> tuple[float | None, list[float] | None]:
    """Paired t-test p-value and the 95% interval of the mean difference (scipy.stats.ttest_rel, as Mixpeek uses).
    None when there are fewer than 2 pairs, the lists differ in length, or every difference is the same."""
    if len(cand) != len(base) or len(cand) < 2:
        return None, None
    diffs = [c - b for c, b in zip(cand, base)]
    n = len(diffs)
    mean = _mean(diffs)
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    if sd == 0:
        return None, None
    se = sd / n ** 0.5
    p = t_two_sided_p(mean / se, n - 1)
    tc = _t_crit(n - 1)
    return float(p), [mean - tc * se, mean + tc * se]


# ---- sessions and replay ----------------------------------------------------------------------------------------

def _filter(raw: Any) -> dict:
    f = {"retriever_ids": None, "taxonomy_node_ids": None, "time_range": None, "min_interactions": 1,
         "interaction_types": None, "sample_strategy": "random",
         "interaction_weights": {"weights": dict(DEFAULT_WEIGHTS)}, **(raw or {})}
    unknown = set(f) - {"retriever_ids", "taxonomy_node_ids", "time_range", "min_interactions", "interaction_types",
                        "sample_strategy", "interaction_weights"}
    if unknown:
        raise BenchmarkError(f"session_filter has unknown field(s) {sorted(unknown)}")
    if not isinstance(f["min_interactions"], int) or f["min_interactions"] < 1:
        raise BenchmarkError("session_filter.min_interactions is 1 or more")
    if f["sample_strategy"] not in ("random", "recent", "stratified"):
        raise BenchmarkError("session_filter.sample_strategy is random, recent or stratified")
    if f["taxonomy_node_ids"]:
        raise BenchmarkError("session_filter.taxonomy_node_ids is not implemented in minipeek: executions here carry "
                             "no taxonomy classification")
    return f


def sessions(ns, f: dict, count: int) -> list[dict]:
    """Recorded executions with interactions on their results, as ReplaySession dicts."""
    from .annotations import ts

    ss.flush_executions(ns)
    execs = {r.get("execution_id"): r for r in ss.rows(ns, ss.EXECUTIONS)}
    by_exe: dict[str, dict] = {}
    for r in ss.rows(ns, ss.INTERACTIONS):
        eid = r.get("execution_id")
        if not eid:
            continue
        e = execs.get(eid) or {}
        inputs = e.get("inputs") or (r.get("metadata") or {}).get("query_snapshot")
        rid = r.get("retriever_id") or e.get("retriever_id")
        if not inputs or not rid:
            continue
        s = by_exe.setdefault(eid, {"session_id": "rps_" + hashlib.sha256(eid.encode()).hexdigest()[:12],
                                    "source_execution_id": eid, "retriever_id": rid, "query_inputs": inputs,
                                    "interactions": {}, "timestamp": r.get("timestamp") or e.get("occurred_at"),
                                    "user_id": r.get("user_id")})
        it = s["interactions"].setdefault(r["feature_id"], {"feature_id": r["feature_id"], "position": int(r.get("position") or 0),
                                                            "interaction_types": [], "document_score": r.get("document_score")})
        it["interaction_types"] = sorted(set(it["interaction_types"]) | set(r.get("interaction_type") or []))
    out = []
    tr = f.get("time_range") or {}
    for s in by_exe.values():
        s["interactions"] = list(s["interactions"].values())
        if f["retriever_ids"] and s["retriever_id"] not in f["retriever_ids"]:
            continue
        if f["interaction_types"]:
            s["interactions"] = [i for i in s["interactions"] if set(i["interaction_types"]) & set(f["interaction_types"])]
        if len(s["interactions"]) < f["min_interactions"]:
            continue
        t = ts(s["timestamp"]) if s.get("timestamp") else 0.0
        if (tr.get("start") and t < ts(tr["start"])) or (tr.get("end") and t > ts(tr["end"])):
            continue
        out.append(s)
    if f["sample_strategy"] == "recent":
        out.sort(key=lambda s: str(s.get("timestamp") or ""), reverse=True)
    else:  # random, and stratified (no taxonomy to stratify by): a fixed seed, so a rerun replays the same sessions
        out.sort(key=lambda s: s["session_id"])
        random.Random(0).shuffle(out)
    return out[:count]


def _hash(r: dict) -> str:
    return hashlib.sha256(json.dumps({"stages": r.get("stages"), "collection_ids": r.get("collection_ids")},
                                     sort_keys=True, default=str).encode()).hexdigest()[:12]


def _replay(svc, ns, r: dict, sess: list[dict], weights: dict, baseline: list | None):
    import time

    rows, lat, errors, failed = [], [], {}, 0
    for s in sess:
        try:
            t0 = time.perf_counter()
            res = svc.execute(ns, r["retriever_id"], {"inputs": s["query_inputs"]}, mode="benchmark")
            lat.append((time.perf_counter() - t0) * 1000)
            ranking = [str(d.get("feature_id") or d.get("document_id")) for d in res["documents"]
                       if d.get("feature_id") or d.get("document_id")]
            rows.append(alignment(ranking, s["interactions"], weights))
        except Exception as e:  # a session that fails is counted, the replay goes on (Mixpeek's _replay_session)
            failed += 1
            msg = f"{type(e).__name__}: {e}"
            kind = msg.split(":")[0]
            errors[kind] = errors.get(kind, 0) + 1
    result = {"retriever_id": r["retriever_id"], "retriever_name": r["retriever_name"], "pipeline_hash": _hash(r),
              "metrics": aggregate(rows, baseline), "taxonomy_deltas": None, "latency": latency(lat),
              "cost_per_query_credits": None, "failed_sessions": failed, "error_summary": errors}
    return result, rows


def create(svc, ns, body: dict) -> dict:
    if not isinstance(body, dict):
        raise BenchmarkError("the body must be an object")
    unknown = set(body) - {"benchmark_name", "baseline_retriever_id", "candidate_retriever_ids", "session_filter", "session_count"}
    if unknown:
        raise BenchmarkError(f"unknown field(s) {sorted(unknown)}")
    name = body.get("benchmark_name")
    if not isinstance(name, str) or not 1 <= len(name) <= 255:
        raise BenchmarkError("benchmark_name is 1 to 255 characters")
    if not body.get("baseline_retriever_id") or not body.get("candidate_retriever_ids"):
        raise BenchmarkError("baseline_retriever_id and at least one candidate_retriever_ids are required")
    count = body.get("session_count", 1000)
    if not isinstance(count, int) or not 10 <= count <= 10000:
        raise BenchmarkError("session_count is from 10 to 10000")
    f = _filter(body.get("session_filter"))
    base = svc._get(ns, "retrievers", body["baseline_retriever_id"])  # 404 for an unknown retriever, as Mixpeek
    cands = [svc._get(ns, "retrievers", c) for c in body["candidate_retriever_ids"]]
    now = ss._now()
    rec = {"benchmark_id": f"bench_{secrets.token_hex(6)}", "benchmark_name": name,
           "baseline_retriever_id": base["retriever_id"], "candidate_retriever_ids": [c["retriever_id"] for c in cands],
           "session_filter": f, "session_count": count, "status": "pending", "results": None, "comparison": None,
           "created_at": now, "started_at": now, "completed_at": None, "error_message": None,
           "namespace_id": ns.id, "internal_id": "local"}
    sess = sessions(ns, f, count)
    if not sess:
        rec.update(status="failed", completed_at=ss._now(), error_message=(
            "No recorded session matches: a session is a retriever execution with at least "
            f"{f['min_interactions']} interaction(s) on its results (POST /v1/retrievers/interactions with its "
            "execution_id). Record interactions, or loosen session_filter."))
    else:
        weights = {**DEFAULT_WEIGHTS, **((f.get("interaction_weights") or {}).get("weights") or {})}
        results = []
        base_res, base_rows = _replay(svc, ns, base, sess, weights, None)
        results.append(base_res)
        base_ndcg = [m["ndcg_at_k"].get("10", 0) for m in base_rows]
        comps, recs = [], []
        for c in cands:
            if c["retriever_id"] == base["retriever_id"]:
                continue
            res, rows = _replay(svc, ns, c, sess, weights, base_rows)
            results.append(res)
            p, ci = significance([m["ndcg_at_k"].get("10", 0) for m in rows], base_ndcg)
            nd = {k: res["metrics"]["ndcg_at_k"].get(k, 0) - base_res["metrics"]["ndcg_at_k"].get(k, 0)
                  for k in res["metrics"]["ndcg_at_k"]}
            comps.append({"candidate_retriever_id": c["retriever_id"], "ndcg_delta": nd,
                          "recall_delta": {k: res["metrics"]["recall_at_k"].get(k, 0) - base_res["metrics"]["recall_at_k"].get(k, 0)
                                           for k in res["metrics"]["recall_at_k"]},
                          "latency_delta_ms": res["latency"]["mean_ms"] - base_res["latency"]["mean_ms"],
                          "cost_delta_credits": None, "p_value": p, "confidence_interval": ci,
                          "taxonomy_wins": [], "taxonomy_losses": []})
            d10 = nd.get("10", 0)
            if p is not None and p < 0.05:
                if d10 > 0.01:
                    recs.append(f"{c['retriever_id']}: Significant improvement (+{d10:.1%} NDCG@10, p={p:.3f})")
                elif d10 < -0.01:
                    recs.append(f"{c['retriever_id']}: Significant regression ({d10:.1%} NDCG@10, p={p:.3f})")
        rec.update(status="completed", completed_at=ss._now(), results=results,
                   comparison={"baseline_retriever_id": base["retriever_id"], "comparisons": comps,
                               "recommendation": "; ".join(recs) or None})
    ss.write(ns, BENCHMARKS, [{**rec, "document_id": rec["benchmark_id"], "signal_type": "retriever_benchmark"}])
    return public(rec)


def public(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("document_id", "collection_id", "signal_type", "namespace_id",
                                                      "internal_id")}


def _rows(ns) -> list[dict]:
    return ss.rows(ns, BENCHMARKS)


def get(ns, bid: str) -> dict:
    row = next((r for r in _rows(ns) if r.get("benchmark_id") == bid), None)
    if row is None:
        raise KeyError(f"Benchmark '{bid}' not found")
    return public(row)


def listing(ns, retriever_id: str | None, status: str | None, page: int, page_size: int) -> dict:
    if status is not None and status not in STATUSES:
        raise BenchmarkError(f"Invalid status: {status}. Valid values: {list(STATUSES)}")
    if page < 1 or not 1 <= page_size <= 100:
        raise BenchmarkError("page starts at 1 and page_size is from 1 to 100")
    rows = [public(r) for r in _rows(ns) if (status is None or r.get("status") == status) and (
        retriever_id is None or retriever_id == r.get("baseline_retriever_id") or retriever_id in (r.get("candidate_retriever_ids") or []))]
    rows.sort(key=lambda r: (r.get("created_at") or "", r["benchmark_id"]), reverse=True)
    return {"benchmarks": rows[(page - 1) * page_size: page * page_size], "total": len(rows), "page": page,
            "page_size": page_size}


def delete(ns, bid: str) -> None:
    get(ns, bid)
    c = ss.collection(ns, BENCHMARKS)
    ns.write_rows("collections", c["collection_id"], [r for r in _rows(ns) if r.get("benchmark_id") != bid])
