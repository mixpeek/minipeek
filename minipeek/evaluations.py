"""Evaluation runs on Mixpeek's API and shapes (api/retrievers/evaluations/controllers.py and models.py):

    POST /v1/retrievers/{retriever_id}/evaluations                    StartEvaluationRequest -> StartEvaluationResponse
    GET  /v1/retrievers/{retriever_id}/evaluations/{evaluation_id}    -> EvaluationRecord
    GET  /v1/retrievers/{retriever_id}/evaluations?status&dataset_name&page&page_size -> EvaluationListResponse

Mixpeek answers 202 and runs the evaluation as a task. minipeek runs it inside the request (a local retriever over a
dataset takes milliseconds per query), answers 202 with the finished status, and the task id resolves on
GET /v1/tasks/{task_id}. Records are rows in the namespace's mxp_retriever_evaluations, so they travel in a .mvs export.

Metrics are Mixpeek's (evaluate.metric): `<metric>_at_<k>` for each k in k_values and each multiple of R in
k_multiples_of_relevant, plus `map` and `mrr` without a cutoff. A dataset that lists which results were judged
(metadata.judged, as from_annotations writes) leaves unjudged results out of the scores and lists them in
review_queue, unless evaluation_config.unjudged is "false". Labelled time spans (metadata.spans) give span_match.

Abstention (Mixpeek's abstention_metrics and pass_rates): each of the dataset's metadata.no_answer_queries (queries
people judged and found nothing relevant for) marked by a judge with the label no_answer, or listed by hand without `marked`, is run too (one with `marked: false` only
had no result judged relevant, and is not scored), and abstains when the retriever returns nothing. When the
dataset has any, overall_metrics gets no_answer_queries, abstained, answered_wrongly and abstention_rate, and with the
`hit` metric also pass_rate_at_<k>: over every query, an answerable one passes on a hit and an unanswerable one when it
abstained. Each such query is a query_results row {query_id, status, no_answer: true, retrieved_count}. Ranking
metrics are over the dataset's queries only.
"""
from __future__ import annotations

import math
import secrets
import statistics
import time
from typing import Any

from . import signal_store as ss
from .evaluate import METRICS, _body, _run, metric
from .filters import get as field_at

EVALUATIONS = "mxp_retriever_evaluations"
CONFIG_DEFAULTS = {"k_values": [1, 5, 10, 20], "metrics": ["precision", "recall", "f1", "map", "ndcg", "mrr"],
                   "k_multiples_of_relevant": None, "stages": None, "repeats": 1, "span_min_overlap_s": 0.5,
                   "baseline_evaluation_id": None, "unjudged": "exclude", "span_start_field": "start_time",
                   "span_end_field": "end_time", "candidate_name": None}
STATUSES = ("pending", "in_progress", "completed", "failed")
# task_id -> (namespace_id, evaluation_id, status): GET /v1/tasks/{task_id} for a run started here
TASKS: dict[str, tuple[str, str, str]] = {}


class EvaluationError(ValueError):
    pass


def config(raw: Any) -> dict:
    """EvaluationConfig with its defaults. Anything minipeek can't do is refused, never ignored."""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise EvaluationError("evaluation_config must be an object")
    unknown = set(raw) - set(CONFIG_DEFAULTS)
    if unknown:
        raise EvaluationError(f"evaluation_config has unknown field(s) {sorted(unknown)}")
    c = {**CONFIG_DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    if not c["k_values"] or any(not isinstance(k, int) or k < 1 for k in c["k_values"]):
        raise EvaluationError("k_values must be positive integers")
    bad = [m for m in c["metrics"] or [] if m not in METRICS]
    if bad or not c["metrics"]:
        raise EvaluationError(f"unknown metric(s) {bad}: choose from {', '.join(METRICS)}")
    if c["k_multiples_of_relevant"] and min(c["k_multiples_of_relevant"]) < 1:
        raise EvaluationError("k_multiples_of_relevant entries must be 1 or greater")
    if not isinstance(c["repeats"], int) or not 1 <= c["repeats"] <= 5:
        raise EvaluationError("repeats is from 1 to 5")
    if c["unjudged"] not in ("exclude", "false"):
        raise EvaluationError("unjudged is 'exclude' or 'false'")
    if c["baseline_evaluation_id"]:
        raise EvaluationError("baseline_evaluation_id (the paired win/tie/loss verdict) is not implemented in minipeek; "
                              "run both evaluations and compare overall_metrics")
    return c


def _cutoffs(c: dict, relevant_count: int) -> dict[str, int]:
    out = {str(k): k for k in c["k_values"]}
    for m in c["k_multiples_of_relevant"] or []:
        out[f"{m}r"] = m * relevant_count
    return out


def _ids(docs: list[dict], field: str | None) -> list:
    """relevance.retrieved_ids: document ids, or the distinct values of the dataset's relevance_field."""
    if not field:
        return [d.get("feature_id") or d.get("document_id") for d in docs]
    out, seen = [], set()
    for d in docs:
        v = field_at(d, field)
        if v is not None and str(v) not in seen:
            seen.add(str(v))
            out.append(str(v))
    return out


def _scores(retrieved, relevant, rel_scores, c, cutoffs, shown=None) -> dict[str, float]:
    """`shown`: the ranking as returned, before unjudged results were taken out. hit (and pass_rate) score it, an
    unjudged result counting as not relevant, since they measure what the caller saw; the rest score `retrieved`."""
    m: dict[str, float] = {}
    for name in c["metrics"]:
        for label, k in cutoffs.items():
            ranked = shown if (name == "hit" and shown is not None) else retrieved
            m[f"{name}_at_{label}"] = metric(name, ranked, relevant, k, rel_scores)
        if name in ("map", "mrr"):
            m[name] = metric(name, retrieved, relevant, None, rel_scores)
    return m


def _span_hits(docs, ids, labelled, k, start_field, end_field, min_overlap) -> tuple[int, int]:
    matched = judged = 0
    for doc, rid in list(zip(docs, ids))[:k]:
        spans = [s for s in (labelled.get(rid) or []) if isinstance(s, (list, tuple)) and len(s) == 2]
        if not spans:
            continue
        judged += 1
        try:
            a, b = float(doc.get(start_field)), float(doc.get(end_field))
        except (TypeError, ValueError):
            continue
        if any(min(b, float(e)) - max(a, float(s0)) >= min_overlap for s0, e in spans):
            matched += 1
    return matched, judged


def metric_intervals(per_query: list[dict], resamples: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    """Mixpeek's performance.metric_intervals: a 95% bootstrap interval over queries, [low, high], for each mean
    metric. Same seed and draws as Mixpeek, so identical per-query metrics give identical intervals. Empty for fewer
    than two queries."""
    import numpy as np

    if len(per_query) < 2:
        return {}
    keys = sorted({k for m in per_query for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    n = len(per_query)
    picks = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    out: dict[str, list[float]] = {}
    for key in keys:
        values = np.array([float(m.get(key, 0.0)) for m in per_query])
        low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
        out[key] = [round(float(low), 6), round(float(high), 6)]
    return out


def abstention_metrics(rows: list[dict]) -> dict[str, float]:
    """Flat metrics for a dataset's unanswerable queries, from rows {query_id, returned}; empty when there were none."""
    if not rows:
        return {}
    abstained = sum(1 for r in rows if not r.get("returned"))
    return {"no_answer_queries": float(len(rows)), "abstained": float(abstained),
            "answered_wrongly": float(len(rows) - abstained), "abstention_rate": abstained / len(rows)}


def pass_rates(answerable: list[dict], no_answer_rows: list[dict]) -> dict[str, float]:
    """pass_rate_at_<k> over every query: a hit for an answerable one, nothing returned for an unanswerable one. Only
    with both hit metrics and no-answer queries."""
    if not no_answer_rows:
        return {}
    labels = sorted({k[len("hit_at_"):] for m in answerable for k in m if k.startswith("hit_at_")})
    if not labels:
        return {}
    abstained = sum(1 for r in no_answer_rows if not r.get("returned"))
    total = len(answerable) + len(no_answer_rows)
    return {f"pass_rate_at_{label}": (sum(m.get(f"hit_at_{label}", 0.0) for m in answerable) + abstained) / total
            for label in labels}


def _pct(xs: list[float], p: float):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[max(0, math.ceil(p / 100 * len(xs)) - 1)], 2)


def _has_value(qi: Any) -> bool:
    if not isinstance(qi, dict):
        return bool(str(qi or "").strip())
    return any((v.strip() if isinstance(v, str) else v) for v in qi.values())


def run(svc, ns, retriever_id: str, body: dict) -> dict:
    """StartEvaluationRequest -> StartEvaluationResponse, with the evaluation finished and stored."""
    from . import eval_datasets as ed

    if not isinstance(body, dict) or not body.get("dataset_name"):
        raise EvaluationError("dataset_name is required")
    r = svc._get(ns, "retrievers", retriever_id)
    rid = r["retriever_id"]
    base = config(body.get("evaluation_config"))
    try:
        dataset = ed.get(ns, body["dataset_name"])
    except KeyError:
        raise KeyError(f"evaluation dataset '{body['dataset_name']}' not found") from None
    cands = body.get("candidates")
    if cands is not None:
        if not isinstance(cands, list) or not cands or len(cands) > 10:
            raise EvaluationError("candidates holds 1 to 10 {name, stages}")
        if any(not isinstance(x, dict) or not x.get("name") or not x.get("stages") for x in cands):
            raise EvaluationError("each candidate needs a name and a non-empty stages list")
        started = [{"name": x["name"], **_one(svc, ns, r, dataset, {**base, "stages": x["stages"],
                                                                    "candidate_name": x["name"]})} for x in cands]
        first = started[0]
        return {"task_id": first["task_id"], "evaluation_id": first["evaluation_id"], "task_type": "retriever.evaluation",
                "status": first["status"], "created_at": ss._now(), "candidates": [
                    {"name": s["name"], "evaluation_id": s["evaluation_id"], "task_id": s["task_id"]} for s in started]}
    one = _one(svc, ns, r, dataset, base)
    return {"task_id": one["task_id"], "evaluation_id": one["evaluation_id"], "task_type": "retriever.evaluation",
            "status": one["status"], "created_at": ss._now(), "candidates": None}


def _one(svc, ns, r: dict, dataset: dict, c: dict) -> dict:
    rid = r["retriever_id"]
    eid, tid = f"eval_{secrets.token_hex(8)}", f"task_{secrets.token_hex(8)}"
    created = ss._now()
    target: Any = rid
    if c["stages"]:
        if not isinstance(c["stages"], list):
            raise EvaluationError("stages must be a list of stages")
        target = {**_body(svc, ns, r["retriever_name"]), "stages": c["stages"]}

    def execute(qi):
        t0 = time.perf_counter()
        res = svc.execute(ns, target, {"inputs": qi}) if isinstance(target, str) else _run(svc, ns, target, qi)
        return res["documents"], (time.perf_counter() - t0) * 1000

    meta = dataset.get("metadata") or {}
    judged_by_query = meta.get("judged") or {}
    spans_by_query = meta.get("spans") or {}
    field = dataset.get("relevance_field")
    rows, results, review, lat = [], [], [], []
    reachable = skipped = 0
    for q in dataset.get("queries") or []:
        qid, qi = q["query_id"], q.get("query_input")
        if not _has_value(qi):
            skipped += 1
            results.append({"query_id": qid, "status": "skipped", "error": "query_input has no value to search for"})
            continue
        try:
            runs = [execute(qi) for _ in range(c["repeats"])]
        except Exception as e:  # one query failing is recorded on its row; the run goes on, as Mixpeek's does
            skipped += 1
            results.append({"query_id": qid, "status": "skipped", "error": f"{type(e).__name__}: {e}"[:1000]})
            continue
        docs = runs[0][0]
        relevant = list(q.get("relevant_documents") or [])
        ids = _ids(docs, field)
        shown = list(ids)
        judged = judged_by_query.get(qid)
        if judged is not None and c["unjudged"] == "exclude":
            known = set(judged) | set(relevant)
            review += [{"query_id": qid, "document_id": x, "rank": i} for i, x in enumerate(ids, 1) if x not in known]
            ids = [x for x in ids if x in known]
        cut = _cutoffs(c, len(relevant))
        m = _scores(ids, relevant, q.get("relevance_scores"), c, cut, shown=shown)
        row = {"query_id": qid, "status": "evaluated", "error": None, "retrieved_count": len(ids),
               "relevant_count": len(relevant), "metrics": m, "latency_ms": [round(ms, 1) for _, ms in runs],
               "credits": [None for _ in runs]}
        if spans_by_query.get(qid):
            hit, j = _span_hits(docs, _ids(docs, None), spans_by_query[qid], max(cut.values()),
                                c["span_start_field"], c["span_end_field"], c["span_min_overlap_s"])
            row["span"] = {"matched": hit, "judged": j}
        repeats = [m] + [_scores(_ids(d, field), relevant, q.get("relevance_scores"), c, cut) for d, _ in runs[1:]]
        rows.append({**row, "repeat_values": repeats})
        results.append(row)
        lat += [ms for _, ms in runs]
        if set(ids) & set(relevant):
            reachable += 1

    # abstention: the queries people judged and found nothing for
    abst_rows = []
    for q in meta.get("no_answer_queries") or []:
        # marked "nothing fits" by a judge, or listed by hand. One whose judged results were only all not relevant
        # (marked False) may have a right answer nobody was shown, so it is not scored.
        if q.get("marked") is False:
            continue
        qid, qi = str(q.get("query_id") or ""), q.get("query_input") or {}
        try:
            if not _has_value(qi):
                raise ValueError(f"empty query_input {qi!r}")
            docs, _ms = execute(qi)
        except Exception as e:  # one bad query never fails the run
            skipped += 1
            results.append({"query_id": qid, "status": "skipped", "no_answer": True, "error": str(e)[:300]})
            continue
        abst_rows.append({"query_id": qid, "returned": len(docs)})
        results.append({"query_id": qid, "status": "evaluated", "no_answer": True, "retrieved_count": len(docs)})

    labels = list(_cutoffs(c, 0))
    overall: dict[str, float] = {}
    by_k: dict[str, dict] = {}
    for label in labels:
        by_k[label] = {}
        for name in c["metrics"]:
            vals = [x["metrics"].get(f"{name}_at_{label}", 0.0) for x in rows]
            by_k[label][name] = overall[f"{name}_at_{label}"] = sum(vals) / len(vals) if vals else 0.0
    for name in ("map", "mrr"):
        if name in c["metrics"]:
            vals = [x["metrics"].get(name, 0.0) for x in rows]
            overall[name] = sum(vals) / len(vals) if vals else 0.0
    overall.update(abstention_metrics(abst_rows))
    overall.update(pass_rates([x["metrics"] for x in rows], abst_rows))
    span_rows = [x["span"] for x in rows if (x.get("span") or {}).get("judged")]
    if span_rows:
        overall["span_match"] = sum(s["matched"] / s["judged"] for s in span_rows) / len(span_rows)

    total = len(dataset.get("queries") or [])
    status, error = "completed", None
    if total and not rows:
        errs = list(dict.fromkeys(x["error"] for x in results if x["status"] == "skipped" and x.get("error")))
        status = "failed"
        error = (f"No query executed successfully: 0 of {total} queries produced results ({skipped} skipped for "
                 "malformed input or retriever errors). Reporting 0.0 metrics would be indistinguishable from a real "
                 "zero-relevance result, so this run is failed rather than completed. "
                 + (f"First per-query error: '{errs[0][:300]}'." if errs else
                    "Verify the dataset's query_input keys match the retriever's declared input fields."))
    elif len(rows) >= 3 and not reachable:
        status = "failed"
        error = (f"None of the {len(rows)} evaluated queries retrieved ANY document listed in the dataset's "
                 "relevant_documents, so every metric here would be 0.0 for a reason that has nothing to do with "
                 "relevance. The usual cause is that the ground truth was built against a different collection: "
                 "rebuild the dataset against the collection this retriever searches, or grade by a field that "
                 "survives a rebuild (relevance_field).")
    by_repeat: dict[str, list] = {}
    for i in range(c["repeats"]):
        rr = [x["repeat_values"][i] for x in rows if len(x["repeat_values"]) > i]
        for key in (rr[0] if rr else {}):
            by_repeat.setdefault(key, []).append(sum(v.get(key, 0.0) for v in rr) / len(rr))
    now = ss._now()
    rec = {"evaluation_id": eid, "retriever_id": rid, "dataset_id": dataset["dataset_id"],
           "dataset_name": dataset["dataset_name"], "config": c, "status": status, "created_at": created,
           "updated_at": now, "completed_at": now, "namespace_id": ns.id, "internal_id": "local", "query_count": total,
           "overall_metrics": overall if status == "completed" else None,
           "metrics_by_k": by_k if status == "completed" else None, "total_queries": total,
           "evaluated_queries": len(rows), "skipped_queries": skipped, "error_message": error,
           "review_queue": review,
           "performance": {"repeats": c["repeats"], "executions": len(lat), "latency_p50_ms": _pct(lat, 50),
                           "latency_p95_ms": _pct(lat, 95), "cost_per_query_credits": None,
                           "metric_by_repeat": by_repeat,
                           "metric_variance": {k: (statistics.pvariance(v) if len(v) > 1 else 0.0)
                                               for k, v in by_repeat.items()},
                           "metric_interval": metric_intervals([x.get("metrics") or {} for x in rows])},
           "query_results": results, "baseline_evaluation_id": None, "weight_set_id": None, "verdict": None,
           "task_id": tid}
    ss.write(ns, EVALUATIONS, [{**rec, "document_id": eid, "signal_type": "retriever_evaluation"}])
    TASKS[tid] = (ns.id, eid, status)
    return {"evaluation_id": eid, "task_id": tid, "status": status}


def _public(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("document_id", "collection_id", "signal_type")}


def get(ns, retriever_id: str, evaluation_id: str) -> dict:
    row = next((x for x in ss.rows(ns, EVALUATIONS) if x.get("evaluation_id") == evaluation_id), None)
    if row is None:
        raise KeyError(f"Evaluation {evaluation_id} not found")
    if row.get("retriever_id") != retriever_id:
        raise KeyError(f"Evaluation {evaluation_id} not found for retriever {retriever_id}")
    return _public(row)


def listing(ns, retriever_id: str, status: str | None = None, dataset_name: str | None = None, page: int = 1,
            page_size: int = 20) -> dict:
    if status is not None and status not in STATUSES:
        raise EvaluationError(f"status is one of {', '.join(STATUSES)}")
    if page < 1 or not 1 <= page_size <= 1000:
        raise EvaluationError("page starts at 1 and page_size is from 1 to 1000")
    rows = [_public(x) for x in ss.rows(ns, EVALUATIONS) if x.get("retriever_id") == retriever_id
            and (status is None or x.get("status") == status) and (dataset_name is None or x.get("dataset_name") == dataset_name)]
    rows.sort(key=lambda x: (x.get("created_at") or "", x["evaluation_id"]), reverse=True)
    # per-query metrics are on the single record only, as on Mixpeek
    page_rows = [{**x, "query_results": [{**q, "metrics": None} for q in x.get("query_results") or []]}
                 for x in rows[(page - 1) * page_size: page * page_size]]
    return {"evaluations": page_rows, "total": len(rows), "page": page, "page_size": page_size}


def task(svc, task_id: str) -> dict | None:
    """Mixpeek's TaskResponse for an evaluation run started here (already finished)."""
    t = TASKS.get(task_id)
    if t is None:
        return None
    ns_id, eid, status = t
    return {"task_id": task_id, "task_type": "api_evaluations_run", "status": status.upper(),
            "inputs": {"evaluation_id": eid, "namespace_id": ns_id}, "outputs": {"evaluation_id": eid},
            "additional_data": {"evaluation_id": eid, "namespace_id": ns_id}, "error": None,
            "cancellation": None, "queue_position": None, "estimated_wait_minutes": None}
