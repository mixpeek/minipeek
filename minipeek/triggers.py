"""Triggers, as Mixpeek's (POST /v1/triggers and the routes beside it; shared/triggers, api/triggers): run an action
when a schedule, an event or a condition says so. Here the actions are the lifecycle's own: cluster (re-cluster),
taxonomy_enrichment (re-enrich a collection) and retriever_execution (run a saved retriever).

Conditions, as api/triggers/conditions/evaluator.py evaluates them:
- volume: growth since the baseline, absolute (document_count) or as a ratio (document_count_percent); an absolute
  threshold between 0 and 1 is read as a ratio; fires at or above the threshold.
- drift: for a cluster action, cosine_drift (mean of 1 - the best cosine to the baseline's centroids over sampled
  document vectors); for a taxonomy action, js_divergence (the square root of the Jensen-Shannon divergence between
  the baseline's label distribution and the last 168 hours of assignments). Fires above the threshold.
- No baseline yet: capture one, never fire (volume: the count now; drift: the action's latest artifacts). After each
  successful run the baseline is captured again.
A fire waits out cooldown_seconds (event 300 s, conditional 3600 s by default). Evaluation runs in process when a batch
completes; minipeek has no scheduler, so a due cron or interval trigger fires at the next batch (docs/PARITY.md).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .cluster_triggers import EVENTS, TriggerError, _iso, _next_cron, cosine_drift

TYPES = ("cron", "interval", "event", "conditional")
ACTIONS = ("cluster", "taxonomy_enrichment", "retriever_execution")
NOT_HERE = ("batch_rerun", "collection_trigger", "alert_evaluation")
STATUSES = ("active", "paused", "disabled", "failed")
CONDITIONS = ("drift", "volume", "quality", "custom")
# Each schedule's keys and defaults, as shared/triggers/models.py declares them (required keys have no default).
SCHEDULE = {
    "cron": {"cron_expression": None, "timezone": "UTC"},
    "interval": {"interval_seconds": None, "start_immediately": False},
    "event": {"event_type": None, "event_threshold": 1, "collection_id": None, "cooldown_seconds": 300},
    "conditional": {"condition_type": None, "threshold": None, "metric": None, "collection_ids": None,
                    "check_interval_seconds": 3600, "cooldown_seconds": 3600, "webhook_url": None},
}
REQUIRED_SCHEDULE = {"cron": ("cron_expression",), "interval": ("interval_seconds",), "event": ("event_type",),
                     "conditional": ("condition_type", "threshold", "metric")}
REQUIRED_ACTION = {"cluster": ("cluster_id",), "taxonomy_enrichment": ("taxonomy_id", "collection_id"),
                   "retriever_execution": ("retriever_id",)}
LOOKBACK_S = 168 * 3600  # the taxonomy distribution's window (_get_taxonomy_label_distribution's hours_lookback)
KIND = "triggers"


# ---- the measures, as shared/triggers/conditions computes them -----------------------------------------------------

def volume(baseline_count: int, current_count: int, threshold: float, metric: str = "document_count") -> dict:
    growth = current_count - baseline_count
    ratio = growth / baseline_count if baseline_count > 0 else None
    details: dict[str, Any] = {}
    m = metric or "document_count"
    if m == "document_count" and 0 < threshold < 1:
        m = "document_count_percent"
        details["fractional_threshold_interpreted_as_percent"] = True
    error = None
    if m == "document_count_percent":
        exceeds = (ratio is not None and ratio >= threshold) if baseline_count > 0 else current_count > 0
        if baseline_count <= 0 and exceeds:
            details["baseline_zero_unbounded_growth"] = True
    elif m == "document_count":
        exceeds = growth >= threshold
    else:
        exceeds, error = False, f"unknown_volume_metric:{metric}"
    return {"baseline_count": baseline_count, "current_count": current_count, "growth": growth, "growth_ratio": ratio,
            "threshold": threshold, "exceeds_threshold": exceeds, "metric_type": m if error is None else str(metric),
            "details": details, "error": error}


def js_divergence(p: dict, q: dict) -> float:
    labels = sorted(set(p) | set(q))
    if not labels:
        return 0.0
    a = np.array([p.get(k, 0.0) for k in labels], dtype=float)
    b = np.array([q.get(k, 0.0) for k in labels], dtype=float)
    a = a / a.sum() if a.sum() > 0 else a
    b = b / b.sum() if b.sum() > 0 else b
    m = (a + b) / 2

    def kl(x, y):
        x, y = x + 1e-10, y + 1e-10
        return float(np.sum(x * np.log(x / y)))
    return float(math.sqrt((kl(a, m) + kl(b, m)) / 2))


def label_distribution(ns, taxonomy_id: str, now: float | None = None) -> dict[str, float]:
    """The taxonomy's assignments over the last 168 hours as {label: share}, from what apply_taxonomy recorded."""
    now = now or time.time()
    counts: dict[str, int] = {}
    for e in ns.list("taxonomy_events"):
        if e.get("taxonomy_id") == taxonomy_id and e.get("ts", 0) >= now - LOOKBACK_S:
            for label, n in (e.get("counts") or {}).items():
                if label:
                    counts[label] = counts.get(label, 0) + int(n)
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def record_assignments(ns, taxonomy_id: str, labels: list[str]) -> None:
    """One taxonomy_assignment record per apply: the labels it assigned, counted (Mixpeek's taxonomy_events)."""
    counts: dict[str, int] = {}
    for label in labels:
        if label:
            counts[str(label)] = counts.get(str(label), 0) + 1
    if counts:
        ns.put("taxonomy_events", {"taxonomy_id": taxonomy_id, "counts": counts, "ts": time.time()})


# ---- records -------------------------------------------------------------------------------------------------------

def public(t: dict) -> dict:
    out = {k: v for k, v in t.items() if not k.startswith("_")}
    out["is_overdue"] = bool(t.get("_next") and t.get("status") == "active" and time.time() > t["_next"] + 60)
    return out


def _schedule(t: dict, after: float) -> None:
    sc = t["schedule_config"]
    if t["trigger_type"] == "interval":
        t["_next"] = after + int(sc["interval_seconds"])
    elif t["trigger_type"] == "cron":
        t["_next"] = _next_cron(sc["cron_expression"], after)
    elif t["trigger_type"] == "conditional":
        t["_next"] = after + int(sc.get("check_interval_seconds") or 3600)
    else:
        t["_next"] = None
    t["next_scheduled_at"] = _iso(t["_next"])


def _check_schedule(tt: str, sc: dict) -> dict:
    unknown = sorted(set(sc) - set(SCHEDULE[tt]))
    if unknown:
        raise TriggerError(f"Invalid schedule configuration: unknown schedule_config key(s): {', '.join(unknown)}")
    missing = [k for k in REQUIRED_SCHEDULE[tt] if sc.get(k) in (None, "")]
    if missing:
        raise TriggerError(f"Invalid schedule configuration: {', '.join(missing)} required for a {tt} trigger")
    out = {k: sc.get(k, d) for k, d in SCHEDULE[tt].items() if k in sc or d is not None}
    if tt == "event" and out["event_type"] not in EVENTS:
        raise TriggerError(f"Invalid schedule configuration: event_type must be one of {', '.join(EVENTS)}")
    if tt == "conditional" and out["condition_type"] not in CONDITIONS:
        raise TriggerError(f"Invalid schedule configuration: condition_type must be one of {', '.join(CONDITIONS)}")
    if tt == "cron":
        _next_cron(out["cron_expression"], time.time())
    return out


def _check_action(svc, ns, at: str, ac: dict) -> dict:
    if at in NOT_HERE:
        raise TriggerError(f"action_type '{at}' is Mixpeek's but not available in minipeek; "
                           f"minipeek runs {', '.join(ACTIONS)}")
    if at not in ACTIONS:
        raise TriggerError(f"Invalid action configuration: Unknown action type: {at}")
    missing = [k for k in REQUIRED_ACTION[at] if not ac.get(k)]
    if missing:
        raise TriggerError(f"Invalid action configuration: {', '.join(missing)} required for {at}")
    out = dict(ac)
    if at == "cluster":
        out["cluster_id"] = svc._get(ns, "clusters", ac["cluster_id"])["cluster_id"]
    elif at == "taxonomy_enrichment":
        out["taxonomy_id"] = svc._get(ns, "taxonomies", ac["taxonomy_id"])["taxonomy_id"]
        out["collection_id"] = svc._get(ns, "collections", ac["collection_id"])["collection_id"]
    else:
        out["retriever_id"] = svc._get(ns, "retrievers", ac["retriever_id"])["retriever_id"]
    return out


def create(svc, ns, body: dict) -> dict:
    tt, at = body.get("trigger_type"), body.get("action_type")
    if tt not in TYPES:
        raise TriggerError(f"trigger_type must be one of {', '.join(TYPES)}")
    sc = _check_schedule(tt, dict(body.get("schedule_config") or {}))
    ac = _check_action(svc, ns, at, dict(body.get("action_config") or {}))
    status = body.get("status") or "active"
    if status not in STATUSES:
        raise TriggerError(f"status must be one of {', '.join(STATUSES)}")
    now = time.time()
    t = {"namespace_id": ns.id, "internal_id": "local", "action_type": at, "action_config": ac, "trigger_type": tt,
         "schedule_config": sc, "status": status, "last_triggered_at": None, "last_execution_task_id": None,
         "next_scheduled_at": None, "execution_count": 0, "consecutive_failures": 0, "last_execution_status": None,
         "last_execution_error": None, "event_counter": 0, "last_cooldown_at": None, "baseline_snapshot": None,
         "last_drift_measurement": None, "last_volume_measurement": None, "last_condition_check_at": None,
         "name": body.get("name"), "description": body.get("description"), "metadata": body.get("metadata"),
         "created_at": _iso(now), "updated_at": _iso(now), "created_by": None, "_history": []}
    _schedule(t, now - int(sc.get("interval_seconds") or 0) if sc.get("start_immediately") else now)
    return public(ns.put(KIND, t))


def get(ns, tid: str) -> dict:
    return ns.get(KIND, tid)


def listing(ns, body: dict) -> dict:
    rid = body.get("resource_id")
    rows = [t for t in ns.list(KIND)
            if all(not body.get(k) or t.get(k) == body[k] for k in ("action_type", "trigger_type", "status"))
            and (not rid or rid in (t.get("action_config") or {}).values())]
    rows.sort(key=lambda t: t.get(body.get("sort_by") or "created_at") or "", reverse=(body.get("direction") or "desc") == "desc")
    off, lim = int(body.get("offset") or 0), int(body.get("limit") or 50)
    return {"results": [public(t) for t in rows[off: off + lim]], "total": len(rows), "offset": off, "limit": lim}


def update(ns, tid: str, body: dict) -> dict:
    t = get(ns, tid)
    if body.get("schedule_config") is not None:
        t["schedule_config"] = _check_schedule(t["trigger_type"], {**t["schedule_config"], **body["schedule_config"]})
    for k in ("name", "description", "metadata", "status"):
        if body.get(k) is not None:
            if k == "status" and body[k] not in STATUSES:
                raise TriggerError(f"status must be one of {', '.join(STATUSES)}")
            t[k] = body[k]
    t["updated_at"] = _iso(time.time())
    _schedule(t, time.time())
    return public(ns.put(KIND, t))


def delete(ns, tid: str) -> dict:
    """As Mixpeek: a soft delete that sets status disabled (and keeps the record out of a manifest export)."""
    return update(ns, tid, {"status": "disabled"})


def history(ns, tid: str, offset: int = 0, limit: int = 50) -> dict:
    h = list(reversed(get(ns, tid).get("_history") or []))
    return {"trigger_id": tid, "executions": h[offset: offset + limit], "total": len(h), "offset": offset, "limit": limit}


# ---- evaluation ----------------------------------------------------------------------------------------------------

def _collections(svc, ns, t: dict) -> list[str]:
    sc, ac = t["schedule_config"], t["action_config"]
    if sc.get("collection_ids"):
        return list(sc["collection_ids"])
    if t["action_type"] == "cluster":
        return list((ns.find("clusters", ac["cluster_id"]) or {}).get("collection_ids") or [])
    if t["action_type"] == "taxonomy_enrichment":
        return [ac["collection_id"]]
    return list((ns.find("retrievers", ac["retriever_id"]) or {}).get("collection_ids") or [])


def _count(svc, ns, t: dict) -> int:
    return sum(len(ns.rows("collections", c)) for c in _collections(svc, ns, t) if ns.find("collections", c))


def _capture(svc, ns, t: dict) -> dict | None:
    """The baseline now: the document count, and for drift the action's latest artifacts."""
    snap: dict[str, Any] = {"document_count": _count(svc, ns, t), "captured_at": _iso(time.time())}
    if t["schedule_config"].get("condition_type") == "drift":
        if t["action_type"] == "cluster":
            cl = ns.find("clusters", t["action_config"]["cluster_id"]) or {}
            cents = (cl.get("last_run") or {}).get("centroids")
            if not cents:
                return None  # nothing to capture from until the cluster has run
            snap.update({"centroids": cents, "feature_uri": (cl.get("vector_config") or {}).get("feature_uri")})
        elif t["action_type"] == "taxonomy_enrichment":
            dist = label_distribution(ns, t["action_config"]["taxonomy_id"])
            if not dist:
                return None
            snap.update({"taxonomy_id": t["action_config"]["taxonomy_id"], "label_distribution": dist})
    return snap


def _drift(svc, ns, t: dict, base: dict, threshold: float) -> dict:
    from .cluster_triggers import _vectors

    if t["action_type"] == "cluster":
        cl = ns.find("clusters", t["action_config"]["cluster_id"])
        v = cosine_drift(_vectors(svc, ns, cl), base["centroids"]) if cl else None
        metric = "cosine_drift"
    elif t["action_type"] == "taxonomy_enrichment":
        cur = label_distribution(ns, t["action_config"]["taxonomy_id"])
        v = js_divergence(base["label_distribution"], cur) if cur else None
        metric = "js_divergence"
    else:
        v, metric = None, "unsupported"
    return {"drift_value": 0.0 if v is None else v, "threshold": threshold, "exceeds_threshold": v is not None and v > threshold,
            "metric_type": metric, "measured_at": _iso(time.time())}


def run_action(svc, ns, t: dict) -> dict:
    ac = t["action_config"]
    if t["action_type"] == "cluster":
        return {"run_id": svc.execute_cluster(ns, ac["cluster_id"])["run_id"]}
    if t["action_type"] == "taxonomy_enrichment":
        tax = svc._get(ns, "taxonomies", ac["taxonomy_id"])
        return svc.apply_taxonomy(ns, tax, ac.get("target_collection_id") or ac["collection_id"])
    out = svc.execute(ns, ac["retriever_id"], {"inputs": ac.get("inputs") or {}})
    return {"execution_id": out.get("execution_id"), "documents": len(out.get("documents") or [])}


def fire(svc, ns, t: dict, reason: str, value=None) -> dict:
    now = time.time()
    task_id = f"task_trg_{int(now * 1000)}"
    entry = {"execution_id": task_id, "task_id": task_id, "triggered_at": _iso(now), "trigger_reason": reason,
             "metric_value": value}
    try:
        entry["result"] = run_action(svc, ns, t)
        if entry["result"].get("run_id"):  # a cluster run is the task here (minipeek runs it in process)
            task_id = entry["execution_id"] = entry["task_id"] = entry["run_id"] = entry["result"]["run_id"]
        entry["status"] = "completed"
        t.update({"last_execution_status": "completed", "consecutive_failures": 0, "last_execution_error": None})
        if t["trigger_type"] == "conditional":
            t["baseline_snapshot"] = _capture(svc, ns, t) or t.get("baseline_snapshot")
    except Exception as e:  # noqa: BLE001 - recorded on the trigger, as Mixpeek records a failed execution
        entry.update({"status": "failed", "error": str(e)[:500]})
        t.update({"last_execution_status": "failed", "last_execution_error": str(e)[:500],
                  "consecutive_failures": t.get("consecutive_failures", 0) + 1})
    t.update({"execution_count": t.get("execution_count", 0) + 1, "last_triggered_at": _iso(now),
              "last_execution_task_id": task_id, "event_counter": 0, "last_cooldown_at": _iso(now),
              "_cooldown_until": now + int(t["schedule_config"].get("cooldown_seconds") or 0)})
    t.setdefault("_history", []).append(entry)
    _schedule(t, now)
    return entry


def execute(svc, ns, tid: str) -> dict:
    """POST /v1/triggers/{id}/execute: run the action now, as a TaskResponse."""
    t = get(ns, tid)
    entry = fire(svc, ns, t, "manual")
    ns.put(KIND, t)
    return {"task_id": entry["task_id"], "task_type": f"trigger_{t['action_type']}",
            "status": "COMPLETED" if entry["status"] == "completed" else "FAILED",
            "outputs": entry.get("result"), "error": entry.get("error")}


def evaluate(svc, ns, t: dict, written: dict[str, int]) -> dict | None:
    """One trigger after a batch; -> the history entry when it fired."""
    sc, tt, now = t["schedule_config"], t["trigger_type"], time.time()
    if now < t.get("_cooldown_until", 0):
        return None
    reason, value = None, None
    if tt == "event":
        watched = [sc["collection_id"]] if sc.get("collection_id") else _collections(svc, ns, t)
        n = sum(written.get(w, 0) for w in watched)
        if sc["event_type"] == "batch_completed":
            n = 1 if n or not sc.get("collection_id") else 0
        t["event_counter"] = t.get("event_counter", 0) + n
        if t["event_counter"] >= int(sc.get("event_threshold") or 1):
            reason, value = sc["event_type"], t["event_counter"]
    elif tt == "conditional":
        t["last_condition_check_at"] = _iso(now)
        threshold = float(sc["threshold"])
        base = t.get("baseline_snapshot")
        if base is None or (sc["condition_type"] == "drift" and not (base.get("centroids") or base.get("label_distribution"))):
            t["baseline_snapshot"] = _capture(svc, ns, t)  # a missing baseline is captured, never a reason to fire
        elif sc["condition_type"] == "volume":
            m = volume(int(base.get("document_count") or 0), _count(svc, ns, t), threshold, sc.get("metric"))
            t["last_volume_measurement"] = m
            if m["exceeds_threshold"]:
                reason, value = "volume", m["current_count"]
        elif sc["condition_type"] == "drift":
            m = _drift(svc, ns, t, base, threshold)
            t["last_drift_measurement"] = m
            if m["exceeds_threshold"]:
                reason, value = "drift", m["drift_value"]
        # quality and custom: Mixpeek does not evaluate them either
    elif t.get("_next") and now >= t["_next"]:
        reason = tt
    return fire(svc, ns, t, reason, value) if reason else None


def on_batch(svc, ns, batch: dict) -> list[dict]:
    written = {}
    for name, n in (batch.get("documents_written") or {}).items():
        c = ns.find("collections", name)
        if c:
            written[c["collection_id"]] = n
    fired = []
    for t in list(ns.list(KIND)):
        if t.get("status") != "active":
            continue
        e = evaluate(svc, ns, t, written)
        if e:
            fired.append(e)
        ns.put(KIND, t)
    return fired
