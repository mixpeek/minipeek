"""Cluster triggers, as Mixpeek's (POST /v1/clusters/triggers and the routes beside it; shared/clusters/triggers):
re-clustering when data changes, which is the drift half of the clusters -> taxonomies lifecycle.

- event: documents_added / documents_updated (counted from batches into the cluster's collections, or the one named
  by collection_id) or batch_completed, fired at event_threshold, then held for cooldown_seconds.
- conditional: drift (cosine_drift: mean over up to 1000 sampled document vectors of 1 - the cosine similarity to
  the nearest baseline centroid, as shared/triggers/conditions/drift computes it) or volume (document_count) above
  threshold. The baseline is the centroids of the last run, captured after each run.
- interval and cron: due when next_scheduled_at has passed; minipeek has no scheduler process, so a due trigger fires
  at the next batch completion (the one divergence, listed in docs/PARITY.md).
Evaluation runs in process when a batch completes; a fire is execute_cluster, recorded in the trigger's history.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

TYPES = ("cron", "interval", "event", "conditional")
REQUIRED = {"cron": ("cron_expression",), "interval": ("interval_seconds",), "event": ("event_type",),
            "conditional": ("condition_type", "threshold")}
EVENTS = ("documents_added", "documents_updated", "batch_completed")
CONDITIONS = ("drift", "volume", "quality", "custom")


class TriggerError(ValueError):
    pass


def _iso(t: float | None) -> str | None:
    return datetime.fromtimestamp(t, timezone.utc).isoformat() if t else None


def _next_cron(expr: str, after: float) -> float | None:
    """The next minute matching a 5-field cron expression (*, numbers, lists, ranges, */n), up to a year ahead."""
    def field(spec, lo, hi):
        out = set()
        for part in spec.split(","):
            step = 1
            if "/" in part:
                part, st = part.split("/")
                step = int(st)
            a, b = (lo, hi) if part == "*" else (map(int, part.split("-")) if "-" in part else (int(part), int(part)))
            out.update(range(a, b + 1, step))
        return out
    try:
        mi, hr, dom, mon, dow = expr.split()
        sets = (field(mi, 0, 59), field(hr, 0, 23), field(dom, 1, 31), field(mon, 1, 12), field(dow, 0, 6))
    except ValueError:
        raise TriggerError(f"cron_expression '{expr}' is not a 5-field cron expression") from None
    t = (int(after) // 60 + 1) * 60
    for _ in range(366 * 24 * 60):
        d = datetime.fromtimestamp(t, timezone.utc)
        if (d.minute in sets[0] and d.hour in sets[1] and d.day in sets[2] and d.month in sets[3]
                and (d.weekday() + 1) % 7 in sets[4]):
            return float(t)
        t += 60
    return None


def _schedule(trig: dict, after: float) -> None:
    sc = trig["schedule_config"]
    if trig["trigger_type"] == "interval":
        trig["_next"] = after + int(sc["interval_seconds"])
    elif trig["trigger_type"] == "cron":
        trig["_next"] = _next_cron(sc["cron_expression"], after)
    else:
        trig["_next"] = None
    trig["next_scheduled_at"] = _iso(trig["_next"])


def public(t: dict) -> dict:
    return {k: v for k, v in t.items() if not k.startswith("_")}


def create(svc, ns, body: dict) -> dict:
    tt = body.get("trigger_type")
    if tt not in TYPES:
        raise TriggerError(f"trigger_type must be one of {', '.join(TYPES)}")
    sc = dict(body.get("schedule_config") or {})
    missing = [k for k in REQUIRED[tt] if sc.get(k) in (None, "")]
    if missing:
        raise TriggerError(f"schedule_config for a {tt} trigger needs {', '.join(missing)}")
    if tt == "event":
        if sc["event_type"] not in EVENTS:
            raise TriggerError(f"event_type must be one of {', '.join(EVENTS)}")
        sc.setdefault("event_threshold", 1)
        sc.setdefault("cooldown_seconds", 300)
    if tt == "conditional":
        if sc["condition_type"] not in CONDITIONS:
            raise TriggerError(f"condition_type must be one of {', '.join(CONDITIONS)}")
        sc.setdefault("metric", {"drift": "cosine_drift", "volume": "document_count"}.get(sc["condition_type"]))
    if tt == "cron":
        _next_cron(sc["cron_expression"], time.time())  # validates
    cluster = svc._get(ns, "clusters", body["cluster_id"]) if body.get("cluster_id") else None
    ec = body.get("execution_config") or ({"collection_ids": cluster["collection_ids"], "config": {}} if cluster else None)
    if not cluster and not ec:
        raise TriggerError("a trigger needs cluster_id or execution_config")
    now = time.time()
    trig = {"cluster_id": cluster["cluster_id"] if cluster else None, "namespace_id": ns.id, "internal_id": "local",
            "execution_config": ec, "trigger_type": tt, "schedule_config": sc,
            "status": body.get("status") or "active", "last_triggered_at": None, "last_execution_job_id": None,
            "next_scheduled_at": None, "execution_count": 0, "consecutive_failures": 0, "last_execution_status": None,
            "last_execution_error": None, "event_counter": 0, "last_cooldown_at": None, "created_at": _iso(now),
            "updated_at": _iso(now), "created_by": None, "description": body.get("description"), "_history": []}
    _schedule(trig, now if not sc.get("start_immediately") else now - int(sc.get("interval_seconds") or 0))
    if cluster and (cluster.get("last_run") or {}).get("centroids"):
        trig["_baseline"] = cluster["last_run"]["centroids"]
    return public(ns.put("cluster_triggers", trig))


def get(ns, tid: str) -> dict:
    return ns.get("cluster_triggers", tid)


def listing(ns, body: dict) -> dict:
    rows = [t for t in ns.list("cluster_triggers")
            if all(not body.get(k) or t.get(k) == body[k] for k in ("cluster_id", "trigger_type", "status"))]
    rows.sort(key=lambda t: t.get(body.get("sort_by") or "created_at") or "", reverse=(body.get("direction") or "desc") == "desc")
    off, lim = int(body.get("offset") or 0), int(body.get("limit") or 50)
    return {"results": [public(t) for t in rows[off: off + lim]], "total": len(rows), "offset": off, "limit": lim}


def update(ns, tid: str, body: dict) -> dict:
    t = get(ns, tid)
    for k in ("schedule_config", "description", "status"):
        if k in body and body[k] is not None:
            t[k] = {**t["schedule_config"], **body[k]} if k == "schedule_config" else body[k]
    t["updated_at"] = _iso(time.time())
    _schedule(t, time.time())
    return public(ns.put("cluster_triggers", t))


def set_status(ns, tid: str, status: str) -> dict:
    return update(ns, tid, {"status": status})


def history(ns, tid: str, body: dict) -> dict:
    t = get(ns, tid)
    h = list(reversed(t.get("_history") or []))
    off, lim = int(body.get("offset") or 0), int(body.get("limit") or 50)
    return {"trigger_id": tid, "executions": h[off: off + lim], "total": len(h), "offset": off, "limit": lim}


# ---- evaluation ----------------------------------------------------------------------------------------------------

def _vectors(svc, ns, cluster: dict, limit: int = 1000) -> np.ndarray:
    from . import embed

    out = embed.parse_uri(cluster["vector_config"]["feature_uri"])[2]
    xs = [d["_vectors"][out] for cid in cluster["collection_ids"] for d in ns.rows("collections", cid)
          if (d.get("_vectors") or {}).get(out) is not None]
    if len(xs) > limit:  # an even sample, so the value is the same on every evaluation of the same data
        xs = xs[:: max(1, len(xs) // limit)][:limit]
    return np.asarray(xs, dtype=np.float32)


def cosine_drift(vectors: np.ndarray, centroids) -> float | None:
    c = np.asarray(centroids, dtype=np.float32)
    if not len(vectors) or not len(c):
        return None
    v = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    return float(np.mean(1.0 - (v @ c.T).max(axis=1)))


def _fire(svc, ns, t: dict, reason: str, value=None) -> None:
    now = time.time()
    entry = {"triggered_at": _iso(now), "trigger_reason": reason, "metric_value": value}
    try:
        run = svc.execute_cluster(ns, t["cluster_id"])
        cl = svc._get(ns, "clusters", t["cluster_id"])
        t["_baseline"] = (cl.get("last_run") or {}).get("centroids")
        t.update({"last_execution_job_id": run["run_id"], "last_execution_status": "completed", "consecutive_failures": 0,
                  "last_execution_error": None})
        entry.update({"execution_id": run["run_id"], "run_id": run["run_id"], "status": "completed"})
    except Exception as e:  # noqa: BLE001 - recorded on the trigger, as Mixpeek records a failed execution
        t.update({"last_execution_status": "failed", "last_execution_error": str(e)[:500],
                  "consecutive_failures": t.get("consecutive_failures", 0) + 1})
        entry.update({"status": "failed", "error": str(e)[:500]})
    t["execution_count"] = t.get("execution_count", 0) + 1
    t["last_triggered_at"] = _iso(now)
    t["event_counter"] = 0
    t["last_cooldown_at"] = _iso(now)
    t["_cooldown_until"] = now + int(t["schedule_config"].get("cooldown_seconds") or 0)
    t.setdefault("_history", []).append(entry)
    _schedule(t, now)


def on_batch(svc, ns, batch: dict) -> list[dict]:
    """Evaluate every active trigger after a batch; -> the history entries of the triggers that fired."""
    fired = []
    written_by_id = {}
    for name, n in (batch.get("documents_written") or {}).items():
        c = ns.find("collections", name)
        if c:
            written_by_id[c["collection_id"]] = n
    for t in list(ns.list("cluster_triggers")):
        if t.get("status") != "active" or not t.get("cluster_id"):
            continue
        cl = ns.find("clusters", t["cluster_id"])
        if cl is None:
            continue
        sc, tt, now = t["schedule_config"], t["trigger_type"], time.time()
        reason, value = None, None
        if tt == "event":
            watched = [sc["collection_id"]] if sc.get("collection_id") else cl["collection_ids"]
            watched = [(ns.find("collections", w) or {}).get("collection_id", w) for w in watched]
            n = sum(written_by_id.get(w, 0) for w in watched)
            if sc["event_type"] == "batch_completed":
                n = 1 if n or not sc.get("collection_id") else 0
            t["event_counter"] = t.get("event_counter", 0) + n
            if t["event_counter"] >= int(sc.get("event_threshold") or 1) and now >= t.get("_cooldown_until", 0):
                reason, value = sc["event_type"], t["event_counter"]
        elif tt == "conditional":
            if sc["condition_type"] == "drift":
                base = t.get("_baseline") or (cl.get("last_run") or {}).get("centroids")
                value = cosine_drift(_vectors(svc, ns, cl), base) if base else None
                if value is None and not base:
                    reason = "no baseline yet"  # the first run captures one
                elif value is not None and value > float(sc["threshold"]):
                    reason = "drift"
            elif sc["condition_type"] == "volume":
                value = sum(len(ns.rows("collections", c)) for c in cl["collection_ids"])
                if value > float(sc["threshold"]):
                    reason = "volume"
            t["_last_metric_value"] = value
        elif t.get("_next") and now >= t["_next"]:
            reason = tt
        if reason:
            _fire(svc, ns, t, reason, value)
            fired.append(t["_history"][-1])
        ns.put("cluster_triggers", t)
    return fired
