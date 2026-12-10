"""Cluster triggers, as Mixpeek's (POST /v1/clusters/triggers and the routes beside it; shared/clusters/triggers):
re-clustering when data changes, which is the drift half of the clusters -> taxonomies lifecycle.

- event: documents_added / documents_updated (counted from batches into the cluster's collections, or the one named
  by collection_id) or batch_completed, fired at event_threshold, then held for cooldown_seconds.
- conditional: drift (cosine_drift: mean over up to 1000 sampled document vectors of 1 - the cosine similarity to
  the nearest baseline centroid, as shared/triggers/conditions/drift computes it) or volume (document_count) above
  threshold. The baseline is the centroids of the last run, captured after each run.
- interval and cron: due when next_scheduled_at has passed; minipeek has no scheduler process, so a due trigger fires
  at the next batch completion (the one divergence, listed in docs/PARITY.md).
Cloud stores a cluster trigger as a unified trigger (action_type cluster; api/clusters/triggers/services.py), and so
does minipeek: these routes are a view over minipeek/triggers.py, which evaluates every trigger the same way.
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


def _unified(ns) -> None:
    """Move records an older minipeek kept apart into the unified triggers, as Cloud stores every cluster trigger."""
    from . import triggers

    for old in list(ns.list("cluster_triggers")):
        sc = {k: v for k, v in (old.get("schedule_config") or {}).items() if k in triggers.SCHEDULE[old["trigger_type"]]}
        if old["trigger_type"] == "conditional":
            sc.setdefault("metric", {"drift": "cosine_drift", "volume": "document_count"}.get(sc.get("condition_type")))
        rec = {k: v for k, v in old.items() if k not in ("cluster_id", "execution_config", "last_execution_job_id",
                                                         "_baseline", "_last_metric_value")}
        rec.update({"action_type": "cluster", "schedule_config": sc, "last_execution_task_id": old.get("last_execution_job_id"),
                    "action_config": {"cluster_id": old["cluster_id"]} if old.get("cluster_id") else dict(old.get("execution_config") or {}),
                    "baseline_snapshot": {"centroids": old["_baseline"]} if old.get("_baseline") else None})
        ns.put("triggers", rec)
        ns.delete("cluster_triggers", old["trigger_id"])


def public(t: dict, ns=None) -> dict:
    """A unified cluster trigger in this route's shape (api/clusters/triggers/services._to_cluster_model)."""
    from . import triggers

    out = triggers.public(t)
    ac = t.get("action_config") or {}
    cl = (ns.find("clusters", ac["cluster_id"]) if ns is not None and ac.get("cluster_id") else None) or {}
    ec = ({"collection_ids": ac.get("collection_ids", []), "config": ac.get("config", {})} if ac.get("collection_ids")
          else {"collection_ids": cl.get("collection_ids", []), "config": cl.get("config", {})})
    out.update(cluster_id=ac.get("cluster_id"), execution_config=ec, last_execution_job_id=t.get("last_execution_task_id"))
    return out


def create(svc, ns, body: dict) -> dict:
    from . import triggers

    _unified(ns)
    if body.get("trigger_type") == "conditional":
        sc = body.get("schedule_config") or {}
        missing = [k for k in ("condition_type", "threshold", "metric") if sc.get(k) in (None, "")]
        if missing:
            raise TriggerError(f"schedule_config for a conditional trigger needs {', '.join(missing)}")
    if body.get("cluster_id"):
        ac = {"cluster_id": body["cluster_id"]}
    elif body.get("execution_config"):
        ac = dict(body["execution_config"])
    else:
        raise TriggerError("a trigger needs cluster_id or execution_config")
    if not ac.get("cluster_id"):
        raise TriggerError("minipeek runs a cluster trigger on a cluster: send cluster_id")
    t = triggers.create(svc, ns, {**{k: body.get(k) for k in ("trigger_type", "schedule_config", "status", "description")},
                                  "action_type": "cluster", "action_config": ac})
    return public(ns.get("triggers", t["trigger_id"]), ns)


def get(ns, tid: str) -> dict:
    _unified(ns)
    t = ns.get("triggers", tid)
    if t.get("action_type") != "cluster":
        from .store import NotFound

        raise NotFound("cluster_triggers", tid)
    return t


def listing(ns, body: dict) -> dict:
    _unified(ns)
    rows = [t for t in ns.list("triggers") if t.get("action_type") == "cluster"
            and (not body.get("cluster_id") or (t.get("action_config") or {}).get("cluster_id") == body["cluster_id"])
            and all(not body.get(k) or t.get(k) == body[k] for k in ("trigger_type", "status"))]
    rows.sort(key=lambda t: t.get(body.get("sort_by") or "created_at") or "", reverse=(body.get("direction") or "desc") == "desc")
    off, lim = int(body.get("offset") or 0), int(body.get("limit") or 50)
    return {"results": [public(t, ns) for t in rows[off: off + lim]], "total": len(rows), "offset": off, "limit": lim}


def update(ns, tid: str, body: dict) -> dict:
    from . import triggers

    get(ns, tid)
    triggers.update(ns, tid, {k: body.get(k) for k in ("schedule_config", "description", "status")})
    return public(ns.get("triggers", tid), ns)


def delete(ns, tid: str) -> dict:
    get(ns, tid)
    ns.delete("triggers", tid)
    return {"trigger_id": tid, "deleted": True}


def set_status(ns, tid: str, status: str) -> dict:
    return update(ns, tid, {"status": status})


def history(ns, tid: str, body: dict) -> dict:
    from . import triggers

    get(ns, tid)
    return triggers.history(ns, tid, int(body.get("offset") or 0), int(body.get("limit") or 50))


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
