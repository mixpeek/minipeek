"""Mixpeek's taxonomy step analytics: transitions, paths, available steps and saved runs.

A port of Cloud's api/taxonomies/analytics (routes, run history) and engine/taxonomies/analytics (the math). One
function per route; each takes (svc, ns, taxonomy_id, body or params) and returns Cloud's response dict.

Where the events come from. Cloud reads an append-only `taxonomy_events` table: the engine writes one
`taxonomy_assignment` row each time it assigns a label to a document, with a timestamp and a small metadata JSON
(the sequence id and covariates named by the taxonomy's `config.step_analytics`, plus `node_id`). minipeek keeps no
event log. Its documents carry the assignment itself (see service.apply_taxonomy):

- an inline-label taxonomy writes the label at the document's target field and appends
  {taxonomy_id, label, score} to `enrichments.taxonomies`; each such entry is read as one event.
- a retriever-based flat taxonomy writes `_internal._taxonomy_<prefix>_label`, `_score` and `_id`; that is read
  as one event, with `_id` as the node id.

So the events are rebuilt from the documents on every call, with the writer's rules (the stored step_analytics
names the timestamp, sequence id, step key and covariates). A document relabelled in place keeps only its latest
assignment, where Cloud would keep every one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from .filters import get
from .service import ApiError

RUNS_FILE = "taxonomy_analytics_runs.json"
EVENT_LIMIT = 100000  # Cloud's safety LIMIT on the events query
_runs_lock = threading.Lock()


class AnalyticsError(ApiError):
    """A refusal with its HTTP status: 422 for Cloud's ValidationError, 404 for NotFoundError."""


# ---- request validation (Cloud's pydantic models) --------------------------------------------------------------
def _req_str(body: dict, key: str) -> str:
    v = body.get(key)
    if not isinstance(v, str):
        raise AnalyticsError(422, f"{key}: Field required" if v is None else f"{key}: Input should be a valid string")
    return v


def _opt_int(body: dict, key: str, default: int | None, lo: int | None = None, hi: int | None = None) -> int | None:
    v = body.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise AnalyticsError(422, f"{key}: Input should be a valid integer")
    try:
        f = float(v)
    except ValueError:
        raise AnalyticsError(422, f"{key}: Input should be a valid integer") from None
    if f != int(f):
        raise AnalyticsError(422, f"{key}: Input should be a valid integer")
    v = int(f)
    if lo is not None and v < lo:
        raise AnalyticsError(422, f"{key}: Input should be greater than or equal to {lo}")
    if hi is not None and v > hi:
        raise AnalyticsError(422, f"{key}: Input should be less than or equal to {hi}")
    return v


def _covariate(c: Any) -> dict:
    if not isinstance(c, dict):
        raise AnalyticsError(422, "covariates: each covariate must be an object")
    for k in ("field_path", "name"):
        if not isinstance(c.get(k), str) or not c.get(k):
            raise AnalyticsError(422, f"covariates.{k}: Field required")
    t = c.get("covariate_type")
    if t not in ("categorical", "numeric", "embedding", "cluster_id"):
        raise AnalyticsError(422, "covariates.covariate_type: Input should be 'categorical', 'numeric', 'embedding' "
                                  "or 'cluster_id'")
    out = {"field_path": c["field_path"], "covariate_type": t, "name": c["name"],
           "binning_strategy": c.get("binning_strategy", "quartiles"),
           "clustering_method": c.get("clustering_method", "kmeans"), "n_clusters": c.get("n_clusters", 10)}
    return {k: v for k, v in out.items() if v is not None}


def _step_config(cfg: Any) -> dict | None:
    """StepAnalyticsConfig with its defaults, dumped without None values."""
    if not cfg:
        return None
    if not isinstance(cfg, dict):
        raise AnalyticsError(422, "override_step_analytics: Input should be a valid dictionary")
    for k in ("timestamp_field", "sequence_id_field"):
        if not isinstance(cfg.get(k), str):
            raise AnalyticsError(422, f"step_analytics.{k}: Field required")
    src = cfg.get("step_key_source") or "assignment_label"
    if src not in ("assignment_label", "assignment_node_id", "field_path"):
        raise AnalyticsError(422, "step_analytics.step_key_source: Input should be 'assignment_label', "
                                  "'assignment_node_id' or 'field_path'")
    if src == "field_path" and not cfg.get("step_key_field_path"):
        raise AnalyticsError(422, "step_key_field_path is required when step_key_source='field_path'")
    out = {"timestamp_field": cfg["timestamp_field"], "sequence_id_field": cfg["sequence_id_field"],
           "step_key_source": src, "step_key_field_path": cfg.get("step_key_field_path"),
           "covariates": [_covariate(c) for c in cfg.get("covariates") or []],
           "max_sequence_duration_days": cfg.get("max_sequence_duration_days")}
    return {k: v for k, v in out.items() if v is not None}


def _transition_params(body: dict, taxonomy_id: str) -> dict:
    """StepTransitionRequest.model_dump(exclude_none=True), after the route sets taxonomy_id from the path."""
    body = body or {}
    p = {"collection_id": _req_str(body, "collection_id"), "taxonomy_id": _req_str(body, "taxonomy_id"),
         "from_step": _req_str(body, "from_step"), "to_step": _req_str(body, "to_step"),
         "max_window_days": _opt_int(body, "max_window_days", None, 1, 365),
         "filters": body.get("filters"),
         "override_step_analytics": _step_config(body.get("override_step_analytics")),
         "min_support": _opt_int(body, "min_support", 10, 1)}
    if p["filters"] is not None and not isinstance(p["filters"], dict):
        raise AnalyticsError(422, "filters: Input should be a valid dictionary")
    p["taxonomy_id"] = taxonomy_id
    return {k: v for k, v in p.items() if v is not None}


def _path_params(body: dict, taxonomy_id: str) -> dict:
    """PathAnalysisRequest.model_dump(exclude_none=True). Its max_window_days has no bounds in Cloud."""
    body = body or {}
    p = {"collection_id": _req_str(body, "collection_id"), "taxonomy_id": _req_str(body, "taxonomy_id"),
         "from_step": _req_str(body, "from_step"), "to_step": _req_str(body, "to_step"),
         "max_path_length": _opt_int(body, "max_path_length", 10, 2, 20),
         "min_support": _opt_int(body, "min_support", 5, 1),
         "max_window_days": _opt_int(body, "max_window_days", None),
         "filters": body.get("filters")}
    if p["filters"] is not None and not isinstance(p["filters"], dict):
        raise AnalyticsError(422, "filters: Input should be a valid dictionary")
    p["taxonomy_id"] = taxonomy_id
    return {k: v for k, v in p.items() if v is not None}


# ---- events: rebuilt from documents with the writer's rules (engine/taxonomies/flows._emit_taxonomy_event) -------
def _resolve(doc: dict, path: str) -> Any:
    """shared/taxonomies/utils.resolve_document_field: the path at the root, then under the raw payload shapes."""
    if not isinstance(doc, dict) or not path:
        return None
    for cand in (path, f"_internal.metadata.{path}", f"metadata.{path}", f"payload.{path}",
                 f"payload._internal.metadata.{path}"):
        v = get(doc, cand)
        if v is not None:
            return v
    return None


def _set_nested(d: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    for p in parts[:-1]:
        nxt = d.get(p)
        if not isinstance(nxt, dict):
            nxt = d[p] = {}
        d = nxt
    d[parts[-1]] = value


def _parse_time(v: Any) -> datetime | None:
    """pd.to_datetime(..., utc=True) for the shapes minipeek stores. Numbers are epoch seconds here (minipeek's
    time unit); pandas would read a bare number as nanoseconds."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    if isinstance(v, (int, float)):
        try:
            return datetime.fromtimestamp(float(v), timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        if s.endswith("Z") or s.endswith("z"):
            s = s[:-1] + "+00:00"
        try:
            t = datetime.fromisoformat(s)
        except ValueError:
            try:
                return datetime.fromtimestamp(float(s), timezone.utc)
            except (ValueError, OverflowError, OSError):
                return None
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return None


def _ch_datetime(t: datetime) -> str:
    """How ClickHouse's JSON output renders DateTime64(3)."""
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _prefix(taxonomy_id: str) -> str:
    """The `_internal._taxonomy_<prefix>_` stem service.apply_taxonomy writes for a flat taxonomy."""
    raw = taxonomy_id[4:] if taxonomy_id.startswith("tax_") else taxonomy_id
    return f"_taxonomy_{re.sub(r'[^a-z0-9]+', '_', raw.lower()).strip('_') or 'taxonomy'}_"


def _assignments(tax: dict, doc: dict) -> list[dict]:
    """The taxonomy's assignments on one document, as {label, confidence_score, node_id}."""
    tid = tax["taxonomy_id"]
    if tax.get("labels"):
        # inline labels carry no node id in minipeek
        return [{"label": e.get("label"), "confidence_score": e.get("score"), "node_id": None}
                for e in ((doc.get("enrichments") or {}).get("taxonomies") or [])
                if isinstance(e, dict) and e.get("taxonomy_id") == tid]
    it = doc.get("_internal") or {}
    base = _prefix(tid)
    if it.get(f"{base}taxonomy_id") != tid:
        return []
    label, node = it.get(f"{base}label"), it.get(f"{base}id")
    if not label and not node:
        return []
    return [{"label": label, "confidence_score": it.get(f"{base}score"), "node_id": node}]


def _enrichment_time(doc: dict) -> Any:
    """Cloud stamps an event with the enrichment time when step_analytics names no timestamp. minipeek records no
    enrichment time, so the document's own _internal.updated_at or created_at stands in for it."""
    it = doc.get("_internal") or {}
    return it.get("updated_at") or it.get("created_at") or doc.get("updated_at") or doc.get("created_at")


def _events(ns, tax: dict) -> list[dict]:
    """Every successful assignment event of the taxonomy, oldest first (Cloud's ORDER BY timestamp ASC).

    Cloud's events query filters on namespace and taxonomy only, so documents of every collection count: the
    request's collection_id does not narrow it, in Cloud or here."""
    sa = ((tax.get("config") or {}).get("step_analytics")) or None
    out = []
    for c in ns.list("collections"):
        for doc in ns.rows("collections", c["collection_id"]):
            document_id = doc.get("document_id")
            if not document_id:
                continue
            for a in _assignments(tax, doc):
                label = a.get("label") or a.get("node_id")
                ts_value = None
                metadata: dict = {}
                if sa:
                    tf = sa.get("timestamp_field")
                    ts_value = _resolve(doc, tf) if tf else None
                    sf = sa.get("sequence_id_field")
                    seq = _resolve(doc, sf) if sf else None
                    if seq:
                        _set_nested(metadata, sf, str(seq))
                    for cov in sa.get("covariates") or []:
                        cv = _resolve(doc, cov.get("field_path"))
                        if cv is not None:
                            _set_nested(metadata, cov["field_path"], cv)
                    src = sa.get("step_key_source") or "assignment_label"
                    step_key = (a.get("label") if src == "assignment_label" else
                                a.get("node_id") if src == "assignment_node_id" else
                                _resolve(doc, sa.get("step_key_field_path")) if src == "field_path" else None)
                    if step_key:
                        label = str(step_key)
                if a.get("node_id"):
                    metadata.setdefault("node_id", a["node_id"])
                if not label:
                    continue
                t = _parse_time(ts_value) or _parse_time(_enrichment_time(doc))
                if t is None:
                    continue  # Cloud always has a timestamp; a document with none in minipeek has no event
                out.append({"timestamp": t, "document_id": str(document_id), "label": str(label),
                            "confidence_score": a.get("confidence_score"), "metadata": metadata})
    out.sort(key=lambda e: e["timestamp"])  # stable: ties keep document order
    return out


def _json_extract_string(metadata: Any, key: str) -> str:
    """ClickHouse JSONExtractString: '' for a missing key or a non-string value."""
    v = metadata.get(key) if isinstance(metadata, dict) else None
    return v if isinstance(v, str) else ""


def _query_events(ns, tax: dict, filters: dict | None) -> list[dict]:
    """StepAnalyticsService._query_taxonomy_events. Only `metadata.<key>` filters apply, each comparing the
    metadata's top-level <key> (one literal key, dots included) as a string; any other filter key is ignored."""
    events = _events(ns, tax)
    keys = {fp[len("metadata."):]: str(v) for fp, v in (filters or {}).items() if fp.startswith("metadata.")}
    if keys:
        events = [e for e in events if all(_json_extract_string(e["metadata"], k) == v for k, v in keys.items())]
    return events[:EVENT_LIMIT]


def _extract(metadata: dict, path: str) -> Any:
    if not path:
        return None
    cur: Any = metadata
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
        if cur is None:
            return None
    return cur


def _default_config() -> dict:
    return {"timestamp_field": "timestamp", "sequence_id_field": "document_id",
            "step_key_source": "assignment_label", "covariates": []}


def _event_rows(events: list[dict], config: dict) -> list[dict]:
    """_build_events_dataframe, then its sanitize and dedupe passes. Rows come back sorted by (sequence_id,
    event_time), each sequence's rows in time order."""
    rows = []
    for idx, ev in enumerate(events):
        seq = _extract(ev["metadata"], config.get("sequence_id_field"))
        if not seq:
            continue
        t = ev["timestamp"]
        step_key = ev.get("label") or ""
        if not step_key:
            continue
        row = {"idx": idx, "sequence_id": str(seq), "event_time": t, "step_key": str(step_key),
               "document_id": str(ev.get("document_id") or ""), "cov": {}}
        for cov in config.get("covariates") or []:
            v = _extract(ev["metadata"], cov["field_path"])
            name, ctype = cov["name"], cov["covariate_type"]
            if ctype in ("categorical", "cluster_id"):
                row["cov"][name] = str(v) if v is not None else None
            elif ctype == "numeric":
                try:
                    row["cov"][name] = float(v) if v is not None else None
                except (TypeError, ValueError):
                    row["cov"][name] = None
                if row["cov"][name] is not None and math.isnan(row["cov"][name]):
                    row["cov"][name] = None
            elif ctype == "embedding":
                row["cov"][name] = v
        rows.append(row)
    if not rows:
        return rows
    # sanitize: timestamps from 2000-01-01 up to a year ahead, sorted by sequence then time
    lo = datetime(2000, 1, 1, tzinfo=timezone.utc)
    hi = datetime.now(timezone.utc) + timedelta(days=365)
    rows = [r for r in rows if lo <= r["event_time"] <= hi]
    rows.sort(key=lambda r: (r["sequence_id"], r["event_time"], r["idx"]))
    # dedupe: the first (sequence_id, document_id, step_key)
    seen, out = set(), []
    for r in rows:
        k = (r["sequence_id"], r["document_id"], r["step_key"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _sequences(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["sequence_id"], []).append(r)
    return sorted(groups.items())  # pandas groupby sorts its keys


def _taxonomy(ns, taxonomy_id: str) -> dict:
    tax = ns.find("taxonomies", taxonomy_id)
    if not tax:
        raise AnalyticsError(404, f"Taxonomy {taxonomy_id} not found")
    return tax


def _stored_config(tax: dict) -> dict | None:
    return _step_config((tax.get("config") or {}).get("step_analytics"))


# ---- statistics (pandas' semantics: linear quantiles, sample standard deviation) --------------------------------
def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _duration_stats(durations: list[float]) -> dict:
    s = sorted(durations)
    n = len(s)
    mean = sum(s) / n
    # Series.std() is the sample deviation (ddof=1): NaN for a single value, as Cloud answers it
    std = math.sqrt(sum((x - mean) ** 2 for x in s) / (n - 1)) if n > 1 else float("nan")
    med = _quantile(s, 0.5)
    return {"mean": float(mean), "median": float(med), "p50": float(med), "p90": float(_quantile(s, 0.90)),
            "p95": float(_quantile(s, 0.95)), "std_dev": float(std), "min": float(s[0]), "max": float(s[-1])}


def _lift(rate: float, baseline: float) -> float:
    return rate / baseline if baseline > 0 else 1.0


def _predictor(field: str, value: str, group: list[dict], baseline: float) -> dict:
    count = len(group)
    converted = sum(1 for t in group if t["reached_to_step"])
    rate = converted / count if count > 0 else 0.0
    return {"field": field, "value": value, "count": int(count), "conversion_rate": rate,
            "lift": _lift(rate, baseline)}


def _qcut(values: list[float], q: int) -> list[int] | None:
    """pd.qcut(values, q, labels=..., duplicates='drop'): a bin index per value, or None where pandas raises
    (repeated edges leave fewer bins than labels)."""
    edges = list(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, q + 1)))
    if len(set(edges)) != q + 1:
        return None
    out = []
    for v in values:
        b = int(np.searchsorted(edges, v, side="left")) - 1
        out.append(min(max(b, 0), q - 1))
    return out


def _cluster(x: np.ndarray, method: str, n_clusters: int, min_support: int) -> np.ndarray | None:
    if method == "kmeans":
        try:
            from sklearn.cluster import KMeans

            return KMeans(n_clusters=min(n_clusters, len(x)), random_state=42).fit_predict(x)
        except ImportError:
            # minipeek's own kmeans when scikit-learn is absent: same k and seed, its own initialisation
            from .service import kmeans

            return kmeans(x.astype(np.float32), min(n_clusters, len(x)), 300, 42)[0]
    if method == "hdbscan":
        try:
            import hdbscan  # type: ignore

            return hdbscan.HDBSCAN(min_cluster_size=min_support).fit_predict(x)
        except ImportError:
            return None
    return None


def _predictor_lifts(transitions: list[dict], covariates: list[dict], baseline: float, min_support: int) -> list:
    """_compute_predictor_lifts: lift per covariate value, top 50 by |lift - 1|."""
    preds: list[dict] = []
    for cov in covariates:
        name, ctype = cov["name"], cov["covariate_type"]
        if not transitions or name not in transitions[0]["cov"]:
            continue
        if ctype in ("categorical", "cluster_id"):
            groups: dict[str, list[dict]] = {}
            for t in transitions:
                v = t["cov"].get(name)
                if v is None or v == "None":
                    continue
                groups.setdefault(v, []).append(t)
            for v in sorted(groups):
                if len(groups[v]) >= min_support:
                    preds.append(_predictor(name, str(v), groups[v], baseline))
        elif ctype == "numeric":
            have = [t for t in transitions if t["cov"].get(name) is not None]
            if not have:
                continue
            strategy = cov.get("binning_strategy")
            if strategy == "quartiles":
                q, labels = 4, ["Q1", "Q2", "Q3", "Q4"]
            elif strategy == "deciles":
                q, labels = 10, [f"D{i}" for i in range(1, 11)]
            else:
                continue  # Cloud skips "custom"
            bins = _qcut([t["cov"][name] for t in have], q)
            if bins is None:
                continue
            for b, label in enumerate(labels):
                group = [t for t, bi in zip(have, bins) if bi == b]
                if len(group) >= min_support:
                    preds.append(_predictor(name, label, group, baseline))
        elif ctype == "embedding":
            have = [t for t in transitions if t["cov"].get(name) is not None]
            if len(have) < min_support:
                continue
            try:
                x = np.stack([np.asarray(t["cov"][name], dtype=float) for t in have])
            except (ValueError, TypeError):
                continue
            try:
                labels_ = _cluster(x, cov.get("clustering_method") or "kmeans", cov.get("n_clusters") or 10,
                                   min_support)
            except Exception:  # noqa: BLE001  Cloud logs a clustering failure and skips the covariate
                continue
            if labels_ is None:
                continue
            for cid in sorted(set(int(c) for c in labels_)):
                if cid == -1:
                    continue
                group = [t for t, c in zip(have, labels_) if int(c) == cid]
                if len(group) >= min_support:
                    preds.append(_predictor(f"{name}_cluster", f"cluster_{cid}", group, baseline))
    preds.sort(key=lambda p: abs(p["lift"] - 1.0), reverse=True)
    return preds[:50]


# ---- the two analyses ---------------------------------------------------------------------------------------------
def _compute_transitions(ns, params: dict) -> dict:
    tax = _taxonomy(ns, params["taxonomy_id"])
    tid = params["taxonomy_id"]
    config = params.get("override_step_analytics") or _stored_config(tax) or _default_config()
    events = _query_events(ns, tax, params.get("filters"))
    if not events:
        raise AnalyticsError(422, f"No taxonomy events found for taxonomy {tid}")
    rows = _event_rows(events, config)
    if not rows:
        raise AnalyticsError(422, "No valid events could be extracted from ClickHouse events")
    from_step, to_step, window = params["from_step"], params["to_step"], params.get("max_window_days")
    transitions = []
    for seq, group in _sequences(rows):
        froms = [i for i, r in enumerate(group) if r["step_key"] == from_step]
        if not froms:
            continue
        fi = froms[0]
        fe = group[fi]
        t = {"sequence_id": seq, "reached_to_step": False, "duration_sec": None, "cov": dict(fe["cov"])}
        to = next((r for r in group[fi + 1:] if r["step_key"] == to_step), None)
        if to is not None:
            d = (to["event_time"] - fe["event_time"]).total_seconds()
            if window is None or d <= window * 86400:
                t["reached_to_step"], t["duration_sec"] = True, d
        transitions.append(t)
    count = len(transitions)
    # Cloud raises a KeyError (a 500) when no sequence holds from_step; this answers it as the support refusal
    if count < params["min_support"]:
        raise AnalyticsError(422, f"Insufficient data: only {count} sequences with '{from_step}' "
                                  f"(minimum {params['min_support']} required)")
    converted = sum(1 for t in transitions if t["reached_to_step"])
    rate = converted / count if count > 0 else 0.0
    durations = [t["duration_sec"] for t in transitions if t["reached_to_step"]]
    return {"from_step": from_step, "to_step": to_step, "count": count, "converted": converted,
            "conversion_rate": rate, "durations_sec": _duration_stats(durations) if converted > 0 else None,
            "top_predictors": _predictor_lifts(transitions, config.get("covariates") or [], rate,
                                               params["min_support"]),
            "metadata": {"collection_id": params["collection_id"], "taxonomy_id": tid,
                         "max_window_days": window, "total_events_analyzed": len(events),
                         "total_sequences": len({r["sequence_id"] for r in rows})}}


def _compute_paths(ns, params: dict) -> dict:
    tax = _taxonomy(ns, params["taxonomy_id"])
    tid = params["taxonomy_id"]
    config = _stored_config(tax) or _default_config()  # Cloud's path request has no override
    events = _query_events(ns, tax, params.get("filters"))
    if not events:
        raise AnalyticsError(422, f"No taxonomy events found for taxonomy {tid}")
    rows = _event_rows(events, config)
    if not rows:
        raise AnalyticsError(422, "No valid events could be extracted")
    from_step, to_step = params["from_step"], params["to_step"]
    window, max_len, support = params.get("max_window_days"), params["max_path_length"], params["min_support"]
    found: dict[tuple, dict] = {}
    total = completed = 0
    for _, group in _sequences(rows):
        fi = next((i for i, r in enumerate(group) if r["step_key"] == from_step), None)
        if fi is None:
            continue
        total += 1
        ti = next((i for i in range(fi + 1, len(group)) if group[i]["step_key"] == to_step), None)
        if ti is None:
            continue
        completed += 1  # counted before the length and window checks, as Cloud counts it
        seg = group[fi:ti + 1]
        if len(seg) > max_len:
            continue
        d = (seg[-1]["event_time"] - seg[0]["event_time"]).total_seconds()
        if window and d > window * 86400:
            continue
        p = tuple(r["step_key"] for r in seg)
        s = found.setdefault(p, {"count": 0, "total_duration": 0.0})
        s["count"] += 1
        s["total_duration"] += d
    if total < support:
        raise AnalyticsError(422, f"Insufficient data: only {total} sequences with '{from_step}' "
                                  f"(minimum {support} required)")
    paths = [{"path": list(p), "count": s["count"],
              "percentage": (s["count"] / completed * 100) if completed > 0 else 0.0,
              "avg_duration_sec": s["total_duration"] / s["count"]}
             for p, s in found.items() if s["count"] >= support]
    paths.sort(key=lambda x: x["count"], reverse=True)
    return {"from_step": from_step, "to_step": to_step, "total_sequences": total, "completed_sequences": completed,
            "completion_rate": completed / total if total > 0 else 0.0, "paths": paths[:100]}


# ---- run history: ns.dir / taxonomy_analytics_runs.json -----------------------------------------------------------
def _runs_path(ns):
    return ns.dir / RUNS_FILE


def _load_runs(ns) -> dict:
    p = _runs_path(ns)
    return json.loads(p.read_text()) if p.exists() else {}


def _write_runs(ns, runs: dict) -> None:
    p = _runs_path(ns)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(runs, indent=1, default=str))
    os.replace(tmp, p)


def _params_hash(analysis_type: str, collection_id: str, params: dict) -> str:
    payload = {"analysis_type": analysis_type, "collection_id": collection_id, "params": params}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_run(ns, analysis_type: str, params: dict, result: dict) -> dict:
    """save_run: upsert keyed by (taxonomy_id, analysis_type, params_hash); a repeat bumps run_count."""
    normalized = {k: v for k, v in params.items() if v is not None}
    h = _params_hash(analysis_type, params["collection_id"], normalized)
    tid = params["taxonomy_id"]
    with _runs_lock:
        runs = _load_runs(ns)
        existing = next((r for r in runs.values() if r.get("taxonomy_id") == tid
                         and r.get("analysis_type") == analysis_type and r.get("params_hash") == h), None)
        now = _now_iso()
        if existing:
            existing.update({"result": result, "status": "completed", "error_message": None,
                             "from_step": params["from_step"], "to_step": params["to_step"],
                             "collection_id": params["collection_id"], "params": normalized,
                             "run_count": int(existing.get("run_count", 1) or 1) + 1, "updated_at": now})
            rec = existing
        else:
            rec = {"run_id": f"taxrun_{secrets.token_urlsafe(12)}", "taxonomy_id": tid,
                   "collection_id": params["collection_id"], "analysis_type": analysis_type, "params": normalized,
                   "params_hash": h, "from_step": params["from_step"], "to_step": params["to_step"], "name": None,
                   "result": result, "status": "completed", "error_message": None, "run_count": 1,
                   "namespace_id": ns.id, "internal_id": "", "created_at": now, "updated_at": now}
            runs[rec["run_id"]] = rec
        _write_runs(ns, runs)
        return rec


def _run(ns, taxonomy_id: str, run_id: str) -> dict:
    rec = _load_runs(ns).get(run_id)
    if not rec or rec.get("taxonomy_id") != taxonomy_id:
        raise AnalyticsError(404, f"Analytics run '{run_id}' not found for taxonomy '{taxonomy_id}'")
    return rec


# ---- routes -------------------------------------------------------------------------------------------------------
def transitions(svc, ns, taxonomy_id: str, body: dict) -> dict:
    """POST /v1/taxonomies/{taxonomy_id}/analytics/transitions -> StepTransitionResponse; saves the run."""
    params = _transition_params(body, taxonomy_id)
    result = _compute_transitions(ns, params)
    try:
        _save_run(ns, "transitions", params, result)
    except Exception:  # noqa: BLE001  a failed save never fails the analytics answer, as in Cloud
        pass
    return result


def paths(svc, ns, taxonomy_id: str, body: dict) -> dict:
    """POST /v1/taxonomies/{taxonomy_id}/analytics/paths -> PathAnalysisResponse; saves the run."""
    params = _path_params(body, taxonomy_id)
    result = _compute_paths(ns, params)
    try:
        _save_run(ns, "paths", params, result)
    except Exception:  # noqa: BLE001
        pass
    return result


def available_steps(svc, ns, taxonomy_id: str, params: dict) -> dict:
    """GET /v1/taxonomies/{taxonomy_id}/analytics/available-steps?collection_id= -> AvailableStepsResponse.

    As in Cloud: every assignment event of the taxonomy counts (collection_id is echoed, never applied), with no
    sequence id needed; sequence_count is distinct document ids; an unknown taxonomy answers zero steps."""
    collection_id = (params or {}).get("collection_id")
    if not isinstance(collection_id, str):
        raise AnalyticsError(422, "collection_id: Field required")
    tax = ns.find("taxonomies", taxonomy_id)
    events = _events(ns, tax) if tax else []
    empty = {"taxonomy_id": taxonomy_id, "collection_id": collection_id, "total_events": 0, "total_sequences": 0,
             "steps": []}
    if not events:
        return empty
    by: dict[str, dict] = {}
    for e in events:
        s = by.setdefault(e["label"], {"n": 0, "docs": set(), "first": e["timestamp"], "last": e["timestamp"]})
        s["n"] += 1
        s["docs"].add(e["document_id"])
        s["first"], s["last"] = min(s["first"], e["timestamp"]), max(s["last"], e["timestamp"])
    steps = [{"step_key": k, "event_count": s["n"], "sequence_count": len(s["docs"]),
              "first_seen": _ch_datetime(s["first"]), "last_seen": _ch_datetime(s["last"])}
             for k, s in sorted(by.items(), key=lambda kv: (-kv[1]["n"], kv[0]))]
    return {"taxonomy_id": taxonomy_id, "collection_id": collection_id,
            "total_events": sum(s["event_count"] for s in steps),
            "total_sequences": len({e["document_id"] for e in events}), "steps": steps}


def list_runs(svc, ns, taxonomy_id: str, params: dict) -> dict:
    """GET /v1/taxonomies/{taxonomy_id}/analytics/runs -> TaxonomyAnalyticsRunListResponse, newest first."""
    params = params or {}
    atype = params.get("analysis_type")
    if atype is not None and atype not in ("transitions", "paths"):
        raise AnalyticsError(422, "analysis_type: Input should be 'transitions' or 'paths'")
    page = _opt_int(params, "page", 1, 1)
    page_size = _opt_int(params, "page_size", 20, 1, 100)
    coll = params.get("collection_id")
    runs = [r for r in _load_runs(ns).values() if r.get("taxonomy_id") == taxonomy_id
            and (atype is None or r.get("analysis_type") == atype) and (not coll or r.get("collection_id") == coll)]
    runs.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    skip = (page - 1) * page_size
    return {"runs": runs[skip:skip + page_size], "total": len(runs), "page": page, "page_size": page_size}


def get_run(svc, ns, taxonomy_id: str, run_id: str) -> dict:
    """GET /v1/taxonomies/{taxonomy_id}/analytics/runs/{run_id} -> TaxonomyAnalyticsRun; 404 when absent."""
    return _run(ns, taxonomy_id, run_id)


def rerun(svc, ns, taxonomy_id: str, run_id: str) -> dict:
    """POST /v1/taxonomies/{taxonomy_id}/analytics/runs/{run_id}/rerun -> the fresh result; the saved run is
    updated in place and its run_count goes up."""
    rec = _run(ns, taxonomy_id, run_id)
    body = {**(rec.get("params") or {}), "taxonomy_id": taxonomy_id}
    if rec.get("analysis_type") == "transitions":
        params = _transition_params(body, taxonomy_id)
        result = _compute_transitions(ns, params)
    else:
        params = _path_params(body, taxonomy_id)
        result = _compute_paths(ns, params)
    try:
        _save_run(ns, rec.get("analysis_type") or "paths", params, result)
    except Exception:  # noqa: BLE001
        pass
    return result
