"""A collection's documents, aggregated and counted by value, on Mixpeek's routes and shapes:

    POST /v1/collections/{c}/documents/aggregate   DocumentAggregationRequest -> DocumentAggregationResponse
    POST /v1/collections/{c}/documents/distinct    DistinctValuesRequest -> DistinctValuesResponse

Ported from Mixpeek's client-side aggregation provider (clients/interfaces/metadata/aggregation/
client_side_provider.py), the one that runs over MVS: filters (a flat map, one {field, operator, value}, or an
AND/OR/NOT tree), unwind, group_by with date_trunc and date_part, the ten aggregation functions, having, sort_by
(an alias, or group.<alias> / metrics.<alias>), sort_direction and limit. A request with only count aggregations and
no group_by is a filtered count, as Mixpeek serves it. Each range bucket is a group dimension named
_bucket_<field> and labelled "< b0", "bi - bi+1", ">= bN" or its default_bucket ("other") for a missing or
non-numeric value, as Mixpeek's MVS path applies it since MF-5340.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from .filters import matches

FUNCTIONS = ("count", "count_distinct", "sum", "avg", "min", "max", "first", "last", "push", "add_to_set")
TRUNC = ("year", "month", "week", "day", "hour", "minute", "second")
PARTS = ("year", "month", "week", "day", "dayOfWeek", "dayOfYear", "hour", "minute", "second")
OPS = {"gt", "gte", "lt", "lte", "eq", "ne", "in", "nin", "contains", "exists"}


class QueryError(ValueError):
    pass


def coerce_filters(f: Any) -> dict | None:
    """Mixpeek's _coerce_filters_to_logical: a flat {field: value} map (a value may be {op: value}), one condition,
    or an AND/OR/NOT tree, as the AND/OR/NOT tree minipeek's matcher reads."""
    if not f:
        return None
    if not isinstance(f, dict):
        raise QueryError("filters must be an object")
    if "field" in f and ("value" in f or "operator" in f):
        return {"AND": [f]}
    if any(k in f for k in ("AND", "OR", "NOT", "must", "should", "must_not")):
        return f
    conds = []
    for k, v in f.items():
        if isinstance(v, dict) and v and set(v) <= OPS:
            conds += [{"field": k, "operator": op, "value": x} for op, x in v.items()]
        else:
            conds.append({"field": k, "operator": "eq", "value": v})
    return {"AND": conds}


def _get(d: dict, path: str | None):
    if not path:
        return None
    v: Any = d
    for k in path.split("."):
        if not isinstance(v, dict):
            return None
        v = v.get(k)
        if v is None:
            return None
    return v


def _set(d: dict, path: str, value) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def _dt(v) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):  # minipeek stores epoch seconds
        return datetime.fromtimestamp(v, timezone.utc)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _trunc(v, unit: str):
    """As Mixpeek's _truncate_date: year, month, day, hour, minute and second truncate; week is left as it is."""
    dt = _dt(v)
    if dt is None:
        return v
    zero = {"hour": 0, "minute": 0, "second": 0, "microsecond": 0}
    dt = {"year": lambda: dt.replace(month=1, day=1, **zero), "month": lambda: dt.replace(day=1, **zero),
          "day": lambda: dt.replace(**zero), "hour": lambda: dt.replace(minute=0, second=0, microsecond=0),
          "minute": lambda: dt.replace(second=0, microsecond=0), "second": lambda: dt.replace(microsecond=0)
          }.get(unit, lambda: dt)()
    return dt.isoformat()


def _part(v, part: str):
    dt = _dt(v)
    if dt is None:
        return v
    return {"year": dt.year, "month": dt.month, "day": dt.day, "dayOfWeek": dt.isoweekday(),
            "dayOfYear": dt.timetuple().tm_yday, "hour": dt.hour, "minute": dt.minute, "second": dt.second,
            "week": dt.isocalendar()[1]}.get(part, 0)


def _metrics(docs: list[dict], aggs: list[dict]) -> dict:
    out: dict[str, Any] = {}
    for op in aggs:
        fn, a, f = op["function"], op["alias"], op.get("field")
        vals = [_get(d, f) for d in docs]
        if fn == "count":
            out[a] = len(docs)
        elif fn == "count_distinct":
            out[a] = len({str(x) for x in (_get(d, op.get("distinct_field")) for d in docs) if x is not None})
        elif fn == "sum":
            out[a] = sum(x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool))
        elif fn == "avg":
            nums = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
            out[a] = sum(nums) / len(nums) if nums else 0
        elif fn in ("min", "max"):
            present = [x for x in vals if x is not None]
            out[a] = (min if fn == "min" else max)(present) if present else None
        elif fn == "first":
            out[a] = vals[0] if docs else None
        elif fn == "last":
            out[a] = vals[-1] if docs else None
        elif fn == "push":
            out[a] = [x for x in vals if x is not None]
        elif fn == "add_to_set":
            out[a] = list(dict.fromkeys(str(x) for x in vals if x is not None))
    return out


def _passes(metrics: dict, having: list[dict]) -> bool:
    for c in having or []:
        v, t, op = metrics.get(c["field"]), c["value"], c["operator"]
        if v is None:
            return False
        ok = {"gt": lambda: v > t, "gte": lambda: v >= t, "lt": lambda: v < t, "lte": lambda: v <= t,
              "eq": lambda: v == t, "ne": lambda: v != t}.get(op)
        if ok is None:
            raise QueryError(f"having operator must be one of gt, gte, lt, lte, eq, ne, got {op!r}")
        if not ok():
            return False
    return True


def _check(req: dict) -> None:
    if not isinstance(req, dict) or not req.get("aggregations"):
        raise QueryError("aggregations is required: at least one {function, alias}")
    for op in req["aggregations"]:
        if op.get("function") not in FUNCTIONS:
            raise QueryError(f"aggregation function must be one of {', '.join(FUNCTIONS)}, got {op.get('function')!r}")
        if not op.get("alias"):
            raise QueryError("each aggregation needs an alias")
        if op["function"] == "count_distinct" and not op.get("distinct_field"):
            raise QueryError("count_distinct needs distinct_field")
    for g in req.get("group_by") or []:
        if not g.get("field"):
            raise QueryError("each group_by entry needs a field")
        if g.get("date_trunc") and g["date_trunc"] not in TRUNC:
            raise QueryError(f"date_trunc must be one of {', '.join(TRUNC)}")
        if g.get("date_part") and g["date_part"] not in PARTS:
            raise QueryError(f"date_part must be one of {', '.join(PARTS)}")
    for rb in req.get("range_buckets") or []:
        if not rb.get("field") or not rb.get("boundaries"):
            raise QueryError("each range_buckets entry needs a field and at least one boundary")
    if (req.get("sort_direction") or "desc") not in ("asc", "desc"):
        raise QueryError("sort_direction is asc or desc")


def _bucket_label(value, rb: dict) -> str:
    """Mixpeek's _range_bucket_label: the bucket a value falls in; a value on a boundary starts its bucket."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return rb.get("default_bucket") or "other"
    bounds = sorted(rb["boundaries"])
    if value < bounds[0]:
        return f"< {bounds[0]}"
    for low, high in zip(bounds, bounds[1:]):
        if low <= value < high:
            return f"{low} - {high}"
    return f">= {bounds[-1]}"


def _rows(ns, collection_id: str, filters) -> list[dict]:
    f = coerce_filters(filters)
    return [d for d in ns.rows("collections", collection_id) if matches(d, f)]


def aggregate(svc, ns, collection: str, req: dict) -> dict:
    _check(req)
    c = svc._get(ns, "collections", collection)
    cid = c["collection_id"]
    group_by, aggs, having = req.get("group_by") or [], req["aggregations"], req.get("having") or []
    docs = _rows(ns, cid, req.get("filters"))
    info = {"collection_id": cid, "group_by_fields": len(group_by), "aggregation_count": len(aggs)}
    buckets = req.get("range_buckets") or []
    if (not group_by and not buckets and not req.get("unwind") and not having
            and all(op["function"] == "count" and not op.get("field") and not op.get("distinct_field") for op in aggs)):
        return {"results": [{"group": {}, "metrics": {op["alias"]: len(docs) for op in aggs}}], "total_groups": 1,
                "query_info": {**info, "count_source": "documents/list include_total"}}
    if not group_by and not buckets:
        raise QueryError("group_by is required unless every aggregation is a count. To count the documents that "
                         "match your filters, omit group_by and send only {\"function\": \"count\", \"alias\": "
                         "\"<name>\"} aggregations (no unwind, range_buckets or having)")
    rows = []
    for d in docs:
        uw = req.get("unwind")
        arr = _get(d, uw) if uw else None
        if uw and isinstance(arr, list):
            for item in arr:
                r = dict(d)
                _set(r, uw, item)
                rows.append(r)
        else:
            rows.append(d)
    groups: dict[str, dict] = defaultdict(lambda: {"docs": [], "key": {}})
    for d in rows:
        key = {"_bucket_" + rb["field"].replace(".", "_"): _bucket_label(_get(d, rb["field"]), rb) for rb in buckets}
        for g in group_by:
            v = _get(d, g["field"])
            if g.get("date_trunc") and v is not None:
                v = _trunc(v, g["date_trunc"])
            elif g.get("date_part") and v is not None:
                v = _part(v, g["date_part"])
            key[g.get("alias") or g["field"].split(".")[-1]] = v
        k = str(sorted(key.items(), key=lambda kv: str(kv[0])))
        groups[k]["docs"].append(d)
        groups[k]["key"] = key
    results = []
    for g in groups.values():
        m = _metrics(g["docs"], aggs)
        if _passes(m, having):
            results.append({"group": g["key"], "metrics": m})
    sb = req.get("sort_by")
    if sb:
        rev = (req.get("sort_direction") or "desc") == "desc"

        def val(r):
            if sb.startswith("group."):
                return r["group"].get(sb[6:])
            if sb.startswith("metrics."):
                return r["metrics"].get(sb[8:])
            return r["metrics"].get(sb, r["group"].get(sb))
        present = sorted((r for r in results if val(r) is not None), key=lambda r: (str(type(val(r))), val(r)), reverse=rev)
        results = present + [r for r in results if val(r) is None]
    total = len(results)
    if req.get("limit"):
        results = results[: int(req["limit"])]
    if not results:
        info["hint"] = (f"Aggregation returned 0 groups. The group_by field(s) {[g['field'] for g in group_by]} may not "
                        "exist in any documents, or all values may be null.")
    return {"results": results, "total_groups": total, "query_info": info}


def distinct(svc, ns, collection: str, req: dict) -> dict:
    if not isinstance(req, dict) or not req.get("field"):
        raise QueryError("field is required")
    out = aggregate(svc, ns, collection, {"group_by": [{"field": req["field"], "alias": "value"}],
                                          "aggregations": [{"function": "count", "alias": "count"}],
                                          "sort_by": "count", "sort_direction": "desc", "filters": req.get("filters")})
    vals = [{"value": r["group"]["value"], "count": r["metrics"]["count"]} for r in out["results"]
            if r["group"].get("value") is not None]
    total = len(vals)
    if req.get("limit"):
        vals = vals[: int(req["limit"])]
    return {"field": req["field"], "values": vals, "total_distinct": total, "query_info": {}}  # Cloud's: empty


def typeahead(ns, q: str, fields: list[str] | None = None, limit: int = 10) -> dict:
    """GET /v1/retrievers/typeahead, as Mixpeek's (api/retrievers/services.py typeahead): values of up to 5 fields
    that start with q, with document counts, most first; collections whose name starts with q (any case); the
    namespace's recent searches (query_summary) that start with q (any case), newest first; and one flat
    suggestion list: recent searches, then values, then collection names, without case duplicates."""
    from .signal_store import EXECUTIONS, _query_summary, flush_executions, is_system, rows

    limit = max(1, min(int(limit or 10), 50))
    fields = [f for f in (fields or []) if f][:5]
    cols = [c for c in ns.list("collections") if not is_system(c)]
    values = []
    for f in fields:
        counts: dict[str, int] = defaultdict(int)
        for c in cols:
            for d in ns.rows("collections", c["collection_id"]):
                v = _get(d, f)
                for x in (v if isinstance(v, list) else [v]):
                    if x is not None and str(x).startswith(q):
                        counts[str(x)] += 1
        values += [{"field": f, "value": v, "count": n} for v, n in
                   sorted(counts.items(), key=lambda kv: -kv[1])[:limit]]
    values = sorted(values, key=lambda v: -v["count"])[:limit]
    ql = q.casefold()
    colls = [{"collection_id": c["collection_id"], "collection_name": c["collection_name"]} for c in cols
             if str(c.get("collection_name") or "").casefold().startswith(ql)][:limit]
    flush_executions(ns)
    last: dict[str, str] = {}
    for r in rows(ns, EXECUTIONS):
        s = _query_summary(r.get("inputs"))
        if s and s.casefold().startswith(ql):
            last[s] = max(last.get(s, ""), str(r.get("occurred_at") or ""))
    recent = [s for s, _ in sorted(last.items(), key=lambda kv: kv[1], reverse=True)][:limit]
    flat, seen = [], set()
    for t in [*recent, *(v["value"] for v in values), *(c["collection_name"] for c in colls)]:
        if t.casefold() not in seen:
            seen.add(t.casefold())
            flat.append(t)
    return {"query": q, "suggestions": flat[:limit], "values": values, "collections": colls,
            "recent_searches": recent, "warnings": []}
