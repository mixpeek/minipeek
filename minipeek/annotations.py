"""Annotations on Mixpeek's API and shapes (server/api/annotations/models.py), and the dataset rule that reads them.

    POST /v1/annotations         CreateAnnotationRequest            -> AnnotationResponse
    POST /v1/annotations/bulk    BulkAnnotationsRequest {create, update, delete} -> BulkAnnotationsResponse
    POST /v1/annotations/list    ListAnnotationsRequest (+ skip, limit)          -> ListAnnotationsResponse
    GET  /v1/annotations/stats   ?document_id, ?collection_id                    -> AnnotationStatsResponse
    GET, PATCH, DELETE /v1/annotations/{annotation_id}                           -> AnnotationResponse, {deleted}
    GET  /v1/annotations/{annotation_id}/versions                                -> AnnotationVersionsResponse
    GET  /v1/annotations/{annotation_id}/versions/{version}                      -> AnnotationResponse

Rows live in the namespace's mxp_document_annotations (signal_store), keyed by annotation_id, with the judged
document at target_document_id as Mixpeek's record collection keeps it. A response puts it back at document_id.

An edit keeps what it replaced: the pre-edit values of the changed fields go on the row's revisions with the version
they preserve, so a list `as_of` an earlier instant rebuilds each annotation as it stood then (Mixpeek's ADM-15 rule).

queries_from_annotations is a port of Mixpeek's pure function of the same name (evaluations/datasets/models.py).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from . import signal_store as ss

TARGET_KINDS = ("document", "execution", "object", "span", "region", "rank", "expected")
_EDITABLE = ("label", "confidence", "reasoning", "payload", "metadata", "target")
_HIDDEN = ("signal_type", "collection_id", "target_collection_id", "document_id")


def ts(v: Any) -> float:
    """Seconds since the epoch for an ISO string, a datetime or a number (UTC when no zone is given)."""
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            v = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise ss.SignalError(f"not an ISO-8601 time: {v!r}") from None
    if v.tzinfo is None:
        v = v.replace(tzinfo=timezone.utc)
    return v.timestamp()


def check_target(t: Any) -> dict | None:
    """AnnotationTarget's validation, on a plain dict."""
    if t is None:
        return None
    if not isinstance(t, dict):
        raise ss.SignalError("target must be an object with object_id, span, region, rank or expected")
    unknown = set(t) - {"object_id", "span", "region", "rank", "expected", "document_id"}
    if unknown:
        raise ss.SignalError(f"target has unknown field(s) {sorted(unknown)}")
    span, region = t.get("span"), t.get("region")
    if span is not None and region is not None:
        raise ss.SignalError("a target has a span or a region, not both")
    if span is not None:
        s, e = (span or {}).get("start_s"), (span or {}).get("end_s")
        if not isinstance(s, (int, float)) or not isinstance(e, (int, float)) or s < 0 or e <= s:
            raise ss.SignalError("target.span needs start_s >= 0 and end_s after start_s, in seconds")
    if region is not None:
        bbox = (region or {}).get("bbox")
        page = (region or {}).get("page", 1)
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(x, (int, float)) for x in bbox)):
            raise ss.SignalError("target.region.bbox must be [x0, y0, x1, y1]")
        x0, y0, x1, y1 = bbox
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ss.SignalError("region bbox must be [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        if not isinstance(page, int) or page < 1:
            raise ss.SignalError("target.region.page starts at 1")
        region = {"page": page, "bbox": [float(x) for x in bbox]}
    rank = t.get("rank")
    if rank is not None and (not isinstance(rank, int) or rank < 1):
        raise ss.SignalError("target.rank is the 1-based position the result was shown at")
    expected = bool(t.get("expected", False))
    if expected and rank is not None:
        raise ss.SignalError("an expected (missing) result has no rank")
    return {"object_id": t.get("object_id"), "span": span, "region": region, "rank": rank, "expected": expected}


def target_kind(target: dict | None, execution_id: str | None) -> str:
    """AnnotationModel._derive_target_kind."""
    kind = "document"
    if target:
        if target.get("expected"):
            kind = "expected"
        elif target.get("span") is not None:
            kind = "span"
        elif target.get("region") is not None:
            kind = "region"
        elif target.get("rank") is not None:
            kind = "rank"
        elif target.get("object_id") is not None:
            kind = "object"
    if kind == "document" and execution_id:
        kind = "execution"
    return kind


def _check_values(body: dict) -> None:
    label = body.get("label")
    if label is not None and (not isinstance(label, str) or not 1 <= len(label) <= 100):
        raise ss.SignalError("label must be 1 to 100 characters")
    c = body.get("confidence")
    if c is not None and not (isinstance(c, (int, float)) and 0.0 <= c <= 1.0):
        raise ss.SignalError("confidence must be from 0.0 to 1.0")
    if body.get("reasoning") is not None and len(str(body["reasoning"])) > 5000:
        raise ss.SignalError("reasoning is at most 5000 characters")
    for k in ("payload", "metadata"):
        if body.get(k) is not None and not isinstance(body[k], dict):
            raise ss.SignalError(f"{k} must be an object")


def new_row(ns, body: dict, actor: str = "minipeek") -> dict:
    _check_values(body)
    target = check_target(body.get("target"))
    row = ss.annotation_row(ns, {**body, "target": target}, actor)
    row["target_collection_id"] = body.get("collection_id")
    row["target_kind"] = target_kind(target, body.get("execution_id"))
    row["revisions"] = []
    return row


def response(row: dict) -> dict:
    """The stored row as Mixpeek's AnnotationResponse. target_document_id stays too (minipeek's readers use it)."""
    out = {k: v for k, v in row.items() if k not in _HIDDEN}
    out["document_id"] = row.get("target_document_id")
    out["collection_id"] = row.get("target_collection_id")
    out.setdefault("revisions", [])
    out.setdefault("target_kind", target_kind(row.get("target"), row.get("execution_id")))
    return out


def as_of(row: dict, cutoff: float) -> dict:
    """The row as it stood at `cutoff`: undo every edit made after it."""
    later = [r for r in row.get("revisions") or [] if ts(r.get("edited_at")) > cutoff]
    if not later:
        return row
    state = dict(row)
    for rev in sorted(later, key=lambda r: r["version"], reverse=True):
        state.update(rev.get("prior") or {})
    first = min(r["version"] for r in later)
    state["version"] = first
    state["revisions"] = [r for r in row.get("revisions") or [] if r["version"] < first]
    return state


def create(ns, bodies: list[dict], actor: str = "minipeek") -> list[dict]:
    rows = [new_row(ns, b, actor) for b in bodies]
    if rows:
        ss.write(ns, ss.ANNOTATIONS, rows)
    return rows


def _by_id(ns) -> dict[str, dict]:
    return {r["annotation_id"]: r for r in ss.rows(ns, ss.ANNOTATIONS) if r.get("annotation_id")}


def bulk(ns, body: dict, actor: str = "minipeek") -> dict:
    """BulkAnnotationsRequest -> BulkAnnotationsResponse. Each operation stands alone: one failing doesn't undo the rest."""
    for k in ("create", "update", "delete"):
        if not isinstance(body.get(k) or [], list):
            raise ss.SignalError(f"{k} must be a list")
        if len(body.get(k) or []) > 1000:
            raise ss.SignalError(f"{k} holds at most 1000 operations")
    results: list[dict] = []
    n = {"create": 0, "update": 0, "delete": 0, "failed": 0}
    made: list[dict] = []
    for item in body.get("create") or []:
        try:
            if not isinstance(item, dict) or not item.get("document_id") or not item.get("label"):
                raise ss.SignalError("document_id and label are required")
            row = new_row(ns, item, actor)
            made.append(row)
            results.append({"annotation_id": row["annotation_id"], "operation": "create", "success": True, "error": None})
            n["create"] += 1
        except ss.SignalError as e:
            results.append({"annotation_id": None, "operation": "create", "success": False, "error": str(e)[:500]})
            n["failed"] += 1
    if made:
        ss.write(ns, ss.ANNOTATIONS, made)
    have = _by_id(ns) if (body.get("update") or body.get("delete")) else {}
    changed: list[dict] = []
    for item in body.get("update") or []:
        aid = (item or {}).get("annotation_id")
        try:
            if aid not in have:
                raise ss.SignalError(f"Annotation '{aid}' not found")
            have[aid] = edit(have[aid], item, actor)
            changed.append(have[aid])
            results.append({"annotation_id": aid, "operation": "update", "success": True, "error": None})
            n["update"] += 1
        except ss.SignalError as e:
            results.append({"annotation_id": aid, "operation": "update", "success": False, "error": str(e)[:500]})
            n["failed"] += 1
    if changed:
        ss.write(ns, ss.ANNOTATIONS, changed)
    gone = set()
    for aid in body.get("delete") or []:
        if aid in have and aid not in gone:
            gone.add(aid)
            results.append({"annotation_id": aid, "operation": "delete", "success": True, "error": None})
            n["delete"] += 1
        else:
            results.append({"annotation_id": aid, "operation": "delete", "success": False,
                            "error": f"Annotation '{aid}' not found"})
            n["failed"] += 1
    if gone:
        c = ss.collection(ns, ss.ANNOTATIONS)
        ns.write_rows("collections", c["collection_id"], [r for r in ss.rows(ns, ss.ANNOTATIONS)
                                                          if r.get("annotation_id") not in gone])
    return {"created_count": n["create"], "updated_count": n["update"], "deleted_count": n["delete"],
            "failed_count": n["failed"], "results": results}


def edit(row: dict, item: dict, actor: str) -> dict:
    """PatchAnnotationRequest on one row: the changed fields' old values become a revision and the version bumps."""
    updates = {k: item[k] for k in _EDITABLE if item.get(k) is not None}
    _check_values(updates)
    if "target" in updates:
        updates["target"] = check_target(updates["target"])
    prior = {k: row.get(k) for k in updates if row.get(k) != updates[k]}
    now = ss._now()
    state = {**row, **updates, "updated_at": now}
    if prior:
        state["revisions"] = [*(row.get("revisions") or []),
                              {"version": row.get("version") or 1, "prior": prior, "edited_at": now,
                               "edited_by": actor, "edited_by_type": "user"}]
        state["version"] = (row.get("version") or 1) + 1
    state["target_kind"] = target_kind(state.get("target"), state.get("execution_id"))
    return state


def get_row(ns, aid: str) -> dict:
    row = _by_id(ns).get(aid)
    if row is None:
        raise KeyError(f"Annotation '{aid}' not found")
    return row


def patch(ns, aid: str, body: dict, actor: str = "minipeek") -> dict:
    """PatchAnnotationRequest: a value-changing edit mints a version and keeps the old values in revisions."""
    if not isinstance(body, dict):
        raise ss.SignalError("the body must be an object")
    unknown = set(body) - set(_EDITABLE)
    if unknown:
        raise ss.SignalError(f"unknown field(s) {sorted(unknown)}")
    row = edit(get_row(ns, aid), body, actor)
    ss.write(ns, ss.ANNOTATIONS, [row])
    return response(row)


def delete(ns, aid: str) -> dict:
    get_row(ns, aid)
    c = ss.collection(ns, ss.ANNOTATIONS)
    ns.write_rows("collections", c["collection_id"], [r for r in ss.rows(ns, ss.ANNOTATIONS) if r.get("annotation_id") != aid])
    return {"deleted": True, "annotation_id": aid}


def at_version(row: dict, version: int) -> dict | None:
    """The annotation as it stood at `version` (AsyncAnnotationService.annotation_at_version); None if it never had it."""
    cur = row.get("version") or 1
    if version < 1 or version > cur:
        return None
    if version == cur:
        return row
    state = dict(row)
    for rev in sorted(row.get("revisions") or [], key=lambda r: r["version"], reverse=True):
        if rev["version"] < version:
            break
        state.update(rev.get("prior") or {})
    state["version"] = version
    state["revisions"] = [r for r in row.get("revisions") or [] if r["version"] < version]
    state["target_kind"] = target_kind(state.get("target"), state.get("execution_id"))
    return state


def versions(row: dict) -> dict:
    """AnnotationVersionsResponse: one descriptor per version, oldest first."""
    cur = row.get("version") or 1
    out = [{"version": 1, "current": cur == 1, "edited_at": None, "edited_by": None, "edited_by_type": None,
            "changed_fields": []}]
    for rev in sorted(row.get("revisions") or [], key=lambda r: r["version"]):
        out.append({"version": rev["version"] + 1, "current": rev["version"] + 1 == cur, "edited_at": rev.get("edited_at"),
                    "edited_by": rev.get("edited_by"), "edited_by_type": rev.get("edited_by_type"),
                    "changed_fields": sorted((rev.get("prior") or {}).keys())})
    return {"annotation_id": row["annotation_id"], "current_version": cur, "versions": out}


def listing(ns, body: dict | None = None, skip: int | None = None, limit: int | None = None) -> dict:
    """ListAnnotationsRequest: filters, as_of, newest first. skip/limit are query parameters on Mixpeek; minipeek
    also takes offset/limit in the body, as its earlier list did."""
    body = body or {}
    tk = body.get("target_kind")
    if tk is not None and tk not in TARGET_KINDS:
        raise ss.SignalError(f"target_kind must be one of {', '.join(TARGET_KINDS)}")
    cutoff = ts(body["as_of"]) if body.get("as_of") else None
    out = []
    for r in ss.rows(ns, ss.ANNOTATIONS):
        if cutoff is not None:
            if ts(r.get("created_at")) > cutoff:
                continue
            r = as_of(r, cutoff)
        a = response(r)
        if any(body.get(k) and a.get(k) != body[k]
               for k in ("document_id", "collection_id", "label", "actor_id", "retriever_id", "execution_id", "target_kind")):
            continue
        out.append(a)
    out.sort(key=lambda a: (ts(a.get("created_at")), a.get("annotation_id") or ""), reverse=True)
    off = int(skip if skip is not None else body.get("offset") or 0)
    lim = int(limit if limit is not None else body.get("limit") or 50)
    return {"results": out[off: off + lim], "total_count": len(out),
            "pagination": {"total": len(out), "offset": off, "limit": lim}}


def stats(ns, document_id: str | None = None, collection_id: str | None = None) -> dict:
    """AnnotationStatsResponse: how many annotations match, and how many per label (AnnotationService.get_stats)."""
    by_label: dict[str, int] = {}
    for r in ss.rows(ns, ss.ANNOTATIONS):
        if document_id and r.get("target_document_id") != document_id:
            continue
        if collection_id and r.get("target_collection_id") != collection_id:
            continue
        by_label[r.get("label")] = by_label.get(r.get("label"), 0) + 1
    return {"total": sum(by_label.values()), "by_label": by_label}


# ---- datasets from annotations -----------------------------------------------------------------------------------

SOURCE_DEFAULTS = {"retriever_id": None, "relevant_labels": ["relevant", "approved"], "entity": "document",
                   "min_sources": 1, "source_field": "actor_id", "or_reviewed": False,
                   "reviewed_only": False, "sources": None}


def annotation_source(src: Any) -> dict:
    """AnnotationSource's validation, on a plain dict."""
    if not isinstance(src, dict):
        raise ss.SignalError("from_annotations must be an object with as_of")
    unknown = set(src) - set(SOURCE_DEFAULTS) - {"as_of"}
    if unknown:
        raise ss.SignalError(f"from_annotations has unknown field(s) {sorted(unknown)}")
    if not src.get("as_of"):
        raise ss.SignalError("from_annotations.as_of is required: read the annotations as they stood at this instant")
    ts(src["as_of"])
    s = {**SOURCE_DEFAULTS, **{k: v for k, v in src.items() if v is not None}}
    if not isinstance(s["relevant_labels"], list) or not s["relevant_labels"]:
        raise ss.SignalError("from_annotations.relevant_labels needs at least one label")
    if s["entity"] not in ("document", "object"):
        raise ss.SignalError("from_annotations.entity is 'document' or 'object'")
    if not isinstance(s["min_sources"], int) or s["min_sources"] < 1:
        raise ss.SignalError("from_annotations.min_sources is 1 or more")
    if s["sources"] is not None and (not isinstance(s["sources"], list) or not all(isinstance(x, str) for x in s["sources"])):
        raise ss.SignalError("from_annotations.sources is a list of source names")
    return s


def _iso(v: Any) -> str:
    if isinstance(v, str):
        return datetime.fromtimestamp(ts(v), timezone.utc).isoformat()
    return v.isoformat()


#: The label a reviewer gives a whole query when no result fits it ("nothing fits"); one annotation per execution.
NO_ANSWER_LABEL = "no_answer"


def queries_from_annotations(annotations: list[dict], source: dict) -> tuple[list[dict], dict]:
    """(queries, metadata) for an AnnotationSource, from annotations already read at as_of (AnnotationResponse
    dicts). A port of Mixpeek's function: one query per distinct payload.query_input; a result is relevant when its
    latest label is in relevant_labels (or by min_sources / or_reviewed); a query with no relevant result goes to
    metadata.no_answer_queries instead of the dataset. Each no-answer query carries `marked`: True when some source
    labelled the query itself no_answer. Unmarked, "no relevant result" may only mean the right result was never shown
    to a judge, and an evaluation does not score it as one to abstain on."""
    by_query: dict[str, dict] = {}
    skipped = 0
    agreement = source["min_sources"] > 1 or source["or_reviewed"]

    def source_of(a: dict) -> str:
        v: Any = a
        for part in source["source_field"].split("."):
            v = v.get(part) if isinstance(v, dict) else None
            if v is None:
                return "annotation:" + str(a.get("annotation_id") or "")
        return str(v)

    def reviewed(a: dict) -> bool:
        m = a.get("metadata") or {}
        return isinstance(m, dict) and m.get("reviewed") is True

    # reviewed_only: people's labels only (evaluation truth); sources: only these values at source_field (a
    # training set's teacher models). As Mixpeek's AnnotationSource does.
    wanted = set(source["sources"]) if source.get("sources") else None
    annotations_read = len(annotations)
    annotations = [a for a in annotations
                   if not (source.get("reviewed_only") and not reviewed(a))
                   and (wanted is None or source_of(a) in wanted)]
    filtered_out = annotations_read - len(annotations)

    for a in sorted(annotations, key=lambda x: (str(x.get("updated_at") or ""), x.get("annotation_id") or "")):
        payload = a.get("payload") or {}
        qi = payload.get("query_input") if isinstance(payload, dict) else None
        if not isinstance(qi, dict) or not qi:
            skipped += 1
            continue
        key = json.dumps(qi, sort_keys=True, separators=(",", ":"))
        q = by_query.setdefault(key, {"query_input": qi, "labels": {}, "spans": {}, "by_source": {}, "review": {},
                                       "marked": False, "prov": {}, "no_answer_by": []})
        stamp = {"annotation_id": a.get("annotation_id"), "version": a.get("version"), "source": source_of(a),
                 "label": a.get("label"), "reviewed": reviewed(a)}
        if a.get("label") == NO_ANSWER_LABEL:  # a judgment of the query, not of a result: it names no document
            q["marked"] = True
            q["no_answer_by"].append(stamp)
            continue
        target = a.get("target") or None
        rid = a.get("document_id")
        if source["entity"] == "object" and target and target.get("object_id"):
            rid = target["object_id"]
        relevant = a.get("label") in source["relevant_labels"] or bool(target and target.get("expected"))
        q["labels"][rid] = relevant  # the latest judgment of a result wins
        q["prov"].setdefault(rid, {})[stamp["source"]] = stamp  # latest per source
        if agreement:
            q["by_source"].setdefault(rid, {})[source_of(a)] = relevant
            meta_a = a.get("metadata") or {}
            if isinstance(meta_a, dict) and meta_a.get("reviewed") is True:
                q["review"][rid] = relevant
        if relevant and target:
            if target.get("span") is not None:
                q["spans"].setdefault(rid, []).append([target["span"]["start_s"], target["span"]["end_s"]])
            elif target.get("region") is not None:
                q["spans"].setdefault(rid, []).append({"page": target["region"].get("page", 1),
                                                       "bbox": list(target["region"]["bbox"])})
    queries, spans, judged = [], {}, {}
    provenance: dict[str, dict] = {}
    no_answer: list[dict] = []
    decided_by: dict[str, dict] = {}
    for key in sorted(by_query):
        q = by_query[key]
        why: dict[str, str] = {}
        if agreement:
            for rid in q["labels"]:
                if source["or_reviewed"] and rid in q["review"]:
                    q["labels"][rid] = q["review"][rid]
                    why[rid] = "reviewed"
                    continue
                agree = sum(1 for ok in q["by_source"].get(rid, {}).values() if ok)
                q["labels"][rid] = agree >= source["min_sources"]
                why[rid] = "%d of %d sources" % (agree, source["min_sources"])
            q["spans"] = {r: s for r, s in q["spans"].items() if q["labels"].get(r)}
        qid = "q_" + hashlib.sha256(key.encode()).hexdigest()[:12]
        prov: dict[str, Any] = {r: sorted(by.values(), key=lambda x: x["source"]) for r, by in sorted(q["prov"].items())}
        if q["no_answer_by"]:
            prov["no_answer"] = q["no_answer_by"]
        provenance[qid] = prov
        rel = sorted(r for r, ok in q["labels"].items() if ok)
        if not rel:
            no_answer.append({"query_id": qid, "query_input": q["query_input"], "judged": sorted(q["labels"]),
                              "marked": q["marked"]})
            continue
        queries.append({"query_id": qid, "query_input": q["query_input"], "relevant_documents": rel})
        if q["spans"]:
            spans[qid] = q["spans"]
        judged[qid] = sorted(q["labels"])
        if agreement:
            decided_by[qid] = why
    meta = {"source": "annotations", "as_of": _iso(source["as_of"]), "entity": source["entity"],
            "relevant_labels": list(source["relevant_labels"]), "annotations_read": annotations_read,
            "annotations_filtered_out": filtered_out, "reviewed_only": bool(source.get("reviewed_only")),
            "sources": list(source["sources"]) if source.get("sources") else None, "provenance": provenance,
            "skipped_without_query_input": skipped, "no_answer_query_count": len(no_answer),
            "no_answer_marked_count": sum(1 for n in no_answer if n["marked"]),
            "no_answer_queries": no_answer, "spans": spans, "judged": judged}
    if agreement:
        meta.update({"min_sources": source["min_sources"], "source_field": source["source_field"],
                     "or_reviewed": source["or_reviewed"], "decided_by": decided_by})
    return queries, meta


def dataset_queries(ns, src: Any) -> tuple[list[dict], dict]:
    """Read the annotations at as_of (for the retriever, when named) and build the queries; refuse, as Mixpeek does,
    when no query has a relevant result or none carries payload.query_input."""
    s = annotation_source(src)
    read = listing(ns, {"as_of": s["as_of"], "retriever_id": s["retriever_id"]}, 0, 10**9)["results"]
    queries, meta = queries_from_annotations(read, s)
    if not queries and meta["no_answer_query_count"]:
        raise ss.SignalError(
            "Every judged query as of %s has no relevant result (%d no-answer queries), so the dataset would have "
            "nothing for recall or nDCG to find. Label at least one result relevant (%s) for some query."
            % (meta["as_of"], meta["no_answer_query_count"], ", ".join(s["relevant_labels"])))
    if not queries:
        raise ss.SignalError(
            "No annotation as of %s carries payload.query_input, so no query could be built (%d annotations read). "
            "Annotate results with payload.query_input set to the query they were retrieved for."
            % (meta["as_of"], len(read)))
    return queries, meta
