"""Interactions and annotations, kept the way Mixpeek keeps them: rows in the namespace's own mxp_ collections.

Mixpeek writes every click or purchase on a search result to mxp_retriever_interactions and every judgement a person
or agent gives a result to mxp_document_annotations, as plain collections in the namespace (in MVS). minipeek does the
same, with the same routes and row fields, so a client, an agent or a simulated user records signals here exactly as
it would there, a .mvs export of the namespace carries them, and `minipeek import-signals` reads them back as the next
round's examples whether they came from minipeek or from Mixpeek.

    POST /v1/retrievers/interactions          (and /list, /bulk)    -> mxp_retriever_interactions
    GET, DELETE /v1/retrievers/interactions/{interaction_id}        -> InteractionResponse, {message}
    POST /v1/retrievers/{retriever_id}/executions/list              <- mxp_retriever_executions
    POST /v1/annotations                      (and /list, /bulk)    -> mxp_document_annotations

A signal collection is a system collection: it is listed and exported as .mvs like any other, and left out of the
namespace's manifest and of a document push (Mixpeek makes its own on first use).
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from .store import Namespace

INTERACTIONS = "mxp_retriever_interactions"
EXECUTIONS = "mxp_retriever_executions"
ANNOTATIONS = "mxp_document_annotations"
SYSTEM = {"type": "system"}
TYPES = {"click", "long_view", "purchase", "add_to_cart", "positive_feedback", "negative_feedback", "skip", "share",
         "bookmark", "view", "query_refinement", "zero_results", "return_to_results"}

# the inputs of recent executions, so an interaction that names its execution_id but no query_snapshot still knows its
# query (Mixpeek joins the two through mxp_retriever_executions)
_EXECUTIONS: "OrderedDict[str, dict]" = OrderedDict()


def remember_execution(execution_id: str, retriever_id: str, inputs: dict) -> None:
    _EXECUTIONS[execution_id] = {"retriever_id": retriever_id, "inputs": inputs}
    while len(_EXECUTIONS) > 20000:
        _EXECUTIONS.popitem(last=False)


def is_system(c: dict) -> bool:
    """A collection the platform makes, not one a manifest declares: signals (system), a cluster run's output
    (cluster), or a collection loaded from an export with no manifest naming it (loaded). They are exported as .mvs
    but left out of the namespace's manifest and of a document push."""
    return (c.get("source") or {}).get("type") in ("system", "cluster", "loaded")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def collection(ns: Namespace, name: str) -> dict:
    """The namespace's signal collection `name`, made on first use (as Mixpeek does)."""
    have = next((c for c in ns.list("collections") if c["collection_name"] == name), None)
    if have:
        return have
    rec = ns.put("collections", {"collection_name": name, "description": "Signals, written by the API (system)",
                                 "source": SYSTEM, "feature_extractor": {"feature_extractor_name": "passthrough_extractor",
                                                                         "version": "v1"},
                                 "taxonomy_applications": [], "metadata": {"system": True}, "enabled": True,
                                 "vector_indexes": [], "created_at": time.time()})
    ns.write_rows("collections", rec["collection_id"], [])
    return rec


class SignalError(ValueError):
    pass


def interaction_row(ns: Namespace, body: dict) -> dict:
    """Mixpeek's interaction row (api/retrievers/interactions/services.py _build_row) from its request body."""
    if not body.get("feature_id"):
        raise SignalError("feature_id is required: the document_id of the result interacted with")
    types = body.get("interaction_type")
    types = [types] if isinstance(types, str) else list(types or [])
    bad = [t for t in types if t not in TYPES]
    if not types or bad:
        raise SignalError(f"interaction_type must be a list of {', '.join(sorted(TYPES))}" + (f"; got {bad}" if bad else ""))
    meta = dict(body.get("metadata") or {})
    snap = body.get("query_snapshot") or (_EXECUTIONS.get(body.get("execution_id") or "") or {}).get("inputs")
    if snap:
        meta["query_snapshot"] = snap
    iid = f"int_{secrets.token_hex(8)}"
    return {"document_id": iid, "interaction_id": iid, "namespace_id": ns.id, "feature_id": body["feature_id"],
            "interaction_type": types, "position": body.get("position"), "metadata": meta,
            "user_id": body.get("user_id"), "session_id": body.get("session_id"), "execution_id": body.get("execution_id"),
            "retriever_id": body.get("retriever_id") or (_EXECUTIONS.get(body.get("execution_id") or "") or {}).get("retriever_id"),
            "feature_uri": body.get("feature_uri") or "", "document_score": body.get("document_score"),
            "result_set_size": body.get("result_set_size"),
            "timestamp": body.get("occurred_at") or _now(), "signal_type": "retriever_interaction"}


def annotation_row(ns: Namespace, body: dict, actor: str = "minipeek") -> dict:
    """Mixpeek's annotation (api/annotations/models.py Annotation) from a CreateAnnotationRequest body."""
    if not body.get("document_id") or not body.get("label"):
        raise SignalError("document_id and label are required")
    aid = f"ann_{secrets.token_hex(8)}"
    now = _now()
    return {"document_id": aid, "annotation_id": aid, "target_document_id": body["document_id"],
            "collection_id": body.get("collection_id"), "namespace_id": ns.id, "label": body["label"],
            "confidence": body.get("confidence"), "reasoning": body.get("reasoning"), "payload": body.get("payload"),
            "metadata": body.get("metadata"), "retriever_id": body.get("retriever_id"),
            "execution_id": body.get("execution_id"), "stage_name": body.get("stage_name"), "target": body.get("target"),
            "target_kind": "document", "actor_id": body.get("actor_id") or actor, "actor_type": body.get("actor_type") or "user",
            "created_at": now, "updated_at": now, "version": 1, "signal_type": "document_annotation"}


def write(ns: Namespace, name: str, rows: list[dict]) -> None:
    c = collection(ns, name)
    ns.upsert_rows("collections", c["collection_id"],
                   [{**to_stored(name, r), "collection_id": c["collection_id"]} for r in rows], "document_id")


def create_interactions(ns: Namespace, bodies: list[dict]) -> list[str]:
    rows = [interaction_row(ns, b) for b in bodies]
    write(ns, INTERACTIONS, rows)
    return [r["interaction_id"] for r in rows]


def interaction_response(row: dict) -> dict:
    """A stored interaction row as Mixpeek's InteractionResponse (signals_read.signal_doc_to_interaction_row): the
    snapshot kept under metadata comes back at the top level, and timestamp and occurred_at are the same instant."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}

    def or_none(v: Any) -> Any:
        return v if v else None

    return {"interaction_id": or_none(row.get("interaction_id")), "feature_id": row.get("feature_id") or "",
            "interaction_type": row.get("interaction_type") or ["impression"], "position": int(row.get("position") or 0),
            "metadata": meta, "query_snapshot": meta.get("query_snapshot"), "user_id": or_none(row.get("user_id")),
            "session_id": or_none(row.get("session_id")), "execution_id": or_none(row.get("execution_id")),
            "retriever_id": or_none(row.get("retriever_id")),
            "feature_uri": or_none(row.get("feature_uri") or meta.get("feature_uri")),
            "document_score": row.get("document_score"), "result_set_size": row.get("result_set_size"),
            "timestamp": row.get("timestamp"), "occurred_at": row.get("timestamp")}


def get_interaction(ns: Namespace, interaction_id: str) -> dict | None:
    """GET /v1/retrievers/interactions/{interaction_id}: the interaction, or None (Mixpeek answers 404)."""
    row = next((r for r in rows(ns, INTERACTIONS) if r.get("interaction_id") == interaction_id), None)
    return interaction_response(row) if row else None


def delete_interaction(ns: Namespace, interaction_id: str) -> dict:
    """DELETE /v1/retrievers/interactions/{interaction_id}: idempotent, as Mixpeek's is (200 when already gone)."""
    c = next((c for c in ns.list("collections") if c["collection_name"] == INTERACTIONS), None)
    if c:
        have = ns.rows("collections", c["collection_id"])
        keep = [r for r in have if r.get("interaction_id") != interaction_id]
        if len(keep) != len(have):
            ns.write_rows("collections", c["collection_id"], keep)
    return {"message": f"Interaction {interaction_id} deleted successfully"}


def _query_summary(inputs: Any) -> str | None:
    """Mixpeek's query_summary: the first non-empty text input, cut to 160 characters."""
    if isinstance(inputs, dict):
        for v in inputs.values():
            if isinstance(v, str) and v.strip():
                return v.strip()[:160]
    return None


def list_executions(ns: Namespace, retriever_id: str, body: dict | None = None, offset: int = 0,
                    limit: int = 20) -> dict:
    """POST /v1/retrievers/{retriever_id}/executions/list: ListExecutionsResponse, newest first, one
    RetrieverExecutionSummary per run with the inputs it ran with (so the same search can run again)."""
    body = body or {}
    unknown = set(body) - {"filters", "sorts", "status"}
    if unknown:
        raise SignalError(f"unknown field(s) {sorted(unknown)}; the executions list takes filters, sorts and status")
    if body.get("filters"):
        raise SignalError("filters are not applied by the executions list; use status to narrow it")
    if body.get("sorts"):
        raise SignalError("sorts are not applied by the executions list")
    flush_executions(ns)
    out = [r for r in rows(ns, EXECUTIONS) if r.get("retriever_id") == retriever_id
           and (not body.get("status") or r.get("status") == body["status"])]
    out.sort(key=lambda r: str(r.get("occurred_at") or ""), reverse=True)
    page = out[offset: offset + limit]
    results = []
    for r in page:
        inputs = r.get("inputs") if isinstance(r.get("inputs"), dict) else None
        results.append({"execution_id": r["execution_id"], "status": r.get("status") or "completed",
                        "created_at": r.get("occurred_at"), "completed_at": r.get("occurred_at"),
                        "duration_ms": r.get("duration_ms") or 0.0, "credits_used": 0.0,
                        "total_processed": r.get("results_count") or 0, "total_returned": r.get("results_count") or 0,
                        "cache_hit_rate": None,
                        "inputs_hash": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
                        if inputs else None,
                        "query_summary": _query_summary(inputs), "inputs": inputs})
    return {"results": results, "pagination": {"total": len(out), "limit": limit, "offset": offset,
                                               "has_next": offset + limit < len(out)}}


def create_annotations(ns: Namespace, bodies: list[dict], actor: str = "minipeek") -> list[dict]:
    """Stored rows for CreateAnnotationRequest bodies (validated, with target_kind and revisions: minipeek/annotations.py)."""
    from . import annotations

    return annotations.create(ns, bodies, actor)


# An annotation document carries Mixpeek's stored field names (server/shared/collection/mxp_emit.py
# annotation_signal_fields), so a .mvs of mxp_document_annotations holds the same rows on both hosts. The code here
# works on the API's names; rows() and write() convert at the store. A row stored before this used the API's names
# and reads either way.
_STORED_NAMES = {"actor_id": "annotator_id", "payload": "annotation_payload", "target": "annotation_target",
                 "created_at": "annotation_created_at", "updated_at": "occurred_at"}


def _epoch(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and v:
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    return None


def to_stored(name: str, row: dict) -> dict:
    """A row as the store keeps it: Mixpeek's annotation record names for mxp_document_annotations."""
    if name != ANNOTATIONS:
        return row
    out = {_STORED_NAMES.get(k, k): v for k, v in row.items()}
    out["occurred_at_ts"] = _epoch(out.get("occurred_at"))
    # Mixpeek leaves an absent judgment field out of the record rather than storing null
    for k in ("confidence", "reasoning", "execution_id", "stage_name", "target_collection_id", "actor_type",
              "annotation_payload", "annotation_target", "metadata"):
        if out.get(k) is None:
            out.pop(k, None)
    return out


def from_stored(name: str, row: dict) -> dict:
    """A stored row under the API's names; a row written with the API's names passes through."""
    if name != ANNOTATIONS:
        return row
    out = dict(row)
    for api, stored in _STORED_NAMES.items():
        if stored in out and api not in out:
            out[api] = out.pop(stored)
    out.pop("occurred_at_ts", None)
    for k in ("confidence", "reasoning", "execution_id", "stage_name", "payload", "target", "metadata"):
        out.setdefault(k, None)
    return out


def rows(ns: Namespace, name: str) -> list[dict]:
    c = next((c for c in ns.list("collections") if c["collection_name"] == name), None)
    return [from_stored(name, r) for r in ns.rows("collections", c["collection_id"])] if c else []


def replace_all(ns: Namespace, name: str, rows_: list[dict]) -> None:
    """Rewrite the whole collection with these (API-named) rows, as the store keeps them."""
    c = collection(ns, name)
    ns.write_rows("collections", c["collection_id"], [to_stored(name, r) for r in rows_])


def listing(ns: Namespace, name: str, body: dict | None = None) -> dict[str, Any]:
    body = body or {}
    out = rows(ns, name)
    for k in ("retriever_id", "execution_id", "feature_id", "document_id", "label"):
        if body.get(k):
            out = [r for r in out if r.get(k) == body[k] or (k == "document_id" and r.get("target_document_id") == body[k])]
    off, lim = int(body.get("offset") or 0), int(body.get("limit") or 100)
    return {"results": out[off: off + lim], "pagination": {"total": len(out), "offset": off, "limit": lim}}


# ---- executions: one row per retriever run, as Mixpeek's run writes them (api/retrievers/interactions/signals_write.py
# write_execution_signal). Buffered and written in one commit when the collection is read (or every FLUSH_AT rows): a
# commit per search would cost more than the search during explore.
FLUSH_AT = 1000
_PENDING: dict[str, list] = {}


def record_execution(ns, *, execution_id: str, retriever: dict, status: str, duration_ms: float, results_count: int,
                     execution_mode: str = "standard", warnings: list | None = None, **extra) -> None:
    rows = _PENDING.setdefault(ns.id, [])
    rows.append({"document_id": execution_id, "execution_id": execution_id, "retriever_id": retriever.get("retriever_id"),
                 "retriever_name": retriever.get("retriever_name"), "status": status, "execution_mode": execution_mode,
                 "duration_ms": round(duration_ms, 2), "results_count": results_count, "zero_result": results_count == 0,
                 "partial": False, "occurred_at": _now(), "warnings": list(warnings or []),
                 "signal_type": "retriever_execution", **{k: v for k, v in extra.items() if v is not None}})
    if len(rows) >= FLUSH_AT:
        flush_executions(ns)


def flush_executions(ns) -> int:
    rows = _PENDING.pop(ns.id, [])
    if rows:
        write(ns, EXECUTIONS, rows)
    return len(rows)
