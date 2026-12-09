"""Interactions and annotations, kept the way Mixpeek keeps them: rows in the namespace's own mxp_ collections.

Mixpeek writes every click or purchase on a search result to mxp_retriever_interactions and every judgement a person
or agent gives a result to mxp_document_annotations, as plain collections in the namespace (in MVS). minipeek does the
same, with the same routes and row fields, so a client, an agent or a simulated user records signals here exactly as
it would there, a .mvs export of the namespace carries them, and `minipeek import-signals` reads them back as the next
round's examples whether they came from minipeek or from Mixpeek.

    POST /v1/retrievers/interactions          (and /list, /bulk)    -> mxp_retriever_interactions
    POST /v1/annotations                      (and /list, /bulk)    -> mxp_document_annotations

A signal collection is a system collection: it is listed and exported as .mvs like any other, and left out of the
namespace's manifest and of a document push (Mixpeek makes its own on first use).
"""
from __future__ import annotations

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
    ns.upsert_rows("collections", c["collection_id"], [{**r, "collection_id": c["collection_id"]} for r in rows],
                   "document_id")


def create_interactions(ns: Namespace, bodies: list[dict]) -> list[str]:
    rows = [interaction_row(ns, b) for b in bodies]
    write(ns, INTERACTIONS, rows)
    return [r["interaction_id"] for r in rows]


def create_annotations(ns: Namespace, bodies: list[dict], actor: str = "minipeek") -> list[dict]:
    """Stored rows for CreateAnnotationRequest bodies (validated, with target_kind and revisions: minipeek/annotations.py)."""
    from . import annotations

    return annotations.create(ns, bodies, actor)


def rows(ns: Namespace, name: str) -> list[dict]:
    c = next((c for c in ns.list("collections") if c["collection_name"] == name), None)
    return ns.rows("collections", c["collection_id"]) if c else []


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
