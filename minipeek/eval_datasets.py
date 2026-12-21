"""Evaluation datasets, on Mixpeek's core API and shapes (EvaluationDataset, GroundTruthQuery, DatasetListResponse):

    POST /v1/retrievers/evaluations/datasets                          CreateDatasetRequest -> EvaluationDataset
                                      (queries, or from_annotations: an AnnotationSource, minipeek/annotations.py)
    GET  /v1/retrievers/evaluations/datasets?page&page_size           -> DatasetListResponse
    GET  /v1/retrievers/evaluations/datasets/{dataset_identifier}     -> EvaluationDataset
    POST /v1/retrievers/{retriever_id}/evaluations/generate-from-interactions
                                                                      GenerateFromInteractionsRequest -> EvaluationDataset

Stored in the namespace's MVS (a system collection, mxp_evaluation_datasets), so they travel in a .mvs export. A
dataset generated from interactions reads the namespace's own mxp_retriever_interactions (signal_store), by Mixpeek's
rule: positive interaction types, at least min_interactions distinct documents per query.
"""
from __future__ import annotations

import secrets
import time
from collections import defaultdict

from . import signal_store as ss

DATASETS = "mxp_evaluation_datasets"
POSITIVE = ("click", "long_view", "purchase", "add_to_cart", "positive_feedback", "bookmark", "share")


class DatasetError(ValueError):
    pass


def _rows(ns) -> list[dict]:
    return ss.rows(ns, DATASETS)


def get(ns, ident: str) -> dict:
    d = next((r for r in _rows(ns) if ident in (r.get("dataset_id"), r.get("dataset_name"))), None)
    if d is None:
        raise KeyError(f"evaluation dataset '{ident}' not found")
    return {k: v for k, v in d.items() if k not in ("document_id", "collection_id", "signal_type")}


def create(ns, body: dict) -> dict:
    name = body.get("dataset_name")
    if not name:
        raise DatasetError("dataset_name is required")
    if any(r.get("dataset_name") == name for r in _rows(ns)):
        raise FileExistsError(f"dataset_name '{name}' is taken")
    if (body.get("queries") is None) == (body.get("from_annotations") is None):
        raise DatasetError("give either queries or from_annotations, not both and not neither")
    meta = dict(body.get("metadata") or {})
    raw = body.get("queries")
    if body.get("from_annotations") is not None:
        from . import annotations

        try:
            raw, built = annotations.dataset_queries(ns, body["from_annotations"])
        except ss.SignalError as e:
            raise DatasetError(str(e)) from None
        meta.update(built)
    elif not raw:
        raise DatasetError("queries must hold at least one query")
    qs = []
    for i, q in enumerate(raw):
        if "query_input" not in q or "relevant_documents" not in q:
            raise DatasetError(f"query {i}: query_input and relevant_documents are required")
        qs.append({"query_id": q.get("query_id") or f"q{i + 1}", "query_input": q["query_input"],
                   "relevant_documents": list(q["relevant_documents"]),
                   **({"relevance_scores": q["relevance_scores"]} if q.get("relevance_scores") else {})})
    if meta.get("heldout_ids") is not None:  # a split fixed with the dataset, before any trial (evaluate.held_of)
        from .evaluate import check_split

        try:
            check_split(meta["heldout_ids"], [q["query_id"] for q in qs])
        except ValueError as e:
            raise DatasetError(f"metadata.{e}") from None
    now = time.time()
    did = f"ds_{secrets.token_hex(6)}"
    rec = {"dataset_id": did, "dataset_name": name, "description": body.get("description"), "queries": qs,
           "query_count": len(qs), "relevance_field": body.get("relevance_field"), "metadata": meta,
           "namespace_id": ns.id, "internal_id": "local", "created_at": now, "updated_at": now}
    ss.write(ns, DATASETS, [{**rec, "document_id": did, "signal_type": "evaluation_dataset"}])
    return rec


def listing(ns, page: int = 1, page_size: int = 20) -> dict:
    rows = [get(ns, r["dataset_id"]) for r in _rows(ns)]
    start = (max(1, page) - 1) * page_size
    return {"datasets": rows[start: start + page_size], "total": len(rows), "page": page, "page_size": page_size}


def from_interactions(ns, retriever_id: str, body: dict) -> dict:
    pos = set(body.get("positive_interaction_types") or POSITIVE)
    need = int(body.get("min_interactions") or 1)
    days = body.get("lookback_days")
    cut = time.time() - float(days) * 86400 if days else None
    by_q: dict[str, set] = defaultdict(set)
    inputs: dict[str, dict] = {}
    for r in ss.rows(ns, ss.INTERACTIONS):
        if r.get("retriever_id") not in (None, retriever_id):
            continue
        if not pos & set(r.get("interaction_type") or []):
            continue
        if cut is not None:
            try:
                from datetime import datetime

                if datetime.fromisoformat(str(r.get("timestamp"))).timestamp() < cut:
                    continue
            except ValueError:
                pass
        snap = (r.get("metadata") or {}).get("query_snapshot")
        if not snap:
            continue
        key = str(sorted(snap.items()))
        inputs[key] = snap
        by_q[key].add(r["feature_id"])
    qs = [{"query_id": f"q{i + 1}", "query_input": inputs[k], "relevant_documents": sorted(v)}
          for i, (k, v) in enumerate(sorted(by_q.items())) if len(v) >= need]
    if not qs:
        raise DatasetError("no query has enough positive interactions for this retriever")
    name = body.get("dataset_name") or f"{retriever_id}-interactions-{int(time.time())}"
    return create(ns, {"dataset_name": name, "queries": qs,
                       "description": f"generated from interactions on {retriever_id}",
                       "metadata": {"source": "interactions", "retriever_id": retriever_id,
                                    "min_interactions": need, "positive_interaction_types": sorted(pos)}})
