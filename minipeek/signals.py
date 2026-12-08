"""Signals from Mixpeek (interactions and annotations) as the next round's examples.

    minipeek import-signals ./export --out examples.json          # a .mvs export of the namespace
    minipeek import-signals mixpeek://NAMESPACE --api https://api.mixpeek.com --out examples.json

Mixpeek keeps a namespace's signals as collections in the namespace itself: mxp_retriever_interactions (clicks,
purchases, feedback), mxp_retriever_executions and mxp_retriever_queries (what was searched), and
mxp_document_annotations (labels people gave results). A .mvs export of the namespace carries them with the content
collections, and the API lists the same rows.

They become examples by Mixpeek's own rules:
- interactions: as POST /v1/retrievers/{id}/evaluations/generate-from-interactions builds a dataset. The positive types
  are click, purchase, positive_feedback, bookmark and share. Interactions are grouped by query, not by execution, and
  a query is kept when it has at least `min_interactions` distinct documents;
- annotations: as a dataset `from_annotations` (AnnotationSource) builds one. There is one query per distinct
  payload.query_input. A result is relevant when its latest label is in `relevant_labels`, with min_sources and
  or_reviewed as Mixpeek reads them, and target.expected adds a result that didn't come back.

Each relevant document is named the way explore names a sample: by the field `relevance_field` (default `source`, the
field explore's manifests pass through) of the content document it points at, so the examples line up with your local
samples. A document the export doesn't hold, or that has no such field, is reported and left out.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

POSITIVE = ("click", "purchase", "positive_feedback", "bookmark", "share")
SIGNALS = ("mxp_retriever_interactions", "mxp_retriever_executions", "mxp_retriever_queries", "mxp_document_annotations")


def _get(d: Any, path: str):
    for p in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _json(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _query_text(inputs) -> str | None:
    if isinstance(inputs, dict):
        for k in ("query", "text", "q", "search"):
            if isinstance(inputs.get(k), str) and inputs[k].strip():
                return inputs[k].strip()
        vals = [v for v in inputs.values() if isinstance(v, str) and v.strip()]
        return vals[0].strip() if len(vals) == 1 else None
    return inputs.strip() if isinstance(inputs, str) and inputs.strip() else None


def build(interactions: Iterable[dict], executions: Iterable[dict], annotations: Iterable[dict], docs: dict[str, dict],
          relevance_field: str = "source", positive_types: Iterable[str] = POSITIVE, min_interactions: int = 1,
          relevant_labels: Iterable[str] = ("relevant", "approved"), min_sources: int = 1, source_field: str = "actor_id",
          or_reviewed: bool = False, retriever_id: str | None = None) -> tuple[list[dict], dict]:
    """(examples, report): [{"query", "expect": [names]}] from signal rows and the content documents they point at."""
    pos = set(positive_types)
    rel_labels = set(relevant_labels)
    ex_inputs = {}
    for e in executions:
        eid = e.get("execution_id") or e.get("document_id")
        inputs = _json(e.get("inputs") or e.get("query_inputs") or _get(e, "metadata.inputs")) \
            or ({"query": e["query_text"]} if e.get("query_text") else None)
        if eid and inputs:
            ex_inputs[eid] = inputs
    report: dict[str, Any] = {"interactions": 0, "annotations": 0, "unmapped_documents": 0, "queries_without_text": 0}
    rel: dict[str, set] = defaultdict(set)

    def name_of(doc_id: str) -> str | None:
        d = docs.get(doc_id)
        v = _get(d, relevance_field) if d is not None else None
        if v is None:
            report["unmapped_documents"] += 1
        return str(v) if v is not None else None

    # interactions, grouped by query (Mixpeek's rule)
    by_q: dict[str, set] = defaultdict(set)
    for r in interactions:
        if retriever_id and r.get("retriever_id") not in (None, retriever_id):
            continue
        types = r.get("interaction_type") or []
        types = [types] if isinstance(types, str) else types
        if not pos & set(types):
            continue
        report["interactions"] += 1
        meta = _json(r.get("metadata")) or {}
        inputs = _json(r.get("query_inputs")) or meta.get("query_snapshot") or meta.get("query_inputs") \
            or ex_inputs.get(r.get("execution_id")) or ({"query": r["query_summary"]} if r.get("query_summary") else None)
        q = _query_text(inputs)
        if not q:
            report["queries_without_text"] += 1
            continue
        target = r.get("feature_id") or r.get("target_document_id")
        if target:
            by_q[q].add(target)
    for q, ids in by_q.items():
        if len(ids) >= min_interactions:
            for i in ids:
                n = name_of(i)
                if n:
                    rel[q].add(n)

    # annotations (AnnotationSource's rule)
    latest: dict[tuple, dict] = {}
    reviewed: dict[tuple, dict] = {}
    expected: dict[str, set] = defaultdict(set)
    for a in sorted(annotations, key=lambda a: str(a.get("updated_at") or a.get("occurred_at") or a.get("created_at") or "")):
        if retriever_id and a.get("retriever_id") not in (None, retriever_id):
            continue
        q = _query_text(_json(_get(a, "payload.query_input") or _get(a, "annotation_payload.query_input")))
        if not q:
            continue
        report["annotations"] += 1
        doc = a.get("target_document_id") or (a.get("document_id") if a.get("signal_type") != "document_annotation" else None) \
            or _get(a, "target.document_id")
        src = _get(a, source_field) or (a.get("annotator_id") if source_field == "actor_id" else None) or a.get("annotation_id") or id(a)
        label = a.get("label") if isinstance(a.get("label"), str) else _get(a, "label.value")
        if doc:
            latest[(q, doc, src)] = {"label": label}
            if _get(a, "metadata.reviewed") is True:
                reviewed[(q, doc)] = {"label": label}
        for x in _get(a, "target.expected") or _get(a, "annotation_target.expected") or []:
            expected[q].add(x if isinstance(x, str) else (x or {}).get("document_id"))
    votes: dict[tuple, set] = defaultdict(set)
    judged: set = set()
    for (q, doc, src), v in latest.items():
        judged.add((q, doc))
        if v["label"] in rel_labels:
            votes[(q, doc)].add(src)
    for qd in judged:
        q, doc = qd
        ok = len(votes.get(qd, ())) >= min_sources
        if or_reviewed and qd in reviewed:
            ok = reviewed[qd]["label"] in rel_labels
        if ok:
            n = name_of(doc)
            if n:
                rel[q].add(n)
        else:
            rel.setdefault(q, set())
    for q, ids in expected.items():
        for i in ids:
            n = name_of(i) if i else None
            if n:
                rel[q].add(n)
    examples = [{"query": q, "expect": sorted(v)} for q, v in sorted(rel.items())]
    report["examples"] = len(examples)
    return examples, report


def from_mvs(root, namespace: str | None = None, **kw) -> tuple[list[dict], dict]:
    """Examples from a .mvs export of a Mixpeek namespace (compacted or not; mvs-format reads generations)."""
    try:
        import mvs as mvsf  # the open format's reader: reads compacted namespaces too
    except ImportError:
        mvsf = None
    groups: dict[str, list[dict]] = defaultdict(list)
    rows: list = []
    if mvsf is not None:
        plane = mvsf.open(root)
        # one namespace, or every one in the plane: Mixpeek's collection exports unpack side by side (ns/<collection_id>/)
        for nid in [namespace] if namespace else (plane.namespaces() or [None]):
            docs = plane.namespace(nid).documents(vectors=False)
            rows += [(pid, p["payload"]) for pid, p in docs.items()]
    else:  # minipeek's own reader: namespaces with no generation
        from . import mvs as local

        d = Path(os.path.expanduser(str(root)))
        plane = local.Plane(d.parent.parent) if (d / "exists.json").exists() else local.Plane(d)
        ids = [d.name] if (d / "exists.json").exists() else ([namespace] if namespace else plane.namespaces())
        for nid in ids:
            points: dict = {}
            for c in plane.read(nid):
                for op in c["ops"]:
                    local.apply(points, op)
            rows += [(pid, p["payload"]) for pid, p in points.items()]
    content: dict[str, dict] = {}
    by_type = {"retriever_interaction": "mxp_retriever_interactions", "retriever_execution": "mxp_retriever_executions",
               "retriever_query": "mxp_retriever_queries", "document_annotation": "mxp_document_annotations"}
    for pid, pay in rows:
        name = _get(pay, "_internal.collection_name") or pay.get("collection_name") or ""
        cid = str(pay.get("collection_id") or "")
        kind = by_type.get(pay.get("signal_type")) or next((s for s in SIGNALS if s in (name, cid) or name.startswith(s)), None)
        if pay.get("signal_type") and not kind:
            continue  # another kind of signal (audit, platform events): not an example
        if kind:
            groups[kind].append(pay)
        else:
            content[str(pay.get("document_id") or pid)] = pay
    ex, rep = build(groups["mxp_retriever_interactions"], groups["mxp_retriever_executions"] + groups["mxp_retriever_queries"],
                    groups["mxp_document_annotations"], content, **kw)
    rep["source"] = f"{root} (.mvs)"
    return ex, rep


def from_namespace(ns, **kw) -> tuple[list[dict], dict]:
    """Examples from a local minipeek namespace's own signal collections (signal_store), the same rules as from_mvs."""
    from .signal_store import ANNOTATIONS, INTERACTIONS, is_system

    content = {str(r.get("document_id")): r for c in ns.list("collections") if not is_system(c)
               for r in ns.rows("collections", c["collection_id"])}
    from .signal_store import rows as srows

    ex, rep = build(srows(ns, INTERACTIONS), [], srows(ns, ANNOTATIONS), content, **kw)
    rep["source"] = f"minipeek namespace {ns.name}"
    return ex, rep


def from_api(api: str, namespace: str, key: str | None = None, **kw) -> tuple[list[dict], dict]:
    """Examples from a live Mixpeek namespace through its existing list APIs (interactions, annotations, documents)."""
    from .push import _req

    key = key or os.environ["MIXPEEK_API_KEY"]

    def pages(path: str, body: dict) -> list[dict]:
        out, off = [], 0
        while True:
            r = _req(api, key, namespace, "POST", path, {**body, "limit": 500, "offset": off})
            rs = r.get("results") or []
            out += rs
            off += len(rs)
            if not rs or off >= int((r.get("pagination") or {}).get("total") or off):
                return out

    inter = pages("/v1/retrievers/interactions/list", {})
    ann = pages("/v1/annotations/list", {})
    ids = {r.get("feature_id") for r in inter} | {a.get("document_id") for a in ann}
    docs = {}
    for c in pages("/v1/collections/list", {}):
        for d in pages(f"/v1/collections/{c['collection_id']}/documents/list", {}):
            if d.get("document_id") in ids:
                docs[d["document_id"]] = d
    ex, rep = build(inter, [], ann, docs, **kw)
    rep["source"] = f"{api} namespace {namespace}"
    return ex, rep
