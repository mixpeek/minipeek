"""A simulated user: search a retriever, act on the results, and record what it did as signals (signal_store).

    minipeek simulate NAMESPACE RETRIEVER --questions q.json [--k 10] [--annotate] [--judge "criteria"]

Each question is searched through the retriever like a client would, and the user acts on what comes back:

- labelled questions ({"query", "expect": [sample names]}): a result whose sample is expected is clicked, at the
  position it came back at; with --annotate every shown result is also annotated relevant or irrelevant. This costs
  nothing (no model).
- --judge CRITERIA: an LLM decides which results are relevant (judge.Judge, the same judge explore uses), for questions
  without labels. It bills the configured provider; it is never on by default.

The rows land in the namespace's mxp_retriever_interactions and mxp_document_annotations exactly as a real client's
would (and as Mixpeek stores them), so `minipeek import-signals local:NAMESPACE` or a .mvs export reads them back.
"""
from __future__ import annotations

from typing import Any

from . import signal_store as ss


def run(svc, ns, retriever: str, questions: list[dict], k: int = 10, field: str = "source", annotate: bool = False,
        judge=None, user_id: str = "simulated-user") -> dict[str, Any]:
    clicks, annotations, searched = [], [], 0
    for i, q in enumerate(questions):
        text = q.get("query") or q.get("q")
        res = svc.execute(ns, retriever, {"inputs": {"query": text}})
        searched += 1
        docs = (res.get("documents") or [])[:k]
        names = [str(d.get(field)) for d in docs]
        if judge is not None:
            good = judge.relevant(text, [n for n in names if n and n != "None"])
        else:
            good = set(map(str, q.get("expect") or []))
        for pos, (d, n) in enumerate(zip(docs, names)):
            hit = n in good
            if hit:
                clicks.append({"feature_id": d["document_id"], "interaction_type": ["click"], "position": pos,
                               "execution_id": res["execution_id"], "retriever_id": res["retriever_id"],
                               "query_snapshot": {"query": text}, "document_score": d.get("score"),
                               "result_set_size": len(docs), "user_id": user_id, "session_id": f"sim-{i}"})
            if annotate:
                annotations.append({"document_id": d["document_id"], "label": "relevant" if hit else "irrelevant",
                                    "payload": {"query_input": {"query": text}}, "retriever_id": res["retriever_id"],
                                    "execution_id": res["execution_id"], "actor_id": "judge" if judge else user_id,
                                    "actor_type": "agent" if judge else "user"})
    if clicks:
        ss.create_interactions(ns, clicks)
    if annotations:
        ss.create_annotations(ns, annotations)
    return {"searches": searched, "clicks": len(clicks), "annotations": len(annotations),
            "by": "llm judge" if judge is not None else "labels"}


def import_rows(ns, rows: list[dict]) -> dict[str, int]:
    """An interaction or annotation export (Mixpeek's rows, or request bodies, one per line) into the namespace."""
    inter = [r for r in rows if r.get("signal_type", "retriever_interaction") == "retriever_interaction" and r.get("feature_id")]
    ann = [{**r, "document_id": r.get("target_document_id") or r.get("document_id")} for r in rows
           if r.get("signal_type") == "document_annotation" or (r.get("label") and not r.get("feature_id"))]
    for r in inter:
        snap = (r.get("metadata") or {}).get("query_snapshot")
        if snap and not r.get("query_snapshot"):
            r["query_snapshot"] = snap
    if inter:
        ss.create_interactions(ns, inter)
    if ann:
        ss.create_annotations(ns, ann)
    return {"interactions": len(inter), "annotations": len(ann)}
