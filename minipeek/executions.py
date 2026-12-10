"""A retriever's past executions and batch execution, on Mixpeek's routes and answers (api/retrievers):

    GET  /v1/retrievers/{r}/executions/{e}           ExecutionDetail: the stored record, statistics kept and result
                                                     rows not (documents_retained false), as Cloud stores it
    GET  /v1/retrievers/{r}/executions/{e}/status    the run's state; a finished run answers from its history
    GET  /v1/retrievers/{r}/executions/{e}/profile   the per-stage timings and counts it ran with
    POST /v1/retrievers/{r}/execute/batch            1 to 16 queries {inputs, filters}, settings.limit (10) per query:
                                                     ExecuteBatchResponse {retriever_id, total_queries, completed,
                                                     failed, results [{query_index, status, documents, error,
                                                     execution_id}], optimization_applied, total_duration_ms}
"""
from __future__ import annotations

import time

from .signal_store import EXECUTIONS, flush_executions, rows


class ExecutionError(LookupError):
    def __init__(self, msg: str, status: int = 404):
        super().__init__(msg)
        self.status = status


def _find(svc, ns, retriever: str, execution_id: str) -> dict:
    r = svc._get(ns, "retrievers", retriever)
    flush_executions(ns)
    row = next((x for x in rows(ns, EXECUTIONS) if x.get("execution_id") == execution_id), None)
    if row is None or row.get("retriever_id") != r["retriever_id"]:
        raise ExecutionError(f"execution '{execution_id}' not found for retriever '{retriever}'")
    return row


def detail(svc, ns, retriever: str, execution_id: str) -> dict:
    x = _find(svc, ns, retriever, execution_id)
    n = x.get("results_count") or 0
    return {"retriever_id": x["retriever_id"], "execution_id": execution_id, "status": x.get("status") or "completed",
            "degraded": [], "documents": [], "results": [], "documents_retained": False, "total_returned": n,
            "pagination": {"total": n}, "stage_statistics": x.get("stage_statistics"), "budget": {},
            "warnings": x.get("warnings") or [], "error": None, "duration_ms": x.get("duration_ms"),
            "created_at": x.get("occurred_at"), "completed_at": x.get("occurred_at")}


def status(svc, ns, retriever: str, execution_id: str) -> dict:
    x = _find(svc, ns, retriever, execution_id)
    stages = list(((x.get("stage_statistics") or {}).get("stages") or {}))
    return {"execution_id": execution_id, "retriever_id": x["retriever_id"], "status": x.get("status") or "completed",
            "source": "history", "current_stage": None, "completed_stages": stages,
            "heartbeat_at": x.get("occurred_at"), "total_returned": x.get("results_count") or 0}


def profile(svc, ns, retriever: str, execution_id: str) -> dict:
    x = _find(svc, ns, retriever, execution_id)
    st = x.get("stage_statistics") or {}
    return {"execution_id": execution_id, "retriever_id": x["retriever_id"], "stages": st.get("stages") or {},
            "total_duration_ms": st.get("total_duration_ms"), "mvs": None, "optimizer": None}


def batch(svc, ns, retriever: str, body: dict) -> dict:
    qs = (body or {}).get("queries")
    if not isinstance(qs, list) or not 1 <= len(qs) <= 16:
        raise ExecutionError("queries holds 1 to 16 queries; split a larger set into several requests", 422)
    if (body or {}).get("stream"):
        raise ExecutionError("stream: true answers server-sent events on Cloud; minipeek answers the whole batch "
                             "(send stream: false)", 422)
    limit = int(((body or {}).get("settings") or {}).get("limit") or 10)
    r = svc._get(ns, "retrievers", retriever)
    t0 = time.time()
    results = []
    for i, q in enumerate(qs):
        try:
            out = svc.execute(ns, r["retriever_id"], {"inputs": q.get("inputs") or {},
                                                      **({"filters": q["filters"]} if q.get("filters") else {}),
                                                      "return_vectors": bool(body.get("return_vectors"))})
            results.append({"query_index": i, "status": "completed", "documents": (out.get("documents") or [])[:limit],
                            "error": None, "execution_id": out.get("execution_id")})
        except Exception as e:  # noqa: BLE001 - one query's failure is its own result, as on Cloud
            results.append({"query_index": i, "status": "failed", "documents": [], "error": str(e)[:500],
                            "execution_id": None})
    done = sum(1 for x in results if x["status"] == "completed")
    return {"retriever_id": r["retriever_id"], "total_queries": len(qs), "completed": done, "failed": len(qs) - done,
            "results": results, "optimization_applied": True, "total_duration_ms": round((time.time() - t0) * 1000, 1)}
