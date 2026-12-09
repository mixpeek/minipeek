"""Mixpeek's own retriever stages, run by minipeek (design step 4, opt-in).

When a Mixpeek checkout is importable (MINIPEEK_MIXPEEK_REPO=<repo>, run with its server environment), a stage runs
through Mixpeek's stage class: Mixpeek's registry (shared/retrievers/stages/registry.py) gives the class, the documents
become a SearchFlowState's current_results, and the clients are Mixpeek's MVSRetrieverAdapter over minipeek's
LocalVectorStoreProvider (step 3). minipeek's own stages stay the default; MINIPEEK_SHARED_STAGES names the stage ids
routed through Mixpeek ("all", or a comma list).

    MINIPEEK_MIXPEEK_REPO=~/Dev/mixpeek MINIPEEK_SHARED_STAGES=score_threshold,deduplicate ...

The point is one implementation: a stage that runs here through Mixpeek's code cannot drift from Cloud's.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

_READY: bool | None = None


def available() -> bool:
    """True when Mixpeek's server package imports (MINIPEEK_MIXPEEK_REPO points at a checkout)."""
    global _READY
    if _READY is not None:
        return _READY
    repo = os.environ.get("MINIPEEK_MIXPEEK_REPO")
    if not repo:
        _READY = False
        return False
    server = str(Path(repo).expanduser() / "server")
    if server not in sys.path:
        sys.path.insert(0, server)
    try:
        from shared.retrievers.stages.registry import get_stage_registry  # noqa: F401

        _READY = True
    except Exception:  # noqa: BLE001
        _READY = False
    return _READY


def routed(stage_id: str) -> bool:
    want = os.environ.get("MINIPEEK_SHARED_STAGES", "")
    if not want or not available():
        return False
    return want == "all" or stage_id in {s.strip() for s in want.split(",")}


def stage_class(stage_id: str):
    from shared.retrievers.stages.registry import get_stage_registry

    return get_stage_registry().get_stage(stage_id)


def _to_result(d: dict):
    from shared.retrievers.models import DocumentResult

    body = {k: v for k, v in d.items() if k != "_vectors"}
    body.setdefault("score", 0.0)
    return DocumentResult(**body)


def _from_result(r) -> dict:
    out = r.model_dump() if hasattr(r, "model_dump") else dict(r)
    return {k: v for k, v in out.items() if v is not None or k in ("score",)}


async def _run(stage_id: str, stage: dict, docs: list[dict], inputs: dict, namespace_id: str,
               collection_ids: list[str], provider=None) -> tuple[list[dict], dict]:
    from shared.retrievers.models import RetrieverQueryRequest, SearchFlowState

    cls = stage_class(stage_id)
    if cls is None:
        raise KeyError(f"Mixpeek's registry has no stage '{stage_id}'")
    clients = None
    if provider is not None:
        # stages that take their provider from Mixpeek's factory (the MaxSim sort) get the local one too
        import mvs.factory as _factory

        _factory.get_vector_store_provider = lambda *_a, **_k: provider
        from mvs.providers.retriever_adapter import MVSRetrieverAdapter

        adapter = MVSRetrieverAdapter(provider, internal_id="local", namespace_id=namespace_id)
        clients = type("Clients", (), {"vector": adapter, "qdrant_db": adapter})()
    config = {"stage_name": stage.get("stage_name") or stage_id, "stage_id": stage_id,
              "parameters": stage.get("parameters") or {}}
    st = cls(config)
    state = SearchFlowState(initial_query=RetrieverQueryRequest(inputs=inputs or {}),
                            current_results=[_to_result(d) for d in docs], namespace_id=namespace_id,
                            internal_id="local", collection_ids=collection_ids or [])
    resp = await st.run(state=state, clients=clients)
    return [_from_result(r) for r in resp.results], dict(resp.metadata or {})


def run_stage(stage_id: str, stage: dict, docs: list[dict], inputs: dict | None = None, namespace_id: str = "local",
              collection_ids: list[str] | None = None, provider=None) -> tuple[list[dict], dict]:
    """Run one of Mixpeek's stages over docs; -> (documents, the stage's metadata)."""
    return asyncio.run(_run(stage_id, stage, docs, inputs or {}, namespace_id, collection_ids or [], provider))


def run_stage_sync_in_loop(*a, **k) -> tuple[list[dict], dict]:
    """run_stage from code that may already be inside an event loop (runs it on a worker thread)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(run_stage, *a, **k).result()
