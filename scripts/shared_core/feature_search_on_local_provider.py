"""Mixpeek's own FeatureSearchStage, through Mixpeek's own MVSRetrieverAdapter, over minipeek's LocalVectorStoreProvider
(design step 3: the storage port). Run with Mixpeek's server environment:

    MIXPEEK_REPO=~/Dev/mixpeek  $MIXPEEK_REPO/server/.venv/bin/python scripts/shared_core/feature_search_on_local_provider.py

Prints one JSON line: the ranked results, which provider methods the stage reached, and ok."""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
sys.path.insert(0, str(REPO / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="sharedcore-"))

from minipeek.mvs_provider import LocalVectorStoreProvider, Point  # noqa: E402
from minipeek.service import Service  # noqa: E402

URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
IDX = "text_extractor_v1_embedding"


class Recording(LocalVectorStoreProvider):
    calls: list = []

    def __getattribute__(self, name):
        attr = super().__getattribute__(name)
        if not name.startswith("_") and callable(attr) and asyncio.iscoroutinefunction(attr):
            Recording.calls.append(name)
        return attr


async def main():
    from mvs.providers.retriever_adapter import MVSRetrieverAdapter
    from shared.retrievers.stages.filter.feature_search.models import FeatureSearchConfig, FeatureSearchParameters
    from shared.retrievers.stages.filter.feature_search.services import FeatureSearchStage

    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: core}]
buckets: [{name: b, namespace: core, schema: {properties: {text: {type: string}}}}]
collections: [{name: notes, namespace: core, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}]
""")["success"]
    ns = svc.ns("core")
    cid = ns.get("collections", "notes")["collection_id"]
    texts = {"d_dog": ([0.9, 0.1, 0.0, 0.0], "a lazy dog sleeps in the sun"),
             "d_rev": ([0.0, 0.9, 0.1, 0.0], "the quarterly revenue report"),
             "d_pwd": ([0.0, 0.0, 0.9, 0.1], "how to reset a password")}
    pv = Recording(svc.store)
    await pv.upsert(ns.id, [Point(id=i, vectors={IDX: v}, payload={"collection_id": cid, "text": t, "document_id": i})
                            for i, (v, t) in texts.items()], internal_id="int_local")
    adapter = MVSRetrieverAdapter(pv, internal_id="int_local", namespace_id=ns.id)
    stage = FeatureSearchStage.__new__(FeatureSearchStage)
    stage._current_state, stage._search_warnings = None, []
    cfg = FeatureSearchConfig(feature_uri=URI, query={"input_mode": "text", "value": "a sleepy dog"}, top_k=10)
    params = FeatureSearchParameters(searches=[cfg], final_top_k=3)
    coll = {"collection_id": cid, "vector_indexes": [{"feature_uri": URI, "name": IDX, "vector_index_name": IDX}]}
    res = await stage._execute_single_feature_filter(
        clients=type("C", (), {"vector": adapter, "qdrant_db": adapter})(), params=params,
        embedding_data=([1.0, 0.0, 0.0, 0.0], IDX, cfg, None), filters=None, namespace_id=ns.id,
        collection_ids=[cid], collections_data=[coll])
    # the read paths other stages take through the same adapter: attribute_filter and traverse_edge scroll through
    # adapter.client.scroll, count_points, get_points by point id
    # a caller's LogicalOperator, which the adapter compiles with Mixpeek's to_mvs_filter into the shard's format
    flt = {"AND": [{"field": "text", "operator": "eq", "value": "the quarterly revenue report"}]}
    pts, _nxt = await adapter.client.scroll(collection_name=ns.id, scroll_filter=flt, limit=10, with_payload=True)
    scrolled = sorted(getattr(p, "id", None) for p in pts)
    allpts, _ = await adapter.client.scroll(collection_name=ns.id, limit=2, with_payload=True)
    got = await adapter.get_points(["d_pwd", "d_dog"])
    reads = {"scroll_filtered": scrolled, "scroll_page": len(allpts),
             "get_points": sorted(getattr(p, "id", None) or (p.get("document_id") if isinstance(p, dict) else None)
                                  for p in got)}
    reads_ok = reads == {"scroll_filtered": ["d_rev"], "scroll_page": 2, "get_points": ["d_dog", "d_pwd"]}
    ranked = [(r.document_id, round(float(r.score), 4)) for r in res]
    dumped = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in res]
    hydrated = all(d.get("text") == texts[d["document_id"]][1] for d in dumped)
    ok = bool(ranked) and ranked[0][0] == "d_dog" and len(ranked) == 3 and hydrated and reads_ok
    print(json.dumps({"ok": ok, "ranked": ranked, "payload_hydrated": hydrated, "reads": reads,
                      "provider_calls": sorted(set(Recording.calls))}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
