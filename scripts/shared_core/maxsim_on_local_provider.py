"""Mixpeek's MaxSim sort stage (sort/maxsim), run through minipeek.shared_core over minipeek's LocalVectorStoreProvider:
the stage reads each candidate's token vectors through provider.search_multi and reorders by MaxSim. Its order must
equal MaxSim computed directly. Prints one JSON line.

    MINIPEEK_MIXPEEK_REPO=~/Dev/mixpeek  ~/Dev/mixpeek/server/.venv/bin/python scripts/shared_core/maxsim_on_local_provider.py"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="maxsim-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from minipeek import shared_core  # noqa: E402

if not shared_core.available():
    print(json.dumps({"skipped": "Mixpeek's server package does not import (MINIPEEK_MIXPEEK_REPO)"}))
    sys.exit(0)

import numpy as np  # noqa: E402

from minipeek.mvs_provider import LocalVectorStoreProvider, Point  # noqa: E402
from minipeek.service import Service  # noqa: E402
from shared.retrievers.stages.sort.maxsim.services import MaxSimRerankStage  # noqa: E402

URI = "mixpeek://colbert_extractor@v1/colbertv2_v1"
index_name, _inf = MaxSimRerankStage({"parameters": {}})._resolve_feature(URI) if hasattr(MaxSimRerankStage, "_resolve_feature") else (None, None)

svc = Service()
assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: ms}]
buckets: [{name: b, namespace: ms, schema: {properties: {t: {type: string}}}}]
collections: [{name: c, namespace: ms, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}]
""")["success"]
ns = svc.ns("ms")
cid = ns.get("collections", "c")["collection_id"]
rng = np.random.default_rng(3)
toks = {f"d{i}": rng.normal(size=(4, 8)).tolist() for i in range(5)}
pv = LocalVectorStoreProvider(svc.store)
asyncio.run(pv.upsert(ns.id, [Point(id=d, payload={"collection_id": cid, "document_id": d}, multi_vectors={index_name: t})
                              for d, t in toks.items()]))
q = rng.normal(size=(3, 8)).tolist()


def maxsim(qv, dv):
    Q = np.asarray(qv, dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    D = np.asarray(dv, dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return float((Q @ D.T).max(axis=1).sum())


want = sorted(toks, key=lambda d: -maxsim(q, toks[d]))
docs = [{"document_id": d, "collection_id": cid, "score": 0.0} for d in sorted(toks)]
out, meta = shared_core.run_stage("maxsim_rerank", {"parameters": {"feature_uri": URI, "query_vectors": q}}, docs,
                                  namespace_id=ns.id, collection_ids=[cid], provider=pv)
got = [d["document_id"] for d in out]
print(json.dumps({"ok": got == want, "index": index_name, "mixpeek_order": got, "direct_order": want,
                  "meta": {k: v for k, v in meta.items() if k in ("candidate_ids_ignored",)}}))
