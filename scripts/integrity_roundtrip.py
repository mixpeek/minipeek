#!/usr/bin/env python3
"""The integrity guarantee, end to end on a live Mixpeek: minipeek -> Cloud -> Cloud's .mvs export -> minipeek.

    MIXPEEK_API_KEY=... python scripts/integrity_roundtrip.py [--manifest examples/notes.manifest.yaml]
        [--out docs/integrity-roundtrip-YYYY-MM-DD.json]

1. A minipeek namespace is built from the manifest (its documents and vectors made here) and its integrity manifest
   taken (minipeek.integrity: per-document digests of the fields and of every vector as float32).
2. Pushed to a fresh Mixpeek namespace with its vectors (push_manifest + push_documents).
3. Each collection exported from Cloud as .mvs with vectors; its digests must equal minipeek's (minipeek -> Cloud).
4. Cloud's export loaded into a fresh minipeek namespace (load_mvs); digests equal again (Cloud -> minipeek), and a
   search on the loaded copy answers.
The Cloud namespace is deleted at the end.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import argparse
import datetime as dt
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO / "examples" / "notes.manifest.yaml"))
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--query", default="a lazy dog")
    ap.add_argument("--out", default=str(REPO / "docs" / f"integrity-roundtrip-{dt.date.today()}.json"))
    a = ap.parse_args()
    key = os.environ["MIXPEEK_API_KEY"]
    os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="integrity-"))
    from minipeek import integrity, push
    from minipeek.mvs_import import load_mvs
    from minipeek.service import Service

    svc = Service()
    r = svc.apply_manifest(Path(a.manifest).read_text())
    assert r.get("success"), r.get("errors")
    name = next(x["name"] for x in r["resources"] if x["resource_type"] == "namespace")
    ns = svc.ns(name)
    want = integrity.of_namespace(ns)
    call = lambda m, p, b=None, n=None: push._req(a.api, key, n, m, p, b)  # noqa: E731
    target = f"integrity-{int(time.time())}"
    rec = {"date": dt.datetime.utcnow().isoformat() + "Z", "api": a.api, "manifest": a.manifest, "namespace": target,
           "minipeek_digest": want["digest"], "documents": sum(c["count"] for c in want["collections"].values())}
    t0 = time.time()
    try:
        push.push_manifest(svc, name, a.api, key, target=target, seed=False, carry=True)
        push.push_documents(svc, name, a.api, key, target=target)
        time.sleep(15)
        cols = {c["collection_name"]: c["collection_id"] for c in call("POST", "/v1/collections/list", {"limit": 100}, n=target).get("results") or []}
        root = Path(tempfile.mkdtemp())
        for cname in want["collections"]:
            e = call("POST", f"/v1/collections/{cols[cname]}/export", {"format": "mvs", "include_vectors": True}, n=target)
            with urllib.request.urlopen(e["download_url"], timeout=600) as f:
                tarfile.open(fileobj=io.BytesIO(f.read())).extractall(root, filter="data")
        groups = integrity.read_mvs(root)
        ids = {v: k for k, v in cols.items()}
        got = integrity.manifest({ids.get(k, k): v for k, v in groups.items()})
        rec["to_cloud"] = {k: v for k, v in integrity.verify(want, got).items() if k != "differences"}
        load_mvs(svc, root, f"{name}-from-cloud", manifest_text=svc.export_manifest(ns, seed=False), names=ids)
        back = integrity.of_namespace(svc.ns(f"{name}-from-cloud"))
        rec["from_cloud"] = {k: v for k, v in integrity.verify(want, back).items() if k != "differences"}
        ret = ns.list("retrievers")[0]["retriever_name"] if ns.list("retrievers") else None
        if ret:
            hits = svc.execute(svc.ns(f"{name}-from-cloud"), ret, {"inputs": {"query": a.query}})["documents"]
            rec["search_on_loaded_copy"] = len(hits)
    finally:
        try:
            call("DELETE", f"/v1/namespaces/{target}")
            rec["cloud_namespace_deleted"] = True
        except Exception as e:  # noqa: BLE001
            rec["cloud_namespace_deleted"] = f"failed: {e}"
        rec["seconds"] = round(time.time() - t0, 1)
    rec["ok"] = bool(rec.get("to_cloud", {}).get("ok") and rec.get("from_cloud", {}).get("ok") and rec.get("search_on_loaded_copy"))
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
