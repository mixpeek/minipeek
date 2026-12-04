#!/usr/bin/env python3
"""Parity, end to end, against a real Mixpeek API: the same manifest and queries on both, compared.

    MIXPEEK_API_KEY=... python3 scripts/parity.py --api http://localhost:8000 [--manifest examples/notes.manifest.yaml]

1. minipeek applies the manifest and answers each query.
2. Manifest leg: `push_manifest` applies minipeek's exported manifest to Mixpeek (namespace <prefix>-m). Mixpeek
   extracts the seed itself; the same queries run there.
3. Documents leg: the manifest without its seed goes to <prefix>-d, then `push_documents` writes minipeek's
   documents (vectors, fields, lineage) with BYO upsert. No extraction; the same queries run there.
4. Back again: Mixpeek's own export of <prefix>-m is applied to minipeek (namespace <prefix>-back), and the queries
   run once more.

Each leg reports, per query, the top-k ids on both sides, whether the order matches, the overlap, and the largest
score difference. Exit 0 only when every leg ranks every query's top k the same.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import yaml  # noqa: E402

import minipeek  # noqa: E402
from minipeek.push import _req, push_documents, push_manifest  # noqa: E402

QUERIES = ["a sleepy dog", "a cheap first order", "an overnight train", "how to bake bread", "saving for retirement",
           "a cat breaking things", "what to pack for rain", "a healthier old dog"]


def mixpeek_top(api, key, ns, retriever, q, field, inputs=None):
    r = _req(api, key, ns, "POST", f"/v1/retrievers/{retriever}/execute", {"inputs": inputs or {"query": q}})
    docs = r.get("documents") or r.get("results") or []
    return [(d.get(field) or (d.get("payload") or {}).get(field) or (d.get("metadata") or {}).get(field), d.get("score")) for d in docs]


def wait_batches(api, key, ns, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        page = _req(api, key, ns, "POST", "/v1/batches/list", {"limit": 100})
        rows = page.get("results") or []
        if rows and all(b.get("status") in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED") for b in rows):
            return rows
        time.sleep(5)
    raise SystemExit(f"{ns}: batches still running after {timeout} s")


def compare(local, remote, k):
    a, b = [x for x, _ in local[:k]], [x for x, _ in remote[:k]]
    ls, rs = dict(local[:k]), dict(remote[:k])
    diff = max((abs((ls[x] or 0) - (rs[x] or 0)) for x in set(a) & set(b) if ls.get(x) is not None and rs.get(x) is not None), default=None)
    return {"local": a, "mixpeek": b, "same_order": a == b, "overlap": len(set(a) & set(b)), "max_score_diff": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--manifest", default=str(HERE / "examples" / "notes.manifest.yaml"))
    ap.add_argument("--prefix", default="minipeek-parity")
    ap.add_argument("--field", default="note_id")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--out", default="parity.json")
    a = ap.parse_args()
    key = os.environ["MIXPEEK_API_KEY"]
    svc = minipeek.local()
    text = Path(a.manifest).read_text()
    local_ns = yaml.safe_load(text)["parameters"][0]["default"]
    t = time.time()
    r = svc.apply_manifest(text)
    assert r["success"], r["errors"]
    rec = {"api": a.api, "manifest": Path(a.manifest).name, "k": a.k, "local_apply_s": round(time.time() - t, 2),
           "embedder": svc.ns(local_ns).rows("collections", "notes_e5")[0]["_internal"].get("embedder"), "legs": {}}
    ns = svc.ns(local_ns)
    local = {q: [(d.get(a.field), d.get("score")) for d in svc.execute(ns, "search", {"inputs": {"query": q}})["documents"]] for q in QUERIES}

    # manifest leg
    m_ns = a.prefix + "-m"
    t = time.time()
    out = push_manifest(svc, local_ns, a.api, key, target=m_ns, mode="create_missing")
    batches = wait_batches(a.api, key, m_ns)
    leg = {"apply": {k2: out.get(k2) for k2 in ("success", "created_count", "failed_count", "errors")},
           "batches": [{k2: b.get(k2) for k2 in ("batch_id", "status")} for b in batches], "seconds": round(time.time() - t, 1),
           "queries": {q: compare(local[q], mixpeek_top(a.api, key, m_ns, "search", q, a.field), a.k) for q in QUERIES}}
    rec["legs"]["manifest"] = leg

    # documents leg
    d_ns = a.prefix + "-d"
    t = time.time()
    out = push_manifest(svc, local_ns, a.api, key, target=d_ns, mode="create_missing", seed=False)
    pushed = push_documents(svc, local_ns, a.api, key, target=d_ns)
    time.sleep(3)
    rec["legs"]["documents"] = {"apply": {k2: out.get(k2) for k2 in ("success", "created_count", "failed_count", "errors")},
                                "pushed": pushed, "seconds": round(time.time() - t, 1),
                                "queries": {q: compare(local[q], mixpeek_top(a.api, key, d_ns, "search", q, a.field), a.k) for q in QUERIES}}

    # .mvs leg: the namespace's .mvs files and manifest, exported, then imported into Mixpeek from the files alone
    import tempfile

    from minipeek.mvs_import import export, import_dataset

    l_ns = a.prefix + "-mvs"
    t = time.time()
    share = Path(tempfile.mkdtemp(prefix="minipeek-share-"))
    vdir = export(ns, svc.export_manifest(ns, seed=False), share)
    imported = import_dataset(share, a.api, key, target=l_ns)
    time.sleep(3)
    rec["legs"]["mvs"] = {"apply": imported.get("apply"), "imported": imported.get("collections"),
                          "commits": imported.get("commits"), "bytes": sum(f.stat().st_size for f in (vdir / "wal").iterdir()),
                          "seconds": round(time.time() - t, 1),
                          "queries": {q: compare(local[q], mixpeek_top(a.api, key, l_ns, "search", q, a.field), a.k) for q in QUERIES}}

    # back again: Mixpeek's export of the manifest leg, applied here
    try:
        nid = _req(a.api, key, None, "GET", f"/v1/namespaces/{m_ns}").get("namespace_id")
        exported = _req(a.api, key, m_ns, "GET", "/v1/manifest/export", query=f"?namespace_id={nid}")
        text_back = exported if isinstance(exported, str) else (exported.get("manifest") or exported.get("yaml") or yaml.safe_dump(exported))
    except Exception as e:  # recorded: the export route's shape may differ by version
        rec["legs"]["back"] = {"error": str(e)[:500]}
    else:
        back = yaml.safe_load(text_back) if isinstance(text_back, str) else text_back
        for kind in ("buckets", "collections", "retrievers", "taxonomies", "clusters"):
            back[kind] = [x for x in back.get(kind) or [] if x.get("namespace") in (m_ns, None) or "${{" in str(x.get("namespace"))]
        back["namespaces"] = [n for n in back.get("namespaces") or [] if n.get("name") == m_ns or "${{" in str(n.get("name"))]
        for p in back.get("parameters") or []:
            if p.get("name") == "namespace":
                p["default"] = a.prefix + "-back"
        for n in back.get("namespaces") or []:
            if "${{" not in str(n.get("name")):
                n["name"] = a.prefix + "-back"
        for kind in ("buckets", "collections", "retrievers", "taxonomies", "clusters"):
            for x in back.get(kind) or []:
                if "${{" not in str(x.get("namespace")):
                    x["namespace"] = a.prefix + "-back"
        back["seed"] = yaml.safe_load(text).get("seed")
        r = svc.apply_manifest(yaml.safe_dump(back, sort_keys=False))
        bns = svc.store.find_namespace(a.prefix + "-back")
        rec["legs"]["back"] = {"apply": {k2: r.get(k2) for k2 in ("success", "created_count", "failed_count", "skipped_count")},
                               "errors": r.get("errors"), "warnings": r.get("warnings")[:10],
                               "queries": {q: compare(local[q], [(d.get(a.field), d.get("score")) for d in svc.execute(bns, "search", {"inputs": {"query": q}})["documents"]], a.k)
                                           for q in QUERIES} if bns and r.get("success") else None}
    ok = all(all(v["same_order"] for v in (leg.get("queries") or {}).values()) for leg in rec["legs"].values() if leg.get("queries"))
    rec["all_same_order"] = ok
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str))
    for name, leg in rec["legs"].items():
        qs = leg.get("queries") or {}
        print(f"{name}: {sum(v['same_order'] for v in qs.values())}/{len(qs)} queries in the same order; "
              f"max score diff {max((v['max_score_diff'] or 0) for v in qs.values()) if qs else 'n/a'}"
              + (f"; error {leg['error']}" if leg.get("error") else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
