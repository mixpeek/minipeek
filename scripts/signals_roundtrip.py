"""Signals from Mixpeek as the next round, end to end on a live Mixpeek (12-03: users provide eval
criteria, and export Mixpeek Cloud signals and annotations as .mvs, imported into minipeek as the next round of
iteration).

    MIXPEEK_API_KEY=... python scripts/signals_roundtrip.py [--api https://api.mixpeek.com] [--dataset scifact]
        [--out docs/signals-roundtrip-YYYY-MM-DD.json] [--keep]

1. Data: a matrix dataset (default SciFact: 60 claims over 1,500 abstracts, public). The claims are split by the
   same sha256 rule explore uses: the held-out third is only ever scored, never shown to explore or to Mixpeek.
2. Round 1: explore with no examples (it checks each sample against its own words), metric NDCG@10.
3. Deploy: the winner's manifest and documents go to a fresh Mixpeek namespace (minipeek push, documents leg).
4. Use: each of the other two thirds of the claims is searched on Mixpeek, and the results a reader would click (the
   abstracts the claim's truth names, as Mixpeek returned them) are recorded as Mixpeek interactions against that
   execution. Nothing else is written.
5. Export: every collection of the namespace, the mxp_ signal collections included, as .mvs (POST
   /v1/collections/{id}/export, format mvs), downloaded and unpacked side by side.
6. Round 2: `minipeek import-signals` on the export (signals.from_mvs) gives the examples, and explore runs again with
   them.
7. Both winners are scored on the held-out claims, locally, the same way. The namespace is deleted unless --keep.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "matrix")]
os.environ.setdefault("MIXPEEK_LOOP", "minipeek-signals-roundtrip")

GOALS = {"scifact": "find the abstracts that support or refute a scientific claim"}


def held(q: str) -> bool:
    return int(hashlib.sha256(q.encode()).hexdigest(), 16) % 3 == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--out", default=str(REPO / "docs" / f"signals-roundtrip-{dt.date.today()}.json"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--work", help="a working directory to reuse (its store keeps the vectors already built)")
    a = ap.parse_args()
    key = os.environ["MIXPEEK_API_KEY"]

    import build as mb
    from minipeek import explore as ex
    from minipeek import push, signals
    from minipeek.evaluate import _agg, score_query
    from minipeek.service import Service
    from minipeek.store import Store

    def call(method, path, body=None, ns=None):
        return push._req(a.api, key, ns, method, path, body)

    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="signals-roundtrip-"))
    print("work", work, flush=True)
    t0 = time.time()
    truth = mb.build(a.dataset, work / "data")  # seeded: the same claims and abstracts on a rerun
    samples = work / "data" / "samples"
    goal = GOALS.get(a.dataset, a.dataset)
    k, crit = 10, {"metric": "ndcg10", "k": 10, "max_minutes": 60}
    hold = [t for t in truth if held(t["query"])]
    pool = [t for t in truth if not held(t["query"])]
    rec: dict = {"dataset": a.dataset, "goal": goal, "source": "mixpeek", "api": a.api, "questions": len(truth),
                 "heldout_questions": len(hold), "signal_questions": len(pool), "metric": "ndcg10", "k": k}

    svc = Service(Store(str(work / "home")))

    def score(ns_name: str, retr: str) -> float:
        ns = svc.ns(ns_name)
        rows = []
        for t in hold:
            t4 = time.time()
            got = [d.get("source") for d in svc.execute(ns, retr, {"inputs": {"query": t["query"]}})["documents"]]
            rows.append({**score_query(got, set(t["expect"]), k), "ms": (time.time() - t4) * 1000})
        return round(_agg(rows)["ndcg10"], 4)

    # 2. round 1, no examples
    t1 = time.time()
    from minipeek import experiments as exps

    done1 = sorted((r for r in exps.recent(work / "home") if str(r.get("id")).startswith("round1-")), key=lambda r: r["id"]) if a.work else []
    done1 = [d for d in done1 if d.get("status") == "done" and d.get("namespace")]
    if done1:  # --work: round 1 already ran in this store; its winner is reused, not explored again
        r1 = done1[-1]
        rec["round1_reused"] = r1.get("id")
    else:
        r1 = ex.explore(svc, goal, str(samples), None, name="round1", k=k, criteria=crit, max_rounds=a.rounds)
    rec["round1"] = {"winner": r1["winner"], "self_check": r1.get("self_check"),
                     "seconds": r1.get("seconds") or round(time.time() - t1, 1),
                     "heldout": score(r1["namespace"], r1["retriever"])}
    print("round 1", rec["round1"], flush=True)

    # 3. deploy the winner to a fresh namespace
    target = f"signals-roundtrip-{int(time.time())}"
    rec["namespace"] = target
    t2 = time.time()
    applied = push.push_manifest(svc, r1["namespace"], a.api, key, target=target, seed=False, carry=True)
    if applied.get("errors"):
        raise SystemExit(f"manifest apply failed: {json.dumps(applied)[:800]}")
    pushed = push.push_documents(svc, r1["namespace"], a.api, key, target=target)
    rec["deploy"] = {"seconds": round(time.time() - t2, 1), "documents": pushed.get("collections")}
    try:
        retr = call("GET", f"/v1/retrievers/{r1['retriever']}", ns=target)
        rid = retr.get("retriever_id")

        # 4. use it: search, and click what a reader looking for the claim's evidence would click
        clicks, searched, ex_ids = 0, 0, []
        for t in pool:
            res = call("POST", f"/v1/retrievers/{r1['retriever']}/execute", {"inputs": {"query": t["query"]}}, ns=target)
            searched += 1
            exe = res.get("execution_id") or (res.get("execution_metadata") or {}).get("execution_id")
            ex_ids.append(exe)
            docs = res.get("documents") or res.get("results") or []
            want = set(t["expect"])
            for pos, d in enumerate(docs[:k]):
                if d.get("source") in want:
                    call("POST", "/v1/retrievers/interactions",
                         {"feature_id": d["document_id"], "interaction_type": ["click"], "position": pos,
                          "execution_id": exe, "retriever_id": rid, "query_snapshot": {"query": t["query"]},
                          "document_score": d.get("score"), "result_set_size": len(docs)}, ns=target)
                    clicks += 1
        rec["use"] = {"searches": searched, "clicks": clicks, "executions_with_id": sum(bool(e) for e in ex_ids)}
        print("use", rec["use"], flush=True)

        # 5. export every collection as .mvs (signal collections are written asynchronously: wait for the clicks)
        exp = work / "export"
        shutil.rmtree(exp, ignore_errors=True)  # a reused --work holds the last run's export
        exp.mkdir()
        deadline = time.time() + 900
        while True:
            cols = call("POST", "/v1/collections/list", {"limit": 100}, ns=target).get("results") or []
            names = {c["collection_name"]: c["collection_id"] for c in cols}
            if "mxp_retriever_interactions" in names:
                n = call("POST", "/v1/retrievers/interactions/list", {"limit": 1000}, ns=target)
                got = len(n.get("results") or n.get("interactions") or [])
                if got >= clicks or time.time() > deadline:
                    break
            elif time.time() > deadline:
                break
            time.sleep(20)
        exported = {}
        for name, cid in names.items():
            if name.startswith("mxp_") and name not in signals.SIGNALS:
                continue  # audit, platform events: not examples
            try:
                e = call("POST", f"/v1/collections/{cid}/export", {"format": "mvs", "include_vectors": False}, ns=target)
            except push.PushError as err:
                if "No documents found" in str(err):  # an empty collection (a signal kind nobody produced): nothing to export
                    exported[name] = 0
                    continue
                raise
            exported[name] = e.get("document_count")
            if e.get("download_url"):
                with urllib.request.urlopen(e["download_url"], timeout=300) as f:
                    tarfile.open(fileobj=io.BytesIO(f.read())).extractall(exp, filter="data")
        rec["export"] = {"collections": exported}

        # 6. round 2 on the signals
        examples, rep = signals.from_mvs(str(exp))
        rec["signals"] = {k2: v for k2, v in rep.items() if k2 != "source"}
        rec["examples"] = len(examples)
        leaked = [e for e in examples if held(e.get("query") or e.get("q") or "")]
        rec["examples_from_heldout"] = len(leaked)
        print("signals", rec["signals"], "examples", len(examples), flush=True)
        t3 = time.time()
        r2 = ex.explore(svc, goal, str(samples), examples, name="round2", k=k, criteria=crit, max_rounds=a.rounds)
        rec["round2"] = {"winner": r2["winner"], "seconds": round(time.time() - t3, 1),
                         "heldout": score(r2["namespace"], r2["retriever"])}
        print("round 2", rec["round2"], flush=True)
    finally:
        if not a.keep:
            try:
                call("DELETE", f"/v1/namespaces/{target}")
                rec["namespace_deleted"] = True
            except Exception as e:  # noqa: BLE001
                rec["namespace_deleted"] = f"failed: {e}"
        rec["seconds"] = round(time.time() - t0, 1)
        Path(a.out).write_text(json.dumps(rec, indent=1, default=str) + "\n")
        print("wrote", a.out)
    return 0 if rec.get("round2", {}).get("heldout", -1) >= rec["round1"]["heldout"] else 1


if __name__ == "__main__":
    sys.exit(main())
