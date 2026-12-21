"""One recorded run per data type through the whole lifecycle, with the model registry choosing the models.

    MIXPEEK_API_KEY=... python scripts/lifecycle_proof.py --dataset scifact [--out docs/lifecycle-proof-<dataset>.json]

Mixpeek's direction, 12-08: confirm the full lifecycle (local iteration, MVS export, Parquet, integration) and that local
iteration uses the model registry, the marketplace listing, to select its models. Each stage is recorded with what
shows it passed:

1. registry    explore looks the listing up (no key) and adds its runnable text-model candidates to the climb
2. outside     a model outside minipeek's four built-ins is tried at some tier (its variant and score)
3. winner      the climb ends at diminishing returns with a winner
4. confirm     confirm-on: the finalists go to Mixpeek with their documents, are searched there, and the winner is
               picked on Mixpeek's scores (its namespace kept for the next steps)
5. mvs         the winner's namespace exported as .mvs (wal commits and manifest)
6. parquet     each collection written as Parquet, then read back with SQL (DuckDB read_parquet) and with SQL over the
               namespace itself; row counts agree
7. signals     the other two thirds of the questions searched on Mixpeek, the right results clicked, every collection
               exported from Mixpeek as .mvs, import-signals turns them into examples
8. round2      explore again with those examples; held-out score not worse than round 1's

The held-out third (sha256 rule) is only scored, never shown to explore, Mixpeek or the signals. The Mixpeek namespace
is deleted at the end unless --keep.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MINIPEEK_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MINIPEEK_REGISTRY", "on")
# local models only: no LLM key reaches minipeek unless --llm (a Gemini call bills a shared project, meta 12-08)
if "--llm" not in __import__("sys").argv:
    for _v in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "MINIPEEK_LLM"):
        os.environ.pop(_v, None)

import argparse
import datetime as dt
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "matrix"))

BUILTIN = {"multilingual-e5-large-instruct", "all-minilm-l6-v2", "siglip-base-patch16-224", "bge-reranker-v2-m3"}
KIND = {"scifact": "text", "products": "image", "newsreel_stories": "video", "audio_topics": "audio",
        "doc_pages": "document", "synth_notes": "text"}


def held(q: str) -> bool:
    return int(hashlib.sha256(q.encode()).hexdigest(), 16) % 3 == 0


def goal_for(dataset: str) -> str:
    for s in yaml.safe_load((REPO / "matrix" / "scenarios.yaml").read_text())["scenarios"]:
        if s["dataset"] == dataset and s.get("goal"):
            return s["goal"]
    return dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--out")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--work")
    ap.add_argument("--cloud-signals", dest="local_signals", action="store_false",
                    help="record the signals on Mixpeek (the confirmed namespace) instead of minipeek")
    ap.add_argument("--skip-cloud-integrity", action="store_true")
    ap.add_argument("--llm", action="store_true", help="let minipeek call an LLM (off: local models only, 0 USD)")
    a = ap.parse_args()
    key = os.environ["MIXPEEK_API_KEY"]
    out = Path(a.out or REPO / "docs" / f"lifecycle-proof-{a.dataset}-{dt.date.today()}.json")

    import build as mb
    from minipeek import explore as ex
    from minipeek import push, signals, sql
    from minipeek.evaluate import _agg, score_query
    from minipeek.mvs_import import export as mvs_export
    from minipeek.service import Service
    from minipeek.store import Store

    def call(method, path, body=None, ns=None):
        return push._req(a.api, key, ns, method, path, body)

    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix=f"proof-{a.dataset}-"))
    t0 = time.time()
    truth = mb.build(a.dataset, work / "data")
    samples = work / "data" / "samples"
    goal = goal_for(a.dataset)
    k = 10
    crit = {"metric": "ndcg10", "k": k, "max_minutes": a.minutes}
    hold = [t for t in truth if held(t["query"])]
    pool = [t for t in truth if not held(t["query"])]
    svc = Service(Store(str(work / "home")))
    stages: dict[str, dict] = {}
    rec: dict = {"dataset": a.dataset, "data_type": KIND.get(a.dataset, "?"), "goal": goal, "api": a.api,
                 "questions": len(truth), "heldout_questions": len(hold), "signal_questions": len(pool),
                 "metric": "ndcg10", "k": k, "registry_env": os.environ.get("MINIPEEK_REGISTRY"),
                 "registry_catalog": os.environ.get("MINIPEEK_REGISTRY_CATALOG") or "discovery API", "stages": stages}

    def stage(name, ok, **ev):
        stages[name] = {"pass": bool(ok), **ev}
        print(f"[{name}] {'pass' if ok else 'FAIL'} {json.dumps(ev, default=str)[:400]}", flush=True)

    def score(ns_name: str, retr: str) -> float:
        ns = svc.ns(ns_name)
        rows = []
        for t in hold:
            got = [d.get("source") for d in svc.execute(ns, retr, {"inputs": {"query": t["query"]}})["documents"]]
            rows.append({**score_query(got, set(t["expect"]), k), "ms": 0.0})  # _agg reads a latency per row
        return round(_agg(rows)["ndcg10"], 4)

    target = None
    try:
        # 1-4: round 1 with the registry on and confirm-on
        from minipeek import experiments as exps

        done1 = sorted((r for r in exps.recent(work / "home") if str(r.get("id")).startswith("round1-")), key=lambda r: r["id"]) if a.work else []
        done1 = [d for d in done1 if d.get("status") == "done" and d.get("namespace")]
        if done1:  # --work: round 1 (and its confirm-on) already ran in this store; resume after it
            r1 = done1[-1]
            rec["round1_reused"] = r1.get("id")
        else:
            r1 = ex.explore(svc, goal, str(samples), None, name="round1", k=k, criteria=crit, max_rounds=a.rounds,
                            mixpeek_api=a.api)
        reg = r1.get("registry") or {}
        stage("registry", reg.get("source") == "registry" and reg.get("text_models"),
              source=reg.get("source"), query=reg.get("query"), listing_models=reg.get("models"),
              candidates=reg.get("candidates"), text_models=reg.get("text_models"), added=reg.get("added"))
        added = set(reg.get("added") or [])
        tried = [{"id": v["id"], "round": v.get("round"), "tuning": (v.get("score") or {}).get("ndcg10"),
                  "text_model": (v.get("config") or {}).get("text_model"), "error": v.get("error")}
                 for v in r1["variants"] if (v.get("config") or {}).get("text_model") in added]
        stage("outside", any(not t["error"] for t in tried), models=sorted(added - BUILTIN), variants=tried)
        stage("winner", r1.get("status") == "done" and r1.get("winner"), winner=r1.get("winner"),
              tree=r1.get("tree_text"), stop=r1.get("stopped") or r1.get("stop_reason"),
              heldout_local=score(r1["namespace"], r1["retriever"]))
        rec["round1"] = {"winner": r1["winner"], "heldout": stages["winner"]["heldout_local"],
                         "registry_picked": reg.get("picked")}
        mx = r1.get("mixpeek") or {}
        target = mx.get("kept_namespace")
        stage("confirm", bool(target) and not mx.get("error"), note=mx.get("note"), picked=mx.get("picked"),
              finalists={lbl: {kk: v.get(kk) for kk in ("id", "score", "same_top_k_as_local", "same_order_as_local", "error")}
                         for lbl, v in (mx.get("finalists") or {}).items()}, error=mx.get("error"), namespace=target)

        # 5-6: .mvs, Parquet, SQL
        ns = svc.ns(r1["namespace"])
        for sub in ("mvs", "signals-local", "parquet"):  # .mvs objects are write-once: a resumed run starts these afresh
            shutil.rmtree(work / sub, ignore_errors=True)
        d = mvs_export(ns, svc.export_manifest(ns, seed=False), str(work / "mvs"))
        wal = sorted((Path(d) / "wal").iterdir())
        stage("mvs", len(wal) > 0, dir=str(d), commits=len(wal), bytes=sum(f.stat().st_size for f in wal),
              manifest_extractors=[x.get("name") for x in (yaml.safe_load(svc.export_manifest(ns, seed=False)).get("extractors") or [])])
        pq = sql.to_parquet(ns, work / "parquet")
        import duckdb

        con = duckdb.connect()
        back = {t: con.sql(f"SELECT count(*) FROM read_parquet('{work / 'parquet' / (t + '.parquet')}')").fetchone()[0] for t in pq}
        over_ns = {c["collection_name"]: sql.query(ns, f'SELECT count(*) FROM "{c["collection_name"]}"').fetchone()[0]
                   for c in ns.list("collections")}
        sample = con.sql(f"SELECT document_id, source FROM read_parquet('{work / 'parquet' / (next(iter(over_ns)) + '.parquet')}') "
                         "WHERE source IS NOT NULL LIMIT 2").fetchall() if over_ns else []
        stage("parquet", pq == back and all(over_ns[c] == pq[c] for c in over_ns), parquet_rows=pq, read_back=back,
              sql_over_namespace=over_ns, sample=[list(map(str, r)) for r in sample])

        def _cloud_signals():
            rid = call("GET", "/v1/retrievers/search", ns=target).get("retriever_id")
            clicks = 0
            for t in pool:
                res = call("POST", "/v1/retrievers/search/execute", {"inputs": {"query": t["query"]}}, ns=target)
                exe = res.get("execution_id") or (res.get("execution_metadata") or {}).get("execution_id")
                docs = res.get("documents") or res.get("results") or []
                for pos, doc in enumerate(docs[:k]):
                    if doc.get("source") in set(t["expect"]):
                        call("POST", "/v1/retrievers/interactions",
                             {"feature_id": doc["document_id"], "interaction_type": ["click"], "position": pos,
                              "execution_id": exe, "retriever_id": rid, "query_snapshot": {"query": t["query"]},
                              "document_score": doc.get("score"), "result_set_size": len(docs)}, ns=target)
                        clicks += 1
            exp = work / "signals"
            shutil.rmtree(exp, ignore_errors=True)
            exp.mkdir()
            deadline, names = time.time() + 900, {}
            while True:
                names = {c["collection_name"]: c["collection_id"]
                         for c in call("POST", "/v1/collections/list", {"limit": 100}, ns=target).get("results") or []}
                if "mxp_retriever_interactions" in names:
                    n = call("POST", "/v1/retrievers/interactions/list", {"limit": 1000}, ns=target)
                    if len(n.get("results") or n.get("interactions") or []) >= clicks or time.time() > deadline:
                        break
                elif time.time() > deadline:
                    break
                time.sleep(20)
            exported = {}
            for name, cid in names.items():
                if name.startswith("mxp_") and name not in signals.SIGNALS:
                    continue
                try:
                    e = call("POST", f"/v1/collections/{cid}/export", {"format": "mvs", "include_vectors": False}, ns=target)
                except push.PushError as err:
                    if "No documents found" in str(err):
                        exported[name] = 0
                        continue
                    raise
                exported[name] = e.get("document_count")
                if e.get("download_url"):
                    with urllib.request.urlopen(e["download_url"], timeout=300) as f:
                        tarfile.open(fileobj=io.BytesIO(f.read())).extractall(exp, filter="data")
            examples, rep = signals.from_mvs(str(exp))
            leaked = [x for x in examples if held(x.get("query") or x.get("q") or "")]
            stage("signals", len(examples) > 0 and not leaked, searches=len(pool), clicks=clicks, exported=exported,
                  examples=len(examples), from_heldout=len(leaked), report={kk: v for kk, v in rep.items() if kk != "source"})

            return examples

        # integrity (12-08): the digests survive the local .mvs and Parquet round trips, and a push to Mixpeek
        # Cloud read back as Cloud's own .mvs export
        from minipeek import integrity

        want = integrity.of_namespace(ns)
        integrity.write(work / "mvs" / "integrity.json", want)
        rl = {"mvs": integrity.verify(want, integrity.manifest(integrity.read_mvs(d))),
              "parquet": integrity.verify(want, integrity.manifest(integrity.read_parquet(work / "parquet")))}
        stage("integrity_local", all(v["ok"] for v in rl.values()), digest=want["digest"][:16],
              **{k: {kk: v[kk] for kk in ("ok", "documents", "difference_count")} for k, v in rl.items()})
        if not a.skip_cloud_integrity:
            t2 = f"proof-int-{int(time.time())}"
            try:
                push.push_manifest(svc, r1["namespace"], a.api, key, target=t2, seed=False, carry=True)
                push.push_documents(svc, r1["namespace"], a.api, key, target=t2)
                cdir = work / "cloud-export"
                shutil.rmtree(cdir, ignore_errors=True)
                cdir.mkdir()
                time.sleep(15)
                cols = {c["collection_name"]: c["collection_id"]
                        for c in call("POST", "/v1/collections/list", {"limit": 100}, ns=t2).get("results") or []}
                for name in want["collections"]:
                    if name not in cols:
                        continue
                    e = call("POST", f"/v1/collections/{cols[name]}/export", {"format": "mvs", "include_vectors": True}, ns=t2)
                    if e.get("download_url"):
                        with urllib.request.urlopen(e["download_url"], timeout=600) as f:
                            tarfile.open(fileobj=io.BytesIO(f.read())).extractall(cdir / name, filter="data")
                got = {}
                for name in want["collections"]:
                    rows = [r for rs in integrity.read_mvs(cdir / name).values() for r in rs] if (cdir / name).exists() else []
                    got[name] = rows
                rc = integrity.verify(want, integrity.manifest(got))
                stage("integrity_cloud", rc["ok"], namespace=t2, documents=rc["documents"],
                      difference_count=rc["difference_count"], first=rc["differences"][:5])
            except push.PushError as e:
                # push refuses vectors Mixpeek cannot take (a stand-in for a hosted model, Vertex multimodal for video)
                # before writing anything: the stage is blocked by that divergence, and the local stages still run
                stage("integrity_cloud", False, blocked_by="push refused the documents: " + str(e)[:400])
            finally:
                try:
                    call("DELETE", f"/v1/namespaces/{t2}")
                except Exception:  # noqa: BLE001
                    pass
        # 7 (local, the default since 12-08): a simulated user on minipeek's own namespace; its signals exported as .mvs
        if a.local_signals:
            from minipeek import simulate

            use = simulate.run(svc, ns, r1["retriever"], [{"query": t["query"], "expect": t["expect"]} for t in pool], k=k)
            d2 = mvs_export(ns, svc.export_manifest(ns, seed=False), str(work / "signals-local"))
            examples, rep = signals.from_mvs(str(d2))
            leaked = [x for x in examples if held(x.get("query") or x.get("q") or "")]
            stage("signals", len(examples) > 0 and not leaked, where="minipeek (local)", **use, examples=len(examples),
                  from_heldout=len(leaked), report={kk: v for kk, v in rep.items() if kk != "source"})
        else:
            examples = None
        # 7 (cloud): use on Mixpeek, export its signals as .mvs, import them
        if examples is None and not target:
            raise RuntimeError("no Mixpeek namespace kept by confirm-on")
        if examples is None:
            examples = _cloud_signals()
        # 8: round 2 on the signals
        win1 = next((v.get("config") for v in r1["variants"] if v["id"] == r1["winner"] and v.get("config")), None)
        r2 = ex.explore(svc, goal, str(samples), examples, name="round2", k=k,
                        criteria={**crit, **({"start": win1} if win1 else {})}, max_rounds=a.rounds)
        h2 = score(r2["namespace"], r2["retriever"])
        rec["round2"] = {"winner": r2["winner"], "heldout": h2}
        stage("round2", h2 >= rec["round1"]["heldout"] - 1e-9, round1=rec["round1"]["heldout"], round2=h2,
              winner=r2["winner"])
    except Exception as e:  # noqa: BLE001 - the record says where it stopped
        rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        print("error", rec["error"], flush=True)
    finally:
        if target and not a.keep:
            try:
                call("DELETE", f"/v1/namespaces/{target}")
                rec["namespace_deleted"] = True
            except Exception as e:  # noqa: BLE001
                rec["namespace_deleted"] = f"failed: {e}"
        rec["seconds"] = round(time.time() - t0, 1)
        rec["passed"] = [s for s, v in stages.items() if v["pass"]]
        rec["failed"] = [s for s in ("registry", "outside", "winner", "confirm", "mvs", "parquet", "integrity_local",
                                     "integrity_cloud", "signals", "round2")
                         if not stages.get(s, {}).get("pass")]
        out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        print("wrote", out, "passed", rec["passed"], "failed", rec["failed"])
    return 0 if not rec["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
