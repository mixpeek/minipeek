"""Push the climbed zero-model registry retriever to Mixpeek with minipeek push, then confirm it there.

    MIXPEEK_API_KEY=... python3 registry/marketplace/publish.py [--namespace mixpeek-operations] [--dry-run]

1. The winner (registry/marketplace/manifest.yaml) is renamed for the namespace it joins: bucket and collection
   model_registry_cards (and model_registry_evidence when the winner searches evidence apart), retriever
   model_registry_search. The namespace keeps its own description.
2. It is applied to a fresh local minipeek store and pushed from there with minipeek.push.push_manifest (mode upsert),
   which exports what minipeek built and applies it with POST /v1/manifest/apply.
3. Once Mixpeek has a document per card, every question in registry/evals.json runs on both, with the same inputs, and
   registry/marketplace/confirm.json records how often Mixpeek returns the same top result, the same top three and the
   same order, Mixpeek's own scores on each third, its latency, and models_used() of the manifest Mixpeek was given.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

NAMES = {"rows": "model_registry_cards", "items": "model_registry_evidence", "rows_c": "model_registry_cards",
         "items_c": "model_registry_evidence", "search": "model_registry_search"}
DESCRIBE = ("For an agent's turn: the Mixpeek models and retriever stages that fit a goal, as short records (key, kind, "
            "name, availability, category, one-line summary, licence, size, CPU). Inputs: query (words), and optionally "
            "kind ('model' or 'stage') and max_size_mb. BM25 over each card with no model anywhere, so a call costs no "
            "inference.")


def renamed(text: str, ns: str, ns_description: str) -> dict:
    m = yaml.safe_load(text)
    m["metadata"] = {"name": NAMES["search"], "description": DESCRIBE[:200]}
    for n in m["namespaces"]:
        n["name"], n["description"] = ns, ns_description
    for b in m["buckets"]:
        b["name"], b["namespace"] = NAMES.get(b["name"], b["name"]), ns
    for c in m["collections"]:
        c["name"], c["namespace"] = NAMES.get(c["name"], c["name"]), ns
        c["source"]["bucket"] = NAMES.get(c["source"].get("bucket"), c["source"].get("bucket"))
    for r in m["retrievers"]:
        r["name"], r["namespace"], r["description"] = NAMES.get(r["name"], r["name"]), ns, DESCRIBE
        r["collections"] = [NAMES.get(c, c) for c in r["collections"]]
        for st in r["stages"]:
            for s in (st.get("parameters") or {}).get("searches") or []:
                s["collection_identifiers"] = [NAMES.get(c, c) for c in s.get("collection_identifiers") or []]
    for s in m.get("seed") or []:
        s["bucket"], s["namespace"] = NAMES.get(s["bucket"], s["bucket"]), ns
    return m


# names the loop on every request, so Mixpeek's usage reads (GS-13 row 1) can attribute it (meta, 12-07)
LOOP = os.environ.get("MIXPEEK_LOOP", "minipeek-registry")


def call(api: str, key: str, method: str, path: str, body=None, ns: str | None = None):
    h = {**({"Authorization": f"Bearer {key}"} if key else {}), "Content-Type": "application/json", "X-Mixpeek-Caller": LOOP}
    if ns:
        h["X-Namespace"] = ns
    r = urllib.request.Request(api + path, method=method, headers=h, data=json.dumps(body).encode() if body is not None else None)
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=120) as f:
            raw = f.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> {e.code}: {e.read().decode(errors='replace')[:800]}") from None
    return json.loads(raw or b"null"), (time.time() - t) * 1000, len(raw)


def wait_indexed(api, key, ns, coll, want, limit_s=1800):
    """Wait for the bucket's seed batches to finish, then count the collection's documents (the list gives no total)."""
    t0, n = time.time(), 0
    while time.time() - t0 < limit_s:
        b, _, _ = call(api, key, "POST", f"/v1/buckets/{coll}/batches/list", {"limit": 20}, ns)
        if all((x.get("status") or "").upper() in ("COMPLETED", "FAILED", "CANCELLED") for x in b.get("results") or []):
            d, _, _ = call(api, key, "POST", f"/v1/collections/{coll}/documents/list", {"limit": 1000}, ns)
            n = len(d.get("results") or d.get("documents") or [])
            if n >= want:
                return n
        time.sleep(20)
    return n


def main(argv=None) -> int:
    global LOOP
    LOOP = os.environ.setdefault("MIXPEEK_LOOP", "minipeek-registry-confirm")
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="mixpeek-operations")
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-only", action="store_true")
    ap.add_argument("--no-seed", action="store_true", help="push the configuration only; the cards go by sync.py (an "
                                                            "upserted object is not re-extracted in this org)")
    a = ap.parse_args(argv)
    key = os.environ["MIXPEEK_API_KEY"]
    os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="registry-publish-"))
    from minipeek.explore_zero import heldout, models_used, score_one, agg, by_family
    from minipeek.push import push_manifest
    from minipeek.service import Service

    nsd, _, _ = call(a.api, key, "GET", f"/v1/namespaces/{a.namespace}")
    m = renamed((HERE / "manifest.yaml").read_text(), a.namespace, nsd.get("description") or "")
    svc = Service()
    r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    if not r.get("success"):
        print("local apply failed:", r.get("errors"))
        return 1
    ns = svc.ns(a.namespace)
    exported = yaml.safe_load(svc.export_manifest(ns, seed=True))
    used = models_used(exported)
    if used:
        print("refused: the manifest minipeek would push uses models:", used)
        return 1
    if not a.confirm_only:
        res = push_manifest(svc, a.namespace, a.api, key=key, dry_run=a.dry_run, mode="upsert", seed=not a.no_seed)
        print(json.dumps({k: res.get(k) for k in ("success", "created_count", "updated_count", "skipped_count", "errors")}))
        for x in res.get("resources") or []:
            print(" ", x.get("resource_type"), x.get("name"), x.get("status"), x.get("error") or "", x.get("drift") or "")
        if a.dry_run or not res.get("success"):
            return 0 if a.dry_run else 1
    rows = [json.loads(l) for l in (HERE / "cards.jsonl").read_text().splitlines() if l.strip()]
    n = wait_indexed(a.api, key, a.namespace, NAMES["rows_c"], len(rows))
    print(f"{n} of {len(rows)} cards indexed on Mixpeek")
    qs = json.loads((HERE.parent / "evals.json").read_text())["questions"]
    schema = set(exported["retrievers"][0]["input_schema"])
    per, cloud_rows, ms = [], [], []
    for i, x in enumerate(qs):
        inp = {"query": x["q"], **{k: v for k, v in (x.get("inputs") or {}).items() if k in schema}}
        loc = [d.get("key") for d in svc.execute(ns, NAMES["search"], {"inputs": inp})["documents"]]
        d, t, nbytes = call(a.api, key, "POST", f"/v1/retrievers/{NAMES['search']}/execute", {"inputs": inp}, a.namespace)
        docs = d.get("documents") or []
        cl = [doc.get("key") for doc in docs]
        ms.append(t)
        sc = score_one(cl, set(x["expect"]), len(json.dumps(docs)))
        cloud_rows.append({"id": f"q{i + 1:03d}", "family": x.get("family") or "-", "held": heldout(x["q"]), **sc})
        per.append({"q": x["q"], "local": loc, "mixpeek": cl, "same_top1": bool(loc[:1] == cl[:1]),
                    "same_top3": set(loc[:3]) == set(cl[:3]), "same_order": loc == cl, "response_bytes": nbytes})
    out = {"namespace": a.namespace, "namespace_id": nsd.get("namespace_id"), "retriever": NAMES["search"],
           "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n": len(per),
           "same_top1": round(sum(p["same_top1"] for p in per) / len(per), 4),
           "same_top3": round(sum(p["same_top3"] for p in per) / len(per), 4),
           "same_order": round(sum(p["same_order"] for p in per) / len(per), 4),
           "models_used": used, "p50_ms": round(statistics.median(ms)), "p95_ms": round(sorted(ms)[int(0.95 * len(ms)) - 1]),
           "mixpeek_tune": agg([r for r in cloud_rows if not r["held"]]),
           "mixpeek_heldout": agg([r for r in cloud_rows if r["held"]]),
           "mixpeek_families_heldout": by_family([r for r in cloud_rows if r["held"]]),
           # real use (use_evals.py): only a few are held out, so all of them too, read as in-sample
           "mixpeek_use_all": agg([r for r in cloud_rows if r["family"] == "use"]),
           "mixpeek_synthetic_heldout": agg([r for r in cloud_rows if r["held"] and r["family"] != "use"]),
           "differences": [p for p in per if not p["same_order"]]}
    (HERE / "confirm.json").write_text(json.dumps(out, indent=1) + "\n")
    # the log's winner is what was pushed: when the pick was made on Mixpeek's scores (finalists.py), its local scores
    # come from this run's local answers, and the climb's own winner stays on record beside it
    it_path = HERE / "iterations.json"
    it = json.loads(it_path.read_text())
    if it.get("picked_on_mixpeek"):
        loc = [{"held": heldout(x["q"]), "family": x.get("family") or "-",
                **score_one(p["local"], set(x["expect"]), 0)} for x, p in zip(qs, per)]
        if "climb_winner" not in it:
            it.update(climb_winner=it["winner"], climb_winner_tune=it["winner_tune"], climb_winner_heldout=it["winner_heldout"])
        it.update(winner_tune={**agg([r for r in loc if not r["held"]]), "tokens": None},
                  winner_heldout={**agg([r for r in loc if r["held"]]), "tokens": None},
                  winner_scored_from="confirm.json local answers (tokens: see mixpeek_* in confirm.json)")
        it_path.write_text(json.dumps(it, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("n", "same_top1", "same_top3", "same_order", "models_used", "p50_ms",
                                          "mixpeek_tune", "mixpeek_heldout")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
