"""Pick between the climb's last finalists on Mixpeek's own scores (minipeek's confirm-on rule), tuning third only.

    MIXPEEK_API_KEY=... python3 registry/marketplace/finalists.py [--apply]

The local climb ranks by minipeek's BM25; Mixpeek's (tantivy's, with its length norms stored at reduced precision)
orders near-ties differently, and two fused arms magnify that. So the final pick is made where the retriever will run:
each finalist (the winner, and the best of the round before it) is created on Mixpeek as its own retriever, scored on
the tuning questions, and the better one becomes registry/marketplace/manifest.yaml (with --apply). The held-out third
is read only for the record, after the pick.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import publish  # noqa: E402
from minipeek import explore_zero as Z  # noqa: E402


def cfg_of(c: dict) -> dict:
    return {**c, "arms": tuple(tuple(a) for a in c["arms"]), "filters": tuple(c["filters"]), "fixed": tuple(c.get("fixed") or ())}


def main(argv=None) -> int:
    publish.LOOP = os.environ.setdefault("MIXPEEK_LOOP", "minipeek-registry-finalists")
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="mixpeek-operations")
    ap.add_argument("--api", default="https://api.mixpeek.com")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    key = os.environ["MIXPEEK_API_KEY"]
    it = json.loads((HERE / "iterations.json").read_text())
    rows = [json.loads(l) for l in (HERE / "cards.jsonl").read_text().splitlines() if l.strip()]
    idf, roles = it["id_field"], it["roles"]
    filt = {k: tuple(v) for k, v in it["filters"].items()}
    winner = cfg_of(it["winner_cfg"])
    steps = [s for s in it["rounds"] if s.get("chosen")]
    # the winner and its strongest neighbors that tie it locally (within 0.02 hit@3 on tuning): a near-tie is what
    # Mixpeek's BM25 can reorder. The response shape and cutoff are the winner's, since they do not change the ranking
    # this compares
    last = max(v["round"] for v in it["variants"])
    near = sorted((v for v in it["variants"] if v["round"] == last and "tune" in v and v.get("cfg")
                   and v["tune"]["hit3"] >= it["winner_tune"]["hit3"] - 0.02),
                  key=lambda v: (-v["tune"]["hit3"], -v["tune"]["f2_5"]))
    finalists = {"winner": winner}
    for i in range(len(winner["arms"])) if len(winner["arms"]) > 1 else []:  # each arm removed: the fusion is what drifts
        finalists[f"without_{winner['arms'][i][0]}"] = {**winner, "arms": winner["arms"][:i] + winner["arms"][i + 1:]}
    for v in near:
        c = cfg_of(v["cfg"])
        if c.get("child") != winner.get("child"):
            continue  # another layout: its collections are not on Mixpeek
        c.update(shape=winner["shape"], k=winner["k"])
        if Z.key(c) not in {Z.key(x) for x in finalists.values()}:
            finalists[f"n{len(finalists)}"] = c
        if len(finalists) >= 5:
            break
    # every input the live listing promises keeps its filter, whatever the climb chose: a filter that scored the same
    # on tuning without it would otherwise be dropped, and a caller's commercial_only would be ignored
    promised = sorted(k for k in json.loads((HERE / "listing.json").read_text())["inputs"] if k in filt)
    for c in finalists.values():
        c["filters"] = tuple(sorted(set(c["filters"]) | set(promised)))
    qs = json.loads((HERE.parent / "evals.json").read_text())["questions"]
    apart = set(it.get("sets_apart") or [])
    out = {}
    for name, cfg in finalists.items():
        m = publish.renamed(yaml.safe_dump(Z.manifest("x", cfg, rows, idf, roles, filt, it["goal"], seed=False)), a.namespace, "")
        r = m["retrievers"][0]
        rname = f"{publish.NAMES['search']}_{name}"
        body = {"retriever_name": rname, "description": r["description"], "collection_identifiers": r["collections"],
                "input_schema": r["input_schema"],
                # the REST shape: stage_id, parameters and run_if go under config (the manifest writes them flat)
                "stages": [{"stage_name": st["stage_name"], "stage_type": st["stage_type"],
                            "config": {k: v for k, v in st.items() if k not in ("stage_name", "stage_type")}}
                           for st in r["stages"]]}
        try:
            publish.call(a.api, key, "DELETE", f"/v1/retrievers/{rname}", ns=a.namespace)
        except Exception:  # noqa: BLE001 - not there yet
            pass
        publish.call(a.api, key, "POST", "/v1/retrievers", body, a.namespace)
        per = {"tune": [], "heldout": []}
        sets = {f"{w}_{h}": [] for w in ("main", "apart") for h in ("tune", "heldout")}
        for x in qs:
            inp = {"query": x["q"], **{k: v for k, v in (x.get("inputs") or {}).items() if k in r["input_schema"]}}
            d, _, _ = publish.call(a.api, key, "POST", f"/v1/retrievers/{rname}/execute", {"inputs": inp}, a.namespace)
            docs = d.get("documents") or []
            sc = Z.score_one([doc.get("key") for doc in docs], set(x["expect"]), len(json.dumps(docs)))
            h = "heldout" if Z.heldout(x["q"]) else "tune"
            per[h].append(sc)
            sets[f"{'apart' if x.get('family') in apart else 'main'}_{h}"].append(sc)
        out[name] = {"config": Z.key(cfg), "mixpeek_tune": Z.agg(per["tune"]), "mixpeek_heldout": Z.agg(per["heldout"]),
                     **({"mixpeek_sets": {k: Z.agg(v) for k, v in sets.items()}} if apart else {})}
        publish.call(a.api, key, "DELETE", f"/v1/retrievers/{rname}", ns=a.namespace)
        print(name, out[name]["config"], {k: out[name]["mixpeek_tune"][k] for k in ("hit3", "f2_5", "mrr")})
    if apart:  # the climb's rule: another finalist replaces the winner only by gaining on one set's tuning questions
        # without losing hit@3 on the other (a pooled mean let 2 real-use misses ride on 3 synthetic hits, 12-08)
        def beats(n: str, b: str) -> bool:
            s, t = out[n]["mixpeek_sets"], out[b]["mixpeek_sets"]
            return any(Z.better(s[f"{x}_tune"], t[f"{x}_tune"], 0.005) and s[f"{y}_tune"]["hit3"] >= t[f"{y}_tune"]["hit3"] - 1e-9
                       and not Z.better(t[f"{y}_tune"], s[f"{y}_tune"], 0.005) for x, y in (("main", "apart"), ("apart", "main")))
        pick = "winner"
        for n in out:
            if n != pick and beats(n, pick):
                pick = n
        rule = "pick on Mixpeek's tuning scores, each set on its own (as the climb); held-out read after"
    else:
        pick = max(out, key=lambda n: (out[n]["mixpeek_tune"]["hit3"], out[n]["mixpeek_tune"]["f2_5"], out[n]["mixpeek_tune"]["mrr"]))
        rule = "pick on Mixpeek's tuning scores (hit@3, then F2@5, then MRR); held-out read after"
    it["confirm_finalists"] = {"rule": rule,
                               "finalists": out, "picked": pick}
    print("picked", pick, out[pick]["config"])
    if a.apply and (pick != "winner" or Z.key(finalists[pick]) != it["winner"]):  # another finalist, or a promised filter
        cfg = finalists[pick]
        it.update(winner=Z.key(cfg), winner_cfg=Z._jsonable(cfg), picked_on_mixpeek=True)
        (HERE / "manifest.yaml").write_text(yaml.safe_dump(Z.manifest("model-registry", cfg, rows, idf, roles, filt, it["goal"]),
                                                           sort_keys=False, allow_unicode=True))
    (HERE / "iterations.json").write_text(json.dumps(it, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
