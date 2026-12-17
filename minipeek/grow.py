"""Grow a decomposition from a goal: explore the model registry until the result meets the goal or stops improving.

    minipeek grow GOAL.yaml FOLDER [--namespace NS] [-o manifest.yaml] [--max-depth 3] [--tries 6]

Nothing names a level. The goal says what is wanted, each want with its key (the truth to score it against), and
optionally the questions a search must answer:

    llm: gemini-3-5-flash-lite            # a registry record, used only where no registry function can make a want
    truth: {file: truth.yaml, objects: videos, match: asset_id}
    wants:
      shots:   {truth: shots, score: cuts, tolerance_s: 0.5, words: shot boundaries}
      people:  {truth: people_windows, score: presence, words: faces of people}
      roles:   {truth: caption_roles, score: label, field: role, list: [Title, Callout], words: caption role}
    search: {queries: queries.yaml, match: ad_code, metric: ndcg10}

The loop:
  1. Every function the registry offers (records with a function block, found and ranked through its retriever by
     each want's words), and an LLM question for a want no registry function can write.
  2. Every chain of them the registry's contracts allow, to any depth: a level's pieces are the next function's input.
  3. For each want, the chains whose last level can hold it, best ranked first: each runs on the samples (results
     are cached, so a shared step runs once) and is scored against the want's key. The best is kept; the rest dropped.
  4. With a search goal, indexes from the registry are added to the kept levels one at a time, each kept only if the
     search scores better with it (every hit rolled up to the object it came from).
  5. The manifest of the kept tree is written. A want nothing in the registry can reach is reported as a gap, naming
     what is missing. Every try is logged (what, score, kept or dropped) in <namespace>.grow.jsonl.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import yaml

from . import cards, registry
from . import measure as ms
from .resolve import Fn, Planner, ask_function, index_plan, llm_functions, to_manifest

SCORERS = ("cuts", "presence", "label", "number", "count")


def _fns_from_registry(goal: dict) -> tuple[list[Fn], dict]:
    """Every registry function as a candidate (its level named by its record), with its rank per want's words."""
    recs = cards.functions()
    rank: dict[str, dict[str, int]] = {}
    for name, w in (goal.get("wants") or {}).items():
        found = cards.discover(words=w.get("words", name))
        rank[name] = {r["id"]: i for i, r in enumerate(found)}
    fns = []
    for rec in recs:
        c = rec["function"]["contract"]
        writes = dict(c["writes"])
        if c["pieces"] and any("video" in r.split("|") for r in c["reads"]):
            writes = {"video": "video", **writes}
        lvl = rec["id"].replace("-", "_")
        fns.append(Fn(rec["id"], "makes" if c["pieces"] else "adds", list(c["reads"]), writes,
                      lvl if c["pieces"] else None, lvl, card=rec["id"]))
    return fns, rank


def _asks(goal: dict, fns: list[Fn]) -> list[Fn]:
    """An LLM question for each want that names a list of values and that no registry function writes the field of."""
    out = []
    llm = goal.get("llm")
    if llm:
        rec = next((r for r in registry.catalog() if r.get("id") == llm), None)
        llm = ((rec or {}).get("identity") or {}).get("api_name") or llm
    for name, w in (goal.get("wants") or {}).items():
        field = w.get("field")
        if not w.get("list") or not w.get("question") or any(field in f.writes for f in fns if field):
            continue
        ask = {"question": w["question"], "field": field or "label", "list": w["list"]}
        if w.get("score") in ("label", "number", "count"):  # a value on pieces that hold text: adds it
            ask.update({"reads": w.get("reads", "text"), "pieces": False})
        out += llm_functions({"llm_functions": [ask_function(name, ask, llm)]})
    return out


def _fits(c, w: dict) -> bool:
    if c.fn is None:
        return False
    kind = w.get("score", "cuts")
    if kind in ("cuts", "presence"):
        holds = c.fn.kind == "makes" and "span" in c.keys
        return holds and (not w.get("field") or w["field"] in c.keys)
    return w.get("field") in c.keys


def _score(svc, ns: str, coll: str, w: dict, gold: dict, match: str) -> dict:
    got = ms.rows_by(svc, ns, coll, match)
    kind = w.get("score", "cuts")
    if kind == "cuts":
        c = ms.cut_f1({k: [(d["start_time"], d["end_time"]) for d in got.get(k, [])] for k in gold}, gold,
                      float(w.get("tolerance_s", 1.0)))
        return {"quality": c.pop("f1"), **c}
    if kind == "presence":
        return ms.score_presence(got, gold, w.get("field"), w.get("value"))
    if kind == "label":
        return ms.score_label(got, gold, w["field"], w.get("map"))
    return ms.score_number(got, gold, w["field"], float(w.get("tolerance", 0.05)), count=kind == "count")


def _gold(keys: dict, w: dict) -> dict:
    t = w.get("truth")
    if w.get("score", "cuts") == "cuts":
        return {k: ms._spans(e.get(t)) for k, e in keys["entries"].items() if e.get(t)}
    return {k: e[t] for k, e in keys["entries"].items() if e.get(t) not in (None, [], {})}


def _params(fn: Fn, w: dict) -> dict:
    """A want's params go to a candidate whose record takes them (a detector's labels)."""
    if not fn.card or not w.get("params"):
        return {}
    rec = cards.record(fn.card)
    takes = set((rec["function"].get("params") or {}))
    return {k: v for k, v in w["params"].items() if k in takes or k == "labels" and "labels" in rec["function"]["source"]}


def grow(goal_path: str, folder: str, namespace: str = "grown", out: str | None = None, max_depth: int = 3,
         tries: int = 6, log=print) -> dict:
    from .service import Service

    goal = yaml.safe_load(open(goal_path)) or {}
    base = Path(goal_path).parent
    wants = goal.get("wants") or {}
    keys = ms.load_keys(goal["truth"], base=base)
    match = keys["match"]
    videos = ms.videos_from_folder(folder)
    sample = [v for v in videos if v.get(match) in keys["entries"]] or videos
    trail = (Path(out).parent if out else Path(".")) / f"{namespace}.grow.jsonl"
    trail.write_text("")

    def note(**r):
        with trail.open("a") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **r}, default=str) + "\n")

    fns, rank = _fns_from_registry(goal)
    fns += _asks(goal, fns)
    log(f"{len(videos)} videos; the registry offers {sum(1 for f in fns if f.card)} functions; "
        f"{sum(1 for f in fns if not f.card)} LLM questions for wants no function writes")
    P = Planner(fns, max_depth=max_depth)
    P.expand()
    states = [c for c in P.best.values() if c.fn is not None]
    log(f"{len(states)} levels and keyed states reachable, to depth {max_depth}")
    svc = Service()
    kept, gaps = {}, []
    for name, w in wants.items():
        if w.get("score", "cuts") not in SCORERS:
            raise ValueError(f"want {name}: score must be one of {SCORERS}")
        gold = _gold(keys, w)
        cands = [c for c in states if _fits(c, w)]
        if not cands:
            missing = w.get("field") or "pieces with spans"
            gaps.append({"want": name, "missing": f"no registry function makes {missing} from what is reachable"})
            log(f"gap {name}: no registry function makes {missing}")
            note(want=name, gap=gaps[-1]["missing"])
            continue
        r = rank.get(name, {})
        cands.sort(key=lambda c: (r.get(c.fn.card or "", 10 ** 6) if c.fn.card else -1, len(P.chain(c)), P.cost(c)))
        best = None
        for c in cands[:tries]:
            steps = P.chain(c)
            for s in steps:
                s.fn.params = {**s.fn.params, **_params(s.fn, w)}
            for k, s in enumerate(steps):
                s.name = "_".join(s.level[1:]) if s.fn.kind == "makes" else "_".join(s.level[1:] or ("videos",)) + f"_{s.fn.extractor if s.fn.card else s.fn.name}"
            ns = re.sub(r"[^a-z0-9-]+", "-", f"grow-{namespace}-{name}-{steps[-1].name}".lower())[:90]
            path = " > ".join(x.fn.card or x.fn.name for x in steps)
            try:
                secs, usd = ms.run_chain(svc, to_manifest(steps, [], ns), sample, ns)
                res = _score(svc, ns, steps[-1].name, w, gold, match)
            except Exception as e:  # a candidate that fails is logged and dropped, never fatal
                log(f"  {name}: {path}: failed: {type(e).__name__}: {str(e)[:160]}")
                note(want=name, chain=path, failed=str(e)[:300])
                continue
            better = best is None or res["quality"] > best["score"]["quality"]
            log(f"  {name}: {path}: {w.get('score', 'cuts')} {res['quality']}" + ("  kept" if better else "  dropped"))
            note(want=name, chain=path, score=res, seconds=round(secs, 1), kept=better)
            if better:
                best = {"state": c, "steps": steps, "score": res, "chain": path}
        if best:
            kept[name] = best
            log(f"{name}: {best['chain']} ({best['score']['quality']})")
    steps = []
    for b in kept.values():
        for s in b["steps"]:
            if s not in steps:
                steps.append(s)
    steps.sort(key=lambda c: (len(c.level), len(P.chain(c))))
    m = to_manifest(steps, [], namespace)
    search = None
    if goal.get("search"):
        search = _grow_search(svc, goal, base, steps, namespace, m, folder, keys, note, log)
    path_out = Path(out or f"{namespace}.manifest.yaml")
    path_out.write_text(yaml.safe_dump(m, sort_keys=False, width=120))
    log(f"manifest: {path_out}  log: {trail}")
    return {"manifest": str(path_out), "kept": {k: {"chain": v["chain"], "score": v["score"]} for k, v in kept.items()},
            "gaps": gaps, "search": search, "trail": str(trail)}


def _ndcg(ranked: list, rel: set, k: int = 10) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, a in enumerate(ranked[:k]) if a in rel)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def _grow_search(svc, goal, base, steps, namespace, m, folder, keys, note, log) -> dict:
    """Indexes from the registry on the kept levels, added one at a time while the search scores better."""
    from . import manifest as mf
    from .cli import _seeded

    s = goal["search"]
    qfile = base / s["queries"]
    queries = (yaml.safe_load(open(qfile)) or {}).get("queries") or []
    ids = {e.get(s.get("match", "asset_id")): k for k, e in keys["entries"].items()}
    ids.update({k: k for k in keys["entries"]})
    recs = [r for r in registry.catalog() if not r.get("function") and (r.get("mixpeek_wiring") or {}).get("feature_uris")]
    models = [r["id"] for r in recs if r["id"] in set(s.get("models") or [r["id"] for r in recs])]
    ns_name = f"{namespace}"
    mf.apply(svc, _seeded(yaml.safe_dump(m), folder), params={"namespace": ns_name})
    ns = svc.ns(ns_name)
    tried, rankings = [], {}

    def kind_of(q):
        f = str(q.get("input") or "")
        return "image" if f.endswith((".jpg", ".png", ".jpeg")) else "audio" if f.endswith((".wav", ".mp3", ".m4a")) else "text"

    def value_of(q):
        return str(qfile.parent / q["input"]) if q.get("input") else q["text"]

    def score(chosen):
        tot = 0.0
        for q in queries:
            fused = {}
            for ix in chosen:
                for i, a in enumerate((rankings.get(ix) or {}).get(q["id"]) or []):
                    fused[a] = fused.get(a, 0.0) + 1.0 / (60 + i)
            ranked = sorted(fused, key=lambda a: -fused[a])
            tot += _ndcg(ranked, {ids.get(x, x) for x in q.get("relevant") or []})
        return tot / max(len(queries), 1)

    for c in steps:
        if c.fn.kind != "makes":
            continue
        for mid in models:
            spec = {"levels": {c.level[-1]: {"index": [mid]}}}
            try:
                colls, retrs = index_plan(spec, [c], ns_name)
            except ValueError:
                continue
            if not colls:
                continue
            m2 = {**m, "collections": m["collections"] + colls, "retrievers": retrs}
            mf.apply(svc, yaml.safe_dump(m2), params={"namespace": ns_name})
            for r in retrs:
                if r["name"].startswith("tree__"):
                    continue
                k = r["name"].rsplit("__", 1)[1]
                per = {}
                for q in queries:
                    if kind_of(q) != k:
                        continue
                    o = svc.execute(ns, r["name"], {"inputs": {"query": value_of(q)}, "settings": {"limit": 200, "rollup": "root"}})
                    per[q["id"]] = [ids.get(d.get("asset_id"), d.get("asset_id")) for d in o.get("documents") or []]
                rankings[r["name"]] = per
                tried.append(r["name"])
    chosen, best = [], 0.0
    for ix in sorted(tried, key=lambda x: -score([x])):
        sc = score(chosen + [ix])
        kept = sc > best
        note(search_index=ix, ndcg10=round(sc, 4), kept=kept)
        log(f"  search: + {ix}: NDCG@10 {sc:.3f}" + ("  kept" if kept else "  dropped"))
        if kept:
            chosen, best = chosen + [ix], sc
    keep_colls = {r.rsplit("__", 1)[0] for r in chosen}
    spec_levels = {}
    for c in steps:
        for mid in models:
            if f"{c.name}__{mid.replace('-', '_')}" in keep_colls:
                spec_levels.setdefault(c.level[-1], {"index": []})["index"].append(mid)
    colls, retrs = index_plan({"levels": spec_levels}, steps, namespace) if spec_levels else ([], [])
    m["collections"] += colls
    m["retrievers"] = (m.get("retrievers") or []) + retrs
    log(f"search: {len(chosen)} indexes kept, NDCG@10 {best:.3f}")
    return {"indexes": chosen, "ndcg10": round(best, 4)}
