"""Grow a decomposition from a goal: explore the model registry until the result meets the goal or stops improving.

    minipeek grow GOAL.yaml FOLDER [--namespace NS] [-o manifest.yaml] [--max-depth N] [--tries 6]

Nothing names a level. The goal says what is wanted, each want with its key (the truth to score it against), and
optionally the questions a search must answer:

    llm: gemini-3-5-flash-lite            # a registry record, used only where no registry function can make a want
    truth: {file: truth.yaml, objects: videos, match: asset_id}
    wants:
      shots:   {truth: shots, score: cuts, tolerance_s: 0.5, words: shot boundaries}
      faces:   {within: shots, truth: people_windows, score: presence, target: 0.8, words: faces of people}
      lines:   {holds: [text, span], words: spoken lines}        # no key: unmeasured, chosen by the wants within it
      speakers: {within: lines, truth: voices, score: count, field: speaker, words: who is speaking}
      roles:   {truth: caption_roles, score: label, field: role, list: [Title, Callout], words: caption role}
    search: {queries: queries.yaml, match: ad_code, metric: ndcg10}

within: <want> nests a want: its pieces must come from the level kept for that want (pieces below it for a want scored
on spans, the same pieces or below for a value), so a flat chain cannot meet it. Depth has no limit by default.

The loop:
  1. Every function the registry offers (records with a function block, found and ranked through its retriever by
     each want's words), and an LLM question for a want no registry function can write.
  2. For each want, from the file (or from the level kept for the want it is within), the chains the registry's
     contracts allow one level deeper at a time: a level's pieces are the next function's input.
  3. At each depth the chains whose last level can hold the want, simplest first (registry functions before an LLM,
     fewer steps, then the retriever's rank): each runs on the samples (results are cached, so a shared step runs
     once) and is scored against the want's key, in rounds of --tries. A want stops when it meets its target, when
     a round or a whole depth does not improve it, or when nothing deeper is reachable. The best is kept.
  4. A want with no key is unmeasured: each level that holds what it says is tried by how well the wants within it
     score, and the best kept.
  5. With a search goal, indexes from the registry are added to the kept levels one at a time, each kept only if the
     search scores better with it (every hit rolled up to the object it came from).
  6. The manifest of the kept tree is written. Each want is reported met or not, at what depth, by which chain, with
     its score; a want nothing in the registry can reach is a gap, naming what is missing. Every try is logged
     (what, depth, score, kept or dropped) in <namespace>.grow.jsonl.
"""
from __future__ import annotations

import dataclasses
import hashlib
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


def grow(goal_path: str, folder: str, namespace: str = "grown", out: str | None = None, max_depth: int | None = None,
         tries: int = 6, log=print, search: bool = True, max_tries: int | None = None) -> dict:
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
    for name, w in wants.items():
        if w.get("truth") and w.get("score", "cuts") not in SCORERS:
            raise ValueError(f"want {name}: score must be one of {SCORERS}")
        if w.get("within") and w["within"] not in wants:
            raise ValueError(f"want {name} is within {w['within']}, which the goal does not want")
    svc = Service()
    planners: dict = {}

    def planner(root, depth):
        """Every chain the registry's contracts allow from root (the file, or a kept level), depth levels below it."""
        k = (id(root), depth)
        if k not in planners:
            P = Planner(fns, max_depth=depth)
            if root is not None:
                P.root = root
            P.expand()
            planners[k] = P
        return planners[k]

    def below(c, root) -> list:
        """The steps of c's chain that come after root's (root's own chain is already decided)."""
        ch = planners_any.chain(c)
        return ch[len(planners_any.chain(root)):] if root is not None else ch

    from .resolve import Planner as _P
    planners_any = _P([])

    def fits(c, name, w, root) -> bool:
        if c.fn is None or c is root and w.get("score", "cuts") in ("cuts", "presence"):
            return False
        mine = {f"ask_{name}", f"{name}_clips"}
        if not all(s.fn.card or s.fn.name in mine for s in below(c, root)):
            return False  # an LLM question serves only the want it was asked for
        if needs(c, root, w):
            return False  # a function that needs a parameter the want does not give (a detector's labels)
        if not holds_child(c, root):
            return False  # pieces made inside a level that cannot hold them (faces inside a line of speech)
        cats = w.get("category")
        if cats and c.fn.kind == "makes":  # the pieces must come from a function that can hold what is wanted
            cats = [cats] if isinstance(cats, str) else list(cats)
            if not c.fn.card or (cards.record(c.fn.card).get("task") or {}).get("category") not in cats:
                return False
        if not w.get("truth"):  # no key: the level must hold what the want says it holds
            holds = list(w.get("holds") or [])
            return all(h in c.keys for h in holds) and (c.fn.kind == "makes" or "span" not in holds)
        return _fits(c, w)

    CONTAINERS = {"temporal_segmentation"}

    def holds_child(c, root) -> bool:
        """Every level a chain makes inside another must be one the parent can hold: the parent is a span of the video
        (a registry temporal segmentation, or an LLM's split such as beats or sections), or the child reads a key only
        that parent wrote (a caption read from a text span's box)."""
        steps = planners_any.chain(c)
        for i, x in enumerate(steps):
            if x.fn.kind != "makes":
                continue
            parent = next((y for y in reversed(steps[:i]) if y.fn.kind == "makes"), None)
            if parent is None:
                continue
            container = (parent.fn.card is None) or \
                (cards.record(parent.fn.card).get("task") or {}).get("category") in CONTAINERS
            own = {k for k in parent.fn.writes if k not in ("video", "image", "audio", "span", "text")}
            reads = {a for r in x.fn.reads for a in r.split("|")}
            if not container and not (own & reads):
                return False
        return True

    def needs(c, root, w) -> list:
        """Parameters a step's function requires that neither its record nor the want gives."""
        out = []
        for x in below(c, root):
            if not x.fn.card:
                continue
            fn = cards.record(x.fn.card)["function"]
            have = set(fn.get("params") or {}) | set(w.get("params") or {}) | set(x.fn.params or {})
            out += [k for k in re.findall(r"params\.(\w+) is required", fn["source"]) if k not in have]
        return out

    def order(cands, name, root):
        r = rank.get(name, {})
        return sorted(cands, key=lambda c: (any(not s.fn.card for s in below(c, root)), len(below(c, root)),
                                            sum(r.get(s.fn.card, len(r) + 1) for s in below(c, root) if s.fn.card),
                                            planners_any.cost(c)))

    def label(c):
        return " > ".join(x.fn.card or x.fn.name for x in planners_any.chain(c))

    def scoped(c, root, w):
        """For a want with where: the chain below root copied, its first level reading only the parent's pieces that
        meet the filter (source_filters), each copy named for the filter so it never stands in for the unscoped one."""
        if not w.get("where") or root is None:
            return c
        tag = "_".join(f"{k}_{v}" for k, v in w["where"].items())
        tag = re.sub(r"[^a-z0-9]+", "_", tag.lower()).strip("_")
        cond = [{"field": k, "operator": "eq", "value": v} for k, v in w["where"].items()]
        src, out = root, None
        for i, x in enumerate(below(c, root)):
            out = dataclasses.replace(x, source=src, where=({"AND": cond} if i == 0 else None))
            out.name = (x.name or default_name(x)) + f"_in_{tag}"
            src = out
        return out

    def default_name(s):
        return ("_".join(s.level[1:]) if s.fn.kind == "makes"
                else "_".join(s.level[1:] or ("videos",)) + f"_{s.fn.extractor if s.fn.card else s.fn.name}")

    def run(c, name, w):
        steps = planners_any.chain(c)
        for s in steps:
            s.fn.params = {**s.fn.params, **_params(s.fn, w)}
            s.name = s.name or ("_".join(s.level[1:]) if s.fn.kind == "makes"
                                else "_".join(s.level[1:] or ("videos",)) + f"_{s.fn.extractor if s.fn.card else s.fn.name}")
        # a namespace per distinct manifest: the same levels with other parameters (a tuned step) never reuse one
        sig = hashlib.sha256(json.dumps(to_manifest(steps, [], "x"), sort_keys=True, default=str).encode()).hexdigest()[:8]
        ns = re.sub(r"[^a-z0-9-]+", "-", f"grow-{namespace}-{name}-{steps[-1].name}".lower())[:80] + f"-{sig}"
        secs, _ = ms.run_chain(svc, to_manifest(steps, [], ns), sample, ns)
        return _score(svc, ns, steps[-1].name, w, _gold(keys, w), match), secs

    def candidates(name, w, root):
        """Deepen one level at a time from root: each depth's new fitting chains, until the plan stops growing."""
        seen, depth, prev = set(), 1, -1
        while True:
            if max_depth is not None and depth > max_depth:
                return
            P = planner(root, depth)
            states = [c for c in P.best.values() if c.fn is not None]
            new = [c for c in states if fits(c, name, w, root) and label(c) not in seen]
            seen |= {label(c) for c in new}
            yield depth, order(new, name, root)
            if len(states) == prev:
                return  # nothing deeper is reachable
            prev, depth = len(states), depth + 1

    def search(name, w, root):
        """The best chain for a want with a key: rounds of tries, deeper only while deeper improves."""
        best, target = None, w.get("target")
        spent.setdefault(name, 0)
        gold = _gold(keys, w)
        n_items = max(1, len(gold) if w.get("score") in ("number", "count") else sum(len(v) for v in gold.values()))
        met = lambda: best is not None and target is not None and best["score"]["quality"] >= float(target)
        for depth, cands in candidates(name, w, root):
            before = best["score"]["quality"] if best else None
            if depth > 1 and best is not None:
                # deeper builds on what was kept: chains that extend the best chain so far, or put new levels above
                # it, the extensions first, then by the registry's rank for this want of what they add (a want with
                # nothing kept yet tries everything the next depth allows)
                kept_steps = [x.fn.name for x in below(best["state"], root)]
                r = rank.get(name, {})

                def builds(c):
                    names = [x.fn.name for x in below(c, root)]
                    if names[:len(kept_steps)] == kept_steps:
                        return 0
                    return 1 if kept_steps and names[-len(kept_steps):] == kept_steps else None

                def added(c):
                    names = [x.fn.name for x in below(c, root)]
                    extra = names[len(kept_steps):] if builds(c) == 0 else names[:-len(kept_steps)]
                    return sum(r.get(next((x.fn.card for x in below(c, root) if x.fn.name == n), ""), len(r) + 1)
                               for n in extra)

                cands = sorted((c for c in cands if builds(c) is not None), key=lambda c: (builds(c), added(c)))
            round_best = before
            for i, c in enumerate(cands):
                if max_tries is not None and spent[name] >= max_tries:
                    break
                if i and i % tries == 0:
                    now = best["score"]["quality"] if best else None
                    if met() or now == round_best:
                        break
                    round_best = now
                c = scoped(c, root, w)
                spent[name] = spent.get(name, 0) + 1
                tried_fns.setdefault(name, set()).update(x.fn.card or x.fn.name for x in below(c, root))
                path = label(c) + (f" (where {w['where']})" if w.get("where") else "")
                try:
                    res, secs = run(c, name, w)
                except Exception as e:  # a candidate that fails is logged and dropped, never fatal
                    log(f"  {name}: {path}: failed: {type(e).__name__}: {str(e)[-200:]}")
                    note(want=name, chain=path, depth=len(c.level) - 1, failed=str(e)[-600:])
                    continue
                # a chain longer than the kept one must win by more than one of the key's items: on a small key a
                # single item is noise, and a longer chain costs more to run
                margin = 1.0 / n_items if best is not None and len(below(c, root)) > len(below(best["state"], root)) else 0.0
                better = best is None or res["quality"] > best["score"]["quality"] + margin + 1e-9
                log(f"  {name}: {path}: {w.get('score', 'cuts')} {res['quality']}" + ("  kept" if better else "  dropped"))
                note(want=name, chain=path, depth=len(c.level) - 1, score=res, seconds=round(secs, 1), kept=better)
                if better:
                    best = {"state": c, "score": res, "chain": path}
                if met():
                    log(f"  {name}: target {target} met")
                    break
            if met():
                break
            if best is not None and cands and (before is not None and best["score"]["quality"] <= before):
                log(f"  {name}: depth {depth} did not improve; stop")
                break
            if best is not None and not cands and before is not None:
                break
        if best is not None and w.get("tune") and not met():
            best = tune(best, name, w, root, n_items)
        return best

    def tune(best, name, w, root, n_items):
        """The want's tune grid ({param: [values]}) on the step that makes its pieces (the last registry function of
        the kept chain), one parameter at a time, each value kept when it scores better."""
        steps = below(best["state"], root)
        k = max((i for i, x in enumerate(steps) if x.fn.card), default=None)
        if k is None:
            return best
        for param, values in (w.get("tune") or {}).items():
            for v in values:
                x = steps[k]
                fn2 = dataclasses.replace(x.fn, params={**x.fn.params, param: v})
                src, out = x.source, None
                for j, y in enumerate(steps[k:]):
                    out = dataclasses.replace(y, source=src, fn=fn2 if j == 0 else y.fn)
                    out.name = (y.name or default_name(y))
                    src = out
                path = best["chain"] + f" ({x.fn.card} {param}={v})"
                try:
                    res, secs = run(out, name, w)
                except Exception as e:
                    log(f"  {name}: {path}: failed: {type(e).__name__}: {str(e)[-200:]}")
                    note(want=name, chain=path, tune={param: v}, failed=str(e)[-600:])
                    continue
                better = res["quality"] > best["score"]["quality"] + 1e-9
                log(f"  {name}: {path}: {w.get('score', 'cuts')} {res['quality']}" + ("  kept" if better else "  dropped"))
                note(want=name, chain=path, tune={param: v}, score=res, seconds=round(secs, 1), kept=better)
                if better:
                    best = {"state": out, "score": res, "chain": path}
                    steps = below(out, root)
        return best

    kids = {n: [k for k, v in wants.items() if v.get("within") == n] for n in wants}
    tried_fns: dict = {}
    spent: dict = {}

    def quality(r) -> float:
        """A result's own score, or (for a want with no key) the mean of the wants within it."""
        if r is None:
            return 0.0
        if r.get("score"):
            return float(r["score"]["quality"])
        sub = [quality(x) for x in r.get("children", {}).values()]
        return sum(sub) / len(sub) if sub else 0.0

    def solve(name, root):
        w = wants[name]
        if w.get("truth"):
            best = search(name, w, root)
            if best:
                best["children"] = {k: solve(k, best["state"]) for k in kids[name]}
            return best
        # no key: each level that holds what the want says is tried by how well the wants within it do
        options = []
        for depth, cands in candidates(name, w, root):
            options += cands
            if options:
                break
        best = None
        for c in options[:tries]:
            r = {"state": c, "score": None, "chain": label(c), "children": {k: solve(k, c) for k in kids[name]}}
            q = quality(r)
            log(f"  {name}: {r['chain']}: unmeasured; the wants within it score {q:.3f}")
            note(want=name, chain=r["chain"], depth=len(c.level) - 1, unmeasured=True, within_score=round(q, 4))
            if best is None or q > quality(best):
                best = r
        return best

    results = {}
    for name, w in wants.items():
        if not w.get("within"):
            results[name] = solve(name, None)

    kept, gaps, report = {}, [], {}

    def walk(name, r, parent):
        w = wants[name]
        if r is None:
            where = f" within {parent}" if parent else ""
            what = w.get("field") or ", ".join(w.get("holds") or []) or "pieces with spans"
            gaps.append({"want": name, "missing": f"no registry function makes {what}{where} from what is reachable"})
            log(f"gap {name}: {gaps[-1]['missing']}")
            note(want=name, gap=gaps[-1]["missing"])
            report[name] = {"met": False, "within": parent, "gap": gaps[-1]["missing"]}
            for k in kids[name]:
                walk(k, None, name)
            return
        kept[name] = r
        c = r["state"]
        target = w.get("target")
        q = r["score"]["quality"] if r.get("score") else None
        report[name] = {"met": q is None or target is None or q >= float(target), "within": parent,
                        "depth": len(c.level) - 1, "chain": r["chain"], "score": r.get("score"),
                        "measured": q is not None, **({"target": target} if target is not None else {})}
        if not report[name]["met"]:
            # below target with every chain the loop could build: name what the registry would need
            cats = w.get("category")
            kind = f"a {cats if isinstance(cats, str) else ' or '.join(cats)} function" if cats else \
                (f"a function that writes {w['field']}" if w.get("field") else "a function")
            report[name]["unreachable"] = {
                "missing": f"{kind} in the model registry that reaches {target} on {name} ({w.get('words', name)}); "
                           f"the best chain scores {q}",
                "tried": sorted(tried_fns.get(name, set()))}
            log(f"  {name}: unreachable at {target}: {report[name]['unreachable']['missing']}")
        log(f"{name}: depth {len(c.level) - 1}: {r['chain']} " + (f"({q})" if q is not None else "(no key: unmeasured)")
            + (f" within {parent}" if parent else ""))
        for k in kids[name]:
            walk(k, r["children"].get(k), name)

    for name, r in results.items():
        walk(name, r, None)
    note(report=report)
    steps = []
    for b in kept.values():
        for s in planners_any.chain(b["state"]):
            if s not in steps:
                steps.append(s)
    taken: dict = {}
    for s in steps:
        s.name = s.name or default_name(s)
        if s.name in taken and taken[s.name] is not s:  # the same level with other parameters: its own collection
            s.name = f"{s.name}_{sum(1 for n in taken if n.startswith(s.name)) + 1}"
        taken[s.name] = s
    steps.sort(key=lambda c: (len(c.level), len(planners_any.chain(c))))
    m = to_manifest(steps, [], namespace)
    # which collection carries each want, at what depth and within what: the tree, readable without the trail
    m["metadata"]["wants"] = {k: {"collection": r["state"].name, "depth": report[k]["depth"], "within": report[k]["within"],
                                  "met": report[k]["met"], **({"score": r["score"]["quality"]} if r.get("score") else {})}
                              for k, r in kept.items()}
    found = None
    if search and goal.get("search"):
        found = _grow_search(svc, goal, base, steps, namespace, m, folder, keys, note, log)
    path_out = Path(out or f"{namespace}.manifest.yaml")
    path_out.write_text(yaml.safe_dump(m, sort_keys=False, width=120))
    # the run itself: what it covered and how, and each want's outcome, beside the manifest
    (path_out.parent / f"{namespace}.run.json").write_text(json.dumps({
        "goal": str(goal_path), "videos": len(sample), "max_depth": max_depth, "tries": tries,
        "registry_functions": sorted(f.card for f in fns if f.card), "report": report, "gaps": gaps}, indent=1, default=str))
    log(f"manifest: {path_out}  log: {trail}")
    return {"manifest": str(path_out), "kept": {k: {"chain": v["chain"], "score": v["score"]} for k, v in kept.items()},
            "report": report, "gaps": gaps, "search": found, "trail": str(trail)}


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

    def file_of(q):
        return next((q[k] for k in ("input", "image", "audio", "video") if q.get(k)), None)

    def kind_of(q):
        f = str(file_of(q) or "")
        return "image" if f.endswith((".jpg", ".png", ".jpeg")) else "audio" if f.endswith((".wav", ".mp3", ".m4a")) else "text"

    def value_of(q):
        return str(qfile.parent / file_of(q)) if file_of(q) else q["text"]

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
