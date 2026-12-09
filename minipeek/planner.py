"""A retriever's planner block, run the way Mixpeek runs it on POST /v1/retrievers/{retriever_id}/execute.

PlannerConfig (shared/retrievers/pipelines/models.py) names other pipelines of the same retriever (`candidates`), what an
evaluation measured for each (`measured`, with `by_family`), an `accuracy_target`, owner `pins`, query `families`, a
`release` of one candidate and the owner's `evolution` hold. With adaptation `on`, each call is served by the cheapest
eligible path at or above the accuracy target for the query's family (api/retrievers/routing.py `decide`, ported here),
and the response's `routing` says which path served and why every other one didn't. With `shadow` the choice is
recorded on the execution row and the retriever's own stages serve.

A release (api/retrievers/evolution/release.py `variant_for` and `interleave`, ported here) moves one candidate stage by
stage: shadow, interleave (team-draft merge of both pages), share (a fixed fraction of callers), full; off and
rolled_back don't use it.

A release in shadow serves the default path and records the choice, as Mixpeek's does. evolution {paused, pinned,
approvals} is the owner's hold on Mixpeek's evolution controller: it is validated and kept, and does not change which
path serves (planner.pins and the call's objective do). minipeek runs no evolution controller.

What minipeek does differently, and says so in the trace:
- Mixpeek estimates an unmeasured path's credits and latency with explain. minipeek has no cost model, so an
  unmeasured path's credits are its stage count and its latency 0 (`estimate: "stage_count"` on the path row).
- There is no API-key principal, so the caller is inputs.user_id or inputs.session_id, and a release scoped to a
  principal (`release.scope`) never matches.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

DEFAULT_PATH = "default"
V1, V2 = "default", "v2"
STAGES = ("off", "shadow", "interleave", "share", "full", "rolled_back")
_NO_EVIDENCE_STAGES = frozenset({"aggregate", "temporal", "summarize", "cluster"})
SIDE_EFFECT_STAGES = frozenset({"api_call", "sql_lookup", "code_execution", "web_scrape", "external_web_search",
                                "external_reverse_image", "subscribed_listing"})


class PlannerError(ValueError):
    pass


# ---- the block ----------------------------------------------------------------------------------------------------

def _flat(stages: list) -> list[dict]:
    out = []
    for s in stages or []:
        cfg = s.get("config") if isinstance(s.get("config"), dict) else {}
        out.append({**{k: v for k, v in s.items() if k != "config"}, **{k: v for k, v in cfg.items() if k not in s}})
    return out


def check(planner: Any, collection_ids: list[str], resolve, known_stages) -> dict | None:
    """PlannerConfig's validation, and its candidates' collections as ids (RetrieverService._resolved_planner)."""
    if planner is None:
        return None
    if not isinstance(planner, dict):
        raise PlannerError("planner must be an object")
    p = {"adaptation": "off", "candidates": [], "measured": None, "accuracy_target": None, "require_evidence": False,
         "live": {"mode": "opt_in", "max_credits_per_call": None}, "pins": [], "release": None, "families": [],
         "evolution": None, **planner}
    unknown = set(p) - {"adaptation", "candidates", "measured", "accuracy_target", "require_evidence", "live", "pins",
                        "release", "families", "evolution"}
    if unknown:
        raise PlannerError(f"planner has unknown field(s) {sorted(unknown)}")
    if p["adaptation"] not in ("on", "shadow", "off"):
        raise PlannerError("planner.adaptation is on, shadow or off")
    if len(p["candidates"]) > 4:
        raise PlannerError("planner.candidates holds at most 4 pipelines")
    if p["accuracy_target"] is not None and not 0 <= p["accuracy_target"] <= 1:
        raise PlannerError("planner.accuracy_target is from 0 to 1")
    live = {"mode": "opt_in", "max_credits_per_call": None, **(p["live"] or {})}
    if live["mode"] not in ("opt_in", "within_cap"):
        raise PlannerError("planner.live.mode is opt_in or within_cap")
    if live["mode"] == "within_cap" and live["max_credits_per_call"] is None:
        raise PlannerError("live.mode within_cap needs max_credits_per_call")
    p["live"] = live
    cands = []
    for c in p["candidates"]:
        if not isinstance(c, dict) or not c.get("name") or not c.get("stages"):
            raise PlannerError("each planner candidate needs a name and a non-empty stages list")
        stages = _flat(c["stages"])
        for s in stages:
            if s.get("stage_id") in SIDE_EFFECT_STAGES:
                raise PlannerError(f"planner candidate '{c['name']}' has a stage that reaches outside the namespace.")
            if s.get("stage_id") not in known_stages:
                raise PlannerError(f"planner candidate '{c['name']}': stage '{s.get('stage_id')}' is not available here")
        cols = None
        if c.get("collection_identifiers"):
            cols = [resolve(x) for x in c["collection_identifiers"]]
            if set(cols) - set(collection_ids):
                raise PlannerError(f"planner candidate '{c['name']}' reads collections the retriever doesn't.")
        cands.append({"live": False, "feature_uri": None, "measured": None, **c, "stages": stages,
                      "collection_identifiers": cols})
    p["candidates"] = cands
    names = [c["name"] for c in cands]
    if len(set(names)) != len(names) or DEFAULT_PATH in names:
        raise PlannerError("planner.candidates need distinct names, and `default` is the retriever's own stages")
    bad = [x.get("candidate") for x in p["pins"] if x.get("candidate") not in [*names, DEFAULT_PATH]]
    if bad:
        raise PlannerError(f"planner.pins name no path: {', '.join(map(str, bad))}")
    ev = p["evolution"] or None
    if ev is not None:
        ev = {"paused": False, "pinned": None, "approvals": [], **ev}
        if ev["pinned"] is not None and ev["pinned"] not in [*names, DEFAULT_PATH]:
            raise PlannerError(f"planner.evolution.pinned names no path: {ev['pinned']}")
        p["evolution"] = ev
    rel = p["release"]
    if rel is not None:
        rel = {"stage": "off", "share": 0.0, "scope": None, **rel}
        if rel["stage"] not in STAGES:
            raise PlannerError(f"planner.release.stage is one of {', '.join(STAGES)}")
        if not 0 <= float(rel["share"]) <= 1:
            raise PlannerError("planner.release.share is from 0 to 1")
        if rel.get("candidate") not in names:
            raise PlannerError(f"planner.release.candidate names no candidate: {rel.get('candidate')}")
        p["release"] = rel
    if len(p["families"]) > 100 or any(not f.get("id") for f in p["families"]):
        raise PlannerError("planner.families holds up to 100 families, each with an id")
    return p


# ---- query families (shared/retrievers/query_families.py) ---------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the of in on at to for with and or is are was were be being by from as it its this that these "
                  "those what which who show me find all any some".split())
ASSIGN_MIN = 0.2


def terms(text: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for word in _WORD.findall(text.lower()):
        if word in _STOP:
            continue
        counts[word] += 2.0
        padded = f"^{word}$"
        for i in range(len(padded) - 3):
            counts["#" + padded[i: i + 4]] += 0.5
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def assign(question: str, families: list[dict]) -> str | None:
    v = terms(question)
    best, score = None, 0.0
    for f in families:
        b = f.get("terms") or {}
        s = sum(x * b.get(k, 0.0) for k, x in v.items())
        if s > score:
            best, score = f.get("id"), s
    return best if score >= ASSIGN_MIN else None


# ---- eligibility routing (api/retrievers/routing.py) --------------------------------------------------------------

def gives_evidence(stages: list[dict]) -> bool:
    return not ({s.get("stage_id") for s in stages} & _NO_EVIDENCE_STAGES)


def _blocked(path: dict) -> list[dict]:
    return [{"reason": "missing", "detail": f"collection {c} does not exist", "collection_id": c} for c in path["missing"]]


def _ineligible(path: dict, require_evidence: bool, max_credits, latency_target_ms) -> list[dict]:
    reasons: list[dict] = []
    blocked = _blocked(path)
    if blocked and len(blocked) >= path["reads"]:
        reasons += blocked
    over = []
    if max_credits is not None and path["credits"] > max_credits:
        over.append(f"about {path['credits']} credits, over {max_credits}")
    if latency_target_ms is not None and path["latency_ms"] > latency_target_ms:
        over.append(f"about {path['latency_ms']} ms, over {latency_target_ms}")
    if over:
        reasons.append({"reason": "over_budget", "detail": " and ".join(over)})
    if require_evidence and not path["evidence"]:
        reasons.append({"reason": "no_evidence", "detail": "its results aren't the documents that matched"})
    if not path["opted_in"]:
        reasons.append({"reason": "needs_opt_in", "detail": "it runs live, and this call didn't opt in"})
    return reasons


def decide(paths: list[dict], *, accuracy_target=None, require_evidence=False, max_credits=None,
           latency_target_ms=None, asked=None, pinned=None) -> dict:
    """routing.decide on path dicts {name, live, accuracy, credits, latency_ms, evidence, missing, reads, opted_in}."""
    rows, eligible = [], []
    for p in paths:
        reasons = _ineligible(p, require_evidence, max_credits, latency_target_ms)
        rows.append({"name": p["name"], "live": p["live"], "eligible": not reasons, "picked": False,
                     "accuracy": p["accuracy"], "estimated_credits": p["credits"],
                     "estimated_latency_ms": p["latency_ms"], "skipped": reasons,
                     "without": [] if reasons else _blocked(p), **({"estimate": p["estimate"]} if p.get("estimate") else {})})
        if not reasons:
            eligible.append(p)

    def meets(p):
        return accuracy_target is None or (p["accuracy"] is not None and p["accuracy"] >= accuracy_target)

    good = [p for p in eligible if meets(p)]
    chosen = next((p for p in eligible if p["name"] == (asked or pinned)), None)
    if asked is not None and chosen is None:
        return {"picked": None, "why": f"the path this call asked for, {asked}, can't serve it",
                "accuracy_target": accuracy_target, "paths": rows, "live": False, "offer": None}
    if chosen is not None:
        pick, why = chosen, ("this call asked for it" if asked else "pinned for this caller")
    elif good:
        order = {p["name"]: i for i, p in enumerate(paths)}
        pick = min(good, key=lambda p: (p["credits"], p["latency_ms"], order[p["name"]]))
        why = "the cheapest eligible path" + (f" at or above accuracy {accuracy_target}" if accuracy_target is not None else "")
    elif eligible:
        pick = max(eligible, key=lambda p: -1.0 if p["accuracy"] is None else p["accuracy"])
        why = f"no eligible path meets accuracy {accuracy_target}; this is the most accurate"
    else:
        return {"picked": None, "why": "no path can serve this call", "accuracy_target": accuracy_target,
                "paths": rows, "live": False, "offer": _offer(paths, rows, None)}
    for row, p in zip(rows, paths):
        if p is pick:
            row["picked"] = True
        elif row["eligible"]:
            if chosen is not None:
                row["skipped"] = [{"reason": "not_chosen", "detail": why}]
            elif not meets(p):
                row["skipped"] = [{"reason": "below_target" if good else "less_accurate",
                                   "detail": f"measured accuracy {p['accuracy']}, "
                                   + (f"target {accuracy_target}" if good else f"picked {pick['accuracy']}")}]
            else:
                row["skipped"] = [{"reason": "costlier", "detail": f"{p['credits']} credits against {pick['credits']}"}]
    return {"picked": pick["name"], "why": why, "accuracy_target": accuracy_target, "paths": rows, "live": pick["live"],
            "offer": None if meets(pick) else _offer(paths, rows, pick)}


def _offer(paths, rows, served):
    waiting = [p for p, row in zip(paths, rows) if [r["reason"] for r in row["skipped"]] == ["needs_opt_in"]
               and (served is None or served["accuracy"] is None or p["accuracy"] is None or p["accuracy"] > served["accuracy"])]
    if not waiting:
        return None
    best = min(waiting, key=lambda p: (-(p["accuracy"] or 0.0), p["credits"]))
    return {"path": best["name"], "accuracy": best["accuracy"], "estimated_credits": best["credits"],
            "estimated_latency_ms": best["latency_ms"], "opt_in": {"objective": {"live": True}}}


# ---- release (api/retrievers/evolution/release.py) -----------------------------------------------------------------

def variant_for(release: dict, *, user: str, scope: str | None = None) -> str:
    """Which variant serves this user at this stage. The same user always gets the same one."""
    if release["stage"] == "full":
        return V2
    if release["stage"] == "share" and (release.get("scope") is None or release.get("scope") == scope):
        bucket = int(hashlib.sha256(f"{release['retriever_id']}:{user}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return V2 if bucket < float(release.get("share") or 0.0) else V1
    return V1


def interleave(v1: list[str], v2: list[str], seed: str) -> list[tuple[str, str]]:
    """Team-draft interleaving of two rankings: (document, the variant that placed it)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    turn = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    lists = {V1: list(v1), V2: list(v2)}
    while any(d not in seen for d in lists[V1] + lists[V2]):
        first = V2 if turn & 1 else V1
        turn >>= 1
        for team in (first, V1 if first == V2 else V2):
            pick = next((d for d in lists[team] if d not in seen), None)
            if pick is not None:
                seen.add(pick)
                out.append((pick, team))
    return out


# ---- one call -----------------------------------------------------------------------------------------------------

def caller(body: dict) -> str | None:
    inputs = body.get("inputs") or {}
    who = inputs.get("user_id") or inputs.get("session_id")
    return str(who) if who else None


def route(ns, retriever: dict, body: dict) -> tuple[dict, dict | None, dict]:
    """(the pipeline that serves, the routing trace, every pipeline by name). No planner, or adaptation off, or no
    candidates: the retriever as it is and no trace (RetrieverService._route)."""
    p = retriever.get("planner")
    pipelines = {DEFAULT_PATH: retriever}
    if not p or p["adaptation"] == "off" or not p["candidates"]:
        return retriever, None, pipelines
    for c in p["candidates"]:
        pipelines[c["name"]] = {**retriever, "stages": c["stages"],
                                "collection_ids": c["collection_identifiers"] or retriever["collection_ids"]}
    question = " ".join(v for v in (body.get("inputs") or {}).values() if isinstance(v, str))
    family = assign(question, p["families"]) if p["families"] else None
    who = caller(body)
    rel = p["release"]
    if rel is not None and rel["stage"] not in ("off", "rolled_back"):
        variant = variant_for({**rel, "retriever_id": retriever["retriever_id"]}, user=who or "anonymous", scope=None)
        picked = rel["candidate"] if variant == V2 else DEFAULT_PATH
        trace = {"adaptation": p["adaptation"], "picked": picked, "why": f"release of {rel['candidate']}: {rel['stage']}",
                 "live": any(c["live"] for c in p["candidates"] if c["name"] == picked), "offer": None,
                 "query_family": family,
                 "release": {"candidate": rel["candidate"], "stage": rel["stage"], "share": rel["share"], "variant": picked},
                 "paths": [{"name": n, "picked": n == picked, "eligible": True,
                            "skipped": [] if n == picked else [{"reason": "release", "detail": f"{rel['stage']} serves {picked}"}]}
                           for n in pipelines]}
        return pipelines[picked], trace, pipelines
    objective = body.get("objective") or {}
    budget = objective.get("budget") or {}
    measured = {DEFAULT_PATH: p["measured"], **{c["name"]: c["measured"] for c in p["candidates"]}}
    live = {DEFAULT_PATH: False, **{c["name"]: bool(c["live"]) for c in p["candidates"]}}
    have = {c["collection_id"] for c in ns.list("collections")}
    paths = []
    for name, pipe in pipelines.items():
        m = measured[name] or {}
        est = m.get("credits") is None or m.get("latency_ms") is None
        credits = float(m["credits"]) if m.get("credits") is not None else float(len(pipe["stages"]))
        path = {"name": name, "live": live[name], "accuracy": m.get("accuracy"), "credits": credits,
                "latency_ms": float(m.get("latency_ms") or 0.0), "evidence": gives_evidence(pipe["stages"]),
                "missing": [c for c in pipe["collection_ids"] if c not in have], "reads": max(1, len(pipe["collection_ids"])),
                "opted_in": True, **({"estimate": "stage_count"} if est else {})}
        if family in (m.get("by_family") or {}):
            path["accuracy"] = m["by_family"][family]
        if path["live"]:
            cap = p["live"]["max_credits_per_call"]
            path["opted_in"] = bool(objective.get("live")) or objective.get("path") == name or (
                p["live"]["mode"] == "within_cap" and path["credits"] <= cap)
        paths.append(path)
    pinned = next((x["candidate"] for x in p["pins"] if (x.get("match") or {}).get("user_id") in (None, who)), None)
    trace = decide(paths, accuracy_target=p["accuracy_target"], require_evidence=p["require_evidence"],
                   max_credits=budget.get("max_credits"), latency_target_ms=budget.get("latency_target_ms"),
                   asked=objective.get("path"), pinned=pinned)
    trace["adaptation"] = p["adaptation"]
    trace["query_family"] = family
    trace["live_feature_uri"] = next((c["feature_uri"] for c in p["candidates"] if c["live"] and c["name"] == trace["picked"]), None)
    if p["adaptation"] == "shadow":
        return retriever, trace, pipelines
    if trace["picked"] is None:
        return None, trace, pipelines
    served = pipelines[trace["picked"]]
    row = next(x for x in trace["paths"] if x["picked"])
    left_out = {b["collection_id"] for b in row["without"]}
    if left_out:
        served = {**served, "collection_ids": [c for c in served["collection_ids"] if c not in left_out]}
    return served, trace, pipelines


def served_fields(routing: dict | None) -> dict:
    """What the execution row records about the path that served (services._served_fields)."""
    if not isinstance(routing, dict):
        return {}
    out = {"served_path": routing.get("picked"), "served_live": bool(routing.get("live"))}
    if routing.get("query_family"):
        out["query_family"] = routing["query_family"]
    if routing.get("live_feature_uri"):
        out["live_feature_uri"] = routing["live_feature_uri"]
    rel = routing.get("release") or {}
    if rel:
        out["release_stage"] = rel.get("stage")
        out["release_variant"] = rel.get("variant")
        if rel.get("shown"):
            out["release_shown"] = [list(x) for x in rel["shown"]]
    return out
