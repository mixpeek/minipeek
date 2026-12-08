"""explore with no model anywhere: criteria `models: none` (Ethan 12-07: "free, no cost, and should not require any ray
serve").

The climb searches only what costs no inference: passthrough extraction (rows kept as they are), BM25 over each text
field as its own arm with its own weight, fusion, attribute filters an agent's structured inputs switch on (run_if, so
a call without the input skips the filter), a list-valued field as its own collection (one document per item, grouped
back to its row), the cutoff, and the response shape an agent reads. Every variant's manifest is checked by
models_used() before it runs, and one that names a model is refused, so "no model" is a criterion the climb enforces
rather than a habit.

Scores, per question: hit@3 (a right answer where an agent reads), MRR, recall@10, F1@5 and F2@5, and the tokens of
the response (bytes / 4), since an agent pays for every token of its turn. The held-out third is chosen by a hash of
the question (as registry/eval.py), so it never moves when questions are added. The climb ranks on the tuning
two-thirds: hit@3 first, then F2@5, then fewer tokens; it stops when a round gains less than min_gain.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import yaml

# stages that call a model or an outside service (an LLM, a cross-encoder, a query embedding, a paid API)
MODEL_STAGES = {"rerank", "maxsim_rerank", "llm_enrich", "llm_filter", "summarize", "query_expand", "agentic_enrich",
                "agent_search", "classify", "taxonomy_enrich", "cluster", "cross_compare", "mmr", "external_web_search",
                "external_reverse_image", "web_scrape", "api_call", "code_execution", "subscribed_listing"}
FREE_EXTRACTORS = {"passthrough_extractor"}
LEX_URI = "bm25"  # a lexical search's feature_uri only scopes its collections; a bare name passes Mixpeek's URI check
METRIC_KEYS = ("hit3", "mrr", "recall10", "f1_5", "f2_5", "tokens")


def models_used(m: dict) -> list[str]:
    """Everything in a manifest that would run a model or a paid service; empty means the namespace costs no inference."""
    out = []
    for n in m.get("namespaces") or []:
        for fe in n.get("feature_extractors") or []:
            if fe.get("name") not in FREE_EXTRACTORS:
                out.append(f"namespace {n.get('name')}: extractor {fe.get('name')}")
    for c in m.get("collections") or []:
        fe = (c.get("feature_extractor") or {}).get("feature_extractor_name")
        if fe and fe not in FREE_EXTRACTORS:
            out.append(f"collection {c.get('name')}: extractor {fe}")
    for kind in ("taxonomies", "clusters"):
        for x in m.get(kind) or []:
            out.append(f"{kind[:-1]} {x.get('name')}: needs vectors")
    for r in m.get("retrievers") or []:
        for s in r.get("stages") or []:
            sid, p = s.get("stage_id"), s.get("parameters") or {}
            if sid in MODEL_STAGES:
                out.append(f"retriever {r.get('name')}: stage {s.get('stage_name')} ({sid})")
            if sid == "feature_search":
                for q in p.get("searches") or []:
                    if not q.get("lexical"):
                        out.append(f"retriever {r.get('name')}: dense search on {q.get('feature_uri')}")
            if sid == "attribute_filter" and p.get("natural_language"):
                out.append(f"retriever {r.get('name')}: stage {s.get('stage_name')} turns natural language into a filter with an LLM")
            if sid == "deduplicate" and (p.get("method") or p.get("strategy") or "") not in ("", "field", "exact"):
                out.append(f"retriever {r.get('name')}: stage {s.get('stage_name')} compares content by similarity")
    return out


def heldout(q: str) -> bool:
    return int(hashlib.sha256(q.encode()).hexdigest(), 16) % 3 == 0


# ---- the rows --------------------------------------------------------------------------------------------------------

def read_rows(samples) -> list[dict]:
    rows: list[dict] = []
    for s in [samples] if isinstance(samples, (str, Path)) else samples:
        p = Path(s)
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.name.startswith(".") or f.suffix not in (".jsonl", ".json", ".csv"):
                continue
            if f.name in ("examples.json", "queries.json", "evals.json"):
                continue
            if f.suffix == ".csv":
                rows += list(csv.DictReader(f.open(newline="", encoding="utf-8")))
            elif f.suffix == ".jsonl":
                rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            else:
                d = json.loads(f.read_text())
                rows += d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), [d])
    if not rows:
        raise ValueError("models: none explores rows (.jsonl, .json or .csv); none were found")
    return rows


def id_field(rows: list[dict]) -> str:
    for f in ("key", "id", "source", "subject_id", "sku", "name"):
        vals = [r.get(f) for r in rows]
        if all(v not in (None, "") for v in vals) and len(set(map(str, vals))) == len(rows):
            return f
    raise ValueError("rows need a unique id field (key, id, source, ...) that the examples' expected answers name")


def field_roles(rows: list[dict], idf: str) -> dict[str, list[str]]:
    """text: string fields long enough to search; child: lists of long strings (each item its own document);
    facet: numbers, booleans, short strings and lists of short strings, which filters read."""
    roles = {"text": [], "child": [], "facet": []}
    keys = sorted({k for r in rows for k in r if k != idf})
    for k in keys:
        vals = [r.get(k) for r in rows if r.get(k) not in (None, "", [])]
        if not vals:
            continue
        if all(isinstance(v, str) for v in vals):
            avg = sum(len(v) for v in vals) / len(vals)
            (roles["text"] if avg >= 24 else roles["facet"]).append(k)
        elif all(isinstance(v, list) for v in vals):
            items = [x for v in vals for x in v]
            if items and all(isinstance(x, str) for x in items) and sum(len(x) for x in items) / len(items) >= 24:
                roles["child"].append(k)
            else:
                roles["facet"].append(k)
        else:
            roles["facet"].append(k)
    return roles


def filter_for(inp: str, rows: list[dict], facets: list[str]) -> tuple[str, str] | None:
    """The facet an agent's input filters on: the same name (eq), max_<f> (lte), min_<f> (gte), or <f>_only on a
    boolean facet whose name starts with <f> (eq)."""
    if inp in facets:
        return inp, "eq"
    for pre, op in (("max_", "lte"), ("min_", "gte")):
        if inp.startswith(pre):
            f = inp[len(pre):]
            hit = next((x for x in facets if x == f or x.startswith(f)), None)
            if hit:
                return hit, op
    if inp.endswith("_only"):
        f = inp[: -len("_only")]
        hit = next((x for x in facets if x.startswith(f) and all(isinstance(r.get(x), bool) for r in rows if r.get(x) is not None)), None)
        if hit:
            return hit, "eq"
    return None


# ---- a variant -------------------------------------------------------------------------------------------------------

def baseline(text_fields: list[str], whole: str | None) -> dict:
    """One BM25 arm over the whole card when the rows have one, else over every text field fused."""
    arms = ((whole, 1.0),) if whole else tuple((f, 1.0) for f in text_fields)
    return {"arms": arms, "fusion": "rrf", "filters": (), "fixed": (), "child": None, "k": 5, "shape": "full"}


def key(cfg: dict) -> str:
    arms = "+".join(f"{f}" + (f"*{w:g}" if w != 1.0 else "") for f, w in cfg["arms"])
    bits = [arms]
    if len(cfg["arms"]) > 1 and cfg["fusion"] != "rrf":
        bits.append(cfg["fusion"])
    if cfg["filters"]:
        bits.append("filter:" + ",".join(cfg["filters"]))
    if cfg.get("fixed"):
        bits.append("only:" + ",".join(cfg["fixed"]))
    if cfg["child"]:
        bits.append(f"child:{cfg['child']}")
    if cfg["k"] != 5:
        bits.append(f"k{cfg['k']}")
    if cfg["shape"] != "full":
        bits.append(cfg["shape"])
    return " | ".join(bits)


def neighbors(cfg: dict, text_fields: list[str], child_fields: list[str], inputs: list[str], whole: str | None = None,
              fixed: list[str] | None = None) -> list[dict]:
    out = []
    have = [f for f, _ in cfg["arms"]]
    for f in text_fields + [c for c in child_fields if c == cfg["child"]]:
        if f not in have:
            for w in (1.0, 0.5, 0.25):  # a new arm can help only at a low weight beside a strong one
                out.append({**cfg, "arms": cfg["arms"] + ((f, w),)})
    tiers = [f for f in text_fields if f != whole] if whole else text_fields
    if whole and whole in have and len(tiers) > 1:
        # the card split into its field tiers, each its own BM25 arm: a decomposition one step away, not len(tiers)
        split = tuple((f, 1.0) for f in tiers) + tuple(a for a in cfg["arms"] if a[0] not in (whole, *tiers))
        out.append({**cfg, "arms": split})
        out.append({**cfg, "arms": split, "fusion": "dbsf"})
        out.append({**cfg, "arms": tuple(a for a in cfg["arms"] if a[0] == whole) + tuple((f, 0.25) for f in tiers)})
    if len([f for f in have if f in tiers]) > 1:
        for f in [f for f in have if f in tiers]:  # keep only one field tier
            out.append({**cfg, "arms": tuple(a for a in cfg["arms"] if a[0] not in tiers or a[0] == f)})
    for i, (f, w) in enumerate(cfg["arms"]):
        if len(cfg["arms"]) > 1:
            out.append({**cfg, "arms": cfg["arms"][:i] + cfg["arms"][i + 1:]})
        for w2 in (0.25, 0.5, 1.0):
            if w2 != w:
                out.append({**cfg, "arms": cfg["arms"][:i] + ((f, w2),) + cfg["arms"][i + 1:]})
    if len(cfg["arms"]) > 1:
        out.append({**cfg, "fusion": "dbsf" if cfg["fusion"] == "rrf" else "rrf"})
    for inp in inputs:
        fs = tuple(sorted(set(cfg["filters"]) ^ {inp}))
        out.append({**cfg, "filters": fs})
    for f in fixed or []:
        out.append({**cfg, "fixed": tuple(sorted(set(cfg.get("fixed") or ()) ^ {f}))})
    for c in child_fields:
        if cfg["child"] == c:
            out.append({**cfg, "child": None, "arms": tuple(a for a in cfg["arms"] if a[0] != c) or cfg["arms"]})
        elif cfg["child"] is None:
            out.append({**cfg, "child": c, "arms": cfg["arms"] + ((c, 1.0),)})
    for k in (3, 5, 10):
        if k != cfg["k"]:
            out.append({**cfg, "k": k})
    out.append({**cfg, "shape": "short" if cfg["shape"] == "full" else "full"})
    seen, uniq = set(), []
    for c in out:
        if c["arms"] and key(c) not in seen and key(c) != key(cfg):
            seen.add(key(c))
            uniq.append(c)
    return uniq


def short_fields(rows: list[dict], idf: str, facets: list[str]) -> list[str]:
    """What an agent's turn reads: the id, the short facets, and a one-line summary when the rows have one."""
    pref = [idf] + [f for f in ("kind", "subject_id", "name", "url", "availability", "category", "summary", "license", "size_mb",
                                "cpu_ok", "commercial_use", "wins", "losses") if f in facets or any(f in r for r in rows[:1])]
    return list(dict.fromkeys(pref))


def manifest(ns: str, cfg: dict, rows: list[dict], idf: str, roles: dict, filt: dict, goal: str, seed: bool = True) -> dict:
    main_fields = [f for f, _ in cfg["arms"] if f != cfg["child"]]
    searched_text = sorted(set(main_fields))
    child = cfg["child"]
    texts = roles["text"]
    props: dict[str, Any] = {idf: {"type": "string", "required": True}}
    for f in roles["facet"]:
        v = next((r[f] for r in rows if r.get(f) is not None), None)
        props[f] = {"type": "boolean" if isinstance(v, bool) else "number" if isinstance(v, (int, float)) else
                    "array" if isinstance(v, list) else "string"}
    for f in texts:
        props[f] = {"type": "text"}
    m: dict[str, Any] = {
        "version": "1.0", "metadata": {"name": ns, "description": goal[:200]},
        "namespaces": [{"name": ns, "description": goal[:200],
                        "feature_extractors": [{"name": "passthrough_extractor", "version": "v1"}],
                        "payload_indexes": [{"field_name": f, "type": "text"} for f in sorted(set(searched_text + ([child] if child else [])))]}],
        "buckets": [{"name": "rows", "namespace": ns, "schema": {"properties": props},
                     "unique_key": {"fields": [idf], "default_policy": "upsert"}}],
        "collections": [{"name": "rows_c", "namespace": ns, "source": {"type": "bucket", "bucket": "rows"},
                         "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                               "field_passthrough": [{"source_path": f} for f in props]}}],
    }
    colls = ["rows_c"]
    if child:
        cprops = {k: v for k, v in props.items() if k not in texts}
        cprops[child] = {"type": "text"}
        cprops["item_key"] = {"type": "string", "required": True}
        m["buckets"].append({"name": "items", "namespace": ns, "schema": {"properties": cprops},
                             "unique_key": {"fields": ["item_key"], "default_policy": "upsert"}})
        m["collections"].append({"name": "items_c", "namespace": ns, "source": {"type": "bucket", "bucket": "items"},
                                 "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                       "field_passthrough": [{"source_path": f} for f in cprops if f != "item_key"]}})
        colls.append("items_c")
    searches = [{"feature_uri": LEX_URI, "lexical": True, "lexical_field": f, "weight": w,
                 "collection_identifiers": ["items_c" if f == child else "rows_c"],
                 "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50} for f, w in cfg["arms"]]
    stages = [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
               "parameters": {"searches": searches, "fusion": cfg["fusion"], "final_top_k": 50}}]
    schema: dict[str, Any] = {"query": {"type": "text", "required": True}}
    for inp in cfg["filters"]:
        f, op = filt[inp]
        v = next((r[f] for r in rows if r.get(f) is not None), None)
        schema[inp] = {"type": "boolean" if isinstance(v, bool) else "number" if isinstance(v, (int, float)) else "string"}
        stages.append({"stage_name": f"by_{inp}", "stage_id": "attribute_filter", "stage_type": "filter",
                       "run_if": {"field": f"INPUT.{inp}", "operator": "exists", "value": True},
                       "parameters": {"field": f, "operator": op, "value": "{{INPUT.%s}}" % inp}})
    for f in cfg.get("fixed") or ():  # a fixed condition every right answer meets (runnable = true)
        stages.append({"stage_name": f"only_{f}", "stage_id": "attribute_filter", "stage_type": "filter",
                       "parameters": {"field": f, "operator": "eq", "value": True}})
    if child:
        stages.append({"stage_name": "one_per_row", "stage_id": "group_by", "stage_type": "reduce",
                       "parameters": {"group_by_field": idf, "max_per_group": 1, "output_mode": "first"}})
    stages.append({"stage_name": "top", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": cfg["k"]}})
    if cfg["shape"] == "short":
        sf = [f for f in short_fields(rows, idf, roles["facet"]) if f in props]
        # default(none): a row without the field (a stage has no size) renders null rather than failing the transform,
        # which hands back the whole document
        tmpl = "{" + ", ".join(f'"{f}": {{{{ DOC.{f} | default(none) | tojson }}}}' for f in sf) + "}"
        stages.append({"stage_name": "short", "stage_id": "json_transform", "stage_type": "apply",
                       "parameters": {"template": tmpl}})
    m["retrievers"] = [{"name": "search", "namespace": ns, "description": goal[:200], "collections": colls,
                        "input_schema": schema, "stages": stages}]
    if seed:
        m["seed"] = seed_rows(ns, rows, idf, roles, child)
    return m


def seed_rows(ns: str, rows: list[dict], idf: str, roles: dict, child: str | None) -> list[dict]:
    texts = set(roles["text"])
    objs = []
    for r in rows:
        o = {k: v for k, v in r.items() if k not in texts and k not in roles["child"] and v is not None}
        o["texts"] = {k: r[k] for k in texts if isinstance(r.get(k), str) and r[k]}
        objs.append(o)
    out = [{"bucket": "rows", "namespace": ns, "objects": objs}]
    if child:
        items = []
        for r in rows:
            base = {k: v for k, v in r.items() if k not in texts and k not in roles["child"] and v is not None}
            for i, t in enumerate(r.get(child) or []):
                items.append({**base, "item_key": f"{r[idf]}#{i}", "texts": {child: t}})
        if items:
            out.append({"bucket": "items", "namespace": ns, "objects": items})
    return out


# ---- scoring ---------------------------------------------------------------------------------------------------------

def score_one(got: list[str], want: set[str], nbytes: int) -> dict:
    rr = next((1.0 / (i + 1) for i, x in enumerate(got) if x in want), 0.0)
    top5 = got[:5]
    hit = len(set(top5) & want)
    p, r = (hit / len(top5) if top5 else 0.0), (hit / len(want) if want else 0.0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if p + r else 0.0
    return {"hit3": float(any(x in want for x in got[:3])), "mrr": rr, "recall10": len(set(got[:10]) & want) / len(want),
            "f1_5": f1, "f2_5": f2, "tokens": nbytes / 4}


def agg(rows: list[dict]) -> dict:
    if not rows:
        return {k: 0.0 for k in METRIC_KEYS} | {"n": 0}
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in METRIC_KEYS} | {"n": len(rows)}


def by_family(rows: list[dict]) -> dict:
    fams: dict[str, list] = {}
    for r in rows:
        fams.setdefault(r.get("family") or "-", []).append(r)
    return {f: agg(v) for f, v in sorted(fams.items())}


def better(a: dict, b: dict, gain: float) -> bool:
    if a["hit3"] > b["hit3"] + gain:
        return True
    if a["hit3"] < b["hit3"] - 1e-9:
        return False
    if a["f2_5"] > b["f2_5"] + gain:
        return True
    if a["f2_5"] < b["f2_5"] - 1e-9:
        return False
    return a["tokens"] < 0.9 * b["tokens"]


# ---- the climb -------------------------------------------------------------------------------------------------------

def run(svc, goal: str, samples, examples: list[dict], name: str | None = None, crit: dict | None = None,
        max_rounds: int = 8, out_dir: str | Path | None = None) -> dict:
    crit = crit or {}
    gain = float(crit.get("min_gain") or 0.005)
    apart = set(crit.get("apart_families") or [])  # e.g. ["use"]: real-use questions climbed on beside the rest
    t0 = time.time()
    rows = read_rows(samples)
    idf = id_field(rows)
    roles = field_roles(rows, idf)
    whole = next((f for f in ("card", "text", "body", "content") if f in roles["text"]), None)
    tiers = [f for f in roles["text"] if f != whole]
    qs = []
    for i, e in enumerate(examples):
        q = e.get("q") or e.get("query")
        want = e.get("expect") or e.get("relevant") or []
        if q and want:
            qs.append({"id": f"q{i + 1:03d}", "q": q, "expect": list(want), "inputs": e.get("inputs") or {},
                       "family": e.get("family") or "-", "held": heldout(q)})
    ids = {str(r[idf]) for r in rows}
    missing = sorted({w for x in qs for w in x["expect"] if w not in ids})
    if missing:
        raise ValueError(f"expected answers name rows that do not exist: {missing[:8]}")
    inputs = sorted({k for x in qs for k in x["inputs"]})
    filt = {i: f for i in inputs if (f := (crit.get("filters") or {}).get(i) or filter_for(i, rows, roles["facet"]))}
    # yes/no facets that (nearly) every right answer on the tuning questions shares: a fixed filter on one is a
    # decomposition choice the climb may try (the registry's runnable = true); read from tuning answers only
    by_id = {str(r[idf]): r for r in rows}
    tune_ans = [by_id[w] for x in qs if not x["held"] for w in x["expect"]]
    fixed = [f for f in roles["facet"] if tune_ans and all(isinstance(r.get(f), bool) for r in rows if r.get(f) is not None)
             and sum(r.get(f) is True for r in tune_ans) >= 0.97 * len(tune_ans)
             and sum(r.get(f) is True for r in rows) < len(rows)]
    ns_name = (name or "zero") + f"-{int(t0)}"
    rec: dict[str, Any] = {"goal": goal, "criteria": {**crit, "models": "none"}, "rows": len(rows), "id_field": idf,
                           "fixed_candidates": fixed,
                           "roles": roles, "filters": {k: list(v) for k, v in filt.items()},
                           "unmapped_inputs": sorted(set(inputs) - set(filt)), "questions": len(qs),
                           "heldout": sum(x["held"] for x in qs), "variants": [], "rounds": []}
    built: dict[str, Any] = {}

    def ns_for(cfg: dict):
        layout = cfg["child"] or "-"
        if layout not in built:
            n = f"{ns_name}-{len(built)}"
            # every text field indexed, so one namespace serves every arm set of this layout
            full = {**cfg, "arms": tuple((f, 1.0) for f in roles["text"] + ([cfg["child"]] if cfg["child"] else [])),
                    "filters": tuple(filt)}
            m = manifest(n, full, rows, idf, roles, filt, goal)
            bad = models_used(m)
            if bad:
                raise RuntimeError(f"models: none, and the layout uses {bad}")
            r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
            if not r.get("success", True) and r.get("errors"):
                raise RuntimeError(f"apply failed: {r['errors']}")
            built[layout] = svc.ns(n)
        return built[layout]

    def evaluate(cfg: dict, which: str) -> dict:
        m = manifest("x", cfg, rows, idf, roles, filt, goal, seed=False)
        bad = models_used(m)
        if bad:  # the criterion, enforced: a variant that would run a model is not run
            return {"config": key(cfg), "refused": bad}
        ns = ns_for(cfg)
        rname = "r" + hashlib.sha1(key(cfg).encode()).hexdigest()[:10]
        if ns.find("retrievers", rname) is None:
            body = m["retrievers"][0]
            svc.create_retriever(ns, {"retriever_name": rname, "collection_identifiers": body["collections"],
                                      "stages": body["stages"], "input_schema": body["input_schema"]})
        per = []
        for x in qs:
            if which != "all" and x["held"] != (which == "heldout"):
                continue
            inp = {"query": x["q"], **{k: v for k, v in x["inputs"].items() if k in cfg["filters"]}}
            res = svc.execute(ns, rname, {"inputs": inp})["documents"]
            docs = [{k: v for k, v in d.items() if not k.startswith("_") and k not in ("document_id", "collection_id",
                                                                                        "root_object_id", "source_object_id")} for d in res]
            got = [str(d.get(idf)) for d in docs]
            per.append({"id": x["id"], "family": x["family"], **score_one(got, set(x["expect"]), len(json.dumps(docs))),
                        "top3": got[:3]})
        out = {"config": key(cfg), "cfg": cfg, "summary": agg(per), "families": by_family(per), "per_query": per}
        if apart:  # two question sets, each must be watched on its own (a small set is lost in the mean)
            out["sets"] = {"main": agg([p for p in per if p["family"] not in apart]),
                           "apart": agg([p for p in per if p["family"] in apart])}
        return out

    def passes(r: dict, b: dict) -> bool:
        """Beats the best by the gain: on all questions, or, with sets apart, on either set without losing hit@3 on
        the other. The climb stops when no variant passes: under the gain on both sets."""
        if not apart:
            return better(r["summary"], b["summary"], gain)
        s, t = r["sets"], b["sets"]
        # the other set may not be better before the move (by the same test), or two sets' token tie-breaks undo
        # each other's moves round after round
        return any(better(s[x], t[x], gain) and s[y]["hit3"] >= t[y]["hit3"] - 1e-9 and not better(t[y], s[y], gain)
                   for x, y in (("main", "apart"), ("apart", "main")))

    base = baseline(tiers, whole)
    cur = evaluate(base, "tune")
    rec["baseline"] = {"config": cur["config"], "tune": cur["summary"]}
    rec["variants"].append({"round": 0, "config": cur["config"], "tune": cur["summary"]})
    best = cur
    for rnd in range(1, max_rounds + 1):
        cands = []
        for c in neighbors(best["cfg"], tiers + ([whole] if whole else []), roles["child"], list(filt), whole, fixed):
            r = evaluate(c, "tune")
            rec["variants"].append({"round": rnd, "config": r["config"], "cfg": _jsonable(c),
                                    **({"refused": r["refused"]} if "refused" in r else {"tune": r["summary"]})})
            if "refused" not in r:
                cands.append(r)
        # of the variants that beat the best by the gain (or match it on fewer tokens), the strongest
        passing = [r for r in cands if passes(r, best)]
        top = max(passing, key=lambda r: (r["summary"]["hit3"], r["summary"]["f2_5"], -r["summary"]["tokens"]), default=None)
        step = {"round": rnd, "tried": len(cands), "best_before": best["config"], "best_before_cfg": _jsonable(best["cfg"]),
                "best_tune_before": best["summary"], **({"best_sets_before": best["sets"]} if apart else {})}
        if top is None:
            step["stopped"] = (f"no variant gained {gain} hit@3 or F2@5 (or 10% fewer tokens at equal scores)"
                               + (f" on either set ({', '.join(sorted(apart))} apart)" if apart else ""))
            rec["rounds"].append(step)
            break
        step.update(chosen=top["config"], best_tune_after=top["summary"], **({"best_sets_after": top["sets"]} if apart else {}))
        rec["rounds"].append(step)
        best = top
    hb, hw = evaluate(base, "heldout"), evaluate(best["cfg"], "heldout")
    tb, tw = evaluate(base, "tune"), evaluate(best["cfg"], "tune")
    rec.update(winner=best["config"], winner_cfg=_jsonable(best["cfg"]), baseline_cfg=_jsonable(base),
               baseline_heldout=hb["summary"], winner_heldout=hw["summary"], baseline_tune=tb["summary"],
               winner_tune=tw["summary"], families_heldout={"baseline": hb["families"], "winner": hw["families"]},
               families_tune={"baseline": tb["families"], "winner": tw["families"]},
               winner_misses_heldout=[p for p in hw["per_query"] if not p["hit3"]],
               **({"sets_apart": sorted(apart),
                   "apart_per_query": [dict(p, held=h) for h, ev in ((False, tw), (True, hw)) for p in ev["per_query"]
                                       if p["family"] in apart],
                   "sets_heldout": {"baseline": hb["sets"], "winner": hw["sets"]},
                   "sets_tune": {"baseline": tb["sets"], "winner": tw["sets"]}} if apart else {}),
               seconds=round(time.time() - t0, 1))
    wm = manifest(name or "registry", best["cfg"], rows, idf, roles, filt, goal)
    rec["models_used"] = models_used(wm)
    rec["manifest"] = yaml.safe_dump(wm, sort_keys=False, allow_unicode=True)
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.yaml").write_text(rec["manifest"])
        (d / "iterations.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "manifest"}, indent=1) + "\n")
    return rec


def _jsonable(cfg: dict) -> dict:
    return {**cfg, "arms": [list(a) for a in cfg["arms"]], "filters": list(cfg["filters"]), "fixed": list(cfg.get("fixed") or ())}
