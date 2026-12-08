"""The registry's cards, built from Mixpeek's public discovery API for a retriever that runs no model.

Each model and retriever stage becomes one row of plain fields: structured facets an attribute filter can read
(category, modalities, licence, size, CPU, availability) and text tiers a BM25 search can weight apart (name, task,
use, limits, pairs, evidence, and the whole card). Nothing is embedded, so the collection is passthrough and a search
costs no inference.

    python3 registry/marketplace/catalog.py [--from DIR] [--out registry/marketplace/cards.jsonl]

--from reads models.json and stages.json saved from /v1/discovery/models?limit=500&view=full and /v1/discovery/stages;
without it they are fetched (the discovery API needs no key).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://api.mixpeek.com"
HERE = Path(__file__).resolve().parent

# Pairings the catalog states in words (a card's best_at or worst_at names the partner), each way round. Models wired
# into the same extractor pair too; those come from mixpeek_wiring below.
STATED = [
    ("model:multilingual-e5-large-instruct", "stage:feature_search", "exact keyword, id and number matches: pair E5 with BM25 (a lexical feature_search)"),
    ("model:clap-htsat-tiny", "model:whisper-large-v3-turbo", "speech content: use whisper + E5 beside CLAP"),
    ("model:clap-htsat-tiny", "model:whisper-1", "speech content: use whisper + E5 beside CLAP"),
    ("model:clap-htsat-tiny", "model:multilingual-e5-large-instruct", "speech content: use whisper + E5 beside CLAP"),
    ("model:grounding-dino-tiny", "model:siglip-base-patch16-224", "crop a photo to its logos, then score the crops with SigLIP base"),
    ("model:grounding-dino-tiny", "model:clip-vit-large-patch14", "crop a photo to its logos, then score the crops with CLIP L/14"),
    ("model:gemini-3-5-flash-lite", "stage:llm_enrich", "the default LLM of llm_enrich"),
    ("model:gemini-3-5-flash-lite", "stage:llm_filter", "the default LLM of llm_filter"),
    ("model:gemini-3-5-flash-lite", "stage:summarize", "the default LLM of summarize"),
    ("model:gpt-4o-mini", "stage:query_expand", "query_expand's default expansion model"),
    ("model:claude-sonnet-4-5", "stage:agentic_enrich", "agentic_enrich's default model"),
    ("model:typesafe-jev", "stage:rerank", "yes/no relevance probabilities for rerank"),
    ("model:typesafe-jev", "stage:classify", "label probabilities for classify"),
    ("model:bge-reranker-v2-m3", "stage:rerank", "the cross-encoder the rerank stage runs"),
    ("model:colbertv2-0", "stage:maxsim_rerank", "late-interaction MaxSim over its per-token vectors"),
    ("model:colqwen2-v1-0-merged", "stage:maxsim_rerank", "late-interaction MaxSim over its page vectors"),
]

BROAD = {"web_scraper@v1"}  # an extractor that can run any of its models on a page, so its models are not a pairing

MOD_WORDS = {"text": "text texts words sentences documents", "image": "image images photo photos picture pictures visual",
             "video": "video videos clips footage frames", "audio": "audio audios sound sounds speech podcast music",
             "document": "document documents pdf pdfs pages", "vector": "vector vectors embedding embeddings",
             "structured": "structured json fields"}
CAT_WORDS = {"embedding": "embedding embedder embed vectors similarity search retrieval",
             "detection": "detection detector detect locate objects boxes bounding",
             "segmentation": "segmentation segment masks pixel outlines",
             "generation": "generation llm vlm generate language model chat write fields answer questions",
             "video_qa": "video question answering qa understand what happens",
             "classification": "classification classifier classify labels tags moderation safety screening flag",
             "face": "face faces identity recognition people match", "transcription": "transcription transcribe speech to text asr spoken words",
             "reranking": "reranking reranker rerank cross-encoder precision"}


def _get(path: str):
    with urllib.request.urlopen(urllib.request.Request(API + path), timeout=120) as f:
        return json.loads(f.read())


def size_words(mb: float | None) -> str:
    if mb is None:
        return "hosted api no download"
    if mb < 100:
        return "tiny small lightweight under 100 MB"
    if mb < 500:
        return "small compact under 500 MB"
    if mb < 2000:
        return "medium size"
    return "large heavy"


def model_row(m: dict) -> dict:
    t, idn, f, run = m.get("task") or {}, m.get("identity") or {}, m.get("facets") or {}, m.get("run") or {}
    status = run.get("status") or f.get("status") or ""
    size = f.get("size_on_disk_mb") or run.get("size_on_disk_mb")
    gpus = f.get("num_gpus")
    api = status == "api"
    cpu_ok = bool(f.get("cpu_fallback")) and not api and not (isinstance(gpus, (int, float)) and gpus >= 1)
    mi, mo = t.get("modalities_in") or [], t.get("modalities_out") or []
    cat = t.get("category") or ""
    uses = [u if isinstance(u, str) else (u.get("id") or u.get("name") or "") for u in m.get("use_cases") or []]
    rec = m.get("recommended") or {}
    conds = "; ".join(f"{c.get('note') or ''}" for c in t.get("conditions") or [])
    lic = idn.get("license") or ""
    names = " ".join(dict.fromkeys(x for x in [idn.get("display_name"), m["id"], m["id"].replace("-", " "), idn.get("family"),
                                               (idn.get("hub_id") or "").split("/")[-1], idn.get("api_name")] if x))
    task = " ".join([cat, CAT_WORDS.get(cat, ""), "in: " + " ".join(MOD_WORDS.get(x, x) for x in mi),
                     "out: " + " ".join(MOD_WORDS.get(x, x) for x in mo), t.get("best_at") or ""])
    use = " ".join(uses + [u.replace("-", " ") for u in uses] + (rec.get("for") or []) + [rec.get("reason") or ""]
                   + (m.get("templates") or []))
    limits = " ".join([t.get("worst_at") or "", conds, size_words(size),
                       "runs on cpu" if cpu_ok else ("hosted api" if api else "needs gpu"),
                       f"license {lic} licensed {lic}", "commercial use allowed" if idn.get("commercial_use") else "non-commercial restricted license",
                       {"served": "served on mixpeek self-hosted open weights", "plugin": "plugin on mixpeek self-hosted open weights",
                        "api": "provider api hosted", "not_runnable": "not runnable on mixpeek today"}.get(status, status),
                       "formats: " + " ".join(f.get("formats") or [])])
    ev = (m.get("evidence") or {}).get("items") or []
    items = [f"{e.get('dataset')} {e.get('metric')} {e.get('score')}" for e in ev]
    evidence = "; ".join(items)[:2000]
    row = {"key": f"model:{m['id']}", "kind": "model", "subject_id": m["id"], "name": idn.get("display_name") or m["id"],
           "availability": status, "runnable": status != "not_runnable", "category": cat, "modalities_in": mi,
           "modalities_out": mo, "license": lic, "commercial_use": bool(idn.get("commercial_use")),
           "size_mb": float(size) if size else None, "params_m": f.get("params_millions"), "cpu_ok": cpu_ok,
           "recommended": bool(rec.get("value")), "summary": (t.get("best_at") or "").split(". ")[0][:200],
           "name_text": names, "task_text": task, "use_text": use, "limits_text": limits, "evidence_text": evidence, "evidence": items[:40]}
    return row


def params_text(schema: dict) -> str:
    """A stage's parameters in words: each name and the first sentence or two of its description."""
    out = []
    for k, v in ((schema or {}).get("properties") or {}).items():
        d = re.sub(r"\s+", " ", (v.get("description") or "")).replace("OPTIONAL.", "").replace("REQUIRED.", "").strip()
        first = " ".join(re.split(r"(?<=[.])\s", d)[:2])[:300]
        out.append(f"{k.replace('_', ' ')}: {first}")
    return " ".join(out)[:3000]


# What each stage does, in the words a caller uses (12-08). The discovery API gives a stage one terse line, so a question
# phrased as the job ("one hit per product", "per day", "second pass") found nothing to match. Written from each stage's
# description and parameters, before any held-out question was read.
STAGE_WORDS = {
    "api_call": "call an external http rest api webhook for each result and attach the response",
    "cross_compare": "compare match each result against a reference set of protected assets copyright infringement lookalikes",
    "json_transform": "reshape rename drop flatten fields template response format output shape smaller record",
    "rag_prepare": "prepare context for an llm prompt token budget chunk truncate pack documents",
    "external_reverse_image": "reverse image search on the web where else does this picture appear google lens",
    "sql_lookup": "join each result with rows from a sql database postgres mysql table lookup prices inventory",
    "traverse_edge": "follow relationships links edges between objects graph hop from one document to related ones",
    "unwind": "explode expand an array or list field into one result per element",
    "external_web_search": "web search results from the internet about each result exa fresh news",
    "agentic_enrich": "multi step reasoning agent with tools enriches each result taxonomy lookup",
    "classify": "classify label each result categories safe unsafe moderation sentiment",
    "code_execution": "run custom python code script sandbox on each result",
    "document_enrich": "join enrich with fields from documents in another collection lookup by id",
    "llm_enrich": "llm writes a new field per result extract summarize tag with a prompt",
    "subscribed_listing": "screen results against a marketplace listing you subscribe to",
    "taxonomy_enrich": "tag results with taxonomy labels categories hierarchy",
    "web_scrape": "fetch download the full page html text content of each url",
    "agent_search": "agent searches iteratively calling search and filter stages as tools multi turn",
    "attribute_filter": "filter restrict by metadata field value category brand customer date range equals where clause",
    "feature_search": "search query vector semantic similarity embeddings bm25 keyword lexical text image hybrid first stage",
    "llm_filter": "llm judges each result relevant or not and drops irrelevant ones",
    "query_expand": "rewrite the query into variations synonyms raise recall fuse results",
    "aggregate": "count sum average min max group totals statistics over matched results",
    "cluster": "group results into clusters topics themes by similarity",
    "deduplicate": "remove duplicates near duplicates collapse results that share the same field url hash",
    "group_by": "one result per document product video parent collapse chunks group by field top hit per group",
    "limit": "top n results truncate cap count offset pagination page",
    "moment_group": "merge adjacent video segments clips into moments time ranges intervals",
    "sample": "random sample stratified subset of results",
    "score_threshold": "drop results below a minimum score cutoff confidence threshold",
    "summarize": "llm writes one summary answer from all retrieved results",
    "temporal": "time series per day per week per month trend histogram counts over time by date",
    "sort_attribute": "sort order by a field price date newest oldest ascending descending",
    "maxsim_rerank": "late interaction colbert multi vector maxsim rerank per token page vectors",
    "mmr": "diversify results maximal marginal relevance less redundancy variety",
    "sort_relevance": "sort by relevance score descending",
    "rerank": "rerank second pass precision cross encoder reorder top candidates",
    "score_normalize": "normalize scores to a common range min max z score before fusing",
}


def stage_row(s: dict) -> dict:
    uses = [u if isinstance(u, str) else json.dumps(u) for u in s.get("common_use_cases") or []]
    sid = s["stage_id"]
    return {"key": f"stage:{sid}", "kind": "stage", "subject_id": sid, "name": sid, "availability": "stage", "runnable": True,
            "category": s.get("category") or "", "modalities_in": [], "modalities_out": [], "license": "", "commercial_use": True,
            "size_mb": None, "params_m": None, "cpu_ok": True, "recommended": False,
            "summary": (s.get("description") or "")[:200], "name_text": f"{sid} {sid.replace('_', ' ')} stage",
            "task_text": f"retriever stage {s.get('category') or ''} {s.get('description') or ''} {STAGE_WORDS.get(sid, '')}",
            "use_text": " ".join(uses),
            "limits_text": "", "evidence_text": "", "evidence": [], "params_text": params_text(s.get("parameter_schema") or {})}


def pairs(models: list[dict], rows: dict[str, dict]) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, dict[str, str]] = defaultdict(dict)
    wired = defaultdict(set)
    for m in models:
        for e in (m.get("mixpeek_wiring") or {}).get("extractors") or []:
            if e.get("extractor"):
                wired[e["extractor"]].add(f"model:{m['id']}")
    for ex, ks in wired.items():
        if ex in BROAD:
            continue
        for a in ks:
            for b in ks - {a}:
                # two models of one category in one extractor are alternatives (E5 or MiniLM), not partners
                if rows[a]["category"] != rows[b]["category"]:
                    out[a].setdefault(b, f"both run in {ex}")
    for a, b, why in STATED:
        if a in rows and b in rows:
            out[a][b] = why
            out[b][a] = why
    return {k: sorted(v.items()) for k, v in out.items()}


def build(models: list[dict], stages: list[dict], evidence: list[dict] | None = None) -> list[dict]:
    """evidence: minipeek's measured runs (the registry's evidence bucket, written by minipeek.registry.record and the
    matrix), each {kind, subject_id, dataset_id, metric, value, baseline, won}. They become wins, losses and runs on
    the card, and a sentence its search reads, so a goal about product photos finds the model that won on them."""
    rows = {r["key"]: r for r in [model_row(m) for m in models] + [stage_row(s) for s in stages]}
    pr = pairs(models, rows)
    ev: dict[str, list[dict]] = defaultdict(list)
    for e in evidence or []:
        ev[f"{e.get('kind')}:{e.get('subject_id')}"].append(e)
    for k, r in rows.items():
        ps = pr.get(k, [])
        r["pairs"] = [p for p, _ in ps]
        r["pairs_text"] = "; ".join(f"pairs with {rows[p]['name']} ({p.split(':', 1)[1]}): {why}" for p, why in ps)
        r.setdefault("params_text", "")
        mine = ev.get(k, [])
        won = sorted({str(e.get("dataset_id")) for e in mine if e.get("won")})
        r.update(runs=len(mine), wins=sum(bool(e.get("won")) for e in mine), losses=sum(not e.get("won") for e in mine))
        measured = (f"Measured by minipeek: won over round 0 on {len(won)} of {len(mine)} runs" + (f" ({', '.join(won)})" if won else "")
                    + "." if mine else "")
        r["card"] = " ".join(x for x in [r["name_text"], r["task_text"], r["use_text"], r["limits_text"], r["pairs_text"],
                                          r["evidence_text"], measured, r["params_text"]] if x)[:8000]
        r["registry_hash"] = hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return list(rows.values())


def registry_evidence(api: str = API, ns: str = "model-registry") -> list[dict]:
    """minipeek's measured runs, from the registry's evidence bucket (MIXPEEK_REGISTRY_KEY; none without it)."""
    import os

    key = os.environ.get("MIXPEEK_REGISTRY_KEY")
    if not key:
        return []
    r = urllib.request.Request(f"{api}/v1/buckets/evidence/objects/list", method="POST", data=json.dumps({"limit": 1000}).encode(),
                               headers={"Authorization": f"Bearer {key}", "X-Namespace": ns, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f:
        return [o for o in json.loads(f.read()).get("results") or [] if o.get("subject_id") and o.get("delta") is not None]


def load(src: str | None) -> tuple[list[dict], list[dict]]:
    if src:
        p = Path(src)
        return json.loads((p / "models.json").read_text())["models"], json.loads((p / "stages.json").read_text())
    return _get("/v1/discovery/models?limit=500&view=full")["models"], _get("/v1/discovery/stages")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src")
    ap.add_argument("--out", default=str(HERE / "cards.jsonl"))
    ap.add_argument("--evidence", help="a JSON file of evidence rows; default: the registry's evidence bucket when "
                                       "MIXPEEK_REGISTRY_KEY is set")
    a = ap.parse_args(argv)
    models, stages = load(a.src)
    ev = json.loads(Path(a.evidence).read_text()) if a.evidence else registry_evidence()
    rows = build(models, stages, ev)
    Path(a.out).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{len(rows)} cards ({len(models)} models, {len(stages)} stages) -> {a.out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
