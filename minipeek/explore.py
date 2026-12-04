"""From a goal and a few sample files to a measured decomposition, in one call.

    minipeek explore "find product photos by describing them" ./samples [--example "a red sofa => sofa1.jpg"]

explore() does what a person would do by hand with the rest of minipeek:

1. Read the samples: text files (.txt, .md), images, videos, and rows (.jsonl, .json, .csv) whose fields hold text or
   point at an image or video file. A file's sidecar (same name, .txt or .json) becomes its title and description.
2. Build the decompositions worth comparing for what it found: one layer per modality as the baseline, then one change
   at a time (another text model, captions beside images, videos cut into 5 s segments or at scene changes, two video
   layers fused). Each is a namespace manifest Mixpeek applies unchanged.
3. Apply each to a fresh namespace and score it on the examples (a search and the files it should find), measuring
   apply time, CPU, query latency, documents and bytes on disk. With no examples, each sample's own words become its
   query: a self-check that ranks decompositions, flagged as such.
4. Keep the best by F2, tune its retriever when there are 6 or more examples, and confirm on a held-out third when
   there are 9 or more. The winner is saved as the namespace `name`, the experiment as experiments/<id>.json, and the
   UI's Experiments page shows all of it.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import events
from .evaluate import evaluate, heldout_ids, tune

TEXT_EXT = {".txt", ".md"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
ROW_EXT = {".jsonl", ".json", ".csv"}
E5 = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
MINILM = "mixpeek://text_extractor@v1/all_minilm_l6_v2_v1"
SIGLIP = "mixpeek://image_extractor@v1/google_siglip_base_v1"
MM = "mixpeek://multimodal_extractor@v1/vertex_multimodal_embedding"
EXAMPLE_FILES = {"examples.json", "queries.json", "labels.json", "examples.jsonl", "queries.jsonl"}
TEXT_FIELDS = ("text", "body", "content", "description", "caption", "summary", "title", "name", "label")


def slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n].strip("-") or "explore"


# ---- 1. samples -------------------------------------------------------------------------------------------------------

def _sidecar(p: Path) -> dict:
    for ext in (".json", ".txt", ".md"):
        s = p.with_suffix(ext)
        if s.exists() and s != p:
            if ext == ".json":
                try:
                    d = json.loads(s.read_text())
                    return d if isinstance(d, dict) else {}
                except ValueError:
                    return {}
            return {"description": s.read_text(errors="replace").strip()[:4000]}
    return {}


def _rows(p: Path) -> list[dict]:
    if p.suffix == ".csv":
        return list(csv.DictReader(p.open(newline="", encoding="utf-8", errors="replace")))
    txt = p.read_text(errors="replace")
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in txt.splitlines() if x.strip()]
    d = json.loads(txt)
    if isinstance(d, dict):
        d = next((v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict)), [d])
    return [x for x in d if isinstance(x, dict)]


def _flat_text(row: dict) -> str:
    parts = []
    for k, v in row.items():
        if k.lower() in ("id", "source", "sku", "uuid", "_id") or k.lower().endswith("_id"):
            continue
        if isinstance(v, str) and v and not re.match(r"^(https?://|/|\./)", v) and len(v) < 4000:
            parts.append(v if k in TEXT_FIELDS else f"{k.replace('_', ' ')}: {v}")
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("id",):
            parts.append(f"{k.replace('_', ' ')}: {v}")
        elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            parts.append(f"{k.replace('_', ' ')}: {', '.join(v)}")
    return ". ".join(parts)[:4000]


def read_samples(samples: str | list[str]) -> dict[str, list[dict]]:
    """{"texts": [...], "images": [...], "videos": [...]}, each object with source, title, and text or a file."""
    paths: list[Path] = []
    for s in [samples] if isinstance(samples, str) else samples:
        p = Path(os.path.expanduser(str(s))).resolve()
        if p.is_dir():
            paths += sorted(x for x in p.rglob("*") if x.is_file() and not x.name.startswith("."))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(f"no sample at {p}")
    paths = [p for p in paths if p.name.lower() not in EXAMPLE_FILES]
    referenced: set[Path] = set()  # media a row points at is read through its row, not again on its own
    for p in paths:
        if p.suffix.lower() in ROW_EXT:
            try:
                for r in _rows(p):
                    for v in r.values():
                        if isinstance(v, str) and Path(v.split("?")[0]).suffix.lower() in IMAGE_EXT | VIDEO_EXT \
                                and not re.match(r"^https?://", v):
                            referenced.add((p.parent / v).resolve() if not Path(v).is_absolute() else Path(v).resolve())
            except (ValueError, csv.Error):
                pass
    paths = [p for p in paths if p not in referenced]
    media = {p for p in paths if p.suffix.lower() in IMAGE_EXT | VIDEO_EXT}
    sidecars = {m.with_suffix(e) for m in media for e in (".json", ".txt", ".md")}
    out: dict[str, list[dict]] = {"texts": [], "images": [], "videos": []}
    seen: set[str] = set()

    def source(name: str) -> str:
        base, i = name, 2
        while name in seen:
            name, i = f"{base}-{i}", i + 1
        seen.add(name)
        return name

    for p in paths:
        ext = p.suffix.lower()
        if p in sidecars:
            continue
        if ext in IMAGE_EXT | VIDEO_EXT:
            meta = _sidecar(p)
            title = str(meta.get("title") or meta.get("name") or p.stem.replace("_", " ").replace("-", " "))
            desc = str(meta.get("description") or meta.get("caption") or _flat_text({k: v for k, v in meta.items() if k not in ("title", "name")}))
            out["images" if ext in IMAGE_EXT else "videos"].append(
                {"source": source(p.name), "title": title, "description": desc, "file": str(p)})
        elif ext in TEXT_EXT:
            body = p.read_text(errors="replace").strip()
            if body:
                out["texts"].append({"source": source(p.name), "title": body.splitlines()[0][:120], "text": body[:20000]})
        elif ext in ROW_EXT:
            try:
                rows = _rows(p)
            except (ValueError, csv.Error):
                continue
            for i, r in enumerate(rows):
                rid = str(r.get("id") or r.get("source") or r.get("name") or r.get("sku") or f"{p.stem}-{i + 1}")
                ref = next((str(v) for v in r.values() if isinstance(v, str)
                            and Path(v.split("?")[0]).suffix.lower() in IMAGE_EXT | VIDEO_EXT), None)
                if ref and not re.match(r"^https?://", ref) and not Path(ref).is_absolute():
                    ref = str((p.parent / ref).resolve())
                text = _flat_text({k: v for k, v in r.items() if str(v) != ref})
                title = str(r.get("title") or r.get("name") or text[:80])
                if ref:
                    kind = "images" if Path(ref.split("?")[0]).suffix.lower() in IMAGE_EXT else "videos"
                    out[kind].append({"source": source(rid), "title": title, "description": text, "file": ref})
                elif text:
                    out["texts"].append({"source": source(rid), "title": title, "text": text})
    return {k: v for k, v in out.items() if v}


# ---- 2. decompositions ------------------------------------------------------------------------------------------------

def _layer(name, bucket, extractor, inputs, feature_uri, params=None, model=None):
    fe = {"feature_extractor_name": extractor, "version": "v1", "input_mappings": inputs,
          "field_passthrough": [{"source_path": "source"}, {"source_path": "title"}]}
    if params or model:
        fe["parameters"] = {**(params or {}), **({"model": model} if model else {})}
    return {"name": name, "bucket": bucket, "fe": fe, "uri": feature_uri}


SPLITS = {"whole": {"split_method": "whole"}, "2s": {"split_method": "time", "time_split_interval": 2},
          "5s": {"split_method": "time", "time_split_interval": 5}, "10s": {"split_method": "time", "time_split_interval": 10},
          "scenes": {"split_method": "scene", "scene_detection_threshold": 0.3}}


def baseline_config(objs) -> dict:
    return {"text_model": "e5", "captions": False, "video": ("whole",), "fusion": "rrf"}


STOP = set("a an the and or of for to in on by with my our their your i we me us it its is are be find search help "
           "users user people shoppers want wants need needs from that this those these them describing describe "
           "describes looking look so can when what which who".split())


def short_name(goal: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", goal.lower()) if w not in STOP]
    return slug("-".join(words[:4]) or goal)


def config_key(cfg: dict) -> str:
    parts = []
    if cfg["text_model"] != "e5":
        parts.append(cfg["text_model"])
    if cfg["captions"]:
        parts.append("captions")
    if tuple(cfg["video"]) != ("whole",):
        parts.append("video-" + "+".join(cfg["video"]))
    if cfg["fusion"] != "rrf" and cfg.get("_layers", 2) > 1:
        parts.append(cfg["fusion"])
    return "+".join(parts) or "baseline"


def describe(cfg: dict, objs) -> str:
    bits = []
    if "texts" in objs:
        bits.append(f"text with {'e5' if cfg['text_model'] == 'e5' else 'MiniLM'}")
    if "images" in objs:
        bits.append("images with SigLIP" + (" plus their own words" if cfg["captions"] else ""))
    if "videos" in objs:
        bits.append("videos as " + " and ".join({"whole": "whole videos", "scenes": "scenes"}.get(v, v + " segments") for v in cfg["video"])
                    + (" plus their own words" if cfg["captions"] else ""))
    return "; ".join(bits) + (f"; layers fused by {cfg['fusion']}" if cfg["fusion"] != "rrf" else "")


def layers_for(cfg: dict, objs) -> list[dict]:
    out = []
    if "texts" in objs:
        if cfg["text_model"] == "e5":
            out.append(_layer("text_e5", "texts", "text_extractor", {"text": "text"}, E5))
        else:
            out.append(_layer("text_minilm", "texts", "text_extractor", {"text": "text"}, MINILM, model="all_minilm_l6_v2_v1"))
    if "images" in objs:
        out.append(_layer("image_siglip", "images", "image_extractor", {"image": "image"}, SIGLIP))
        if cfg["captions"]:
            out.append(_layer("image_words", "images", "text_extractor", {"text": "description"}, E5))
    if "videos" in objs:
        for v in cfg["video"]:
            out.append(_layer(f"video_{v}", "videos", "multimodal_extractor", {"video": "video"}, MM,
                              {**SPLITS[v], "run_multimodal_embedding": True}))
        if cfg["captions"]:
            out.append(_layer("video_words", "videos", "text_extractor", {"text": "description"}, E5))
    return out


def neighbors(cfg: dict, objs) -> list[dict]:
    """Every config one change away: the text model, the samples' own words, the video cut, the fusion."""
    has_words = any(o.get("description") for o in objs.get("images", []) + objs.get("videos", []))
    out = []
    if "texts" in objs:
        out.append({**cfg, "text_model": "minilm" if cfg["text_model"] == "e5" else "e5"})
    if has_words:
        out.append({**cfg, "captions": not cfg["captions"]})
    if "videos" in objs:
        cur = tuple(cfg["video"])
        for v in SPLITS:
            if v not in cur:
                out.append({**cfg, "video": (v,)})               # replace the cut
                if len(cur) < 2:
                    out.append({**cfg, "video": cur + (v,)})     # add a second layer of cuts
        if len(cur) > 1:
            for v in cur:
                out.append({**cfg, "video": tuple(x for x in cur if x != v)})
    if len(layers_for(cfg, objs)) > 1:
        for f in ("rrf", "max", "dbsf"):
            if f != cfg["fusion"]:
                out.append({**cfg, "fusion": f})
    return out


def manifest(ns: str, objs: dict[str, list[dict]], variant: dict, k: int, goal: str) -> str:
    props = {"texts": {"text": {"type": "text", "required": True}},
             "images": {"image": {"type": "image", "required": True}, "description": {"type": "text"}},
             "videos": {"video": {"type": "video", "required": True}, "description": {"type": "text"}}}
    used = sorted({l["bucket"] for l in variant["layers"]})
    m: dict[str, Any] = {
        "version": "1.0", "metadata": {"name": ns, "description": goal[:200]},
        "parameters": [{"name": "namespace", "type": "string", "default": ns}],
        "namespaces": [{"name": "${{ params.namespace }}", "description": goal[:200],
                        "feature_extractors": [{"name": n, "version": "v1"} for n in sorted({l["fe"]["feature_extractor_name"] for l in variant["layers"]})]}],
        "buckets": [{"name": b, "namespace": "${{ params.namespace }}",
                     "schema": {"properties": {**props[b], "source": {"type": "string", "required": True}, "title": {"type": "string"}}},
                     "unique_key": {"fields": ["source"], "default_policy": "upsert"}} for b in used],
        "collections": [{"name": l["name"], "namespace": "${{ params.namespace }}", "source": {"type": "bucket", "bucket": l["bucket"]},
                         "feature_extractor": l["fe"]} for l in variant["layers"]],
        "retrievers": [{
            "name": "search", "namespace": "${{ params.namespace }}", "description": f"{goal[:150]} (each sample once)",
            "collections": [l["name"] for l in variant["layers"]],
            "input_schema": {"query": {"type": "text", "required": True}},
            "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                        "parameters": {"searches": [{"feature_uri": l["uri"], "collection_identifiers": [l["name"]],
                                                     "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50}
                                                    for l in variant["layers"]],
                                       "fusion": variant.get("fusion", "rrf"), "final_top_k": 50}},
                       {"stage_name": "each_sample_once", "stage_id": "group_by", "stage_type": "reduce",
                        "parameters": {"group_by_field": "source", "max_per_group": 1, "output_mode": "first"}},
                       {"stage_name": "top", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": k}}]}],
        "seed": [],
    }
    for b in used:
        objs_b = []
        for o in objs[b]:
            row = {"source": o["source"], "title": o["title"]}
            if b == "texts":
                row["texts"] = {"text": o["text"]}
            else:
                row["blobs"] = {"image" if b == "images" else "video": o["file"]}
                if o.get("description"):
                    row["texts"] = {"description": o["description"]}
            objs_b.append(row)
        m["seed"].append({"bucket": b, "objects": objs_b})
    return yaml.safe_dump(m, sort_keys=False, allow_unicode=True)


# ---- 3. examples ------------------------------------------------------------------------------------------------------

def _match(want: str, sources: list[str]) -> str | None:
    w = want.strip().lower()
    for s in sources:
        if s.lower() == w:
            return s
    for s in sources:
        if Path(s).stem.lower() == Path(w).stem.lower():
            return s
    hits = [s for s in sources if w and w in s.lower()]
    return hits[0] if len(hits) == 1 else None


def parse_example(e: str | dict) -> dict:
    """{"query": ..., "expect": [...]} from a dict, or from "a red sofa => sofa1.jpg, sofa2.jpg"."""
    if isinstance(e, dict):
        exp = e.get("expect") or e.get("expected") or e.get("relevant") or e.get("files") or []
        return {"query": str(e.get("query") or e.get("q") or ""), "expect": [exp] if isinstance(exp, str) else list(exp)}
    q, _, rest = str(e).partition("=>")
    return {"query": q.strip(), "expect": [x.strip() for x in re.split(r"[,;]", rest) if x.strip()]}


def load_examples(examples, samples) -> list | None:
    """Examples as given (a list, or a path to a JSON/JSONL file), or the samples folder's own examples.json."""
    if isinstance(examples, str):
        p = Path(os.path.expanduser(examples))
        if not p.exists():
            raise FileNotFoundError(f"no examples file at {p}")
        examples = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.suffix == ".jsonl" else json.loads(p.read_text())
        if isinstance(examples, dict):  # a Mixpeek evaluation dataset
            examples = [{"query": (q.get("query_input") or {}).get("query") or q.get("query"),
                         "expect": q.get("relevant_documents") or q.get("expect") or []} for q in examples.get("queries", [])]
        return examples
    if examples:
        return examples
    for s in [samples] if isinstance(samples, str) else samples:
        d = Path(os.path.expanduser(str(s)))
        d = d if d.is_dir() else d.parent  # a file's examples sit beside it
        for n in sorted(EXAMPLE_FILES):
            if (d / n).exists():
                return load_examples(str(d / n), samples)
    return None


def labels(objs, examples, name) -> tuple[dict, list[str], bool]:
    sources = [o["source"] for v in objs.values() for o in v]
    warn: list[str] = []
    qs = []
    if examples:
        for i, e in enumerate(parse_example(x) for x in examples):
            rel = []
            for w in e["expect"]:
                m = _match(w, sources)
                if m:
                    rel.append(m)
                else:
                    warn.append(f"example {i + 1}: no sample matches {w!r}")
            if e["query"]:
                qs.append({"query_id": f"q{i + 1:02d}", "query_input": {"query": e["query"]}, "relevant_documents": rel,
                           "family": "example"})
        self_check = False
    else:  # each sample's own words, as a stand-in query for itself
        for i, (kind, v) in enumerate((k, o) for k, vs in objs.items() for o in vs):
            words = (v.get("description") or v.get("text") or v.get("title") or "").split()
            if len(words) >= 3:
                qs.append({"query_id": f"s{i + 1:03d}", "query_input": {"query": " ".join(words[:8])},
                           "relevant_documents": [v["source"]], "family": kind})
        self_check = True
    return {"dataset_name": name, "relevance_field": "source", "queries": qs}, warn, self_check


# ---- 4. run ----------------------------------------------------------------------------------------------------------

def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def explore(svc, goal: str, samples: str | list[str], examples: list | None = None, name: str | None = None,
            k: int = 5, min_gain: float = 0.005, max_rounds: int = 6) -> dict:
    t0 = time.time()
    name = slug(name) if name else short_name(goal)
    ex_source = examples if isinstance(examples, str) else ("given in the call" if examples else None)
    examples = load_examples(examples, samples)
    if examples and ex_source is None:
        dirs = [Path(os.path.expanduser(str(s0))) for s0 in ([samples] if isinstance(samples, str) else samples)]
        dirs = [x if x.is_dir() else x.parent for x in dirs]
        ex_source = next((str(x / n0) for x in dirs for n0 in sorted(EXAMPLE_FILES) if (x / n0).exists()), "given in the call")
    objs = read_samples(samples)
    if not objs:
        raise ValueError(f"no usable samples in {samples}: give text files, images, videos, or rows (.jsonl, .json, .csv)")
    n_obj = sum(len(v) for v in objs.values())
    k = max(1, min(k, n_obj))
    ds, warn, self_check = labels(objs, examples, name)
    if not ds["queries"]:
        raise ValueError("no queries to score with: give examples (a search and the files it should find)")
    by_src = {o["source"]: (o.get("description") or o.get("text") or o.get("title") or "") for v in objs.values() for o in v}
    ov = []
    for q in ds["queries"]:
        if q["relevant_documents"] and not self_check:
            qw = set(re.findall(r"[a-z0-9]+", q["query_input"]["query"].lower())) - STOP
            dw = set(re.findall(r"[a-z0-9]+", " ".join(by_src.get(r, "") for r in q["relevant_documents"]).lower()))
            if qw:
                ov.append(len(qw & dw) / len(qw))
    exp_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    rec: dict[str, Any] = {"id": exp_id, "goal": goal, "name": name, "k": k, "created_at": time.time(),
                           "samples": {kk: len(v) for kk, v in objs.items()},
                           "sample_list": {kk: [o["source"] for o in v][:200] for kk, v in objs.items()},
                           "queries": len(ds["queries"]), "self_check": self_check, "warnings": warn,
                           "examples_from": ex_source, "no_answer_queries": sum(1 for q in ds["queries"] if not q["relevant_documents"]),
                           "word_overlap": round(sum(ov) / len(ov), 3) if ov else None,
                           "described": {kk: sum(1 for o in v if o.get("description") or o.get("text")) for kk, v in objs.items()},
                           "embedder": None, "variants": [], "status": "running"}
    exp_dir = svc.store.root / "experiments"
    exp_dir.mkdir(exist_ok=True)

    def save():
        (exp_dir / f"{exp_id}.json").write_text(json.dumps(rec, indent=1, default=str))

    save()
    events.emit("explore", name, phase="start", experiment=exp_id, goal=goal, samples=rec["samples"], queries=len(ds["queries"]))
    held = heldout_ids(name, [q["query_id"] for q in ds["queries"]]) if len(ds["queries"]) >= 9 else set()
    tuning = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] not in held]}
    texts: dict[str, str] = {}
    scored: dict[str, dict] = {}

    def run_variant(cfg: dict, rnd: int) -> dict:
        if len(layers_for(cfg, objs)) < 2:
            cfg = {**cfg, "fusion": "rrf"}
        key = config_key(cfg)
        if key in scored:
            return scored[key]
        variant = {"id": key, "layers": layers_for(cfg, objs), "fusion": cfg["fusion"]}
        vns = f"{name}--{slug(key, 30)}"
        if svc.store.find_namespace(vns):
            svc.store.delete_namespace(vns)
        text = manifest(vns, objs, variant, k, goal)
        texts[key] = text
        row: dict[str, Any] = {"id": key, "round": rnd, "why": describe(cfg, objs), "config": cfg,
                               "layers": [l["name"] for l in variant["layers"]], "namespace": vns}
        c0, w0 = time.process_time(), time.time()
        try:
            r = svc.apply_manifest(text)
            row["apply_s"] = round(time.time() - w0, 2)
            row["cpu_s"] = round(time.process_time() - c0, 2)
            if r.get("failed_count"):
                raise RuntimeError("; ".join(str(x.get("error")) for x in r.get("resources", []) if x.get("status") == "failed")[:500])
            ns = svc.ns(vns)
            row["documents"] = {c["collection_name"]: len(ns.rows("collections", c["collection_id"])) for c in ns.list("collections")}
            docs = [d for c in ns.list("collections") for d in ns.rows("collections", c["collection_id"])]
            rec["embedder"] = rec["embedder"] or sorted({(d.get("_internal") or {}).get("embedder") for d in docs if (d.get("_internal") or {}).get("embedder")})
            e = evaluate(svc, ns, "search", tuning, k, None)
            row["score"] = {m: round(e["overall"].get(m, 0.0), 4) for m in ("f1", "f2", "precision", "recall", "ndcg10")}
            row["query_ms"] = round(sum(q["ms"] for q in e["queries"]) / max(1, len(e["queries"])), 2)
            row["store_bytes"] = _du(svc.store.plane.prefix(ns.id))
            row["peak_rss_mb"] = _rss_mb()
        except Exception as ex:  # a variant that fails is recorded, never dropped
            row["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
        if svc.store.find_namespace(vns):  # scaffolding: the vectors stay cached, so the winner rebuilds in a moment
            svc.store.delete_namespace(vns)
        scored[key] = row
        rec["variants"].append(row)
        return row

    def better(a: dict, b: dict | None) -> bool:
        if b is None or "score" not in b:
            return "score" in a
        if "score" not in a:
            return False
        return (a["score"]["f2"], a["score"]["f1"], a["score"]["ndcg10"], -len(a["layers"])) > \
               (b["score"]["f2"], b["score"]["f1"], b["score"]["ndcg10"], -len(b["layers"]))

    cfg = baseline_config(objs)
    best = run_variant(cfg, 0)
    base = best
    rec["rounds"] = [{"round": 0, "best": best["id"], "f2": (best.get("score") or {}).get("f2"), "f1": (best.get("score") or {}).get("f1")}]
    events.emit("explore", name, phase="variant", experiment=exp_id, round=0, variant=best["id"], f2=(best.get("score") or {}).get("f2"), best=True)
    save()
    rnd = 0
    while rnd < max_rounds:
        rnd += 1
        round_best = None
        for nb in neighbors(cfg, objs):
            if len(layers_for(nb, objs)) < 2:
                nb = {**nb, "fusion": "rrf"}
            if config_key(nb) in scored:
                continue
            row = run_variant(nb, rnd)
            events.emit("explore", name, phase="variant", experiment=exp_id, round=rnd, variant=row["id"],
                        f2=(row.get("score") or {}).get("f2"), error=row.get("error"))
            save()
            if better(row, round_best):
                round_best = row
        gain = (round_best["score"]["f2"] - best["score"]["f2"]) if round_best and "score" in round_best and "score" in best else 0.0
        gain_f1 = (round_best["score"]["f1"] - best["score"]["f1"]) if round_best and "score" in round_best and "score" in best else 0.0
        improved = round_best is not None and (gain >= min_gain or (abs(gain) < 1e-9 and gain_f1 >= min_gain))
        rec["rounds"].append({"round": rnd, "best": round_best["id"] if round_best else None,
                              "f2": (round_best or {}).get("score", {}).get("f2"), "f1": (round_best or {}).get("score", {}).get("f1"),
                              "gain_f2": round(gain, 4), "kept": improved})
        if not improved:
            rec["stopped"] = (f"round {rnd}: the best change gained {gain:+.3f} F2 and {gain_f1:+.3f} F1, under {min_gain}"
                              if round_best else f"round {rnd}: nothing left to try")
            break
        best, cfg = round_best, round_best["config"]
        events.emit("explore", name, phase="variant", experiment=exp_id, round=rnd, variant=best["id"], f2=best["score"]["f2"], best=True)
        save()
    else:
        rec["stopped"] = f"{max_rounds} rounds"
    ok = [r for r in rec["variants"] if "score" in r]
    if not ok:
        rec["status"] = "failed"
        save()
        raise RuntimeError("every decomposition failed: " + "; ".join(r.get("error", "") for r in rec["variants"])[:800])
    base = base if "score" in base else best
    rec["winner"] = best["id"]
    # the winner becomes the namespace `name`: vectors are cached, so this is quick
    if svc.store.find_namespace(name):
        svc.store.delete_namespace(name)
    final_text = texts[best["id"]].replace(f"default: {best['namespace']}", f"default: {name}", 1).replace(
        f"name: {best['namespace']}", f"name: {name}", 1)
    svc.apply_manifest(final_text)
    ns = svc.ns(name)
    retr = "search"
    if len(tuning["queries"]) >= 6:
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            t = tune(svc, ns, "search", ds, k, 2)
        rec["tune"] = {kk: t.get(kk) for kk in ("picked", "accepted", "heldout", "worse_families")}
        if t.get("accepted"):
            svc.create_retriever(ns, {**t["body"], "retriever_name": "search_tuned",
                                      "description": f"search, tuned by minipeek explore ({t['picked']})"})
            retr = "search_tuned"
    if held:
        hds = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] in held]}
        bns = f"{name}--baseline-check"
        if svc.store.find_namespace(bns):
            svc.store.delete_namespace(bns)
        svc.apply_manifest(texts[base["id"]].replace(f"default: {base['namespace']}", f"default: {bns}", 1))
        hb = evaluate(svc, svc.ns(bns), "search", hds, k, None)["overall"]
        svc.store.delete_namespace(bns)
        hw = evaluate(svc, ns, retr, hds, k, None)["overall"]
        rec["heldout"] = {"queries": len(hds["queries"]), "baseline_f2": round(hb["f2"], 4), "winner_f2": round(hw["f2"], 4),
                          "passed": hw["f2"] >= hb["f2"]}
    # per-query view of the winner, for the UI
    per = evaluate(svc, ns, retr, tuning, k, None)
    tops = []
    for q in ds["queries"]:
        res = svc.execute(ns, retr, {"inputs": q["query_input"]})["documents"]
        tops.append({"query": q["query_input"]["query"], "expect": q["relevant_documents"],
                     "got": [d.get("source") for d in res][:k],
                     "heldout": q["query_id"] in held})
    rec["winner_queries"] = tops
    rec["winner_score"] = {m: round(per["overall"].get(m, 0.0), 4) for m in ("f1", "f2", "precision", "recall", "ndcg10")}
    rec["retriever"] = retr
    rec["namespace"] = name
    rec["manifest"] = svc.export_manifest(ns, seed=False)
    mpath = exp_dir / f"{exp_id}.manifest.yaml"
    mpath.write_text(rec["manifest"])
    rec["manifest_path"] = str(mpath)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["peak_rss_mb"] = _rss_mb()
    rec["status"] = "done"
    save()
    events.emit("explore", name, phase="done", experiment=exp_id, winner=best["id"], f2=best["score"]["f2"],
                seconds=rec["seconds"])
    return rec


def summary(rec: dict, url: str = "http://127.0.0.1:8088") -> str:
    """What an agent tells the user: the table, the winner, and where to look."""
    lines = [f"Goal: {rec['goal']}",
             f"Samples: " + ", ".join(f"{v} {k}" for k, v in rec["samples"].items()) + f"; {rec['queries']} "
             + ("self-check queries (no examples given: each sample's own words; add examples for a real measure)" if rec["self_check"] else "example queries"),
             (f"Examples from {rec.get('examples_from')}: {rec['queries']} searches, {rec.get('no_answer_queries', 0)} of them expect nothing"
              + (f"; on average {rec['word_overlap']:.0%} of a search's words appear in its right files' text "
                 "(high means the examples reuse the descriptions' wording and flatter text layers)" if rec.get("word_overlap") is not None else "")
              + ". Samples with their own text: " + ", ".join(f"{v} of {rec['samples'][kk]} {kk}" for kk, v in (rec.get("described") or {}).items()) + "."
              if not rec["self_check"] else ""),
             "", f"Every decomposition tried, scored on the {rec['queries'] - (rec.get('heldout') or {}).get('queries', 0)} tuning queries:",
             "| decomposition | what it is | F2 | F1 | NDCG@10 | apply s | query ms | docs |", "|---|---|---|---|---|---|---|---|"]
    for r in rec["variants"]:
        if "score" in r:
            s = r["score"]
            lines.append(f"| {r['id']}{' (winner)' if r['id'] == rec.get('winner') else ''} | {r.get('why', '')} | {s['f2']:.3f} | "
                         f"{s['f1']:.3f} | {s['ndcg10']:.3f} | {r['apply_s']} | {r['query_ms']} | {sum(r['documents'].values())} |")
        else:
            lines.append(f"| {r['id']} | {', '.join(r['layers'])} | failed: {r.get('error', '')[:80]} | | | | | |")
    if rec.get("rounds"):
        curve = " -> ".join(f"r{r['round']} {r['f2']:.3f}" for r in rec["rounds"] if r.get("f2") is not None)
        lines += ["", f"Rounds (best F2 per round): {curve}. Stopped: {rec.get('stopped', '')}."]
    if rec.get("heldout"):
        h = rec["heldout"]
        lines += ["", f"Held-out ({h['queries']} queries): winner F2 {h['winner_f2']:.3f} vs baseline {h['baseline_f2']:.3f}: "
                  + ("pass" if h["passed"] else "worse than baseline")]
    if rec.get("tune"):
        lines += [f"Tune: {rec['tune'].get('picked')} ({'saved as search_tuned' if rec['tune'].get('accepted') else 'kept the untuned retriever'})"]
    miss = [q for q in rec.get("winner_queries", []) if q["expect"] and not set(q["expect"]) & set(q["got"])]
    hits = [q for q in rec.get("winner_queries", []) if q["expect"] and set(q["expect"]) & set(q["got"])]
    nohit = [q for q in rec.get("winner_queries", []) if not q["expect"]]
    lines += ["", f"The winner on every example: {len(hits)} of {sum(1 for q in rec.get('winner_queries', []) if q['expect'])} searches find "
              f"a right file in the top {rec['k']}" + (f"; {len(nohit)} searches have no right answer and still return results (search has no cutoff)" if nohit else "") + "."]
    if miss:
        lines += ["Missed (top results shown): " + "; ".join(f"\"{q['query']}\" wanted {', '.join(q['expect'])}, got {', '.join(x or '?' for x in q['got'][:3])}" for q in miss[:5])]
    if rec.get("warnings"):
        lines += ["", "Warnings: " + "; ".join(rec["warnings"][:5])]
    lines += ["", "This result is complete and saved; nothing needs re-running to report it.",
              f"Manifest (applies to Mixpeek unchanged): {rec.get('manifest_path')}",
              f"Saved as namespace '{rec['namespace']}' (retriever '{rec['retriever']}'). "
              f"See it all: {url}/#/explore/{rec['id']}",
              f"Search it: minipeek search {rec['namespace']} {rec['retriever']} \"...\". "
              f"Take it to Mixpeek: minipeek push {rec['namespace']} --api https://api.mixpeek.com"]
    return "\n".join(lines)
