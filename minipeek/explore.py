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
   there are 9 or more. The winner is saved as the namespace `name`, the experiment as a row of the store's `experiments`
   state table (its manifest as experiments/<id>.manifest.yaml), and the UI's Experiments page shows all of it.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import defaults
from . import yamlio

from . import events, experiments, llm, media, profile
from .evaluate import _agg, evaluate, heldout_ids, score_query, tune

TEXT_EXT = {".txt", ".md"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
ROW_EXT = {".jsonl", ".json", ".csv"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
PDF_EXT = {".pdf"}
MEDIA_EXT = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT
# The candidates a run tries with no registry to ask, and the short names its results carry for them: data
# (contract/local.json: outputs, explore), so this module names no model.
_X = defaults.get("explore")
T0, T1 = _X["text_default"], _X["text_small"]      # the two built-in text candidates' keys in a run's config
TEXT_URI = f"mixpeek://text_extractor@v1/{defaults.get('outputs.text')}"
TEXT_SMALL_URI = f"mixpeek://text_extractor@v1/{defaults.get('outputs.text_small')}"
IMAGE_URI = f"mixpeek://image_extractor@v1/{defaults.get('outputs.image')}"
MULTIMODAL_URI = f"mixpeek://multimodal_extractor@v1/{defaults.get('outputs.multimodal')}"
EXAMPLE_FILES = {"examples.json", "queries.json", "labels.json", "examples.jsonl", "queries.jsonl"}
TEXT_FIELDS = ("text", "body", "content", "description", "caption", "summary", "title", "name", "label")


def _near(a: str, b: str) -> int:
    """Edit distance, stopping early past 2 (all a path typo needs)."""
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > 2:
            return 3
        prev = cur
    return prev[-1]


TYPO_FIXES: list[str] = []  # paths corrected in this run, reported in the experiment's warnings


def resolve_path(path: str) -> Path:
    """The path, or the one existing path a character or two away in each part (an agent retyping a long temp path
    drops or swaps one); with none or several, FileNotFoundError naming the closest."""
    p = Path(os.path.expanduser(str(path)))
    if p.exists():
        return p
    cur = Path(p.anchor or ".")
    for part in p.parts[1:] if p.anchor else p.parts:
        nxt = cur / part
        if not nxt.exists():
            try:
                close = [c for c in cur.iterdir() if _near(c.name, part) <= 2]
            except OSError:
                close = []
            if len(close) != 1:
                raise FileNotFoundError(f"no file or folder at {p}" + (f" (closest: {', '.join(str(c) for c in close[:3])})" if close else ""))
            nxt = close[0]
        cur = nxt
    TYPO_FIXES.append(f"{p} does not exist; used {cur}, a character or two away")
    return cur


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
    """{"texts": [...], "images": [...], "videos": [...], "audios": [...]}, each object with source, key, title, and text
    or a file.

    `source` names what a search returns; `key` names the object. They differ when a row points at several files (a
    product's photos, an entity's videos and images): each file is its own object, and all of them carry the row's
    source, so a hit on any of them returns the row."""
    paths: list[Path] = []
    for s in [samples] if isinstance(samples, str) else samples:
        p = resolve_path(str(s)).resolve()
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
                    for v in _refs(r):
                        if not re.match(r"^https?://", v):
                            referenced.add((p.parent / v).resolve() if not Path(v).is_absolute() else Path(v).resolve())
            except (ValueError, csv.Error):
                pass
    paths = [p for p in paths if p not in referenced]
    media_files = {p for p in paths if p.suffix.lower() in MEDIA_EXT}
    sidecars = {m.with_suffix(e) for m in media_files for e in (".json", ".txt", ".md")}
    out: dict[str, list[dict]] = {"texts": [], "images": [], "videos": [], "audios": []}
    seen: set[str] = set()
    keys: set[str] = set()

    def source(name: str) -> str:
        base, i = name, 2
        while name in seen:
            name, i = f"{base}-{i}", i + 1
        seen.add(name)
        return name

    def add(kind: str, o: dict) -> None:
        k, i = o["source"], 2
        while k in keys:
            k, i = f"{o['source']}#{i}", i + 1
        keys.add(k)
        out[kind].append({**o, "key": k})

    for p in paths:
        ext = p.suffix.lower()
        if p in sidecars:
            continue
        if ext in MEDIA_EXT:
            meta = _sidecar(p)
            title = str(meta.get("title") or meta.get("name") or p.stem.replace("_", " ").replace("-", " "))
            desc = str(meta.get("description") or meta.get("caption") or _flat_text({k: v for k, v in meta.items() if k not in ("title", "name")}))
            add(_kind(p.name), {"source": source(p.name), "title": title, "description": desc, "file": str(p)})
        elif ext in PDF_EXT:
            try:
                body = media.pdf_text(str(p)).strip()
            except (ValueError, FileNotFoundError, OSError):
                body = ""
            if body:
                add("texts", {"source": source(p.name), "title": body.splitlines()[0][:120].strip(), "text": body[:400000]})
        elif ext in TEXT_EXT:
            body = p.read_text(errors="replace").strip()
            if body:
                add("texts", {"source": source(p.name), "title": body.splitlines()[0][:120], "text": body[:400000]})
        elif ext in ROW_EXT:
            try:
                rows = _rows(p)
            except (ValueError, csv.Error):
                continue
            for i, r in enumerate(rows):
                rid = str(r.get("id") or r.get("_id") or r.get("doc_id") or r.get("source") or r.get("sku")
                          or r.get("name") or f"{p.stem}-{i + 1}")
                raw = _refs(r)
                refs = []
                for ref in raw:
                    if not re.match(r"^https?://", ref) and not Path(ref).is_absolute():
                        ref = str((p.parent / ref).resolve())
                    refs.append(ref)
                text = _flat_text({k: v for k, v in r.items() if not (isinstance(v, str) and v in raw)
                                   and not (isinstance(v, list) and v and all(isinstance(x, str) and x in raw for x in v))})
                title = str(r.get("title") or r.get("name") or text[:80])
                src = source(rid)
                if len(refs) == 1:
                    add(_kind(refs[0]), {"source": src, "title": title, "description": text, "file": refs[0]})
                    continue
                if text:  # the row's own words are one object; each file it points at is another
                    add("texts", {"source": src, "title": title, "text": text})
                for ref in refs:
                    add(_kind(ref), {"source": src, "title": title, "description": "", "file": ref})
    return {k: v for k, v in out.items() if v}


def _kind(ref: str) -> str:
    ext = Path(ref.split("?")[0]).suffix.lower()
    return "images" if ext in IMAGE_EXT else "videos" if ext in VIDEO_EXT else "audios"


def _refs(row: dict) -> list[str]:
    """The media files a row points at: string fields, or lists of strings, ending in a media extension."""
    out = []
    for v in row.values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and Path(x.split("?")[0]).suffix.lower() in MEDIA_EXT:
                out.append(x)
    return out


# ---- 2. decompositions: a tree of tiers -------------------------------------------------------------------------------
#
# A decomposition is a tree. Each bucket is a root (the objects as given); each tier below it is a collection whose
# source is the bucket or another tier: videos cut into scenes, scenes into frames, frames read for their text; texts
# split into passages; images read for their text; audio cut into segments and transcribed. Every tier passes `source`
# down, so a search on any tier returns the object at the top (each sample once). explore climbs this tree one change
# at a time: add a tier under one that is there, take a tier away, change how a tier cuts, or change the search.

def _layer(name, bucket, extractor, inputs, uris, params=None, model=None, parent=None, label=""):
    fe = {"feature_extractor_name": extractor, "version": "v1", "input_mappings": inputs,
          "field_passthrough": [{"source_path": "source"}, {"source_path": "title"}]
                               + ([{"source_path": "description"}] if bucket in ("images", "videos", "audios") and not parent else [])}
    if params or model:
        # embedding_model is the field Mixpeek's extractors read; an unknown "model" is dropped there and the
        # collection silently embeds with the default instead
        fe["parameters"] = {**(params or {}), **({"embedding_model": model} if model else {})}
    return {"name": name, "bucket": bucket, "fe": fe, "uris": [u for u in (uris if isinstance(uris, list) else [uris]) if u],
            "parent": parent, "label": label}


SPLITS = {"whole": {"split_method": "whole"}, "2s": {"split_method": "time", "time_split_interval": 2},
          "5s": {"split_method": "time", "time_split_interval": 5}, "10s": {"split_method": "time", "time_split_interval": 10},
          "30s": {"split_method": "time", "time_split_interval": 30}, "60s": {"split_method": "time", "time_split_interval": 60},
          "scenes": {"split_method": "scene", "scene_detection_threshold": 0.3}}
VIDEO_CUTS = ("whole", "2s", "5s", "10s", "scenes")
AUDIO_CUTS = ("10s", "30s", "60s", "whole")
TEXT_SPLITS = {"sentences3": {"split_by": "sentences", "chunk_size": 3, "chunk_overlap": 1},
               "paragraphs": {"split_by": "paragraphs", "chunk_size": 1},
               "pages": {"split_by": "pages", "chunk_size": 1},
               "words200": {"split_by": "words", "chunk_size": 200, "chunk_overlap": 40}}
FRAMES = {"split_method": "time", "time_split_interval": 2}
TRANSCRIPT_URI = f"mixpeek://multimodal_extractor@v1/{defaults.get('outputs.text')}"


def baseline_config(objs) -> dict:
    return {"text_model": T0, "text_split": None, "text_whole": True, "captions": False, "video": ("whole",),
            "frames": False, "ocr": False, "speech": False, "audio": "30s",
            "fusion": "rrf", "hybrid": False, "rerank": False}


STOP = set("a an the and or of for to in on by with my our their your i we me us it its is are be find search help "
           "users user people shoppers want wants need needs from that this those these them describing describe "
           "describes looking look so can when what which who".split())


def short_name(goal: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", goal.lower()) if w not in STOP]
    return slug("-".join(words[:4]) or goal)


# The text models a run may try. The two built-in ones are the offline fallback; explore adds the registry's candidates for the
# run's text tiers (registry.candidates: a fit, an ONNX export with its encoding, and how Mixpeek selects it), keyed by
# catalog id. Each: uri, tag (names its tiers), fe and version (the extractor), model (the text_extractor parameter, or
# None), declared (a manifest extractor with source.huggingface: {repo, revision}), items_per_s (measured locally).
TEXT_MODELS: dict[str, dict] = {
    T0: {"uri": TEXT_URI, "tag": T0, "label": _X["labels"][T0], "fe": "text_extractor", "model": None, "declared": None,
         "id": defaults.get("registry_subjects.text").split(":", 1)[1], "items_per_s": None},
    T1: {"uri": TEXT_SMALL_URI, "tag": T1, "label": _X["labels"][T1], "fe": "text_extractor", "model": defaults.get("outputs.text_small"),
         "declared": None, "id": defaults.get("registry_subjects.text_small").split(":", 1)[1], "items_per_s": None},
}
BUILTIN_TEXT = (T0, T1)


def use_registry_text_models(cands: list[dict]) -> list[str]:
    """Make the registry's text-embedding candidates choices for this run: each registered to run here (its ONNX export
    and encoding, embed.register) and, when Mixpeek selects it by a manifest-declared extractor, as that extractor.
    Returns the catalog ids added. A built-in's own record only updates its measured rate."""
    from . import embed, plugins

    for k in [k for k in TEXT_MODELS if k not in BUILTIN_TEXT]:
        TEXT_MODELS.pop(k)
    added = []
    for c in cands:
        builtin = next((k for k, v in TEXT_MODELS.items() if v["id"] == c["id"]), None)
        if builtin:
            TEXT_MODELS[builtin]["items_per_s"] = c.get("local_items_per_s")
            continue
        ex, _, ver = (c.get("extractor") or "").partition("@")
        uri = c["feature_uris"][0]
        if c.get("extractor_declared"):
            key = f"{ex}_{ver or 'v1'}_embedding"
            if not embed.register(key, c):
                continue
            # the index Mixpeek writes for this Hub model (named after the imported model and its commit), not the
            # card's output name: a retriever naming `<extractor>@v1/embedding` is refused on Cloud (12-09 proof)
            out = plugins.cloud_index_name(c["hub_id"], c.get("hub_revision")) if c.get("hub_revision") else uri.rsplit("/", 1)[-1]
            uri = f"mixpeek://{ex}@{ver or 'v1'}/{out}"
            plugins.register_huggingface(ex, ver or "v1", c["hub_id"], c.get("hub_revision"), key, output=out,
                                         catalog_id=c["id"], commit=c.get("hub_revision"))
            spec = {"fe": ex, "model": None, "declared": {"repo": c["hub_id"], "revision": c.get("hub_revision")}}
        elif ex == "text_extractor" and c.get("extractor_value"):
            if not embed.register(c["extractor_value"], c):
                continue
            spec = {"fe": "text_extractor", "model": c["extractor_value"], "declared": None}
        else:
            continue
        tag = re.sub(r"[^a-z0-9]+", "", c["id"].split("-v")[0].lower())[:12] or "reg"
        TEXT_MODELS[c["id"]] = {"uri": uri, "tag": tag, "label": c.get("name") or c["id"], "id": c["id"],
                                "items_per_s": c.get("local_items_per_s"), **spec}
        added.append(c["id"])
    return added


def _tm(cfg: dict) -> dict:
    return TEXT_MODELS.get(cfg["text_model"]) or TEXT_MODELS[T0]


def _text_layer(cfg, name, bucket, inputs, params=None, parent=None, label=""):
    """A tier that embeds text with the run's text model (its own extractor when Mixpeek declares one for it)."""
    tm = _tm(cfg)
    lyr = _layer(name, bucket, tm["fe"], inputs, tm["uri"], params, model=tm["model"], parent=parent, label=label)
    return lyr


def _c(cfg: dict) -> dict:
    """A config with every key (one saved by an older minipeek has fewer)."""
    return {**baseline_config({}), **cfg}


def config_key(cfg: dict) -> str:
    cfg = _c(cfg)
    parts = []
    if cfg["text_model"] != T0:
        parts.append(_tm(cfg)["tag"] if cfg["text_model"] not in BUILTIN_TEXT else cfg["text_model"])
    if cfg["text_split"]:
        parts.append(("" if cfg["text_whole"] else "only-") + cfg["text_split"])
    if cfg["captions"]:
        parts.append("captions")
    if tuple(cfg["video"]) != ("whole",):
        parts.append("video-" + "+".join(cfg["video"]))
    if cfg["frames"]:
        parts.append("frames")
    if cfg["ocr"]:
        parts.append("ocr")
    if cfg["speech"]:
        parts.append("speech")
    if cfg["audio"] != "30s":
        parts.append("audio-" + cfg["audio"])
    if cfg["fusion"] != "rrf" and cfg.get("_layers", 2) > 1:
        parts.append(cfg["fusion"])
    if cfg.get("hybrid"):
        parts.append("bm25")
    if cfg.get("rerank"):
        parts.append("rerank")
    return "+".join(parts) or "baseline"


def describe(cfg: dict, objs) -> str:
    cfg = _c(cfg)
    bits = []
    if "texts" in objs:
        m = _tm(cfg)["label"]
        if cfg["text_split"]:
            bits.append((f"text with {m}, whole and as " if cfg["text_whole"] else f"text with {m} as ")
                        + {"sentences3": "3-sentence passages", "paragraphs": "paragraphs", "pages": "pages",
                           "words200": "200-word passages"}[cfg["text_split"]])
        else:
            bits.append(f"text with {m}")
    if "images" in objs:
        bits.append(f"images with {defaults.get('labels.image')}" + (" plus their own words" if cfg["captions"] else "")
                    + (" plus the text in them (OCR)" if cfg["ocr"] else ""))
    if "videos" in objs:
        bits.append("videos as " + " and ".join({"whole": "whole videos", "scenes": "scenes"}.get(v, v + " segments") for v in cfg["video"])
                    + (", each cut into 2 s frames" if cfg["frames"] else "")
                    + (", their on-screen text read (OCR)" if cfg["ocr"] else "")
                    + (", their speech transcribed" if cfg["speech"] else "")
                    + (" plus their own words" if cfg["captions"] else ""))
    if "audios" in objs:
        bits.append("audio as " + ("whole files" if cfg["audio"] == "whole" else cfg["audio"] + " segments") + ", transcribed")
    out = "; ".join(bits) + (f"; layers fused by {cfg['fusion']}" if cfg["fusion"] != "rrf" else "")
    if cfg.get("hybrid"):
        out += "; plus BM25 keyword search over the text"
    if cfg.get("rerank"):
        out += f"; top results reranked by a cross-encoder ({defaults.get('rerank.label')})"
    return out


def layers_for(cfg: dict, objs) -> list[dict]:
    cfg = _c(cfg)
    out = []
    if "texts" in objs:
        tag = _tm(cfg)["tag"]
        if cfg["text_whole"] or not cfg["text_split"]:
            out.append(_text_layer(cfg, f"text_{tag}", "texts", {"text": "text"}, label="whole text"))
        if cfg["text_split"]:
            out.append(_text_layer(cfg, f"text_{tag}_{cfg['text_split']}", "texts", {"text": "text"},
                                   TEXT_SPLITS[cfg["text_split"]], label=cfg["text_split"]))
    if "images" in objs:
        out.append(_layer(_X["image_layer"], "images", "image_extractor", {"image": "image"}, IMAGE_URI, label="image"))
        if cfg["captions"]:
            out.append(_text_layer(cfg, "image_words" + (("" if cfg["text_model"] == T0 else "_" + _tm(cfg)["tag"])), "images", {"text": "description"}, label="its words"))
        if cfg["ocr"]:
            out.append(_layer("image_ocr", "images", "multimodal_extractor", {"image": "image"}, [],
                              {"run_multimodal_embedding": False, "run_ocr": True}, label="OCR"))
            out.append(_text_layer(cfg, "image_ocr_text" + (("" if cfg["text_model"] == T0 else "_" + _tm(cfg)["tag"])), "images", {"text": "ocr_text"}, parent="image_ocr",
                                   label="OCR text"))
    if "videos" in objs:
        speech = {"run_transcription": True, "run_transcription_embedding": True} if cfg["speech"] else {}
        # a tier's name says what it extracts: the climb builds a tier once by name and reuses it, so the same cut
        # with OCR or speech turned on is a different tier (reusing it read no text, and its OCR tier came up empty)
        said = "_said" if speech else ""

        def cut_name(v):
            return f"video_{v}{said}" + ("_read" if cfg["ocr"] and not cfg["frames"] and v == cfg["video"][0] else "")
        top = cut_name(cfg["video"][0])
        for v in cfg["video"]:
            ocr_here = cfg["ocr"] and not cfg["frames"] and cut_name(v) == top
            out.append(_layer(cut_name(v), "videos", "multimodal_extractor", {"video": "video"}, [MULTIMODAL_URI] + ([TRANSCRIPT_URI] if speech else []),
                              {**SPLITS[v], "run_multimodal_embedding": True, **speech, **({"run_ocr": True} if ocr_here else {})},
                              label=v))
        if cfg["frames"]:
            out.append(_layer(f"{top}_frames" + ("_read" if cfg["ocr"] else ""), "videos", "multimodal_extractor",
                              {"video": "video_segment_url"},  # the parent tier's piece: its clip, under the name it writes it
                              MULTIMODAL_URI, {**FRAMES, "run_multimodal_embedding": True, **({"run_ocr": True} if cfg["ocr"] else {})},
                              parent=top, label="2 s frames"))
        if cfg["ocr"]:
            read = f"{top}_frames_read" if cfg["frames"] else top
            out.append(_text_layer(cfg, f"{read}_ocr" + (("" if cfg["text_model"] == T0 else "_" + _tm(cfg)["tag"])), "videos", {"text": "ocr_text"}, parent=read, label="OCR text"))
        if cfg["captions"]:
            out.append(_text_layer(cfg, "video_words" + (("" if cfg["text_model"] == T0 else "_" + _tm(cfg)["tag"])), "videos", {"text": "description"}, label="its words"))
    if "audios" in objs:
        out.append(_layer(f"audio_{cfg['audio']}", "audios", "multimodal_extractor", {"video": "audio"}, TRANSCRIPT_URI,
                          {**SPLITS[cfg["audio"]], "run_multimodal_embedding": False, "run_transcription": True,
                           "run_transcription_embedding": True}, label=cfg["audio"] + " speech"))
    return out


def tree(layers: list[dict]) -> list[dict]:
    """The decomposition as a tree: each bucket, the tiers cut from it, and the tiers cut from those."""
    nodes = {l["name"]: {"tier": l["name"], "what": l.get("label") or l["name"], "extractor": l["fe"]["feature_extractor_name"],
                         "parameters": (l["fe"].get("parameters") or {}), "searched": bool(l["uris"]), "children": []}
             for l in layers}
    roots: dict[str, dict] = {}
    for l in layers:
        if l["parent"] and l["parent"] in nodes:
            nodes[l["parent"]]["children"].append(nodes[l["name"]])
        else:
            roots.setdefault(l["bucket"], {"bucket": l["bucket"], "children": []})["children"].append(nodes[l["name"]])
    return list(roots.values())


def tree_text(layers: list[dict]) -> str:
    """One path per leaf: videos > video_scenes > video_scenes_frames > video_scenes_frames_ocr."""
    def walk(n, path):
        here = path + [n.get("tier") or n.get("bucket")]
        if not n["children"]:
            return [" > ".join(here)]
        return [x for c in n["children"] for x in walk(c, here)]
    return "; ".join(x for r in tree(layers) for x in walk(r, []))


def _text_field(cfg: dict, objs) -> str | None:
    """The document field a keyword search and a reranker read: the text itself, or a media file's own words."""
    if "texts" in objs:
        return "text"
    if any(o.get("description") for o in objs.get("images", []) + objs.get("videos", []) + objs.get("audios", [])):
        return "description"
    if _c(cfg)["ocr"]:  # the OCR tier is a text_extractor: its documents carry the text read as `text`
        return "text"
    if "audios" in objs or _c(cfg)["speech"]:
        return "transcription"
    return None


def _has_pages(objs) -> bool:
    return any("\f" in (o.get("text") or "") for o in objs.get("texts", []))


def _long_text(objs) -> bool:
    return any(len((o.get("text") or "").split()) > 120 for o in objs.get("texts", []))


def _tool(name: str) -> bool:
    """A tier that needs a local tool (the OCR program, the speech program) is tried only where the tool is installed."""
    import shutil

    return shutil.which(name) is not None


def _has_audio(objs: list[dict]) -> bool:
    for o in objs[:20]:
        try:
            if any(s.get("codec_type") == "audio" for s in media.probe(str(media.local_path(o["file"]))).get("streams", [])):
                return True
        except (ValueError, OSError):
            continue
    return False


def allowed(base: dict, x: dict, crit: dict | None) -> bool:
    """Whether the caller's criteria let explore try x from base: every key it changes is among `moves`, and a text
    model it switches to is among `text_models`."""
    if not crit:
        return True
    changed = {k for k in set(x) | set(base) if x.get(k) != base.get(k)}
    if crit.get("moves") is not None and not changed <= set(crit["moves"]):
        return False
    if crit.get("text_models") is not None and "text_model" in changed and x.get("text_model") not in crit["text_models"]:
        return False
    return True


def neighbors(cfg: dict, objs, crit: dict | None = None) -> list[dict]:
    """Every config one change away that the caller allows: a tier added, removed or cut differently; the text model;
    the search."""
    return [x for x in _neighbors(cfg, objs) if allowed(_c(cfg), x, crit)]


def _neighbors(cfg: dict, objs) -> list[dict]:
    cfg = _c(cfg)
    has_words = any(o.get("description") for o in objs.get("images", []) + objs.get("videos", []))
    out = []
    # every other text model, wherever the run embeds text: the texts, or a picture's or video's words and OCR
    if "texts" in objs or cfg["captions"] or cfg["ocr"]:
        out += [{**cfg, "text_model": m} for m in TEXT_MODELS if m != cfg["text_model"]]
    if "texts" in objs:
        if _long_text(objs):
            for s in TEXT_SPLITS:
                if s != cfg["text_split"] and (s != "pages" or _has_pages(objs)):
                    out.append({**cfg, "text_split": s})
            if cfg["text_split"]:
                out.append({**cfg, "text_split": None, "text_whole": True})
                out.append({**cfg, "text_whole": not cfg["text_whole"]})
    if has_words:
        out.append({**cfg, "captions": not cfg["captions"]})
    if ("images" in objs or "videos" in objs) and (cfg["ocr"] or _tool(defaults.get("ocr.program"))):
        out.append({**cfg, "ocr": not cfg["ocr"]})
    if "videos" in objs:
        cur = tuple(cfg["video"])
        for v in VIDEO_CUTS:
            if v not in cur:
                out.append({**cfg, "video": (v,)})               # replace the cut
                if len(cur) < 2:
                    out.append({**cfg, "video": cur + (v,)})     # add a second layer of cuts
        if len(cur) > 1:
            for v in cur:
                out.append({**cfg, "video": tuple(x for x in cur if x != v)})
        out.append({**cfg, "frames": not cfg["frames"]})
        if _has_audio(objs["videos"]) and (cfg["speech"] or _tool(defaults.get("speech.program"))):
            out.append({**cfg, "speech": not cfg["speech"]})
    if "audios" in objs:
        for a in AUDIO_CUTS:
            if a != cfg["audio"]:
                out.append({**cfg, "audio": a})
    if _text_field(cfg, objs):
        out.append({**cfg, "hybrid": not cfg.get("hybrid")})
        out.append({**cfg, "rerank": not cfg.get("rerank")})
    if len(layers_for(cfg, objs)) > 1:
        # max compares raw scores, which Mixpeek refuses across embedding models: offer it only within one model
        models = {u.rsplit("/", 1)[-1] for l in layers_for(cfg, objs) for u in l["uris"]}
        for f in ("rrf", "dbsf") + (("max",) if len(models) == 1 else ()):
            if f != cfg["fusion"]:
                out.append({**cfg, "fusion": f})
    return out


def manifest(ns: str, objs: dict[str, list[dict]], variant: dict, k: int, goal: str, *,
             retriever: str = "search", seed: bool = True) -> str:
    props = {"texts": {"text": {"type": "text", "required": True}},
             "images": {"image": {"type": "image", "required": True}, "description": {"type": "text"}},
             "videos": {"video": {"type": "video", "required": True}, "description": {"type": "text"}},
             "audios": {"audio": {"type": "audio", "required": True}, "description": {"type": "text"}}}
    used = sorted({l["bucket"] for l in variant["layers"]})
    searched = [l["name"] for l in variant["layers"] if l["uris"]]
    searches = [{"feature_uri": u, "collection_identifiers": [l["name"]],
                 "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50}
                for l in variant["layers"] for u in l["uris"]]
    declared = [{"name": t["fe"], "namespace": "${{ params.namespace }}", "version": "v1",
                 "source": {"huggingface": {k: v for k, v in t["declared"].items() if v}}}
                for t in TEXT_MODELS.values() if t["declared"] and t["fe"] in {l["fe"]["feature_extractor_name"] for l in variant["layers"]}]
    m: dict[str, Any] = {
        "version": "1.0", "metadata": {"name": ns, "description": goal[:200]},
        "parameters": [{"name": "namespace", "type": "string", "default": ns}],
        # a model Mixpeek imports from the Hub at apply (the bring-your-own-model template's form)
        **({"extractors": declared} if declared else {}),
        "namespaces": [{"name": "${{ params.namespace }}", "description": goal[:200],
                        "feature_extractors": [{"name": n, "version": "v1"} for n in sorted({l["fe"]["feature_extractor_name"] for l in variant["layers"]})],
                        # BM25 reads a text index: Mixpeek indexes a payload string as a keyword unless one is declared,
                        # and a lexical search over a keyword index matches only the whole value
                        **({"payload_indexes": [{"field_name": variant.get("text_field") or "text", "type": "text"}]}
                           if variant.get("hybrid") else {})}],
        "buckets": [{"name": b, "namespace": "${{ params.namespace }}",
                     "schema": {"properties": {**props[b], "source": {"type": "string", "required": True}, "key": {"type": "string"},
                                               "title": {"type": "string"}}},
                     "unique_key": {"fields": ["key"], "default_policy": "upsert"}} for b in used],
        "collections": [{"name": l["name"], "namespace": "${{ params.namespace }}",
                         "source": {"type": "collection", "collection": l["parent"]} if l["parent"] else {"type": "bucket", "bucket": l["bucket"]},
                         "feature_extractor": l["fe"]} for l in variant["layers"]],
        "retrievers": [{
            "name": retriever, "namespace": "${{ params.namespace }}", "description": f"{goal[:150]} (each sample once)",
            "collections": searched,
            "input_schema": {"query": {"type": "text", "required": True}},
            "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                        "parameters": {"searches": searches
                                                   + ([{"feature_uri": searches[0]["feature_uri"], "lexical": True,
                                                        "lexical_field": variant.get("text_field") or "text",
                                                        "collection_identifiers": searched,
                                                        "query": {"input_mode": "text", "value": "{{INPUT.query}}"},
                                                        "top_k": 50}] if variant.get("hybrid") else []),
                                       "fusion": variant.get("fusion", "rrf"), "final_top_k": 50}},
                       *([{"stage_name": "rerank", "stage_id": "rerank", "stage_type": "sort",
                           "parameters": {"inference_name": defaults.get("rerank.inference_name"), "query": "{{INPUT.query}}",
                                          "document_field": variant.get("text_field") or "text", "max_candidates": max(10, 3 * k),
                                          "score_field": "score"}}] if variant.get("rerank") else []),
                       {"stage_name": "each_sample_once", "stage_id": "group_by", "stage_type": "reduce",
                        "parameters": {"group_by_field": "source", "max_per_group": 1, "output_mode": "first"}},
                       {"stage_name": "top", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": k}}]}],
    }
    if not seed:
        return yamlio.dump(m, sort_keys=False, allow_unicode=True)
    m["seed"] = []
    blob = {"images": "image", "videos": "video", "audios": "audio"}
    for b in used:
        objs_b = []
        for o in objs[b]:
            row = {"source": o["source"], "key": o.get("key") or o["source"], "title": o["title"]}
            if b == "texts":
                row["texts"] = {"text": o["text"]}
            else:
                row["blobs"] = {blob[b]: o["file"]}
                if o.get("description"):
                    row["texts"] = {"description": o["description"]}
            objs_b.append(row)
        m["seed"].append({"bucket": b, "objects": objs_b})
    return yamlio.dump(m, sort_keys=False, allow_unicode=True)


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
    if isinstance(examples, str) and examples.startswith("mixpeek://"):  # a live Mixpeek namespace's signals
        from . import signals

        return signals.from_api(os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"), examples[len("mixpeek://"):])[0]
    if isinstance(examples, str) and Path(os.path.expanduser(examples)).is_dir():  # a .mvs export of Mixpeek signals
        from . import signals

        return signals.from_mvs(os.path.expanduser(examples))[0]
    if isinstance(examples, str):
        p = resolve_path(examples)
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


METRICS = ("f2", "f1", "ndcg10", "recall", "precision", "mrr")


def parse_criteria(criteria) -> dict:
    """What "best" means: the metric to maximize, k, budgets, the gain that counts, and plain-language relevance.

    criteria may be a dict {metric, k, max_query_ms, min_gain, judge}, a JSON string, or plain words such as
    "favor recall, top 10, under 50 ms". Unknown keys are refused, so a typo can't silently change nothing."""
    out = {"metric": "f2", "k": None, "max_query_ms": None, "min_gain": 0.005, "judge": None, "max_minutes": None,
           "audit_labels": False, "models": None, "filters": None,
           "apart_families": None,  # models: none only: example families climbed as a second set (explore_zero)
           "start": None,  # a decomposition to start from (the last round's winner config), scored beside round 0
           # the caller's choices: which parts of a decomposition explore may change (config keys such as text_model,
           # video, ocr, fusion), and which text models it may try. None means every move explore knows
           "moves": None, "text_models": None, "lookahead": True}
    if not criteria:
        return out
    if isinstance(criteria, str):
        t = criteria.strip()
        if t.startswith("{"):
            criteria = json.loads(t)
        else:
            low = t.lower()
            if re.search(r"\bno models?\b|zero[- ]model|model[- ]free|no ray serve|no inference|models:\s*none", low):
                out["models"] = "none"  # nothing that runs a model: passthrough, BM25, filters (explore_zero)
            for m, words in (("recall", ("recall", "find everything", "miss nothing")), ("precision", ("precision", "precise", "no wrong")),
                             ("ndcg10", ("ndcg", "ranking", "order")), ("mrr", ("mrr", "first result", "top result")),
                             ("f1", ("f1", "balanced"))):
                if any(w in low for w in words):
                    out["metric"] = m
                    break
            mk = re.search(r"top[ -]?(\d+)|k\s*=\s*(\d+)", low)
            if mk:
                out["k"] = int(mk.group(1) or mk.group(2))
            mq = re.search(r"(\d+(?:\.\d+)?)\s*ms", low)
            if mq:
                out["max_query_ms"] = float(mq.group(1))
            out["judge"] = t if not any(w in low for w in ("recall", "precision", "ndcg", "mrr", " ms")) and not out["models"] else None
            return out
    bad = set(criteria) - set(out)
    if bad:
        raise ValueError(f"unknown criteria {sorted(bad)}: use {sorted(out)}")
    out.update({k: v for k, v in criteria.items() if v is not None})
    if out["metric"] not in METRICS:
        raise ValueError(f"metric {out['metric']!r}: use one of {', '.join(METRICS)}")
    if out["models"] not in (None, "none", "any"):
        raise ValueError(f"models {out['models']!r}: use 'none' (no model anywhere) or leave it unset")
    return out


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

def _depth(layers: list[dict]) -> int:
    """Tiers below the bucket on the longest path (1 = every tier reads the objects themselves)."""
    par = {l["name"]: l["parent"] for l in layers}

    def d(n):
        return 1 + (d(par[n]) if par.get(n) else 0)
    return max((d(n) for n in par), default=0)


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def explore(svc, goal: str, samples: str | list[str], examples: list | None = None, name: str | None = None,
            k: int | None = None, min_gain: float | None = None, max_rounds: int = 6, criteria=None,
            mixpeek_api: str | None = None) -> dict:
    """mixpeek_api: a Mixpeek API (MIXPEEK_API_KEY in the environment) to confirm the finalists on; the winner is then
    picked on Mixpeek's scores and left there as a namespace."""
    lock = _lock(svc.store.root)  # heavy runs go one at a time in a store; a second explore waits its turn
    try:
        return _explore(svc, goal, samples, examples, name, k, min_gain, max_rounds, criteria, mixpeek_api)
    finally:
        lock.close()


def _lock(root: Path):
    import fcntl

    f = open(Path(root) / ".explore.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        events.emit("explore", None, phase="waiting", message="another explore is running in this store; waiting for it")
        fcntl.flock(f, fcntl.LOCK_EX)
    return f


class _Budget(Exception):
    """The time budget is spent: no new decomposition is started; the best measured so far is kept."""


def _ce_rate(memo: list, queries: list[dict], field: str | None, objs: dict) -> float:
    """Seconds per (search, document) pair for the reranker on this machine, timed once on a few real pairs."""
    if memo:
        return memo[0]
    from .embed import mode, reranker

    docs = [str(o.get(field or "text") or o.get("text") or o.get("description") or "") for v in objs.values() for o in v]
    docs = [d for d in docs if d][:8]
    if not docs and field:
        # the text the reranker reads comes from a tier (OCR, speech), not from the samples: time passages of about a
        # page's length, so the guard never counts a reranker over page images as free (it ran unbounded on 171
        # questions, half an hour a variant)
        docs = [("the quick brown fox jumps over the lazy dog " * 40)[:1800]] * 8
    if mode() == "hash" or not docs or not queries:
        memo.append(0.0)
        return 0.0
    rr = reranker(AUDIT_RERANKER)
    q = queries[0]["query_input"].get("query") or ""
    rr.score(q, docs[:1])  # the first call loads the model; time the rest
    t = time.time()
    rr.score(q + " ", docs)  # a changed query, so the cache does not answer
    memo.append((time.time() - t) / len(docs))
    return memo[0]


def _embed_units(layers: list[dict], objs: dict) -> int:
    """How many texts new text layers would embed: a split layer counts its passages. Media layers count nothing
    (their cost isn't estimated)."""
    from .extract import split_text

    n = 0
    for l in layers:
        if l["bucket"] != "texts":
            continue
        p = l["fe"].get("parameters") or {}
        if p.get("split_by"):
            n += sum(len(split_text(o.get("text") or "", p)) for o in objs.get("texts", []))
        else:
            n += len(objs.get("texts", []))
    return n


def _sign_p(better: int, worse: int) -> float:
    """One-sided sign test: the chance of `better` or more wins in better+worse fair coin flips."""
    n = better + worse
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(better, n + 1)) / 2 ** n


def _evidence(best: dict, base: dict, held: set, ds: dict, metric: str, k: int, rank, qscore) -> dict:
    """How many questions separate the winner from round 0, per question, on the held-out third when there is one."""
    on_held = bool(held)
    qs = [q for q in ds["queries"] if (q["query_id"] in held) == on_held]
    out = {"on": "held-out" if on_held else "every question (too few to hold any back)", "questions": len(qs),
           "metric": metric}
    if best is base or best["id"] == base["id"]:
        return {**out, "strength": "none", "note": "the winner is round 0: no decomposition beat it"}
    a = rank(best["work_retriever"], qs)
    b = rank(base["work_retriever"], qs)
    up = down = 0
    for q in qs:
        d = qscore(q["query_id"], a[q["query_id"]][0]) - qscore(q["query_id"], b[q["query_id"]][0])
        up += d > 1e-9
        down += d < -1e-9
    p = _sign_p(up, down)
    strength = "strong" if p < 0.05 and up - down >= 3 else "weak" if up > down else "none"
    note = (f"on {len(qs)} {'held-out ' if on_held else ''}questions the winner is better on {up}, worse on {down} and the "
            f"same on {len(qs) - up - down} (sign test p={p:.2f})")
    if strength != "strong":
        note += ("; that is too few to tell the two apart: add labelled examples, or keep the simpler round 0"
                 if strength == "weak" else "; nothing shows the winner is better than round 0")
    return {**out, "better": up, "worse": down, "same": len(qs) - up - down, "p": round(p, 4), "strength": strength,
            "note": note}


AUDIT_RERANKER = defaults.get("rerank.inference_name")
RERANK_FINALISTS = 2  # in a round, at most this many candidates are reranked; the rest are ranked by their candidates' recall


def _passages(text: str, size: int = 500, most: int = 12) -> list[str]:
    """A document as overlapping windows of about `size` characters, so a long one is read where its answer is."""
    t = " ".join(text.split())
    if len(t) <= size:
        return [t]
    step = size * 3 // 4
    return [t[i: i + size] for i in range(0, len(t) - size // 4, step)][:most]


def audit_labels(queries: list[dict], texts: dict[str, str], embed=None, score=None, sample: int = 30) -> dict:
    """Labels that look wrong. Two readers that are not the climb's own: an embedding screen, then a cross-encoder.

    Each search is set beside its answer and a fixed random draw of `sample` other samples, read passage by passage.
    The screen keeps the searches whose answer falls below the 80th percentile of the draw; the cross-encoder rereads
    those, and a search whose two percentiles average under 0.6 is set aside. Without this a climb on noisy labels keeps whatever fits the
    noise, and the held-out check cannot catch it, because the held-out labels carry the same noise."""
    import numpy as np

    pool = {s: t for s, t in texts.items() if len(t.split()) >= 3}
    if len(pool) < 8:
        return {"checked": 0, "suspect": [], "why": "too few samples with words of their own to read labels against"}
    if embed is None or score is None:
        from .embed import embedder, mode, reranker

        if mode() == "hash":
            return {"checked": 0, "suspect": [], "why": "no cross-encoder with hash embeddings"}
        text_emb = embedder(defaults.get("outputs.text"))
        embed = embed or (lambda xs, role: np.asarray(text_emb.text(xs, role=role)))
        score = score or reranker(AUDIT_RERANKER).score
    qs = [q for q in queries if any(r in pool for r in q["relevant_documents"])]
    want_all = sorted({r for q in qs for r in q["relevant_documents"] if r in pool})
    rest_pool = sorted(pool)  # every sample, answers to other searches included: each search leaves out only its own
    # the screen reads each document whole (the same text the climb embeds, so mostly cached) against up to 200 others;
    # the cross-encoder reads every passage of 30 of them and keeps each one's best
    others = random.Random(0).sample(rest_pool, min(max(sample, 200), len(rest_pool)))
    ce_others = set(others[:sample + 5])  # a few spare, as a search's own answers drop out of its draw
    docs = sorted(set(want_all) | set(others))
    dv = embed([pool[d] for d in docs], "document")
    qv = embed([q["query_input"]["query"] for q in qs], "query")
    sims = qv @ dv.T
    col = {d: j for j, d in enumerate(docs)}
    suspect, screened = [], 0
    for i, q in enumerate(qs):
        want = [r for r in q["relevant_documents"] if r in pool]
        rest = [d for d in others if d not in want]
        top = max(sims[i, col[r]] for r in want)
        pct1 = sum(1 for d in rest if sims[i, col[d]] < top) / max(1, len(rest))
        if pct1 >= 0.8:  # measured on products with a quarter of the answers swapped: right answers sit above 0.8
            continue
        screened += 1  # the screen doubts it: the cross-encoder reads each candidate passage by passage
        ce_rest = [d for d in rest if d in ce_others]
        cand = want + ce_rest
        flat = [(d, p) for d in cand for p in _passages(pool[d])]
        raw = score(q["query_input"]["query"], [p for _d, p in flat])
        sc: dict[str, float] = {}
        for (d, _p), v in zip(flat, raw):
            sc[d] = max(sc.get(d, v), v)
        top2 = max(sc[r] for r in want)
        pct = (pct1 + sum(1 for d in ce_rest if sc[d] < top2) / max(1, len(ce_rest))) / 2
        if pct < 0.6:  # both readers, averaged: below 0.6 caught 8 of 13 swapped answers there and 1 of 35 right ones
            suspect.append({"query_id": q["query_id"], "query": q["query_input"]["query"], "expect": want,
                            "percentile": round(pct, 2), "reads_as": max(ce_rest, key=sc.get)})
    return {"checked": len(qs), "screened": screened, "suspect": suspect}


def _confirm_on_mixpeek(svc, rec, api, best, base, all_objs, variants, ds, held, qrels, k, goal, metric, min_gain, ok,
                        better, name) -> dict:
    """The winner, the runner-up and round 0 each go to Mixpeek with their documents; the same searches run there and the
    winner is picked on Mixpeek's scores (a different pick only for a real gain). Recorded in rec["mixpeek"]."""
    from .confirm import confirm, drop

    runner = None
    for r in rec["variants"]:
        if ok(r) and r["id"] not in (best["id"], base["id"]) and (runner is None or better(r, runner)):
            runner = r
    fin = [("winner", best), ("round0", base)] + ([("runner-up", runner)] if runner else [])
    fin = [(lbl, r) for i, (lbl, r) in enumerate(fin) if r["id"] not in [x[1]["id"] for x in fin[:i]]]
    local = []
    for lbl, r in fin:
        nsn = f"{name}--fin-{lbl}"
        if svc.store.find_namespace(nsn):
            svc.store.delete_namespace(nsn)
        svc.apply_manifest(manifest(nsn, all_objs, variants[r["id"]], k, goal))
        local.append({"label": lbl, "id": r["id"], "namespace": nsn})
    on = [q for q in ds["queries"] if q["query_id"] in held] or ds["queries"]

    def local_rank(f, q):
        return [d.get("source") for d in svc.execute(svc.ns(f["namespace"]), "search", {"inputs": q["query_input"]})["documents"]]

    try:
        # names of this run's own: Mixpeek deletes a namespace in the background, so a reused name can be refused
        res = confirm(svc, local, on, qrels, k, api, prefix=f"{name}-{rec['id'][-6:]}", local_rank=local_rank)
    except Exception as ex:  # say so; the local winner stands
        rec["mixpeek"] = {"api": api, "error": f"{type(ex).__name__}: {str(ex)[:400]}"}
        return best
    finally:
        for f in local:
            if svc.store.find_namespace(f["namespace"]):
                svc.store.delete_namespace(f["namespace"])
    sc = {lbl: v["score"].get(metric) or 0.0 for lbl, v in res["finalists"].items() if "score" in v}
    if "winner" not in sc:  # the winner itself couldn't be built there: nothing to confirm it against
        rec["mixpeek"] = {**res, "error": f"the winner could not run on this Mixpeek: {res['finalists']['winner'].get('error')}"}
        drop(api, [v["namespace"] for v in res["finalists"].values()])
        return best
    pick = max(sc, key=lambda lbl: (sc[lbl], lbl == "winner"))
    if sc[pick] - sc["winner"] < min_gain:
        pick = "winner"
    chosen = dict(fin)[pick]
    res["on"] = "held-out" if held else "every question"
    res["picked"] = pick
    res["note"] = (f"on Mixpeek ({len(on)} {res['on']} searches) {metric}: " + ", ".join(f"{lbl} {v:.3f}" for lbl, v in sc.items())
                   + (f"; {pick} kept" if pick == "winner" else f"; {pick} ({chosen['id']}) beat the local winner there and is kept")
                   + "".join(f"; {lbl} not run there ({v['error'][:120]})" for lbl, v in res["finalists"].items() if "error" in v))
    res["kept_namespace"] = res["finalists"][pick]["namespace"]
    drop(api, [v["namespace"] for lbl, v in res["finalists"].items() if lbl != pick])
    rec["mixpeek"] = res
    return chosen


def _explore(svc, goal, samples, examples, name, k, min_gain, max_rounds, criteria, mixpeek_api=None) -> dict:
    t0 = time.time()
    run_snap = profile.snapshot()
    crit = parse_criteria(criteria)
    if crit.get("models") == "none":  # no model anywhere: a climb over BM25 arms, filters and shapes (explore_zero)
        from . import explore_zero

        ex = examples if isinstance(examples, list) and examples and isinstance(examples[0], dict) else \
            (json.loads(Path(examples).read_text()).get("questions") if isinstance(examples, str) else None)
        if not ex:
            raise ValueError("models: none needs examples: [{q, expect, inputs?, family?}] or a file with {questions: [...]}")
        return explore_zero.run(svc, goal, samples, ex, name, {**crit, **({"min_gain": min_gain} if min_gain else {})},
                                max_rounds=max(max_rounds, 8))

    reserve: list[float] = []
    after_rerank: list[float] = []  # seconds of reranking after the climb, held while the best so far reranks

    def climb_left() -> float:
        """Seconds the climb may still use: the budget less what comes after it. Building the winner on every sample,
        the held-out check and the tune follow the climb; a quarter of the budget is kept for them, or more once round
        0 has measured what embedding the rest of a sampled corpus will cost, and what a reranking winner will
        rerank after the climb."""
        budget = 60 * float(crit["max_minutes"])
        after = (reserve[0] if reserve else 0.0) + (after_rerank[0] if after_rerank else 0.0)
        return budget - max(0.25 * budget, after) - (time.time() - t0)

    def rerank_after() -> int:
        """Pairs a reranking winner reranks after the climb that the climb has not: the held-out questions on the
        sample, then the held-out and tuning questions again on the whole corpus, where only the candidates outside
        the climb's sample are new."""
        c = max(10, 3 * k)
        n_all = sum(len(v) for v in all_objs.values())
        new = 1.0 - (sum(len(v) for v in objs.values()) / n_all if n_all else 1.0)
        return round(len(held) * c + (len(held) + len(tuning["queries"])) * c * new)

    def over_budget() -> bool:
        return crit.get("max_minutes") is not None and climb_left() < 0
    k = k or crit["k"] or 5
    min_gain = crit["min_gain"] if min_gain is None else min_gain
    metric = crit["metric"]
    name = slug(name) if name else short_name(goal)
    ex_source = examples if isinstance(examples, str) else ("given in the call" if examples else None)
    examples = load_examples(examples, samples)
    if examples and ex_source is None:
        dirs = [Path(os.path.expanduser(str(s0))) for s0 in ([samples] if isinstance(samples, str) else samples)]
        dirs = [x if x.is_dir() else x.parent for x in dirs]
        ex_source = next((str(x / n0) for x in dirs for n0 in sorted(EXAMPLE_FILES) if (x / n0).exists()), "given in the call")
    with profile.phase("load"):
        objs = read_samples(samples)
    if not objs:
        raise ValueError(f"no usable samples in {samples}: give text files, images, videos, or rows (.jsonl, .json, .csv)")
    n_obj = sum(len(v) for v in objs.values())
    k = max(1, min(k, n_obj))
    judge = None
    wordless = not examples and not any(len((o.get("description") or o.get("text") or o.get("title") or "").split()) >= 3
                                        and (o.get("description") or o.get("text")) for v in objs.values() for o in v)
    if wordless and not crit["judge"]:
        # nothing to check samples against: let a model write searches from the goal and look at the results
        crit["judge"] = f"a result is right when it is what the search asks for (the goal: {goal})"
        crit["judge_default"] = True
    if crit["judge"]:
        from .judge import Judge

        try:
            from . import llm

            if llm.provider() is None:
                raise llm.LLMUnavailable("no model provider")
            judge = Judge(crit["judge"], goal, objs, svc.store.root / ".cache")
            if not examples:  # no labels: the model writes the searches, then judges what each decomposition returns
                examples = [{"query": q, "expect": []} for q in judge.write_queries(12)]
                ex_source = "written by the judge from the goal and the samples"
        except Exception as ex:  # say so, and fall back to the examples or the self-check
            crit["judge_error"] = f"{type(ex).__name__}: {str(ex)[:200]} (set {llm._keys_wanted()} to judge by criteria)"
            judge = None
    if wordless and not examples and judge is None:
        # no words, no examples and no model: read each file here (what a frame shows, what is written on it, what is
        # said) and search for it by that
        from .looks import local_queries

        with profile.phase("local_queries"):
            examples = local_queries(objs, seed=len(goal))
        if examples:
            ex_source = "written on this machine from what each file shows, has written on it and says (no model key)"
            if crit.pop("judge_default", None):
                crit["judge"] = None
                crit["judge_note"] = crit.pop("judge_error", None)
    unanswered = None
    if examples and judge is None and not any(parse_example(e)["expect"] for e in examples):
        # questions with no answers and nothing to judge them: minipeek does not swap in another test for the caller
        raise ValueError(f"the {len(examples)} examples have no answers (expect) and no judge could run "
                         f"({crit.get('judge_error') or 'no criteria to judge by'}): give each its expected files, give "
                         "criteria for a judge, or leave examples out to rank by the samples' own words")
    ds, warn, self_check = labels(objs, examples, name)
    warn[:0] = TYPO_FIXES
    TYPO_FIXES.clear()
    if unanswered:
        warn.insert(0, f"the {unanswered} questions came with no answers and no judge could run "
                       f"({crit.get('judge_error') or 'no criteria to judge by'}); ranked by each sample's own words instead")
    if judge is not None:
        self_check = False
    if not ds["queries"]:
        raise ValueError("no queries to score with: these samples carry no words of their own, so give examples (a search "
                         f"and the files it should find), or set {llm._keys_wanted()} so a model can write searches "
                         "and judge the results" + (f" ({crit['judge_error']})" if crit.get("judge_error") else ""))
    by_src = {o["source"]: (o.get("description") or o.get("text") or o.get("title") or "") for v in objs.values() for o in v}
    all_objs = objs  # the climb samples a large corpus first, so the label audit reads what round 0 embeds
    cap = int(os.environ.get("MINIPEEK_EXPLORE_SAMPLE") or 600)
    if n_obj > cap:
        # a large corpus: climb on a sample that keeps every labelled answer, with random others as distractors; the
        # winner and round 0 are then built on everything and the held-out check runs there
        want = {r for q in ds["queries"] for r in q["relevant_documents"]}
        rest = sorted({o["source"] for v in objs.values() for o in v} - want)
        keep = want | set(random.Random(name).sample(rest, max(0, min(len(rest), cap - len(want)))))
        objs = {kk: [o for o in v if o["source"] in keep] for kk, v in objs.items()}
        objs = {kk: v for kk, v in objs.items() if v}
    audit = None
    ids0 = [q["query_id"] for q in ds["queries"]]  # the held-out third is drawn before any label is set aside
    labelled = [q for q in ds["queries"] if q["relevant_documents"]]
    if crit.get("audit_labels") and not self_check and judge is None and len(labelled) >= 6:
        with profile.phase("audit"):
            try:
                # a sample's own words only: a title is often its file name, which says nothing about what it holds
                own = {o["source"]: (o.get("description") or o.get("text") or "") for v in objs.values() for o in v}
                audit = audit_labels(labelled, own)
            except Exception as ex:  # the audit is a check; a model that won't load must not stop the run
                audit = {"checked": 0, "suspect": [], "why": f"{type(ex).__name__}: {str(ex)[:160]}"}
        if audit["suspect"]:
            drop = {x["query_id"] for x in audit["suspect"]}
            ds = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] not in drop]}
            warn.append(f"{len(drop)} of {audit['checked']} labelled searches look mislabelled (an embedding screen and a "
                        f"cross-encoder both rank their answer low among the other samples) and were set aside: " + "; ".join(
                            f"\"{x['query']}\" -> {', '.join(x['expect'])}" for x in audit["suspect"][:5])
                        + ". Fix those labels, or pass criteria audit_labels=false to use them as given")
    ov = []
    for q in ds["queries"]:
        if q["relevant_documents"] and not self_check:
            qw = set(re.findall(r"[a-z0-9]+", q["query_input"]["query"].lower())) - STOP
            dw = set(re.findall(r"[a-z0-9]+", " ".join(by_src.get(r, "") for r in q["relevant_documents"]).lower()))
            if qw:
                ov.append(len(qw & dw) / len(qw))
    exp_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    rec: dict[str, Any] = {"id": exp_id, "goal": goal, "name": name, "k": k, "created_at": time.time(),
                           "criteria": {**crit, "k": k, "min_gain": min_gain},
                           "samples": {kk: len(v) for kk, v in all_objs.items()},
                           "climbed_on": ({kk: len(v) for kk, v in objs.items()} if objs is not all_objs else None),
                           "sample_list": {kk: [o["source"] for o in v][:200] for kk, v in all_objs.items()},
                           "queries": len(ds["queries"]), "self_check": self_check, "warnings": warn,
                           "examples_from": ex_source, "no_answer_queries": sum(1 for q in ds["queries"] if not q["relevant_documents"]),
                           "word_overlap": round(sum(ov) / len(ov), 3) if ov else None,
                           "described": {kk: sum(1 for o in v if o.get("description") or o.get("text")) for kk, v in all_objs.items()},
                           "embedder": None, "variants": [], "status": "running", "label_audit": audit}
    # the registry (Mixpeek's model and stage catalog, with minipeek's measured results) says what to try first
    from . import registry

    kinds = sorted(all_objs)
    # on unless MINIPEEK_REGISTRY=off (a lookup sends the goal's words to Mixpeek). The two lookups run at once, each
    # bounded by registry.LISTING_TIMEOUT_S: the registry advises, and explore runs without it on a timeout
    lookup, slookup = registry.lookup_query(goal, kinds), registry.lookup_query(goal, kinds, kind="stage")
    if registry.enabled():  # models and stages are asked for apart, each with the kind filter the listing takes
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(2) as pool:
            jm, js = pool.submit(registry.find, lookup, kind="model"), pool.submit(registry.find, slookup, kind="stage")
            fm, fs = jm.result(), js.result()
        found = {"source": fm["source"], "items": fm["items"] + fs["items"],
                 **({"error": fm.get("error") or fs.get("error")} if fm.get("error") or fs.get("error") else {})}
    else:
        found = {"source": "off", "items": []}
    cands = registry.candidates(found["items"], "embed:text") if found["source"] == "registry" else []
    tried = use_registry_text_models(cands)
    rec["registry"] = {"source": found["source"], "query": lookup, "stage_query": slookup, "kinds": kinds, **({"error": found["error"]} if found.get("error") else {}),
                       "candidates": {"embed:text": [c["id"] for c in cands]}, "text_models": list(TEXT_MODELS),
                       "added": tried,
                       "models": [x["subject_id"] for x in found["items"] if x["kind"] == "model"][:8],
                       "stages": [x["subject_id"] for x in found["items"] if x["kind"] == "stage"][:8],
                       "record": {x["subject_id"]: [x.get("wins") or 0, x.get("losses") or 0] for x in found["items"]
                                  if (x.get("wins") or 0) + (x.get("losses") or 0) > 0}}
    exp_dir = svc.store.root / "experiments"
    exp_dir.mkdir(exist_ok=True)

    def save():
        out = {**rec, "variants": [{kk: vv for kk, vv in v.items() if kk != "_ranks"} for v in rec["variants"]]}
        experiments.put(svc.store.root, out)

    save()
    events.emit("explore", name, phase="start", experiment=exp_id, goal=goal, samples=rec["samples"], queries=len(ds["queries"]))
    held = (heldout_ids(name, ids0) & {q["query_id"] for q in ds["queries"]}) if len(ids0) >= 9 else set()
    tuning = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] not in held]}
    variants: dict[str, dict] = {}
    emb_rate: list[float] = []
    ce_rate: list[float] = []
    scored: dict[str, dict] = {}
    work = f"{name}--work"
    built: set[str] = set()
    if svc.store.find_namespace(work):
        svc.store.delete_namespace(work)
    qrels = {q["query_id"]: set(q["relevant_documents"]) for q in ds["queries"]}
    qtext = {q["query_id"]: q["query_input"]["query"] for q in ds["queries"]}

    def rank(ns, retr: str, qs: list[dict], cut: int | None = None, judged: bool = True) -> dict:
        """Each query's top-k sources and latency; with a judge, new results are judged and the labels grow."""
        if qs:  # warm up: a model that loads on its first call must not count against the first query's latency
            with profile.phase("warmup"):
                svc.execute(ns, retr, {"inputs": qs[0]["query_input"]})
        out = {}
        for q in qs:
            t = time.time()
            with profile.phase("search"):
                res = svc.execute(ns, retr, {"inputs": q["query_input"]})["documents"]
            out[q["query_id"]] = ([d.get("source") for d in res][:cut or k], (time.time() - t) * 1000)
        if judge is not None and out and judged:  # every search's new results in one go, a few calls at a time
            ids = list(out)
            with profile.phase("judge"):
                got = judge.relevant_many([(qtext[i], out[i][0]) for i in ids])
            for i, rel in zip(ids, got):
                qrels[i] |= rel
        return out

    def score(ranks: dict) -> dict:
        rows = [{**score_query(r[0], qrels.get(qid, set()), k), "ms": r[1]} for qid, r in ranks.items()]
        return _agg(rows)

    def rescore_all() -> None:
        """With a judge the labels grow as results are judged: every decomposition is scored again on the same labels."""
        if judge is None:
            return
        for r in rec["variants"]:
            if r.get("_ranks"):
                o = score(r["_ranks"])
                r["score"] = {m: round(o.get(m, 0.0), 4) for m in ("f1", "f2", "precision", "recall", "ndcg10", "mrr")}

    def run_variant(cfg: dict, rnd: int, probe: bool = False) -> dict:
        """A decomposition built and scored on the tuning questions. A probe is the same one without the reranker,
        returning the reranker's candidates (max(10, 3k)) so their recall says what a reranker could make of them."""
        if len(layers_for(cfg, objs)) < 2:
            cfg = {**cfg, "fusion": "rrf"}
        if probe:
            cfg = {**cfg, "rerank": False}
        key = config_key(cfg) + ("+probe" if probe else "")
        cand = max(10, 3 * k)
        if key in scored:
            return scored[key]
        if scored and over_budget():  # the baseline always runs
            raise _Budget()
        variant = {"id": key, "layers": layers_for(cfg, objs), "fusion": cfg["fusion"],
                   "hybrid": cfg.get("hybrid"), "rerank": cfg.get("rerank"), "text_field": _text_field(cfg, objs)}
        if scored and crit.get("max_minutes") is not None and emb_rate:
            # the budget is checked between decompositions, so one that would embed for longer than is left is not
            # started: its cost is estimated from round 0's own rate (a cold cache on a small machine is slow)
            units = _embed_units([l for l in variant["layers"] if l["name"] not in built], objs)
            per = emb_rate[0]
            base_r, this_r = TEXT_MODELS[T0].get("items_per_s"), _tm(cfg).get("items_per_s")
            if cfg["text_model"] != T0 and base_r and this_r:  # the catalog's measured local rates, as a ratio
                per = emb_rate[0] * base_r / this_r
            need, left = units * per, climb_left()
            what = (f"{units} texts to embed at {per:.2f} s each, round 0's rate"
                    + (f" scaled by the catalog's measured rates for {_tm(cfg)['label']}" if per != emb_rate[0] else ""))
            whole = None
            if variant.get("rerank") and not probe:  # a cross-encoder reads every candidate of every search: estimate it the same way
                pairs = len(tuning["queries"]) * max(10, 3 * k)
                rate = _ce_rate(ce_rate, tuning["queries"], variant["text_field"], objs)
                need += pairs * rate
                # and if it wins, what follows the climb reranks again, out of the whole budget (the climb's share
                # then shrinks to hold it): the held-out check, and the searches on the whole corpus
                after = rerank_after()
                budget = 60 * float(crit["max_minutes"])
                whole = budget - (reserve[0] if reserve else 0.0) - (time.time() - t0) - need - after * rate
                what += (f"; {pairs} pairs to rerank now and about {after} after the climb if it wins, at "
                         f"{ce_rate[0]:.2f} s each, measured")
            if need > left or (whole is not None and whole < 0):
                row = {"id": key, "round": rnd, "why": describe(cfg, objs), "config": cfg,
                       "layers": [l["name"] for l in variant["layers"]],
                       "error": (f"skipped: about {need / 60:.0f} min ({what}), and {max(0.0, left) / 60:.0f} min of the "
                                 "climb's budget left" + (f"; with what follows it would end {-whole / 60:.0f} min past the "
                                                          "budget" if whole is not None and whole < 0 else ""))}
                scored[key] = row
                rec["variants"].append(row)
                return row
        vns = f"{name}--{slug(key, 30)}"
        variants[key] = variant
        retr = f"r-{slug(key, 48)}"
        row: dict[str, Any] = {"id": key, "round": rnd, "why": describe(cfg, objs), "config": cfg, **({"probe": True} if probe else {}),
                               "layers": [l["name"] for l in variant["layers"]], "tree": tree(variant["layers"]),
                               "tree_text": tree_text(variant["layers"]), "depth": _depth(variant["layers"]),
                               "namespace": vns, "work_retriever": retr}
        c0, w0 = time.process_time(), time.time()
        snap = profile.snapshot()
        try:
            # one working namespace for the whole run: a layer is built once and every variant that uses it reuses it;
            # a variant that changes only the retriever (fusion, BM25, rerank) builds nothing
            new = [l for l in variant["layers"] if l["name"] not in built]
            first = not built
            # Seed once. Reuse the sample rows already stored in the working namespace on later iterations.
            text = manifest(work, objs, variant, k, goal, retriever=retr, seed=first)
            with profile.phase("apply"):
                r = svc.apply_manifest(text, mode="upsert" if first else "create_missing")
                if r.get("failed_count"):
                    raise RuntimeError("; ".join(str(x.get("error")) for x in r.get("resources", []) if x.get("status") == "failed")[:500])
                wns = svc.ns(work)
                if not first and new:  # extract only the new layers, from the objects already there
                    # a new tier under one built earlier reads that tier's documents; the rest come from the bucket
                    manual: set[str] = set()
                    for l in new:
                        if l["parent"] and (l["parent"] in built or l["parent"] in manual):
                            manual.add(l["name"])
                    for b in sorted({l["bucket"] for l in new if l["name"] not in manual}):
                        bt = svc.create_batch(wns, b, {"collection_ids": [l["name"] for l in new if l["bucket"] == b and l["name"] not in manual],
                                                       "batch_name": f"explore {key}"})
                        out_bt = svc.submit_batch(wns, b, bt["batch_id"])
                        if out_bt.get("errors"):
                            raise RuntimeError("; ".join(e["error"] for e in out_bt["errors"])[:500])
                    for l in new:
                        if l["name"] in manual:
                            par = wns.find("collections", l["parent"])
                            svc._extract_into(wns, wns.find("collections", l["name"]), wns.rows("collections", par["collection_id"]),
                                              True, "upsert")
                    wns.save()
            built.update(l["name"] for l in variant["layers"])
            row["built"] = [l["name"] for l in new]
            row["apply_s"] = round(time.time() - w0, 2)
            row["cpu_s"] = round(time.process_time() - c0, 2)
            ns = wns
            mine = [c for c in ns.list("collections") if c["collection_name"] in row["layers"]]
            row["documents"] = {c["collection_name"]: len(ns.rows("collections", c["collection_id"])) for c in mine}
            docs = [d for c in mine for d in ns.rows("collections", c["collection_id"])]
            rec["embedder"] = rec["embedder"] or sorted({(d.get("_internal") or {}).get("embedder") for d in docs if (d.get("_internal") or {}).get("embedder")})
            ranks = rank(ns, retr, tuning["queries"], cut=cand if probe else None, judged=not probe)
            if probe:
                row["probe_recall"] = round(sum(score_query(r[0], qrels.get(qid, set()), cand)["recall"]
                                                for qid, r in ranks.items()) / max(1, len(ranks)), 4)
                ranks = {qid: (r[0][:k], r[1]) for qid, r in ranks.items()}
            o = score(ranks)
            row["_ranks"] = ranks
            row["score"] = {m: round(o.get(m, 0.0), 4) for m in ("f1", "f2", "precision", "recall", "ndcg10", "mrr")}
            row["query_ms"] = round(sum(r[1] for r in ranks.values()) / max(1, len(ranks)), 2)
            row["p95_ms"] = o.get("p95_ms")
            if crit["max_query_ms"] is not None and (row["p95_ms"] or 0) > crit["max_query_ms"]:
                row["over_budget"] = f"p95 {row['p95_ms']} ms is over the {crit['max_query_ms']} ms budget"
            row["store_bytes"] = _du(svc.store.plane.prefix(ns.id))
            row["peak_rss_mb"] = _rss_mb()
        except Exception as ex:  # a variant that fails is recorded, never dropped
            row["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
        row["profile"] = profile.since(snap)
        n_emb = (row["profile"].get("counts") or {}).get("embeddings_computed") or 0
        if not emb_rate and n_emb >= 20:  # seconds per embedding on this machine, for the estimate above
            emb_rate.append((row["profile"].get("phases_s") or {}).get("embed", 0.0) / n_emb)
            if objs is not all_objs:  # what building on the rest of the corpus will cost, with a margin
                rest = sum(len(v) for v in all_objs.values()) - sum(len(v) for v in objs.values())
                reserve.append(1.3 * emb_rate[0] * rest * max(1, len(row.get("layers") or [])))
                if crit.get("max_minutes") is not None and reserve[0] > 60 * float(crit["max_minutes"]):
                    warn.append(f"building on every sample will take about {reserve[0] / 60:.0f} min here (round 0 embedded "
                                f"at {emb_rate[0]:.2f} s a text), more than the {crit['max_minutes']}-minute budget: the climb "
                                "stops at round 0, and the run ends past its budget")
        if "time_to_first_result_s" not in rec and "score" in row:
            rec["time_to_first_result_s"] = round(time.time() - t0, 3)
        scored[key] = row
        rec["variants"].append(row)
        return row

    second = "f1" if metric == "f2" else "f2"

    def ok(r: dict | None) -> bool:
        return r is not None and "score" in r and not r.get("over_budget") and not r.get("probe")

    def better(a: dict, b: dict | None) -> bool:
        if not ok(b):
            return ok(a)
        if not ok(a):
            return False
        return (a["score"][metric], a["score"][second], a["score"]["ndcg10"], -len(a["layers"]), -a.get("query_ms", 0)) > \
               (b["score"][metric], b["score"][second], b["score"]["ndcg10"], -len(b["layers"]), -b.get("query_ms", 0))

    cfg = baseline_config(objs)
    best = run_variant(cfg, 0)
    base = best
    start_row = None
    if crit.get("start"):
        # warm start (12-08): a later round begins where the last one ended. Its winner is scored on this round's
        # questions beside round 0 and the climb goes on from the better; the held-out check still compares with round 0
        start = run_variant(_c({**cfg, **{kk: (tuple(v) if isinstance(v, list) else v) for kk, v in crit["start"].items()
                                          if kk in baseline_config({})}}), 0)
        rec["started_from"] = {"id": start["id"], "score": (start.get("score") or {}).get(metric)}
        start_row = start
        if better(start, best):
            best = start
            cfg = _c(start["config"])
    rec["rounds"] = [{"round": 0, "best": best["id"], "f2": (best.get("score") or {}).get("f2"), "f1": (best.get("score") or {}).get("f1"),
                      "value": (best.get("score") or {}).get(metric)}]
    events.emit("explore", name, phase="variant", experiment=exp_id, round=0, variant=best["id"], f2=(best.get("score") or {}).get("f2"), best=True)
    save()
    rnd = 0
    looked = False
    try:
        while rnd < max_rounds:
            rnd += 1
            round_best = None
            def cost(nb: dict) -> int:  # cheapest first: a retriever change, then a new layer, then the cross-encoder
                if nb.get("rerank") and not cfg.get("rerank"):
                    return 2
                return 0 if {l["name"] for l in layers_for(nb, objs)} <= built else 1

            def try_all(cands: list[dict], lookahead: bool = False) -> list[tuple[dict, dict]]:
                """Run each candidate once. A cross-encoder reads max(10, 3k) results of every search, so when more than
                RERANK_FINALISTS candidates rerank, each is first searched without it, and only the ones whose
                candidates hold the most answers are reranked."""
                todo: list[dict] = []
                for nb in cands:
                    if nb.get("rerank") and not cfg.get("rerank") and crit["max_query_ms"] is not None and crit["max_query_ms"] < 300:
                        continue  # a cross-encoder on CPU won't meet a budget this tight; don't spend the time measuring it
                    if len(layers_for(nb, objs)) < 2:
                        nb = {**nb, "fusion": "rrf"}
                    if config_key(nb) in scored or any(config_key(nb) == config_key(x) for x in todo):
                        continue
                    todo.append(nb)
                rr = [nb for nb in todo if nb.get("rerank")]
                if len(rr) > RERANK_FINALISTS:
                    probes = []
                    for nb in rr:
                        pr = run_variant(nb, rnd, probe=True)
                        save()
                        probes.append(((pr.get("probe_recall", -1.0), (pr.get("score") or {}).get(metric, -1.0)), nb))
                    keep = {config_key(nb) for _s, nb in sorted(probes, key=lambda x: x[0], reverse=True)[:RERANK_FINALISTS]}
                    rec.setdefault("rerank_finalists", []).append({
                        "round": rnd, "recall_at": max(10, 3 * k), "kept": sorted(keep),
                        "not_reranked": [config_key(nb) for _s, nb in probes if config_key(nb) not in keep]})
                    todo = [nb for nb in todo if not nb.get("rerank") or config_key(nb) in keep]
                out = []
                for nb in todo:
                    row = run_variant(nb, rnd)
                    if lookahead:
                        row["lookahead"] = True
                    events.emit("explore", name, phase="variant", experiment=exp_id, round=rnd, variant=row["id"],
                                f2=(row.get("score") or {}).get("f2"), error=row.get("error"))
                    save()
                    out.append((nb, row))
                return out

            round_rows = try_all(sorted(neighbors(cfg, objs, crit), key=cost))
            for _nb, row in round_rows:
                if better(row, round_best):
                    round_best = row
            rescore_all()
            both = ok(round_best) and ok(best)
            if both and not looked and crit.get("lookahead", True) and round_best["score"][metric] - best["score"][metric] < min_gain:
                # one change gained nothing: try two at once (a tier and the cut under it, say) before stopping
                looked = True
                top = sorted([(nb, r) for nb, r in round_rows if ok(r)], key=lambda x: -x[1]["score"][metric])[:4]
                # a change can open others (OCR opens keyword search and a reranker over the text it reads): try what the
                # best two near misses open, one level deeper in the tree
                opened = []
                for nb, _r in top[:2]:
                    have = {config_key(x) for x in neighbors(cfg, objs, crit)}
                    opened += [x for x in neighbors(nb, objs, crit) if config_key(x) not in have and config_key(x) not in scored
                               and _c(x) != _c(cfg)][:6]
                pairs = [{**cfg, **{kk: v for kk, v in top[i][0].items() if v != cfg.get(kk)},
                          **{kk: v for kk, v in top[j][0].items() if v != cfg.get(kk)}}
                         for i in range(len(top)) for j in range(i + 1, len(top))]
                for _nb, row in try_all(sorted(opened, key=cost), lookahead=True) + try_all(pairs, lookahead=True):
                    if better(row, round_best):
                        round_best = row
                rescore_all()
            both = ok(round_best) and ok(best)
            gain = (round_best["score"][metric] - best["score"][metric]) if both else 0.0
            gain_f1 = (round_best["score"][second] - best["score"][second]) if both else 0.0
            improved = ok(round_best) and (not ok(best) or gain >= min_gain or (abs(gain) < 1e-9 and gain_f1 >= min_gain))
            rec["rounds"].append({"round": rnd, "best": round_best["id"] if round_best else None,
                                  "f2": (round_best or {}).get("score", {}).get("f2"), "f1": (round_best or {}).get("score", {}).get("f1"),
                                  "value": (round_best or {}).get("score", {}).get(metric),
                                  "gain_f2": round(gain, 4), "kept": improved})
            if not improved:
                rec["stopped"] = (f"round {rnd}: the best change gained {gain:+.3f} {metric} and {gain_f1:+.3f} {second}, under {min_gain}"
                                  if round_best else f"round {rnd}: nothing left to try")
                break
            best, cfg = round_best, round_best["config"]
            after_rerank[:] = [rerank_after() * ce_rate[0]] if cfg.get("rerank") and ce_rate else []
            events.emit("explore", name, phase="variant", experiment=exp_id, round=rnd, variant=best["id"], f2=best["score"]["f2"], best=True)
            save()
        else:
            rec["stopped"] = f"{max_rounds} rounds"
    except _Budget:
        rec["stopped"] = (f"the climb's share of the {crit['max_minutes']}-minute budget was spent in round {rnd} (the "
                          f"rest, {(reserve[0] if reserve else 0.25 * 60 * float(crit['max_minutes'])) / 60:.0f} min, is for "
                          "building the winner on every sample and checking it); the best decomposition measured so far is kept")
    rescore_all()
    if judge is not None:  # on the final labels, the best of everything tried
        cands = [r for r in rec["variants"] if ok(r)]
        if cands:
            top = cands[0]
            for r in cands[1:]:
                if better(r, top):
                    top = r
            # leave the climb's choice only for a real gain on the final labels, never for a tie broken by speed
            if not ok(best) or top["score"][metric] - best["score"][metric] >= min_gain:
                best = top
    scored_ok = [r for r in rec["variants"] if ok(r)]
    if not scored_ok:
        rec["status"] = "failed"
        save()
        raise RuntimeError("no decomposition both scored and met the criteria: " + "; ".join(
            r.get("error") or r.get("over_budget") or "" for r in rec["variants"])[:800])
    base = base if "score" in base else best
    if held and best is not base and "score" in base:
        # the climb's gains are measured on the tuning questions; on small or noisy sets they can be noise. Check the
        # winner against round 0 on the held-out third before keeping it, and keep round 0 when it does worse.
        hds0 = [q for q in ds["queries"] if q["query_id"] in held]
        with profile.phase("heldout"):
            hw0 = score(rank(svc.ns(work), best["work_retriever"], hds0))
            hb0 = score(rank(svc.ns(work), base["work_retriever"], hds0))
        if hw0[metric] + 1e-9 < hb0[metric]:
            back = base
            if ok(start_row) and start_row is not best and start_row is not base and start_row.get("work_retriever"):
                # a warm start falls back to where it started (the last round's winner), when that holds up here
                hs0 = score(rank(svc.ns(work), start_row["work_retriever"], hds0))
                if hs0[metric] + 1e-9 >= hb0[metric]:
                    back = start_row
            rec["reverted"] = (f"{best['id']} scored {hw0[metric]:.3f} {metric} on the {len(hds0)} held-out questions against "
                               f"{hb0[metric]:.3f} for {base['id']}; its gain on the tuning questions did not hold, so "
                               f"{back['id']} is kept" + (" (the round this one started from)" if back is not base else ""))
            best = back
    with profile.phase("evidence"):
        rec["evidence"] = _evidence(best, base, held, ds, metric, k, lambda r, qs: rank(svc.ns(work), r, qs),
                                    lambda q, got: score_query(got, qrels.get(q, set()), k)[metric])
    flagged = len((audit or {}).get("suspect") or []) / max(1, (audit or {}).get("checked") or 0)
    if flagged >= 0.1 and best is not base and rec["evidence"].get("strength") != "strong":
        # the audit found noisy labels, and the held-out labels carry the same noise: only strong evidence moves off round 0
        rec["reverted"] = (f"{flagged:.0%} of the labels looked wrong, so the held-out check is noisy too, and {best['id']} "
                           f"won on {rec['evidence'].get('note', 'weak evidence')}; {base['id']} is kept")
        best = base
    if mixpeek_api:
        with profile.phase("mixpeek"):
            best = _confirm_on_mixpeek(svc, rec, mixpeek_api, best, base, all_objs, variants, ds, held, qrels, k, goal,
                                       metric, min_gain, ok, better, name)
    rec["winner"] = best["id"]
    rec["tree"], rec["tree_text"], rec["depth"] = best.get("tree"), best.get("tree_text"), best.get("depth")
    for q in ds["queries"]:  # the labels the judge built (or the examples' own)
        q["relevant_documents"] = sorted(qrels[q["query_id"]])
    rec["no_answer_queries"] = sum(1 for q in ds["queries"] if not q["relevant_documents"])
    tuning = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] not in held]}
    if judge is not None:
        rec["judge"] = {"calls": judge.calls, "unjudged": judge.unjudged, "failed_calls": judge.errors, "criteria": crit["judge"],
                        "relevant_found": sum(len(v) for v in qrels.values())}
    # the winner becomes the namespace `name`: vectors are cached, so this is quick
    if svc.store.find_namespace(name):
        svc.store.delete_namespace(name)
    sampled = objs is not all_objs
    # Materialize the complete winner on all inputs once. Caching every candidate's seeded YAML grows
    # with the product of the dataset size and iteration count.
    final_text = manifest(name, all_objs, variants[best["id"]], k, goal)
    with profile.phase("save_winner"):
        svc.apply_manifest(final_text)
    ns = svc.ns(name)
    retr = "search"
    tune_cost = 0.0
    if best.get("config", {}).get("rerank") and ce_rate and crit.get("max_minutes") is not None:
        # a tune reruns the retriever's variants (each layer alone, the fused one, cutoffs), and each reranks again
        tune_cost = (len(best.get("layers") or []) + 1) * len(tuning["queries"]) * max(10, 3 * k) * ce_rate[0]
    tune_left = (60 * float(crit["max_minutes"]) - (time.time() - t0)) if crit.get("max_minutes") is not None else None
    if tune_cost and tune_left is not None and tune_cost > tune_left:
        rec["tune"] = {"skipped": f"the winner reranks, and a tune would rerank about {tune_cost / 60:.0f} min more; "
                                  f"{max(0.0, tune_left) / 60:.0f} min of the budget are left"}
    elif len(tuning["queries"]) >= 6 and not self_check:  # a cutoff fitted to stand-in queries cuts real answers
        import contextlib

        with contextlib.redirect_stdout(sys.stderr), profile.phase("tune"):
            t = tune(svc, ns, "search", ds, k, 2)
        rec["tune"] = {kk: t.get(kk) for kk in ("picked", "accepted", "heldout", "worse_families")}
        hb_t, hp_t = (t.get("heldout") or {}).get("baseline") or {}, (t.get("heldout") or {}).get("picked") or {}
        if t.get("accepted") and metric not in ("f2", "f1") and (hp_t.get(metric) or 0) + 1e-9 < (hb_t.get(metric) or 0):
            # tune keeps a cutoff for held-out F2; a cutoff can cost a ranking metric, which is what was asked for
            rec["tune"]["accepted"] = False
            rec["tune"]["refused"] = (f"{t['picked']} raised held-out F2 but lowered {metric} "
                                      f"({hp_t.get(metric)} vs {hb_t.get(metric)}); the untuned retriever is kept")
        if rec["tune"]["accepted"]:
            svc.create_retriever(ns, {**t["body"], "retriever_name": "search_tuned",
                                      "description": f"search, tuned by minipeek explore ({t['picked']})"})
            retr = "search_tuned"
    if held:
        hds = {**ds, "queries": [q for q in ds["queries"] if q["query_id"] in held]}
        with profile.phase("heldout"):
            if sampled:  # round 0 on everything too, so both sides of the held-out check search the same corpus
                bname = f"{name}--round0"
                if svc.store.find_namespace(bname):
                    svc.store.delete_namespace(bname)
                svc.apply_manifest(manifest(bname, all_objs, variants[base["id"]], k, goal))
                hb = score(rank(svc.ns(bname), "search", hds["queries"]))
                rec["heldout_on"] = "every sample"
                svc.store.delete_namespace(bname)
            else:
                hb = score(rank(svc.ns(work), base["work_retriever"], hds["queries"]))
        hw = score(rank(ns, retr, hds["queries"]))
        rec["heldout"] = {"queries": len(hds["queries"]), "metric": metric, "baseline": round(hb[metric], 4),
                          "winner": round(hw[metric], 4), "baseline_f2": round(hb["f2"], 4), "winner_f2": round(hw["f2"], 4),
                          "passed": hw[metric] >= hb[metric]}
    # per-query view of the winner, for the UI
    view = profile.phase("view")
    view.__enter__()
    per = {"overall": score(rank(ns, retr, tuning["queries"]))}
    tops = []
    for q in ds["queries"]:
        res = svc.execute(ns, retr, {"inputs": q["query_input"]})["documents"]
        tops.append({"query": q["query_input"]["query"], "expect": q["relevant_documents"],
                     "got": [d.get("source") for d in res][:k],
                     "heldout": q["query_id"] in held})
    view.__exit__(None, None, None)
    rec["winner_queries"] = tops
    rec["winner_score"] = {m: round(per["overall"].get(m, 0.0), 4) for m in ("f1", "f2", "precision", "recall", "ndcg10", "mrr")}
    rec["retriever"] = retr
    rec["namespace"] = name
    rec["manifest"] = svc.export_manifest(ns, seed=False)
    mpath = exp_dir / f"{exp_id}.manifest.yaml"
    tmp = mpath.with_name(mpath.name + f".{os.getpid()}.tmp")
    tmp.write_text(rec["manifest"])
    os.replace(tmp, mpath)
    rec["manifest_path"] = str(mpath)
    if svc.store.find_namespace(work):  # the working namespace was scaffolding; the winner is saved as `name`
        svc.store.delete_namespace(work)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["profile"] = profile.since(run_snap)
    rec["peak_rss_mb"] = _rss_mb()
    rec["status"] = "done"
    # the lookup, what the run went on to pick and whether that beat round 0: registry/marketplace/use_evals.py
    # builds the registry's real-use questions from these
    h = rec.get("heldout") or {}
    rec["registry"]["picked"] = registry.picked(rec.get("tree"), rec.get("winner") or "")
    rec["registry"]["won"] = (h["winner"] > h["baseline"] + 1e-9) if h.get("winner") is not None and h.get("baseline") is not None else None
    rec["registry"]["recorded"] = registry.record(rec, "+".join(kinds))  # what this run learned, for the next one
    save()
    events.emit("explore", name, phase="done", experiment=exp_id, winner=best["id"], f2=best["score"]["f2"],
                seconds=rec["seconds"])
    return rec


def summary(rec: dict, url: str = "http://127.0.0.1:8088") -> str:
    """What an agent tells the user: the table, the winner, and where to look."""
    c = rec.get("criteria") or {}
    lines = [f"Goal: {rec['goal']}",
             f"Criteria: maximize {c.get('metric', 'f2')} at k={rec['k']}"
             + (f", p95 under {c['max_query_ms']} ms" if c.get("max_query_ms") else "")
             + f"; stop when a round gains under {c.get('min_gain', 0.005)}" + (f"; relevance judged by: {c['judge']}" if c.get("judge") else ""),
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
            lines.append(f"| {r['id']} | {r.get('why', '')} | failed: {r.get('error', '')[:80]} | | | | | |")
        if r.get("over_budget"):
            lines.append(f"|  | (not eligible: {r['over_budget']}) | | | | | | |")
    if rec.get("climbed_on"):
        lines += ["", "The climb ran on a sample (" + ", ".join(f"{v} of {rec['samples'][kk]} {kk}" for kk, v in rec["climbed_on"].items())
                  + ", every labelled answer kept); the winner and round 0 were then built on every sample, and the held-out "
                  "check ran there."]
    if (rec.get("label_audit") or {}).get("suspect"):
        a = rec["label_audit"]
        lines += ["", f"Label audit: {len(a['suspect'])} of {a['checked']} labelled searches set aside as likely mislabelled."]
    if rec.get("tree_text"):
        lines += ["", f"The winner's tree ({rec.get('depth')} tier{'s' if rec.get('depth') != 1 else ''} deep): {rec['tree_text']}"]
    if rec.get("rounds"):
        m = (rec.get("criteria") or {}).get("metric", "f2")
        curve = " -> ".join(f"r{r['round']} {r.get('value', r.get('f2')):.3f}" for r in rec["rounds"] if r.get("value", r.get("f2")) is not None)
        lines += ["", f"Rounds (best {m} per round): {curve}. Stopped: {rec.get('stopped', '')}."]
    if rec.get("heldout"):
        h = rec["heldout"]
        m = h.get("metric", "f2")
        lines += ["", f"Held-out ({h['queries']} queries): winner {m} {h.get('winner', h['winner_f2']):.3f} vs baseline "
                  f"{h.get('baseline', h['baseline_f2']):.3f}: " + ("pass" if h["passed"] else "worse than baseline")]
    if rec.get("mixpeek"):
        mp = rec["mixpeek"]
        lines += ["", f"Mixpeek ({mp['api']}): " + (mp.get("note") or f"not confirmed: {mp.get('error')}")
                  + (f". Namespace there: {mp['kept_namespace']}" if mp.get("kept_namespace") else "")]
    if rec.get("reverted"):
        lines += [f"Kept round 0: {rec['reverted']}."]
    if rec.get("evidence"):
        e = rec["evidence"]
        lines += [f"Evidence ({e['strength']}): {e['note']}."]
    if (rec.get("tune") or {}).get("skipped"):
        lines += [f"Tune skipped: {rec['tune']['skipped']}."]
    elif rec.get("tune"):
        lines += [f"Tune: {rec['tune'].get('picked')} ({'saved as search_tuned' if rec['tune'].get('accepted') else 'kept the untuned retriever'})"]
    miss = [q for q in rec.get("winner_queries", []) if q["expect"] and not set(q["expect"]) & set(q["got"])]
    hits = [q for q in rec.get("winner_queries", []) if q["expect"] and set(q["expect"]) & set(q["got"])]
    nohit = [q for q in rec.get("winner_queries", []) if not q["expect"]]
    lines += ["", f"The winner on every example: {len(hits)} of {sum(1 for q in rec.get('winner_queries', []) if q['expect'])} searches find "
              f"a right file in the top {rec['k']}" + (f"; {len(nohit)} searches have no right answer and still return results (search has no cutoff)" if nohit else "") + "."]
    if miss:
        lines += ["Missed (top results shown): " + "; ".join(f"\"{q['query']}\" wanted {', '.join(q['expect'])}, got {', '.join(x or '?' for x in q['got'][:3])}" for q in miss[:5])]
    if rec.get("judge"):
        j = rec["judge"]
        lines += ["", f"Relevance judged by an LLM against: \"{j['criteria']}\" ({j['calls']} calls, {j['relevant_found']} relevant "
                  f"results found" + (f", {j['unjudged']} left unjudged" if j.get("unjudged") else "") + ")."]
    if (rec.get("criteria") or {}).get("judge_error"):
        lines += ["", f"Criteria not judged: {rec['criteria']['judge_error']}"]
    if rec.get("warnings"):
        lines += ["", "Warnings: " + "; ".join(rec["warnings"][:5])]
    pf = rec.get("profile") or {}
    if pf:
        ph = ", ".join(f"{k2} {v:.1f} s" for k2, v in sorted((pf.get("phases_s") or {}).items(), key=lambda x: -x[1])[:6])
        c = pf.get("counts") or {}
        work = [f"{int(c[k2])} {lbl}" for k2, lbl in (("embeddings_computed", "embeddings computed"), ("embed_cache_hits", "from cache"),
                                                      ("rerank_pairs", "rerank pairs"), ("llm_calls", "LLM calls")) if c.get(k2)]
        lines += ["", f"Profile: {rec.get('seconds')} s in all, first result in {rec.get('time_to_first_result_s')} s, peak "
                  f"{pf.get('peak_rss_mb')} MB, {pf.get('cpu_s')} CPU-s. Time: {ph}." + (f" Work: {', '.join(work)}." if work else "")
                  + (f" Model cost about ${c['llm_usd']:.4f}." if c.get("llm_usd") else "")]
    lines += ["", "This result is complete and saved; nothing needs re-running to report it.",
              f"Manifest (applies to Mixpeek unchanged): {rec.get('manifest_path')}",
              f"Saved as namespace '{rec['namespace']}' (retriever '{rec['retriever']}'). "
              f"See it all: {url}/#/explore/{rec['id']}",
              f"Search it: minipeek search {rec['namespace']} {rec['retriever']} \"...\". "
              f"Take it to Mixpeek: minipeek push {rec['namespace']} --api https://api.mixpeek.com"]
    return "\n".join(lines)
