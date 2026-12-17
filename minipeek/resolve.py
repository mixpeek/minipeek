"""Which representations can be reached from the one you have, and the manifest that produces the ones you pick.

    minipeek resolve FUNCTIONS.yaml --offer [--has video] [--has transcription]
    minipeek resolve FUNCTIONS.yaml --target 'beat>line' --target 'file.hook_type' [--weights W.json] [-o manifest.yaml]
    minipeek resolve FUNCTIONS.yaml --target scene --target beat --measure VIDEOS.json --keys KEYS.yaml [-o manifest.yaml]

A representation is a set of typed keys on a document: video, image, text keys (transcription, ocr_text), spans,
labels. A function declares the keys it reads and the keys it writes; it applies wherever every key it reads is
present. A function either

  - makes a level: pieces cut from the document (scenes, faces, lines, beats), each its own document with its own clip
    and lineage, so the next function runs on it;
  - adds keys to the document it reads (a transcript, on-screen text, a label);
  - or indexes a level: a vector on its pieces, never a level of its own.

Functions come from the built-in extractors (BUILTINS), Python plugins that declare reads, writes and pieces in
@extractor, and LLM functions defined in FUNCTIONS.yaml by a prompt, the keys it reads and an output schema (run by
the llm_function extractor; a list of {start, end} in the output can become pieces).

--offer lists everything reachable from the starting keys: each level, the keys it can hold, and the best chain to
each. --target picks from that offer: a level ("beat>line": the lines in each beat), a key on a level
("file.hook_type", "scene.setting") or an index ("beat@clap"). The resolver then plans how to produce the picks: where
several chains reach a pick, it takes the best by measured weights (the product of its steps' quality, then USD and
seconds per minute of video), and steps shared by several picks run once. The plan is written as a manifest.

--measure finds those weights itself (minipeek.measure): every function that can make a target the key covers runs
on your videos on its own, and its pieces are scored against the key, so the plan picks by what scored best here.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# ---- the built-in extractors, typed ------------------------------------------------------------------------------
CLIP = {"video": "video", "image": "image", "span": "spans"}
BUILTINS = [
    {"name": "mm_scenes", "makes": "scene", "reads": ["video"], "writes": CLIP,
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "scene", "scene_detection_threshold": 0.3, "run_multimodal_embedding": False}},
    {"name": "mm_segments", "makes": "segment", "reads": ["video"], "writes": CLIP,
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "time", "time_split_interval": 3, "run_multimodal_embedding": False}},
    {"name": "transcribe", "adds": True, "reads": ["video"], "writes": {"transcription": "text"},
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "whole", "run_transcription": True, "run_multimodal_embedding": False}},
    {"name": "ocr", "adds": True, "reads": ["video"], "writes": {"ocr_text": "text"},
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "whole", "run_ocr": True, "run_multimodal_embedding": False}},
    {"name": "image_index", "index": "image", "reads": ["image"], "extractor": "image_extractor",
     "inputs": {"image": "image"}, "vector": "google_siglip_base_v1", "query": "text or image"},
    {"name": "face_index", "index": "face", "reads": ["image"], "only_on": ["face"], "extractor": "face_identity_extractor",
     "inputs": {"image": "image"}, "params": {"output_mode": "per_image"}, "vector": "insightface__arcface", "query": "a face photo"},
    {"name": "text_index", "index": "text", "reads": ["text"], "extractor": "text_extractor", "inputs": {"text": "text"},
     "vector": "multilingual_e5_large_instruct_v1", "query": "text"},
    {"name": "clap_index", "index": "clap", "reads": ["video"], "extractor": "audio_fingerprint_extractor",
     "inputs": {"video": "video"}, "params": {"segment_duration_sec": 30, "segment_hop_sec": 30, "model": "laion/clap-htsat-unfused"},
     "vector": "laion__clap_htsat_unfused", "query": "an audio clip"},
]
# the field a key is read from on a piece; a key not listed is a field of its own name
FIELD = {"video": "video_segment_url", "image": "thumbnail_url", "audio": "video_segment_url"}
MEDIA = ("video", "image", "audio")
CARRY = ["source_video_url", "start_time", "end_time"]  # every added-key step keeps the piece's place on the video


@dataclass
class Fn:
    name: str
    kind: str                      # makes | adds | index
    reads: list
    writes: dict = field(default_factory=dict)
    level: str | None = None       # the level it makes, or the index name
    extractor: str = ""
    inputs: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    only_on: list | None = None
    vector: str | None = None
    query: str | None = None
    source: str = "built-in"       # built-in | plugin | llm
    weight: dict = field(default_factory=dict)


def _type(prop: dict) -> str:
    if prop.get("type") == "array" and set(((prop.get("items") or {}).get("properties") or {})) >= {"start", "end"}:
        return "spans"
    return {"string": "text", "number": "number", "integer": "number", "boolean": "boolean"}.get(prop.get("type"), "json")


def llm_functions(doc: dict) -> list[Fn]:
    """LLM functions from a YAML document: name, prompt, reads, output_schema, and optionally pieces: {from, level}."""
    out = []
    for f in doc.get("llm_functions") or []:
        props = (f["output_schema"].get("properties") or {})
        writes = {k: _type(v) for k, v in props.items()}
        out.append(Fn(f["name"], "adds", list(f.get("reads") or []), writes, None, "llm_function", {},
                      {"prompt": f["prompt"], "reads": list(f.get("reads") or []), "output_schema": f["output_schema"],
                       **({"model": f["model"]} if f.get("model") else {})}, source="llm"))
        if f.get("pieces"):
            p = f["pieces"]
            out.append(Fn(f"{p['level']}_clips", "makes", [p["from"], "video"], dict(CLIP), p["level"], "span_clips",
                          params={"field": p["from"]}, source="plugin"))
    return out


def load_functions(paths, weights: dict) -> list[Fn]:
    from . import plugins

    plugins.load()
    out = []
    for b in BUILTINS:
        kind = "makes" if b.get("makes") else ("adds" if b.get("adds") else "index")
        out.append(Fn(b["name"], kind, b["reads"], b.get("writes", {}), b.get("makes") or b.get("index"), b["extractor"],
                      b.get("inputs", {}), b.get("params", {}), b.get("only_on"), b.get("vector"), b.get("query")))
    for key, spec in plugins.REGISTRY.items():
        if spec.get("kind") != "python" or not spec.get("reads") or spec.get("pieces") == "span":
            continue  # span_clips is used by LLM functions, one level per list of spans
        name = key.split("@")[0]
        out.append(Fn(name, "makes" if spec.get("pieces") else "adds", spec["reads"], spec.get("writes", {}), spec.get("pieces"),
                      name, source="plugin"))
    for p in paths or []:
        out += llm_functions(yaml.safe_load(open(p)) or {})
    for fn in out:
        fn.weight = weights.get(fn.name, {})
    return out


@dataclass
class Coll:
    """One collection of the plan: a level's pieces, or the same pieces with keys added."""
    name: str
    level: tuple
    fn: Fn | None
    source: "Coll | None"
    keys: dict


def _has(keys, reads) -> bool:
    return all(any(a in keys or (a == "text" and any(t == "text" for t in keys.values())) for a in r.split("|")) for r in reads)


class Planner:
    def __init__(self, fns: list[Fn], start=("video",), max_depth=3, max_adds=4):
        self.fns, self.max_depth, self.max_adds = fns, max_depth, max_adds
        self.root = Coll("videos", ("file",), None, None, {k: ("video" if k == "video" else "text") for k in start})
        self.colls = [self.root]

    def score(self, fn: Fn) -> tuple:
        w = fn.weight
        return (-(w.get("quality") if w.get("quality") is not None else 0.5), w.get("usd_per_min", 0.0), w.get("seconds_per_min", 0.0))

    def chain(self, c: Coll) -> list:
        out = []
        while c is not None and c.fn is not None:
            out.append(c)
            c = c.source
        return out[::-1]

    def cost(self, c: Coll) -> tuple:
        """A chain is as good as the product of its steps' qualities (each step can only lose), then as cheap as
        the sum of their USD and seconds; fewer steps break a tie."""
        q, usd, sec, steps = 1.0, 0.0, 0.0, self.chain(c)
        for x in steps:
            s = self.score(x.fn)
            q, usd, sec = q * -s[0], usd + s[1], sec + s[2]
        return (round(-q, 6), usd, sec, len(steps))

    def _adds_run(self, c: Coll) -> int:
        n = 0
        while c is not None and c.fn is not None and c.fn.kind == "adds":
            n, c = n + 1, c.source
        return n

    def expand(self):
        """The best collection for every state (a level and the keys it holds), relaxed until nothing improves. A
        level's pieces are one state; each set of keys added to them is another, so a function that reads two keys
        finds the chain that puts both on one document."""
        self.best: dict[tuple, Coll] = {(("file",), frozenset(self.root.keys)): self.root}
        for _ in range(30):
            changed = False
            for src in list(self.best.values()):
                for fn in self.fns:
                    if fn.kind == "index" or not _has(src.keys, fn.reads):
                        continue
                    if fn.kind == "makes":
                        if fn.level in src.level or len(src.level) > self.max_depth:
                            continue
                        lvl, keys = src.level + (fn.level,), dict(fn.writes)
                        slot = (lvl, None)
                    else:
                        if fn.writes and all(k in src.keys for k in fn.writes) or self._adds_run(src) >= self.max_adds:
                            continue
                        lvl, keys = src.level, {**src.keys, **fn.writes}
                        slot = (lvl, frozenset(keys))
                    cand = Coll("", lvl, fn, src, keys)
                    cur = self.best.get(slot)
                    if cur is None or self.cost(cand) < self.cost(cur):
                        self.best[slot] = cand
                        changed = True
            if not changed:
                break
        self.colls = list(self.best.values())

    def best_with(self, path: tuple, need=()) -> Coll | None:
        """The best collection at a level whose documents hold every key in need."""
        cands = [c for (lvl, _), c in self.best.items() if lvl == path and _has(c.keys, need)]
        return min(cands, key=self.cost) if cands else None

    def best_for_level(self, path: tuple) -> Coll | None:
        return self.best.get((path, None)) if len(path) > 1 else self.root

    def offer(self) -> list[dict]:
        """What can be reached from the starting keys: every level with the keys its pieces can come to hold."""
        out = []
        for lvl in sorted({c.level for c in self.colls}, key=lambda p: (len(p), p)):
            base = self.best_for_level(lvl)
            keys = sorted({k for c in self.colls if c.level == lvl for k in c.keys})
            out.append({"level": " > ".join(lvl[1:]) or "file", "chain": [x.fn.name for x in self.chain(base)] if base else [],
                        "keys": {k: [x.fn.name for x in self.chain(self.best_with(lvl, [k]))] for k in keys}})
        return out

    def plan(self, targets: list[str]):
        chosen: dict[int, Coll] = {}
        indexes, unmet = [], []
        for t in targets:
            lvl, _, idx = t.partition("@")
            lvl, _, key = lvl.partition(".")
            path = ("file",) + tuple(x for x in lvl.split(">") if x and x != "file")
            idx_fn = next((f for f in self.fns if f.kind == "index" and f.level == idx), None) if idx else None
            need = ([key] if key else []) + (list(idx_fn.reads) if idx_fn else [])
            c = self.best_with(path, need) if need else self.best_for_level(path)
            if c is None:
                why = f"no chain reaches {key or 'this level'}" if key else "no chain of functions makes this level"
                if idx and idx_fn is None:
                    why = f"no index named {idx}"
                elif idx_fn is not None and self.best_for_level(path) is not None:
                    why = f"{idx} reads {idx_fn.reads}; {'>'.join(path)} has {sorted(self.best_for_level(path).keys)}"
                unmet.append((t, why))
                continue
            if idx_fn is not None and idx_fn.only_on and path[-1] not in idx_fn.only_on:
                unmet.append((t, f"{idx} indexes only {idx_fn.only_on}"))
                continue
            for x in self.chain(c):
                chosen[id(x)] = x
            if idx_fn is not None:
                indexes.append((c, idx_fn))
        steps = sorted(chosen.values(), key=lambda c: (len(c.level), len(self.chain(c))))
        for c in steps:
            c.name = "_".join(c.level[1:]) if c.fn.kind == "makes" else "_".join(c.level[1:] or ("videos",)) + f"_{c.fn.name}"
        return steps, indexes, unmet


def to_manifest(steps, indexes, namespace="decomp", bucket_fields=("asset_id",)) -> dict:
    colls = []

    def passthrough(c: Coll) -> list:
        """Keys a collection keeps from its source: an added-key step keeps everything its source holds."""
        out = list(bucket_fields)
        if c.fn and c.fn.kind == "adds" and c.source is not None and c.source.fn is not None:
            out += CARRY + [FIELD.get(k, k) for k in c.source.keys if k not in ("span",)]
        return [{"source_path": f} for f in dict.fromkeys(out)]

    def fe(fn: Fn, c: Coll | None, src_is_bucket: bool):
        e = {"feature_extractor_name": fn.extractor, "version": "v1", "field_passthrough": passthrough(c) if c else [{"source_path": f} for f in bucket_fields]}
        if fn.inputs:
            e["input_mappings"] = {k: (k if src_is_bucket else FIELD.get(v, v)) for k, v in fn.inputs.items()}
        if fn.params:
            e["parameters"] = dict(fn.params)
        return e

    for c in steps:
        src_bucket = c.source.fn is None
        what = {"makes": "Pieces", "adds": "Keys added"}[c.fn.kind]
        colls.append({"name": c.name, "namespace": namespace,
                      "description": f"{what} at {' > '.join(c.level[1:]) or 'the video'}, by {c.fn.name}.",
                      "source": {"type": "bucket", "bucket": "videos"} if src_bucket else {"type": "collection", "collection": c.source.name},
                      "feature_extractor": fe(c.fn, c, src_bucket)})
    retrievers = []
    for c, fn in indexes:
        name = f"{c.name or 'videos'}__{fn.level}"
        colls.append({"name": name, "namespace": namespace, "description": f"The {fn.level} index on {c.name or 'the videos'}, one document per piece.",
                      "source": {"type": "collection", "collection": c.name} if c.fn else {"type": "bucket", "bucket": "videos"},
                      "feature_extractor": fe(fn, None, c.fn is None)})
        kind = "text" if fn.query.startswith("text") else ("image" if "photo" in fn.query else "audio")
        retrievers.append({"name": f"search_{name}", "namespace": namespace, "description": f"{c.name}: search by {fn.query}.",
                           "collections": [name],
                           "input_schema": {"query": {"type": kind, "required": True, "description": f"Search {c.name} by {fn.query}."}},
                           "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                                       "parameters": {"searches": [{"feature_uri": f"mixpeek://{fn.extractor}@v1/{fn.vector}",
                                                                    "query": {"input_mode": "text" if kind == "text" else "content", "value": "{{INPUT.query}}"},
                                                                    "top_k": 50}], "final_top_k": 50}}]})
    return {"version": "1.0", "metadata": {"name": namespace, "description": "Written by minipeek resolve."},
            "namespaces": [{"name": namespace, "description": "A decomposition planned from picked keys."}],
            "buckets": [{"name": "videos", "namespace": namespace, "schema": {"properties": {"video": {"type": "video", "required": True},
                                                                                             **{f: {"type": "string"} for f in bucket_fields}}}}],
            "collections": colls, "retrievers": retrievers}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minipeek resolve")
    ap.add_argument("functions", nargs="*", help="YAML files with llm_functions")
    ap.add_argument("--has", action="append", default=None, help="a key the starting representation already holds (default: video)")
    ap.add_argument("--target", action="append", default=[])
    ap.add_argument("--weights", help="JSON: function name -> {quality, usd_per_min, seconds_per_min, metric}")
    ap.add_argument("--namespace", default="decomp")
    ap.add_argument("--offer", "--reachable", dest="offer", action="store_true",
                    help="list every level and key reachable from the starting keys, with the best chain to each")
    ap.add_argument("--json", action="store_true", help="with --offer: print JSON")
    ap.add_argument("--measure", metavar="VIDEOS_JSON",
                    help="run every function that can make a keyed target on these videos and score it (minipeek.measure)")
    ap.add_argument("--keys", help="with --measure: KEYS.yaml, where the truth for each target is")
    ap.add_argument("--weights-out", help="with --measure: write the measured weights here")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    fns = load_functions(a.functions, json.load(open(a.weights)) if a.weights else {})
    if a.measure:
        from . import measure as ms

        if not a.keys:
            ap.error("--measure needs --keys")
        w = ms.measure(fns, a.target, ms.videos_from(a.measure), ms.load_keys(a.keys), start=tuple(a.has or ["video"]),
                       log=lambda m: print(m, file=sys.stderr))
        for fn in fns:
            if fn.name in w:
                fn.weight = {**fn.weight, **w[fn.name]}
        if a.weights_out:
            Path(a.weights_out).write_text(json.dumps(w, indent=1))
    P = Planner(fns, start=tuple(a.has or ["video"]))
    P.expand()
    if a.offer:
        off = P.offer()
        if a.json:
            print(json.dumps(off, indent=1))
            return
        for lv in off:
            print(f"{lv['level']}   <- {' -> '.join(lv['chain']) or 'given'}")
            for k, ch in lv["keys"].items():
                print(f"    {k:18s} <- {' -> '.join(ch) or 'given'}")
        return
    steps, indexes, unmet = P.plan(a.target)
    for t, why in unmet:
        print(f"unmet {t}: {why}", file=sys.stderr)
    for c in steps:
        print(f"{c.name:34s} {c.fn.name:18s} from {c.source.name or 'videos'}", file=sys.stderr)
    for c, fn in indexes:
        print(f"{(c.name or 'videos') + '__' + fn.level:34s} {fn.name:18s} index", file=sys.stderr)
    text = yaml.safe_dump(to_manifest(steps, indexes, a.namespace), sort_keys=False, width=120)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
