"""Plan a decomposition from target keys, and write it as a manifest.

    minipeek resolve FUNCTIONS.yaml --target 'beat>face' --target 'line@text' [--weights W.json] [-o manifest.yaml]

A decomposition is a tree of levels. The root is the file (a video). A level is a kind of piece: the scenes cut from
the video, the faces found in a scene, the beats a model read. Every piece is its own document, with lineage to the
one it was cut from, so any function can run on it next. An index (an embedding) is never a level: it is a vector on
the pieces of a level, written as a collection with one document per piece.

Functions come from three places, each with typed reads and writes:
  - the built-in extractors (BUILTINS below, from Mixpeek's catalog: input_schema, output_schema, supported types);
  - Python plugins that declare reads, writes and pieces in @extractor;
  - LLM functions in FUNCTIONS.yaml: a prompt, the keys it reads, and an output schema whose list of {start, end}
    becomes pieces through span_clips.

A function "makes" a level (pieces), "adds" keys to its input's level (one document per input), or "indexes" a level.
Key types: video, image, audio, text, spans. A function runs where every key it reads is on one collection, because
a collection reads one source.

Targets name levels by path ("beat>face": the faces in each beat) and indexes by "@" ("scene@clap"). Where several
functions can make the same level, the resolver takes the best by measured weights: quality first, then cost (USD and
seconds per minute of video). Steps shared by several targets run once.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# ---- the built-in extractors, typed ------------------------------------------------------------------------------
# reads: keys on the source collection. makes/adds/index: what it writes. mapping: input_mappings from key to field.
CLIP = {"video": "video", "image": "image", "span": "spans"}
BUILTINS = [
    {"name": "mm_scenes", "makes": "scene", "reads": ["video"], "writes": CLIP,
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "scene", "scene_detection_threshold": 0.3, "run_multimodal_embedding": False}},
    {"name": "mm_segments", "makes": "segment", "reads": ["video"], "writes": CLIP,
     "extractor": "multimodal_extractor", "inputs": {"video": "video"},
     "params": {"split_method": "time", "time_split_interval": 3, "run_multimodal_embedding": False}},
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
# the field each key type is read from on a piece document
FIELD = {"video": "video_segment_url", "image": "thumbnail_url", "text": "text", "spans": None, "audio": "video_segment_url"}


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
    spans_key: str | None = None   # an LLM function: the key its list of spans is written under
    weight: dict = field(default_factory=dict)


def load_functions(path: str | None, weights: dict) -> list[Fn]:
    from . import plugins

    plugins.load()
    out = []
    for b in BUILTINS:
        kind = "makes" if b.get("makes") else "index"
        out.append(Fn(b["name"], kind, b["reads"], b.get("writes", {}), b.get("makes") or b.get("index"), b["extractor"],
                      b.get("inputs", {}), b.get("params", {}), b.get("only_on"), b.get("vector"), b.get("query")))
    for key, spec in plugins.REGISTRY.items():
        if spec.get("kind") != "python" or not spec.get("reads"):
            continue
        name, ver = key.split("@")
        if spec.get("pieces") == "span":
            continue  # span_clips is used by LLM functions below, one level per spans key
        out.append(Fn(name, "makes" if spec.get("pieces") else "adds", spec["reads"], spec.get("writes", {}), spec.get("pieces"), name))
    doc = yaml.safe_load(open(path)) if path else {}
    for f in doc.get("llm_functions") or []:
        # the model's reading: one document per input, its spans under json_output.<list>
        lst = next(iter(f["output_schema"]["properties"]))
        out.append(Fn(f["name"], "adds", f.get("reads", ["video"]), {f["spans_key"]: "spans"}, None, "multimodal_extractor",
                      {"video": "video"}, {"split_method": "whole", "run_multimodal_embedding": False, "run_video_description": True,
                                           "description_prompt": f["prompt"], "response_shape": f["output_schema"]},
                      spans_key=f["spans_key"], query=f"json_output.{lst}"))
        out.append(Fn(f"{f['pieces']}_clips", "makes", [f["spans_key"], "video"], dict(CLIP), f["pieces"], "span_clips",
                      params={"field": f"json_output.{lst}"}))
    for fn in out:
        fn.weight = weights.get(fn.name, {})
    return out


@dataclass
class Coll:
    """One collection of the plan: a level's pieces, keys added to them, or an index over them."""
    name: str
    level: tuple
    fn: Fn
    source: "Coll | None"
    keys: dict


class Planner:
    def __init__(self, fns: list[Fn], start=("video",), max_depth=3):
        self.fns, self.max_depth = fns, max_depth
        self.root = Coll("videos", ("file",), None, None, {k: "given" for k in start})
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

    def expand(self):
        """The best collection for every (level, what it holds), relaxed until nothing improves: a child is always
        built on its parent's best producer, so a better scene split carries every level under scenes."""
        self.best: dict[tuple, Coll] = {(("file",), None): self.root}
        for _ in range(20):
            changed = False
            for src in list(self.best.values()):
                for fn in self.fns:
                    if fn.kind == "index":
                        continue
                    if not all(any(a in src.keys for a in r.split("|")) for r in fn.reads):
                        continue
                    if fn.kind == "makes":
                        if fn.level in src.level or len(src.level) > self.max_depth:
                            continue
                        lvl, slot, keys = src.level + (fn.level,), None, dict(fn.writes)
                    else:
                        if fn.writes and all(k in src.keys for k in fn.writes):
                            continue
                        lvl, slot = src.level, fn.name
                        keys = {**{k: v for k, v in src.keys.items() if k in ("video", "image")}, **fn.writes}
                    cand = Coll("", lvl, fn, src, keys)
                    cur = self.best.get((lvl, slot))
                    if cur is None or self.cost(cand) < self.cost(cur):
                        self.best[(lvl, slot)] = cand
                        changed = True
            if not changed:
                break
        self.colls = list(self.best.values())

    def best_for_level(self, path: tuple) -> Coll | None:
        return self.best.get((path, None)) if len(path) > 1 else self.root

    def plan(self, targets: list[str]):
        chosen: dict[int, Coll] = {}
        indexes = []
        unmet = []
        for t in targets:
            lvl, _, idx = t.partition("@")
            path = ("file",) + tuple(x for x in lvl.split(">") if x and x != "file")
            c = self.best_for_level(path) if len(path) > 1 else self.root
            if c is None:
                unmet.append((t, "no chain of functions makes this level"))
                continue
            for x in self.chain(c):
                chosen[id(x)] = x
            if idx:
                fn = next((f for f in self.fns if f.kind == "index" and f.level == idx), None)
                if fn is None:
                    unmet.append((t, f"no index named {idx}"))
                elif fn.only_on and path[-1] not in fn.only_on:
                    unmet.append((t, f"{idx} indexes only {fn.only_on}"))
                elif not all(any(a in c.keys for a in r.split("|")) for r in fn.reads):
                    unmet.append((t, f"{idx} reads {fn.reads}; {'>'.join(path)} has {sorted(c.keys)}"))
                else:
                    indexes.append((c, fn))
        steps = sorted(chosen.values(), key=lambda c: (len(c.level), len(self.chain(c))))
        for c in steps:
            c.name = "_".join(c.level[1:]) if c.fn.kind == "makes" else "_".join(c.level[1:] or ("videos",)) + f"_{c.fn.name}"
        return steps, indexes, unmet


def to_manifest(steps, indexes, namespace="decomp", bucket_fields=("asset_id",)) -> dict:
    pass_through = [{"source_path": f} for f in bucket_fields]
    colls = []

    def fe(fn: Fn, src_is_bucket: bool):
        e = {"feature_extractor_name": fn.extractor, "version": "v1", "field_passthrough": pass_through}
        if fn.inputs:
            e["input_mappings"] = {k: (k if src_is_bucket else (FIELD.get(v) or v)) for k, v in fn.inputs.items()}
        if fn.params:
            e["parameters"] = dict(fn.params)
        return e

    for c in steps:
        src_bucket = c.source.fn is None
        colls.append({"name": c.name, "namespace": namespace,
                      "description": f"{'Pieces' if c.fn.kind == 'makes' else 'Keys added'} at {' > '.join(c.level[1:])}, by {c.fn.name}.",
                      "source": {"type": "bucket", "bucket": "videos"} if src_bucket else {"type": "collection", "collection": c.source.name},
                      "feature_extractor": fe(c.fn, src_bucket)})
    retrievers = []
    for c, fn in indexes:
        name = f"{c.name or 'videos'}__{fn.level}"
        colls.append({"name": name, "namespace": namespace, "description": f"The {fn.level} index on {c.name or 'the videos'}, one document per piece.",
                      "source": {"type": "collection", "collection": c.name} if c.fn else {"type": "bucket", "bucket": "videos"},
                      "feature_extractor": fe(fn, c.fn is None)})
        retrievers.append({"name": f"search_{name}", "namespace": namespace, "description": f"{c.name}: search by {fn.query}.",
                           "collections": [name],
                           "input_schema": {"query": {"type": "text" if fn.query == "text" or fn.query == "text or image" else ("image" if "photo" in fn.query else "audio"),
                                                      "required": True, "description": f"Search {c.name} by {fn.query}."}},
                           "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                                       "parameters": {"searches": [{"feature_uri": f"mixpeek://{fn.extractor}@v1/{fn.vector}",
                                                                    "query": {"input_mode": "text" if fn.query.startswith("text") else "content", "value": "{{INPUT.query}}"},
                                                                    "top_k": 50}], "final_top_k": 50}}]})
    return {"version": "1.0", "metadata": {"name": namespace, "description": "Written by minipeek resolve."},
            "namespaces": [{"name": namespace, "description": "A decomposition planned from target keys."}],
            "buckets": [{"name": "videos", "namespace": namespace, "schema": {"properties": {"video": {"type": "video", "required": True},
                                                                                             **{f: {"type": "string"} for f in bucket_fields}}}}],
            "collections": colls, "retrievers": retrievers}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minipeek resolve")
    ap.add_argument("functions", nargs="?", help="YAML with llm_functions")
    ap.add_argument("--target", action="append", default=[])
    ap.add_argument("--weights", help="JSON: function name -> {quality, usd_per_min, seconds_per_min, metric}")
    ap.add_argument("--namespace", default="decomp")
    ap.add_argument("--reachable", action="store_true", help="list every level reachable from a video, with its best chain")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    P = Planner(load_functions(a.functions, json.load(open(a.weights)) if a.weights else {}))
    P.expand()
    if a.reachable:
        for lvl in sorted({c.level for c in P.colls if c.fn and c.fn.kind == "makes"}, key=lambda p: (len(p), p)):
            c = P.best_for_level(lvl)
            print(f"{' > '.join(lvl[1:]):28s} {' -> '.join(x.fn.name for x in P.chain(c))}")
        return
    steps, indexes, unmet = P.plan(a.target)
    for t, why in unmet:
        print(f"unmet {t}: {why}", file=sys.stderr)
    for c in steps:
        print(f"{c.name:28s} {c.fn.name:18s} from {c.source.name or 'videos'}   weight {c.fn.weight or '-'}", file=sys.stderr)
    for c, fn in indexes:
        print(f"{(c.name or 'videos') + '__' + fn.level:28s} {fn.name:18s} index", file=sys.stderr)
    text = yaml.safe_dump(to_manifest(steps, indexes, a.namespace), sort_keys=False, width=120)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
