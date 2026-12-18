"""Plan a decomposition from a spec, with functions found in the model registry, and write its manifest.

    minipeek resolve SPEC.yaml [-o manifest.yaml]                       # plan by the registry's ranking
    minipeek resolve SPEC.yaml --measure VIDEOS.json [-o manifest.yaml]  # plan by what scores best on your videos
    minipeek resolve SPEC.yaml --offer                                  # every level and key the candidates reach
    minipeek decompose SPEC.yaml FOLDER [--namespace NS] [-o manifest.yaml]  # all of it, then applied to the folder

minipeek has no functions of its own. The spec names the levels you want, in your words, and what each must be:

    llm: gemini-3-5-flash-lite            # a registry record, for the levels you ask a question for
    levels:
      scene:   {need: {reads: video, writes: [spans], pieces: true}, words: shot boundaries}
      stem:    {need: {reads: video, writes: audio, pieces: true}, words: separate voice and music}
      beats:   {adds_to: stem, need: {reads: audio, writes: number, pieces: false}, words: tempo beat tracking}
      section: {ask: {question: "Split this ad into its sections.", field: role, list: [Opening, Middle, Close]}}
    truth: {file: answers.yaml, objects: ads, match: asset_id, levels: {scene: {spans: scenes, tolerance_s: 0.5}}}

For each level, the registry's retriever (the mixpeek-models listing) is asked for every function whose contract fits
the need, ranked by the level's words, and each is read back as its full record (minipeek.cards). A level with a
question gets an LLM function from it. A level found nowhere is reported unmet: there is no fallback.

A function either makes a level (pieces with their own span and lineage, so the next function runs on them) or adds
keys to the level it reads. Where several chains reach a level, the plan takes the best by weights: the product of
its steps' quality, then USD and seconds per minute of video. --measure finds those weights (minipeek.measure): each
candidate for a level the truth covers runs on your videos on its own and is scored against the truth; an unmeasured
candidate keeps the retriever's order. The plan is written as a manifest whose extractors: name each function by its
registry record (source: {catalog: <id>}), so applying it anywhere fetches the same functions.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# a piece made from a list of spans (split_windows_field): its own clip, picture and span
CLIP = {"video": "video", "image": "image", "span": "spans"}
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
    source: str = "registry"       # registry | llm | plugin (a structural split, no model)
    weight: dict = field(default_factory=dict)
    card: str | None = None        # the registry record that runs it (source registry)
    rank: int = 0                  # its place in the registry retriever's answer for its level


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
            # the spans become pieces with their own clips, each element's other fields on its piece: a structural
            # split (multimodal_extractor's split_windows_field), no model
            item = ((props.get(p["from"]) or {}).get("items") or {}).get("properties") or {}
            keep = {k: _type(v) for k, v in item.items() if k not in ("start", "end")}  # each span's values ride on its piece
            out.append(Fn(f"{p['level']}_clips", "makes", [p["from"], "video"], {**keep, **CLIP}, p["level"], "multimodal_extractor",
                          {"video": "video"}, {"split_windows_field": p["from"], "run_multimodal_embedding": False},
                          source="plugin"))
    return out


def ask_function(level: str, ask: dict, llm: str | None) -> dict:
    """An LLM function for a level the spec asks a question for. By default it reads the video and answers with spans,
    each with a value from its list, which become the level's pieces. With reads: <a text key> and pieces: false it
    reads that key on each piece of the level it adds to and answers one value from its list."""
    if not llm:
        raise ValueError(f"level {level} asks a question, and the spec names no llm (a registry record id)")
    field_ = ask.get("field", "label")
    values = list(ask.get("list") or [])
    reads = ask.get("reads", "video")
    choose = f" Answer with one of: {', '.join(values)}." if values else ""
    value = {"type": "string", **({"enum": values} if values else {})}
    if ask.get("pieces", True) is False:
        prompt = ask["question"].strip() + choose + (f"\n\n{{{reads}}}" if reads != "video" else "")
        return {"name": f"ask_{level}", "reads": [reads], "prompt": prompt, "model": llm,
                "output_schema": {"type": "object", "properties": {field_: value}, "required": [field_]}}
    prompt = ask["question"].strip() + (f" Give each a {field_}, one of: {', '.join(values)}." if values else "")
    item = {"start": {"type": "number"}, "end": {"type": "number"}, field_: value}
    key = f"{level}_spans"
    return {"name": f"ask_{level}", "reads": [reads], "prompt": prompt, "model": llm,
            "output_schema": {"type": "object", "properties": {key: {"type": "array", "items": {
                "type": "object", "properties": item, "required": ["start", "end", field_]}}}, "required": [key]},
            "pieces": {"from": key, "level": level}}


def spec_functions(spec: dict, weights: dict | None = None) -> tuple[list[Fn], list[str]]:
    """Every candidate for every level of a decomposition spec, and the targets to plan.

    A level says where it comes from (from: file, or another level) and what it needs: a contract the registry's
    functions are matched on (need: {reads, writes, pieces}, found through the registry's retriever with the level's
    words), or a question for an LLM (ask: {question, list, field}), or both, to compare. A level that adds keys to
    another (on: <level>) is planned as that level's key. Nothing here names a function: the registry offers them."""
    from . import cards, registry

    llm = spec.get("llm")
    if llm:
        rec = next((r for r in registry.catalog() if r.get("id") == llm), None)
        llm = ((rec or {}).get("identity") or {}).get("api_name") or llm
    fns, targets = [], []
    levels = spec.get("levels") or {}

    def path(name: str) -> str:
        L = levels.get(name) or {}
        parent = L.get("adds_to") or L.get("from") or "file"
        return name if parent == "file" else f"{path(parent)}>{name}"

    for level, L in levels.items():
        found = []
        if L.get("need"):
            n = L["need"]
            found = cards.discover(n.get("reads"), n.get("writes"), n.get("pieces"), L.get("words", ""))
            for rank, rec in enumerate(found):
                c = rec["function"]["contract"]
                writes = dict(c["writes"])
                if c["pieces"] and any("video" in r.split("|") for r in c["reads"]):
                    writes = {"video": "video", **writes}  # a piece of a video is a span of it, so the next function reads it
                fns.append(Fn(f"{level}:{rec['id']}", "makes" if c["pieces"] else "adds", list(c["reads"]), writes,
                              level if c["pieces"] else None, f"{level}_{rec['id'].replace('-', '_')}",
                              params=dict(L.get("params") or {}), card=rec["id"], rank=rank))
        if L.get("ask"):
            fns += llm_functions({"llm_functions": [ask_function(level, L["ask"], llm)]})
        if L.get("adds_to"):  # adds keys to another level: the target is that level holding the key it adds
            key = (L.get("ask") or {}).get("field") if L.get("ask") else None
            key = key or (next(iter(found[0]["function"]["contract"]["writes"])) if found else level)
            targets.append(f"{path(L['adds_to'])}.{key}")
        else:
            targets.append(path(level))
        # keys the level must hold (keys: [speaker]): a target each, so the plan takes a chain whose pieces hold them
        targets += [f"{path(level)}.{k}" for k in L.get("keys") or []]
    for fn in fns:
        fn.weight = (weights or {}).get(fn.name, {})
    return fns, targets


@dataclass
class Coll:
    """One collection of the plan: a level's pieces, or the same pieces with keys added."""
    name: str
    level: tuple
    fn: Fn | None
    source: "Coll | None"
    keys: dict
    where: dict | None = None      # only the source's pieces that meet this filter are read (source_filters)


def _has(keys, reads) -> bool:
    return all(any(a in keys or (a == "text" and any(t == "text" for t in keys.values())) for a in r.split("|")) for r in reads)


class Planner:
    def __init__(self, fns: list[Fn], start=("video",), max_depth=3, max_adds=4):
        self.fns, self.max_depth, self.max_adds = fns, max_depth, max_adds
        self.root = Coll("videos", ("file",), None, None, {k: ("video" if k == "video" else "text") for k in start})
        self.colls = [self.root]

    def score(self, fn: Fn) -> tuple:
        w = fn.weight
        # an unmeasured candidate counts 0.5, less a little per place down the registry retriever's answer for its level
        q = w.get("quality") if w.get("quality") is not None else 0.5 - 0.001 * fn.rank
        return (-q, w.get("usd_per_min", 0.0), w.get("seconds_per_min", 0.0))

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
        self.best: dict[tuple, Coll] = {(self.root.level, frozenset(self.root.keys)): self.root}
        for _ in range(30):
            changed = False
            for src in list(self.best.values()):
                for fn in self.fns:
                    if fn.kind == "index" or not _has(src.keys, fn.reads):
                        continue
                    if fn.kind == "makes":
                        # max_depth counts levels below the root (None: no limit; a level never repeats on a path)
                        if fn.level in src.level or (self.max_depth is not None
                                                     and len(src.level) - len(self.root.level) >= self.max_depth):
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
            # an added-key collection is named by what adds them: a registry function's extractor name holds its level
            # and record (beat_grid_librosa_beat_track), an LLM function's its own name
            c.name = "_".join(c.level[1:]) if c.fn.kind == "makes" else "_".join(c.level[1:] or ("videos",)) + f"_{c.fn.extractor if c.fn.card else c.fn.name}"
        return steps, indexes, unmet


# what an index reads on a level's pieces, by the input type its extractor takes
INDEX_FIELD = {"image": "thumbnail_url", "audio": "audio_url", "video": "video_segment_url"}
QUERY_KINDS = {"text": "text", "image": "image", "audio": "audio"}


def index_plan(spec: dict, steps, namespace: str) -> tuple[list, list]:
    """Index collections and retrievers for every level the spec indexes (index: [registry record ids, or
    {model, field}]), and one tree retriever per query kind that searches every indexed level and rolls up to the root.

    Each record's own wiring says which extractor carries it and what feature URI it writes; the level's pieces say
    which field it reads (a picture, a text key, a sound, a clip). A record that cannot read anything the level holds
    is refused, by name."""
    from . import registry

    recs = {r["id"]: r for r in registry.catalog()}
    by_level = {c.level[-1]: c for c in steps if c.fn.kind == "makes"}
    colls, retrs, tree = [], [], {}
    for level, L in (spec.get("levels") or {}).items():
        for ix in L.get("index") or []:
            ix = {"model": ix} if isinstance(ix, str) else dict(ix)
            rec = recs.get(ix["model"])
            if rec is None:
                raise ValueError(f"level {level} indexes {ix['model']}, which the registry does not have")
            c = by_level.get(level)
            if c is None:
                raise ValueError(f"level {level} has an index but no plan made the level")
            keys = c.keys
            mods = (rec.get("task") or {}).get("modalities_in") or []
            field_, typ = ix.get("field"), None
            for m in ("image", "audio", "video", "text"):
                if field_ or m not in mods:
                    continue
                if m == "text":
                    tk = [k for k, t in keys.items() if t == "text"]
                    if tk:
                        field_, typ = FIELD.get(tk[0], tk[0]), "text"
                elif m in keys or (m == "image" and "video" in keys) or (m == "audio" and "audio" in keys):
                    field_, typ = INDEX_FIELD[m], m
            if not field_:
                raise ValueError(f"{ix['model']} reads {mods}; level {level}'s pieces hold {sorted(keys)}")
            typ = typ or ix.get("type") or "text"
            wiring = (rec.get("mixpeek_wiring") or {})
            ext = next((e["extractor"] for e in wiring.get("extractors") or []
                        if not e["extractor"].startswith(("multimodal_extractor", "web_scraper", "document_graph"))), None)
            if not ext:
                raise ValueError(f"{ix['model']} has no extractor that indexes a {typ} on its own")
            name, ver = ext.split("@")
            uri = next(u for u in wiring.get("feature_uris") or [] if u.startswith(f"mixpeek://{ext}/"))
            short = rec["id"].replace("-", "_")
            cname = f"{c.name}__{short}"
            fe = {"feature_extractor_name": name, "version": ver, "input_mappings": {typ if typ != "video" else "video": field_},
                  "field_passthrough": [{"source_path": "asset_id"}]}
            if name == "face_identity_extractor":
                fe["parameters"] = {"output_mode": "per_image"}
            if name == "audio_fingerprint_extractor":
                fe["input_mappings"] = {"audio" if typ == "audio" else "video": field_}
                fe["parameters"] = {"model": (rec.get("identity") or {}).get("hub_id"), "segment_duration_sec": 5, "segment_hop_sec": 2.5}
            colls.append({"name": cname, "namespace": namespace, "description": f"{rec['id']} on {c.name}, one document per piece.",
                          "source": {"type": "collection", "collection": c.name}, "feature_extractor": fe})
            for q in [m for m in mods if m in QUERY_KINDS]:
                if q == "text" and typ != "text" and "text" not in mods:
                    continue
                if q == "video":
                    continue
                retrs.append(_search(namespace, f"{cname}__{q}", [cname], [uri], q))
                tree.setdefault(q, []).append((cname, uri))
    for q, pairs in tree.items():
        r = _search(namespace, f"tree__{q}", [c for c, _ in pairs], [u for _, u in pairs], q)
        # every level's hits, fused, then the best per root: search them all and roll up to the object they came from;
        # to roll up to another level instead, group on ancestors.<level> (minipeek search --rollup <level>)
        r["stages"].append({"stage_name": "rollup", "stage_id": "group_by", "stage_type": "reduce",
                            "parameters": {"group_by_field": "root_object_id", "max_per_group": 1, "output_mode": "first"}})
        retrs.append(r)
    return colls, retrs


def _search(namespace: str, name: str, collections: list, uris: list, kind: str) -> dict:
    mode = "text" if kind == "text" else "content"
    return {"name": name, "namespace": namespace, "collections": collections,
            "input_schema": {"query": {"type": kind, "required": True, "description": f"Search by {kind}."}},
            "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                        "parameters": {"searches": [{"feature_uri": u, "query": {"input_mode": mode, "value": "{{INPUT.query}}"},
                                                     "top_k": 200} for u in uris],
                                       **({"fusion": "rrf"} if len(uris) > 1 else {}), "final_top_k": 200}}]}


def to_manifest(steps, indexes, namespace="decomp", bucket_fields=("asset_id",)) -> dict:
    colls = []
    declared: dict[str, dict] = {}

    def passthrough(c: Coll) -> list:
        """Keys a collection keeps from its source: an added-key step keeps everything its source holds."""
        out = list(bucket_fields)
        if c.fn and c.fn.kind == "adds" and c.source is not None and c.source.fn is not None:
            out += CARRY + [FIELD.get(k, k) for k in c.source.keys if k not in ("span",)]
        return [{"source_path": f} for f in dict.fromkeys(out)]

    def fe(fn: Fn, c: Coll | None, src_is_bucket: bool):
        e = {"feature_extractor_name": fn.extractor, "version": "v1", "field_passthrough": passthrough(c) if c else [{"source_path": f} for f in bucket_fields]}
        if fn.card:  # a registry function reads its row's media itself; the manifest names it under extractors:
            declared.setdefault(fn.extractor, {"name": fn.extractor, "version": "v1", "namespace": namespace,
                                               "source": {"catalog": fn.card}})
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
                      "source": {"type": "bucket", "bucket": "videos"} if src_bucket else
                      {"type": "collection", "collection": c.source.name, **({"source_filters": c.where} if c.where else {})},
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
            **({"extractors": list(declared.values())} if declared else {}),
            "buckets": [{"name": "videos", "namespace": namespace, "schema": {"properties": {"video": {"type": "video", "required": True},
                                                                                             **{f: {"type": "string"} for f in bucket_fields}}}}],
            "collections": colls, "retrievers": retrievers}


def tree_manifest(spec: dict, steps, indexes, namespace: str) -> dict:
    """The whole tree as one manifest: every level the plan makes, the indexes the spec puts on any level, a retriever
    per level and index, and one per query kind over every level rolled up to the root."""
    m = to_manifest(steps, indexes, namespace)
    colls, retrs = index_plan(spec, steps, namespace)
    m["collections"] += colls
    m["retrievers"] = (m.get("retrievers") or []) + retrs
    return m


def decompose(spec_path: str, folder: str, namespace: str = "decomp", out: str | None = None, measure: bool = True,
              log=print) -> dict:
    """The whole loop in one call: the folder's videos, every level's candidates from the registry, each measured
    against the spec's truth where it has one, the plan, its manifest written, and the manifest applied to the folder.
    -> {manifest, weights, picked, documents}."""
    from . import manifest as mf
    from . import measure as ms
    from .cli import _seeded
    from .service import Service

    spec = yaml.safe_load(open(spec_path)) or {}
    fns, targets = spec_functions(spec)
    videos = ms.videos_from_folder(folder)
    log(f"{len(videos)} videos in {folder}; {len(fns)} candidates for {len(targets)} levels")
    weights = {}
    if measure and spec.get("truth"):
        weights = ms.measure(fns, targets, videos, ms.load_keys(spec["truth"], base=Path(spec_path).parent), log=log)
        for fn in fns:
            if fn.name in weights:
                fn.weight = {**fn.weight, **weights[fn.name]}
    P = Planner(fns)
    P.expand()
    steps, indexes, unmet = P.plan(targets)
    for t, why in unmet:
        log(f"unmet {t}: {why}")
    picked = {c.name: c.fn.card or c.fn.name for c in steps}
    for c in steps:
        w = c.fn.weight
        log(f"{c.name:36s} {c.fn.card or c.fn.name:28s}" + (f" scored {w['quality']} ({w.get('metric')})" if "metric" in w else ""))
    text = yaml.safe_dump(tree_manifest(spec, steps, indexes, namespace), sort_keys=False, width=120)
    path = Path(out or f"{namespace}.manifest.yaml")
    path.write_text(text)
    log(f"manifest: {path}")
    svc = Service()
    r = mf.apply(svc, _seeded(text, folder), params={"namespace": namespace})
    ns = svc.ns(namespace)
    docs = {c["collection_name"]: len(ns.rows("collections", c["collection_id"])) for c in ns.list("collections")}
    log("documents: " + ", ".join(f"{k} {v}" for k, v in docs.items()))
    errors = [b.get("errors") for b in (r.get("seed_batches") if isinstance(r, dict) else []) or [] if b.get("errors")]
    return {"manifest": str(path), "weights": weights, "picked": picked, "documents": docs, "unmet": unmet, "errors": errors}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minipeek resolve")
    ap.add_argument("spec", help="the decomposition spec: levels (need or ask), llm, and truth to measure against")
    ap.add_argument("--has", action="append", default=None, help="a key the starting representation already holds (default: video)")
    ap.add_argument("--weights", help="JSON: candidate name -> {quality, usd_per_min, seconds_per_min, metric}")
    ap.add_argument("--namespace", default="decomp")
    ap.add_argument("--offer", "--reachable", dest="offer", action="store_true",
                    help="list every level and key reachable from the starting keys with the spec's candidates")
    ap.add_argument("--json", action="store_true", help="with --offer: print JSON")
    ap.add_argument("--measure", metavar="VIDEOS_JSON",
                    help="run every candidate for each level the spec's truth covers on these videos and score it")
    ap.add_argument("--weights-out", help="with --measure: write the measured weights here")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    spec = yaml.safe_load(open(a.spec)) or {}
    fns, targets = spec_functions(spec, json.load(open(a.weights)) if a.weights else {})
    if a.measure:
        from . import measure as ms

        if not spec.get("truth"):
            ap.error("--measure needs a truth: block in the spec")
        w = ms.measure(fns, targets, ms.videos_from(a.measure), ms.load_keys(spec["truth"], base=Path(a.spec).parent),
                       start=tuple(a.has or ["video"]), log=lambda m: print(m, file=sys.stderr))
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
    steps, indexes, unmet = P.plan(targets)
    for t, why in unmet:
        print(f"unmet {t}: {why}", file=sys.stderr)
    for c in steps:
        print(f"{c.name:34s} {c.fn.name:34s} from {c.source.name or 'videos'}", file=sys.stderr)
    text = yaml.safe_dump(tree_manifest(spec, steps, indexes, a.namespace), sort_keys=False, width=120)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
