"""A language as a manifest: a typed tree of classes in, one manifest out.

    minipeek language SPEC.yaml [-o manifest.yaml] [--namespace NS] [--llm RECORD] [--given GIVEN.yaml] [--plan]
    minipeek language SPEC.yaml FOLDER ...        # the same, then applied to the folder's files

The spec is a language, not a pipeline. It says what things are and how each is taken apart, and names no function:

    start: {class: <class>, has: {<key>: video}}
    tree:                                  # a place: one class, reached through one slot
      class: <class>
      name: ...            says: ...
      breakdowns:
        - key: <breakdown>     required: true
          slots:
            - {key: <slot>, required: true, type: seconds|text|share|video|audio|image|number|...}   # a value
            - {key: <slot>, list: <list>}                                                           # a label from a closed list
            - {key: <slot>, holds:  {class: ..., many: true, breakdowns: [...]}}    # parts of this thing
            - {key: <slot>, points: {class: ..., breakdowns: [...]}}                # a thing of its own
            - {key: <slot>, value:  {class: ..., breakdowns: [...]}}                # a value with parts
    lists: {<list>: {name, values: [{id, label, says}]}}

Everything that fills it comes from the model registry (MINIPEEK_REGISTRY_CATALOG, read locally):

- **A place that holds many parts is a collection.** Its function is a registry record whose contract fits by type:
  it reads what the parent's pieces hold, makes pieces, and writes what defines a part there (a span, a box, a file of
  its own). Among the functions that fit, the one whose own description is closest to the language's words for the
  place is taken, and only where the match is mutual: the place must also be among that function's closest places. A
  place no function claims is cut by the LLM record, with a question written from the language's own words; a place
  the LLM cannot cut is reported unmet.
- **A single thing a piece holds or points at** (a clip's picture, a line's copy, a stem's sound) is the piece
  itself where the piece already holds what the thing requires, so its breakdowns hang off the same collection.
- **A required text nothing wrote** is asked of the LLM record per piece, in the language's words for that slot.
- **A closed list is a taxonomy**: a collection of the list's own rows (each value's label and what the language says
  it is), embedded with the model that indexes the level, and joined to the level by retrieval.
- **An index** sits on every level, one per kind of thing its pieces hold (words, a picture, a sound, a face),
  each the registry's best-ranked record for that kind.
- **Search** runs over every level at once: the matching pieces with their lineage, and the roots ranked.

Nothing here names a model, a function or a customer's word. The plan says, for every place, what filled it and why,
or what is missing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import registry

# what a function's contract calls the things a piece is made of, and where a piece keeps each
PIECE_FIELDS = {"video": "video_segment_url", "image": "thumbnail_url", "audio": "audio_url", "text": "text"}
# a part's extent: what makes it a part, as against what is said about it
EXTENT = ("span", "box", "audio", "image")
# the kinds of query a search takes, and the kinds of piece each reads
QUERY_READS = {"text": ("text", "image", "audio"), "image": ("image",), "audio": ("audio",)}
MUTUAL = 2  # a function takes a place only when the place's slot is among this many of the function's closest


@dataclass
class Level:
    """A collection of pieces: where it reads from, what its pieces hold, and what filled it."""
    name: str
    source: dict
    keys: dict                      # type -> field on the piece
    fn: dict | None = None          # the feature_extractor block
    how: str = ""                   # what filled it, in words
    category: str = ""
    depth: int = 0
    fields: dict = field(default_factory=dict)   # the language's slot key -> the field that holds it
    lists: list = field(default_factory=list)    # (slot key, list name) labelled on this level
    made_by: str | None = None
    ld: int = 0                     # the place's depth in the language: 0 the given object, 1 the start class, ...
    place: str = ""                 # the place it is, as the path of slots from the start class ("" for a level that only adds values)
    cls: str = ""


def _words(*parts) -> str:
    return " ".join(p for p in parts if p)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


class Composer:
    def __init__(self, spec: dict, namespace: str = "decomposition", llm: str | None = None, given: dict | None = None,
                 bucket: str = "objects", carry: tuple = ("asset_id",), judge: str | None = None, optional_lists: bool = False):
        self.spec, self.ns, self.bucket, self.carry = spec, namespace, bucket, list(carry)
        self.given = {**(spec.get("given") or {}), **(given or {})}   # what a place's function is told to look for
        self.catalog = registry.catalog()
        self.fns = [r for r in self.catalog if r.get("function")]
        self.llm = next((r for r in self.catalog if r.get("id") == llm), None) if llm else None
        if llm and not self.llm:
            raise SystemExit(f"--llm {llm}: the registry has no such record")
        # the record that judges which function makes a place's parts: a few short questions, so it can be a stronger one
        self.judge = next((r for r in self.catalog if r.get("id") == judge), None) if judge else self.llm
        if judge and not self.judge:
            raise SystemExit(f"--judge {judge}: the registry has no such record")
        self.optional_lists = optional_lists
        self._min_ld = None
        self.levels: list[Level] = []
        self.extra: list[dict] = []     # collections that are not levels (an LLM's spans before they are split)
        self.cards: dict = {}           # extractor name -> registry id
        self.report: list[dict] = []
        self.indexers = self._indexers()

    # ------------------------------------------------------------------ the registry, read by kind
    def _indexers(self) -> dict:
        """The registry's best-ranked record that indexes each kind of thing on its own: {kind: {id, extractor, uri, reads}}."""
        out: dict = {}
        for r in sorted(self.catalog, key=lambda r: -(r.get("rank_score") or 0)):
            t, w = r.get("task") or {}, r.get("mixpeek_wiring") or {}
            ext = next((e["extractor"] for e in w.get("extractors") or []
                        if not e["extractor"].startswith(("multimodal_extractor", "web_scraper", "document_graph"))), None)
            uri = next((u for u in w.get("feature_uris") or [] if ext and u.startswith(f"mixpeek://{ext}/")), None)
            if not uri or t.get("category") not in ("embedding", "face"):
                continue
            mods = t.get("modalities_in") or []
            kind = "face" if t["category"] == "face" else next((m for m in ("image", "audio", "text") if m in mods), None)
            if registry.runtime(r).get("local") != "yes":  # every index runs here
                continue
            if kind and kind not in out:
                out[kind] = {"id": r["id"], "extractor": ext, "uri": uri, "reads": mods, "hub": (r.get("identity") or {}).get("hub_id")}
        return out

    @staticmethod
    def _card_words(rec: dict) -> str:
        t, idn = rec.get("task") or {}, rec.get("identity") or {}
        return _words(idn.get("display_name"), (t.get("category") or "").replace("_", " "), t.get("best_at"),
                      "writes " + ", ".join((rec["function"]["contract"].get("writes") or {}).keys()))

    # ------------------------------------------------------------------ what a place asks for
    def _need(self, node: dict) -> set:
        """What a part of this class must be to be one: the kinds its required slots ask for, through the single
        things it must hold or point at."""
        need: set = set()
        for b in node.get("breakdowns") or []:
            if not b.get("required"):
                continue
            shares = 0
            for s in b["slots"]:
                if not s.get("required"):
                    continue
                t = s.get("type")
                if t == "seconds" and s["key"].rsplit("/", 1)[-1] in ("start", "end"):
                    need.add("span")
                elif t == "share":
                    shares += 1
                elif t in ("video", "audio", "image", "text"):
                    need.add(t)
                for how in ("holds", "points", "value"):
                    k = s.get(how)
                    if isinstance(k, dict) and not k.get("many") and not k.get("match_only") and not k.get("same_as"):
                        need |= self._need(k)
            if shares >= 4:
                need.add("box")
        return need

    def _place_words(self, slot: dict, node: dict, bd: dict | None) -> str:
        return _words(bd and bd.get("name"), bd and bd.get("says"), slot.get("name"), slot.get("says"), node.get("name"), node.get("says"))

    def _fits(self, rec: dict, level: Level, need: set, pieces: bool) -> bool:
        c = rec["function"]["contract"]
        if bool(c.get("pieces")) != pieces:
            return False
        if not all(any(k in level.keys for k in r.split("|")) for r in c.get("reads") or []):
            return False
        wrote = set((c.get("writes") or {}).values()) | set((c.get("writes") or {}).keys())
        wrote = {"span" if w == "spans" else w for w in wrote}
        return {n for n in need if n in EXTENT} <= wrote

    def _judge(self, question: str, schema: dict) -> dict:
        """One question to the LLM record, answered as JSON and kept in the home, so a plan is the same when made again."""
        import hashlib
        import os

        from . import llm
        home = Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek")
        f = home / "language-judgements.json"
        memo = json.loads(f.read_text()) if f.exists() else {}
        model = (self.judge.get("identity") or {}).get("api_name") or self.judge["id"]
        k = hashlib.sha256((model + question + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:24]
        if k not in memo:
            _, out = llm.generate(question, schema=schema, model=model, temperature=0.0)
            memo[k] = out or {}
            home.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(memo, indent=1))
        return memo[k]

    def _candidate_text(self, r: dict) -> str:
        t, c = r.get("task") or {}, r["function"]["contract"]
        return (f"- id: {r['id']}\n  kind: {(t.get('category') or '').replace('_', ' ')}\n  what it does: {t.get('best_at')}\n"
                f"  each piece it makes holds: {', '.join((c.get('writes') or {}).keys())}")

    def _place_text(self, slot: dict, node: dict, bd: dict, level: Level) -> str:
        req = [f"{b.get('name') or b['key']}" + (f" ({b['says']})" if b.get("says") else "") + ": "
               + ", ".join(f"{s.get('name') or s['key']} ({s.get('type') or ('one of a list' if s.get('list') else 'a ' + str((s.get('holds') or s.get('points') or s.get('value') or {}).get('name', 'thing')) if not isinstance(s.get('holds') or s.get('points') or s.get('value'), list) else 'a thing')})"
                           for s in b["slots"])
               for b in node.get("breakdowns") or [] if b.get("required")]
        return (f"Breakdown: {bd.get('name') or bd['key']}" + (f" ({bd['says']})" if bd.get("says") else "") + "\n"
                f"Each part: {node.get('name') or node['class']}" + (f" ({node['says']})" if node.get("says") else "") + "\n"
                f"Slot: {slot.get('name') or slot['key']}" + (f" ({slot['says']})" if slot.get("says") else "") + "\n"
                f"What a part is made of:\n  " + ("\n  ".join(req) or "nothing more") + "\n"
                f"The parts are made from: {level.name} ({level.how or 'the given file'}; each holds {', '.join(sorted(level.keys))})"
                + (f"\nA function used here is given: {json.dumps(self.given[slot['key']])}" if self.given.get(slot["key"]) else ""))

    @staticmethod
    def _by_evidence(fit: list) -> tuple[list, list]:
        """Functions of one kind that were measured on the same thing: the best-scoring one stays, by the evidence in
        their registry records. Returns (who is left, what the evidence said)."""
        said, out = [], list(fit)
        kinds: dict = {}
        for r in fit:
            kinds.setdefault((r.get("task") or {}).get("category"), []).append(r)
        for kind, rs in kinds.items():
            if len(rs) < 2:
                continue
            scores: dict = {}
            for r in rs:
                for it in (r.get("evidence") or {}).get("items") or []:
                    scores.setdefault((it.get("metric"), it.get("dataset")), {})[r["id"]] = it.get("score")
            shared = next(((k, v) for k, v in scores.items() if len(v) >= 2), None)
            if shared is None:
                continue
            (metric, dataset), v = shared
            best = max(v, key=lambda i: v[i])
            out = [r for r in out if r["id"] == best or r["id"] not in v]
            said.append({"kind": kind, "metric": metric, "dataset": dataset, "scores": v, "kept": best})
        return out, said

    def _pick(self, slot: dict, node: dict, bd: dict, level: Level, need: set):
        """The registry function for a place: the ones that fit by type; among functions of one kind, the one their
        measured evidence ranks first; and where no evidence separates what is left, the judge record's call on which
        makes exactly these parts, or that none does, with its reason. Returns (functions, how: {eligible, chosen_by,
        evidence}, why)."""
        fit = [r for r in self.fns if self._fits(r, level, need, True)]
        how = {"eligible": [r["id"] for r in fit], "chosen_by": None, "evidence": []}
        if not fit:
            return [], how, "no registry function fits by type"
        left, how["evidence"] = self._by_evidence(fit)
        if not self.judge:
            how["evidence"] = [e for e in how["evidence"] if len(left) == 1 and e["kept"] == left[0]["id"]]
            how["chosen_by"] = "evidence" if how["evidence"] else "only fit" if len(left) == 1 else None
            return (left, how, "the only function left") if len(left) == 1 else ([], how, "several functions fit by type and no judge record was named")
        q = ("A video is being taken apart into the parts a language describes. Decide which function, if any, makes the parts "
             "described here.\n\n" + self._place_text(slot, node, bd, level) + "\n\nFunctions that fit by type:\n"
             + "\n".join(self._candidate_text(r) for r in left)
             + "\n\nChoose a function only if the pieces it makes ARE these parts: the same things, cut the same way, every kind "
               "of them. A function whose pieces are something else found inside or beside these parts is not a match, and neither "
               "is one that makes only one of several kinds the parts can be (one that is told what to look for makes every kind "
               "it is given). Fitting by type is not enough: with one function "
               "listed, still answer none unless its pieces are these parts. If the parts are a judgement about meaning, role or "
               "structure that none of these functions makes, answer none.")
        ans = self._judge(q, {"type": "object", "required": ["choice", "reason"], "properties": {
            "choice": {"type": "string", "enum": [r["id"] for r in left] + ["none"]}, "reason": {"type": "string"}}})
        recs = [r for r in left if r["id"] == ans.get("choice")]
        # the judge says whether a function makes these parts at all; where evidence already left one of its kind, the
        # choice between rivals was the evidence's
        # choice between rivals was the evidence's. Only the evidence about the chosen function is kept on the place.
        how["evidence"] = [e for e in how["evidence"] if recs and e["kept"] == recs[0]["id"]]
        how["chosen_by"] = "evidence" if how["evidence"] else "judge"
        return recs, how, ans.get("reason") or ""

    # ------------------------------------------------------------------ making levels
    def _card_fe(self, rec: dict, params: dict | None = None) -> dict:
        name = _slug(rec["id"])
        self.cards[name] = rec["id"]
        fe = {"feature_extractor_name": name, "version": "v1", "field_passthrough": [{"source_path": k} for k in self.carry]}
        if params:
            fe["parameters"] = dict(params)
        return fe

    def _level_from_card(self, name: str, parent: Level, rec: dict, params: dict | None) -> Level:
        c = rec["function"]["contract"]
        keys = {}
        for k, t in (c.get("writes") or {}).items():
            t = "span" if t == "spans" else t
            keys[t if t in ("span", "text", "audio", "image") and k in ("span", "text", "audio", "image") else k] = PIECE_FIELDS.get(k, k)
        if "audio" in keys:
            keys["audio"] = PIECE_FIELDS["video"]  # minipeek keeps a piece's own file, sound or picture, in one field
        elif any("video" in r.split("|") for r in c.get("reads") or []) and "video" in parent.keys:
            keys["video"] = PIECE_FIELDS["video"]  # a piece cut from a video has its own clip
            keys.setdefault("image", PIECE_FIELDS["image"])
        lv = Level(name, {"type": "collection", "collection": parent.name} if parent.fn or parent.depth else parent.source,
                   keys, self._card_fe(rec, params), f"registry function {rec['id']}", (rec.get("task") or {}).get("category") or "",
                   parent.depth + 1, made_by=rec["id"])
        self.levels.append(lv)
        return lv

    def _llm_name(self) -> str:
        return (self.llm.get("identity") or {}).get("api_name") or self.llm["id"]

    def _level_from_llm(self, name: str, parent: Level, slot: dict, node: dict, bd: dict) -> Level | None:
        if not self.llm or "video" not in parent.keys:
            return None
        what = _words(bd.get("name"), f"({bd['says']})" if bd.get("says") else "")
        part = node.get("name") or slot.get("name") or "part"
        lists = [self.spec["lists"][s["list"]] for b in node.get("breakdowns") or [] for s in b["slots"] if s.get("required") and s.get("list")]
        kinds = "; ".join(f"{L['name']}: " + ", ".join(v["label"] for v in L["values"]) for L in lists[:2])
        prompt = (f"Split this video into its parts for: {what}. Each part is a {part}"
                  + (f" ({node['says']})" if node.get("says") else "") + ". Cover the whole video in order with no overlap, times in "
                  "seconds from the start. For each part, write one sentence saying what happens in it and what it is for."
                  + (f" The kinds a part can be: {kinds}." if kinds else ""))
        fld = f"{_slug(name)}_spans"
        schema = {"type": "object", "required": [fld], "properties": {fld: {"type": "array", "items": {
            "type": "object", "required": ["start", "end", "text"],
            "properties": {"start": {"type": "number"}, "end": {"type": "number"}, "text": {"type": "string"}}}}}}
        src = {"type": "collection", "collection": parent.name} if parent.fn or parent.depth else parent.source
        self.extra.append({"name": f"{name}/spans", "namespace": self.ns, "source": src,
                           "description": f"The LLM's cut of each {parent.name} piece into {part} spans, before they become pieces.",
                           "feature_extractor": {"feature_extractor_name": "llm_function", "version": "v1",
                                                 "field_passthrough": [{"source_path": k} for k in self.carry],
                                                 "parameters": {"model": self._llm_name(), "prompt": prompt, "reads": ["video"], "output_schema": schema}}})
        fe = {"feature_extractor_name": "multimodal_extractor", "version": "v1", "input_mappings": {"video": PIECE_FIELDS["video"]},
              "field_passthrough": [{"source_path": k} for k in self.carry],
              "parameters": {"run_multimodal_embedding": False, "split_windows_field": fld}}
        lv = Level(name, {"type": "collection", "collection": f"{name}/spans"},
                   {"span": "span", "video": PIECE_FIELDS["video"], "image": PIECE_FIELDS["image"], "text": "text"}, fe,
                   f"LLM {self.llm['id']}, asked in the language's words (no registry function makes these parts)", "llm", parent.depth + 1)
        self.levels.append(lv)
        return lv

    def _note(self, at: str, key: str, state: str, by: str = "", why: str = "", **more):
        if any(r["at"] == at and r["key"] == key and r["state"] == state for r in self.report):
            return
        self.report.append({"at": at, "key": key, "state": state, **({"by": by} if by else {}), **({"why": why} if why else {}), **more})

    # ------------------------------------------------------------------ the walk
    def _name(self, parent: Level, bd: dict, slot: dict, single: bool = False, ld: int = 0) -> str:
        # a breakdown that holds one kind of part is named by its key; where it holds several, or for one thing, by the slot
        many = [x for x in bd["slots"] if any(isinstance(x.get(h), dict) and x[h].get("many") for h in ("holds", "points", "value"))]
        own = slot["key"] if single or len(many) != 1 else bd["key"]
        taken = {lv.name for lv in self.levels} | {c["name"] for c in self.extra}
        # the plain key goes to the place nearest the start; the same key deeper down is named under its parent
        return own if own not in taken and ld <= self._shallowest().get(own, ld) else f"{parent.name}/{own}"

    def _shallowest(self) -> dict:
        """{a breakdown's or slot's key: the least depth in the language at which it is a place}."""
        if self._min_ld is None:
            self._min_ld = {}

            def walk(node, ld):
                for b in node.get("breakdowns") or []:
                    for x in b["slots"]:
                        for h in ("holds", "points", "value"):
                            for k in ([x[h]] if isinstance(x.get(h), dict) else x.get(h) or []):
                                if k.get("same_as") or k.get("again"):
                                    continue
                                for key in (x["key"], b["key"]):
                                    self._min_ld[key] = min(self._min_ld.get(key, 99), ld + 1)
                                walk(k, ld + (0 if h == "value" and not k.get("many") else 1))
            walk(self.spec["tree"], 1)
        return self._min_ld

    def _put(self, lv: Level, node: dict, here: str, ld: int) -> Level:
        lv.ld, lv.place, lv.cls = ld, here, node["class"]
        if lv not in self.levels:
            self.levels.append(lv)
        return lv

    def visit(self, node: dict, level: Level, at: str, kind: str | None = None, ld: int = 1):
        for bd in node.get("breakdowns") or []:
            self._pending = []
            for s in bd["slots"]:
                here = f"{at} › {s['key']}" if at else s["key"]
                if s.get("list"):
                    level.lists.append((s["key"], s["list"], bool(s.get("required")), here, kind))
                    continue
                if s.get("type"):
                    self._leaf(s, bd, level, here)
            pending, self._pending = self._pending, []
            self._adds(bd, level, pending)
            for s in bd["slots"]:
                here = f"{at} › {s['key']}" if at else s["key"]
                for how in ("holds", "points", "value"):
                    for k in ([s[how]] if isinstance(s.get(how), dict) else s.get(how) or []):
                        self._place(s, k, bd, level, here, how, kind, ld + 1)

    def _leaf(self, s: dict, bd: dict, level: Level, here: str):
        t, tail = s["type"], s["key"].rsplit("/", 1)[-1]
        if t == "seconds" and tail in ("start", "end") and "span" in level.keys:
            level.fields[s["key"]] = f"{tail}_time"
            return self._note(here, s["key"], "filled", level.how)
        if t in ("video", "audio", "image") and t in level.keys:
            level.fields[s["key"]] = level.keys[t]
            return self._note(here, s["key"], "filled", level.how)
        if t == "share" and "box" in level.keys:
            level.fields[s["key"]] = f"box.{tail}"
            return self._note(here, s["key"], "filled", level.how)
        if t == "text" and s.get("required"):
            if "text" in level.keys and "text" not in level.fields.values():
                level.fields[s["key"]] = level.keys["text"]
                return self._note(here, s["key"], "filled", level.how)
            if self.llm and level.depth > 1 and "video" in level.keys and "text" not in level.keys:
                return self._describe(s, bd, level, here)
        self._pending.append((s, here))

    def _adds(self, bd: dict, level: Level, pending: list):
        """Values of one breakdown that nothing wrote yet: the functions that add values to these pieces, and the LLM
        record's judgement of which output of which function is each value, if any."""
        adds = [r for r in self.fns if self._fits(r, level, set(), False)]
        fills = {}
        if adds and self.judge and pending:
            q = ("Pieces of a video have values to fill. Decide which function output, if any, is each value.\n\n"
                 f"The pieces: {level.name} ({level.how}; each holds {', '.join(sorted(level.keys))})\n"
                 f"Breakdown: {bd.get('name') or bd['key']}" + (f" ({bd['says']})" if bd.get("says") else "") + "\nValues:\n"
                 + "\n".join(f"- {s['key']}: {s.get('name') or ''} ({s.get('type')})" + (f" {s['says']}" if s.get("says") else "") for s, _ in pending)
                 + "\n\nFunctions that can read these pieces:\n"
                 + "\n".join(self._candidate_text(r).replace("each piece it makes holds", "it adds") for r in adds)
                 + "\n\nGive a value a function output only if that output IS the value. Leave out every value no output is.")
            ans = self._judge(q, {"type": "object", "required": ["fills"], "properties": {"fills": {"type": "array", "items": {
                "type": "object", "required": ["value", "function", "output"],
                "properties": {"value": {"type": "string"}, "function": {"type": "string"}, "output": {"type": "string"}}}}}})
            by_id = {r["id"]: r for r in adds}
            for f in ans.get("fills") or []:
                r = by_id.get(f.get("function"))
                if r and f.get("output") in (r["function"]["contract"].get("writes") or {}):
                    fills[f["value"]] = (r, f["output"])
        for s, here in pending:
            if s["key"] in fills:
                r, out = fills[s["key"]]
                lv = self._adds_level(level, r)
                lv.fields[s["key"]] = out
                self._note(here, s["key"], "filled", f"registry function {r['id']}", field=out)
            elif s.get("required"):
                self._note(here, s["key"], "unmet", why=f"no registry function writes {s.get('name') or s['key']} ({s['type']}) from what "
                                                        f"{level.name} pieces hold ({', '.join(sorted(level.keys))})")

    def _adds_level(self, level: Level, rec: dict) -> Level:
        name = f"{level.name}/{_slug(rec['id'])}"
        for lv in self.levels:
            if lv.name == name:
                return lv
        fe = self._card_fe(rec)
        fe["field_passthrough"] += [{"source_path": p} for p in ("source_video_url", "start_time", "end_time", PIECE_FIELDS["video"])]
        lv = Level(name, {"type": "collection", "collection": level.name}, dict(level.keys), fe, f"registry function {rec['id']}",
                   (rec.get("task") or {}).get("category") or "", level.depth + 1, made_by=rec["id"])
        self.levels.append(lv)
        return lv

    def _describe(self, s: dict, bd: dict, level: Level, here: str):
        """A required text nothing wrote: asked of the LLM per piece, in the language's words."""
        fld = _slug(s["key"])
        prompt = (f"This is one {level.name.rsplit('/', 1)[-1]} of a video. Write its {s.get('name') or s['key']}"
                  + (f" ({s['says']})" if s.get("says") else "") + f", for: {_words(bd.get('name'), bd.get('says'))}. One or two plain sentences.")
        name = f"{level.name}/{fld}"
        fe = {"feature_extractor_name": "llm_function", "version": "v1",
              "field_passthrough": [{"source_path": k} for k in self.carry + ["source_video_url", "start_time", "end_time", PIECE_FIELDS["video"], PIECE_FIELDS["image"]]],
              "parameters": {"model": self._llm_name(), "prompt": prompt, "reads": ["video"],
                             "output_schema": {"type": "object", "required": [fld], "properties": {fld: {"type": "string"}}}}}
        lv = Level(name, {"type": "collection", "collection": level.name}, {**level.keys, "text": fld}, fe,
                   f"LLM {self.llm['id']}, asked for {s['key']} in the language's words", "llm", level.depth + 1)
        lv.fields[s["key"]] = fld
        lv.lists, level.lists = level.lists, []   # labels read this level's words once it has them
        self.levels.append(lv)
        self._described[level.name] = lv
        self._note(here, s["key"], "filled", lv.how)

    def _ask_thing(self, name: str, parent: Level, slot: dict, node: dict, bd: dict) -> Level | None:
        """One thing a piece holds or points at, whose words nothing wrote: asked of the LLM record per piece, one field
        for each text the thing requires, in the language's words."""
        if not self.llm or "video" not in parent.keys:
            return None
        asks = [(x, b) for b in node.get("breakdowns") or [] if b.get("required") for x in b["slots"] if x.get("required") and x.get("type") == "text"]
        if not asks:
            return None
        props = {_slug(x["key"]): {"type": "string", "description": _words(x.get("name"), x.get("says"), "for " + (b.get("name") or b["key"]))} for x, b in asks}
        prompt = (f"This is {'one ' + parent.name.rsplit('/', 1)[-1] + ' of ' if parent.depth > 1 else ''}a video. Give its {slot.get('name') or slot['key']}: "
                  f"the {node.get('name') or node['class']}" + (f" ({node['says']})" if node.get("says") else "") + f", for {_words(bd.get('name'), bd.get('says'))}. "
                  "Use the video's own words where it has them. " + " ".join(f"{k}: {v['description']}." for k, v in props.items()))
        fe = {"feature_extractor_name": "llm_function", "version": "v1",
              "field_passthrough": [{"source_path": k} for k in self.carry + ["source_video_url", "start_time", "end_time", PIECE_FIELDS["video"], PIECE_FIELDS["image"]]],
              "parameters": {"model": self._llm_name(), "prompt": prompt, "reads": ["video"],
                             "output_schema": {"type": "object", "required": list(props), "properties": props}}}
        first = next(iter(props))
        lv = Level(name, {"type": "collection", "collection": parent.name}, {**{k: v for k, v in parent.keys.items() if k != "text"}, "text": first}, fe,
                   f"LLM {self.llm['id']}, asked in the language's words (no registry function makes this)", "llm", parent.depth + 1)
        for x, _ in asks:
            lv.fields[x["key"]] = _slug(x["key"])
        return lv

    def _place(self, slot: dict, node: dict, bd: dict, level: Level, here: str, how: str, kind: str | None = None, ld: int = 2):
        """One place of the language: a collection of its own under the level it is reached from."""
        cls, req = node["class"], bool(slot.get("required"))
        if node.get("same_as") or node.get("again"):
            return
        place = {"place": True, "required": req, "ld": ld, "cls": cls}
        need = self._need(node)
        # what the thing is says what its labels are read from: a picture's from the picture, a copy's from its words
        of = "text" if "text" in need else "image" if {"video", "image"} & need else "audio" if "audio" in need else kind
        if how == "value" and not node.get("many"):
            return self.visit(node, level, here, of, ld - 1)  # a value with parts is on the piece itself
        if how == "value":
            # several values, each with parts: said about a piece, never cut out of its media by a function
            return self._note(here, slot["key"], "unmet" if req else "left", **place,
                              why=f"several {node.get('name') or cls} values per {level.name} piece; a value is not a piece, and no function lists them")
        recs, chose, why = self._pick(slot, node, bd, level, need)
        tried = chose["eligible"]
        params = self.given.get(slot["key"])
        if not node.get("many"):
            # one thing: made by the function that makes such a thing (never the one that made this piece, which run on
            # its own piece adds nothing); else asked of the LLM where its words are missing; else the piece carried over
            # and only by one that reads the piece's own extent (its span, its box): that turns one piece into one thing,
            # where a function that reads only the media cuts it into many
            recs = [r for r in recs if r["id"] != level.made_by
                    and any(k in ("span", "box") for x in r["function"]["contract"].get("reads") or [] for k in x.split("|"))]
            if not recs:
                # nothing that turns one piece into one thing was chosen, so no function's evidence decided this place
                chose["evidence"], chose["chosen_by"] = [], "judge"
                why = why if not chose["eligible"] else "no function that reads the piece's own extent makes one such thing: " + why
            name = self._name(level, bd, slot, single=True, ld=ld)
            missing = {n for n in need if n in EXTENT or n in ("video", "text")} - set(level.keys)
            if recs:
                lv = self._level_from_card(name, level, recs[0], params)
            elif node.get("match_only"):
                return self._note(here, slot["key"], "unmet" if req else "left", fit_by_type=tried, **place,
                                  why=f"a {node.get('name') or cls} is a record of its own ({node['match_only']}); no function makes one from a "
                                      f"{level.name} piece and no records were given")
            elif not req and how == "points":
                # an optional thing is there only where something makes it: a piece is not assumed to show one
                return self._note(here, slot["key"], "left", **place,
                                  why=f"optional, and no registry function makes a {node.get('name') or cls} from a {level.name} piece")
            elif not missing:
                lv = Level(name, {"type": "collection", "collection": level.name}, dict(level.keys),
                           {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                           f"each {level.name} piece, as its {node.get('name') or cls}", level.category, level.depth + 1)
            elif missing == {"text"} and req and (lv := self._ask_thing(name, level, slot, node, bd)) is not None:
                pass
            else:
                return self._note(here, slot["key"], "unmet" if req else "left", fit_by_type=tried, **place,
                                  why=f"a {node.get('name') or cls} needs {', '.join(sorted(missing))}, which a {level.name} piece does not hold, and no "
                                      "registry function makes it")
            self._put(lv, node, here, ld)
            self._note(here, slot["key"], "filled", lv.how, collection=lv.name, fit_by_type=tried, why=why, chosen_by=chose["chosen_by"], evidence=chose["evidence"], **place)
            return self.visit(node, lv, here, of, ld)
        name = self._name(level, bd, slot, ld=ld)
        if recs:
            made = []
            for rec in recs:   # several functions where the parts are of several kinds: a collection for each
                cname = name if len(recs) == 1 else f"{name}/{_slug(rec['id'])}"
                made.append(self._put(self._level_from_card(cname, level, rec, params), node, here, ld))
                self._note(here, slot["key"], "filled", made[-1].how, collection=cname, fit_by_type=tried, why=why, chosen_by=chose["chosen_by"], evidence=chose["evidence"], **place)
            if not node.get("match_only"):
                for lv in made:
                    self.visit(node, lv, here, of, ld)
            return
        if node.get("match_only"):
            return self._note(here, slot["key"], "unmet" if req else "left", fit_by_type=tried, **place, why=f"no registry function makes these: {why}")
        if not req:
            # an LLM is asked only for what the language requires
            return self._note(here, slot["key"], "left", fit_by_type=tried, **place, why=f"optional, and no registry function makes these: {why}")
        beyond = {n for n in need if n in EXTENT} - {"span"}
        lv = self._level_from_llm(name, level, slot, node, bd) if not beyond else None
        if lv is None:
            return self._note(here, slot["key"], "unmet", fit_by_type=tried, **place,
                              why=f"no registry function makes these ({why}), and an LLM cannot make parts that need "
                                  f"{', '.join(sorted(beyond)) or 'a video to read'} from {level.name} pieces ({', '.join(sorted(level.keys))})")
        self._put(lv, node, here, ld)
        self._note(here, slot["key"], "filled", lv.how, collection=name, fit_by_type=tried, why=why, chosen_by=chose["chosen_by"], evidence=chose["evidence"], **place)
        self.visit(node, lv, here, of, ld)

    # ------------------------------------------------------------------ the manifest
    def compose(self) -> tuple[dict, list]:
        self._described: dict = {}
        start = self.spec["start"]
        kind = next(iter(start["has"].values()))
        self.given_keys = {kind: kind}
        root = Level(start["class"], {"type": "bucket", "bucket": self.bucket}, {kind: kind},
                     {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                     f"each given object, as its {self.spec['tree'].get('name') or start['class']}", "", 1, ld=1, place="", cls=start["class"])
        self.root = root
        self.levels.append(root)
        self.visit(self.spec["tree"], root, "", None, 1)
        return self._manifest(), self.report

    def _index(self, lv: Level) -> list[tuple]:
        """The indexes on a level: (kind, index collection, uri), one per kind of thing its pieces hold."""
        out = []
        if lv.fn.get("feature_extractor_name") == "passthrough_extractor" and lv is not self.root and not any(req for _, _, req, *_ in lv.lists):
            return out  # a piece carried over as the thing it is has its parent's indexes; its own only where a list is joined to it
        faces = lv.category == "face"
        for kind in ("text", "image", "audio", "face"):
            ix = self.indexers.get(kind)
            if not ix or lv.category == "llm" and kind != "text" and lv.name in {x.source.get("collection") for x in self.levels}:
                continue
            name, ver = ix["extractor"].split("@")
            fe = {"feature_extractor_name": name, "version": ver, "field_passthrough": self._carry(lv)}
            if kind == "face":
                if not faces:
                    continue
                fe["input_mappings"], fe["parameters"] = {"image": PIECE_FIELDS["image"]}, {"output_mode": "per_image"}
            elif kind == "text":
                if "text" not in lv.keys:
                    continue
                fe["input_mappings"] = {"text": lv.keys["text"]}
            elif kind == "image":
                if not ({"image", "video"} & set(lv.keys)) or faces:
                    continue
                # a piece's own picture; a video with none is read frame by frame
                fe["input_mappings"] = {"image": PIECE_FIELDS["image"] if "image" in lv.keys else lv.keys["video"]}
            elif kind == "audio":
                if not ({"audio", "video"} & set(lv.keys)) or faces or lv.category in ("ocr", "detection"):
                    continue
                fe["input_mappings"] = {"video": PIECE_FIELDS["video"]}
                # the index's own name says which weights it is: the same ones search embeds a query with
                fe["parameters"] = {"model": ix["uri"].rsplit("/", 1)[1].replace("__", "/", 1).replace("_", "-"),
                                    "segment_duration_sec": 5, "segment_hop_sec": 2.5}
            out.append((kind, f"{lv.name}__{kind}", fe, ix))
        return out

    def _carry(self, lv: Level) -> list:
        # a piece's place (its span, its own clip and picture) rides on every index of it, so a search can ask where and when
        fp = [{"source_path": k} for k in self.carry + ["start_time", "end_time", PIECE_FIELDS["video"], PIECE_FIELDS["image"], "box"]]
        for key, fld in lv.fields.items():
            if fld not in ("start_time", "end_time") and not fld.startswith(("box.",)) and fld not in PIECE_FIELDS.values():
                fp.append({"source_path": fld, "target_path": key})
        return fp

    def _manifest(self) -> dict:
        ns = self.ns
        m = {"version": "1.0", "metadata": {"name": ns, "description": "Built by minipeek from a language and the model registry."},
             "namespaces": [{"name": ns, "payload_indexes": [{"field_name": k, "type": "keyword"} for k in self.carry]}],
             "buckets": [{"name": self.bucket, "namespace": ns, "schema": {"properties": {
                 **{k: {"type": "string"} for k in self.carry}, next(iter(self.given_keys)): {"type": next(iter(self.given_keys)), "required": True}}}}],
             "extractors": [], "collections": [], "retrievers": [], "taxonomies": [], "seed": []}
        m["collections"] += self.extra
        searches: dict = {}
        for lv in self.levels:
            m["collections"].append({"name": lv.name, "namespace": ns, "description": f"{lv.name}: {lv.how}.", "source": lv.source,
                                     "feature_extractor": lv.fn})
        for lv in self.levels:
            if lv.name in self._described:   # its words live on the level that describes it
                idx = [x for x in self._index(lv) if x[0] != "text"]
            else:
                idx = self._index(lv)
            for kind, cname, fe, ix in idx:
                c = {"name": cname, "namespace": ns, "description": f"{ix['id']} on {lv.name}, one document per piece.",
                     "source": {"type": "collection", "collection": lv.name}, "feature_extractor": fe}
                m["collections"].append(c)
                for q, reads in QUERY_READS.items():
                    if (kind if kind != "face" else "image") in reads and q in (ix["reads"] if kind != "face" else ["image"]):
                        searches.setdefault(q, []).append((cname, ix["uri"]))
            # a list is joined through what its thing is (a picture's labels through the picture, a copy's through its
            # words), by an index that reads both that and the list's own words; else through the level's words
            by_kind = {k: (cname, ix) for k, cname, _, ix in idx if k == "text" or (k == "image" and "text" in ix["reads"])}
            for slot_key, lst, required, here, of in lv.lists:
                if not required and not self.optional_lists:
                    # a join always gives the nearest row, so a value the language leaves optional is not forced on a piece
                    self._note(here, slot_key, "left", why=f"{lst} is optional here; --optional-lists joins it too")
                    continue
                k = of if of in by_kind else None if of in ("image", "audio", "text") else next(iter(by_kind), None)
                if k is None:
                    if lv.name not in self._described:
                        self._note(here, slot_key, "unmet" if required else "left",
                                   why=f"no index on {lv.name} reads both the {lst} list's words and the "
                                       f"{ {'image': 'picture', 'audio': 'sound', 'text': 'words'}.get(of, 'pieces') } it labels")
                    continue
                cname, ix = by_kind[k]
                tname = self._taxonomy(m, slot_key, lst, cname, ix)
                c = next(x for x in m["collections"] if x["name"] == cname)
                apps = c.setdefault("taxonomy_applications", [])
                if not any(a["taxonomy"] == tname for a in apps):  # a slot two breakdowns share is joined once
                    apps.append({"taxonomy": tname, "execution_mode": "materialize"})
                self._note(here, slot_key, "filled", f"taxonomy: {lst} joined by retrieval ({ix['id']})", collection=cname)
        m["extractors"] = [{"name": n, "namespace": ns, "version": "v1", "source": {"catalog": i}} for n, i in self.cards.items()]
        for q, pairs in sorted(searches.items()):
            find = {"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                    "parameters": {"searches": [{"feature_uri": u, "query": {"input_mode": "text" if q == "text" else "content", "value": "{{INPUT.q}}"},
                                                 "top_k": 200} for u in dict.fromkeys(u for _, u in pairs)], "fusion": "rrf", "final_top_k": 200}}
            base = {"namespace": ns, "collections": [c for c, _ in pairs], "input_schema": {"q": {"type": q, "required": True}}}
            m["retrievers"].append({**base, "name": f"pieces_by_{q}", "stages": [find],
                                    "description": f"Every level's pieces that match a {q} query, each with its lineage."})
            m["retrievers"].append({**base, "name": f"roots_by_{q}", "description": f"The given objects ranked by their best matching piece, for a {q} query.",
                                    "stages": [find, {"stage_name": "rollup", "stage_id": "group_by", "stage_type": "reduce",
                                                      "parameters": {"group_by_field": "root_object_id", "max_per_group": 1, "output_mode": "first"}}]})
        return m

    def _taxonomy(self, m: dict, slot_key: str, lst: str, target: str, ix: dict) -> str:
        """The taxonomy that joins a level to a list through one index; made once per (slot, index)."""
        tname = slot_key if ix is self.indexers.get("text") else f"{slot_key}@{_slug(ix['id'])}"
        if any(t["name"] == tname for t in m["taxonomies"]):
            return tname
        L, slug, ns = self.spec["lists"][lst], _slug(tname).replace("_", "-"), self.ns
        name, ver = ix["extractor"].split("@")
        m["buckets"].append({"name": f"{slug}-labels", "namespace": ns, "description": f"The {lst} list: one row per value, in the language's words.",
                             "schema": {"properties": {"content": {"type": "text"}, "label": {"type": "string"}, "term": {"type": "string"}}}})
        m["collections"].append({"name": f"{slug}-labels", "namespace": ns, "description": f"The {lst} rows, embedded with {ix['id']}.",
                                 "source": {"type": "bucket", "bucket": f"{slug}-labels"},
                                 "feature_extractor": {"feature_extractor_name": name, "version": ver, "input_mappings": {"text": "content"},
                                                       "field_passthrough": [{"source_path": "label"}, {"source_path": "term"}]}})
        m["retrievers"].append({"name": f"{slug}-lookup", "namespace": ns, "description": f"The {lst} row closest to a piece.",
                                "collections": [f"{slug}-labels"], "input_schema": {"query_embedding": {"type": "array", "required": True}},
                                "stages": [{"stage_name": "match", "stage_type": "filter", "stage_id": "feature_search",
                                            "parameters": {"searches": [{"feature_uri": ix["uri"], "top_k": 1,
                                                                         "query": {"input_mode": "vector", "value": "{{INPUT.query_embedding}}"}}], "final_top_k": 1}}]})
        m["taxonomies"].append({"name": tname, "namespace": ns, "description": f"{L.get('name') or lst}: each piece joined by retrieval to the closest row of its list.",
                                "config": {"taxonomy_type": "flat", "retriever": f"{slug}-lookup",
                                           "input_mappings": [{"input_key": "query_embedding", "source_type": "vector", "path": "embedding"}],
                                           "source_collection": {"collection": f"{slug}-labels", "enrichment_fields": [
                                               {"field_path": "label", "target_field": slot_key, "merge_mode": "replace"},
                                               {"field_path": "term", "target_field": f"{slug}-id", "merge_mode": "replace"}]}}})
        m["seed"].append({"bucket": f"{slug}-labels", "max_objects": len(L["values"]),
                          "objects": [{"texts": {"content": _words(v["label"] + ".", v.get("says"))}, "label": v["label"], "term": v["id"]} for v in L["values"]]})
        return tname


def branches(c: Composer) -> dict:
    """{branch: its deepest place in the language}, a branch being a breakdown of the start class or of the one thing it holds."""
    by = {lv.name: lv for lv in c.levels}

    def top(lv):
        chain = [lv]
        while chain[-1].source.get("collection") in by:
            chain.append(by[chain[-1].source["collection"]])
        chain = [x for x in reversed(chain) if x.place]
        # a single thing the start class holds (its timeline) is a trunk, not a branch: name the branch below it
        for x in chain:
            if x.ld >= 3 or x is chain[-1]:
                return x.name
        return lv.name

    out: dict = {}
    for lv in c.levels:
        if lv.place:
            b = top(lv)
            out[b] = max(out.get(b, 0), lv.ld)
    return out


def plan_text(c: Composer, report: list) -> str:
    out = [f"{len(c.levels)} collections of pieces; indexes from: " + ", ".join(f"{k}: {v['id']}" for k, v in c.indexers.items())]
    for lv in c.levels:
        out.append(f"{'  ' * (lv.depth - 1)}{lv.name}   [{'level ' + str(lv.ld) + ', ' + lv.cls if lv.place or lv is c.root else 'adds values'}]  <- {lv.how}")
    out.append("\ndepth of each branch (levels of the language, the given object being 0):")
    for b, d in sorted(branches(c).items(), key=lambda x: -x[1]):
        out.append(f"  {d}  {b}")
    places = [r for r in report if r.get("place")]
    req = [r for r in places if r["required"]]
    out.append(f"\nplaces: {sum(r['state'] == 'filled' for r in places)} built of {len(places)}; required: "
               f"{sum(r['state'] == 'filled' for r in req)} of {len(req)} built, {sum(r['state'] != 'filled' for r in req)} unmet")
    for r in req:
        if r["state"] != "filled":
            out.append(f"  unmet  {r['at']} ({r['cls']}): {r['why']}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minipeek language", description=__doc__.split("\n\n")[0])
    ap.add_argument("spec")
    ap.add_argument("folder", nargs="?")
    ap.add_argument("-o", "--out")
    ap.add_argument("--namespace", default="decomposition")
    ap.add_argument("--llm", help="the registry record asked where no function claims a place")
    ap.add_argument("--judge", help="the registry record that judges which function makes a place's parts (default: --llm)")
    ap.add_argument("--given", help="YAML of {slot key: parameters} a place's function is given (labels to look for, say)")
    ap.add_argument("--bucket", default="objects")
    ap.add_argument("--carry", default="asset_id", help="fields of the given objects every piece keeps, comma-separated")
    ap.add_argument("--optional-lists", action="store_true", help="join the lists the language leaves optional too (every piece gets its nearest row)")
    ap.add_argument("--plan", action="store_true", help="print the plan and stop")
    a = ap.parse_args(argv)
    spec = yaml.safe_load(Path(a.spec).read_text())
    given = yaml.safe_load(Path(a.given).read_text()) if a.given else {}
    c = Composer(spec, a.namespace, a.llm, given, a.bucket, tuple(x for x in a.carry.split(",") if x), a.judge, a.optional_lists)
    manifest, report = c.compose()
    print(plan_text(c, report))
    if a.plan:
        return 0
    out = Path(a.out or f"{a.namespace}.manifest.yaml")
    out.write_text(yaml.safe_dump(manifest, sort_keys=False, width=140, allow_unicode=True))
    out.with_suffix(".plan.json").write_text(json.dumps({
        "levels": [{"name": lv.name, "depth": lv.depth, "language_level": lv.ld, "class": lv.cls, "place": lv.place, "how": lv.how,
                    "category": lv.category, "source": lv.source, "fields": lv.fields} for lv in c.levels],
        "branches": branches(c), "indexers": c.indexers, "report": report}, indent=1))
    print(f"\nwrote {out} ({len(manifest['collections'])} collections, {len(manifest['taxonomies'])} taxonomies, {len(manifest['retrievers'])} retrievers)")
    if a.folder:
        from .cli import main as cli
        return cli(["apply", str(out), "--seed-folder", a.folder])
    return 0


if __name__ == "__main__":
    sys.exit(main())
