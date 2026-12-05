"""Relevance from plain-language criteria, for when there are no labels: an LLM writes the searches and judges results.

    j = Judge("a product counts only if the photo shows it whole", goal, objs, cache_dir)
    queries = j.write_queries(12)        # searches someone with this goal would make, from the samples
    j.relevant("a red velvet sofa", ["sofa1.jpg", "lamp2.jpg"])   # {"sofa1.jpg"}

Each (criteria, search, sample) judgment is asked once and kept in <cache>/judgments.sqlite. Up to 10 candidates go in
one call. `max_calls` caps the spend; past it, unjudged results count as not relevant and the record says so.
The model is whichever provider llm.py finds (GEMINI_API_KEY, OPENAI_API_KEY, or MINIPEEK_LLM).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

from . import llm


class Judge:
    def __init__(self, criteria: str, goal: str, objs: dict, cache_dir: Path, max_calls: int = 300):
        import os

        self.criteria, self.goal = criteria, goal
        self.max_calls = int(os.environ.get("MINIPEEK_JUDGE_MAX_CALLS") or max_calls)
        self.docs = {o["source"]: o for v in objs.values() for o in v}
        self.files: dict[str, list[tuple[str, str]]] = {}  # source -> [(kind, file)]: what the judge looks at or listens to
        for kind, v in objs.items():
            for o in v:
                if o.get("file"):
                    self.files.setdefault(o["source"], []).append((kind, o["file"]))
                if o.get("text") and self.docs.get(o["source"]) is not o:  # a row's own words beside its files
                    self.docs[o["source"]] = {**self.docs[o["source"]], "text": o["text"]}
        self.calls = 0
        self.unjudged = 0
        self.errors = 0
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(Path(cache_dir) / "judgments.sqlite"), timeout=30, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS j (k BLOB PRIMARY KEY, rel INTEGER)")
        self.db.commit()

    def _key(self, query: str, source: str) -> bytes:
        return hashlib.sha1(f"{self.criteria}\x00{query}\x00{source}".encode()).digest()

    def _text(self, source: str) -> str:
        o = self.docs.get(source) or {}
        return " | ".join(x for x in (o.get("title"), o.get("description") or o.get("text")) if x)[:900]

    def _media(self, source: str) -> tuple[list[bytes], str]:
        """A small picture of an image or a video (its middle frame), and the words of an audio file, for one candidate."""
        from . import media

        pics, said = [], []
        for kind, f in (self.files.get(source) or [])[:3]:
            try:
                path = str(media.local_path(f))
                if kind == "images":
                    pics += media.frames_at(path, [0.0], width=384)[:1]
                elif kind == "videos":
                    pics += media.frames_at(path, [media.duration(path) / 2], width=384)
                elif kind == "audios":
                    said.append(" ".join(x["text"] for x in media.transcript(path))[:1200])
            except Exception:  # a file the judge can't read is judged on its words alone
                continue
        return pics[:1], " ".join(said)  # one low-detail picture a candidate keeps a judged run near cents

    def write_queries(self, n: int = 12) -> list[str]:
        sample = list(self.docs.values())[:60]
        pics: list[bytes] = []
        lines = []
        for o in sample:
            line = f"- {self._text(o['source'])[:200] or o['source']}"
            if len(pics) < 12 and not (o.get("description") or o.get("text")):  # wordless media: show it instead
                ims, said = self._media(o["source"])
                if ims:
                    line += f" (picture {len(pics) + 1})"
                    pics += ims
                if said:
                    line += f" Spoken: {said[:300]}"
            lines.append(line)
        listing = "\n".join(lines)
        prompt = (f"Someone has this goal: {self.goal}\nWhat they count as a good result: {self.criteria}\n\n"
                  f"Here are samples of their data:\n{listing}\n\nWrite {n} different searches they would actually type "
                  "into a search box to find items in this data. Vary them: specific and broad, some naming attributes, "
                  "some describing what they see. Don't copy titles word for word.")
        self.calls += 1
        _, parsed = llm.generate(prompt, schema={"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                                                 "required": ["queries"]}, temperature=0.4, images=pics or None, image_detail="low")
        qs = [q.strip() for q in (parsed or {}).get("queries") or [] if isinstance(q, str) and q.strip()]
        if not qs:
            raise llm.LLMUnavailable("the model wrote no searches")
        return qs[:n]

    def _ask(self, prompt: str, schema: dict, images: list[bytes] | None = None):
        import time

        for i in range(3):
            try:
                _, parsed = llm.generate(prompt, schema=schema, images=images or None, image_detail="low")
                return parsed if isinstance(parsed, dict) else None
            except llm.LLMUnavailable:
                raise
            except Exception:  # a dropped connection, a rate limit: back off and try again
                time.sleep(2 * (i + 1))
        return None

    SCHEMA = {"type": "object", "properties": {"relevant": {"type": "array", "items": {"type": "integer"}}},
              "required": ["relevant"]}

    def relevant(self, query: str, sources: list[str]) -> set[str]:
        return self.relevant_many([(query, sources)])[0]

    def relevant_many(self, items: list[tuple[str, list[str]]], workers: int | None = None) -> list[set[str]]:
        """The relevant sources for each (search, results) pair. Cached pairs are read first; the calls left run a few
        at a time, since a call spends most of its time waiting on the provider."""
        from concurrent.futures import ThreadPoolExecutor

        outs: list[set[str]] = [set() for _ in items]
        plans = []
        for idx, (query, sources) in enumerate(items):
            todo = []
            for s in dict.fromkeys(x for x in sources if x):
                row = self.db.execute("SELECT rel FROM j WHERE k = ?", (self._key(query, s),)).fetchone()
                if row is None:
                    todo.append(s)
                elif row[0]:
                    outs[idx].add(s)
            step = 5 if any(self.files.get(s) for s in todo) else 10  # pictures make a call bigger: fewer per call
            for i in range(0, len(todo), step):
                batch = todo[i: i + step]
                if self.calls >= self.max_calls:
                    self.unjudged += len(batch)
                    continue
                lines, pics = [], []
                for j, s in enumerate(batch):
                    ims, said = self._media(s)
                    tag = f" (pictures {len(pics) + 1}-{len(pics) + len(ims)} in order)" if ims else ""
                    pics += ims
                    lines.append(f"[{j}] {self._text(s) or s}{tag}" + (f" Spoken: {said}" if said else ""))
                cands = "\n".join(lines)
                prompt = (f"You judge search results.\nThe user's goal: {self.goal}\nWhat counts as relevant: {self.criteria}\n"
                          f"Search: {query}\n\nCandidates:\n{cands}\n\nList the numbers of the candidates that are relevant to "
                          "this search under that definition. Judge each by what its pictures show and its words say. An empty "
                          "list is a fine answer.")
                self.calls += 1
                plans.append((idx, query, batch, prompt, pics))
        n = workers or int(os.environ.get("MINIPEEK_JUDGE_WORKERS") or 4)
        with ThreadPoolExecutor(max(1, n)) as pool:
            answers = list(pool.map(lambda p: self._ask(p[3], self.SCHEMA, p[4]), plans))
        for (idx, query, batch, _prompt, _pics), parsed in zip(plans, answers):
            if parsed is None:  # the provider failed three times: these stay unjudged (not relevant), and the record says so
                self.unjudged += len(batch)
                self.errors += 1
                continue
            yes = {int(x) for x in (parsed or {}).get("relevant") or [] if str(x).lstrip("-").isdigit()}
            self.db.executemany("INSERT OR REPLACE INTO j VALUES (?, ?)",
                                [(self._key(query, s), int(j in yes)) for j, s in enumerate(batch)])
            outs[idx] |= {s for j, s in enumerate(batch) if j in yes}
        self.db.commit()
        return outs
