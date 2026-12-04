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
import sqlite3
from pathlib import Path

from . import llm


class Judge:
    def __init__(self, criteria: str, goal: str, objs: dict, cache_dir: Path, max_calls: int = 300):
        self.criteria, self.goal, self.max_calls = criteria, goal, max_calls
        self.docs = {o["source"]: o for v in objs.values() for o in v}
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

    def write_queries(self, n: int = 12) -> list[str]:
        sample = list(self.docs.values())[:60]
        listing = "\n".join(f"- {self._text(o['source'])[:200] or o['source']}" for o in sample)
        prompt = (f"Someone has this goal: {self.goal}\nWhat they count as a good result: {self.criteria}\n\n"
                  f"Here are samples of their data:\n{listing}\n\nWrite {n} different searches they would actually type "
                  "into a search box to find items in this data. Vary them: specific and broad, some naming attributes, "
                  "some describing what they see. Don't copy titles word for word.")
        self.calls += 1
        _, parsed = llm.generate(prompt, schema={"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                                                 "required": ["queries"]}, temperature=0.4)
        qs = [q.strip() for q in (parsed or {}).get("queries") or [] if isinstance(q, str) and q.strip()]
        if not qs:
            raise llm.LLMUnavailable("the model wrote no searches")
        return qs[:n]

    def _ask(self, prompt: str, schema: dict):
        import time

        for i in range(3):
            try:
                _, parsed = llm.generate(prompt, schema=schema)
                return parsed if isinstance(parsed, dict) else None
            except llm.LLMUnavailable:
                raise
            except Exception:  # a dropped connection, a rate limit: back off and try again
                time.sleep(2 * (i + 1))
        return None

    def relevant(self, query: str, sources: list[str]) -> set[str]:
        out, todo = set(), []
        for s in dict.fromkeys(x for x in sources if x):
            row = self.db.execute("SELECT rel FROM j WHERE k = ?", (self._key(query, s),)).fetchone()
            if row is None:
                todo.append(s)
            elif row[0]:
                out.add(s)
        for i in range(0, len(todo), 10):
            batch = todo[i: i + 10]
            if self.calls >= self.max_calls:
                self.unjudged += len(batch)
                continue
            cands = "\n".join(f"[{j}] {self._text(s) or s}" for j, s in enumerate(batch))
            prompt = (f"You judge search results.\nThe user's goal: {self.goal}\nWhat counts as relevant: {self.criteria}\n"
                      f"Search: {query}\n\nCandidates:\n{cands}\n\nList the numbers of the candidates that are relevant to "
                      "this search under that definition. An empty list is a fine answer.")
            self.calls += 1
            parsed = self._ask(prompt, {"type": "object", "properties": {"relevant": {"type": "array", "items": {"type": "integer"}}},
                                        "required": ["relevant"]})
            if parsed is None:  # the provider failed three times: these stay unjudged (not relevant), and the record says so
                self.unjudged += len(batch)
                self.errors += 1
                continue
            yes = {int(x) for x in (parsed or {}).get("relevant") or [] if str(x).lstrip("-").isdigit()}
            self.db.executemany("INSERT OR REPLACE INTO j VALUES (?, ?)",
                                [(self._key(query, s), int(j in yes)) for j, s in enumerate(batch)])
            self.db.commit()
            out |= {s for j, s in enumerate(batch) if j in yes}
        return out
