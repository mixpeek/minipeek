"""Relevance from plain-language criteria, for when there are no labels: an LLM writes the searches and judges results.

    j = Judge("a product counts only if the photo shows it whole", goal, objs, cache_dir)
    queries = j.write_queries(12)        # searches someone with this goal would make, from the samples
    j.relevant("a red velvet sofa", ["sofa1.jpg", "lamp2.jpg"])   # {"sofa1.jpg"}

Each (criteria, search, sample) judgment is asked once and kept in <cache>/judgments.sqlite. Up to 10 candidates go in
one call. `max_calls` caps the spend; past it, unjudged results count as not relevant and the record says so.
The model is whichever provider llm.py finds (a provider's key in the environment, or MINIPEEK_LLM).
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
        self.db.execute("CREATE TABLE IF NOT EXISTS g (k BLOB PRIMARY KEY, grade INTEGER)")  # teacher grades 0..3
        self.db.execute("CREATE TABLE IF NOT EXISTS nf (k BLOB PRIMARY KEY, none_fit INTEGER)")  # per query and candidate set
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

    # ---- the teacher (12-08): graded candidates and "none fit", for training students ---------------------------------

    GRADES = {0: "not relevant", 1: "same broad topic only", 2: "relevant", 3: "a strong match (the same story or item)"}
    GRADE_SCHEMA = {"type": "object", "properties": {
        "grades": {"type": "array", "items": {"type": "object", "properties": {
            "n": {"type": "integer"}, "grade": {"type": "integer", "minimum": 0, "maximum": 3}}, "required": ["n", "grade"]}},
        "none_fit": {"type": "boolean"}}, "required": ["grades", "none_fit"]}

    def grade_many(self, items: list[tuple[str, list[str]]], per_call: int = 20, workers: int | None = None) -> list[dict]:
        """For each (query, candidates): {"grades": {source: 0..3}, "none_fit": bool, "judged": bool}. One call grades up to
        `per_call` candidates and says whether none of them would satisfy the user (the no-match label). Cached like
        relevant(); the call cap applies, and a query past it comes back with judged false."""
        from concurrent.futures import ThreadPoolExecutor

        outs: list[dict] = [{"grades": {}, "none_fit": False, "judged": True} for _ in items]
        plans = []
        for idx, (query, sources) in enumerate(items):
            srcs = list(dict.fromkeys(x for x in sources if x))[:per_call]
            nk = hashlib.sha1(f"{self.criteria}\x00{query}\x00" .encode() + "\x01".join(sorted(srcs)).encode()).digest()
            cached = [self.db.execute("SELECT grade FROM g WHERE k = ?", (self._key(query, x),)).fetchone() for x in srcs]
            nf = self.db.execute("SELECT none_fit FROM nf WHERE k = ?", (nk,)).fetchone()
            if all(c is not None for c in cached) and nf is not None:
                outs[idx] = {"grades": {x: c[0] for x, c in zip(srcs, cached)}, "none_fit": bool(nf[0]), "judged": True}
                continue
            if self.calls >= self.max_calls:
                outs[idx]["judged"] = False
                self.unjudged += len(srcs)
                continue
            lines, pics = [], []
            for j, x in enumerate(srcs):
                ims, said = self._media(x)
                tag = f" (picture {len(pics) + 1})" if ims else ""
                pics += ims
                lines.append(f"[{j}] {self._text(x) or x}{tag}" + (f" Spoken: {said}" if said else ""))
            scale = "; ".join(f"{k} = {v}" for k, v in self.GRADES.items())
            prompt = (f"You grade search results for training a smaller model.\nThe user's goal: {self.goal}\n"
                      f"What counts as relevant: {self.criteria}\nSearch: {query}\n\nCandidates:\n" + "\n".join(lines) +
                      f"\n\nGrade every candidate on this scale: {scale}. Then say none_fit: true when no candidate here "
                      "would satisfy the user (they would rather see nothing than any of these), false otherwise.")
            self.calls += 1
            plans.append((idx, query, srcs, nk, prompt, pics))
        n = workers or int(os.environ.get("MINIPEEK_JUDGE_WORKERS") or 4)
        with ThreadPoolExecutor(max(1, n)) as pool:
            answers = list(pool.map(lambda p: self._ask(p[4], self.GRADE_SCHEMA, p[5]), plans))
        for (idx, query, srcs, nk, _p, _i), parsed in zip(plans, answers):
            if parsed is None:
                outs[idx]["judged"] = False
                self.unjudged += len(srcs)
                self.errors += 1
                continue
            g = {}
            for row in parsed.get("grades") or []:
                try:
                    j, v = int(row["n"]), max(0, min(3, int(row["grade"])))
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= j < len(srcs):
                    g[srcs[j]] = v
            for x in srcs:
                g.setdefault(x, 0)
            nf = bool(parsed.get("none_fit"))
            self.db.executemany("INSERT OR REPLACE INTO g VALUES (?, ?)", [(self._key(query, x), v) for x, v in g.items()])
            self.db.execute("INSERT OR REPLACE INTO nf VALUES (?, ?)", (nk, int(nf)))
            outs[idx] = {"grades": g, "none_fit": nf, "judged": True}
        self.db.commit()
        return outs


def agreement(graded: list[dict], queries: list[str], human: dict[str, set], relevant_at: int = 2) -> dict:
    """How far the teacher agrees with human labels: per candidate (grade >= relevant_at vs the human set), Cohen's kappa
    on those yes/no calls, and the no-match call (the human set empty vs none_fit). Use a teacher only once its kappa
    reaches what a second human would."""
    tp = fp = fn = tn = 0
    nf_right = nf_n = 0
    for q, g in zip(queries, graded):
        if not g.get("judged") or q not in human:
            continue
        h = set(map(str, human[q]))
        for x, v in g["grades"].items():
            t, y = v >= relevant_at, str(x) in h
            tp += t and y
            fp += t and not y
            fn += (not t) and y
            tn += (not t) and not y
        nf_n += 1
        nf_right += g["none_fit"] == (not (h & set(map(str, g["grades"]))))
    n = tp + fp + fn + tn
    po = (tp + tn) / n if n else 0.0
    pe = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (n * n) if n else 0.0
    return {"pairs": n, "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "kappa": round((po - pe) / (1 - pe), 4) if n and pe < 1 else None,
            "none_fit_accuracy": round(nf_right / nf_n, 4) if nf_n else None, "queries": nf_n}

