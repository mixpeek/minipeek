"""Teachers: a strong model labels queries that have no human labels (docs/TRAINING.md, step 1).

Each teacher sees a query and its top candidates (title, description and the first words of speech) and answers
{"best": id or null, "relevant": [ids]}. Answers are cached one JSON object per line ({"id", "cands", "best",
"relevant"}, the training spec's teacher.jsonl format), so a run resumes and its labels can be read back by flag_run.

A teacher is named "<provider>:<model>":
- claude-cli:claude-opus-5-5   the local `claude -p` (no tools), as the training spec runs Opus
- gemini:gemini-4-neon         the Generative Language API (GEMINI_API_KEY)
- anthropic:<model>            the Anthropic API (ANTHROPIC_API_KEY)
Every call is a model call that may bill; the caller caps how many queries it sends.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Callable, Iterable

RUBRIC = """You label training data for a retrieval system. A user has the QUERY below. A candidate is RELEVANT when it
meets this standard: {criteria}
If no candidate is relevant, say so: returning nothing is better than a wrong result.

Answer with JSON only, no prose: {{"best": "<candidate id or null>", "relevant": ["<candidate id>", ...]}}
"best" is the one candidate the user would most want, or null if none is relevant."""

SCHEMA = {"type": "object", "properties": {"best": {"type": "string", "nullable": True},
                                           "relevant": {"type": "array", "items": {"type": "string"}}},
          "required": ["relevant"]}


def candidate_text(doc: dict, fields: Iterable[str] = ("title", "description"), speech: str | None = "transcription",
                   words: int = 50, limit: int = 350) -> str:
    head = ". ".join(str(doc[f]).strip() for f in fields if doc.get(f))[:limit]
    sp = " ".join(str(doc.get(speech) or "").split()[:words]) if speech else ""
    return head + (f" | speech: {sp}" if sp else "")


def prompt(criteria: str, query: str, candidates: list[tuple[str, str]], query_limit: int = 1500) -> str:
    lines = [RUBRIC.format(criteria=criteria), "", "QUERY:", query[:query_limit], "", "CANDIDATES:"]
    lines += [f"- id {cid}: {text}" for cid, text in candidates]
    return "\n".join(lines)


def _claude_cli(p: str, model: str) -> dict:
    r = subprocess.run(["claude", "-p", "--model", model, "--no-session-persistence", "--output-format", "text",
                        "--disallowedTools", "Bash,Edit,Write,Read,WebFetch,WebSearch,Agent"],
                       input=p, capture_output=True, text=True, timeout=300)
    m = re.search(r"\{.*\}", r.stdout, re.S)
    if not m:
        raise RuntimeError(f"no JSON from the teacher: {r.stdout[:200]} {r.stderr[:200]}")
    return json.loads(m.group(0))


def asker(teacher: str) -> Callable[[str], dict]:
    provider, _, model = teacher.partition(":")
    if provider == "claude-cli":
        return lambda p: _claude_cli(p, model or "claude-opus-5-5")

    def ask(p: str) -> dict:
        from . import llm

        _, parsed = llm.generate(p, schema=SCHEMA, model=model or None, provider_name=provider)
        if not isinstance(parsed, dict):
            raise RuntimeError("no JSON from the teacher")
        return parsed

    return ask


def label(items: list[dict], teacher: str, cache: str | Path, criteria: str, limit: int = 0,
          ask: Callable[[str], dict] | None = None, log=print) -> dict[str, dict]:
    """items: [{"id", "query", "candidates": [(id, text), ...]}]. Asks the teacher about each item not yet in `cache`
    (at most `limit` new ones when limit > 0) and returns every cached answer. Ids outside the shown candidates are
    dropped, so a teacher cannot invent a result."""
    ask = ask or asker(teacher)
    path = Path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    n = 0
    for it in items:
        if it["id"] in done:
            continue
        if limit and n >= limit:
            break
        shown = [c for c, _ in it["candidates"]]
        ans = ask(prompt(criteria, it["query"], it["candidates"]))
        ok = set(shown)
        rec = {"id": it["id"], "cands": shown, "best": ans.get("best") if ans.get("best") in ok else None,
               "relevant": [v for v in ans.get("relevant") or [] if v in ok], "teacher": teacher}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done[it["id"]] = rec
        n += 1
        if log:
            log(f"{teacher} {it['id']}: best {rec['best']}, {len(rec['relevant'])} relevant")
    return done
