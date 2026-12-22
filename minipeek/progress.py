"""One line per step of a long loop, appended to a progress file, so anyone can read where a run is without
interrupting it: tail -f the file.

The file is $MINIPEEK_PROGRESS when set (point it into the run folder), else <home>/progress.jsonl. Each line is JSON:
{at, step, extractor, dataset, split, candidate, score: {measure: value}, trial, ...}. Writing never fails a run.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path


def path(root: str | Path | None = None) -> Path | None:
    p = os.environ.get("MINIPEEK_PROGRESS")
    if p:
        return Path(p)
    return Path(root) / "progress.jsonl" if root else None


def note(step: str, root: str | Path | None = None, **fields) -> None:
    f = path(root)
    if f is None:
        return
    line = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"), "step": step,
            **{k: v for k, v in fields.items() if v is not None}}
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as fh:
            fh.write(json.dumps(line, default=str) + "\n")
    except OSError:
        pass
