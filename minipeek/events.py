"""What changed, as it happens: one JSON line per event in <MINIPEEK_HOME>/events.jsonl.

Every process that writes the store appends here: the HTTP API, the CLI, the MCP server an agent drives, a tuning
run. The UI follows the file over server-sent events (GET /ui/events), so it shows an agent's work live even when
the agent runs in another process. Kinds: resource (created, updated, deleted), batch, apply, execute, eval,
candidate (a tuning candidate scored), decision (a tuning run picked or kept), measure (an extractor scored against an
answer key).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_root: Path | None = None


def bind(root: Path) -> None:
    global _root
    _root = Path(root)


def path() -> Path:
    return (_root or Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek").resolve()) / "events.jsonl"


def emit(kind: str, namespace: str | None = None, **data: Any) -> None:
    rec = {"ts": round(time.time(), 3), "kind": kind, "namespace": namespace, "pid": os.getpid(), **data}
    line = json.dumps(rec, default=str) + "\n"
    with _lock:
        p = path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(line)
        if p.stat().st_size > 20_000_000:  # keep the log small: the newest half stays
            data_ = p.read_bytes()
            p.write_bytes(data_[len(data_) // 2:].split(b"\n", 1)[-1])


def tail(offset: int = 0) -> tuple[list[dict], int]:
    p = path()
    if not p.exists():
        return [], 0
    size = p.stat().st_size
    if offset > size:
        offset = 0
    with open(p, "rb") as f:
        f.seek(offset)
        chunk = f.read()
    lines, rest = chunk.rsplit(b"\n", 1) if b"\n" in chunk else (b"", chunk)
    out = [json.loads(x) for x in lines.split(b"\n") if x.strip()]
    return out, offset + len(chunk) - len(rest)
