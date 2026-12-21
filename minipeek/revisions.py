"""Manifest revisions, as Mixpeek keeps them (api/manifest/revisions.py): every applied manifest body, numbered per
namespace. Apply answers {namespace: number} in `revisions`, and POST /v1/manifest/diff?against_revision=N compares a
manifest with one. So a trial of an extractor is a revision, and its scores name the number they were made at.

The body is the manifest as parsed: parameters resolved, taxonomy labels expanded, ${...} secret references kept, and
the value under any secret-like key redacted. One row per revision, revision:<namespace>:<number> of the store's
`revisions` state table (state.py), outside the namespace, so it is in no collection list and no export, and a namespace
made again under its name goes on counting, as on Mixpeek."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import state

REDACTED = "<redacted>"
_SECRET_KEY = re.compile(r"(password|passwd|secret|token|api_?key|credential|private_key)", re.I)
PLACED = ("buckets", "collections", "retrievers", "clusters", "taxonomies", "triggers")


def redact(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, key) for v in value]
    if key and _SECRET_KEY.search(key) and isinstance(value, str) and value and not value.startswith("${"):
        return REDACTED
    return value


def declared(m: dict) -> list[str]:
    """Every namespace the manifest declares or places a resource in."""
    names = {n.get("name") for n in m.get("namespaces") or [] if isinstance(n, dict)}
    names |= {r.get("namespace") for sec in PLACED for r in m.get(sec) or [] if isinstance(r, dict)}
    return sorted(n for n in names if n)


def _dir(root: Path, namespace: str) -> Path:
    """Where an older minipeek kept a namespace's revisions, one JSON file each."""
    return Path(root) / "revisions" / quote(namespace, safe="").replace(".", "%2E")


def _rid(namespace: str, n: int) -> str:
    return f"revision:{namespace}:{int(n)}"


def _import(t, root: Path) -> None:
    d = Path(root) / "revisions"
    files = [f for f in d.glob("*/*.json") if f.stem.isdigit()] if d.is_dir() else []
    rows = {}
    for f in sorted(files, key=lambda f: (f.parent.name, int(f.stem))):
        rec = json.loads(f.read_text())
        rows[_rid(rec["namespace"], rec["revision"])] = rec
    if rows:
        state.import_rows(t, rows)
        for f in files:
            state.mark_imported(f)


def _table(root: Path):
    return state.table(root, "revisions", _import)


def _numbers(t, namespace: str) -> list[int]:
    return sorted(int(p["revision"]) for p in t.rows(f"revision:{namespace}:").values() if p["namespace"] == namespace)


def record(root: Path, m: dict) -> dict[str, int]:
    """Store the manifest as the next revision of each namespace it declares: {namespace: number}, all in one commit.
    Two applies at once never share a number: the commit that loses its number reads the other and counts again."""
    from .signal_store import _now

    body = json.loads(json.dumps(redact(m), default=str))
    names, out = declared(m), {}
    if not names:
        return out

    def next_numbers(t):
        at = _now()
        for ns in names:
            out[ns] = (_numbers(t, ns) or [0])[-1] + 1
        return {_rid(ns, out[ns]): {"namespace": ns, "revision": out[ns], "applied_at": at, "body": body} for ns in names}
    _table(root).update(next_numbers)
    return out


def get(root: Path, namespace: str, revision: int) -> dict | None:
    """The stored body of one revision, or None."""
    rec = _table(root).get(_rid(namespace, revision))
    return rec["body"] if rec else None


def latest(root: Path, namespace: str) -> int | None:
    return (_numbers(_table(root), namespace) or [None])[-1]
