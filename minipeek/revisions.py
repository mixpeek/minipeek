"""Manifest revisions, as Mixpeek keeps them (api/manifest/revisions.py): every applied manifest body, numbered per
namespace. Apply answers {namespace: number} in `revisions`, and POST /v1/manifest/diff?against_revision=N compares a
manifest with one. So a trial of an extractor is a revision, and its scores name the number they were made at.

The body is the manifest as parsed: parameters resolved, taxonomy labels expanded, ${...} secret references kept, and
the value under any secret-like key redacted. One file per revision, <store>/revisions/<namespace>/<number>.json,
outside the namespace, so it is in no collection list and no export, and a namespace made again under its name goes on
counting, as on Mixpeek."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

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
    return Path(root) / "revisions" / quote(namespace, safe="").replace(".", "%2E")


def _numbers(d: Path) -> list[int]:
    return sorted(int(f.stem) for f in d.glob("*.json") if f.stem.isdigit()) if d.is_dir() else []


def record(root: Path, m: dict) -> dict[str, int]:
    """Store the manifest as the next revision of each namespace it declares: {namespace: number}."""
    from .signal_store import _now

    out = {}
    body = redact(m)
    for ns in declared(m):
        d = _dir(root, ns)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{os.getpid()}.{os.urandom(4).hex()}.tmp"
        n = (_numbers(d) or [0])[-1] + 1
        try:
            while True:
                tmp.write_text(json.dumps({"namespace": ns, "revision": n, "applied_at": _now(), "body": body}, default=str))
                try:  # a link fails when the number is taken, so two applies at once never share one
                    os.link(tmp, d / f"{n}.json")
                    break
                except FileExistsError:
                    n += 1
        finally:
            tmp.unlink(missing_ok=True)
        out[ns] = n
    return out


def get(root: Path, namespace: str, revision: int) -> dict | None:
    """The stored body of one revision, or None."""
    f = _dir(root, namespace) / f"{int(revision)}.json"
    return json.loads(f.read_text())["body"] if f.exists() else None


def latest(root: Path, namespace: str) -> int | None:
    return (_numbers(_dir(root, namespace)) or [None])[-1]
