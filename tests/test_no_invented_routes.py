"""Hard rule (Ethan, 12-08 evening; docs/PARITY.md): minipeek invents no API. Every /v1 route it serves is one of
Mixpeek's (server/openapi.json, read from MIXPEEK_REPO or ~/Dev/mixpeek when present; Mixpeek's nightly
minipeek_compat check 3 holds the same line from its side), and nothing outside /v1 is served except the listed local
pieces: the health probe Mixpeek's e2e calls, the storage adapter a presigned upload URL points at, and the local UI."""
import json
import os
import re
from pathlib import Path

import pytest

from minipeek.server import create_app

LOCAL = {
    ("GET", "/healthz"),                                   # the probe Mixpeek's e2e drivers call first
    ("PUT", "/minipeek/uploads/{b}/{uid}/content"),        # storage adapter: where the upload URL points (Mixpeek: S3)
}
LOCAL_PREFIXES = ("/ui", "/docs", "/redoc", "/openapi.json")  # the local UI and the app's own schema pages


def _routes():
    out = set()
    for r in create_app().routes:
        for m in getattr(r, "methods", None) or []:
            if m != "HEAD":
                out.add((m, r.path))
    return out


def norm(p):
    return re.sub(r"\{[^}]+\}", "{}", p.rstrip("/"))


def test_nothing_outside_v1_but_the_listed_local_pieces():
    extra = sorted((m, p) for m, p in _routes() if not p.startswith("/v1") and (m, p) not in LOCAL
                   and not p.startswith(LOCAL_PREFIXES) and p != "/")
    assert not extra, f"routes outside Mixpeek's API: {extra}"


def test_every_v1_route_is_mixpeeks():
    spec = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek")) / "server" / "openapi.json"
    if not spec.exists():
        pytest.skip(f"no Mixpeek checkout with {spec} (set MIXPEEK_REPO); Mixpeek's minipeek_compat checks this nightly")
    paths = json.loads(spec.read_text())["paths"]
    theirs = {(m.upper(), norm(p)) for p, ops in paths.items() for m in ops if m in ("get", "post", "put", "patch", "delete")}
    mine = {(m, norm(p)) for m, p in _routes() if p.startswith("/v1")}
    assert not sorted(mine - theirs), f"minipeek /v1 routes Mixpeek does not have: {sorted(mine - theirs)}"
