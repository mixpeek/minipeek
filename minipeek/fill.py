"""Answers with Cloud's keys: each success answer is filled from the response model Mixpeek's openapi.json declares
for its route (contract/response_models.json, written by scripts/refresh_contract.py). A property the answer lacks
is added at its schema default, or as null when the schema allows null, as Cloud's response models serialize
every field. Nothing minipeek set is changed or removed, and a property with neither a default nor null is left
out rather than guessed. MINIPEEK_FILL_RESPONSES=0 turns this off.

A replay on Cloud found most differences were keys Cloud returns and minipeek left out (matrix/replay-probe-2026-12-10.md).
"""
from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

MODELS = Path(__file__).parent / "contract" / "response_models.json"


@lru_cache(maxsize=1)
def models() -> dict:
    return json.loads(MODELS.read_text()) if MODELS.exists() else {"routes": {}, "components": {}}


def _resolve(s: Any) -> dict:
    comps = models()["components"]
    seen = 0
    while isinstance(s, dict) and "$ref" in s and seen < 20:
        s = comps.get(s["$ref"].split("/")[-1]) or {}
        seen += 1
    return s if isinstance(s, dict) else {}


def _nullable(s: dict) -> bool:
    s = _resolve(s)
    if s.get("type") == "null" or (isinstance(s.get("type"), list) and "null" in s["type"]):
        return True
    return any(_resolve(x).get("type") == "null" for x in s.get("anyOf") or s.get("oneOf") or [])


def _branch(value: Any, s: dict) -> dict:
    """The schema a value is, out of anyOf/oneOf: for an object, the object branch sharing most keys."""
    s = _resolve(s)
    alts = s.get("anyOf") or s.get("oneOf")
    if not alts:
        return s
    alts = [_resolve(a) for a in alts]
    if isinstance(value, dict):
        objs = [a for a in alts if a.get("properties")]
        if not objs:
            return s
        return max(objs, key=lambda a: len(set(a["properties"]) & set(value)))
    if isinstance(value, list):
        return next((a for a in alts if a.get("type") == "array"), s)
    return s


def fill(value: Any, schema: Any, depth: int = 0) -> Any:
    if depth > 12 or value is None:
        return value
    s = _branch(value, schema)
    if isinstance(value, dict) and s.get("properties"):
        for k, ps in s["properties"].items():
            if k in value:
                value[k] = fill(value[k], ps, depth + 1)
                continue
            r = _resolve(ps)
            if "default" in ps or "default" in r:
                value[k] = copy.deepcopy(ps.get("default", r.get("default")))
            elif _nullable(ps):
                value[k] = None
    elif isinstance(value, dict) and isinstance(s.get("additionalProperties"), dict):  # a map: fill each value
        for k in list(value):
            value[k] = fill(value[k], s["additionalProperties"], depth + 1)
    elif isinstance(value, list) and s.get("items"):
        return [fill(v, s["items"], depth + 1) for v in value]
    return value


def _norm(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


def for_route(method: str, template: str) -> Any:
    return models()["routes"].get(f"{method.upper()} {_norm(template)}")


class FillResponses:
    """ASGI middleware: fills a JSON success answer from its route's response model."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/") or os.environ.get("MINIPEEK_FILL_RESPONSES") == "0":
            return await self.app(scope, receive, send)
        start: dict = {}
        chunks: list[bytes] = []

        async def send_(msg):
            if msg["type"] == "http.response.start":
                start.update(msg)
                return
            if msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if msg.get("more_body"):
                    return
                body = b"".join(chunks)
                headers = list(start.get("headers") or [])
                ctype = dict(headers).get(b"content-type", b"")
                route = scope.get("route")
                schema = for_route(scope["method"], route.path) if route is not None and start.get("status", 500) < 300 \
                    and b"json" in ctype else None
                if schema is not None and body.strip():
                    try:
                        body = json.dumps(fill(json.loads(body), schema)).encode()
                        headers = [(k, v) for k, v in headers if k.lower() != b"content-length"] + \
                                  [(b"content-length", str(len(body)).encode())]
                    except ValueError:
                        pass
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": body, "more_body": False})
                return
            await send(msg)

        await self.app(scope, receive, send_)
