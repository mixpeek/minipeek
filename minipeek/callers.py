"""Which callers the HTTP server answers: programs, and its own pages. Never another website's page.

minipeek has no login, and a manifest can run code (the code_execution stage), so a browser tab on any other site must
not be able to reach it. A program (curl, the Mixpeek SDK) sends none of the headers checked here except Host.
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

#: Pages a link on another site may open. They are HTML, and change nothing until the person acts.
PAGES = ("/", "/ui", "/ui/", "/ui/judge", "/docs")
NO_FRAMES = [(b"x-frame-options", b"DENY"), (b"content-security-policy", b"frame-ancestors 'none'")]
OTHER_SITE = "minipeek answers its own pages and local programs, not a page on another site"


def host_allowed(host: str) -> bool:
    """False for a public DNS name: a site can point its own name at 127.0.0.1 (DNS rebinding) and then read answers as
    if it were this server. An IP address, localhost and a name with no dot (a container's) cannot be used that way.
    MINIPEEK_ALLOWED_HOSTS adds names, comma separated."""
    try:
        name = (urlsplit("//" + host).hostname or "").rstrip(".")
    except ValueError:
        return False
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    extra = {h.strip().lower() for h in os.environ.get("MINIPEEK_ALLOWED_HOSTS", "").split(",")}
    return "." not in name or name.endswith(".localhost") or name == "host.docker.internal" or name in extra


def refusal(scope) -> str | None:
    """Why this request is refused, or None."""
    h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
    host = h.get("host", "")
    if not host_allowed(host):
        return f"minipeek does not answer for the host {host[:100]!r}; to allow it, set MINIPEEK_ALLOWED_HOSTS"
    origin = h.get("origin")
    if origin is not None:
        try:
            netloc = urlsplit(origin).netloc.lower()  # empty for "null": a sandboxed frame, a data: page
        except ValueError:
            netloc = ""
        if netloc != host.lower():
            return OTHER_SITE
    if h.get("sec-fetch-site") in ("cross-site", "same-site"):  # same-site: another port on this machine
        link = (scope["method"] == "GET" and h.get("sec-fetch-mode") == "navigate"
                and h.get("sec-fetch-dest") == "document")
        if not (link and scope["path"] in PAGES):
            return OTHER_SITE
    return None


class LocalCallers:
    """ASGI middleware, outermost: a refused request reaches no route. No answer may be framed by another site."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        why = refusal(scope)
        if why:
            from .service import error_envelope

            return await JSONResponse(error_envelope(403, why), status_code=403)(scope, receive, send)

        async def send_(msg):
            if msg["type"] == "http.response.start":
                msg = {**msg, "headers": [*(msg.get("headers") or []), *NO_FRAMES]}
            await send(msg)

        await self.app(scope, receive, send_)
