"""return_presigned_urls: a local file a document names becomes a link to this server, as Mixpeek signs a storage URL.

Mixpeek answers an execute or a document read with return_presigned_urls=true by turning stored blobs and url-shaped
fields into presigned HTTPS links a browser can load. minipeek's files are on its own disk, so the link is to this
server: GET /minipeek/media/{namespace_id}?ref=<the file>, which plays the object store the way the upload PUT route
does, and serves only a file some document or object of that namespace names (Namespace.media_refs).

Each field a link replaces keeps the stored value beside it as <field>_ref, the value /ui/media?ref= takes (amux Photos
read image_url as that path before 0.3.0, when minipeek ignored the flag). A link starts with MINIPEEK_PUBLIC_URL when
it is set, so a minipeek behind a proxy hands out the address its callers reach, and with the request's own base
address otherwise.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

from . import extract

#: Fields that hold a stored file on a document, as Mixpeek presigns them.
FIELDS = frozenset(extract.MEDIA_FIELDS)


def public_base(request_base: str) -> str:
    """The base address links start with: MINIPEEK_PUBLIC_URL when set, else the address the request came to."""
    return (os.environ.get("MINIPEEK_PUBLIC_URL") or "").strip() or request_base


def media_path(namespace_id: str) -> str:
    return f"/minipeek/media/{quote(namespace_id, safe='')}"


def link(base_url: str, namespace_id: str, ref: str) -> str:
    """The URL on this server that serves ``ref`` for that namespace."""
    return f"{base_url.rstrip('/')}{media_path(namespace_id)}?ref={quote(ref, safe='')}"


def _local(value: Any) -> bool:
    """A file on this machine (what a link is made for); a URL is left as it is."""
    return isinstance(value, str) and value.startswith(("/", "file://"))


def sign(body: Any, base_url: str, namespace_id: str) -> Any:
    """``body`` with every media field that names a local file replaced by its link, and each document_blobs entry
    with a local url given a presigned_url, at any depth (an execute answer, a page of documents, one document)."""
    if isinstance(body, list):
        return [sign(x, base_url, namespace_id) for x in body]
    if not isinstance(body, dict):
        return body
    out: dict[str, Any] = {}
    for k, v in body.items():
        if k in FIELDS and _local(v):
            out[k] = link(base_url, namespace_id, v)
            out.setdefault(f"{k}_ref", v)
        elif k == "document_blobs" and isinstance(v, list):
            out[k] = [
                {**bl, "presigned_url": link(base_url, namespace_id, bl["url"])}
                if isinstance(bl, dict) and _local(bl.get("url")) else sign(bl, base_url, namespace_id)
                for bl in v
            ]
        else:
            out[k] = sign(v, base_url, namespace_id)
    return out
