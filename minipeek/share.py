"""`minipeek share`: put a local file in a Mixpeek bucket and get back a link anyone holding it can fetch for a while.

    minipeek share FILE --bucket BUCKET --namespace NS [--expires 3600] [--api https://api.mixpeek.com]

A hosted model reached through an aggregator takes a file as a link or as text inside the request, and text inside the
request has a size limit. This gives the link. Three calls to Mixpeek's upload API with MIXPEEK_API_KEY:

1. POST /v1/buckets/{bucket}/uploads               a link to put the file at (no bucket object is made of it)
2. PUT the file there, then POST .../{id}/confirm
3. GET /v1/buckets/{bucket}/uploads/{id}?return_presigned_urls=true     a link to read it, good for an hour

The link is the storage's own signed link: whoever has it can read the file until it expires, so it goes only where the
file itself may go. The same file (by content) uploaded to the same bucket is uploaded once per home: the upload id
is kept in <home>/shares.json and only a fresh link is asked for.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.mixpeek.com"


class ShareError(RuntimeError):
    pass


def _call(method: str, url: str, key: str, ns: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "X-Namespace": ns, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise ShareError(f"{method} {url.split('?')[0]} answered {e.code}: {e.read().decode()[:400]}") from None


def _put(url: str, path: Path, content_type: str) -> None:
    with open(path, "rb") as f:
        req = urllib.request.Request(url, method="PUT", data=f, headers={"Content-Type": content_type,
                                                                        "Content-Length": str(path.stat().st_size)})
        try:
            urllib.request.urlopen(req, timeout=3600).read()
        except urllib.error.HTTPError as e:
            raise ShareError(f"the storage refused the file: {e.code} {e.read().decode()[:300]}") from None


def _seen(home: str | Path | None) -> Path | None:
    return Path(home) / "shares.json" if home else None


def link(path: str | Path, bucket: str, namespace: str, *, api: str = API, key: str | None = None, expires: int = 3600,
         home: str | Path | None = None, call=_call, put=_put) -> dict:
    """{url, upload_id, bucket, bytes, sha256, uploaded} for a local file: uploaded if this home has not yet, then linked."""
    p = Path(path)
    if not p.is_file():
        raise ShareError(f"{p} is not a file")
    key = key or os.environ.get("MIXPEEK_API_KEY")
    if not key:
        raise ShareError("no key: set MIXPEEK_API_KEY")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    base = f"{api.rstrip('/')}/v1/buckets/{bucket}/uploads"
    book = _seen(home)
    known = json.loads(book.read_text()) if book and book.exists() else {}
    slot = f"{api}|{namespace}|{bucket}|{sha}"
    uid, uploaded = known.get(slot), False
    if uid:
        try:
            got = call("GET", f"{base}/{uid}?return_presigned_urls=true", key, namespace)
        except ShareError:
            uid = None  # deleted on the other side: upload it again
    if not uid:
        made = call("POST", base, key, namespace, {"filename": p.name, "content_type": ctype, "file_size_bytes": p.stat().st_size,
                                                  "presigned_url_expiration": max(int(expires), 60), "create_object_on_confirm": False,
                                                  "metadata": {"sha256": sha, "by": "minipeek share"}})
        uid = made.get("upload_id")
        if not uid or not made.get("presigned_url"):
            raise ShareError(f"the upload answer had no upload_id or link: {str(made)[:300]}")
        put(made["presigned_url"], p, ctype)
        call("POST", f"{base}/{uid}/confirm", key, namespace, {})
        got = call("GET", f"{base}/{uid}?return_presigned_urls=true", key, namespace)
        uploaded = True
        if book:
            book.parent.mkdir(parents=True, exist_ok=True)
            known[slot] = uid
            book.write_text(json.dumps(known, indent=1))
    if not got.get("presigned_url"):
        raise ShareError(f"upload {uid} gave no link to read it: status {got.get('status')}")
    return {"url": got["presigned_url"], "upload_id": uid, "bucket": bucket, "bytes": p.stat().st_size, "sha256": sha,
            "uploaded": uploaded}


def add_parser(sub) -> None:
    p = sub.add_parser("share", help="put a local file in a Mixpeek bucket and print a link that reads it for a while")
    p.add_argument("file")
    p.add_argument("--bucket", required=True)
    p.add_argument("--namespace", required=True)
    p.add_argument("--expires", type=int, default=3600, help="seconds the upload link is good for (the read link: an hour)")
    p.add_argument("--api", default=API)


def main(a) -> int:
    from . import state

    print(json.dumps(link(a.file, a.bucket, a.namespace, api=a.api, expires=a.expires, home=state.home()), indent=1))
    return 0
