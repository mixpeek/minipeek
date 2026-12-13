"""The http_api storage provider, as Mixpeek Cloud runs it (clients/providers/http_api/sync_provider.py,
HTTPAPIConfig): a sync's source_path is a JSON API URL, and each item of each response becomes one object.

    request       GET (or POST with request_body), the User-Agent from user_agent, the headers in
                  credentials.headers, request_timeout seconds; a cut or reset body, a 429 and a 5xx are retried
                  max_retries times, waiting 1 s, 2 s, 4 s...
    items         the array at items_path (dot notation, a numeric segment indexes a list), or one item per line
                  when response_content_type is jsonl
    identity      str(item[item_id_field]); an item without it, or not an object, is skipped, and an id a later
                  page repeats is taken once
    deltas        item_modified_field (ISO 8601 or Unix seconds) against the last run: an item not newer is skipped
    pagination    next_path read from each response, sent as cursor_param or followed as a URL; or offset_param
                  stepped by each page's item count, ending on a page shorter than page_size; limit_param carries
                  page_size; never more than max_pages pages

Each item is listed as Mixpeek's FileInfo: file_id (the id), name "<id>.json", path "/<host>/<id>.json",
mime_type application/json, its JSON body as the content, metadata {"http_api_item_sha256": <body hash>}, and
every top-level scalar or list field beside them as http_api_<field>, the id field included.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlsplit, urlunsplit

RETRY_BACKOFF_S = 1.0
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
RETRYABLE_ERRORS = (http.client.IncompleteRead, http.client.RemoteDisconnected, ConnectionError, socket.timeout,
                    TimeoutError, urllib.error.URLError)
DEFAULT_MAX_PAGES = 1000
ITEM_HASH_KEY = "http_api_item_sha256"
DEFAULT_USER_AGENT = "Mixpeek HTTP API Sync/1.0"

class HTTPError(Exception):
    """A response with a status the run can't take: what Mixpeek's raise_for_status raises."""

    def __init__(self, status: int, url: str, reason: str = ""):
        super().__init__(f"HTTP {status}{' ' + reason if reason else ''} for {_host(url)}")
        self.status = status


def config_errors(cfg: Any) -> list[str]:
    """`<field>: <reason>` for each rule of HTTPAPIConfig the config breaks; [] when it passes."""
    if not isinstance(cfg, dict):
        return ["provider_config: must be an object"]
    out: list[str] = []

    def _str(k, d=cfg, prefix=""):
        if d.get(k) is not None and not isinstance(d[k], str):
            out.append(f"{prefix}{k}: must be a string")

    def _int(k, lo, hi, d=cfg, prefix="", nullable=False):
        v = d.get(k)
        if v is None:
            if not nullable and k in d:
                out.append(f"{prefix}{k}: must be an integer")
            return
        if isinstance(v, bool) or not isinstance(v, int):
            out.append(f"{prefix}{k}: must be an integer")
        elif not lo <= v <= hi:
            out.append(f"{prefix}{k}: must be between {lo} and {hi}")

    if cfg.get("provider_type") not in (None, "http_api"):
        out.append("provider_type: must be http_api")
    cred = cfg.get("credentials")
    if cred is not None:
        if not isinstance(cred, dict):
            out.append("credentials: must be an object")
        else:
            if cred.get("type", "http_headers") != "http_headers":
                out.append("credentials.type: must be http_headers")
            h = cred.get("headers", {})
            if not isinstance(h, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in h.items()):
                out.append("credentials.headers: must map header names to string values")
    if cfg.get("http_method", "GET") not in ("GET", "POST"):
        out.append("http_method: must be GET or POST")
    if cfg.get("request_body") is not None and not isinstance(cfg["request_body"], dict):
        out.append("request_body: must be an object")
    for k in ("items_path", "item_id_field", "item_modified_field", "user_agent"):
        _str(k)
    if cfg.get("response_content_type", "json") not in ("json", "jsonl"):
        out.append("response_content_type: must be json or jsonl")
    _int("request_timeout", 5, 120)
    _int("max_retries", 0, 10)
    p = cfg.get("pagination")
    if p is not None:
        if not isinstance(p, dict):
            out.append("pagination: must be an object")
        else:
            for k in ("next_path", "cursor_param", "offset_param", "limit_param"):
                _str(k, p, "pagination.")
            _int("offset_start", 0, 2**63, p, "pagination.")
            _int("page_size", 1, 100_000, p, "pagination.", nullable=True)
            _int("max_pages", 1, 100_000, p, "pagination.")
    return out


def _host(url: str) -> str:
    try:
        return urlparse(url).hostname or url
    except Exception:  # noqa: BLE001
        return url


def _navigate(data: Any, path: str) -> Any:
    if not path:
        return data
    cur = data
    for key in path.split("."):
        if isinstance(cur, dict):
            cur = cur[key]
        elif isinstance(cur, list) and key.lstrip("-").isdigit():
            cur = cur[int(key)]
        else:
            raise TypeError(f"Cannot navigate key '{key}' in non-dict value of type {type(cur).__name__}")
    return cur


def parse_timestamp(value: Any) -> datetime | None:
    try:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        if isinstance(value, str):
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError, OSError):
        pass
    return None


def _with_params(url: str, params: dict) -> str:
    """The URL with params merged into its query, as httpx merges a request's params."""
    if not params:
        return url
    sp = urlsplit(url)
    q = dict(parse_qsl(sp.query, keep_blank_values=True))
    q.update({k: str(v) for k, v in params.items()})
    return urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(q), sp.fragment))


class Provider:
    def __init__(self, cfg: dict):
        cfg = cfg or {}
        self.headers: dict[str, str] = dict(((cfg.get("credentials") or {}).get("headers")) or {})
        self.user_agent = cfg.get("user_agent") or DEFAULT_USER_AGENT
        self.timeout = int(cfg.get("request_timeout") or 30)
        self.items_path = cfg.get("items_path") or ""
        self.id_field = cfg.get("item_id_field") or "id"
        self.modified_field = cfg.get("item_modified_field")
        self.method = (cfg.get("http_method") or "GET").upper()
        self.request_body = cfg.get("request_body")
        self.content_type = cfg.get("response_content_type") or "json"
        self.max_retries = int(cfg.get("max_retries", 3))
        self.pagination = dict(cfg.get("pagination") or {})

    # one page ------------------------------------------------------------------------------------------------
    def request(self, url: str, params: dict | None = None) -> str:
        """One page's body, retried on a cut or reset body, a 429 and a 5xx."""
        full = _with_params(url, params or {})
        headers = {"User-Agent": self.user_agent, **self.headers}
        data = None
        if self.method == "POST":
            data = json.dumps(self.request_body).encode() if self.request_body is not None else b"null"
            headers.setdefault("Content-Type", "application/json")
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(full, data=data, headers=headers, method=self.method)
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        return r.read().decode(r.headers.get_content_charset() or "utf-8", errors="replace")
                except urllib.error.HTTPError as e:
                    e.close()
                    if e.code in RETRYABLE_STATUS and attempt < self.max_retries:
                        raise _Retry(f"HTTP {e.code}") from None
                    raise HTTPError(e.code, full, str(e.reason or "")) from None
            except (*RETRYABLE_ERRORS, _Retry):
                if attempt >= self.max_retries:
                    raise
                time.sleep(RETRY_BACKOFF_S * (2 ** attempt))
        raise AssertionError("unreachable")  # pragma: no cover

    def parse(self, text: str) -> tuple[list, Any]:
        data: Any = None
        if self.content_type == "jsonl":
            items = [json.loads(ln) for ln in (x.strip() for x in text.strip().splitlines()) if ln]
        else:
            data = json.loads(text)
            try:
                items = _navigate(data, self.items_path)
            except (KeyError, TypeError, IndexError) as e:
                raise ValueError(f"Failed to extract items at path '{self.items_path}' from API response: {e}") from None
        if not isinstance(items, list):
            raise ValueError(f"Expected array at items_path '{self.items_path}', got {type(items).__name__}")
        return items, data

    # the listing ---------------------------------------------------------------------------------------------
    def pages(self, api_url: str) -> Iterator[list]:
        p = self.pagination
        next_path, cursor_param, offset_param = p.get("next_path"), p.get("cursor_param"), p.get("offset_param")
        limit_param, page_size = p.get("limit_param"), p.get("page_size")
        max_pages = int(p.get("max_pages") or DEFAULT_MAX_PAGES)
        base: dict = {limit_param: page_size} if limit_param and page_size else {}
        offset = int(p.get("offset_start") or 0)
        url, params = api_url, dict(base)
        if offset_param:
            params[offset_param] = offset
        for _ in range(max_pages):
            items, data = self.parse(self.request(url, params))
            yield items
            if next_path:
                try:
                    nxt = _navigate(data, next_path) if data is not None else None
                except (KeyError, TypeError, IndexError):
                    nxt = None
                if not nxt or not items:
                    return
                if cursor_param:
                    params = {**base, cursor_param: nxt}
                else:
                    url, params = urljoin(url, str(nxt)), {}
            elif offset_param:
                if not items or (page_size and len(items) < int(page_size)):
                    return
                offset += len(items)
                params = {**base, offset_param: offset}
            else:
                return

    def iter_objects(self, source_path: str, modified_since: datetime | None = None,
                     keep: "callable | None" = None) -> Iterator[dict]:
        """Each item as Mixpeek's FileInfo, with its JSON body under "content" (bytes).

        keep(file_id) -> True lets an item through the modified_since filter anyway (minipeek's DLQ retry: an
        item that never landed is taken whatever its modified time)."""
        api_url = (source_path or "").strip()
        host = _host(api_url)
        seen: set[str] = set()
        ms = modified_since
        if ms is not None and ms.tzinfo is None:
            ms = ms.replace(tzinfo=timezone.utc)
        for items in self.pages(api_url):
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_id = item.get(self.id_field)
                if raw_id is None:
                    continue
                fid = str(raw_id)
                if fid in seen:
                    continue
                seen.add(fid)
                modified = parse_timestamp(item.get(self.modified_field)) if self.modified_field else None
                if ms and modified and modified <= ms and not (keep and keep(fid)):
                    continue
                content = json.dumps(item, ensure_ascii=False, default=str).encode("utf-8")
                name = f"{fid}.json"
                yield {"file_id": fid, "name": name, "path": f"/{host}/{name}", "size": len(content),
                       "mime_type": "application/json", "modified_at": modified.isoformat() if modified else None,
                       "md5_hash": None, "metadata": {ITEM_HASH_KEY: hashlib.sha256(content).hexdigest()},
                       **{f"http_api_{k}": v for k, v in item.items()
                          if isinstance(v, (str, int, float, bool, list))},  # the id field too, as Mixpeek's sync does
                       "content": content}


class _Retry(Exception):
    pass


def test(cfg: dict, url: str | None) -> dict:
    """Mixpeek's StorageConnectionTestResponse. Mixpeek answers "configured" without a request, since the URL is a
    sync's source_path; minipeek does one real request for the first page when it knows a URL."""
    errs = config_errors(cfg)
    if errs:
        return {"success": False, "message": "; ".join(errs), "details": None}
    if not url:
        return {"success": True, "message": "HTTP API provider configured", "details": {}}
    pv = Provider(cfg)
    try:
        items, _ = pv.parse(pv.request(url, {pv.pagination["limit_param"]: pv.pagination["page_size"]}
                                       if pv.pagination.get("limit_param") and pv.pagination.get("page_size") else {}))
    except HTTPError as e:
        return {"success": False, "message": str(e), "details": {"url": url, "status": e.status}}
    except Exception as e:  # noqa: BLE001 - the test reports what the API said
        return {"success": False, "message": f"{type(e).__name__}: {str(e)[:300]}", "details": {"url": url}}
    with_id = sum(1 for i in items if isinstance(i, dict) and i.get(pv.id_field) is not None)
    return {"success": True, "message": "Connection successful",
            "details": {"url": url, "items": len(items), "items_with_id": with_id, "item_id_field": pv.id_field}}
