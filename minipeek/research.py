"""Look for papers, models and datasets online, as the first step of finding a better extractor.

    minipeek research papers "shot boundary detection" -n 5
    minipeek research models "speaker diarization" --task automatic-speech-recognition
    minipeek research datasets "scene cuts" --json

Papers come from arXiv's public API, models and datasets from the Hugging Face Hub. Each result is a plain dict. A
dataset says whether its licence lets it score a publication (`commercial`), by the same table `minipeek dataset`
reads, so you know before importing it whether it needs --explore-only.

Standard library only; huggingface_hub is used when it is installed.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from . import __version__
from .datasets import licence_use

ARXIV = "http://export.arxiv.org/api/query"
HUB = "https://huggingface.co"
TIMEOUT = 20
_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"


class ResearchError(RuntimeError):
    pass


def _get(url: str, source: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": f"minipeek/{__version__}"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise ResearchError(f"{source} answered {e.code} for {url}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ResearchError(f"{source} could not be reached: {getattr(e, 'reason', e)}") from None


def _text(el: ET.Element | None) -> str | None:
    return " ".join(el.text.split()) if el is not None and el.text else None


def _arxiv_query(query: str) -> str:
    if ":" in query:  # already arXiv's own syntax, such as ti:"..." AND cat:cs.CV
        return query
    return " AND ".join(f"all:{w}" for w in query.split())


def papers(query: str, n: int = 10) -> list[dict]:
    """arXiv papers matching the query, most relevant first."""
    if not query.strip():
        raise ResearchError("arXiv: the query is empty")
    url = ARXIV + "?" + urllib.parse.urlencode({"search_query": _arxiv_query(query), "start": 0, "max_results": int(n),
                                                "sortBy": "relevance"})
    try:
        root = ET.fromstring(_get(url, "arXiv"))
    except ET.ParseError as e:
        raise ResearchError(f"arXiv sent something that is not Atom XML ({e})") from None
    out = []
    for e in root.findall(f"{_ATOM}entry"):
        abs_url = _text(e.find(f"{_ATOM}id")) or ""
        title = _text(e.find(f"{_ATOM}title"))
        if "/api/errors" in abs_url or title == "Error":
            raise ResearchError(f"arXiv refused the query: {_text(e.find(f'{_ATOM}summary'))}")
        links = {ln.get("title") or ln.get("rel"): ln.get("href") for ln in e.findall(f"{_ATOM}link")}
        cat = e.find(f"{_ARXIV_NS}primary_category")
        out.append({"source": "arxiv", "id": abs_url.rsplit("/abs/", 1)[-1], "title": title,
                    "url": links.get("alternate") or abs_url, "pdf": links.get("pdf"),
                    "summary": _text(e.find(f"{_ATOM}summary")),
                    "authors": [_text(a.find(f"{_ATOM}name")) for a in e.findall(f"{_ATOM}author")],
                    "published": _text(e.find(f"{_ATOM}published")), "updated": _text(e.find(f"{_ATOM}updated")),
                    "category": cat.get("term") if cat is not None else None,
                    "categories": [c.get("term") for c in e.findall(f"{_ATOM}category")],
                    "licence": None})  # the API does not state one; the abstract page does
    return out


def _tag(tags: list | None, prefix: str) -> list[str]:
    return [t.split(":", 1)[1] for t in tags or [] if isinstance(t, str) and t.startswith(prefix + ":")]


def _licence(row: dict) -> str | None:
    card = row.get("cardData") or {}
    lic = card.get("license") if isinstance(card, dict) else None
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return lic or next(iter(_tag(row.get("tags"), "license")), None)


def _when(x: Any) -> str | None:
    return x.isoformat() if hasattr(x, "isoformat") else x


def _plain(info: Any) -> dict:
    """A huggingface_hub ModelInfo or DatasetInfo as the JSON API's dict."""
    if isinstance(info, dict):
        return info
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    if card is not None and not isinstance(card, dict):
        card = card.to_dict() if hasattr(card, "to_dict") else dict(vars(card))
    return {"id": getattr(info, "id", None), "pipeline_tag": getattr(info, "pipeline_tag", None),
            "library_name": getattr(info, "library_name", None), "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None), "tags": list(getattr(info, "tags", None) or []),
            "createdAt": _when(getattr(info, "created_at", None)), "lastModified": _when(getattr(info, "last_modified", None)),
            "cardData": card or {}, "description": getattr(info, "description", None)}


def _hub(kind: str, query: str, n: int, task: str | None) -> list[dict]:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        HfApi = None
    if HfApi is not None:
        try:
            api = HfApi()
            kw: dict[str, Any] = {"search": query, "limit": int(n), "sort": "downloads"}
            if kind == "models":
                if task:
                    kw["filter"] = task
                return [_plain(m) for m in api.list_models(**kw)]
            if task:
                kw["filter"] = f"task_categories:{task}"
            return [_plain(d) for d in api.list_datasets(full=True, **kw)]
        except Exception as e:  # noqa: BLE001 - every hub failure is reported the same way
            raise ResearchError(f"Hugging Face Hub ({kind}): {type(e).__name__}: {e}") from None
    params: dict[str, Any] = {"search": query, "limit": int(n), "sort": "downloads", "direction": -1}
    if kind == "models" and task:
        params["pipeline_tag"] = task
    if kind == "datasets":
        params["full"] = "true"
        if task:
            params["filter"] = f"task_categories:{task}"
    body = _get(f"{HUB}/api/{kind}?" + urllib.parse.urlencode(params), f"Hugging Face Hub ({kind})")
    try:
        rows = json.loads(body)
    except ValueError:
        raise ResearchError(f"Hugging Face Hub ({kind}) sent something that is not JSON") from None
    if not isinstance(rows, list):
        raise ResearchError(f"Hugging Face Hub ({kind}): {rows.get('error') if isinstance(rows, dict) else rows}")
    return rows


def models(query: str, n: int = 10, task: str | None = None) -> list[dict]:
    """Hugging Face models matching the query, most downloaded first; task is a pipeline tag."""
    out = []
    for r in _hub("models", query, n, task):
        mid = r.get("id") or r.get("modelId")
        out.append({"source": "huggingface", "id": mid, "title": mid, "url": f"{HUB}/{mid}",
                    "task": r.get("pipeline_tag"), "library": r.get("library_name"),
                    "downloads": r.get("downloads"), "likes": r.get("likes"), "licence": _licence(r),
                    "created": r.get("createdAt"), "updated": r.get("lastModified")})
    return out


def datasets(query: str, n: int = 10, task: str | None = None) -> list[dict]:
    """Hugging Face datasets matching the query, most downloaded first. commercial says whether `minipeek dataset`
    takes it without --explore-only."""
    out = []
    for r in _hub("datasets", query, n, task):
        lic = _licence(r)
        desc = r.get("description")
        out.append({"source": "huggingface", "id": r.get("id"), "title": r.get("id"), "url": f"{HUB}/datasets/{r.get('id')}",
                    "description": " ".join(desc.split())[:400] if isinstance(desc, str) else None,
                    "size": next(iter(_tag(r.get("tags"), "size_categories")), None),
                    "task": _tag(r.get("tags"), "task_categories"), "licence": lic,
                    "commercial": licence_use(lic) == "publish", "downloads": r.get("downloads"),
                    "likes": r.get("likes"), "created": r.get("createdAt"), "updated": r.get("lastModified")})
    return out


SEARCH = {"papers": lambda q, n, task: papers(q, n), "models": models, "datasets": datasets}


def table(kind: str, rows: list[dict]) -> str:
    """A short human table of results."""
    if not rows:
        return f"no {kind} found"
    lines = []
    for r in rows:
        if kind == "papers":
            lines.append(f"{r['id']:<14} {(r['published'] or '')[:10]}  {r['title']}\n{'':<14} {r['url']}")
        elif kind == "models":
            lines.append(f"{r['id']:<50} {r['task'] or '-':<28} {r['downloads'] or 0:>10} dl  {r['licence'] or '-'}")
        else:
            use = "commercial" if r["commercial"] else "explore only"
            lines.append(f"{r['id']:<50} {r['size'] or '-':<14} {r['licence'] or '-':<14} {use}")
    return "\n".join(lines)
