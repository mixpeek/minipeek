"""Retriever stages, with Mixpeek's stage ids and parameters. Each takes the documents so far and returns the next.

    feature_search    vector search: searches[{feature_uri, query{input_mode, value}, top_k}], final_top_k; RRF
                      across several searches
    attribute_filter  conditions (the filter grammar)
    score_threshold   min_score
    sort_attribute    field, direction
    limit             limit (or top_k)
    group_by          group_by_field, max_per_group, output_mode first|all
    traverse_edge     follow lineage (to the target collection's document of the same root) or overlap (time spans
                      of two layers of one root, min_matches, min_overlap_seconds, span_filter, target_span_filter)
    document_enrich   target_collection_id, source_field, target_field, fields_to_merge, output_field
    unwind            field, output_field
    llm_enrich        prompt, output_schema, output_field, include_media/video_field, max_candidates
    json_transform    template (needs jinja2)

A stage minipeek doesn't have raises StageError naming it; a retriever never answers with a quietly empty list.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable

import numpy as np
from pathlib import Path

from . import embed, llm, media
from .filters import get, matches
from .store import NotFound


class StageError(ValueError):
    pass


#: An input path in a template: INPUT.a.b, with list items as Jinja reads them (INPUT.f.AND[0].value or .AND.0).
_INPUT_PATH = r"INPUT\.([\w]+(?:\.[\w]+|\[\d+\])*)"
_TEMPLATE_PATH = r"(INPUT|CONTEXT)\.([\w]+(?:\.[\w]+|\[\d+\])*)"


def input_at(inputs: dict, path: str, default: Any = None) -> Any:
    """The value at an input path, reading a list item by its index as Mixpeek's template evaluator (Jinja) does;
    a missing step is `default` (Jinja's undefined renders as nothing)."""
    cur: Any = inputs
    for part in re.findall(r"[^.\[\]]+", path):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


def render(value: Any, inputs: dict, context: dict | None = None) -> Any:
    """{{INPUT.x}} templates, and {{CONTEXT.<alias>...}} when the call passes an earlier stage's output_alias documents
    (as Mixpeek's render_stage_parameters, which renders INPUT and CONTEXT in every stage's parameters). A string that is
    only a template becomes the value, keeping its type."""
    if isinstance(value, str):
        scope = {"INPUT": inputs, "CONTEXT": context or {}}
        pat = _TEMPLATE_PATH if context is not None else r"(INPUT)\." + _INPUT_PATH[len("INPUT\\."):]
        m = re.fullmatch(r"\s*\{\{\s*" + pat + r"\s*\}\}\s*", value)
        if m:
            return input_at(scope[m.group(1)], m.group(2))
        return re.sub(r"\{\{\s*" + pat + r"\s*\}\}", lambda mm: str(input_at(scope[mm.group(1)], mm.group(2), "")), value)
    if isinstance(value, dict):
        return {k: render(v, inputs, context) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, inputs, context) for v in value]
    return value


def stage_filter(tree: Any, inputs: dict, dropped: list[str]) -> dict | None:
    """A stage's pre_filters with this call's inputs filled in, or None when nothing is left to filter on. A bare
    condition and a list are read as AND. A condition whose input was not passed is dropped and its input named in
    `dropped`, as Mixpeek drops and discloses it."""
    if isinstance(tree, str):
        out = render(tree, inputs)
        if out is None:
            dropped.append(tree)
        return stage_filter(out, {}, dropped) if isinstance(out, (dict, list)) else None
    if isinstance(tree, list):
        tree = {"AND": tree}
    if not isinstance(tree, dict) or not tree:
        return None
    if "field" in tree:
        out = render(tree, inputs)
        if tree.get("value") is not None and out.get("value") is None:
            dropped.append(str(tree["value"]))
            return None
        return out
    out = {}
    for k, v in tree.items():
        if k not in ("AND", "OR", "NOT"):
            out[k] = render(v, inputs)
            continue
        kept = [x for x in (stage_filter(c, inputs, dropped) for c in (v if isinstance(v, list) else [v])) if x]
        if kept:
            out[k] = kept
    return out if set(out) - {"case_sensitive"} else None


class Ctx:
    def __init__(self, ns, retriever: dict, inputs: dict, collection_ids: list[str]):
        self.ns, self.retriever, self.inputs, self.collection_ids = ns, retriever, inputs, collection_ids
        self.first = True
        self.where: dict | None = None  # the running stage's pre_filters: what pool() leaves out
        self.warnings: list[str] = []
        self.meta: dict = {}
        self.svc = None
        # as Mixpeek's state.context: a stage with output_alias publishes its documents here, and a later stage
        # reads them as {{CONTEXT.<alias>}} (in run_if and in json_transform's template)
        self.context: dict = {}

    def pool(self) -> list[dict]:
        out = []
        # a retriever naming no collections reads every collection of the namespace (Mixpeek: a standalone namespace's
        # documents, written by documents/upsert, have no collection a caller names)
        ids = self.collection_ids or [c["collection_id"] for c in self.ns.list("collections")
                                       if (c.get("source") or {}).get("type") not in ("system", "cluster")]
        for cid in ids:
            out.extend(scope_rows(self.ns, cid))
        return [d for d in out if matches(d, self.where)] if self.where else out

    def collection_id(self, ident: str) -> str:
        return scope_id(self.ns, ident)


#: A retriever scope naming a bucket, which Mixpeek allows: it reads the bucket's objects as its documents.
BUCKET_SCOPE = "bucket:"


def scope_id(ns, ident: str) -> str:
    """A retriever scope's id: the collection's, else ``bucket:<bucket_id>`` for a bucket (as Mixpeek reads a
    bucket named in a retriever's collections), else a not-found naming both."""
    c = ns.find("collections", ident)
    if c is not None:
        return c["collection_id"]
    b = ns.find("buckets", ident)
    if b is not None:
        return BUCKET_SCOPE + b["bucket_id"]
    raise NotFound("collection or bucket", ident)


def scope_rows(ns, cid: str) -> list[dict]:
    """The documents a scope id reads: a collection's rows, or a bucket's objects with their object_id as
    document_id and the scope id as collection_id."""
    if cid.startswith(BUCKET_SCOPE):
        return [{**o, "document_id": o["object_id"], "collection_id": cid}
                for o in ns.rows("buckets", cid[len(BUCKET_SCOPE):])]
    return ns.rows("collections", cid)


def scope_name(ns, cid: str) -> str:
    """The name a manifest uses for a scope id: the collection's, or the bucket's."""
    if cid.startswith(BUCKET_SCOPE):
        return ns.get("buckets", cid[len(BUCKET_SCOPE):])["bucket_name"]
    return ns.get("collections", cid)["collection_name"]


def _content_vec(ref: str, e) -> np.ndarray:
    """A content query as Mixpeek reads one: a URL, a path or a data URI is fetched and embedded as what it is (a
    picture, or a video's frame); anything else is embedded as text."""
    if not isinstance(ref, str) or not (ref.startswith(("http://", "https://", "data:", "file://", "s3://"))
                                        or Path(ref).expanduser().exists()):
        return e.text([str(ref)], role="query")[0]
    path = media.local_path(ref)
    if media.is_picture(path):
        return e.image([path.read_bytes()])[0]
    if hasattr(e, "audio"):  # an audio feature (audio_fingerprint_extractor): the clip's first segment
        return e.audio([str(path)])[0]
    if media.video_info(str(path)).get("width"):
        return e.image([media.frame_at(str(path), 0.5)])[0]
    raise StageError(f"a content query must be a picture, a video or text: {ref[:80]!r} is neither")


def _collection_name(ns, cid) -> str | None:
    try:
        return scope_name(ns, cid) if cid else None
    except Exception:  # noqa: BLE001 - a name is only a second way to match
        return None


def _query_vec(q: dict, out: str, ctx: Ctx) -> np.ndarray | None:
    mode, value = q.get("input_mode", "text"), q.get("value")
    if mode == "document" and value in (None, "", []):
        # Mixpeek's document query names its document in document_ref ({collection_id, document_id}); value was read
        # alone, so the documented form embedded nothing and answered completed with 0 results.
        ref = q.get("document_ref")
        if not isinstance(ref, dict):
            raise StageError("a document query names its document in document_ref: {collection_id, document_id}")
        # As Mixpeek: a reference whose slots rendered empty is an empty input (the search is skipped), not an error.
        value = ref if ref.get("document_id") else None
    if mode == "content" and value in (None, "", []):
        c = q.get("content") or {}
        value = c.get("url") or (("data:;base64," + c["base64"]) if c.get("base64") else None)
    if value in (None, "", []):
        return None
    if mode == "vector":  # a raw query vector: nothing to embed
        if isinstance(value, str):
            import json as _json

            value = _json.loads(value)
        return np.asarray(value, dtype=np.float32)
    # a stored document's own vector: nothing to embed, so no embedder is needed (as mode vector)
    if mode == "document":
        ref = value if isinstance(value, dict) else {"document_id": value}
        for d in ctx.ns.all_documents():
            if d["document_id"] == ref.get("document_id"):
                col = ref.get("collection_id")
                if col and d.get("collection_id") and col not in (
                        d["collection_id"], _collection_name(ctx.ns, d["collection_id"])):
                    raise StageError(f"document {ref.get('document_id')} is not in collection {col}")
                v = (d.get("_vectors") or {}).get(out)
                if v is None:
                    raise StageError(f"document {ref.get('document_id')} has no {out} vector")
                return np.asarray(v, dtype=np.float32)
        raise StageError(f"document {ref.get('document_id')} not found for a document query")
    e = embed.embedder(out)
    if mode == "text":
        return e.text([str(value)], role="query")[0]
    if mode == "content":
        return _content_vec(value, e)
    if mode == "multi_content":  # as Mixpeek: only a feature whose index embeds several files at once takes it
        raise StageError(f"input_mode 'multi_content' needs a feature whose vector index supports multi-file queries; "
                         f"{out} does not")
    if mode in ("image", "video"):
        data = media.read_bytes(value) if mode == "image" else media.frame_at(str(media.local_path(value)), 0.5)
        return e.image([data])[0]
    if mode == "vector":
        v = np.asarray(value, dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)
    raise StageError(f"input_mode {mode!r} is not supported (text, content, image, video, vector, document)")


def feature_search(docs: list[dict], p: dict, ctx: Ctx) -> list[dict]:
    pool = ctx.pool() if ctx.first else docs
    if p.get("filters"):
        pool = [d for d in pool if matches(d, p["filters"])]
    ranked: list[list[tuple[str, float]]] = []
    by_id = {d["document_id"]: d for d in pool}
    for s in p.get("searches") or []:
        out = embed.parse_uri(s["feature_uri"])[2]
        qv = _query_vec(s.get("query") or {}, out, ctx)
        if qv is None:
            continue
        cand = [d for d in pool if (d.get("_vectors") or {}).get(out) is not None]
        if s.get("filters"):
            cand = [d for d in cand if matches(d, s["filters"])]
        if not cand:
            ranked.append([])
            continue
        m = np.asarray([d["_vectors"][out] for d in cand], dtype=np.float32)
        if m.shape[1] != qv.shape[0]:
            raise StageError(f"{s['feature_uri']}: the query vector has {qv.shape[0]} dimensions, the documents "
                             f"{m.shape[1]} (made by another embedder?)")
        sc = m @ qv
        order = np.argsort(-sc)[: int(s.get("top_k") or 100)]
        ranked.append([(cand[i]["document_id"], float(sc[i])) for i in order])
    if not ranked:
        return []
    if len(ranked) == 1:
        scored = ranked[0]
    else:  # reciprocal rank fusion, k=60, as the platform's default fusion
        agg: dict[str, float] = {}
        for lst in ranked:
            for r, (did, _s) in enumerate(lst):
                agg[did] = agg.get(did, 0.0) + 1.0 / (60 + r + 1)
        scored = sorted(agg.items(), key=lambda x: -x[1])
    out = []
    for did, sc in scored[: int(p.get("final_top_k") or p.get("top_k") or 100)]:
        d = dict(by_id[did])
        d["score"] = sc
        out.append(d)
    return out


def attribute_filter(docs, p, ctx):
    pool = ctx.pool() if ctx.first else docs
    cond = p.get("conditions") or p.get("filters")
    return [d for d in pool if matches(d, cond)]


def score_threshold(docs, p, ctx):
    return [d for d in docs if (d.get("score") or 0.0) >= float(p.get("min_score", 0.0))]


def sort_attribute(docs, p, ctx):
    f = p.get("field")  # Mixpeek's SortAttributeConfig: field and direction (no sort_field alias)
    rev = str(p.get("direction") or "desc").lower().startswith("desc")
    have = [d for d in docs if get(d, f) is not None]
    miss = [d for d in docs if get(d, f) is None]
    return sorted(have, key=lambda d: get(d, f), reverse=rev) + miss


def limit(docs, p, ctx):
    n = int(p.get("limit") or p.get("top_k") or len(docs))
    return docs[int(p.get("offset") or 0): int(p.get("offset") or 0) + n]


def group_by(docs, p, ctx):
    f = p.get("group_by_field") or p.get("field")
    k = int(p.get("max_per_group") or 1)
    groups: dict[Any, list[dict]] = {}
    for d in docs:
        groups.setdefault(json.dumps(get(d, f), default=str), []).append(d)
    if (p.get("output_mode") or "first") == "all":
        return [{"group_key": json.loads(g), "documents": v[:k], "score": v[0].get("score"), "document_id": v[0]["document_id"]}
                for g, v in groups.items()]
    return [x for v in groups.values() for x in v[:k]]


def _spans(d: dict, spec: dict | None) -> list[tuple[int, float, float, dict]]:
    if not spec:
        s, e = d.get("start_time"), d.get("end_time")
        return [(0, float(s), float(e), d)] if s is not None and e is not None else []
    items = get(d, spec["path"]) or []
    out = []
    for i, it in enumerate(items if isinstance(items, list) else []):
        if isinstance(it, dict) and it.get(spec.get("start", "start")) is not None and it.get(spec.get("end", "end")) is not None:
            out.append((i, float(it[spec.get("start", "start")]), float(it[spec.get("end", "end")]), it))
    return out


def _item_ok(it: dict, conds: list[dict] | None) -> bool:
    for c in conds or []:
        if c.get("operator") not in ("eq", "ne", "in", "nin"):
            raise StageError(f"span filters take eq, ne, in or nin, not {c.get('operator')!r}")
    return all(matches(it, c) for c in conds or [])


_LINEAGE_MAX_HOPS = 16


def _source_of(d: dict) -> str | None:
    lin = (d.get("_internal") or {}).get("lineage") or {}
    return lin.get("source_document_id") or d.get("source_document_id")


def _contributions(d: dict) -> dict[str, float] | None:
    """The hit's per-search contributions ({"search_<i>": c}), or None without any."""
    att = ((d.get("_internal") or {}).get("retrieval") or {}).get("attribution")
    if not isinstance(att, dict) or not att:
        return None
    return {k: float(v) for k, v in att.items() if isinstance(v, (int, float))}


def _lineage(docs, p, ctx, target):
    """Each hit walks up its recorded source documents to the target collection.

    Hits that reach one ancestor collapse into one result. collapse_score 'best'
    scores it by its best hit; 'sum_per_search' sums each search's best
    contribution among its hits (feature_search with include_attribution), so a
    shot found by two searches outranks one found by one, and two hits of one
    search never add. A hit with no recorded source on the way is dropped.
    Mixpeek's rule: LINEAGE-COLLAPSE-SCORE-SPEC.md in server/shared/retrievers/stages/apply/traverse_edge.
    """
    mode = p.get("collapse_score", "best")
    if mode not in ("best", "sum_per_search"):
        raise StageError(f"collapse_score takes 'best' or 'sum_per_search', not {mode!r}")
    idx = {d["document_id"]: d for d in ctx.ns.all_documents() if d.get("document_id")}
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for d in docs:
        cur, seen = d, {d.get("document_id")}
        for _ in range(_LINEAGE_MAX_HOPS):
            if cur.get("collection_id") == target:
                break
            nxt = idx.get(_source_of(cur) or "")
            if nxt is None or nxt["document_id"] in seen:
                cur = None
                break
            seen.add(nxt["document_id"])
            cur = nxt
        else:
            cur = None
        if cur is None or cur.get("collection_id") != target:
            continue
        aid = cur["document_id"]
        if aid not in groups:
            groups[aid] = []
            order.append(aid)
        groups[aid].append(d)
    out = []
    for pos, aid in enumerate(order):
        hits = groups[aid]
        best = max((h.get("score") for h in hits if h.get("score") is not None), default=None)
        score = best
        if mode == "sum_per_search":
            per: dict[str, float] = {}
            attributed = [c for c in (_contributions(h) for h in hits) if c is not None]
            for c in attributed:
                for k, v in c.items():
                    per[k] = max(per.get(k, v), v)
            if attributed:
                total = sum(per.values())
                # A member without entries cannot be split by search: keep the better of the two.
                score = total if len(attributed) == len(hits) else max(total, best or 0.0)
        r = dict(idx[aid])
        r["score"] = score
        if p.get("include_evidence"):
            r["_evidence"] = [{"relation": "lineage", "collection_id": h.get("collection_id"),
                               "document_id": h["document_id"], "score": h.get("score"),
                               **({"contributions": _contributions(h)} if mode == "sum_per_search" and _contributions(h) else {})}
                              for h in hits]
        out.append((pos, r))
    if mode == "sum_per_search":
        out.sort(key=lambda t: (-(t[1]["score"] if t[1]["score"] is not None else float("-inf")), t[0]))
    return [r for _, r in out]


def traverse_edge(docs, p, ctx):
    target = ctx.collection_id(p["target_collection_id"])
    tdocs = ctx.ns.rows("collections", target)
    follow = p.get("follow", "lineage")
    if follow == "lineage":
        return _lineage(docs, p, ctx, target)
    if p.get("collapse_score", "best") != "best":
        raise StageError(f"collapse_score applies to follow 'lineage' only; remove it for follow {follow!r}.")
    if follow != "overlap":
        raise StageError(f"traverse_edge follow {follow!r} is not supported (lineage, overlap)")
    by_root: dict[str, list[dict]] = {}
    for t in tdocs:
        by_root.setdefault(t.get("root_object_id"), []).append(t)
    need = int(p.get("min_matches") or 1)
    min_ov = float(p.get("min_overlap_seconds") or 0.0)
    out = []
    for d in docs:
        ev = []
        matched_spans: dict[int, set] = {}
        for i, a, b, it in _spans(d, p.get("spans")):
            if not _item_ok(it, p.get("span_filter")):
                continue
            for t in by_root.get(d.get("root_object_id"), []):
                for j, ta, tb, tit in _spans(t, p.get("target_spans")):
                    if not _item_ok(tit, p.get("target_span_filter")):
                        continue
                    lo, hi = max(a, ta), min(b, tb)
                    if hi - lo > min_ov or (min_ov == 0 and hi > lo):
                        matched_spans.setdefault(i, set()).add((t["document_id"], j))
                        ev.append({"relation": "overlap", "collection_id": target, "document_id": t["document_id"],
                                   "span": {"index": i if p.get("spans") else None, "start": a, "end": b},
                                   "target_span": {"index": j if p.get("target_spans") else None, "start": ta, "end": tb},
                                   "start_time": ta, "end_time": tb, "overlap_start": lo, "overlap_end": hi,
                                   "fields": {f: tit.get(f) for f in p.get("evidence_fields") or []}})
        keep = {i for i, s in matched_spans.items() if len(s) >= need}
        if keep:
            r = dict(d)
            r["_evidence"] = [e for e in ev if e["span"]["index"] in keep or not p.get("spans")] if p.get("include_evidence", True) else []
            out.append(r)
    return out


def document_enrich(docs, p, ctx):
    target = ctx.ns.rows("collections", ctx.collection_id(p["target_collection_id"]))
    sf, tf = p.get("source_field", "root_object_id"), p.get("target_field", "root_object_id")
    idx = {}
    for t in target:
        idx.setdefault(json.dumps(get(t, tf), default=str), t)
    out = []
    for d in docs:
        t = idx.get(json.dumps(get(d, sf), default=str))
        if t is None and not p.get("allow_missing", True):
            continue
        r = dict(d)
        if t is not None:
            fields = p.get("fields_to_merge")
            merged = {k: copy.deepcopy(t.get(k)) for k in fields} if fields else {k: v for k, v in t.items() if not k.startswith("_")}
            if p.get("output_field"):
                r[p["output_field"]] = merged
            else:
                for k, v in merged.items():
                    r.setdefault(k, v)
        out.append(r)
    return out


def unwind(docs, p, ctx):
    out = []
    for d in docs:
        items = get(d, p["field"]) or []
        for it in items if isinstance(items, list) else [items]:
            r = dict(d)
            r[p.get("output_field") or p["field"].split(".")[-1]] = it
            out.append(r)
    return out


def llm_enrich(docs, p, ctx):
    n = int(p.get("max_candidates") or len(docs))
    out = []
    for i, d in enumerate(docs):
        r = dict(d)
        if i < n:
            video = None
            if p.get("include_media"):
                ref = get(d, p.get("video_field") or "video_segment_url")
                video = media.local_path(ref) if ref else None
            try:
                raw, parsed = llm.generate(render(p.get("prompt", ""), ctx.inputs), video=video,
                                           text=None if video else json.dumps({k: v for k, v in d.items() if not k.startswith("_")}, default=str)[:20000],
                                           schema=p.get("output_schema"), model=p.get("model"))
                r[p.get("output_field") or "llm_output"] = parsed if parsed is not None else raw
            except llm.LLMUnavailable as e:
                raise StageError(f"llm_enrich needs a model: {e}") from None
        out.append(r)
    return out


def json_transform(docs, p, ctx):
    try:
        import jinja2
    except ImportError:
        raise StageError("json_transform needs jinja2 (pip install minipeek[templates])") from None
    t = jinja2.Environment().from_string(p["template"])
    return [json.loads(t.render(**template_vars(d, ctx))) for d in docs]


def template_vars(d: dict, ctx) -> dict:
    """What a json_transform template reads, as Mixpeek's evaluator names it: DOC, INPUT and CONTEXT (an earlier
    stage's output_alias documents), with the lowercase and plural aliases Mixpeek also takes."""
    context = getattr(ctx, "context", None) or {}
    return {"DOC": d, "INPUT": ctx.inputs, "CONTEXT": context,
            "doc": d, "input": ctx.inputs, "inputs": ctx.inputs, "context": context}


STAGES: dict[str, Callable] = {f.__name__: f for f in (feature_search, attribute_filter, score_threshold, sort_attribute,
                                                       limit, group_by, traverse_edge, document_enrich, unwind,
                                                       llm_enrich, json_transform)}


# Every other Mixpeek stage, and the full-parameter versions of the ones above.
from . import stages_all  # noqa: E402,F401
