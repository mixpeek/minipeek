"""Every Mixpeek retriever stage, by its registered stage_id and parameter names, run in this process.

stages.py holds the core ones (feature_search, attribute_filter, traverse_edge, document_enrich, ...). This module
holds the rest and upgrades the core ones to their full parameters. Model calls go to your own provider (llm.py);
rerank and classify use local models when installed; code_execution runs in a local subprocess. The few stages whose
whole job is an outside service (api_call, web_scrape, external_web_search, external_reverse_image, sql_lookup) call
that service directly from here. subscribed_listing runs a Mixpeek marketplace listing and is refused locally.

Each stage gets its parameters through catalog.resolve: Mixpeek's defaults, required parameters and enums, from
contract/stage_catalog.json, which Mixpeek generates from its parameter models and its CI checks. So a stage here
reads p["x"] or p.get("x") with no default of its own (tests/test_catalog.py holds it to that).
"""

from __future__ import annotations

from . import defaults

import base64
import copy
import difflib
import functools
import hashlib
import json
import math
import mimetypes
import os
import random
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import catalog, embed, llm
from .filters import FilterError, get, matches, values_at
from .stages import STAGES, StageError, render, template_vars

# ---- helpers ---------------------------------------------------------------------------------------------------


from .object_ops import live as _live  # soft-deleted documents leave retrieval, as on Cloud

def put(d: dict, path: str, value: Any) -> None:
    cur = d
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {}) if isinstance(cur.get(p), dict) or p not in cur else cur[p]
    cur[parts[-1]] = value


def text_of(d: dict, field: str | None) -> str:
    v = get(d, field) if field else None
    if v is None:
        for f in ("content", "text", "description", "transcription", "title", "body"):
            if isinstance(d.get(f), str):
                return d[f]
        return ""
    return v if isinstance(v, str) else json.dumps(v, default=str)


def when_ok(d: dict, when: Any) -> bool:
    if not when:
        return True
    try:
        return matches(d, when)
    except FilterError as e:
        raise StageError(f"when: {e}") from None


def vec_of(d: dict, uri: str | None) -> np.ndarray | None:
    vs = d.get("_vectors") or {}
    if uri:
        v = vs.get(embed.parse_uri(uri)[2] if uri.startswith("mixpeek://") else uri)
    else:
        v = next(iter(vs.values()), None)
    return None if v is None else np.asarray(v, dtype=np.float32)


def tokens(s: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(s))
    except Exception:
        return max(1, int(len(s.split()) * 1.3))


def model_call(prompt: str, p: dict, schema: dict | None = None, text: str | None = None, video=None, images=None):
    try:
        return llm.generate(prompt, text=text, video=video, images=images, schema=schema,
                            model=p.get("model_name") or p.get("expansion_model") or p.get("model"),
                            temperature=float(p.get("temperature") or 0.0), provider_name=p.get("provider"),
                            api_key=p.get("api_key"), max_tokens=p.get("max_tokens") or p.get("max_output_tokens"))
    except llm.LLMUnavailable as e:
        raise StageError(str(e)) from None


def doc_json(d: dict, limit: int = 4000) -> str:
    return json.dumps({k: v for k, v in d.items() if not k.startswith("_")}, default=str)[:limit]


# ---- filter ----------------------------------------------------------------------------------------------------


def attribute_filter(docs, p, ctx):
    pool = ctx.pool() if ctx.first else docs
    cond = p.get("conditions")
    if p.get("natural_language"):
        hints = p.get("field_hints") or {}
        ask = defaults.prompt("stages.attribute_filter", hints=f" ({json.dumps(hints)})" if hints else "", request=str(p["natural_language"]))
        raw, parsed = model_call(
            ask, p,
            schema={"type": "object", "properties": {"conditions": {"type": "object"}}})
        cond = (parsed or {}).get("conditions") or None
        ctx.meta["natural_language_resolved"] = cond
        if not cond and not ctx.first:
            return docs
    if cond is None and p.get("field"):
        cond = {"field": p["field"], "operator": p.get("operator", "eq"), "value": p.get("value")}
    if p.get("case_insensitive") and cond:
        cond = _lower(cond)
        pool = [(_lower_doc(d), d) for d in pool]
        out = [orig for low, orig in pool if matches(low, cond)]
    else:
        out = [d for d in pool if matches(d, cond)]
    if p.get("max_scan_documents"):
        out = out[: int(p["max_scan_documents"])]
    if p.get("projection_fields"):
        keep = set(p["projection_fields"]) | {"document_id", "collection_id", "score", "root_object_id", "_vectors", "_internal"}
        out = [{k: v for k, v in d.items() if k in keep} for d in out]
    return out


def _lower(x):
    if isinstance(x, str):
        return x.lower()
    if isinstance(x, list):
        return [_lower(v) for v in x]
    if isinstance(x, dict):
        return {k: (_lower(v) if k in ("value", "AND", "OR", "NOT") or isinstance(v, (dict, list)) else v) for k, v in x.items()}
    return x


def _lower_doc(d):
    return {k: (v.lower() if isinstance(v, str) else _lower(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()}


def feature_search(docs, p, ctx):
    """Several searches fused by rrf, dbsf, weighted or max, on documents or source objects."""
    if p.get("group_by") and len(p.get("searches") or []) > 1:  # Mixpeek refuses this combination; so does minipeek
        raise StageError("Multi-vector (hybrid) grouped search is not yet supported. Please use a single feature_filter "
                         "when using group_by, or remove the group_by configuration for multi-vector search.")
    pool_all = ctx.pool() if ctx.first else docs
    if p.get("collection_identifiers") and ctx.first:
        ids = {ctx.collection_id(c) for c in p["collection_identifiers"]}
        pool_all = [d for d in pool_all if d.get("collection_id") in ids]
    lists, weights = [], []
    spread: list[tuple[float, float]] = []  # per dense search: the mean and deviation of every candidate's score
    by_id = {d["document_id"]: d for d in pool_all}
    for s in p.get("searches") or []:
        q = s.get("query") or {}
        if s.get("lexical"):  # BM25 over the text fields, as Mixpeek's lexical search (feature_uri only scopes)
            if s.get("lexical_field") is not None and not s.get("lexical"):
                raise StageError("lexical_field names the BM25 text field of a lexical search; set lexical=true")
            if (q.get("input_mode") or "text") != "text":
                raise StageError("a lexical search needs a text query (input_mode='text')")
            text = render(str(q.get("value") or ""), ctx.inputs)
            pool = pool_all
            if s.get("collection_identifiers"):
                ids = {ctx.collection_id(c) for c in s["collection_identifiers"]}
                pool = [d for d in pool if d.get("collection_id") in ids]
            if s.get("filters"):
                pool = [d for d in pool if matches(d, s["filters"])]
            hits = _bm25(pool, text, s.get("lexical_field"))[: int(s.get("top_k") or 100)]
            lists.append(hits)
            weights.append(float(s.get("weight") or 1.0))
            continue
        if s.get("lexical_field"):
            raise StageError("lexical_field names the BM25 text field of a lexical search; set lexical=true")
        # a lexical search's feature_uri only scopes, so only a dense one parses; a bare name ("embed") is a vector
        # index written by documents/upsert, searched with a vector query (standalone MVS namespaces)
        fu = s["feature_uri"]
        out = embed.parse_uri(fu)[2] if str(fu).startswith("mixpeek://") else str(fu)
        pool = pool_all
        if s.get("collection_identifiers"):
            ids = {ctx.collection_id(c) for c in s["collection_identifiers"]}
            pool = [d for d in pool if d.get("collection_id") in ids]
        if s.get("filters"):
            pool = [d for d in pool if matches(d, s["filters"])]
        kind = _field_kind(pool, out)
        if kind in ("multi", "sparse"):  # the format's other vector kinds: exhaustive MaxSim, or a sparse dot product
            hits = _search_kind(kind, pool, out, s, q, ctx)
            lists.append(hits)
            sc_ = [h[1] for h in hits] or [0.0]
            spread.append((float(np.mean(sc_)), float(np.std(sc_)) or 1.0))
            weights.append(float(s.get("weight") or 1.0))
            continue
        from .stages import _query_vec
        from .audio import AudioError
        from .faces import FaceError

        _SITS_OUT = (StageError, AudioError, FaceError)

        try:
            qv = _query_vec(q, out, ctx)
        except _SITS_OUT as e:
            # one index that cannot read this query (a picture with no face, for a face index) sits this search out
            # where others can answer, and the result says so; alone, it is the caller's error. Only minipeek's own
            # refusals count: a model that failed to load raises something else, and that stops the search, because
            # dropping its index would change the ranking with nothing to show for it
            if len(p.get("searches") or []) == 1:
                raise
            ctx.warnings.append(f"feature_search: {s['feature_uri']} sat this query out: {e}")
            continue
        except Exception as e:
            raise StageError(f"{s['feature_uri']}: the query could not be embedded, so this search did not run: "
                             f"{type(e).__name__}: {e}") from e
        if qv is None:
            continue
        pool = pool_all
        if s.get("collection_identifiers"):
            ids = {ctx.collection_id(c) for c in s["collection_identifiers"]}
            pool = [d for d in pool if d.get("collection_id") in ids]
        if s.get("filters"):
            pool = [d for d in pool if matches(d, s["filters"])]
        cached = _matrix(ctx, out) if (ctx.first and not ctx.where and pool is pool_all and not p.get("collection_identifiers")) else None
        if cached is not None:
            cand, m = cached
        else:
            cand = [d for d in pool if (d.get("_vectors") or {}).get(out) is not None and _live(d)]
            m = np.asarray([d["_vectors"][out] for d in cand], dtype=np.float32) if cand else None
        if not cand:
            if pool:  # documents are here and none carries this feature's vector: minipeek did not embed it
                ctx.warnings.append(f"feature_search: no document in this retriever's collections carries a vector "
                                    f"for {s['feature_uri']}; minipeek did not embed that feature, so this search "
                                    f"returned nothing")
            lists.append([])
            spread.append((0.0, 1.0))
            weights.append(float(s.get("weight") or 1.0))
            continue
        if m.shape[1] != qv.shape[0]:
            raise StageError(f"{s['feature_uri']}: query has {qv.shape[0]} dimensions, documents {m.shape[1]}")
        sc = m @ qv
        spread.append(_scope_spread(ctx, out, qv, p, s) or (float(sc.mean()), float(sc.std()) or 1.0))
        order = np.argsort(-sc)[: int(s.get("top_k") or 100)]
        hits = [(cand[i]["document_id"], float(sc[i])) for i in order if s.get("min_score") is None or sc[i] >= float(s["min_score"])]
        lists.append(hits)
        weights.append(float(s.get("weight") or 1.0))
    if not lists:
        return []
    # fuse_on source_object, as Mixpeek fuses it: each search counts an object once, at its best hit, and the fusion
    # then adds up per object; the result is the first search's document for it. Fusing per document first and keeping
    # each object's best afterwards gave max(a, b) when two searches hit different documents of one object (an image
    # collection and a text collection over the same bucket).
    rep: dict[str, str] = {}
    if (p.get("fuse_on") or "document") == "source_object":
        keyed = []
        for lst in lists:
            seen: set[str] = set()
            kl = []
            for did, s_ in sorted(lst, key=lambda x: -x[1]):
                k = by_id[did].get("source_object_id") or did
                if k in seen:
                    continue
                seen.add(k)
                kl.append((k, s_))
                rep.setdefault(k, did)
            keyed.append(kl)
        lists = keyed
    fusion = p.get("fusion") or "rrf"
    if fusion in ("max", "weighted"):
        # as Mixpeek refuses it: max and weighted compare raw scores, which mean nothing across embedding models
        from .embed import parse_uri

        spaces = set()
        for s in p.get("searches") or []:
            if s.get("lexical") or not s.get("feature_uri") or "{{" in str(s["feature_uri"]):
                continue
            try:
                spaces.add(parse_uri(s["feature_uri"])[2])  # the short form names its extractor's default model
            except ValueError:
                continue
        if len(spaces) > 1:
            raise StageError(f"fusion '{fusion}' compares raw scores, and these searches are in different embedding spaces "
                             f"({', '.join(sorted(spaces))}). Use fusion rrf, dbsf or learned, or search one model.")
    agg: dict[str, float] = {}
    attribution: dict[str, dict] = {}
    if fusion == "zscore":
        # each search's scores are standardised over everything that search could have returned, so a hit is placed by
        # how far it stands out in its own index, and a document takes its best such standing. A search whose scores
        # barely differ for this query (an index that cannot tell its pieces apart on it) then puts nothing on top.
        # Mixpeek does not have this fusion yet (catalog.LOCAL_VALUES); it has no meaning for a lexical search.
        if len(spread) != len(lists):
            raise StageError("fusion 'zscore' standardises vector scores; these searches include one that is not a vector search")
        for li, (lst, w) in enumerate(zip(lists, weights)):
            mean, dev = spread[li]
            for did, sc_ in lst:
                c = w * (sc_ - mean) / dev
                if c > agg.get(did, -1e9):
                    agg[did] = c
                    attribution[did] = {f"search_{li}": round(c, 6)}
    elif len(lists) == 1:
        agg = dict(lists[0])
    else:
        for li, (lst, w) in enumerate(zip(lists, weights)):
            vals = [s for _, s in lst]
            for r, (did, s) in enumerate(lst):
                if fusion == "rrf":
                    c = w / (60 + r)  # Mixpeek ranks from 0: its top result scores 1/60 (measured on the standalone image)
                elif fusion == "dbsf":
                    # as Mixpeek fuses: each list min-max scaled to [0, 1] (all equal scales to 1), weighted, summed.
                    # Measured on its standalone image: the same top 10 in the same order on 19 of 19 searches (the
                    # 3-sigma form this replaced matched 0 of 19)
                    lo, hi = min(vals), max(vals)
                    c = w * ((s - lo) / (hi - lo) if hi > lo else 1.0)
                elif fusion == "weighted":
                    c = w * s
                elif fusion == "max":
                    agg[did] = max(agg.get(did, -1e9), s)
                    continue
                else:
                    raise StageError(f"fusion {fusion!r} is not available locally (rrf, dbsf, weighted, max, zscore)")
                agg[did] = agg.get(did, 0.0) + c
                attribution.setdefault(did, {})[f"search_{li}"] = round(c, 6)
    if rep:
        agg = {rep[k]: v for k, v in agg.items()}
        attribution = {rep[k]: v for k, v in attribution.items()}
    ranked = sorted(agg.items(), key=lambda x: -x[1])[: int(p.get("final_top_k") or 25)]
    # one search: each result names the feature it was found by, as Mixpeek's results carry feature_uri
    dense = [x.get("feature_uri") for x in p.get("searches") or [] if not x.get("lexical")]
    one_uri = dense[0] if len(lists) == 1 and len(p.get("searches") or []) == 1 and dense else None
    out = []
    for did, s in ranked:
        d = dict(by_id[did])
        d["score"] = s
        if one_uri and isinstance(one_uri, str) and "{{" not in one_uri:
            d["feature_uri"] = one_uri
        if p.get("include_attribution") and did in attribution:
            d["_internal"] = {**(d.get("_internal") or {}), "retrieval": {"attribution": attribution[did]}}
        if p.get("select_fields"):
            keep = set(p["select_fields"]) | {"document_id", "collection_id", "score", "root_object_id", "_vectors", "_internal"}
            d = {k: v for k, v in d.items() if k in keep}
        out.append(d)
    if p.get("group_by"):
        g = p["group_by"] if isinstance(p["group_by"], dict) else {"field": p["group_by"]}
        out = group_by(out, {"group_by_field": g.get("field"), "max_per_group": g.get("limit") or g.get("max_per_group") or 1,
                             "output_mode": "flatten"}, ctx)
    if p.get("facets"):
        ctx.meta["facets"] = {f if isinstance(f, str) else f.get("field"): _facet(out, f if isinstance(f, str) else f.get("field")) for f in p["facets"]}
    return out


_MATS: dict[tuple, tuple[list, np.ndarray]] = {}
_BM25: dict[tuple, Any] = {}
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
SKIP_TEXT = {"document_id", "collection_id", "root_object_id", "source_object_id", "source_document_id", "object_id",
             "bucket_id", "image_url", "video_url", "url"}


def _doc_text(d: dict, field: str | None) -> str:
    """The text a lexical search reads: one field, or every top-level text value (Mixpeek's indexed text payload
    fields), never ids or URLs."""
    if field:
        v = get(d, field)
        return v if isinstance(v, str) else ""
    return " ".join(v for k, v in d.items() if isinstance(v, str) and not k.startswith("_") and k not in SKIP_TEXT
                    and not v.startswith(("http://", "https://", "/")))


def _bm25(pool: list[dict], query: str, field: str | None, k1: float = 1.2, b: float = 0.75) -> list[tuple[str, float]]:
    """Okapi BM25 with tantivy's defaults (k1 1.2, b 0.75; lowercased alphanumeric tokens), the index cached per
    document set. Documents with no query term are left out, as a lexical search returns only matches."""
    from collections import Counter

    key = (id(pool[0]) if pool else 0, len(pool), field, tuple(d.get("document_id") for d in pool[:3]))
    idx = _BM25.get(key)
    if idx is None:
        tfs, lens, df = [], [], Counter()
        for d in pool:
            toks = _TOKEN.findall(_doc_text(d, field).lower())
            c = Counter(toks)
            tfs.append(c)
            lens.append(len(toks))
            df.update(c.keys())
        avg = (sum(lens) / len(lens)) if lens else 1.0
        idx = (tfs, lens, df, avg)
        if len(_BM25) > 64:
            _BM25.clear()
        _BM25[key] = idx
    tfs, lens, df, avg = idx
    n = len(pool)
    terms = set(_TOKEN.findall(query.lower()))
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms if df.get(t)}
    out = []
    for d, tf, ln in zip(pool, tfs, lens):
        sc = 0.0
        for t, w in idf.items():
            f = tf.get(t)
            if f:
                sc += w * f * (k1 + 1) / (f + k1 * (1 - b + b * ln / (avg or 1.0)))
        if sc > 0:
            out.append((d["document_id"], sc))
    out.sort(key=lambda x: -x[1])
    return out


def _scope_spread(ctx, out: str, qv, p: dict, s: dict) -> tuple[float, float] | None:
    """A search's spread (the mean and deviation zscore standardises by) over its collection scope: the retriever's
    collections, narrowed by the stage's and the search's collection_identifiers, and nothing else. Filters and earlier
    stages narrow which documents are scored, never the spread, so a filtered search keeps the unfiltered one's."""
    if (p.get("fusion") or "rrf") != "zscore":
        return None
    cand, m = _matrix(ctx, out)
    if m is None or m.shape[1] != qv.shape[0]:
        return None
    keep = np.ones(len(cand), dtype=bool)
    for idents in (p.get("collection_identifiers"), s.get("collection_identifiers")):
        if idents:
            ids = {ctx.collection_id(c) for c in idents}
            keep &= np.asarray([d.get("collection_id") in ids for d in cand], dtype=bool)
    if not keep.any():
        return None
    sc = m[keep] @ qv
    return float(sc.mean()), float(sc.std()) or 1.0


def _field_kind(pool, out: str) -> str | None:
    """The format's vector kind (dense, sparse, multi) a field holds in these documents, from the first that has it."""
    from .mvs_provider import kind_of

    for d in pool:
        v = (d.get("_vectors") or {}).get(out)
        if v is not None:
            return kind_of(v)
    return None


def _query_kind(kind: str, out: str, s: dict, q: dict, ctx):
    """The query side of a multi or sparse search: the vectors the request carries (input_mode vector, or the search's
    query_vectors / query_sparse). Text is embedded only for a multi field whose model minipeek has a query encoder
    for; otherwise the search says what it needs."""
    given = s.get("query_vectors") if kind == "multi" else s.get("query_sparse")
    if given is None and (q.get("input_mode") == "vector" or isinstance(q.get("value"), (list, dict))):
        v = q.get("value")
        given = ctx.inputs.get(v[2:-2].strip().removeprefix("INPUT.")) if isinstance(v, str) and v.startswith("{{") else v
    if kind == "sparse":
        if not (isinstance(given, dict) and "indices" in given and "values" in given):
            raise StageError(f"{out} holds sparse vectors: the query is a sparse vector {{indices, values}} "
                             "(input_mode vector, or query_sparse)")
        return dict(zip((int(i) for i in given["indices"]), (float(x) for x in given["values"])))
    if given is not None:
        Q = np.asarray(given, dtype=np.float32)
        if Q.ndim != 2:
            raise StageError(f"{out} holds multi-vectors: the query is a list of token vectors")
        return Q
    enc = getattr(embed, "late_interaction_query", None)
    if enc is not None:
        got = enc(out, render(str(q.get("value") or ""), ctx.inputs))
        if got is not None:
            return np.asarray(got, dtype=np.float32)
    raise StageError(f"{out} holds multi-vectors and minipeek has no query encoder for it: send the query's token "
                     "vectors (input_mode vector with a list of vectors, or query_vectors)")


def _search_kind(kind: str, pool, out: str, s: dict, q: dict, ctx) -> list[tuple[str, float]]:
    """Exhaustive MaxSim (each query token's best cosine over a document's tokens, summed; MVS's multi_vector scoring)
    or a sparse dot product over shared indices, over every document holding the field."""
    Q = _query_kind(kind, out, s, q, ctx)
    hits = []
    from . import fmt

    for d in pool:
        v = (d.get("_vectors") or {}).get(out)
        if v is None or not _live(d):
            continue
        if kind == "multi":
            D = np.asarray(v, dtype=np.float32)
            if D.ndim != 2 or not len(D) or D.shape[1] != Q.shape[1]:
                continue
            sc = fmt.maxsim(Q, D)
        else:
            # a document sharing no index scores 0 and is still a result, as the format's search_sparse answers
            sc = float(sum(Q[int(i)] * float(x) for i, x in zip(v["indices"], v["values"]) if int(i) in Q))
        if s.get("min_score") is None or sc >= float(s["min_score"]):
            hits.append((d["document_id"], sc))
    hits.sort(key=lambda h: -h[1])
    return hits[: int(s.get("top_k") or 100)]


def _matrix(ctx, out: str):
    """The (documents, vectors) of the retriever's collections for one vector name, kept until a collection's rows
    change: a search is then one matrix product, with nothing rebuilt per query."""
    parts = []
    for cid in ctx.collection_ids:
        rows = ctx.ns.rows("collections", cid)
        # the namespace's commit number, read after rows() folded in every commit: any write moves it. The list's own
        # id() did not do: after a write the rows are a new list of the same length, and Python can give that list the
        # old one's address, so a soft-deleted document stayed in the matrix
        key = (str(ctx.ns.dir), cid, out, getattr(ctx.ns, "_head", id(rows)), len(rows))
        if key not in _MATS:
            for k in [k for k in _MATS if k[:3] == key[:3]]:
                del _MATS[k]
            cand = [d for d in rows if (d.get("_vectors") or {}).get(out) is not None and _live(d)
                    and not isinstance(d["_vectors"][out], dict) and np.ndim(d["_vectors"][out]) == 1]
            _MATS[key] = (cand, np.asarray([d["_vectors"][out] for d in cand], dtype=np.float32) if cand else np.zeros((0, 1), np.float32))
        parts.append(_MATS[key])
    cand = [d for c, _ in parts for d in c]
    mats = [m for c, m in parts if len(c)]
    return (cand, np.vstack(mats) if mats else None) if cand else ([], None)


def _facet(docs, field):
    counts: dict[str, int] = {}
    for d in docs:
        for v in values_at(d, field):
            counts[str(v)] = counts.get(str(v), 0) + 1
    return [{"value": k, "count": n} for k, n in sorted(counts.items(), key=lambda x: -x[1])]


def _llm_filter_batch(docs, p, ctx):
    """One call over every candidate (batch: true): criteria is the system prompt, user_template lists the candidates
    ({{CANDIDATES}}, each from candidate_template with DOC) beside the input, and the model answers {"ids": [...]};
    the candidates whose id_field it names are kept, in their order. Jinja templates (sandboxed), so a template can
    cut the input ({{ INPUT.query[:600] }}), as a customer's verifier did (12-10)."""
    import re as _re

    from jinja2.sandbox import SandboxedEnvironment

    from .llm import mlx_chat

    if (p.get("provider") or "") != "mlx":
        raise StageError("llm_filter batch mode runs a local model: provider mlx with model_name")
    env = SandboxedEnvironment()
    idf = p.get("id_field") or "document_id"
    line = env.from_string(p.get("candidate_template") or "- {{ DOC.document_id }}: {{ DOC.text }}")
    lines = "\n".join(line.render(DOC=d) for d in docs)
    user = env.from_string(p.get("user_template") or "Query: {{ INPUT.query }}\n\nCandidates:\n{{ CANDIDATES }}").render(
        INPUT=ctx.inputs, CANDIDATES=lines)
    system = render(p.get("criteria") or "", ctx.inputs)
    ans = mlx_chat(p.get("model_name") or "", system, user, max_tokens=int(p.get("max_tokens") or 60),
                   temperature=float(p.get("temperature") or 0.0))
    m = _re.search(r"\{.*\}", ans, _re.S)
    try:
        ids = [str(i) for i in json.loads(m.group(0)).get("ids", [])] if m else []
    except (ValueError, AttributeError):
        ids = []
    keep = set(ids)
    if p.get("include_reasoning"):
        ctx.meta["reasoning"] = {"answer": ans, "ids": ids}
    return [d for d in docs if str(get(d, idf)) in keep]


def llm_filter(docs, p, ctx):
    cap = int(p.get("max_candidates") or 10)
    if len(docs) > cap:
        raise StageError(f"llm_filter got {len(docs)} candidates, over max_candidates {cap}; cut the list first")
    if p.get("batch"):
        return _llm_filter_batch(docs, p, ctx)
    out, reasons = [], []
    for d in docs:
        video = None
        if p.get("include_media"):
            from . import media

            ref = d.get("video_segment_url") or d.get("source_video_url")
            video = media.local_path(ref) if ref else None
        ask = defaults.prompt("stages.llm_filter", criteria=render(p.get("criteria") or "", ctx.inputs))
        raw, parsed = model_call(ask, p,
                                 schema={"type": "object", "properties": {"keep": {"type": "boolean"}, "reason": {"type": "string"},
                                                                          "probability": {"type": "number"}}, "required": ["keep"]},
                                 text=doc_json(d), video=video)
        keep = bool((parsed or {}).get("keep"))
        reasons.append({"document_id": d["document_id"], "keep": keep, "reason": (parsed or {}).get("reason")})
        if keep:
            r = dict(d)
            if (parsed or {}).get("probability") is not None:
                put(r, "scores.llm_filter", parsed["probability"])
            out.append(r)
    if p.get("include_reasoning"):
        ctx.meta["reasoning"] = reasons
    return out


def query_expand(docs, p, ctx):
    if "parameters" in p and isinstance(p["parameters"], dict):  # the published wrapper form: {stage_id, parameters}
        p = {**p["parameters"]}
    fs = copy.deepcopy(p.get("feature_search_config") or {})
    fs = fs.get("parameters", fs)
    q0 = render((fs.get("searches") or [{}])[0].get("query", {}).get("value"), ctx.inputs)
    n = int(p.get("num_expansions") or 3)
    queries = [q0] if p.get("include_original", True) else []
    try:
        ask = ((p.get("expansion_prompt") or defaults.get("prompts.stages.query_expand")).replace("{n}", str(n)).replace("{query}", str(q0))
               + defaults.get("prompts.stages.query_expand_answer"))
        raw, parsed = model_call(ask, p, schema={"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}}})
        queries += [q for q in (parsed or {}).get("queries", [])[:n] if q]
    except StageError as e:
        ctx.warnings.append(f"query_expand: ran the original query only ({e})")
    lists = []
    for q in queries:
        sub = copy.deepcopy(fs)
        for s in sub.get("searches") or []:
            s["query"] = {**(s.get("query") or {}), "value": q}
        first = ctx.first
        lists.append(feature_search(docs, sub, ctx))
        ctx.first = first
    agg, by = {}, {}
    k = int(p.get("rrf_k") or 60)
    for lst in lists:
        for r, d in enumerate(lst):
            by.setdefault(d["document_id"], d)
            agg[d["document_id"]] = agg.get(d["document_id"], 0.0) + (1.0 / (k + r + 1) if (p.get("fusion_strategy") or "rrf") == "rrf" else d.get("score") or 0.0)
    ctx.meta["expanded_queries"] = queries
    return [{**by[i], "score": s} for i, s in sorted(agg.items(), key=lambda x: -x[1])]


def agent_search(docs, p, ctx):
    """iterative_refinement: the model proposes queries, each runs the configured sub-stages, results are fused;
    the model sees what came back and stops or refines, up to max_iterations."""
    subs = p.get("stages") or [{"stage_id": "feature_search", "parameters": {}}]
    query = ctx.inputs.get("query")
    seen: dict[str, dict] = {}
    history = []
    for it in range(int(p.get("max_iterations") or 5)):
        ask = defaults.prompt("stages.agentic_search", system=p.get("system_prompt") or defaults.get("prompts.stages.agentic_search_system"),
                              query=query, history=json.dumps(history)[:6000])
        raw, parsed = model_call(ask, p,
                                 schema={"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}, "finish": {"type": "boolean"}}})
        qs = (parsed or {}).get("queries") or ([query] if it == 0 else [])
        for q in qs:
            cur, first = [], ctx.first
            ctx.first = True
            for s in subs:
                params = render(copy.deepcopy(s.get("parameters") or {}), {**ctx.inputs, "query": q})
                cur = ALL[s["stage_id"]](cur, params, ctx)
                ctx.first = False
            ctx.first = first
            history.append({"query": q, "top": [doc_json(d, 300) for d in cur[:3]]})
            for d in cur:
                if d["document_id"] not in seen or (d.get("score") or 0) > (seen[d["document_id"]].get("score") or 0):
                    seen[d["document_id"]] = d
        if (parsed or {}).get("finish"):
            break
    out = sorted(seen.values(), key=lambda d: -(d.get("score") or 0))
    return [d for d in out if (d.get("score") or 0) >= float(p.get("min_confidence") or 0.0)]


# ---- sort ------------------------------------------------------------------------------------------------------


def sort_attribute(docs, p, ctx):
    if p.get("score_boosts"):
        out = []
        for i, d in enumerate(docs):
            s = float(d.get("score") or 0.0)
            for b in p["score_boosts"]:
                v = get(d, b.get("field")) if b.get("field") else None
                w = float(b.get("weight", 1.0))
                fn = b.get("function", "linear")
                if fn == "match":
                    s += w if b.get("condition") and matches(d, b["condition"]) else 0.0
                elif fn == "linear" and isinstance(v, (int, float)):
                    s += w * v
                elif fn == "log1p" and isinstance(v, (int, float)):
                    s += w * math.log1p(max(v, 0))
                elif fn == "recency" and v is not None:
                    age = (time.time() - _ts(v)) / 86400
                    s += w * 0.5 ** (age / float(b.get("half_life_days") or 30))
            out.append((s, i, {**d, "score": s}))
        return [d for _, _, d in sorted(out, key=lambda x: (-x[0], x[1]))]
    f = p.get("field") or "metadata.created_at"  # Mixpeek's SortAttributeConfig: field and direction, no aliases
    rev = str(p.get("direction") or "desc").startswith("desc")
    ci = p.get("case_insensitive")
    key = lambda d: (get(d, f).lower() if ci and isinstance(get(d, f), str) else get(d, f))  # noqa: E731
    have = [d for d in docs if get(d, f) is not None]
    miss = [d for d in docs if get(d, f) is None]
    have = sorted(have, key=key, reverse=rev)
    return have + miss if p.get("nulls_last", True) else miss + have


def _ts(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return time.time()


def sort_relevance(docs, p, ctx):
    f = render(p.get("score_field") or "score", ctx.inputs)
    rev = (p.get("direction") or "desc") == "desc"
    have = [d for d in docs if get(d, f) is not None]
    miss = [d for d in docs if get(d, f) is None]
    if (p.get("missing_score") or "bottom") == "preserve":
        order = sorted(have, key=lambda d: get(d, f), reverse=rev)
        it = iter(order)
        return [next(it) if get(d, f) is not None else d for d in docs]
    have = sorted(have, key=lambda d: get(d, f), reverse=rev)
    return miss + have if p.get("missing_score") == "top" else have + miss


def score_normalize(docs, p, ctx):
    f = p.get("score_field") or "score"
    vals = [float(get(d, f) or 0.0) for d in docs]
    if not vals:
        return docs
    m = p.get("method") or "min_max"
    if m == "min_max":
        lo, hi = min(vals), max(vals)
        a, b = float(p.get("min_value") if p.get("min_value") is not None else 0.0), float(p.get("max_value") if p.get("max_value") is not None else 1.0)
        new = [a + (b - a) * ((v - lo) / (hi - lo) if hi > lo else 1.0) for v in vals]
    elif m == "z_score":
        mu, sd = statistics.fmean(vals), statistics.pstdev(vals)
        new = [(v - mu) / sd if sd else 0.0 for v in vals]
    elif m == "softmax":
        mx = max(vals)
        e = [math.exp(v - mx) for v in vals]
        new = [x / sum(e) for x in e]
    elif m == "l2":
        n = math.sqrt(sum(v * v for v in vals)) or 1.0
        new = [v / n for v in vals]
    else:
        raise StageError(f"method {m!r}: use min_max, z_score, softmax or l2")
    out = []
    for d, v in zip(docs, new):
        r = copy.deepcopy(d)
        put(r, p.get("output_field") or f, v)
        out.append(r)
    return out


def mmr(docs, p, ctx):
    lam, k = float(p.get("lambda_", 0.7)), int(p.get("top_k") or 25)
    rel = [float(get(d, p.get("score_field") or "score") or 0.0) for d in docs]
    if p.get("diversity_fields"):
        w = p.get("diversity_field_weights") or {}

        def sim(a, b):
            fs = p["diversity_fields"]
            tot = sum(float(w.get(f, 1.0)) for f in fs) or 1.0
            return sum(float(w.get(f, 1.0)) for f in fs if get(a, f) == get(b, f)) / tot
    else:
        uri = p.get("diversity_feature_uri")
        V = [vec_of(d, uri) for d in docs]
        if any(v is None for v in V):
            raise StageError("mmr: no vectors on the documents for diversity (set diversity_feature_uri or diversity_fields)")
        metric = p.get("similarity_metric") or "cosine"

        def sim(a, b):
            va, vb = V[docs.index(a)], V[docs.index(b)]
            if metric == "euclidean":
                return -float(np.linalg.norm(va - vb))
            if metric == "dot":
                return float(va @ vb)
            return float(va @ vb / ((np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0))
    picked, left = [], list(range(len(docs)))
    while left and len(picked) < k:
        best = max(left, key=lambda i: lam * rel[i] - (1 - lam) * max((sim(docs[i], docs[j]) for j in picked), default=0.0))
        picked.append(best)
        left.remove(best)
    out = []
    for rank, i in enumerate(picked):
        r = copy.deepcopy(docs[i])
        put(r, p.get("mmr_score_field") or "scores.mmr", lam * rel[i])
        r["mmr_rank"] = rank
        out.append(r)
    return out


RERANK = defaults.get("rerank")  # the cross-encoder the rerank stage runs when a stage names none
_CE: dict[str, Any] = {}


def rerank(docs, p, ctx):
    q = render(p.get("query") or "{{INPUT.query}}", ctx.inputs)
    cap = int(p.get("max_candidates") or 10)
    head, tail = docs[:cap], docs[cap:]
    # as Mixpeek reads them: the field as named, `text` for a document without the default `content`; a candidate with
    # neither leaves the output, and a window where none has it is refused
    field = p.get("document_field") or "content"

    def own(d):
        v = get(d, field)
        if v is None and field == "content":
            v = d.get("text")
        return "" if v is None else (v if isinstance(v, str) else json.dumps(v, default=str))

    kept = [d for d in head if own(d)]
    if head and not kept:
        raise ValueError(f"Rerank found {len(head)} candidate(s) but none carry the field '{field}' to rerank on")
    if len(kept) < len(head):
        ctx.warnings.append(f"rerank: {len(head) - len(kept)} candidate(s) with no '{field}' left the results")
    head = kept
    texts = [own(d)[: int(p.get("max_document_chars") or 2000)] for d in head]
    name = p.get("inference_name") or RERANK["inference_name"]
    name = RERANK["repo"] if name == RERANK["inference_name"] else name.replace("__", "/")
    scores = None
    iname = p.get("model") or p.get("inference_name") or RERANK["inference_name"]
    from . import models_registry  # F1: `model` names an uploaded score model (id or name:version); inference_name aliases

    up = models_registry.resolve(ctx.ns, iname)
    if up is not None:
        if up["model_id"] not in embed.HF_RERANKERS:
            models_registry._register(up)
        iname = up["model_id"]
    if iname in embed.HF_RERANKERS and embed.mode() != "hash":  # a manifest-declared cross-encoder (task: score)
        scores = embed.hf_reranker(iname).score(q, texts, int(p.get("batch_size") or 32), p.get("relevance_criteria"))
    elif p.get("decision_model") or p.get("relevance_criteria"):
        scores = []
        for t in texts:
            ask = defaults.prompt("stages.rerank", query=q, criteria=p.get("relevance_criteria") or "")
            _, parsed = model_call(ask, {**p, "model_name": p.get("decision_model")}, schema={"type": "object", "properties": {"score": {"type": "number"}}}, text=t)
            scores.append(float((parsed or {}).get("score") or 0.0))
    else:
        if embed.mode() == "hash":  # the dependency-free mode, asked for: word overlap, and the result says so
            qt = set(re.findall(r"\w+", q.lower()))
            scores = [len(qt & set(re.findall(r"\w+", t.lower()))) / (len(qt) or 1) for t in texts]
            ctx.warnings.append("rerank: MINIPEEK_EMBEDDINGS=hash, so ranked by word overlap")
        elif iname in embed.RERANKERS and embed._onnx_ok() and embed.mode() in ("auto", "onnx"):
            scores = embed.reranker(iname).score(q, texts, int(p.get("batch_size") or 32))
        else:  # a cross-encoder that will not load raises: the stage never ranks by something else it was not given
            from sentence_transformers import CrossEncoder

            if name not in _CE:
                _CE[name] = CrossEncoder(name if "/" in name else RERANK["repo"])
            scores = [float(x) for x in _CE[name].predict([(q, t) for t in texts], batch_size=int(p.get("batch_size") or 32))]
    sf = p.get("score_field") or "scores.rerank"
    scored = []
    for d, s in zip(head, scores):
        r = copy.deepcopy(d)
        put(r, sf, s)
        scored.append(r)
    scored.sort(key=lambda d: -get(d, sf))
    if p.get("top_k"):
        scored = scored[: int(p["top_k"])]
    return scored + tail


def maxsim_rerank(docs, p, ctx):
    """Late interaction: each candidate's token vectors (a list of float lists under the feature) against the
    query's; a candidate with one vector is scored by that one."""
    out_name = embed.parse_uri(p["feature_uri"])[2]
    if p.get("query_vectors"):
        Q = np.asarray(p["query_vectors"], dtype=np.float32)
    else:
        q = render(p.get("query") or "{{INPUT.query}}", ctx.inputs)
        Q = np.asarray([embed.embedder(out_name).text([w], role="query")[0] for w in str(q).split()] or
                       [embed.embedder(out_name).text([str(q)], role="query")[0]], dtype=np.float32)
    n = int(p.get("top_n") or len(docs))
    head, tail, scored, missing = docs[:n], docs[n:], [], []
    for d in head:
        v = (d.get("_vectors") or {}).get(out_name)
        if v is None and (p.get("match_on") or "document_id") == "root_object_id":
            root = next((x for x in ctx.ns.all_documents() if x.get("root_object_id") == d.get("root_object_id") and (x.get("_vectors") or {}).get(out_name)), None)
            v = (root or {}).get("_vectors", {}).get(out_name)
        if v is None:
            missing.append(d)
            continue
        D = np.asarray(v, dtype=np.float32)
        D = D if D.ndim == 2 else D[None, :]
        if D.shape[1] != Q.shape[1]:
            missing.append(d)
            continue
        from . import fmt

        scored.append({**d, "score": fmt.maxsim(Q, D)})  # cosine MaxSim, the format's (and the shard's) score
    scored.sort(key=lambda d: -d["score"])
    return scored + ([] if p.get("missing") == "drop" else missing) + tail


# ---- reduce ----------------------------------------------------------------------------------------------------


def group_by(docs, p, ctx):
    f = p.get("group_by_field") or p.get("field") or "source_object_id"
    k = int(p.get("max_per_group") or 10)
    ung = set(map(str, p.get("ungrouped_values") or []))
    groups: dict[str, list] = {}
    order = []
    for i, d in enumerate(docs):
        v = get(d, f)
        key = f"__single_{i}" if v is None or str(v) in ung else json.dumps(v, default=str)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(d)
    if p.get("group_order"):
        go = p["group_order"] if isinstance(p["group_order"], dict) else {"by": p["group_order"]}
        by, rev = go.get("by") or go.get("field") or "score", (go.get("direction") or "desc") == "desc"
        order.sort(key=lambda g: max((get(x, by) or 0) for x in groups[g]) if by == "score" else (get(groups[g][0], by) or 0), reverse=rev)
    caps = p.get("position_caps") or {}
    mode = p.get("output_mode") or "all"
    if mode == "first":
        return [groups[g][0] for g in order]
    out = []
    for g in order:
        out.extend(groups[g][: int(caps.get(str(len(out)), k)) if isinstance(caps, dict) else k])
    return out


def limit(docs, p, ctx):
    off = int(p.get("offset") or 0)
    return docs[off: off + int(p.get("limit") if p.get("limit") is not None else 10)]


def score_threshold(docs, p, ctx):
    f, m, cmp = p.get("score_field") or "score", float(p["min_score"]), p.get("comparison") or "gte"
    out = []
    for d in docs:
        v = get(d, f)
        if v is None:
            if (p.get("missing_score") or "drop") == "keep":
                out.append(d)
            continue
        if (v >= m) if cmp == "gte" else (v > m):
            out.append(d)
    return out


def deduplicate(docs, p, ctx):
    # Mixpeek's parameter model (reduce/deduplicate/models.py): `field` (a string or a list) means `fields` and
    # `threshold` means `similarity_threshold`, the plural and full spellings winning; field strategy needs fields
    p = dict(p)
    if not p.get("fields") and p.get("field"):
        p["fields"] = [p["field"]] if isinstance(p["field"], str) else list(p["field"])
    if p.get("similarity_threshold") is None and isinstance(p.get("threshold"), (int, float)):
        p["similarity_threshold"] = p["threshold"]
    if (p.get("strategy") or "field") == "field" and not p.get("fields"):
        raise StageError("fields parameter is required when strategy='field'. Specify one or more field paths to "
                         "deduplicate on (e.g., ['document_id'] or ['metadata.source_url']).")
    seq = docs if (p.get("keep") or "first") == "first" else list(reversed(docs))
    out, seen = [], set()
    if (p.get("strategy") or "field") == "field":
        fs = p["fields"]
        for d in seq:
            if any(get(d, f) is None for f in fs):
                out.append(d)
                continue
            key = tuple(json.dumps(get(d, f) if p.get("case_sensitive", True) or not isinstance(get(d, f), str) else get(d, f).lower(), default=str) for f in fs)
            if key not in seen:
                seen.add(key)
                out.append(d)
    else:
        th = float(p.get("similarity_threshold") or 0.95)
        kept_texts: list[str] = []
        for d in seq:
            t = text_of(d, p.get("content_field") or "content")
            if not any(difflib.SequenceMatcher(None, t, k2).ratio() >= th for k2 in kept_texts):
                kept_texts.append(t)
                out.append(d)
    ctx.meta["removed"] = len(docs) - len(out)
    return out if (p.get("keep") or "first") == "first" else list(reversed(out))


def sample(docs, p, ctx):
    n = int(p.get("count") or 10)
    if len(docs) <= n:
        return [{**d, "_sample_index": i, "_sampled": True} for i, d in enumerate(docs)]
    rng = random.Random(p.get("seed"))
    top = int(p.get("preserve_top_k") or 0)
    keep, rest = docs[:top], docs[top:]
    need = n - len(keep)
    strat = p.get("strategy") or "random"
    if strat == "stratified" and p.get("stratify_by"):
        groups: dict[str, list] = {}
        for d in rest:
            groups.setdefault(json.dumps(get(d, p["stratify_by"]), default=str), []).append(d)
        mins = int(p.get("min_per_stratum") or 1)
        picked = []
        for g in groups.values():
            share = max(mins, round(need * len(g) / len(rest)))
            picked += rng.sample(g, min(share, len(g)))
        picked = picked[:need]
    else:
        picked = rng.sample(rest, need)
    return [{**d, "_sample_index": i, "_sampled": True} for i, d in enumerate(keep + picked)]


AGG_FUNCS = ("count", "count_distinct", "sum", "avg", "min", "max", "first", "last", "collect", "collect_distinct",
             "percentile", "stddev", "variance", "frequency")


def _aggs(rows: list[dict], specs: list[dict]) -> dict:
    out = {}
    for a in specs or [{"function": "count"}]:
        fn, f = a.get("function", "count"), a.get("field")
        name = a.get("alias") or a.get("output_field") or (fn if not f else f"{fn}_{f.replace('.', '_')}")
        vals = [v for d in rows for v in (values_at(d, f) if f else [1]) if v is not None]
        nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if fn == "count":
            out[name] = len(rows) if not f else len(vals)
        elif fn == "count_distinct":
            out[name] = len({json.dumps(v, default=str) for v in vals})
        elif fn == "sum":
            out[name] = sum(nums)
        elif fn == "avg":
            out[name] = statistics.fmean(nums) if nums else None
        elif fn == "min":
            out[name] = min(vals) if vals else None
        elif fn == "max":
            out[name] = max(vals) if vals else None
        elif fn == "first":
            out[name] = vals[0] if vals else None
        elif fn == "last":
            out[name] = vals[-1] if vals else None
        elif fn == "collect":
            out[name] = vals
        elif fn == "collect_distinct":
            out[name] = list(dict.fromkeys(json.dumps(v, default=str) for v in vals))
        elif fn == "percentile":
            q = float(a.get("percentile") or a.get("p") or 50)
            out[name] = float(np.percentile(nums, q)) if nums else None
        elif fn in ("stddev", "variance"):
            out[name] = (statistics.pstdev(nums) if fn == "stddev" else statistics.pvariance(nums)) if len(nums) > 1 else 0.0
        elif fn == "frequency":
            c: dict[str, int] = {}
            for v in vals:
                c[str(v)] = c.get(str(v), 0) + 1
            out[name] = dict(sorted(c.items(), key=lambda x: -x[1]))
        else:
            raise StageError(f"aggregation {fn!r} is not available locally ({', '.join(AGG_FUNCS)})")
    return out


def aggregate(docs, p, ctx):
    gb = p.get("group_by") or []
    gb = [gb] if isinstance(gb, str) else gb
    groups: dict[str, list] = {}
    for d in docs:
        groups.setdefault(json.dumps([get(d, f) for f in gb], default=str), []).append(d)
    rows = []
    for k, g in groups.items():
        vals = json.loads(k)
        rows.append({**{f: v for f, v in zip(gb, vals)}, **_aggs(g, p.get("aggregations"))})
    if p.get("sort_by"):
        rows.sort(key=lambda r: (r.get(p["sort_by"]) is None, r.get(p["sort_by"])), reverse=(p.get("sort_order") or "desc") == "desc")
    if p.get("limit"):
        rows = rows[: int(p["limit"])]
    ctx.meta["aggregations"] = rows
    if p.get("emit_groups"):
        return [{"document_id": "grp_" + (hashlib.sha1(json.dumps({f: r.get(f) for f in gb}, default=str).encode()).hexdigest()[:10] if gb else "all"), **r} for r in rows]
    return docs if p.get("include_documents") else []


def temporal(docs, p, ctx):
    win = p.get("window") or "day"
    buckets: dict[str, list] = {}
    for d in docs:
        v = get(d, p["time_field"])
        if v is None:
            continue
        t = datetime.fromtimestamp(_ts(v), tz=timezone.utc)
        key = {"hour": t.strftime("%Y-%m-%dT%H:00"), "day": t.strftime("%Y-%m-%d"), "week": t.strftime("%G-W%V"),
               "month": t.strftime("%Y-%m"), "quarter": f"{t.year}-Q{(t.month - 1) // 3 + 1}", "year": str(t.year)}[win]
        buckets.setdefault(key, []).append(d)
    rows = [{"window": k, **_aggs(v, p.get("aggregations"))} for k, v in sorted(buckets.items(), reverse=(p.get("sort_order") == "desc"))]
    if p.get("drift"):
        dr = p["drift"]
        m = dr.get("metric") or next((k for k in (rows[0] if rows else {}) if k != "window"), "count")
        for a, b in zip(rows, rows[1:]):
            ch = (b.get(m) or 0) - (a.get(m) or 0)
            pct = ch / a[m] * 100 if a.get(m) else None
            b["drift"] = {"absolute_change": ch, "percent_change": pct,
                          "flagged": pct is not None and abs(pct) >= float(dr.get("threshold") or dr.get("threshold_percent") or 50)}
    if p.get("limit"):
        rows = rows[: int(p["limit"])]
    ctx.meta["windows"] = rows
    return docs if p.get("include_documents") else []


def moment_group(docs, p, ctx):
    pf, tf, tol = p.get("parent_field") or "source_object_id", p.get("time_field") or "query_chunks", float(p.get("merge_tolerance_ms") or 2000)
    by: dict[str, list] = {}
    for d in docs:
        by.setdefault(str(get(d, pf)), []).append(d)
    out = []
    for parent, ds in by.items():
        spans = []
        for d in ds:
            ch = get(d, tf)
            if isinstance(ch, list) and ch:
                for c in ch:
                    spans.append((float(c.get("start_ms", c.get("start", 0) * 1000)), float(c.get("end_ms", c.get("end", 0) * 1000)), float(c.get("score", d.get("score") or 0))))
            elif d.get("start_time") is not None:
                spans.append((float(d["start_time"]) * 1000, float(d["end_time"]) * 1000, float(d.get("score") or 0)))
        spans.sort()
        moments: list[list] = []
        for s, e, sc in spans:
            if moments and s - moments[-1][1] <= tol:
                moments[-1][1] = max(moments[-1][1], e)
                moments[-1][2].append(sc)
            else:
                moments.append([s, e, [sc]])
        strat = p.get("score_strategy") or "max"
        ms = [{"start_ms": s, "end_ms": e, "duration_ms": e - s, "score": max(x) if strat == "max" else (statistics.fmean(x) if strat == "avg" else sum(x))} for s, e, x in moments]
        if p.get("min_score") is not None:
            ms = [m for m in ms if m["score"] >= float(p["min_score"])]
        ms = sorted(ms, key=lambda m: -m["score"])[: int(p.get("max_moments_per_parent") or 10)]
        if not ms:
            continue
        if (p.get("output_mode") or "annotated") == "moments_only":
            out += [{"document_id": f"moment_{parent}_{int(m['start_ms'])}", "parent_id": parent, **m} for m in ms]
        else:
            best = max(ds, key=lambda d: d.get("score") or 0)
            out.append({**best, "moments": ms, "score": ms[0]["score"]})
    return sorted(out, key=lambda d: -(d.get("score") or 0))


def summarize(docs, p, ctx):
    gb = p.get("group_by")
    groups: dict[str, list] = {}
    for d in docs:
        groups.setdefault(json.dumps(get(d, gb), default=str) if gb else "_", []).append(d)
    out = []
    for gk, ds in groups.items():
        parts, used = [], 0
        for i, d in enumerate(ds):
            line = (p.get("document_template") or "[{{INDEX}}] {{DOC.content}}\n").replace("{{INDEX}}", str(i + 1)).replace("{{DOC.content}}", text_of(d, p.get("content_field") or "content"))
            line = re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), line)
            t = tokens(line)
            if used + t > int(p.get("max_input_tokens") or 8000):
                if (p.get("truncation_strategy") or "drop_last") == "drop_last":
                    break
            parts.append(line)
            used += t
        # as Mixpeek builds it: counts and the group value filled in, the documents (joined as written, each template
        # ends its line) put where {{DOCUMENTS}} stands, after the prompt's own templates are rendered
        prompt = (p.get("prompt") or "").replace("{{ DOC_COUNT }}", "{{DOC_COUNT}}").replace("{{DOC_COUNT}}", str(len(ds)))
        if gb:
            prompt = prompt.replace("{{ GROUP_VALUE }}", "{{GROUP_VALUE}}").replace("{{GROUP_VALUE}}", str(json.loads(gk)))
        prompt = render(prompt.replace("{{ DOCUMENTS }}", "{{DOCUMENTS}}").replace("{{DOCUMENTS}}", "\x00DOCS\x00"), ctx.inputs)
        docs_text = "".join(parts)
        if "\x00DOCS\x00" not in prompt:
            raise StageError("summarize prompt needs a {{DOCUMENTS}} placeholder, where the documents go")
        raw, parsed = model_call(prompt.replace("\x00DOCS\x00", docs_text), {**p, "temperature": p.get("temperature", 0.3)},
                                 schema=p.get("output_schema"))
        r = {"document_id": "summary_" + hashlib.sha1(gk.encode()).hexdigest()[:10], (p.get("output_field") or "summary"): parsed if parsed is not None else raw}
        if p.get("include_sources", True):
            r["source_document_ids"] = [d["document_id"] for d in ds]
        if p.get("include_metadata", True):
            r["summarization_metadata"] = {"document_count": len(ds), "tokens_used": used}
        if gb:
            r.update({"group_value": json.loads(gk), "group_field": gb})
        out.append(r)
    return out


def cluster(docs, p, ctx):
    from .service import kmeans

    V = [vec_of(d, p.get("feature_uri")) for d in docs]
    idx = [i for i, v in enumerate(V) if v is not None]
    if not idx:
        raise StageError("cluster: no document has a vector for feature_uri")
    X = np.asarray([V[i] for i in idx], dtype=np.float32)
    alg = p.get("algorithm") or "hdbscan"
    if alg == "kmeans":
        labels, centers = kmeans(X, min(int(p.get("n_clusters") or 8), len(X)))
    else:
        try:
            from sklearn import cluster as skc, mixture
        except ImportError:
            raise StageError(f"cluster algorithm {alg!r} needs scikit-learn (pip install scikit-learn); kmeans runs without it") from None
        if alg == "hdbscan":
            labels = skc.HDBSCAN(min_cluster_size=int(p.get("min_cluster_size") or 5)).fit_predict(X)
        elif alg == "dbscan":
            labels = skc.DBSCAN(min_samples=int(p.get("min_cluster_size") or 5)).fit_predict(X)
        elif alg == "agglomerative":
            labels = skc.AgglomerativeClustering(n_clusters=int(p.get("n_clusters") or 8)).fit_predict(X)
        elif alg == "spectral":
            labels = skc.SpectralClustering(n_clusters=int(p.get("n_clusters") or 8)).fit_predict(X)
        else:
            labels = mixture.GaussianMixture(n_components=int(p.get("n_clusters") or 8)).fit_predict(X)
        centers = np.asarray([X[labels == g].mean(0) for g in sorted(set(labels))])
    labels = np.asarray(labels)
    ids = sorted(set(int(x) for x in labels))
    cent = {g: X[labels == g].mean(0) for g in ids}
    mode = p.get("output_mode") or "clusters"
    if mode == "labeled":
        out = [dict(d) for d in docs]
        for j, i in enumerate(idx):
            out[i]["cluster_id"] = int(labels[j])
            out[i]["cluster_distance"] = float(np.linalg.norm(X[j] - cent[int(labels[j])]))
        return out
    res = []
    for g in ids:
        mem = [idx[j] for j in range(len(idx)) if labels[j] == g]
        rep = min(mem, key=lambda i: float(np.linalg.norm(V[i] - cent[g])))
        if mode == "representatives":
            res.append({**docs[rep], "cluster_id": g, "is_representative": True})
        else:
            payload = {"members": [docs[i]["document_id"] for i in mem][: int(p.get("max_members_per_cluster") or 50)]}
            if p.get("include_centroids", True):
                payload["centroid"] = cent[g].tolist()
            res.append({"document_id": f"cluster_{g}", "cluster_id": g, "member_count": len(mem), "score": float(len(mem)),
                        "representative_id": docs[rep]["document_id"], "_is_cluster_output": True, "payload": payload})
    return sorted(res, key=lambda d: -(d.get("score") or 0)) if mode == "clusters" else res


# ---- apply -----------------------------------------------------------------------------------------------------


def unwind(docs, p, ctx):
    out = []
    for d in docs:
        items = get(d, p["field"])
        if not items:
            if p.get("preserve_null_and_empty"):
                r = copy.deepcopy(d)
                put(r, p.get("output_field") or p["field"], None)
                out.append(r)
            continue
        for i, it in enumerate(items if isinstance(items, list) else [items]):
            r = copy.deepcopy(d)
            put(r, p.get("output_field") or p["field"], it)
            if p.get("include_array_index"):
                r[p["include_array_index"]] = i
            out.append(r)
    return out


@functools.lru_cache(maxsize=256)
def _template(src: str):
    """A json_transform template compiled once per distinct text: compiling a learned flag's template is ~180 ms,
    rendering it well under 1 ms, so compiling per request put the whole read path over its latency target."""
    import jinja2
    env = jinja2.Environment()
    env.filters.setdefault("tojson", lambda v: json.dumps(v, default=str))
    return env.from_string(src)


def json_transform(docs, p, ctx):
    try:
        import jinja2  # noqa: F401
    except ImportError:
        raise StageError("json_transform needs jinja2 (pip install minipeek[templates])") from None
    t = _template(p["template"])
    out = []
    for d in docs:
        try:
            shaped = json.loads(t.render(**template_vars(d, ctx)))
            # as Mixpeek returns it (Mixpeek 6750c70bc6c): the keys the template shaped, plus the document's id
            if isinstance(shaped, dict) and "document_id" not in shaped and d.get("document_id") is not None:
                shaped["document_id"] = d["document_id"]
            out.append(shaped)
        except Exception as e:
            if p.get("fail_on_error"):
                raise StageError(f"json_transform on {d.get('document_id')}: {e}") from None
            out.append(d)
    return out


def rag_prepare(docs, p, ctx):
    tmpl = p.get("document_template") or "[{{CONTEXT.INDEX}}] {{DOC.content}}\n\n"
    budget = int(p.get("max_tokens") or 8000)
    parts, cites, used = [], [], 0
    for i, d in enumerate(docs):
        body = text_of(d, p.get("content_field") or "content")
        line = tmpl.replace("{{CONTEXT.INDEX}}", str(i + 1)).replace("{{DOC.content}}", body)
        line = re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), line)
        t = tokens(line)
        if used + t > budget:
            if (p.get("truncation_strategy") or "priority_truncate") == "drop_last":
                break
            keep_words = max(0, int((budget - used) / 1.3))
            line = " ".join(line.split()[:keep_words])
            t = tokens(line) if line else 0
            if not line:
                break
        parts.append(line)
        used += t
        cites.append({"index": i + 1, "document_id": d.get("document_id"), "score": d.get("score")})
    if not any(text_of(d, p.get("content_field") or "content") for d in docs):
        ctx.warnings.append(f"rag_prepare: no document has text under {p.get('content_field') or 'content'}")
    if (p.get("output_mode") or "single_context") == "formatted_list":
        return [{**d, (p.get("formatted_content_field") or "formatted_content"): parts[i]} for i, d in enumerate(docs[: len(parts)])]
    return [{"document_id": "rag_context", (p.get("context_field") or "rag_context"): (p.get("separator") or "\n").join(parts),
             (p.get("citations_field") or "citations"): cites, "preparation_metadata": {"documents": len(parts), "tokens": used, "max_tokens": budget}}]


def document_enrich(docs, p, ctx):
    from .stages import document_enrich as core

    if p.get("retriever_id") or p.get("retriever_config"):
        out = []
        for d in docs:
            if not when_ok(d, p.get("when")):
                out.append(d)
                continue
            inputs = render(p.get("retriever_inputs") or {}, ctx.inputs)
            inputs = json.loads(re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), json.dumps(inputs)))
            if p.get("retriever_id"):
                res = ctx.svc.execute(ctx.ns, p["retriever_id"], {"inputs": inputs})["documents"]
            else:
                from .evaluate import _run

                res = _run(ctx.svc, ctx.ns, _inline_retriever(p, d, ctx), inputs)["documents"][:1]  # Mixpeek keeps the top match
            out.append(_merge(d, res, p))
        return out
    p = {**p, "target_collection_id": p.get("target_collection_id") if "{{" not in str(p.get("target_collection_id")) else ctx.collection_ids[0]}
    return core([d for d in docs], p, ctx) if (p.get("strategy") or "enrich") == "enrich" else _join_strategy(docs, p, ctx)


def _inline_retriever(p, d, ctx):
    """retriever_config for one document, as Mixpeek builds it (enrich/document/adhoc.py): stages in the API shape or
    flat, {{DOC.x}} filled in at the top level of a stage's parameters and nowhere deeper, over target_collection_id."""
    cfg = p["retriever_config"]

    def fill(v):
        if not isinstance(v, str):
            return v
        whole = re.fullmatch(r"\s*\{\{\s*DOC\.([\w.]+)\s*\}\}\s*", v)
        return get(d, whole.group(1)) if whole else re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), v)

    stages = []
    for s in cfg.get("stages") or []:
        c = s.get("config") or s
        stages.append({"stage_id": c["stage_id"], "parameters": {k: fill(v) for k, v in (c.get("parameters") or {}).items()}})
    target = p.get("target_collection_id")
    over = [ctx.collection_id(target)] if target else cfg.get("collection_identifiers") or ctx.collection_ids
    return {"stages": stages, "collection_identifiers": over}


def _merge(d, res, p):
    fields = p.get("fields_to_merge")
    pick = lambda t: {k: t.get(k) for k in fields} if fields else {k: v for k, v in t.items() if not k.startswith("_")}  # noqa: E731
    r = dict(d)
    strat = p.get("strategy") or "enrich"
    if not res:
        return r
    if strat == "append":
        r.setdefault(p.get("output_field") or "enrichments", []).extend(pick(t) for t in res)
    elif strat == "replace":
        r.update(pick(res[0]))
    elif p.get("output_field"):
        r[p["output_field"]] = pick(res[0])
    else:
        for k, v in pick(res[0]).items():
            if k not in ("document_id", "collection_id", "score"):
                r[k] = v
    return r


def _join_strategy(docs, p, ctx):
    target = ctx.ns.rows("collections", ctx.collection_id(p["target_collection_id"]))
    sf, tf = p.get("source_field") or "source_object_id", p.get("target_field") or "document_id"
    idx: dict[str, list] = {}
    for t in target:
        idx.setdefault(json.dumps(get(t, tf), default=str), []).append(t)
    out = []
    for d in docs:
        res = idx.get(json.dumps(get(d, sf), default=str), [])
        if not res and not p.get("allow_missing", True):
            continue
        out.append(_merge(d, res, p) if when_ok(d, p.get("when")) else d)
    return out


def traverse_edge(docs, p, ctx):
    from .stages import traverse_edge as core

    if (p.get("follow") or "edges") != "edges":
        out = core(docs, p, ctx)
        return out[: int(p.get("max_targets") or 5000)]
    types = p.get("edge_type")
    types = [types] if isinstance(types, str) else types
    direction = p.get("direction") or "any"
    objects = {}
    for b in ctx.ns.list("buckets"):
        for o in ctx.ns.rows("buckets", b["bucket_id"]):
            objects[o["object_id"]] = o
    tdocs = ctx.ns.all_documents() if not p.get("target_collection_id") else ctx.ns.rows("collections", ctx.collection_id(p["target_collection_id"]))
    if p.get("target_filters"):
        tdocs = [t for t in tdocs if matches(t, p["target_filters"])]
    by_root: dict[str, list] = {}
    for t in tdocs:
        by_root.setdefault(t.get("root_object_id"), []).append(t)
    out = list(docs) if p.get("include_source") else []
    from_lineage = 0
    targets: dict[str, tuple] = {}
    for d in docs:
        # as Mixpeek reads them (traverse_edge/services.py): the document's own edges, and when it carries none, the
        # edges of the source object the platform recorded at ingest
        own = d.get("edges")
        if not own:
            own = (objects.get(d.get("root_object_id")) or {}).get("edges") or []
            if own:
                from_lineage += 1
        links = []
        for e in own:
            if types and e.get("type") not in types:
                continue
            links.append(("out", e.get("target_object_id"), e))
        if direction in ("in", "any"):
            for o in objects.values():
                for e in o.get("edges") or []:
                    if e.get("target_object_id") == d.get("root_object_id") and (not types or e.get("type") in types):
                        links.append(("in", o["object_id"], e))
        if direction == "out":
            links = [x for x in links if x[0] == "out"]
        for dirn, oid, e in links[: int(p.get("max_per_source") or 50)]:
            for t in by_root.get(oid, []):
                # one result per target document, carrying every edge context that reached it (Mixpeek's
                # traverse_edge: traversed_via is that context, or the list of them when there are several)
                slot = targets.setdefault(t["document_id"], (t, [], []))
                slot[1].append({"edge_type": e.get("type"), "direction": dirn, "attributes": e.get("attributes") or {},
                                "source_document_id": d["document_id"]})
                slot[2].append({"relation": "edge", "document_id": d["document_id"], "collection_id": d.get("collection_id"),
                                "score": d.get("score")})
    for t, contexts, evidence in targets.values():
        r = dict(t)
        r["traversed_via"] = contexts[0] if len(contexts) == 1 else contexts
        if p.get("include_evidence"):
            r["_evidence"] = evidence
        out.append(r)
    if from_lineage:
        ctx.warnings.append(f"traverse_edge: {from_lineage} document(s) carried no edges, so their edges were read from "
                            "the source objects the platform recorded at ingest (_internal.lineage.root_object_id).")
    return out[: int(p.get("limit") or 200)]


def code_execution(docs, p, ctx):
    """The code runs once over all documents, in a separate local process with no network-facing setup, a temporary
    working directory, a timeout and (on POSIX) memory and CPU limits. It must set result_variable to a list, one
    entry per document."""
    lang = p.get("language") or "python"
    payload = json.dumps([{k: v for k, v in d.items() if k != "_vectors"} for d in docs], default=str)
    rv = p.get("result_variable") or "result"
    tmo = int(p.get("timeout_ms") or 5000) / 1000
    with tempfile.TemporaryDirectory(prefix="minipeek-code-") as wd:
        if lang == "python":
            # `docs` is the name Mixpeek's catalog gives the code; `documents` stays for code written against minipeek
            prog = ("import json,sys\ndocs=documents=json.load(open('in.json'))\n" + p["code"] +
                    f"\njson.dump({rv},open('out.json','w'),default=str)\n")
            cmd = [sys.executable, "-I", "prog.py"]
            fname = "prog.py"
        elif lang in ("javascript", "typescript"):
            runner = "deno" if lang == "typescript" else "node"
            prog = ("const fs=require('fs');const documents=JSON.parse(fs.readFileSync('in.json'));const docs=documents;\n" + p["code"] +
                    f"\nfs.writeFileSync('out.json',JSON.stringify({rv}));\n") if runner == "node" else (
                "const documents=JSON.parse(Deno.readTextFileSync('in.json'));const docs=documents;\n" + p["code"] + f"\nDeno.writeTextFileSync('out.json',JSON.stringify({rv}));\n")
            fname = "prog.js" if runner == "node" else "prog.ts"
            cmd = [runner, fname] if runner == "node" else ["deno", "run", "--allow-read=.", "--allow-write=.", fname]
        else:
            raise StageError(f"language {lang!r}: python, javascript or typescript")
        open(os.path.join(wd, fname), "w").write(prog)
        open(os.path.join(wd, "in.json"), "w").write(payload)

        def limits():
            try:
                import resource

                resource.setrlimit(resource.RLIMIT_CPU, (int(tmo) + 1, int(tmo) + 1))
                resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
            except (ImportError, ValueError, OSError):
                pass

        env = {"PATH": os.environ.get("PATH", ""), **{k: str(v) for k, v in (p.get("env") or {}).items()}}
        try:
            r = subprocess.run(cmd, cwd=wd, env=env, capture_output=True, text=True, timeout=tmo,
                               preexec_fn=limits if os.name == "posix" else None)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.strip()[-800:])
            out = open(os.path.join(wd, "out.json")).read()
            if len(out) > int(p.get("max_output_size") or 100000):
                raise RuntimeError(f"output is {len(out)} bytes, over max_output_size")
            res = json.loads(out)
            if not isinstance(res, list) or len(res) != len(docs):
                raise RuntimeError(f"{rv} must be a list with one entry per document ({len(docs)}); got {type(res).__name__}"
                                   + (f" of {len(res)}" if isinstance(res, list) else ""))
        except (subprocess.TimeoutExpired, RuntimeError, OSError, json.JSONDecodeError) as e:
            if (p.get("on_error") or "skip") == "raise":
                raise StageError(f"code_execution: {e}") from None
            ctx.warnings.append(f"code_execution: {e}")
            return docs
    out_docs = []
    for d, v in zip(docs, res):
        r = copy.deepcopy(d)
        # as Mixpeek writes it: into the document's fields (its payload, which Mixpeek's later stages read by the same
        # path), so `rerank document_field: <output_field>` reads it. payload.<output_field> stays for code written
        # against earlier minipeek.
        of = p.get("output_field") or "computed"
        put(r, of, v)
        put(r, "payload." + of, v)
        out_docs.append(r)
    return out_docs


def _plugin_enrich(docs, p, ctx):
    """llm_enrich with feature_uri: the plugin answers in place of a model, as on Cloud, called per candidate with
    {prompt, document, media}. scope: all (Mixpeek's query-time creation design) calls it once with the ordered
    working set, which becomes one document carrying its output; persist: <collection> also writes that document,
    its lineage the pieces. Built in: mixpeek://video_compose@v1/compose."""
    from . import embed, plugins
    from .video_compose import piece_of, run

    name, ver, _ = embed.parse_uri(p["feature_uri"])
    cap = int(p.get("max_candidates") or 10)
    field = p.get("output_field") or "summary"
    params = p.get("parameters") or {}
    if name == "video_compose":
        call = lambda items: run(items, params)  # noqa: E731
    else:
        plug = plugins.resolve(name, ver)
        if not plug or plug.get("kind") != "python":
            raise StageError(f"llm_enrich feature_uri {p['feature_uri']}: no plugin {name}@{ver} is declared here")
        from .extract import PluginContext

        call = lambda items: plug["fn"]({"prompt": render(p.get("prompt") or "", ctx.inputs), "documents": items},  # noqa: E731
                                        params, PluginContext({}))
    if (p.get("scope") or "each") == "all":
        work = docs[:cap]
        items = [piece_of(d, p) for d in work] if name == "video_compose" else [doc_json(d) for d in work]
        try:
            res = call(items)
        except ValueError as e:
            raise StageError(f"llm_enrich scope all: {e}") from None
        one = {"document_id": f"doc_{secrets.token_hex(6)}", field: res,
               "source_document_ids": [d.get("document_id") for d in work], "score": 1.0}
        if name == "video_compose" and isinstance(res, dict):
            one["video_url"] = res.get("file")
        if p.get("persist"):
            cid = ctx.collection_id(p["persist"])
            row = {**{k: v for k, v in one.items() if k != "score"},
                   "_internal": {"lineage": {"pieces": [d.get("document_id") for d in work],
                                             "source_type": "query", "produced_by": p["feature_uri"]}}}
            ctx.ns.upsert_rows("collections", cid, [{**row, "collection_id": cid}], "document_id")
            one["collection_id"] = cid
        return [one]
    out = []
    for i, d in enumerate(docs):
        r = dict(d)
        if i < cap and when_ok(d, p.get("when")):
            try:
                put(r, field, call([piece_of(d, p)] if name == "video_compose" else [doc_json(d)]))
            except ValueError as e:
                put(r, field, {"error": str(e)})
        out.append(r)
    return out


def llm_enrich(docs, p, ctx):
    if p.get("feature_uri"):
        return _plugin_enrich(docs, p, ctx)
    if (p.get("scope") or "each") == "all":
        raise StageError("llm_enrich scope all calls a plugin once over the working set: give feature_uri")
    cap = int(p.get("max_candidates") or 10)
    out = []
    for i, d in enumerate(docs):
        r = dict(d)
        if i < cap and when_ok(d, p.get("when")):
            video = None
            if p.get("include_media"):
                from . import media

                ref = get(d, p.get("video_field") or "video_segment_url")
                video = media.local_path(ref) if ref else None
            images = None
            if p.get("include_media") and p.get("image_field") and get(d, p["image_field"]):
                from . import media

                images = [media.read_bytes(get(d, p["image_field"]))]
            prompt = render(p.get("prompt") or "", ctx.inputs)
            if not p.get("prompt_as_written"):
                prompt = re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), prompt)
            raw, parsed = model_call(prompt, {**p, "temperature": p.get("temperature", 0.2)}, schema=p.get("output_schema"),
                                     text=doc_json(d) if p.get("include_document_text", True) and not video else None, video=video,
                                     images=images)
            put(r, p.get("output_field") or "summary", parsed if parsed is not None else raw)
        out.append(r)
    return out


def agentic_enrich(docs, p, ctx):
    """One agent turn per document with its tools' data put in front of it: the taxonomy's labels and the closest
    examples from example_collection_ids, searched locally."""
    extra = {}
    if p.get("taxonomy_id"):
        t = ctx.ns.find("taxonomies", p["taxonomy_id"])
        extra["taxonomy_categories"] = [l["label"] for l in (t or {}).get("labels") or []]
    out = []
    for d in docs:
        if not when_ok(d, p.get("when")) or (p.get("score_threshold") is not None and (d.get("score") or 0) < float(p["score_threshold"])):
            out.append(d)
            continue
        ex = []
        for cid in p.get("example_collection_ids") or []:
            rows = ctx.ns.rows("collections", ctx.collection_id(cid))
            v = vec_of(d, None)
            if v is not None:
                scored = sorted(((float(np.asarray(next(iter((x.get("_vectors") or {}).values()), v)) @ v), x) for x in rows if x.get("_vectors")), key=lambda z: -z[0])[:3]
                ex += [doc_json(x, 500) for _, x in scored]
        ask = p["system_prompt"] + (defaults.prompt("stages.agentic_enrich_tools", results=json.dumps({**extra, "examples": ex})[:6000]) if extra or ex else "")
        raw, parsed = model_call(ask, p, schema=p.get("output_schema"), text=doc_json(d))
        r = dict(d)
        put(r, p.get("output_field") or "classification", parsed if parsed is not None else raw)
        out.append(r)
    return out


def classify(docs, p, ctx):
    labels = p.get("labels")
    if p.get("task") == "nsfw":
        raise StageError("classify task nsfw needs Mixpeek's content-safety model; locally, register a classifier "
                         "plugin and name it in inference_name, or use labels with a feature_uri")
    out = []
    if labels and p.get("feature_uri") and not p.get("decision_model"):
        uri = embed.parse_uri(p["feature_uri"])[2]
        L = embed.embedder(uri).text([str(x if isinstance(x, str) else x.get("label")) for x in labels], role="document")
        for d in docs:
            v = vec_of(d, p["feature_uri"])
            if v is None:
                v = embed.embedder(uri).text([text_of(d, p.get("document_field"))[: int(p.get("max_document_chars") or 5000)]])[0]
            sc = L @ v
            order = np.argsort(-sc)[: int(p.get("top_k_labels") or len(labels))]
            res = [{"label": labels[i] if isinstance(labels[i], str) else labels[i].get("label"), "confidence": float(sc[i])} for i in order
                   if p.get("min_confidence") is None or sc[i] >= float(p["min_confidence"])]
            r = dict(d)
            put(r, p.get("output_field") or "classification", res)
            out.append(r)
        return out
    from . import plugins

    plug = plugins.resolve(p.get("inference_name") or "", "v1") if p.get("inference_name") else None
    for d in docs:
        if plug and plug["kind"] == "python":
            res = plug["fn"](d, p, None)
        else:
            ask = defaults.prompt("stages.classify", instruction=p.get("instruction") or defaults.get("prompts.stages.classify_instruction"),
                                  labels=json.dumps(labels))
            _, parsed = model_call(ask, {**p, "model_name": p.get("decision_model")},
                                   schema={"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "object"}}}},
                                   text=text_of(d, p.get("document_field"))[: int(p.get("max_document_chars") or 5000)])
            res = (parsed or {}).get("labels") or []
        if p.get("min_confidence") is not None:
            res = [x for x in res if float(x.get("confidence") or 0) >= float(p["min_confidence"])]
        if p.get("top_k_labels"):
            res = res[: int(p["top_k_labels"])]
        r = dict(d)
        put(r, p.get("output_field") or "classification", res)
        out.append(r)
    return out


def taxonomy_enrich(docs, p, ctx):
    t = ctx.ns.find("taxonomies", p.get("taxonomy_id"))
    if t is None:
        ctx.warnings.append(f"taxonomy_enrich: taxonomy {p.get('taxonomy_id')} not found")
        return docs
    out = []
    if t.get("labels"):
        uri = embed.parse_uri(t["match_on"])[2]
        L = np.asarray(t["label_vectors"], dtype=np.float32)
        for d in docs:
            r = copy.deepcopy(d)
            v = embed.match_vector(d, uri, t.get("match_field"))
            if v is not None and when_ok(d, p.get("when")):
                sc = L @ np.asarray(v, dtype=np.float32)
                order = [i for i in np.argsort(-sc)[: int(p.get("top_k") or 3)] if sc[i] >= float(p.get("min_score") or 0.0)]
                r.setdefault("enrichments", {}).setdefault("taxonomies", []).extend(
                    {"taxonomy_id": t["taxonomy_id"], "label": t["labels"][i]["label"], "score": float(sc[i])} for i in order)
                if order:
                    top = t["labels"][order[0]]
                    r[t.get("target_field") or "taxonomy"] = top["label"]  # the label string, as Mixpeek stores it
                    for f in p.get("fields") or []:
                        name = f if isinstance(f, str) else f.get("field_path") or f.get("name")
                        if name in top:
                            r[name] = top[name]
            out.append(r)
        return out
    # Nodes held in a collection: each document runs the taxonomy's own retriever, as materialising it does
    # (service.apply_taxonomy), and the best match's fields are written. A document with nothing to match on is named.
    from .service import _vector_at

    cfg = t.get("config") or {}
    ret = cfg.get("retriever_id") or cfg.get("retriever")
    if not ret:
        raise StageError(f"taxonomy_enrich: taxonomy {p.get('taxonomy_id')} has no labels and no retriever to match with")
    top_k, floor = int(p.get("top_k") or 3), float(p.get("min_score") or 0.0)
    tid = t["taxonomy_id"]
    base = "_taxonomy_" + (re.sub(r"[^a-z0-9]+", "_", tid.removeprefix("tax_").lower()).strip("_") or "taxonomy") + "_"
    fields = p.get("fields") or (cfg.get("source_collection") or {}).get("enrichment_fields") or []
    label = lambda x: x.get("label") or x.get("name") or x.get("title") or x.get("cluster_label")  # noqa: E731
    unmatched = []
    for d in docs:
        r = copy.deepcopy(d)
        out.append(r)
        if not when_ok(d, p.get("when")):
            continue
        inputs = {}
        for m in cfg.get("input_mappings") or []:
            st = m.get("source_type", "payload")
            inputs[m["input_key"]] = (m.get("override") if st == "literal" else
                                      _vector_at(d, m.get("path")) if st == "vector" else get(d, m.get("path")))
        if any(v is None or (isinstance(v, (str, list)) and not v) for v in inputs.values()):
            unmatched.append(d.get("document_id"))
            continue
        inputs = {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v for k, v in inputs.items()}
        res = ctx.svc.execute(ctx.ns, ret, {"inputs": inputs, "limit": top_k}, mode="taxonomy", taxonomy_id=tid)["documents"]
        res = [x for x in res if float(x.get("score") or 0.0) >= floor][:top_k]
        if not res:
            continue
        for f in fields:
            f = {"field_path": f} if isinstance(f, str) else f
            name = f.get("target_field") or f["field_path"]
            if (f.get("merge_mode") or "replace") == "append":
                have = r.get(name)
                vals = list(have) if isinstance(have, list) else [] if have is None else [have]
                for x in res:
                    v = get(x, f["field_path"])
                    vals.extend(v if isinstance(v, list) else [] if v is None else [v])
                r[name] = vals
            elif get(res[0], f["field_path"]) is not None:
                r[name] = get(res[0], f["field_path"])
        r.update({f"{base}id": res[0].get("document_id"), f"{base}label": label(res[0]), f"{base}score": res[0].get("score")})
    if unmatched:
        ctx.warnings.append(f"taxonomy_enrich: {len(unmatched)} document(s) had nothing to match {p.get('taxonomy_id')} on "
                            f"and were not checked; first: {unmatched[0]}")
    return out


def cross_compare(docs, p, ctx):
    refs: list[dict] = []
    if p.get("reference_texts"):
        refs = [{"content": x} for x in p["reference_texts"]]
    else:
        rows = ctx.ns.rows("collections", ctx.collection_id(p["reference_collection_id"]))
        if p.get("reference_filters"):
            rows = [x for x in rows if matches(x, p["reference_filters"])]
        refs = rows[: int(p.get("reference_limit") or 200)]
    rf, sf = p.get("reference_field") or "content", p.get("source_field") or "content"
    ref_texts = [text_of(r, rf) for r in refs]
    tiers = p.get("match_tiers") or catalog.specs()["cross_compare"]["match_tiers"]["default"]
    classes = sorted(p.get("classifications") or catalog.specs()["cross_compare"]["classifications"]["default"], key=lambda c: -float(c.get("min_score", 0)))
    out_docs, findings_docs = [], []
    for d in docs:
        src = text_of(d, sf)
        mode = p.get("extraction_mode") or "raw"
        elements = [src] if mode == "raw" else [x.strip() for x in (re.split(r"(?<=[.!?])\s+", src) if mode == "sentences" else src.splitlines()) if x.strip()]
        findings = []
        for el in elements:
            best = None
            for tier in tiers:
                ty = tier.get("type")
                if ty == "exact":
                    hit = next((i for i, rt in enumerate(ref_texts) if rt.strip().lower() == el.strip().lower()), None)
                    if hit is not None:
                        best = (1.0, hit, "exact")
                elif ty == "fuzzy":
                    sc = [(difflib.SequenceMatcher(None, el.lower(), rt.lower()).ratio(), i) for i, rt in enumerate(ref_texts)]
                    s, i = max(sc, default=(0.0, None))
                    if i is not None and s >= float(tier.get("threshold") or 0.85):
                        best = (s, i, "fuzzy")
                elif ty == "vector":
                    uri = embed.parse_uri(tier.get("feature_uri") or f"mixpeek://text_extractor@v1/{defaults.get('outputs.text')}")[2]
                    e = embed.embedder(uri)
                    R = e.text(ref_texts, role="document") if ref_texts else np.zeros((0, 1))
                    if len(R):
                        sc = R @ e.text([el], role="query")[0]
                        i = int(np.argmax(sc))
                        if sc[i] >= float(tier.get("threshold") or 0.8):
                            best = (float(sc[i]), i, "vector")
                else:
                    raise StageError(f"match tier {ty!r}: exact, fuzzy or vector")
                if best:
                    break
            conf, ri, tier_name = best if best else (0.0, None, None)
            label = next((c["label"] for c in classes if conf >= float(c.get("min_score", 0))), p.get("no_match_label") or "no_match") if best else (p.get("no_match_label") or "no_match")
            findings.append({"element": el, "match_tier": tier_name, "confidence": conf, "label": label,
                             "reference": ref_texts[ri] if ri is not None else None,
                             "source_location": get(d, p.get("source_location_field") or "start_time")})
        if (p.get("output_mode") or "findings") == "findings":
            for i, f in enumerate(findings):
                findings_docs.append({"document_id": f"{d['document_id']}_finding_{i}", "source_document_id": d["document_id"], "score": f["confidence"], "payload": f})
        else:
            out_docs.append({**d, (p.get("output_field") or "comparison_results"): findings})
    return findings_docs if (p.get("output_mode") or "findings") == "findings" else out_docs


def _http(url: str, method: str = "GET", headers: dict | None = None, body: Any = None, timeout: float = 10) -> tuple[int, bytes]:
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else (body.encode() if isinstance(body, str) else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"User-Agent": "minipeek", **(headers or {}),
                                                                       **({"Content-Type": "application/json"} if isinstance(body, (dict, list)) else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()



def _skipped_on_error(ctx, stage_id: str, skipped: list) -> None:
    """Mixpeek's skip trace (shared/retrievers/stages/skip_trace.py): documents passed through under on_error=skip
    leave a count, a sample naming each document, URL and error (20 at most), and one warning, in the stage's
    metadata and the run's warnings. The run is not marked degraded."""
    if not skipped:
        return
    sample = [{"document_id": d, "url": u, "error": str(e)[:300]} for d, u, e in skipped[:20]]
    warning = (f"{stage_id}: {len(skipped)} document(s) passed through without the field under on_error=skip; "
               f"first: {sample[0]['url']}: {sample[0]['error']}")
    ctx.meta["skipped_on_error_count"] = ctx.meta.get("skipped_on_error_count", 0) + len(skipped)
    ctx.meta.setdefault("skipped_on_error", []).extend(sample[: 20 - len(ctx.meta.get("skipped_on_error", []))])
    ctx.meta.setdefault("warnings", []).append(warning)
    if warning not in ctx.warnings:
        ctx.warnings.append(warning)

def _fill(value: Any, d: dict, inputs: dict) -> Any:
    """{{DOC.x}} and {{INPUT.x}} filled at any depth, as Mixpeek's TemplateEvaluator does for a request. A string that is
    only {{DOC.x}} becomes the field's value with its type; anything beyond a plain path (a filter, ~) is a template."""
    if isinstance(value, dict):
        return {k: _fill(v, d, inputs) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, d, inputs) for v in value]
    if not isinstance(value, str) or "{{" not in value:
        return value
    m = re.fullmatch(r"\s*\{\{\s*DOC\.([\w.]+)\s*\}\}\s*", value)
    if m:
        return get(d, m.group(1))
    v = render(value, inputs)
    if isinstance(v, str):
        v = re.sub(r"\{\{\s*DOC\.([\w.]+)\s*\}\}", lambda m: str(get(d, m.group(1), "")), v)
    return _template(v).render(DOC=d, INPUT=inputs) if isinstance(v, str) and re.search(r"\{\{.*\b(DOC|INPUT)\b", v) else v


def _inline_media(value: Any) -> Any:
    """Mixpeek sends a presigned link where a document holds a picture or a video; minipeek holds a file no outside
    service can fetch, so the file goes in the request as a data: URI. Any other path is sent as the text it is."""
    from . import media

    if isinstance(value, dict):
        return {k: _inline_media(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_inline_media(v) for v in value]
    if not isinstance(value, str) or len(value) > 1024 or not value.startswith(("/", "file://")):
        return value
    f = Path(value.removeprefix("file://"))
    if not f.is_file() or not (media.is_picture(f) or media.is_video(f)):
        return value
    head = f.read_bytes()[:12]
    mime = ("image/png" if head.startswith(b"\x89PNG") else "image/jpeg" if head.startswith(b"\xff\xd8") else
            "image/webp" if head[8:12] == b"WEBP" else mimetypes.guess_type(f.name)[0] or "video/mp4")
    return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()


def _auth(auth: dict, url: str, hdr: dict) -> str:
    """The credential on the request, by auth.type, as Mixpeek's stage adds it. The secret is the environment variable
    secret_ref names; a missing one stops the call, which would otherwise go out without a key."""
    kind = auth.get("type") or "none"
    if kind == "none":
        return url
    secret = os.environ.get(auth.get("secret_ref") or "")
    if not secret:
        raise RuntimeError(f"auth.secret_ref {auth.get('secret_ref')!r} is not set: export it in minipeek's environment")
    if kind == "bearer":
        hdr["Authorization"] = f"Bearer {secret}"
    elif kind == "basic":
        hdr["Authorization"] = "Basic " + base64.b64encode(secret.encode()).decode()
    elif kind == "custom_header":
        if not auth.get("key"):
            raise RuntimeError("auth.key is required for custom_header")
        hdr[auth["key"]] = secret
    elif kind == "api_key":
        if (auth.get("location") or "header") == "header":
            hdr[auth.get("key") or "X-API-Key"] = secret
        else:
            return f"{url}{'&' if '?' in url else '?'}{auth.get('key') or 'X-API-Key'}={secret}"
    else:
        raise RuntimeError(f"auth.type {kind!r} is not one of none, bearer, basic, api_key, custom_header")
    return url


def api_call(docs, p, ctx):
    out, skipped = [], []
    allowed = set(p.get("allowed_domains") or [])
    for d in docs:
        r = dict(d)
        if not when_ok(d, p.get("when")):
            out.append(r)
            continue
        # as Mixpeek's TemplateEvaluator renders it: the value as it is, not URL-encoded (a Hugging Face repo id keeps
        # its slash, which the Hub refuses as %2F)
        url = str(_fill(p["url"], d, ctx.inputs))
        host = urllib.parse.urlparse(url).hostname or ""
        if allowed and not any(host == a or host.endswith("." + a) for a in allowed):
            raise StageError(f"api_call: {host} is not in allowed_domains")
        try:
            hdr = {k: str(_fill(v, d, ctx.inputs)) for k, v in (p.get("headers") or {}).items()}
            method = p.get("method") or "GET"
            body = _inline_media(_fill(p.get("body"), d, ctx.inputs)) if method.upper() in ("POST", "PUT", "PATCH") else None
            _, raw = _http(_auth(p.get("auth") or {}, url, hdr), method, hdr, body, float(p.get("timeout") or 10))
            if len(raw) > int(p.get("max_response_size") or 10485760):
                raise RuntimeError("response over max_response_size")
            try:  # as Mixpeek's api_call: the response is JSON, or the call fails (a text page is web_scrape's)
                val: Any = json.loads(raw)
            except json.JSONDecodeError:
                raise RuntimeError("the response is not JSON; api_call parses JSON (fetch a page with web_scrape)") from None
            if p.get("response_path") and isinstance(val, dict):
                val = get(val, p["response_path"])
            put(r, p.get("output_field") or "api_response", val)
        except Exception as e:
            if (p.get("on_error") or "skip") == "raise":
                raise StageError(f"api_call: {e}") from None
            if p.get("on_error") == "remove":
                ctx.warnings.append(f"api_call: {d.get('document_id')} was removed: {str(e)[:300]}")
                continue
            r.setdefault("_internal", {}).setdefault("warnings", []).append(f"api_call: {e}")
            skipped.append((d.get("document_id"), url, e))
        out.append(r)
    _skipped_on_error(ctx, "api_call", skipped)
    return out


def web_scrape(docs, p, ctx):
    out, skipped = [], []
    for d in docs:
        r = dict(d)
        url = p.get("url") or get(d, p.get("url_field") or "metadata.url")
        if not url or not when_ok(d, p.get("when")):
            out.append(r)
            continue
        try:
            _, raw = _http(render(url, ctx.inputs), timeout=float(p.get("timeout") or 10))
            html = raw.decode(errors="replace")
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", html))).strip()
            if len(text) < int(p.get("min_content_length") or 0):
                r.setdefault("_internal", {}).setdefault("warnings", []).append(f"web_scrape: {len(text)} characters, under min_content_length")
            put(r, p.get("output_field") or "web_content", {"url": url, "text": text, **({"html": html} if p.get("include_html") else {})})
        except Exception as e:
            if (p.get("on_error") or "skip") != "skip":
                raise StageError(f"web_scrape: {e}") from None
            r.setdefault("_internal", {}).setdefault("warnings", []).append(f"web_scrape: {e}")
            skipped.append((d.get("document_id"), url, e))
        out.append(r)
        time.sleep(float(p.get("delay_between_requests") or 0))
    _skipped_on_error(ctx, "web_scrape", skipped)
    return out


def external_web_search(docs, p, ctx):
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise StageError("external_web_search needs a search provider key: set EXA_API_KEY")
    body = {"query": render(p.get("query") or "{{INPUT.query}}", ctx.inputs), "numResults": int(p.get("num_results") or 10),
            "useAutoprompt": bool(p.get("use_autoprompt", True)), **({"category": p["category"]} if p.get("category") else {}),
            **({"startPublishedDate": p["start_published_date"]} if p.get("start_published_date") else {}),
            **({"contents": {"text": True}} if p.get("include_text", True) else {})}
    _, raw = _http("https://api.exa.ai/search", "POST", {"x-api-key": key}, body, 30)
    res = json.loads(raw).get("results") or []
    return [{"document_id": "web_" + hashlib.sha1(x.get("url", "").encode()).hexdigest()[:12], "url": x.get("url"), "title": x.get("title"),
             "content": x.get("text"), "published_date": x.get("publishedDate"), "score": x.get("score")} for x in res]


def external_reverse_image(docs, p, ctx):
    key = os.environ.get("SERPAPI_API_KEY") or os.environ.get("SERPAPI_KEY")
    if not key:
        raise StageError("external_reverse_image needs SERPAPI_API_KEY")
    url = render(p.get("image_url") or "{{INPUT.image_url}}", ctx.inputs)
    q = urllib.parse.urlencode({"engine": p.get("engine") or "google_lens", "url": url, "api_key": key})
    _, raw = _http("https://serpapi.com/search.json?" + q, timeout=30)
    res = json.loads(raw).get("visual_matches") or []
    return [{"document_id": "img_" + hashlib.sha1(x.get("link", "").encode()).hexdigest()[:12], "title": x.get("title"), "url": x.get("link"),
             "thumbnail": x.get("thumbnail"), "source": x.get("source"), "score": 1.0 / (i + 1)} for i, x in enumerate(res[: int(p.get("top_k") or 20)])]


def sql_lookup(docs, p, ctx):
    """connection_id names a local database: MINIPEEK_SQL_<CONNECTION_ID> is a DuckDB or SQLite file path (or a DuckDB
    connection string). The query takes $name parameters from `parameters`, rendered per document."""
    path = os.environ.get("MINIPEEK_SQL_" + re.sub(r"\W", "_", p["connection_id"]).upper())
    if not path:
        raise StageError(f"sql_lookup: set MINIPEEK_SQL_{re.sub(chr(92) + 'W', '_', p['connection_id']).upper()} to a DuckDB or SQLite file")
    import sqlite3

    try:
        import duckdb

        con = duckdb.connect(path, read_only=True) if not path.endswith((".sqlite", ".db3", ".sqlite3")) else sqlite3.connect(path)
    except ImportError:
        con = sqlite3.connect(path)
    out = []
    for d in docs:
        r = dict(d)
        if not when_ok(d, p.get("when")):
            out.append(r)
            continue
        params = {k: (get(d, v[6:].strip("{} ")) if isinstance(v, str) and v.strip("{} ").startswith("DOC.") else render(v, ctx.inputs))
                  for k, v in (p.get("parameters") or {}).items()}
        q = re.sub(r"\$(\w+)", lambda m: "?" if m.group(1) in params else m.group(0), p["query"])
        args = [params[m] for m in re.findall(r"\$(\w+)", p["query"]) if m in params]
        try:
            cur = con.execute(q, args)
            cols = [c[0] for c in cur.description]
            rows = [dict(zip(cols, x)) for x in cur.fetchall()]
            if not rows:
                val = None if (p.get("on_no_results") or "null") == "null" else []
            else:
                val = rows[0] if (p.get("result_handling") or "first") == "first" else rows
            put(r, p.get("output_field") or "sql_result", val)
        except Exception as e:
            if (p.get("on_error") or "skip") == "raise":
                raise StageError(f"sql_lookup: {e}") from None
            r.setdefault("_internal", {}).setdefault("warnings", []).append(f"sql_lookup: {e}")
        out.append(r)
    return out


def subscribed_listing(docs, p, ctx):
    raise StageError("subscribed_listing runs a Mixpeek marketplace listing and has no local form; run the listing's "
                     "retriever on Mixpeek, or copy its stages into a local retriever")


def audio_match(docs, p, ctx):
    """Scores each candidate's whole recording against a query clip, one document per recording (its segment 0),
    best first, as a customer's audio evaluation scored (12-10; audio.py). method, by the names audio.METHODS gives:
    the embedding method (the best window-pair cosine over the recording's audio_fingerprint_extractor segments, the
    query cut the same way: segment_duration_sec and segment_hop_sec, model), the fingerprint method (the fingerprint
    program's reading of the query against the stored one, best offset) or chroma (CENS, 12 key shifts). query is a URL, path or data URI, templated."""
    from . import audio, media

    ref = render(p.get("query"), ctx.inputs)
    if not ref:
        raise StageError("audio_match needs query: the audio clip to match")
    path = str(media.local_path(ref))
    EMB, FP = audio.METHODS["embedding"], audio.METHODS["fingerprint"]
    method = p.get("method") or EMB
    by: dict = {}
    for d in ctx.ns.all_documents():
        if d.get("root_object_id") in {x.get("root_object_id") for x in docs}:
            by.setdefault(d["root_object_id"], []).append(d)
    if method == EMB:
        model = p.get("model") or audio.DEFAULT_MODEL
        out = audio.output_name(model)
        y = audio.load(path, 48000)
        Q = audio.embed_windows([w for _, w in audio.windows(y, 48000, float(p.get("segment_duration_sec", 10.0)),
                                                        float(p.get("segment_hop_sec", 5.0)))], model)
    elif method == FP:
        q = audio.fingerprint(path)
    elif method == "chroma":
        q = audio.chroma_cens(path)
    else:
        raise StageError(f"audio_match method is {EMB}, {FP} or chroma")
    scored = []
    for root, segs in by.items():
        segs = sorted(segs, key=lambda x: x.get("segment_index", 0))
        if method == EMB:
            vs = [x["_vectors"][out] for x in segs if (x.get("_vectors") or {}).get(out)]
            if not vs:
                continue
            sc = audio.window_score(Q, np.asarray(vs, dtype=np.float32))
        else:
            field = audio.FINGERPRINT["field"] if method == FP else "chroma_cens"
            stored = next((x[field] for x in segs if x.get(field) is not None), None)
            if stored is None:
                continue
            sc = audio.fp_score(q, stored) if method == FP else audio.chroma_score(q, stored)
        r = dict(segs[0])
        r["score"] = sc
        put(r, f"scores.audio_match_{method}", sc)
        scored.append(r)
    scored.sort(key=lambda r: -r["score"])
    return scored[: int(p["top_k"])] if p.get("top_k") else scored


ALL = {f.__name__: f for f in (audio_match, attribute_filter, feature_search, llm_filter, query_expand, agent_search, sort_attribute,
                               sort_relevance, score_normalize, mmr, rerank, maxsim_rerank, group_by, limit, score_threshold,
                               deduplicate, sample, aggregate, temporal, moment_group, summarize, cluster, unwind,
                               json_transform, rag_prepare, document_enrich, traverse_edge, code_execution, llm_enrich,
                               agentic_enrich, classify, taxonomy_enrich, cross_compare, api_call, web_scrape,
                               external_web_search, external_reverse_image, sql_lookup, subscribed_listing)}
STAGES.update(ALL)
