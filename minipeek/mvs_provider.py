"""Mixpeek's storage port, locally: a VectorStoreProvider (mixpeek server/mvs/protocol.py) over minipeek's .mvs store.

Design step 3 (mixpeek research/minipeek-parity/DESIGN.md): Mixpeek's product code (FeatureSearchStage, the document
service) talks to storage only through VectorStoreProvider; on Cloud that is the MVS shard over gRPC, here it is this
class over the same .mvs files minipeek already writes. As on Cloud, a provider namespace holds every collection's
documents, each carrying collection_id in its payload, and filters are MVS's (must / should / must_not, or
Mixpeek's AND / OR). Search is exact (a matrix product) where the shard runs ANN, so scores agree and the order can
differ only on near ties.

The core methods are implemented: namespaces, upsert, get_by_id, get_many, update_payload, delete, delete_by_filter,
count, search_dense, search_sparse, search_multi (MaxSim), search_bm25, hybrid_search, scroll, scroll_grouped (no aggregations yet), aggregate (count, terms, stats, histogram), batch_update,
enrich, cluster_vectors (k-means), tree_traversal, clone_namespace, the history read from the
.mvs log (get_document_versions, restore_document_version, search_at_timestamp), evict, rehydrate,
get_index_suggestions, the four index calls (exact scans need no index), facet. The others raise
NotImplementedError naming the method,
and land as Mixpeek's e2e reach them through this port.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:  # Mixpeek's own types when its server package is importable (the shared core); the same fields otherwise
    from mvs.mvs_types import (AggregateResult, BatchUpdateResult, ClusterAssignment, ClusterResult, DocumentVersion,
                               TreeNode, TreeResult,
                               EnrichResult, FacetValue, Group,
                               GroupedScrollResult, Point, ScoredPoint, ScrollResult, SearchResult, UpsertResult,
                               VectorQuery)
except Exception:  # noqa: BLE001
    @dataclass
    class Point:  # type: ignore[no-redef]
        id: str
        vectors: dict[str, list[float]] = field(default_factory=dict)
        sparse_vectors: dict = field(default_factory=dict)
        multi_vectors: dict = field(default_factory=dict)
        payload: dict[str, Any] = field(default_factory=dict)
        searchable_at_ms: int = 0
        absent_vectors: dict[str, str] = field(default_factory=dict)

    @dataclass
    class UpsertResult:  # type: ignore[no-redef]
        count: int
        wal_seq: int = 0
        history_id: str = ""
        positions: tuple = ()

    @dataclass(frozen=True)
    class ScoredPoint:  # type: ignore[no-redef]
        id: str
        score: float
        payload: dict[str, Any] = field(default_factory=dict)
        vectors: dict[str, list[float]] | None = None

    @dataclass(frozen=True)
    class SearchResult:  # type: ignore[no-redef]
        results: list = field(default_factory=list)
        total: int = 0
        next_cursor: str | None = None
        diagnostics: dict[str, Any] | None = None

    @dataclass(frozen=True)
    class ScrollResult:  # type: ignore[no-redef]
        documents: list = field(default_factory=list)
        total: int = 0
        next_cursor: str | None = None
        warnings: list = field(default_factory=list)

    @dataclass
    class VectorQuery:  # type: ignore[no-redef]
        index_name: str
        vector: list[float]
        top_k: int = 10
        min_score: float = 0.0

    @dataclass
    class FacetValue:  # type: ignore[no-redef]
        value: str
        count: int

    @dataclass
    class Group:  # type: ignore[no-redef]
        key: str
        count: int
        aggregates: dict[str, Any] = field(default_factory=dict)
        documents: list = field(default_factory=list)

    @dataclass
    class TreeNode:  # type: ignore[no-redef]
        document_id: str
        payload: dict = field(default_factory=dict)
        children: list = field(default_factory=list)

    @dataclass
    class TreeResult:  # type: ignore[no-redef]
        root: Any = None
        nodes_visited: int = 0
        depth_reached: int = 0

    @dataclass
    class DocumentVersion:  # type: ignore[no-redef]
        version: int
        timestamp: Any
        payload_hash: str
        changed_fields: list = field(default_factory=list)

    @dataclass
    class ClusterAssignment:  # type: ignore[no-redef]
        cluster_id: int
        centroid: list
        member_ids: list = field(default_factory=list)
        size: int = 0

    @dataclass
    class ClusterResult:  # type: ignore[no-redef]
        clusters: list = field(default_factory=list)
        iterations: int = 0

    @dataclass
    class BatchUpdateResult:  # type: ignore[no-redef]
        matched: int = 0
        modified: int = 0

    @dataclass
    class EnrichResult:  # type: ignore[no-redef]
        matched: int = 0
        modified: int = 0
        already_tagged: int = 0

    @dataclass
    class AggregateResult:  # type: ignore[no-redef]
        aggregations: dict[str, Any] = field(default_factory=dict)

    @dataclass(frozen=True)
    class GroupedScrollResult:  # type: ignore[no-redef]
        groups: list = field(default_factory=list)
        total_groups: int = 0
        next_cursor: str | None = None


def point_ids(namespace_id: str, document_id: str) -> tuple[str, str]:
    """The two point ids Mixpeek's store keys a document by (shared/utilities/helpers.py NamespacedPointKey):
    uuid5(NAMESPACE_DNS, document_id), the unscoped legacy id, and the namespace-scoped one."""
    import uuid

    return (str(uuid.uuid5(uuid.NAMESPACE_DNS, document_id)),
            str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{namespace_id}\x1f{document_id}")))


SYSTEM = ("_vectors", "_sparse", "_multi")  # vectors are kept beside the payload, never in it


def kind_of(v) -> str:
    """dense, sparse or multi: the format's vector kind of a stored value (Dense, Sparse, Multi)."""
    if isinstance(v, dict):
        return "sparse"
    a = np.asarray(v) if not isinstance(v, np.ndarray) else v
    return "multi" if a.ndim == 2 else "dense"


def _kind(v, want: str):
    return v if v is not None and kind_of(v) == want else None


class LocalVectorStoreProvider:
    """VectorStoreProvider over a minipeek Store. namespace_id is a minipeek namespace id or name."""

    def __init__(self, store=None):
        from .store import Store

        self.store = store or Store()

    # ---- helpers -----------------------------------------------------------------------------------------------
    def _ns(self, namespace_id: str):
        return self.store.namespace(namespace_id)

    def _docs(self, ns) -> list[dict]:
        """Every document, carrying _internal.collection_id as Mixpeek's documents do (minipeek keeps collection_id at
        the top level; Mixpeek's adapter filters on _internal.collection_id)."""
        out = []
        for d in ns.all_documents():
            it = d.get("_internal")
            if not isinstance(it, dict) or it.get("collection_id") != d.get("collection_id"):
                d = {**d, "_internal": {**(it if isinstance(it, dict) else {}), "collection_id": d.get("collection_id")}}
            out.append(d)
        return out

    @staticmethod
    def _payload(d: dict, select: list[str] | None = None) -> dict:
        p = {k: v for k, v in d.items() if k not in SYSTEM}
        if select:
            p = {k: p[k] for k in select if k in p} | {k: p[k] for k in ("document_id", "collection_id") if k in p}
        return p

    @staticmethod
    def _id_map(ns, docs, ids) -> dict[str, str]:
        """document_id -> the form the caller named it by (its document id or either of Mixpeek's point ids)."""
        want = {str(i) for i in ids}
        out = {}
        for d in docs:
            did = d.get("document_id")
            for form in (did, *point_ids(ns.id, did)):
                if form in want:
                    out[did] = form
                    break
        return out

    @staticmethod
    def _filtered(docs, filter_):
        from .filters import matches

        return [d for d in docs if matches(d, filter_)] if filter_ else list(docs)

    def _collection_of(self, ns, payload: dict) -> str:
        cid = payload.get("collection_id")
        if not cid:
            raise ValueError("a point's payload needs collection_id: a provider namespace holds every collection")
        return ns.get("collections", cid)["collection_id"]

    # ---- namespaces ----------------------------------------------------------------------------------------------
    async def create_namespace(self, config, *, internal_id: str = "", **_) -> None:
        nid = getattr(config, "namespace_id", None) or (config.get("namespace_id") if isinstance(config, dict) else config)
        if not await self.namespace_exists(nid, internal_id=internal_id):
            self.store.create_namespace({"namespace_name": nid, **({"namespace_id": nid} if nid.startswith("ns_") else {})})

    async def delete_namespace(self, namespace_id: str, *, internal_id: str = "", **_) -> None:
        self.store.delete_namespace(namespace_id)

    async def namespace_exists(self, namespace_id: str, *, internal_id: str = "", **_) -> bool:
        try:
            self._ns(namespace_id)
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---- documents -----------------------------------------------------------------------------------------------
    async def upsert(self, namespace_id: str, points: list, *, internal_id: str = "", wait: bool = True) -> UpsertResult:
        ns = self._ns(namespace_id)
        by_col: dict[str, list[dict]] = {}
        for p in points:
            row = {**(p.payload or {}), "document_id": str(p.id)}
            # every kind under _vectors, where the format's codec writes it as its own vector kind (Dense, Sparse,
            # Multi) and any format reader finds it; a name holds one kind
            vecs: dict = {}
            if p.vectors:
                vecs.update({k: list(map(float, v)) for k, v in p.vectors.items()})
            if getattr(p, "sparse_vectors", None):
                def _sv(v):  # a SparseVector or its dict form ({"indices", "values"})
                    ind, val = (v["indices"], v["values"]) if isinstance(v, dict) else (v.indices, v.values)
                    return {"indices": [int(i) for i in ind], "values": [float(x) for x in val]}

                vecs.update({k: _sv(v) for k, v in p.sparse_vectors.items()})
            if getattr(p, "multi_vectors", None):
                vecs.update({k: [list(map(float, t)) for t in v] for k, v in p.multi_vectors.items()})
            if vecs:
                row["_vectors"] = vecs
            by_col.setdefault(self._collection_of(ns, row), []).append(row)
        for cid, rows in by_col.items():
            ns.upsert_rows("collections", cid, rows, "document_id")
        return UpsertResult(count=len(points))

    async def get_by_id(self, namespace_id: str, document_id: str, *, internal_id: str = "", with_vectors: bool = False,
                        select: list[str] | None = None, **_):
        got = await self.get_many(namespace_id, [document_id], internal_id=internal_id, with_vectors=with_vectors,
                                  select=select)
        return got[0] if got else None

    async def get_many(self, namespace_id: str, document_ids: list[str], *, internal_id: str = "",
                       with_vectors: bool = False, select: list[str] | None = None, **_) -> list:
        """Points (id, payload, vectors when asked), in the order asked, as the shard's provider returns them
        (mvs/providers/mvs_provider.py; the protocol's dict annotation is not what callers receive)."""
        ns = self._ns(namespace_id)
        docs = self._docs(ns)
        named = self._id_map(ns, docs, document_ids)  # a caller may name a document by a point id, as on Cloud
        found = {}
        for d in docs:
            if d.get("document_id") in named:
                vecs = {k: (v.tolist() if hasattr(v, "tolist") else list(v)) for k, v in (d.get("_vectors") or {}).items()
                        if v is not None} if with_vectors else {}  # list[float], as Point declares, however stored
                form = named[d["document_id"]]
                found[form] = Point(id=form, payload=self._payload(d, select), vectors=vecs)
        return [found[i] for i in map(str, document_ids) if i in found]

    async def update_payload(self, namespace_id: str, document_id: str, payload: dict, *, internal_id: str = "") -> bool:
        ns = self._ns(namespace_id)
        for d in self._docs(ns):
            if d.get("document_id") == document_id:
                cid = d["collection_id"]
                ns.upsert_rows("collections", cid, [{**d, **payload, "document_id": document_id, "collection_id": cid}],
                               "document_id")
                return True
        return False

    async def delete(self, namespace_id: str, document_ids: list[str], *, internal_id: str = "") -> int:
        ns = self._ns(namespace_id)
        gone = {str(i) for i in document_ids}
        n = 0
        for c in ns.list("collections"):
            rows = ns.rows("collections", c["collection_id"])
            keep = [r for r in rows if r.get("document_id") not in gone]
            if len(keep) != len(rows):
                n += len(rows) - len(keep)
                ns.write_rows("collections", c["collection_id"], keep)
        return n

    async def delete_by_filter(self, namespace_id: str, filter_: dict, *, internal_id: str = "") -> int:
        ids = [d["document_id"] for d in self._filtered(self._docs(self._ns(namespace_id)), filter_)]
        return await self.delete(namespace_id, ids, internal_id=internal_id)

    async def count(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                    exact: bool = True) -> int:
        return len(self._filtered(self._docs(self._ns(namespace_id)), filter_))

    # ---- search ----------------------------------------------------------------------------------------------------
    async def search_dense(self, namespace_id: str, index_name: str, query_vector: list[float], *, internal_id: str = "",
                           top_k: int = 10, filter_: dict | None = None, min_score: float = 0.0,
                           select: list[str] | None = None, cursor: str | None = None, expand=None) -> SearchResult:
        pool = [d for d in self._filtered(self._docs(self._ns(namespace_id)), filter_)
                if _kind((d.get("_vectors") or {}).get(index_name), "dense") is not None]
        if not pool:
            return SearchResult(results=[], total=0)
        m = np.asarray([d["_vectors"][index_name] for d in pool], dtype=np.float32)
        q = np.asarray(query_vector, dtype=np.float32)
        m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        sc = m @ (q / max(float(np.linalg.norm(q)), 1e-12))
        order = [i for i in np.argsort(-sc, kind="stable") if sc[i] >= min_score]
        off = int(cursor or 0)
        page = order[off: off + top_k]
        res = [ScoredPoint(id=pool[i]["document_id"], score=float(sc[i]), payload=self._payload(pool[i], select))
               for i in page]
        nxt = str(off + top_k) if off + top_k < len(order) else None
        return SearchResult(results=res, total=len(order), next_cursor=nxt)

    async def search_sparse(self, namespace_id: str, index_name: str, query_indices: list[int],
                            query_values: list[float], *, internal_id: str = "", top_k: int = 10,
                            filter_: dict | None = None) -> SearchResult:
        """Dot product over the indices a document's sparse vector shares with the query (mvs/shard/search/sparse.py);
        documents sharing none are left out."""
        q = dict(zip((int(i) for i in query_indices), (float(v) for v in query_values)))
        hits = []
        for d in self._filtered(self._docs(self._ns(namespace_id)), filter_):
            sv = _kind((d.get("_vectors") or {}).get(index_name), "sparse") or (d.get("_sparse") or {}).get(index_name)
            if not sv:
                continue
            shared = [q[i] * v for i, v in zip(sv["indices"], sv["values"]) if i in q]
            if shared:
                hits.append((sum(shared), d))
        hits.sort(key=lambda x: -x[0])
        return SearchResult(results=[ScoredPoint(id=d["document_id"], score=float(sc), payload=self._payload(d))
                                     for sc, d in hits[:top_k]], total=len(hits))

    async def search_multi(self, namespace_id: str, index_name: str, query_token_vecs: list[list[float]], *,
                           internal_id: str = "", top_k: int = 10, filter_: dict | None = None,
                           candidate_ids: list[str] | None = None, with_payload: bool = True) -> SearchResult:
        """MaxSim (ColBERT-style late interaction), as mvs/shard/indexes/multi_vector.py scores it: query and document
        tokens L2-normalized, each query token's best cosine over the document's tokens, summed. candidate_ids limits
        the answer to those documents."""
        Q = np.asarray(query_token_vecs, dtype=np.float32)
        if Q.ndim != 2 or not len(Q):
            return SearchResult(results=[], total=0)
        Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8)
        ns = self._ns(namespace_id)
        docs = self._filtered(self._docs(ns), filter_)
        # candidates may be document ids or Mixpeek's point ids (the MaxSim stage sends point ids); a hit answers
        # in the form its candidate was named by, so the caller's own id map finds it
        named = self._id_map(ns, docs, candidate_ids) if candidate_ids else None
        hits = []
        for d in docs:
            if named is not None and d["document_id"] not in named:
                continue
            toks = _kind((d.get("_vectors") or {}).get(index_name), "multi")
            if toks is None:
                toks = (d.get("_multi") or {}).get(index_name)  # written before 12-22, beside the vectors
            if toks is None or not len(toks):
                continue
            D = np.asarray(toks, dtype=np.float32)
            D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-8)
            hits.append((float((Q @ D.T).max(axis=1).sum()), d))
        hits.sort(key=lambda x: -x[0])
        return SearchResult(results=[ScoredPoint(id=(named or {}).get(d["document_id"], d["document_id"]), score=sc,
                                                 payload=self._payload(d) if with_payload else {})
                                     for sc, d in hits[:top_k]], total=len(hits))

    async def search_bm25(self, namespace_id: str, index_name: str, query_text: str, *, internal_id: str = "",
                          top_k: int = 10, filter_: dict | None = None) -> SearchResult:
        from .stages_all import _bm25

        pool = self._filtered(self._docs(self._ns(namespace_id)), filter_)
        by_id = {d["document_id"]: d for d in pool}
        hits = sorted(_bm25(pool, query_text, index_name or None), key=lambda x: -x[1])
        return SearchResult(results=[ScoredPoint(id=i, score=float(s), payload=self._payload(by_id[i]))
                                     for i, s in hits[:top_k]], total=len(hits))

    async def hybrid_search(self, namespace_id: str, queries: list, *, internal_id: str = "", fusion: str = "rrf",
                            rrf_k: int = 60, weights: list[float] | None = None, filter_: dict | None = None,
                            top_k: int = 10, expand=None) -> SearchResult:
        lists = [await self.search_dense(namespace_id, q.index_name, q.vector, internal_id=internal_id,
                                         top_k=max(q.top_k, top_k), filter_=filter_, min_score=q.min_score)
                 for q in queries]
        w = weights or [1.0] * len(lists)
        score: dict[str, float] = {}
        payload: dict[str, dict] = {}
        for wi, lst in zip(w, lists):
            for rank, p in enumerate(lst.results):
                add = wi / (rrf_k + rank + 1) if fusion == "rrf" else wi * p.score
                score[p.id] = score.get(p.id, 0.0) + add
                payload[p.id] = p.payload
        best = sorted(score.items(), key=lambda kv: -kv[1])
        return SearchResult(results=[ScoredPoint(id=i, score=s, payload=payload[i]) for i, s in best[:top_k]],
                            total=len(best))

    async def scroll(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                     select: list[str] | None = None, sort: dict[str, str] | None = None, limit: int = 10,
                     cursor: str | None = None, with_vectors: bool = False, **_) -> ScrollResult:
        from .filters import get

        docs = self._filtered(self._docs(self._ns(namespace_id)), filter_)
        for f, direction in reversed(list((sort or {}).items())):
            docs.sort(key=lambda d: (get(d, f) is None, get(d, f) if get(d, f) is not None else 0),
                      reverse=str(direction).lower() == "desc")
        off = int(cursor or 0)
        page = []
        for d in docs[off: off + limit]:
            # the shard's scroll documents carry their point id as `id` beside the fields (the adapter's scroll shim
            # reads doc["id"]); document_id stays for callers that read that
            p = {"id": d.get("document_id"), **self._payload(d, select)}
            if with_vectors:
                p["_vectors"] = d.get("_vectors") or {}
            page.append(p)
        return ScrollResult(documents=page, total=len(docs),
                            next_cursor=str(off + limit) if off + limit < len(docs) else None)

    async def scroll_grouped(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                             group_by=None, aggregations: list | None = None, limit: int = 100,
                             cursor: str | None = None) -> GroupedScrollResult:
        """Documents grouped by one field: each group's key, its document count and its first limit_per_group
        documents (sorted by sort_within_group when given). Aggregations are not computed here yet: a call that asks
        for them is refused rather than answered without them."""
        from .filters import get

        if aggregations:
            raise NotImplementedError("LocalVectorStoreProvider.scroll_grouped: aggregations are not implemented yet")
        f = getattr(group_by, "field", None) or (group_by or {}).get("field")
        per = getattr(group_by, "limit_per_group", None) or (group_by or {}).get("limit_per_group") or 3
        sort = getattr(group_by, "sort_within_group", None) or (group_by or {}).get("sort_within_group") or {}
        groups: dict[str, list[dict]] = {}
        for d in self._filtered(self._docs(self._ns(namespace_id)), filter_):
            v = get(d, f)
            if v is None:
                continue
            groups.setdefault(str(v), []).append(d)
        keys = sorted(groups)
        off = int(cursor or 0)
        out = []
        for k in keys[off: off + limit]:
            docs = groups[k]
            for sf, direction in reversed(list(sort.items())):
                docs = sorted(docs, key=lambda d: (get(d, sf) is None, get(d, sf) if get(d, sf) is not None else 0),
                              reverse=str(direction).lower() == "desc")
            out.append(Group(key=k, count=len(groups[k]), aggregates={},
                             documents=[{"id": d.get("document_id"), **self._payload(d)} for d in docs[:per]]))
        return GroupedScrollResult(groups=out, total_groups=len(keys),
                                   next_cursor=str(off + limit) if off + limit < len(keys) else None)

    async def aggregate(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                        aggregations: list | None = None) -> AggregateResult:
        """As Mixpeek's Python shard computes it (mvs/shard/actor.py aggregate): "count", and per spec a key
        "<type>_<field>": count, terms ({value, count} most common first, list values counted per element, capped at
        size), stats ({count, min, max, avg, sum}, zeros when nothing is numeric) or histogram ({bucket, count} by
        interval, default 10). date_histogram is refused: the reference has no branch for it."""
        from collections import Counter

        from .filters import get

        rows = self._filtered(self._docs(self._ns(namespace_id)), filter_)
        out: dict[str, Any] = {"count": len(rows)}
        for spec in aggregations or []:
            sget = (lambda k, d=None: getattr(spec, k, d)) if not isinstance(spec, dict) else (lambda k, d=None: spec.get(k, d))
            typ = sget("type")
            typ = getattr(typ, "value", typ)
            fld = sget("field")
            key = f"{typ}_{fld}" if fld else typ
            if typ == "count":
                out[key] = len(rows)
            elif typ == "terms":
                c: Counter = Counter()
                for d in rows:
                    v = get(d, fld)
                    if v is not None:
                        for x in (v if isinstance(v, list) else [v]):
                            c[str(x)] += 1
                out[key] = [{"value": v, "count": n} for v, n in c.most_common(sget("size") or 100)]
            elif typ == "stats":
                vals = []
                for d in rows:
                    v = get(d, fld)
                    if v is not None:
                        try:
                            vals.append(float(v))
                        except (TypeError, ValueError):
                            pass
                out[key] = ({"count": len(vals), "min": min(vals), "max": max(vals), "avg": sum(vals) / len(vals),
                             "sum": sum(vals)} if vals else {"count": 0, "min": 0, "max": 0, "avg": 0, "sum": 0})
            elif typ == "histogram":
                interval = sget("interval") or 10
                b: Counter = Counter()
                for d in rows:
                    v = get(d, fld)
                    if v is not None:
                        try:
                            b[int(float(v) // interval) * int(interval)] += 1
                        except (TypeError, ValueError):
                            pass
                out[key] = sorted([{"bucket": k, "count": n} for k, n in b.items()], key=lambda x: x["bucket"])
            else:
                raise NotImplementedError(f"LocalVectorStoreProvider.aggregate: {typ} is not implemented yet")
        return AggregateResult(aggregations=out)

    def _rewrite(self, ns, changed: list[dict]) -> None:
        by: dict[str, list[dict]] = {}
        for d in changed:
            by.setdefault(d["collection_id"], []).append({k: v for k, v in d.items()})
        for cid, rows in by.items():
            ns.upsert_rows("collections", cid, rows, "document_id")

    async def batch_update(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                           operations: list[dict] | None = None) -> BatchUpdateResult:
        """As Mixpeek's Python shard applies it (mvs/shard/actor.py batch_update): each operation {op, field, value}
        with op $set, $inc, $unset, $addToSet or $pull, on every document the filter matches; -> matched, modified."""
        ns = self._ns(namespace_id)
        docs = self._filtered(self._docs(ns), filter_ or {})
        changed = []
        for d in docs:
            u, ch = dict(d), False
            for o in operations or []:
                op, f, v = o.get("op", ""), o.get("field", ""), o.get("value")
                if op == "$set":
                    if u.get(f) != v:
                        u[f], ch = v, True
                elif op == "$inc":
                    try:
                        u[f], ch = float(u.get(f, 0)) + float(v), True
                    except (TypeError, ValueError):
                        pass
                elif op == "$unset":
                    if f in u:
                        del u[f]
                        ch = True
                elif op == "$addToSet":
                    cur = u.get(f, [])
                    cur = list(cur) if isinstance(cur, list) else [cur]
                    if v not in cur:
                        u[f], ch = cur + [v], True
                elif op == "$pull":
                    cur = u.get(f, [])
                    if isinstance(cur, list) and v in cur:
                        u[f], ch = [x for x in cur if x != v], True
            if ch:
                changed.append(u)
        self._rewrite(ns, changed)
        return BatchUpdateResult(matched=len(docs), modified=len(changed))

    async def enrich(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                     set_fields: dict | None = None) -> EnrichResult:
        """Merge set_fields into every document the filter matches; a document that already carries them all is
        counted as already_tagged and left alone (mvs/shard/actor.py enrich)."""
        ns = self._ns(namespace_id)
        docs = self._filtered(self._docs(ns), filter_ or {})
        sf = set_fields or {}
        changed, already = [], 0
        for d in docs:
            if all(d.get(k) == v for k, v in sf.items()):
                already += 1
                continue
            changed.append({**d, **sf})
        self._rewrite(ns, changed)
        return EnrichResult(matched=len(docs), modified=len(changed), already_tagged=already)

    async def cluster_vectors(self, namespace_id: str, *, internal_id: str = "", filter_: dict | None = None,
                              algorithm: str = "kmeans", vector_field: str = "text_embedding", k: int = 10,
                              max_iterations: int = 50) -> ClusterResult:
        """k-means over one vector index, as Mixpeek's Python shard does it (mvs/shard/actor.py cluster_vectors):
        fewer vectors than k gives one cluster per vector; otherwise k-means and an assignment, with Mixpeek's own
        mvs.kmeans when it is importable and minipeek's otherwise. iterations reports max_iterations, as the shard
        does."""
        if algorithm != "kmeans":
            raise NotImplementedError(f"LocalVectorStoreProvider.cluster_vectors: {algorithm} is not implemented")
        docs = [d for d in self._filtered(self._docs(self._ns(namespace_id)), filter_)
                if (d.get("_vectors") or {}).get(vector_field) is not None]
        ids = [d["document_id"] for d in docs]
        vecs = [np.asarray(d["_vectors"][vector_field], dtype=np.float32) for d in docs]
        if len(vecs) < k:
            return ClusterResult(clusters=[ClusterAssignment(cluster_id=i, centroid=vecs[i].tolist(), member_ids=[ids[i]],
                                                             size=1) for i in range(len(vecs))], iterations=0)
        mat = np.vstack(vecs)
        try:
            from mvs.kmeans import assign_clusters
            from mvs.kmeans import kmeans as mx_kmeans

            centroids = mx_kmeans(mat, k, max_iter=max_iterations)
            labels = assign_clusters(mat, centroids)
        except Exception:  # noqa: BLE001 - no Mixpeek here: minipeek's k-means++ and Lloyd
            from .service import kmeans as mp_kmeans

            labels, centroids = mp_kmeans(mat, k, max_iterations)
        out = []
        for cid in range(k):
            members = [ids[i] for i in range(len(ids)) if labels[i] == cid]
            out.append(ClusterAssignment(cluster_id=cid, centroid=np.asarray(centroids[cid]).tolist(), member_ids=members,
                                         size=len(members)))
        return ClusterResult(clusters=out, iterations=max_iterations)

    async def tree_traversal(self, namespace_id: str, *, internal_id: str = "", root_id: str | None = None,
                             root_document_id: str | None = None, parent_field: str = "parent_document_id",
                             children_field: str | None = None, max_depth: int = 10, filter_expr: dict | None = None,
                             filter_: dict | None = None, select_fields: list[str] | None = None,
                             include_payload: bool = True, **_) -> TreeResult:
        """The tree under a root document, as Mixpeek's shard walks it (mvs/shard/actor.py tree_traversal): a node's
        children are the ids in its children_field, or, when it has none, the documents whose parent_field names it
        (the protocol's form); each document is visited once, to max_depth, and one the filter rejects ends its
        branch. Keyword names are Cloud's provider's (root_id, filter_expr, select_fields), with the protocol's
        (root_document_id, filter_) accepted too."""
        from .filters import get

        root_id = root_id or root_document_id
        flt = filter_expr or filter_
        docs = self._docs(self._ns(namespace_id))
        by_id = {d["document_id"]: d for d in docs}
        kids_of: dict[str, list[str]] = {}
        for d in docs:
            par = get(d, parent_field) if parent_field else None
            if par is not None:
                kids_of.setdefault(str(par), []).append(d["document_id"])
        visited: set[str] = set()
        depth_seen = [0]
        kept = [0]  # nodes in the tree, as the shard counts them (a filtered-out document is not one)

        def walk(pid: str, depth: int):
            if pid in visited or depth > max_depth:
                return None
            visited.add(pid)
            d = by_id.get(pid)
            if d is None or (flt and not self._filtered([d], flt)):
                return None
            depth_seen[0] = max(depth_seen[0], depth)
            own = get(d, children_field) if children_field else None
            child_ids = [str(c) for c in own] if isinstance(own, list) else kids_of.get(pid, [])
            children = [c for c in (walk(cid, depth + 1) for cid in child_ids) if c]
            pay = self._payload(d, select_fields) if include_payload else {}
            kept[0] += 1
            return TreeNode(document_id=pid, payload=pay, children=children)

        root = walk(str(root_id), 0) if root_id else None
        return TreeResult(root=root, nodes_visited=kept[0], depth_reached=depth_seen[0] if root else 0)

    # ---- history: the .mvs write-ahead log keeps every commit, with its time and the records it wrote -------------
    def _commits(self, ns):
        return list(ns.plane.read(ns.id))

    async def get_document_versions(self, namespace_id: str, point_id: str, *, internal_id: str = "") -> list:
        """One version per commit that wrote the document, oldest first, with Mixpeek's DocumentVersion fields
        (changed_fields as Cloud fills them: the keys of that version's payload)."""
        import hashlib
        from datetime import datetime, timezone

        out = []
        for c in self._commits(self._ns(namespace_id)):
            for op in c["ops"]:
                if op[0] == "upsert" and op[1] == point_id:
                    pay = op[3] or {}
                    out.append(DocumentVersion(version=len(out) + 1,
                                               timestamp=datetime.fromtimestamp(c["created_ms"] / 1000, timezone.utc),
                                               payload_hash=hashlib.sha256(repr(sorted(pay.items())).encode()).hexdigest()[:16],
                                               changed_fields=list(pay.keys())))
        return out

    async def restore_document_version(self, namespace_id: str, point_id: str, version: int, *,
                                       internal_id: str = "") -> bool:
        """Write version `version` (1-based, as get_document_versions numbers them) back as the document's current
        record, vectors included."""
        ns = self._ns(namespace_id)
        n, found = 0, None
        for c in self._commits(ns):
            for op in c["ops"]:
                if op[0] == "upsert" and op[1] == point_id:
                    n += 1
                    if n == version:
                        found = op
        if found is None:
            return False
        row = {**(found[3] or {}), "document_id": point_id}
        if found[2]:
            row["_vectors"] = {k: (list(v.values())[0] if isinstance(v, dict) else v) for k, v in found[2].items()}
        cid = self._collection_of(ns, row)
        ns.upsert_rows("collections", cid, [row], "document_id")
        return True

    async def search_at_timestamp(self, namespace_id: str, *, internal_id: str = "", vector: list[float],
                                  timestamp: str, top_k: int = 10) -> SearchResult:
        """The namespace as it was at `timestamp` (ISO 8601): the log replayed through the last commit at or before
        it, then a dense search. The protocol names no index, so the namespace must hold one dense vector index."""
        from datetime import datetime

        from . import mvs as local

        ns = self._ns(namespace_id)
        cut = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() * 1000
        points: dict = {}
        for c in self._commits(ns):
            if c["created_ms"] > cut:
                break
            for op in c["ops"]:
                local.apply(points, op)
        rows = []
        for pid, p in points.items():
            pay = p.get("payload") or {}
            if not pay.get("collection_id"):
                continue  # a bucket's object, not a document
            vecs = {k: (list(v.values())[0] if isinstance(v, dict) else v) for k, v in (p.get("vectors") or {}).items()}
            rows.append({**pay, "document_id": pid, "_vectors": vecs})
        names = sorted({k for r in rows for k in r["_vectors"]})
        if len(names) != 1:
            raise ValueError(f"search_at_timestamp needs one dense vector index; the namespace had {names or 'none'}")
        pool = [r for r in rows if r["_vectors"].get(names[0]) is not None]
        m = np.asarray([r["_vectors"][names[0]] for r in pool], dtype=np.float32)
        q = np.asarray(vector, dtype=np.float32)
        sc = (m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)) @ (q / max(float(np.linalg.norm(q)), 1e-12))
        order = np.argsort(-sc, kind="stable")[:top_k]
        return SearchResult(results=[ScoredPoint(id=pool[i]["document_id"], score=float(sc[i]), payload=self._payload(pool[i]))
                                     for i in order], total=len(pool))

    async def evict(self, namespace_id: str, *, internal_id: str = "") -> bool:
        """Drop the namespace's in-memory copy; the next read loads it from its .mvs files again."""
        ns = self._ns(namespace_id)
        self.store._ns.pop(ns.id, None)
        return True

    async def rehydrate(self, namespace_id: str, *, internal_id: str = "") -> bool:
        self._ns(namespace_id)
        return True

    async def get_index_suggestions(self, namespace_id: str, *, internal_id: str = "") -> list:
        """Mixpeek's IndexAdvisor suggests payload indexes for slow filtered reads; every read here is an exact scan
        with nothing an index would change, so there is never a suggestion."""
        self._ns(namespace_id)
        return []

    async def clone_namespace(self, source_namespace_id: str, target_namespace_id: str, *, internal_id: str = "",
                              include_vectors: bool = True) -> bool:
        """A copy of the namespace under a new name: every resource record (same ids, so references hold) and every
        document, with its vectors unless include_vectors is false. Mixpeek clones from an object-storage snapshot;
        here it is a copy of the .mvs rows."""
        from .store import RESOURCE_KINDS

        src = self._ns(source_namespace_id)
        if await self.namespace_exists(target_namespace_id):
            raise ValueError(f"namespace '{target_namespace_id}' already exists")
        await self.create_namespace(target_namespace_id)
        dst = self._ns(target_namespace_id)
        for kind in RESOURCE_KINDS:
            for rec in src.list(kind):
                dst.put(kind, dict(rec))
        for kind in ("buckets", "collections"):
            idf = "bucket_id" if kind == "buckets" else "collection_id"
            for rec in src.list(kind):
                rows = src.rows(kind, rec[idf])
                if not include_vectors:
                    rows = [{k: v for k, v in r.items() if k != "_vectors"} for r in rows]
                dst.write_rows(kind, rec[idf], rows)
        return True

    # Indexes: this store answers every filter and search by an exact scan, so there is no index to build or drop;
    # the calls succeed and the results are the same with or without one.
    async def create_payload_index(self, namespace_id: str, field: str, index_type=None, *, internal_id: str = "",
                                   **_) -> bool:
        return True

    async def drop_payload_index(self, namespace_id: str, field: str, *, internal_id: str = "") -> bool:
        return True

    async def create_text_index(self, namespace_id: str, fields: list[str], *, internal_id: str = "") -> bool:
        return True

    async def drop_text_index(self, namespace_id: str, field: str, *, internal_id: str = "") -> bool:
        return True

    async def facet(self, namespace_id: str, field_name: str, *, internal_id: str = "", filter_: dict | None = None,
                    limit: int = 100) -> list:
        from collections import Counter

        from .filters import values_at

        c: Counter = Counter()
        for d in self._filtered(self._docs(self._ns(namespace_id)), filter_):
            for v in values_at(d, field_name):
                if v is not None:
                    c[str(v)] += 1
        return [FacetValue(value=v, count=n) for v, n in c.most_common(limit)]

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        async def missing(*_a, **_k):
            raise NotImplementedError(f"LocalVectorStoreProvider.{name} is not implemented yet (minipeek "
                                      "mvs_provider.py lists the implemented core)")

        return missing
