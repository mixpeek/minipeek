"""Everything minipeek does, behind the same names and shapes as the Mixpeek API. The HTTP server and the Python
client both call this; nothing here knows about HTTP."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import uuid

import copy
import functools
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import platform_events
from . import catalog, declared, embed, events, extract
from . import transform as built
from . import execute_report as report
from .filters import get, matches
from .stages import STAGES, Ctx, StageError, render, stage_filter
from .store import SYSTEM, Conflict, Namespace, NotFound, Store, new_id

BLOB_TYPES = {"video", "image", "audio", "pdf", "document", "file", "gif"}


def planner_served(routing):
    from .planner import served_fields

    return served_fields(routing)


# bucket schema types an object may carry as a blob; a required field of another type sent as a blob is refused
BLOB_FIELD_TYPES = frozenset({"text", "image", "audio", "video", "pdf", "excel"})



_NS_LOCKS: dict = {}
_NS_LOCKS_GUARD = __import__("threading").Lock()


def _ns_lock(store, ns_id: str):
    """One re-entrant lock per namespace of a store, shared by every Service on that store."""
    import threading

    key = (str(getattr(store, "root", id(store))), ns_id)
    with _NS_LOCKS_GUARD:
        return _NS_LOCKS.setdefault(key, threading.RLock())

def _vector_at(d: dict, path: str | None):
    """A document's stored vector by name. Mixpeek names a vector after its extractor (text_extractor_v1_embedding)
    and minipeek after the model output (docs/PARITY.md); a name minipeek does not hold resolves to the document's
    one vector, when it has exactly one."""
    vs = d.get("_vectors") or {}
    if path in vs:
        return vs[path]
    return next(iter(vs.values())) if len(vs) == 1 else None

class ApiError(Exception):
    def __init__(self, status: int, message: str, **detail):
        super().__init__(message)
        self.status, self.message, self.detail = status, message, detail


# Mixpeek's error envelope (shared/errors/contract.py): every error names its type, a stable code and the code's
# entry on the errors page, plus details. The type is the APIError subclass Mixpeek raises for the status.
ERROR_TYPES = {400: "BadRequestError", 401: "AuthenticationError", 402: "PaymentRequiredError", 403: "ForbiddenError",
               404: "NotFoundError", 409: "ConflictError", 422: "ValidationError", 429: "TooManyRequestsError",
               500: "InternalServerError", 501: "NotImplementedError", 502: "BadGatewayError",
               503: "ServiceUnavailableError", 504: "TimeoutError"}
ERRORS_DOC = "https://mixpeek.com/docs/resources/errors"


def error_envelope(status: int, message: str, **extra) -> dict:
    """{success, status, error: {message, type, code, help_url, details, ...}} as Mixpeek answers an error."""
    import re

    err: dict = {"message": message, **extra}
    err.setdefault("type", ERROR_TYPES.get(status, "InternalServerError" if status >= 500 else "BadRequestError"))
    if not isinstance(err.get("details"), dict):
        err["details"] = {}
    if not err.get("code"):
        named = err["details"].get("error_code")
        err["code"] = named if isinstance(named, str) and named else re.sub(r"(?<!^)(?=[A-Z])", "_", err["type"]).lower()
    err.setdefault("help_url", f"{ERRORS_DOC}#{err['code'].replace('_', '-')}")
    return {"success": False, "status": status, "error": err}


def now() -> float:
    return time.time()


def _iso_ts(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        from datetime import datetime, timezone

        return datetime.fromtimestamp(v, timezone.utc).isoformat()
    return v


URL_SCHEMES = ("http://", "https://", "s3://", "gs://", "file://")


def bucket_collection_id(bucket_id: str) -> str:
    """The id of a bucket's system collection (mvs_bucket_<bucket_id>, where its objects are points), in the shape of
    Mixpeek's collection ids."""
    return "col_" + hashlib.sha256((SYSTEM + bucket_id).encode()).hexdigest()[:10]


def blob_view(bl: dict, object_id: str = "") -> dict:
    """A stored blob as Mixpeek's BlobModel answers it: blob_id, property, key_prefix, type, properties and details.
    Mixpeek merges a blob's data into properties: a URL under `url`, any other scalar under `value`, a dict as given
    (BlobModel.from_create_request); an upload's file under `url`. minipeek keeps `data` in storage for extraction."""
    data = bl.get("data")
    props = bl.get("properties")
    if props is None:
        props = data if isinstance(data, dict) else {"url" if isinstance(data, str) and data.startswith(URL_SCHEMES)
                                                     else "value": data}
    bid = bl.get("blob_id") or "blob_" + hashlib.sha256(f"{object_id}/{bl.get('property')}".encode()).hexdigest()[:24]
    return {"blob_id": bid, "property": bl.get("property"), "key_prefix": bl.get("key_prefix"), "type": bl.get("type"),
            "properties": props, "presigned_url": bl.get("presigned_url"),
            "details": bl.get("details") or {"filename": None, "size_bytes": None, "mime_type": None, "hash": None}}


def page_info(total: int | None, offset: int = 0, limit: int | None = None, next_cursor: str | None = None) -> dict:
    """Mixpeek's PaginationResponse (parse_pagination): page from the offset (1 when no page size applies),
    page_size the limit the route applied (null when it applied none), next_cursor, and total with total_pages only
    when the route counted. next_page and previous_page are deprecated and always null."""
    out = {"total": total, "page": offset // limit + 1 if limit else 1, "page_size": limit, "total_pages": None,
           "next_page": None, "previous_page": None, "next_cursor": next_cursor}
    if total is not None and limit:
        out["total_pages"] = -(-total // limit)
    return out


def _counted(body: dict) -> bool:
    """Mixpeek counts a document list (pagination.total) only when the request sets include_total."""
    return str(body.get("include_total") or (body.get("pagination") or {}).get("include_total")).lower() == "true"


#: The fields Mixpeek's document list keeps whatever `select` names (services._filter_document_fields).
SELECT_ALWAYS = ("document_id", "_id", "collection_id")


def select_fields(doc: dict, select: list[str] | None) -> dict:
    """A listed document trimmed to `select`, as Mixpeek's _filter_document_fields trims it: the system ids always,
    then each selected path. A dotted path is copied into the same nesting (metadata.row.urls answers
    {"metadata": {"row": {"urls": ...}}}), a path the document lacks or whose value is null is left out, and "*"
    anywhere in the list keeps the whole document. No select (or an empty one) keeps everything."""
    if not select or "*" in select:
        return doc
    # the vectors return_vectors asked for survive a select too (_select_keep_fields)
    out = {k: doc[k] for k in (*SELECT_ALWAYS, "_vectors") if k in doc}
    # Mixpeek re-validates the trimmed document as DocumentModel, whose list fields default to empty: document_blobs
    # and edges answer [] unless select names them
    out.update({"document_blobs": [], "edges": []})
    for field in select:
        parts = str(field).split(".")
        cur: Any = doc
        for part in parts:
            cur = cur[part] if isinstance(cur, dict) and part in cur else None
            if cur is None:
                break
        if cur is None:
            continue
        target = out
        for part in parts[:-1]:
            if part not in target:
                target[part] = {}
            elif not isinstance(target[part], dict):
                break
            target = target[part]
        else:
            target[parts[-1]] = copy.deepcopy(cur)
    return out


def _page_request(body: dict) -> dict | None:
    """An execute's `pagination`, as Mixpeek's PipelineExecutionRequest takes it: cursor ({method, limit, cursor},
    limit 1 to 500, default 10; the cursor is the base64 JSON of {execution_id, stage, offset, timestamp}) or
    offset ({method, page_size, page_number}). None when the call sends none, which keeps `limit` as it was."""
    p = body.get("pagination")
    if not isinstance(p, dict) or not p:
        return None
    method = str(p.get("method") or "cursor")
    if method == "offset":
        size, number = int(p.get("page_size") or 10), int(p.get("page_number") or 1)
        if not 1 <= size <= 500 or number < 1:
            raise ApiError(422, "pagination: page_size is 1 to 500 and page_number is 1 or more")
        return {"method": "offset", "size": size, "number": number, "offset": (number - 1) * size}
    if method != "cursor":
        raise ApiError(422, f"pagination method '{method}' is not available here; use cursor or offset")
    size = int(p.get("limit") or 10)
    if not 1 <= size <= 500:
        raise ApiError(422, "pagination: limit is 1 to 500")
    offset = 0
    if p.get("cursor"):
        import base64

        try:
            offset = int(json.loads(base64.urlsafe_b64decode(str(p["cursor"]).encode()).decode())["offset"])
        except Exception:  # noqa: BLE001
            raise ApiError(422, "pagination: the cursor is not one this API returned") from None
    return {"method": "cursor", "size": size, "offset": offset}


def _page_answer(page_of: dict, returned: int, total: int, execution_id: str, last_stage: str) -> dict:
    """The pagination block Mixpeek's _slice_page answers for the page `page_of` asked for."""
    nxt = page_of["offset"] + page_of["size"]
    if page_of["method"] == "offset":
        return {"method": "offset", "page_number": page_of["number"], "page_size": page_of["size"],
                "returned": returned, "total": total, "has_next": nxt < total}
    cursor = None
    if nxt < total:
        import base64
        from datetime import datetime, timezone

        raw = json.dumps({"execution_id": execution_id, "stage": last_stage, "offset": nxt,
                          "timestamp": datetime.now(timezone.utc).isoformat()}, separators=(",", ":"))
        cursor = base64.urlsafe_b64encode(raw.encode()).decode()
    return {"method": "cursor", "limit": page_of["size"], "returned": returned, "total": total, "cursor": cursor,
            "has_next": nxt < total}


def _listed(doc: dict, vectors: bool) -> dict:
    """A listed document: without return_vectors, Cloud's list names the vectors each document holds under _vectors
    ([] when it holds none), with or without a select."""
    out = public(doc, vectors)
    if not vectors:
        out["_vectors"] = sorted((doc.get("_vectors") or {}).keys())
    return out


def doc_page(results: list[dict], total: int | None, off: int, lim: int, **extra) -> dict:
    """Mixpeek's ListDocumentsResponse: total_documents and stats.total_documents are the count, null unless the
    request set include_total, and avg_blobs_per_document is source_blobs per document on the page."""
    blobs = sum(len(d.get("source_blobs") or []) for d in results)
    return {"results": results, "pagination": page_info(total, off, lim), "total_documents": total,
            "stats": {"total_documents": total, "avg_blobs_per_document": blobs / len(results) if results else 0.0,
                      "total_groups": None, "avg_documents_per_group": None}, **extra}


def _evidence_time(doc: dict, name: str) -> float | None:
    for key in (name, f"{name}_s", f"{name.split('_')[0]}_s"):
        v = doc.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _evidence_span(doc: dict) -> dict | None:
    start, end = _evidence_time(doc, "start_time"), _evidence_time(doc, "end_time")
    return None if start is None or end is None or end < start else {"start_s": round(start, 3), "end_s": round(end, 3)}


def evidence_of(doc: dict) -> list[dict]:
    """Mixpeek's evidence_of (shared/retrievers/evidence.py): the pieces a stage recorded, each with its span on the
    returned document's timeline (kept when the stage gave one), else the document as its own piece (relation
    self, its score and span)."""
    recorded = doc.get("_evidence")
    if isinstance(recorded, list) and recorded:
        return [e if not isinstance(e, dict) or "span" in e else {**e, "span": _evidence_span(e)} for e in recorded]
    return [{"relation": "self", "document_id": doc.get("document_id"), "collection_id": doc.get("collection_id"),
             "score": doc.get("score"), "span": _evidence_span(doc)}]


ROOT_LINEAGE = ("root_object_id", "source_object_id", "source_document_id")

#: The organization id Mixpeek writes as _internal.internal_id; minipeek has one tenant, which it calls local.
LOCAL_INTERNAL_ID = "local"


def object_content_hash(blobs: list[dict], key_prefix: str | None) -> str | None:
    """An object's content address, as Mixpeek's create_object derives it: from the blobs' bytes when every blob
    carries them in the request (a checksum, or inline text: utils.derive_object_content_hash), else the structural
    hash of the request, each blob's property, key_prefix, type and data (utils.generate_object_hash). Every document
    made from the object carries it as _internal.content_hash."""
    if not blobs:
        return None
    per = []
    for bl in blobs:
        data = bl.get("data")
        if bl.get("checksum"):
            per.append(str(bl["checksum"]))
        elif bl.get("type") == "text" and isinstance(data, str) and not data.startswith(URL_SCHEMES):
            per.append("sha256:" + hashlib.sha256(data.encode("utf-8")).hexdigest())
        else:
            per = None
            break
    if per:
        return hashlib.sha256(":".join(sorted(per)).encode("utf-8")).hexdigest()
    hashes = sorted(hashlib.sha256(json.dumps({"property": bl.get("property"), "key_prefix": bl.get("key_prefix"),
                                               "type": bl.get("type"), "data": bl.get("data")}, sort_keys=True,
                                              default=str).encode("utf-8")).hexdigest() for bl in blobs)
    return hashlib.sha256(json.dumps({"key_prefix": key_prefix, "blobs": hashes}, sort_keys=True).encode("utf-8")).hexdigest()


def public(doc: dict, vectors: bool = False, retrieval: bool = False) -> dict:
    """A document as the API returns it: _vectors only when asked, and _internal's times as ISO strings, as Mixpeek's
    InternalPayloadModel declares them (minipeek stores epoch seconds). A document read (DocumentResponse) keeps its
    lineage in _internal.lineage alone, with its blob references (document_blobs) at the root and in _internal; a
    retrieved document carries root_object_id at the root and no _internal, as Mixpeek's execute answers it.
    minipeek keeps the root copies in storage for its filters and stages, and the embedder that made the document
    under _internal.embedder, answered as provenance.model."""
    drop = ("_vectors", "source_object_id", "source_document_id", "_internal") if retrieval else ("_vectors", *ROOT_LINEAGE)
    drop = (*drop, "_content_hash")  # a bucket object's content address, kept for the documents made from it
    out = {k: v for k, v in doc.items() if k not in drop}
    it = out.get("_internal")
    if isinstance(it, dict):
        it = out["_internal"] = {k: v for k, v in it.items() if k != "embedder"}
        for k in ("created_at", "updated_at"):
            if isinstance(it.get(k), (int, float)):
                it[k] = _iso_ts(it[k])
    if not retrieval:
        out.setdefault("document_blobs", copy.deepcopy((it if isinstance(it, dict) else {}).get("document_blobs") or []))
        out.setdefault("edges", [])  # DocumentResponse.edges: the document's typed edges, empty when it has none
    if vectors and doc.get("_vectors"):
        out["_vectors"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in doc["_vectors"].items()}
    return out


#: Parameters a stage renders itself, per document, as Mixpeek's executor DEFERRED_TEMPLATE_PARAMS (and _BY_STAGE).
DEFERRED_PARAMS = ("retriever_config", "template", "prompt", "criteria", "document_template")
DEFERRED_PARAMS_BY_STAGE = {"external_web_search": ("query",), "sql_lookup": ("parameters", "when", "query"),
                            "document_enrich": ("retriever_inputs",), "api_call": ("url", "headers", "body", "when"),
                            "agentic_enrich": ("system_prompt",)}


def gather_config(g) -> dict:
    """A collection source's gather: {by: root_object_id | source_document_id, as: the list's field (pieces),
    fields: the piece fields kept (all when none), order_by: start_time}. Anything else is refused."""
    g = {"as": "pieces"} if g is True else dict(g or {})
    extra = sorted(set(g) - {"by", "as", "fields", "order_by"})
    if extra:
        raise ApiError(422, f"source.gather: unknown field(s) {', '.join(extra)}; it takes by, as, fields, order_by")
    by = g.get("by", "root_object_id")
    if by not in ("root_object_id", "source_document_id"):
        raise ApiError(422, "source.gather.by is root_object_id (one row per file) or source_document_id (per parent)")
    name = g.get("as", "pieces")
    if not isinstance(name, str) or not name.isidentifier():
        raise ApiError(422, "source.gather.as is the field name the pieces go under")
    fields = g.get("fields") or []
    if not isinstance(fields, list) or not all(isinstance(f, str) and f for f in fields):
        raise ApiError(422, "source.gather.fields is a list of field names")
    return {"by": by, "as": name, "fields": list(fields), "order_by": str(g.get("order_by") or "start_time")}


class Service:
    def __init__(self, store: Store | None = None):
        self.store = store or Store()
        self._declared: set[str] = set()  # namespaces whose manifest extractors this process has registered

    # ---- namespaces -----------------------------------------------------------------------------------------
    def ns(self, ident: str | None) -> Namespace:
        if not ident:
            raise ApiError(400, "no namespace: send the X-Namespace header (a namespace name or id)")
        try:
            ns = self.store.namespace(ident)
        except NotFound as e:
            raise ApiError(404, str(e)) from None
        if ns.id not in self._declared:
            # a manifest's extractors: and deployed models live on the namespace, so a new process runs them again
            self._declared.add(ns.id)
            if ns.record.get("extractors"):
                from .manifest import declare_extractors

                declare_extractors(ns.record["extractors"])
            if ns.list("models"):
                from . import models_registry

                models_registry.redeploy_all(ns)
        return ns

    def create_namespace(self, body: dict) -> dict:
        rec = {"namespace_name": body["namespace_name"], "description": body.get("description"),
               "feature_extractors": body.get("feature_extractors") or [], "payload_indexes": body.get("payload_indexes") or [],
               "mode": body.get("mode") or "managed", "created_at": now(),
               **({"_mode_set": True} if body.get("mode") else {})}
        if body.get("namespace_id"):
            rec["namespace_id"] = body["namespace_id"]
        try:
            out = self.store.create_namespace(rec).record
            events.emit("resource", rec["namespace_name"], action="created", type="namespace", name=rec["namespace_name"])
            return out
        except Conflict as e:
            raise ApiError(409, str(e)) from None

    # ---- buckets and objects --------------------------------------------------------------------------------
    def create_bucket(self, ns: Namespace, body: dict) -> dict:
        rec = {"bucket_name": body["bucket_name"], "description": body.get("description"),
               "bucket_schema": body.get("bucket_schema") or body.get("schema") or {"properties": {}},
               "unique_key": body.get("unique_key"), "metadata": body.get("metadata") or {}, "created_at": now(),
               **({"source_adapter": body["source_adapter"]} if body.get("source_adapter") else {})}
        try:
            rec = ns.put("buckets", rec)
            events.emit("resource", ns.name, action="created", type="bucket", name=rec["bucket_name"])
        except Conflict as e:
            raise ApiError(409, str(e)) from None
        ns.write_rows("buckets", rec["bucket_id"], [])
        return rec

    def _schema_types(self, bucket: dict) -> dict[str, str]:
        props = (bucket.get("bucket_schema") or {}).get("properties") or {}
        return {k: (v.get("type") if isinstance(v, dict) else str(v)) for k, v in props.items()}

    def _object(self, b: dict, body: dict, ns: Namespace | None = None) -> dict:
        fields: dict[str, Any] = {}
        blobs = []
        types = self._schema_types(b)
        for bl in body.get("blobs") or []:
            prop, data, extra = bl["property"], bl.get("data"), {}
            details = {"filename": None, "size_bytes": None, "mime_type": None, "hash": bl.get("checksum")}
            if bl.get("upload_id"):  # Mixpeek's upload reference: the uploaded file, its details from the upload
                from . import uploads

                up = uploads.get(ns, bl["upload_id"]) if ns is not None else {}
                if not up.get("local_path"):
                    raise ApiError(422, f"upload '{bl['upload_id']}' has no file yet: PUT it to presigned_url first")
                data = Path(up["local_path"]).read_text(errors="replace") if up.get("blob_type") == "text" \
                    else up["local_path"]
                extra["properties"] = {"url": Path(up["local_path"]).resolve().as_uri()}  # minipeek's store, as a URL
                details.update({"filename": up.get("filename"), "size_bytes": up.get("file_size_bytes"),
                                "mime_type": up.get("content_type")})
            elif isinstance(data, dict):
                details.update({"size_bytes": data.get("size"), "mime_type": data.get("mime_type")})
                if "url" in data:
                    data = data["url"]
            if bl.get("metadata"):
                extra["properties"] = {**(extra.get("properties") or blob_view({"data": data})["properties"]), **bl["metadata"]}
            fields[prop] = data
            blobs.append({"blob_id": f"blob_{secrets.token_hex(12)}", "property": prop, "key_prefix": bl.get("key_prefix"),
                          "type": bl.get("type") or self._schema_types(b).get(prop), "data": data, "details": details,
                          **extra})
        for k, v in body.items():  # flat fields beside the blobs, as a manifest seed writes them
            if k not in ("blobs", "key_prefix", "skip_duplicates", "canonicalize_source", "force_remirror", "provenance",
                         "edges", "idempotency_key", "metadata") and not isinstance(v, (type(None),)):
                fields.setdefault(k, v)
        props = (b.get("bucket_schema") or {}).get("properties") or {}
        sent_as_blob = {bl.get("property") for bl in body.get("blobs") or []}
        for prop, t in types.items():  # Mixpeek's _scalar_field_sent_as_blob, word for word
            if (isinstance(props.get(prop), dict) and props[prop].get("required") and prop not in body
                    and prop in sent_as_blob and t not in BLOB_FIELD_TYPES):
                raise ApiError(422, f"Field '{prop}' is declared as type '{t}' in the bucket schema, so send it at the "
                                    f"root of the object (for example {{\"{prop}\": ...}}), not in the blobs array. "
                                    "Only fields of type text, image, audio, video, pdf or excel are uploaded as "
                                    f"blobs; declare '{prop}' as type 'text' to upload it as a blob.")
        for prop in types:
            if isinstance(props.get(prop), dict) and props[prop].get("required") and prop not in fields:
                raise ApiError(422, f"object is missing required property '{prop}' of bucket {b['bucket_name']}")
        hashed = []
        for bl, kept in zip(body.get("blobs") or [], blobs):
            # an upload is answered by reference to the stored file, as Mixpeek's confirm creates its object
            data = {"url": kept["properties"]["url"]} if bl.get("upload_id") else bl.get("data")
            hashed.append({**bl, "data": data})
        return {"object_id": new_id("objects"), "bucket_id": b["bucket_id"], "key_prefix": body.get("key_prefix"), **fields, "blobs": blobs,
                "edges": body.get("edges") or [], "metadata": body.get("metadata") or {}, "created_at": now(),
                "_content_hash": object_content_hash(hashed, body.get("key_prefix"))}

    def create_object(self, ns: Namespace, bucket_ident: str, body: dict) -> dict:
        return self.create_objects(ns, bucket_ident, [body])[0]

    def create_objects(self, ns: Namespace, bucket_ident: str, bodies: list[dict]) -> list[dict]:
        """Many objects in one write: the unique key is indexed once, not scanned per object."""
        b = self._get(ns, "buckets", bucket_ident)
        uk = (b.get("unique_key") or {}).get("fields")
        index = {}
        if uk:
            for r in ns.rows("buckets", b["bucket_id"]):
                index[tuple(json.dumps(r.get(f), sort_keys=True, default=str) for f in uk)] = r
        out, write = [], []
        for body in bodies:
            obj = self._object(b, body, ns)
            if uk:
                key = tuple(json.dumps(obj.get(f), sort_keys=True, default=str) for f in uk)
                same = index.get(key)
                if same is not None:
                    if body.get("skip_duplicates"):
                        out.append(same)
                        continue
                    obj["object_id"] = same["object_id"]
                index[key] = obj
            out.append(obj)
            write.append(obj)
        if write:
            ns.upsert_rows("buckets", b["bucket_id"], write, "object_id")
            for o in write:  # Mixpeek's three, in its order: the object's point in the bucket's system collection,
                # the object, and the bucket's ingest as an execution
                point = "doc_" + hashlib.sha1(o["object_id"].encode()).hexdigest()[:24]
                platform_events.change(ns, "collection.documents.written", "other",
                                       {"namespace_id": ns.id, "collection_id": bucket_collection_id(b["bucket_id"]),
                                        "document_ids": [point], "count": 1, "operation": "upsert",
                                        "batch_id": "system_collection_import"})
                platform_events.change(ns, "object.created", "insert",
                                       {"object_id": o["object_id"], "bucket_id": b["bucket_id"], "namespace_id": ns.id,
                                        "blob_count": len(o.get("blobs") or [])})
                platform_events.change(ns, "resource.executed", "other",
                                       {"namespace_id": ns.id, "resource_type": "bucket", "resource_id": b["bucket_id"],
                                        "resource_version": None, "event": "executed", "execution_id": o["object_id"],
                                        "cost_credits": 0.0, "output_count": 1, "error_class": "", "feature_uris": [],
                                        "model_versions": {}, "dropped_documents": [], "pinned_revision": None},
                                       resource_type="bucket")
        return out

    def object_view(self, ns: Namespace, row: dict, *, created: bool = False, count: bool = False) -> dict:
        """An object as Cloud's ObjectResponse answers it: status PENDING until a batch has processed it, lifecycle
        and processing fields, document_count on reads (documents made from it, its own bucket record not counted),
        and on a create the WriteConsistency note on when it becomes searchable. Cloud's object has no metadata
        field, so an empty one is not answered."""
        blob_props = {bl.get("property") for bl in row.get("blobs") or []}
        out = {k: v for k, v in row.items() if not (k == "metadata" and not v) and k not in blob_props
               and k != "_content_hash"}
        out["blobs"] = [blob_view(bl, row["object_id"]) for bl in row.get("blobs") or []]
        out.setdefault("key_prefix", None)
        out.setdefault("status", "PENDING")
        out.setdefault("lifecycle_state", "active")
        out.setdefault("source_details", [])
        out.setdefault("soft_delete", None)
        out.setdefault("updated_at", row.get("created_at"))
        out["document_count"] = (sum(1 for d in ns.all_documents() if d.get("root_object_id") == row["object_id"])
                                 if count else None)
        if created:
            out["consistency"] = {
                "retriever_visible": "after_processing", "recommended_header": None, "write_token_available": False,
                "expected_visible_within_ms": None,
                "poll": {"endpoint": f"GET /v1/buckets/{row['bucket_id']}/objects/{row['object_id']}",
                         "field": "document_count", "ready_when": "> 0"},
                "next_actions": [{"type": "await_processing", "detail": (
                    "Object stored. It becomes a searchable document only after a collection processes this bucket. "
                    "Ensure a collection targets the bucket, then poll the object until document_count > 0 (or check "
                    "the batch/task status).")}]}
        return out

    def list_objects(self, ns: Namespace, bucket_ident: str, body: dict | None = None, query: dict | None = None) -> dict:
        """Cloud's object list: filters, sort {field, direction} (creation order by default), and pagination by
        limit or page_size (10), offset or page, or cursor; total only with include_total, and stats over the
        matching objects."""
        import base64

        b = self._get(ns, "buckets", bucket_ident)
        body, q = body or {}, query or {}
        rows = [r for r in ns.rows("buckets", b["bucket_id"]) if matches(r, body.get("filters"))]
        srt = body.get("sort")
        if isinstance(srt, dict) and srt.get("field"):
            rows.sort(key=lambda r: (get(r, srt["field"]) is None, str(get(r, srt["field"]))),
                      reverse=str(srt.get("direction", "asc")).startswith("desc"))

        def pick(*keys):
            for k in keys:
                v = q.get(k) if q.get(k) is not None else body.get(k)
                if v is not None:
                    return v
            return None
        lim = int(pick("limit", "page_size") or 10)
        cur = pick("cursor", "next_cursor", "after")
        if cur:
            try:
                off = int(base64.urlsafe_b64decode(str(cur).encode()).decode())
            except ValueError:
                raise ApiError(422, "cursor is not one this list gave out") from None
        elif pick("offset") is not None:
            off = int(pick("offset"))
        else:
            off = (max(int(pick("page") or 1), 1) - 1) * lim
        page = rows[off: off + lim]
        more = off + lim < len(rows)
        total = len(rows) if str(pick("include_total")).lower() == "true" else None
        statuses: dict[str, int] = {}
        for r in rows:
            statuses[r.get("status") or "PENDING"] = statuses.get(r.get("status") or "PENDING", 0) + 1
        blobs = sum(len(r.get("blobs") or []) for r in rows)
        return {"results": [self.object_view(ns, r, count=True) for r in page],
                "pagination": {"total": total, "page": off // lim + 1, "page_size": lim,
                               "total_pages": -(-total // lim) if total is not None else None,
                               "next_page": off // lim + 2 if more else None,
                               "previous_page": off // lim if off >= lim else None,
                               "next_cursor": base64.urlsafe_b64encode(str(off + lim).encode()).decode() if more else None},
                "stats": {"total_objects": len(rows), "total_blobs": blobs,
                          "avg_blobs_per_object": round(blobs / len(rows), 4) if rows else 0.0,
                          "objects_by_status": statuses}}

    # ---- collections and documents --------------------------------------------------------------------------
    def _get(self, ns: Namespace, kind: str, ident: str) -> dict:
        try:
            return ns.get(kind, ident)
        except NotFound as e:
            raise ApiError(404, str(e)) from None

    def create_collection(self, ns: Namespace, body: dict) -> dict:
        src = dict(body.get("source") or {})
        if src.get("type") == "none":  # filled by document writes (a manifest may not make one: manifest.py)
            src = {"type": "none"}
        elif src.get("type", "bucket") == "bucket":
            ids = src.get("bucket_ids") or ([src["bucket"]] if src.get("bucket") else [])
            src = {"type": "bucket", "bucket_ids": [self._get(ns, "buckets", i)["bucket_id"] for i in ids]}
        else:
            ids = src.get("collection_ids") or [src.get("collection_id") or src.get("collection")]
            join = src.get("join") or []
            sf = src.get("source_filters") or src.get("filters")
            src = {"type": "collection", "collection_ids": [self._get(ns, "collections", i)["collection_id"] for i in ids if i]}
            if sf:  # only the source documents that meet the filter are processed (a hook beat's text, not every beat's)
                src["source_filters"] = sf
            if join:  # keys from sibling collections cut from the same parents (see _join_rows)
                src["join"] = [{"collection_id": self._get(ns, "collections", j.get("collection_id") or j["collection"])["collection_id"],
                                "fields": list(j.get("fields") or [])} for j in join]
            if body.get("source", {}).get("gather") is not None:  # the source's pieces, one row per file (_gather_rows)
                src["gather"] = gather_config(body["source"]["gather"])
        transform = body.get("retriever_transform")
        if transform is not None:  # its feature_extractor is Mixpeek's marker, and the retriever does the building
            try:
                transform = built.config(transform, body.get("feature_extractor"))
            except ValueError as e:
                raise ApiError(422, str(e)) from None
        fe = dict(body.get("feature_extractor") or (built.EXTRACTOR if transform else
                                                    {"feature_extractor_name": "passthrough_extractor", "version": "v1"}))
        if "feature_extractor_name" not in fe and fe.get("name"):  # Mixpeek's manifest export writes `name`
            fe["feature_extractor_name"] = fe.pop("name")
        name = fe.get("feature_extractor_name")
        if not transform and name not in extract.SUPPORTED and not extract.plugins.resolve(name, fe.get("version", "v1")):
            raise ApiError(422, f"feature extractor '{name}@{fe.get('version', 'v1')}' is not available here; built in: "
                                f"{', '.join(extract.SUPPORTED)}; plugins: {', '.join(sorted(extract.plugins.REGISTRY)) or 'none'}")
        # a mapping to a field the source does not declare is refused, as Mixpeek's collection create refuses it
        err = declared.mapping_error(fe, self._source_fields(ns, src), "collection" if src.get("type") == "collection" else "bucket")
        if err:
            raise ApiError(400, err)
        rec = {"collection_name": body["collection_name"], "description": body.get("description"), "source": src,
               "feature_extractor": fe, "taxonomy_applications": body.get("taxonomy_applications") or [],
               "metadata": body.get("metadata") or {}, "enabled": body.get("enabled", True), "created_at": now()}
        enrichments = self.validate_retriever_enrichments(ns, body.get("retriever_enrichments"), check_retrievers=False)
        if enrichments is not None:
            rec["retriever_enrichments"] = enrichments
        if transform:
            rec["retriever_transform"] = transform
        rec["vector_indexes"] = [{"feature_uri": u, "name": embed.parse_uri(u)[2]} for u in extract.feature_uris(fe)]
        if rec["taxonomy_applications"]:
            self._attachable(ns, rec, rec["taxonomy_applications"])
        try:
            rec = ns.put("collections", rec)
        except Conflict as e:
            raise ApiError(409, str(e)) from None
        ns.write_rows("collections", rec["collection_id"], [])
        events.emit("resource", ns.name, action="created", type="collection", name=rec["collection_name"],
                    extractor=fe.get("feature_extractor_name"), source=src)
        platform_events.change(ns, "collection.created", "insert",
                               {"collection_id": rec["collection_id"], "collection_name": rec["collection_name"],
                                "namespace_id": ns.id, "bucket_ids": list((rec.get("source") or {}).get("bucket_ids") or [])})
        return self.collection_view(ns, rec, created=True)

    def _source_fields(self, ns: Namespace, src: dict, depth: int = 0) -> dict | None:
        """The fields a collection's source declares: its buckets' schema, or what its source collections declare
        (declared.py), or None where minipeek cannot say."""
        return declared.source_fields(ns, src, depth)

    def collection_view(self, ns: Namespace, rec: dict, created: bool = False) -> dict:
        """A collection as Cloud's answer carries it (matched against Cloud's answers, replay probe 12-10): counts,
        lifecycle, the source bucket's schema as input_schema, source_lineage, indexing status on reads, and for a
        passthrough collection Cloud's output_schema. Empty metadata and taxonomy_applications answer null."""
        out = copy.deepcopy(rec)
        out["document_count"] = len(ns.rows("collections", rec["collection_id"]))
        cid = rec["collection_id"]
        out.setdefault("lifecycle_state", "active")
        out["retriever_count"] = sum(1 for r in ns.list("retrievers")
                                     if cid in (r.get("collection_ids") or []) or rec.get("collection_name") in (r.get("collection_ids") or []))
        out["taxonomy_count"] = len(rec.get("taxonomy_applications") or [])
        for k in ("metadata", "taxonomy_applications"):
            if not out.get(k):
                out[k] = None
        out.setdefault("payload_indexes", [])
        if isinstance(out.get("feature_extractor"), dict):
            out["feature_extractor"].setdefault("input_mappings", {})
        out["indexing_status"], out["indexing_status_scoped"], out["vector_count"] = \
            (None, None, None) if created else ("unknown", True, sum(1 for d in ns.rows("collections", cid) if d.get("_vectors")))
        src = rec.get("source") or {}
        props: dict = {}
        for bid in (src.get("bucket_ids") or []) if src.get("type", "bucket") == "bucket" else []:
            props.update(((ns.find("buckets", bid) or {}).get("bucket_schema") or {}).get("properties") or {})
        out["input_schema"] = {"properties": copy.deepcopy(props)} if props else None
        fe0 = copy.deepcopy(rec.get("feature_extractor") or {})
        if fe0.get("feature_extractor_name"):
            fe0.setdefault("version", "v1")
            fe0.setdefault("feature_extractor_id", f"{fe0['feature_extractor_name']}_{fe0['version']}")
            fe0.setdefault("input_mappings", {})
        if fe0.get("feature_extractor_name") == "passthrough_extractor":
            base = _passthrough_base()
            fields = {}
            for fp in fe0.get("field_passthrough") or []:
                name = fp.get("target_path") or fp.get("source_path")
                if name:
                    fields[name] = copy.deepcopy(props.get(fp.get("source_path")) or {"type": "string"})
            if fe0.get("include_all_source_fields"):
                fields = {**copy.deepcopy(props), **fields}
            out["output_schema"] = {"properties": {**fields, **copy.deepcopy(base)}}
        lineage_schema = copy.deepcopy(out.get("output_schema"))
        known = _extractor_outputs().get(fe0.get("feature_extractor_name") or "")
        if known:
            # Cloud's output_schema for this extractor: the passthrough fields, the extractor's own outputs and
            # _internal; source_lineage holds that, and the collection's adds each taxonomy's target field
            fields = {}
            for fp in fe0.get("field_passthrough") or []:
                fp = fp if isinstance(fp, dict) else {"source_path": fp}
                name = fp.get("target_path") or fp.get("source_path")
                if name:
                    fields[name] = _schema_field(props.get(fp.get("source_path")) or {"type": "string"})
            if fe0.get("include_all_source_fields"):
                fields = {**{k: _schema_field(v) for k, v in props.items()}, **fields}
            lineage_schema = {"properties": {**fields, **copy.deepcopy(known["output_properties"]),
                                             "_internal": copy.deepcopy(_passthrough_base().get("_internal"))}}
            whole = copy.deepcopy(lineage_schema)
            for app in rec.get("taxonomy_applications") or []:
                tax = ns.find("taxonomies", app.get("taxonomy_id") or app.get("taxonomy") or "") if isinstance(app, dict) else None
                if tax is not None:
                    whole["properties"].setdefault(tax.get("target_field") or "taxonomy", _schema_field({"type": "string"}))
            out["output_schema"] = whole
            if not rec.get("payload_indexes"):
                out["payload_indexes"] = copy.deepcopy(known["payload_indexes"])
            out["vector_indexes"] = [_vector_index(v, known) for v in out.get("vector_indexes") or []]
        out["source_lineage"] = [{"source_config": copy.deepcopy(src), "feature_extractor": copy.deepcopy(fe0),
                                  "output_schema": lineage_schema}]
        out["feature_uris"] = [v["feature_uri"] for v in rec.get("vector_indexes") or []]
        fe = out.get("feature_extractor")
        if isinstance(fe, dict) and fe.get("feature_extractor_name"):  # FeatureExtractorConfig's id: name + version
            fe.setdefault("version", "v1")
            fe.setdefault("feature_extractor_id", f"{fe['feature_extractor_name']}_{fe['version']}")
        for k in ("created_at", "updated_at"):  # Mixpeek's times are ISO strings
            out[k] = _iso_ts(out.get(k))
        return out

    def system_collection_view(self, ns: Namespace, b: dict) -> dict:
        """A bucket's system collection, mvs_bucket_<bucket id>, as Cloud lists it beside the namespace's collections:
        the bucket's objects as its documents, every source field passed through, no vectors and no indexes of its
        own. The same collection the decomposition tree and a batch's first tier name."""
        bid = b["bucket_id"]
        created = _iso_ts(b.get("created_at"))
        return {"collection_id": bucket_collection_id(bid), "collection_name": SYSTEM + bid,
                "description": f"The system collection for bucket {bid}: each of the bucket's objects is one document "
                               "here. Managed by minipeek.",
                "input_schema": None, "output_schema": None,
                "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1", "params": None,
                                      "parameters": None, "input_mappings": {}, "field_passthrough": [],
                                      "include_all_source_fields": True, "feature_extractor_id": "passthrough_extractor_v1"},
                "source": {"type": "bucket", "bucket_ids": [bid], "source_namespace_id": None, "collection_id": None,
                           "collection_ids": None, "inherited_bucket_ids": None, "source_filters": None, "field_map": None},
                "source_bucket_schemas": None, "source_lineage": [], "vector_indexes": [], "payload_indexes": [],
                "enabled": True, "metadata": None, "created_at": created, "updated_at": created,
                "lifecycle_state": "active", "document_count": len(ns.rows("buckets", bid)), "schema_version": 1,
                "schema_sync_enabled": True, "schema_validation": "off", "taxonomy_applications": None,
                "feature_uris": [], "vector_count": 0, "taxonomy_count": 0, "retriever_count": 0,
                "indexing_status": "unknown", "indexing_status_scoped": True, "warnings": None}

    def system_bucket(self, ns: Namespace, coll_ident: str) -> dict | None:
        """The bucket whose system collection this is (by its collection id or its mvs_bucket_<bucket id> name),
        or None. The collections list names these, so each of its ids reads back."""
        for b in ns.list("buckets"):
            if coll_ident in (bucket_collection_id(b["bucket_id"]), SYSTEM + b["bucket_id"]):
                return b
        return None

    def list_documents(self, ns: Namespace, coll_ident: str, body: dict | None = None) -> dict:
        from .signal_store import EXECUTIONS, flush_executions

        if coll_ident == EXECUTIONS or (ns.find("collections", coll_ident) or {}).get("collection_name") == EXECUTIONS:
            flush_executions(ns)  # the buffered execution rows, written before they are read
        body = body or {}
        sb = None if ns.find("collections", coll_ident) else self.system_bucket(ns, coll_ident)
        if sb is not None:  # a bucket's system collection: each object one document, keyed by its object id
            c = {"collection_id": bucket_collection_id(sb["bucket_id"])}
            source = [{**r, "document_id": r["object_id"], "collection_id": c["collection_id"]}
                      for r in ns.rows("buckets", sb["bucket_id"])]
        else:
            c = self._get(ns, "collections", coll_ident)
            source = ns.rows("collections", c["collection_id"])
        rows = [r for r in source if matches(r, body.get("filters"))]
        if body.get("sort"):
            s = body["sort"]
            rows = sorted(rows, key=lambda r: (get(r, s.get("field")) is None, get(r, s.get("field"))),
                          reverse=str(s.get("direction", "asc")).startswith("desc"))
        off, lim = int(body.get("offset") or 0), int(body.get("limit") or 10)
        page = rows[off: off + lim]
        # the retriever's filter diagnostics on the list's filters, as Mixpeek's _warn_on_filter_diagnostics adds them
        warned = self.filter_index_advisories(ns, [c["collection_id"]], {"conditions": body["filters"]}) \
            if body.get("filters") and sb is None else []
        return doc_page([select_fields(_listed(r, bool(body.get("return_vectors"))), body.get("select")) for r in page],
                        len(rows) if _counted(body) else None, off, lim, **({"warnings": warned} if warned else {}))

    def upsert_documents(self, ns: Namespace, coll_ident: str, docs: list[dict]) -> dict:
        """Write documents as they are (vectors under _vectors or `vectors`), as Mixpeek's BYO upsert does."""
        c = self._get(ns, "collections", coll_ident)
        out = []
        for d in docs:
            d = copy.deepcopy(d)
            d.setdefault("document_id", new_id("documents"))
            d["collection_id"] = c["collection_id"]
            if "vectors" in d and "_vectors" not in d:
                d["_vectors"] = d.pop("vectors")
            out.append(d)
        ns.upsert_rows("collections", c["collection_id"], out, "document_id")
        return {"upserted": len(out), "document_ids": [d["document_id"] for d in out]}

    # ---- batches: run extraction now, collection by collection, layer by layer ----------------------------------
    def create_batch(self, ns: Namespace, bucket_ident: str, body: dict) -> dict:
        b = self._get(ns, "buckets", bucket_ident)
        ids = body.get("object_ids") or [r["object_id"] for r in ns.rows("buckets", b["bucket_id"])
                                          if matches(r, body.get("filters"))]
        bt = {"batch_id": new_id("batches"), "bucket_id": b["bucket_id"], "object_ids": ids,
              "collection_ids": [self._get(ns, "collections", c)["collection_id"] for c in body.get("collection_ids") or []],
              "dedup_strategy": body.get("dedup_strategy") or "skip", "batch_name": body.get("batch_name"),
              "status": "DRAFT", "created_at": now()}
        ns.batches[bt["batch_id"]] = bt
        ns.save()
        if body.get("auto_submit"):
            return self.submit_batch(ns, bucket_ident, bt["batch_id"])
        return bt

    def trigger_batch(self, ns: Namespace, ident: str, body: dict) -> dict:
        """Mixpeek's POST /v1/collections/{id}/trigger as a batch: a collection over a bucket processes the bucket's
        objects (include_buckets, object_ids, source_filters); a collection over collections processes those
        collections' documents (include_collections, source_filters). Either way the collections it feeds run after
        it. dedup_strategy skip (the default) leaves a source that already has documents here as it is. The batch is
        filed under the root bucket of the source chain, as on Mixpeek."""
        coll = self._get(ns, "collections", ident)
        src = coll.get("source") or {}
        root, seen = coll, set()
        while (root.get("source") or {}).get("type") == "collection" and root["collection_id"] not in seen:
            seen.add(root["collection_id"])
            root = ns.get("collections", root["source"]["collection_ids"][0])
        buckets = (root.get("source") or {}).get("bucket_ids") or []
        if not buckets:
            raise ApiError(400, f"collection '{coll['collection_name']}' has no source bucket to trigger from")
        filters = body.get("source_filters")
        trigger: dict = {"collection_id": coll["collection_id"], "source_filters": filters}
        if src.get("type") == "collection":
            given = [self._get(ns, "collections", c)["collection_id"] for c in body.get("include_collections") or []]
            trigger["source_collection_ids"] = [c for c in src.get("collection_ids") or [] if not given or c in given]
            bucket, ids = buckets[0], []
        else:
            given = [self._get(ns, "buckets", b)["bucket_id"] for b in body.get("include_buckets") or []]
            bucket = next((b for b in src.get("bucket_ids") or [] if not given or b in given), buckets[0])
            ids = body.get("object_ids") or [r["object_id"] for r in ns.rows("buckets", bucket) if matches(r, filters)]
        bt = {"batch_id": new_id("batches"), "bucket_id": bucket, "object_ids": ids, "collection_ids": [],
              "dedup_strategy": body.get("dedup_strategy") or "skip", "batch_name": None, "trigger": trigger,
              "status": "DRAFT", "created_at": now()}
        ns.batches[bt["batch_id"]] = bt
        ns.save()
        return bt

    def estimate_batch(self, ns: Namespace, bucket_ident: str, batch_id: str) -> dict:
        bt = self._batch(ns, batch_id)
        return {"batch_id": batch_id, "object_count": len(bt["object_ids"]), "estimated_usd": 0.0, "estimated_credits": 0,
                "already_extracted_count": 0, "warnings": ["minipeek runs locally: no credits are charged; model calls "
                                                           "made through your own provider key are billed by that provider"]}

    def batch_tiers(self, ns: Namespace, bt: dict) -> list[list[dict]]:
        """The collections a batch runs, tier by tier: its bucket's collections first, then each collection fed by
        the tier before, within the batch's collection_ids when it was given some."""
        cols = ns.list("collections")
        scope = set(bt.get("collection_ids") or [])
        tier = [c for c in cols if (c.get("source") or {}).get("type", "bucket") == "bucket"
                and bt["bucket_id"] in (c.get("source") or {}).get("bucket_ids", []) and (not scope or c["collection_id"] in scope)]
        if not scope:  # the bucket's system collection, where its objects are points, runs first, as on Mixpeek
            tier.insert(0, {"collection_id": bucket_collection_id(bt["bucket_id"]), "collection_name": SYSTEM + bt["bucket_id"],
                            "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                            "system": True})
        out, seen = [], set()
        while tier:
            out.append(tier)
            seen |= {c["collection_id"] for c in tier}
            ids = {c["collection_id"] for c in tier}
            tier = [c for c in cols if (c.get("source") or {}).get("type") == "collection" and c["collection_id"] not in seen
                    and ids & set((c.get("source") or {}).get("collection_ids") or []) and (not scope or c["collection_id"] in scope)]
        return out

    def batch_view(self, ns: Namespace, bt: dict) -> dict:
        """A batch as Mixpeek's BatchResponse answers it: the collections it runs (collection_ids in creation order, and dag_tiers by
        tier, each sorted by collection id), one TierTaskInfo per tier with an extractor job per extractor once it has run, documents_written
        as one count, failed_objects, status_diagnostics once it has finished, lifecycle as Mixpeek's batch_lifecycle derives it, and metadata with
        BatchMetadata's typed keys. minipeek resubmits nothing on its own, so both resubmit limits are 0; the
        submitting key is unknown, so the submitted_by fields stay null. Its own run records (per-collection counts,
        errors, tiers) stay in storage."""
        tiers = self.batch_tiers(ns, bt)
        status = str(bt.get("status") or "DRAFT").upper()
        ran = status in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED")
        written = bt.get("documents_written") if isinstance(bt.get("documents_written"), dict) else {}
        errors = bt.get("errors") or []
        tier_tasks = []
        # Mixpeek's build_collection_dag sorts each tier by collection id; the bucket's system collection leads
        sorted_ids = [[c["collection_id"] for c in t if c.get("system")] +
                      sorted(c["collection_id"] for c in t if not c.get("system")) for t in tiers]
        for i, tier in enumerate(tiers):
            ids = sorted_ids[i]
            jobs: dict[str, dict] = {}
            for c in tier if ran else []:
                fe = c.get("feature_extractor") or {}
                xid = f"{fe.get('feature_extractor_name')}_{fe.get('version', 'v1')}"
                j = jobs.setdefault(xid, {"extractor_type": fe.get("feature_extractor_name"), "extractor_id": xid,
                                          "collection_ids": [], "status": "COMPLETED", "documents_written": 0,
                                          "warnings": [], "errors": []})
                j["collection_ids"].append(c["collection_id"])
                j["documents_written"] += len(bt.get("object_ids") or []) if c.get("system") else \
                    int(written.get(c["collection_name"]) or 0)
                errs = [e["error"] for e in errors if e.get("collection_id") == c["collection_id"]]
                j["errors"] += errs
                if errs:
                    j["status"] = "FAILED" if c["collection_name"] not in written else "COMPLETED"
            terrs = [e["error"] for e in errors if e.get("tier", 0) == i]
            tier_tasks.append({"tier_num": i, "task_id": bt.get("task_id"), "collection_ids": ids,
                               "status": ("COMPLETED" if not terrs else "FAILED") if ran else
                               ("PENDING" if status in ("DRAFT", "PENDING", "QUEUED") else status),
                               "source_type": "bucket" if i == 0 else "collection",
                               "source_collection_ids": [c["collection_id"] for c in tiers[i - 1]] if i else None,
                               "extractor_jobs": list(jobs.values()), "errors": terrs, "infrastructure_events": [],
                               "documents_written": sum(int(written.get(c["collection_name"]) or 0) for c in tier) if ran else None})
        failed = [{"object_id": e["object_id"], "error": e.get("error"), "collection_id": e.get("collection_id"),
                   "tier_num": e.get("tier", 0)} for e in errors if e.get("object_id")]
        lifecycle = {"DRAFT": ("accepted", "Created and not submitted. Submit the batch to queue it."),
                     "PENDING": ("queued", "Waiting for a processing slot."), "QUEUED": ("queued", "Waiting for a processing slot."),
                     "PROCESSING": ("extracting", None), "COMPLETED": ("indexed", None),
                     "COMPLETED_WITH_ERRORS": ("indexed", None), "FAILED": ("failed", bt.get("failure_reason")),
                     "CANCELED": ("canceled", None)}.get(status, (None, None))
        out = {k: v for k, v in bt.items() if k not in ("errors", "tiers", "triggers_fired", "submitted_at", "started_at",
                                                        "completed_at", "documents_written", "collection_ids", "cancellation")}
        out.update({"collection_ids": [c["collection_id"] for t in tiers for c in t],
                    "dag_tiers": sorted_ids, "total_tiers": max(len(tiers), 1),
                    "current_tier": max(len(tiers) - 1, 0) if ran else int(bt.get("current_tier") or 0),
                    "tier_tasks": tier_tasks,
                    # live while it runs; None before and after, as Mixpeek's BatchResponse.progress
                    "progress": dict(bt["progress"]) if status == "PROCESSING" and bt.get("progress") else None,
                    "documents_written": sum(int(v or 0) for v in written.values()) if ran else None,
                    "failed_objects": failed, "failed_object_count": len(failed),
                    "metadata": {"campaign_id": None, "source": None, "tags": None, "notes": None, **(bt.get("metadata") or {})},
                    "missing_documents_retry_batches": {}, "max_deploy_resubmits": 0,
                    "status_diagnostics": {"status": status, "documents_written": sum(int(v or 0) for v in written.values()),
                                           "documents_written_known": True, "progress_errors": len(errors),
                                           "failed_object_count": len(failed), "error_signal_count": len(errors),
                                           "warnings": []} if ran else {},
                    "max_node_death_resubmits": 0, "lifecycle": lifecycle[0], "lifecycle_reason": lifecycle[1],
                    "namespace_id": ns.id if status != "DRAFT" else None, "task_id": bt.get("task_id"),
                    "updated_at": _iso_ts(bt.get("completed_at") or bt.get("submitted_at") or bt.get("created_at")),
                    "created_at": _iso_ts(bt.get("created_at"))})
        return out

    def _batch(self, ns: Namespace, batch_id: str) -> dict:
        bt = ns.batches.get(batch_id)
        if bt is None:
            raise ApiError(404, f"batch '{batch_id}' not found")
        return bt

    def submit_batch(self, ns: Namespace, bucket_ident: str, batch_id: str, resume: bool = False) -> dict:
        """resume: the batch stopped part way (its process died). Each collection hands its children every document
        it holds for the batch's rows, the ones an earlier attempt wrote included, so the levels below a finished
        collection still run; with the batch's dedup each child skips what it already made."""
        bt = self._batch(ns, batch_id)
        bt.update({"status": "PROCESSING", "started_at": now(), "errors": [], "documents_written": {},
                   "task_id": bt.get("task_id") or str(uuid.uuid4())})  # the batch's task, distinct from the batch
        bt.pop("retriever_enrichment", None)
        bt.pop("completed_at", None)
        progress = _BatchProgress(bt)
        ns.save()  # on disk as PROCESSING while it runs: what a later apply reads to know the batch never finished
        enrichment: dict = {"collections_processed": 0, "total_processed": 0, "total_enriched": 0, "total_errors": 0,
                            "error_details": [], "skipped": {}}
        objs = {r["object_id"]: r for r in ns.rows("buckets", bt["bucket_id"])}
        rows = [objs[i] for i in bt["object_ids"] if i in objs]
        targets = [c for c in ns.list("collections") if c["source"]["type"] == "bucket"
                   and bt["bucket_id"] in c["source"].get("bucket_ids", [])
                   and (not bt["collection_ids"] or c["collection_id"] in bt["collection_ids"])]
        tier, done = 0, set()
        frontier = [(c, rows, False) for c in targets]
        start = bt.get("trigger")
        if start:  # POST /v1/collections/{id}/trigger: the one collection, from its sources' rows, then its children
            coll = ns.get("collections", start["collection_id"])
            if start.get("source_collection_ids"):
                rows = []
                src = [d for sc in start["source_collection_ids"] for d in ns.rows("collections", sc)
                       if matches(d, start.get("source_filters"))]
                frontier = [(coll, src, True)]
            else:
                rows = [r for r in rows if matches(r, start.get("source_filters"))]
                frontier = [(coll, rows, False)]
        reach = {c["collection_id"] for t in self.batch_tiers(ns, bt) for c in t}
        waited: dict[str, int] = {}
        queued: set[str] = set()
        while frontier:
            nxt = []
            bt["current_tier"] = tier
            for coll, src_rows, _ in frontier:  # each collection's rows join the total once, when its tier starts
                if coll["collection_id"] not in queued:
                    queued.add(coll["collection_id"])
                    progress.add(len(src_rows))
            for coll, src_rows, from_coll in frontier:
                join = (coll.get("source") or {}).get("join") or []
                if join:
                    pending = [j for j in join if j["collection_id"] in reach and j["collection_id"] not in done]
                    if pending and waited.get(coll["collection_id"], 0) < len(reach):
                        waited[coll["collection_id"]] = waited.get(coll["collection_id"], 0) + 1
                        nxt.append((coll, src_rows, from_coll))  # a joined sibling has not run yet: wait a tier
                        continue
                    src_rows = self._join_rows(ns, join, src_rows)
                if (coll.get("source") or {}).get("gather"):
                    src_rows = self._gather_rows(ns, coll, src_rows)
                share = progress.start(len(src_rows))
                try:
                    new_docs, failed = self._extract_into(ns, coll, src_rows, from_coll, bt["dedup_strategy"],
                                                          bt["batch_id"], enrichment, share.tick)
                except (extract.ExtractError, ValueError, OSError) as e:
                    bt["errors"].append({"collection_id": coll["collection_id"], "tier": tier, "error": f"{type(e).__name__}: {e}"})
                    share.finish(len(bt["errors"]), bt["errors"][-1]["error"])
                    ns.save()
                    continue
                # One bad object no longer discards the collection: it is recorded on its own, as the cloud records a
                # per-object failure, and the rest are written.
                for source_id, err in failed:
                    bt["errors"].append({"collection_id": coll["collection_id"], "tier": tier,
                                         ("source_document_id" if from_coll else "object_id"): source_id, "error": err})
                bt["documents_written"][coll["collection_name"]] = bt["documents_written"].get(coll["collection_name"], 0) + len(new_docs)
                share.finish(len(bt["errors"]), next((e["error"] for e in bt["errors"]), None))
                ns.save()  # a reader in another process (the CLI, an MCP agent) sees each finished collection
                if new_docs:
                    ids_ = [d.get("document_id") for d in new_docs]
                    platform_events.change(ns, "collection.documents.written", "other",
                                           {"namespace_id": ns.id, "collection_id": coll["collection_id"],
                                            "document_ids": ids_, "count": len(ids_), "operation": "upsert",
                                            "batch_id": bt["batch_id"]})
                done.add(coll["collection_id"])
                if resume:
                    key, src_key = ("source_document_id", "document_id") if from_coll else ("source_object_id", "object_id")
                    mine = {r.get(src_key) for r in src_rows}
                    new_docs = [d for d in ns.rows("collections", coll["collection_id"]) if d.get(key) in mine]
                for child in ns.list("collections"):
                    if child["source"]["type"] == "collection" and coll["collection_id"] in child["source"].get("collection_ids", []) \
                            and (not bt["collection_ids"] or child["collection_id"] in bt["collection_ids"]):
                        sf = child["source"].get("source_filters")
                        nxt.append((child, [d for d in new_docs if matches(d, sf)] if sf else new_docs, True))
            frontier, tier = nxt, tier + 1
        bt["tiers"] = tier
        if bt.get("status") == "CANCELED":  # canceled while it ran: the cancel stands
            ns.save()
            return bt
        bt["status"] = "COMPLETED" if not bt["errors"] else ("COMPLETED_WITH_ERRORS" if done else "FAILED")
        record, incomplete = _enrichment_outcome(enrichment)
        if record is not None:  # BatchModel.retriever_enrichment; a skip or an error finishes COMPLETED_WITH_ERRORS
            bt["retriever_enrichment"] = record
            if incomplete and bt["status"] == "COMPLETED":
                bt["status"] = "COMPLETED_WITH_ERRORS"
        failed_objs = {e.get("object_id") for e in bt["errors"] if e.get("object_id")}
        whole_fail = bool(bt["errors"]) and not done
        if rows:  # each object's own status, as Cloud sets it when the batch that includes it finishes
            ns.upsert_rows("buckets", bt["bucket_id"], [
                {**r, "status": "FAILED" if (whole_fail or r["object_id"] in failed_objs) else "COMPLETED",
                 "last_batch_id": bt["batch_id"], "updated_at": now()} for r in rows], "object_id")
        bt["completed_at"] = now()
        ns.save()
        events.emit("batch", ns.name, batch_id=bt["batch_id"], status=bt["status"], documents_written=bt["documents_written"],
                    errors=bt["errors"], seconds=round(bt["completed_at"] - bt["started_at"], 2))
        if bt["documents_written"] and (ns.list("triggers") or ns.list("cluster_triggers")):
            from . import cluster_triggers, triggers  # Mixpeek's triggers: re-cluster, re-enrich, run a retriever

            cluster_triggers._unified(ns)
            bt["triggers_fired"] = triggers.on_batch(self, ns, bt)
        return bt

    @staticmethod
    def _gather_rows(ns: Namespace, coll: dict, rows: list[dict]) -> list[dict]:
        """source.gather: the source's pieces (one document per line, shot or box) folded back into one row per file
        (by root_object_id) or per parent document (by source_document_id), the pieces in order as a list under `as`,
        so a function can read the whole script of one file. Every piece of a group is read, not only the new ones,
        and the row carries the fields every piece shares (the file's url, its root), never one piece's span."""
        g = coll["source"]["gather"]
        by, order, fields = g["by"], g["order_by"], g["fields"]
        keys = {r.get(by) for r in rows if r.get(by) is not None}
        pieces: dict = {}
        for sc in coll["source"]["collection_ids"]:
            for d in ns.rows("collections", sc):
                if d.get(by) in keys and matches(d, coll["source"].get("source_filters")):
                    pieces.setdefault(d[by], []).append(d)
        skip = {"document_id", "collection_id", "source_document_id", "level", "span_index", "start_time", "end_time",
                "_internal", "edges", "depth", "created_at", "updated_at"}
        out = []
        for k in sorted(pieces, key=str):
            group = sorted(pieces[k], key=lambda d: (d.get(order) is None, d.get(order) if d.get(order) is not None else 0,
                                                     str(d.get("document_id"))))
            items = [{f: d[f] for f in (fields or [x for x in d if not x.startswith("_") and x not in skip]) if f in d}
                     for d in group]
            first = group[0]
            row = {x: v for x, v in first.items() if x not in skip and x not in (fields or ())
                   and all(d.get(x) == v for d in group)}
            row.update({"document_id": str(k), "collection_id": first.get("collection_id"), g["as"]: items,
                        f"{g['as']}_count": len(items)})
            if by == "source_document_id":
                row["source_document_id"] = str(k)
            out.append(row)
        return out

    @staticmethod
    def _join_rows(ns: Namespace, join: list[dict], rows: list[dict]) -> list[dict]:
        """source.join: each source row takes the listed fields (every field, when none are listed) from the document
        of each joined collection cut from the same parent, so a function can read keys two branches made. A row with no
        match in a joined collection keeps what it has; its own fields are never overwritten."""
        def parent(r):
            return r.get("source_document_id") or r.get("source_object_id")

        out = [dict(r) for r in rows]
        for j in join:
            by = {}
            for d in ns.rows("collections", j["collection_id"]):
                by.setdefault(parent(d), d)
            for r in out:
                m = by.get(parent(r))
                if m is None:
                    continue
                keep = j["fields"] or [k for k in m if not k.startswith("_") and k not in (
                    "document_id", "collection_id", "root_object_id", "source_object_id", "source_document_id")]
                for k in keep:
                    if k in m and r.get(k) in (None, "", [], {}):
                        r[k] = m[k]
        return out

    def _extract_into(self, ns: Namespace, coll: dict, rows: list[dict], from_coll: bool,
                      dedup: str, batch_id: str | None = None,
                      enrichment: dict | None = None, on_row=None) -> tuple[list[dict], list[tuple[str, str]]]:
        """One collection's share of a batch, under the namespace's batch lock: it reads the collection's rows, adds
        its documents, applies taxonomies and enrichments and writes the rows back, and two batches doing that at
        once (bucket syncs triggered together) dropped each other's documents."""
        with _ns_lock(self.store, ns.id):
            with extract.counting(on_row):
                return self._extract_into_unlocked(ns, coll, rows, from_coll, dedup, batch_id, enrichment)

    def _extract_into_unlocked(self, ns: Namespace, coll: dict, rows: list[dict], from_coll: bool,
                               dedup: str, batch_id: str | None = None,
                               enrichment: dict | None = None) -> tuple[list[dict], list[tuple[str, str]]]:
        cid = coll["collection_id"]
        have = ns.rows("collections", cid)
        key = "source_document_id" if from_coll else "source_object_id"
        src_key = "document_id" if from_coll else "object_id"
        existing = {d.get(key) for d in have}
        if coll.get("retriever_transform"):  # built from the whole source each time, updating the documents in place
            todo = []
        elif dedup == "skip":
            todo = [r for r in rows if r.get(src_key) not in existing]
        else:
            todo = rows
        kids = any(c["source"]["type"] == "collection" and cid in c["source"].get("collection_ids", []) for c in ns.list("collections"))
        spec = {**coll, "_has_children": kids}
        failed: list[tuple[str, str]] = []
        why: dict = {}
        if todo and not coll.get("retriever_transform"):
            # A row with nothing at its mapped input fails by name and gets no document: an empty document in its
            # place made an index of nothing read as an index (extract.missing_input).
            seen: dict = {}
            why = {id(r): m for r in todo for m in [extract.missing_input(ns, spec, r, from_coll, seen)] if m}
            if len(why) == len(todo):
                first = why[id(todo[0])]
                raise extract.MappedInputMissing(first if len(todo) == 1 else
                                                 f"{first} ({len(why)} of {len(todo)} rows of this run have no input)")
            failed.extend((r.get(src_key), f"MappedInputMissing: {why[id(r)]}") for r in todo if id(r) in why)
            todo = [r for r in todo if id(r) not in why]
        try:
            new_docs = built.build(self, ns, coll) if coll.get("retriever_transform") else \
                extract.run(ns, spec, todo, from_coll)
        except (extract.ExtractError, ValueError, OSError):
            if len(todo) <= 1:
                raise
            # One object failed the whole run: extract each on its own and keep the ones that work.
            new_docs = []
            for row in todo:
                try:
                    new_docs.extend(extract.run(ns, spec, [row], from_coll))
                except (extract.ExtractError, ValueError, OSError) as e:
                    failed.append((row.get(src_key), f"{type(e).__name__}: {e}"))
            if len(failed) - len(why) == len(todo):
                raise
            todo = [r for r in todo if r.get(src_key) not in {f[0] for f in failed}]
        if dedup != "skip":
            replaced = {r.get(src_key) for r in todo}
            have = [d for d in have if d.get(key) not in replaced]
        if coll.get("retriever_transform"):
            made = {d["document_id"] for d in new_docs}
            have = [d for d in have if d["document_id"] not in made]
            todo = [d for c in coll["source"].get("collection_ids") or [] for d in ns.rows("collections", c)] if from_coll else rows
        self._internal(ns, coll, new_docs, todo, from_coll, batch_id)
        ns.write_rows("collections", cid, list(have) + new_docs)
        for app in coll.get("taxonomy_applications") or []:
            tax = ns.find("taxonomies", app.get("taxonomy_id") or app.get("taxonomy"))
            if tax is not None:
                self.apply_taxonomy(ns, tax, cid, [d["document_id"] for d in new_docs])
        # Mixpeek's post-processing runs the retriever enrichments right after the taxonomies
        # (engine/pipelines/helpers/orchestration.py, "Execute retriever enrichments after taxonomies")
        res = self.run_retriever_enrichments(ns, coll, [d["document_id"] for d in new_docs], batch_id)
        if res is not None and enrichment is not None:
            _add_enrichment_results(enrichment, res, cid)
        return new_docs, failed

    # ---- retriever enrichments (Mixpeek's shared/retriever_enrichments, engine/retriever_enrichments/tasks.py) ------
    def validate_retriever_enrichments(self, ns: Namespace, configs, check_retrievers: bool) -> list[dict] | None:
        """RetrieverEnrichmentConfig on each entry, with its defaults filled as Mixpeek stores the model's dump. With
        check_retrievers (Mixpeek's PATCH, api/collection/services.py), a retriever that does not exist is refused
        404 "Retriever '<id>' not found"; Mixpeek's create checks the shape only, and its manifest resolves names
        after creating the retrievers."""
        if configs is None:
            return None
        if not isinstance(configs, list):
            raise ApiError(422, "retriever_enrichments is a list of RetrieverEnrichmentConfig")
        out = [_enrichment_config(c, i) for i, c in enumerate(configs)]
        if check_retrievers:
            for c in out:
                if ns.find("retrievers", c["retriever_id"]) is None:
                    raise ApiError(404, f"Retriever '{c['retriever_id']}' not found")
        return out

    def run_retriever_enrichments(self, ns: Namespace, coll: dict, document_ids: list[str],
                                  batch_id: str | None) -> dict | None:
        """A collection's enabled enrichments over a batch's new documents, one at a time by priority (higher first,
        post_processing._execute_retriever_enrichments_for_collection). Each re-reads the documents, so a later
        enrichment sees what an earlier one wrote. Answers the collection's counts (processed, enriched, errors,
        skipped by reason, error_details), or None when it has no enabled enrichment."""
        enabled = [e for e in coll.get("retriever_enrichments") or [] if isinstance(e, dict) and e.get("enabled", True)]
        if not enabled or not document_ids:
            return None
        agg: dict = {"processed": 0, "enriched": 0, "errors": 0, "error_details": [], "skipped": {}}
        for e in sorted(enabled, key=lambda e: -int(e.get("priority") or 0)):
            try:
                r = self._run_one_enrichment(ns, coll["collection_id"], e, set(document_ids), batch_id)
            except Exception as ex:  # noqa: BLE001 - an enrichment that fails whole is one error, as Mixpeek counts it
                agg["errors"] += 1
                agg["error_details"].append({"error": str(ex), "error_type": type(ex).__name__,
                                             "retriever_id": e.get("retriever_id")})
                continue
            agg["processed"] += r["processed"]
            agg["enriched"] += r["enriched"]
            agg["errors"] += r["errors"]
            for k, v in r["skipped"].items():
                agg["skipped"][k] = agg["skipped"].get(k, 0) + v
            if r.get("stage_calls_skipped_on_error"):
                agg["stage_calls_skipped_on_error"] = agg.get("stage_calls_skipped_on_error", 0) + r["stage_calls_skipped_on_error"]
            for d in r["error_details"]:
                if len(agg["error_details"]) < 20:
                    agg["error_details"].append(d)
        return agg

    def _run_one_enrichment(self, ns: Namespace, cid: str, e: dict, ids: set, batch_id: str | None) -> dict:
        """engine/retriever_enrichments/tasks.run_retriever_enrichment: the batch's documents in the collection,
        narrowed by scroll_filters (ANDed in whole); per document, the inputs from input_mappings, the retriever run
        (limit 100), the write-back fields merged onto the document. A document left unenriched is counted under
        its reason (no_inputs, empty_answer, nothing_to_write) and a document whose run raised is an error."""
        stats: dict = {"processed": 0, "enriched": 0, "errors": 0, "error_details": [], "skipped": {}}
        rid = e.get("retriever_id")
        if ns.find("retrievers", rid) is None:
            stats["errors"] += 1
            stats["error_details"].append({"error": f"Retriever {rid} not found"})
            return stats

        def skip(reason: str) -> None:
            stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1

        rows = ns.rows("collections", cid)
        changed = False
        for d in rows:
            if d.get("document_id") not in ids or not matches(d, e.get("scroll_filters")):
                continue
            stats["processed"] += 1
            try:
                inputs = _enrichment_inputs(e.get("input_mappings") or [], d)
                if not inputs:
                    skip("no_inputs")
                    continue
                answer = self.execute(ns, rid, {"inputs": inputs, "limit": 100}, mode="enrichment")
                results = answer["documents"]
                # calls a stage skipped under on_error=skip: the document is still written, without that stage's
                # field, so it is counted apart from the skipped documents (Mixpeek's tasks.py, on_skipped)
                n_skip = sum(int(((st or {}).get("metadata") or {}).get("skipped_on_error_count") or 0)
                             for st in ((answer.get("stage_statistics") or {}).get("stages") or {}).values())
                if n_skip:
                    stats["stage_calls_skipped_on_error"] = stats.get("stage_calls_skipped_on_error", 0) + n_skip
                if not results:
                    skip("empty_answer")
                    continue
                payload = _write_back(results, e.get("write_back_fields") or [])
                if not payload:
                    skip("nothing_to_write")
                    continue
                d.update(payload)  # update_payload: each target_field set on the document, the rest kept
                changed = True
                stats["enriched"] += 1
            except Exception as ex:  # noqa: BLE001 - counted with its reason, as Mixpeek counts a failed run
                stats["errors"] += 1
                if len(stats["error_details"]) < 20:
                    stats["error_details"].append({"document_id": d.get("document_id"), "error": str(ex)[:200],
                                                   "error_type": type(ex).__name__})
        if changed:
            ns.write_rows("collections", cid, rows)
        if not stats["processed"] and batch_id:
            # the batch wrote documents here, or the pass would not run; none could be read (or scroll_filters
            # matched none of them), which Mixpeek counts as a skip
            stats["skipped"]["batch_documents_not_found"] = 1
        return stats

    def _internal(self, ns: Namespace, coll: dict, docs: list[dict], rows: list[dict], from_coll: bool,
                  batch_id: str | None) -> None:
        """Mixpeek's InternalPayloadModel on each document an extractor made: its ids and namespace, lineage with
        the root bucket, source type, path and chain of processing steps, the source blobs it was made from (their
        type as its modality, their MIME type and size), the batch that made it, provenance (the extractor, the
        model that embedded it, and whether it is its object whole or a part cut out of it) and its blob
        references (the thumbnail an extractor kept)."""
        import mimetypes
        from datetime import datetime, timezone

        fe = coll.get("feature_extractor") or {}
        name, ver = fe.get("feature_extractor_name") or "passthrough_extractor", fe.get("version") or "v1"
        p = fe.get("parameters") or {}
        part = (name == "multimodal_extractor" and p.get("split_method", "time") != "whole") or bool(p.get("tile_grid")) \
            or (name == "text_extractor" and (p.get("split_by") or "none") != "none")
        mapped = {str(v) for v in (fe.get("input_mappings") or {}).values() if isinstance(v, str)}
        by_src = {r.get("document_id" if from_coll else "object_id"): r for r in rows}
        buckets = {b["bucket_id"]: b for b in ns.list("buckets")}
        for d in docs:
            src = by_src.get(d.get("source_document_id") if from_coll else d.get("source_object_id")) or {}
            it = d.setdefault("_internal", {})
            when = datetime.fromtimestamp(it.get("created_at") or time.time(), timezone.utc).isoformat()
            lin = it.setdefault("lineage", {})
            step = {"collection_id": coll["collection_id"], "document_id": None,
                    "feature_extractor_id": f"{name}_{ver}", "timestamp": when}
            if from_coll:
                pit = src.get("_internal") or {}
                plin = pit.get("lineage") or {}
                lin.update({"root_bucket_id": plin.get("root_bucket_id"), "source_type": "collection",
                            "path": f"{plin.get('path') or src.get('collection_id')}/{coll['collection_id']}",
                            "chain": [*(plin.get("chain") or []), step]})
                blobs, src_blobs = [], pit.get("source_blobs")
                mime, size, modality = pit.get("mime_type"), pit.get("size_bytes"), pit.get("modality")
            else:
                blobs = [bl for bl in src.get("blobs") or [] if not mapped or bl.get("property") in mapped] \
                    or list(src.get("blobs") or [])
                src_blobs = [{"blob_id": blob_view(bl, src.get("object_id", ""))["blob_id"], "blob_property": bl.get("property"),
                              "blob_type": bl.get("type")} for bl in blobs] or None
                det = (blobs[0].get("details") or {}) if blobs else {}
                ref = blobs[0].get("data") if blobs else None
                # a text blob's data is the text itself; only a media blob's data can name a file
                pathish = isinstance(ref, str) and not ref.startswith(URL_SCHEMES) and (blobs[0].get("type") != "text") \
                    and len(ref) < 1024
                local = Path(ref) if pathish else None
                mime = det.get("mime_type") or (mimetypes.guess_type(ref)[0] if pathish else None)
                try:
                    size = det.get("size_bytes") or (local.stat().st_size if local is not None and local.is_file() else None)
                except OSError:  # not a path after all (a name longer than the filesystem allows)
                    size = det.get("size_bytes")
                modality = blobs[0].get("type") if blobs else None
                lin.update({"root_bucket_id": src.get("bucket_id"), "source_type": "bucket",
                            "path": f"{src.get('bucket_id')}/{coll['collection_id']}", "chain": [step]})
            prov = (src.get("provenance") or {}) if not from_coll else {}
            dflt = (buckets.get(lin.get("root_bucket_id")) or {}).get("default_provenance") or {}
            thumbs = [{"field": "thumbnail", "role": "thumbnail", "type": "image", "url": d["thumbnail_url"]}] \
                if isinstance(d.get("thumbnail_url"), str) else []
            # the source's content address, carried to every document made from it, as Mixpeek's rows carry the
            # object's content_hash (or the parent document's, for a collection source)
            chash = (src.get("_internal") or {}).get("content_hash") if from_coll else src.get("_content_hash")
            it.update({"internal_id": LOCAL_INTERNAL_ID, "content_hash": chash,
                       "namespace_id": ns.id, "document_id": d["document_id"], "collection_id": coll["collection_id"],
                       "source_blobs": src_blobs, "modality": modality or ("text" if name == "text_extractor" else None),
                       "mime_type": mime, "size_bytes": size,
                       "metadata": {"batch_id": batch_id, "feature_extractor_id": f"{name}_{ver}"},
                       "document_blobs": [{**t, "filename": None, "size_bytes": None, "content_type": None, "checksum": None,
                                           "created_at": None, "source_blob_id": None, "presigned_url": None,
                                           "unavailable_reason": None} for t in thumbs],
                       "provenance": {"kind": "extracted", "produced_by": f"mixpeek://{name}@{ver}", "extractor": name,
                                      "extractor_version": ver, "model": it.get("embedder"), "produced_at": when,
                                      "confidence": None, "timeline": 1,
                                      "origin": {"source": prov.get("source") or dflt.get("source") or "api",
                                                 "author": prov.get("author") or dflt.get("author"),
                                                 "link": prov.get("link") or dflt.get("link"),
                                                 "span": "part" if part else "whole"}}})

    # ---- retrievers ------------------------------------------------------------------------------------------
    def create_retriever(self, ns: Namespace, body: dict, existing: dict | None = None) -> dict:
        """CreateRetrieverRequest, or with `existing` the whole new state of that retriever (patch_retriever)."""
        from . import models_registry
        from .stages import scope_id

        for s in body.get("stages") or []:  # F1: a rerank's `model` is an uploaded score model, checked on save
            prm = s.get("parameters") or (s.get("config") or {}).get("parameters") or {}
            sid = s.get("stage_id") or (s.get("config") or {}).get("stage_id")
            if sid == "rerank" and prm.get("model"):
                m = models_registry.resolve(ns, prm["model"])
                if m is None:
                    raise ApiError(422, f"rerank model '{prm['model']}' is not uploaded to this namespace "
                                        "(POST /v1/namespaces/{namespace_id}/models)")
                if (m.get("task_type") or "") != "score":
                    raise ApiError(422, f"rerank model '{prm['model']}' has task_type {m.get('task_type')!r}; a rerank "
                                        "needs a score model")

        try:  # a collection, or a bucket read as its objects, as Mixpeek allows a retriever's collections to name
            cols = [scope_id(ns, c) for c in body.get("collection_identifiers") or body.get("collections") or []]
        except NotFound as e:
            raise ApiError(404, str(e)) from None
        # Mixpeek's REST shape puts stage_id, parameters and run_if under config; a manifest writes them flat. Both are
        # taken and kept flat (as the manifest export writes them)
        flat = []
        for s in body.get("stages") or []:
            cfg = s.get("config") if isinstance(s.get("config"), dict) else {}
            flat.append({**{k: v for k, v in s.items() if k != "config"}, **{k: v for k, v in cfg.items() if k not in s}})
        for st in flat:  # Mixpeek's legacy query field `text` means `value` (TextQueryInput)
            for sr in (st.get("parameters") or {}).get("searches") or []:
                q = sr.get("query")
                if isinstance(q, dict) and q.get("text") is not None and q.get("value") is None:
                    sr["query"] = {**{k: v for k, v in q.items() if k != "text"}, "value": q["text"]}
        body = {**body, "stages": flat}
        for i, s in enumerate(body.get("stages") or []):
            if not s.get("stage_id"):
                raise ApiError(422, f"stage {i} ({s.get('stage_name') or 'unnamed'}) has no stage_id; each stage needs stage_id "
                                    "(e.g. feature_search), stage_name and parameters")
            if s.get("stage_id") not in STAGES:
                raise ApiError(422, f"stage '{s.get('stage_id')}' ({s.get('stage_name')}) is not available here; "
                                    f"stages: {', '.join(sorted(STAGES))}")
            cond = (s.get("parameters") or {}).get("conditions")
            if s.get("stage_id") == "attribute_filter" and isinstance(cond, dict) and "field" in cond and "operator" in cond:
                # Mixpeek reads conditions as a LogicalOperator (AND / OR / NOT, or field-name shorthand) and refuses a
                # bare condition (measured on Cloud, 12-09); refused the same way here so it fails before Cloud
                raise ApiError(422, f"stage '{s.get('stage_name')}': conditions must be a LogicalOperator, e.g. "
                                    "{\"AND\": [{\"field\", \"operator\", \"value\"}]}, or give field, operator and value "
                                    "at the top level of parameters; a bare condition under conditions is refused by Mixpeek")
        from . import planner as pl

        try:  # a planner block (Mixpeek's PlannerConfig) runs on execute: minipeek/planner.py
            plan = pl.check(body.get("planner"), cols, lambda c: scope_id(ns, c), STAGES)
        except NotFound as e:
            raise ApiError(404, str(e)) from None
        except pl.PlannerError as e:
            raise ApiError(422, str(e)) from None
        rec = {"retriever_name": body["retriever_name"], "description": body.get("description"), "collection_ids": cols,
               "stages": body.get("stages") or [], "input_schema": body.get("input_schema") or {},
               "metadata": body.get("metadata") or {}, "created_at": now(), **({"planner": plan} if plan else {})}
        if existing is not None:
            keep = {k: v for k, v in existing.items() if k not in rec and k != "planner"}
            rec = {**keep, **rec, "retriever_id": existing["retriever_id"], "created_at": existing.get("created_at"),
                   "updated_at": now()}
        try:
            out = ns.put("retrievers", rec)
            events.emit("resource", ns.name, action="updated" if existing else "created", type="retriever",
                        name=rec["retriever_name"])
            return out
        except Conflict as e:
            raise ApiError(409, str(e)) from None

    PATCHABLE = ("retriever_name", "description", "tags", "metadata", "planner", "display_config",
                 "collection_identifiers", "collections", "stages", "input_schema")

    def patch_retriever(self, ns: Namespace, ident: str, body: dict) -> dict:
        """PatchRetrieverRequest: the fields sent replace the stored ones (a planner block whole, as Mixpeek replaces
        it), and the result is checked as a create is. input_schema may only grow: removing a field or changing its
        type is refused, as on Mixpeek. Publishing fields are refused: minipeek publishes nothing."""
        from .stages import scope_name

        r = self._get(ns, "retrievers", ident)
        if not isinstance(body, dict):
            raise ApiError(422, "the body must be an object")
        unknown = set(body) - set(self.PATCHABLE)
        if unknown & {"visibility", "marketplace_listing_id", "requires_subscription", "read_consistency"}:
            raise ApiError(422, f"{sorted(unknown)} not implemented in minipeek: it publishes nothing and reads one store")
        if unknown:
            raise ApiError(422, f"unknown field(s) {sorted(unknown)}")
        if "input_schema" in body:
            old, new = r.get("input_schema") or {}, body["input_schema"] or {}
            broke = [f"removes '{k}'" for k in old if k not in new] + [
                f"changes the type of '{k}'" for k in old if k in new and isinstance(old[k], dict) and isinstance(new[k], dict)
                and old[k].get("type") != new[k].get("type")] + [
                f"makes '{k}' newly required" for k in old if k in new and isinstance(new[k], dict)
                and new[k].get("required") and not (old[k] or {}).get("required")]
            if broke:
                raise ApiError(422, "input_schema changes must not break callers: the patch " + "; ".join(broke)
                               + ". Clone the retriever for a breaking change.")
        full = {"retriever_name": r["retriever_name"], "description": r.get("description"),
                "collection_identifiers": [scope_name(ns, c) for c in r["collection_ids"]], "stages": r["stages"],
                "input_schema": r.get("input_schema") or {}, "metadata": r.get("metadata") or {},
                "planner": r.get("planner"), **{k: v for k, v in body.items() if k != "collections"}}
        if "collections" in body:
            full["collection_identifiers"] = body["collections"]
        out = self.create_retriever(ns, full, existing=r)
        for k in ("tags", "display_config"):
            if k in body:
                out[k] = body[k]
        if "planner" in body and not body["planner"]:
            out.pop("planner", None)
        ns.put("retrievers", out)
        return out

    def execute(self, ns: Namespace, ret_ident: str, body: dict, *, mode: str | None = None,
                taxonomy_id: str | None = None) -> dict:
        """mode and taxonomy_id are recorded on the execution row (a taxonomy's matching runs as mode taxonomy); they
        are not request fields. A retriever with a planner block is routed first (minipeek/planner.py).
        target_collection_id writes the results into that collection (_write_out)."""
        target = body.get("target_collection_id")
        if target:  # refused before the retriever runs, so a call that cannot be recorded makes no outside call
            if body.get("stream"):
                raise ApiError(422, "target_collection_id is not available with stream=true")
            target = self._get(ns, "collections", target)["collection_id"]
            out = self.execute(ns, ret_ident, {k: v for k, v in body.items() if k != "target_collection_id"},
                               mode=mode, taxonomy_id=taxonomy_id)
            return {**out, "written_to": self._write_out(ns, self._get(ns, "retrievers", ret_ident), out, target)}
        r = self._get(ns, "retrievers", ret_ident)
        if not r.get("planner"):
            return self._rollup(self._run(ns, r, body, mode, taxonomy_id), body)
        from . import planner as pl

        served, routing, pipes = pl.route(ns, r, body)
        if served is None:
            raise ApiError(409, "No path of this retriever can serve this call.", retryable=True, routing=routing)
        out = self._run(ns, served, body, mode, taxonomy_id, routing=routing)
        rel = (routing or {}).get("release") or {}
        if rel.get("stage") == "interleave":  # V1's page team-drafted with the candidate's (services._interleaved)
            try:  # a candidate that fails leaves V1's page as it is
                other = self._run(ns, pipes[rel["candidate"]], body, "interleave")
            except ApiError as e:
                rel["error"] = e.message[:200]
                return out
            docs = out["documents"]
            by_id = {d.get("document_id"): d for d in other["documents"]}
            by_id.update({d.get("document_id"): d for d in docs})
            shown = pl.interleave([d.get("document_id") for d in docs], [d.get("document_id") for d in other["documents"]],
                                  out["execution_id"])[: max(len(docs), 1)]
            shown = [(d, rel["candidate"] if v == pl.V2 else pl.DEFAULT_PATH) for d, v in shown]
            rel["shown"] = shown
            out["documents"] = out["results"] = [{**by_id[d], "_variant": v} for d, v in shown]
            out["pagination"] = {"total": len(out["documents"])}
        return self._rollup(out, body)

    @staticmethod
    def _rollup(out: dict, body: dict) -> dict:
        """settings.rollup: one result per ancestor, its best document, in rank order. "root" (or "object") rolls up
        to the object every piece came from; a level's name to that level's document (each piece carries ancestors).
        A document with no such ancestor is its own group only when it is at that level itself."""
        level = ((body or {}).get("settings") or {}).get("rollup")
        if not level:
            return out
        seen, kept = set(), []
        for d in out.get("documents") or []:
            if level in ("root", "object"):
                key = d.get("root_object_id")
            else:
                key = (d.get("ancestors") or {}).get(level) or (d.get("document_id") if d.get("level") == level else None)
            if key is None or key in seen:
                continue
            seen.add(key)
            kept.append({**d, "rollup": {"level": level, "id": key}})
        out = {**out, "documents": kept, "results": kept}
        out["pagination"] = {**(out.get("pagination") or {}), "total": len(kept)}
        return out

    def _write_out(self, ns: Namespace, r: dict, out: dict, target: str) -> dict:
        """The results as documents of `target`, as Mixpeek's push shape writes them (api/retrievers/write_out.py): the
        result's own fields, the source document's stored vectors, and the execution in the lineage. The id derives
        from the source document and the target, so the same source written again updates its document in place."""
        import hashlib

        envelope = {"document_id", "collection_id", "internal_id", "namespace_id", "score", "scores", "created_at", "updated_at",
                    "vectors", "document_blobs", "vector_hydration_incomplete", "searchable_at", "feature_uri"}
        usable = [d for d in out["documents"] if d.get("document_id")]
        sources = r.get("collection_ids") or []
        stored = {x["document_id"]: x for cid in sources if ns.find("collections", cid) for x in ns.rows("collections", cid)}
        docs = {}
        for d in usable:
            src, sid = stored.get(d["document_id"]) or {}, d["document_id"]
            cid = d.get("collection_id") or (sources[0] if len(sources) == 1 else None)
            doc_id = "doc_" + hashlib.sha256(f"{target}:{sid}".encode()).hexdigest()[:24]
            docs.setdefault(doc_id, {
                **{k: v for k, v in d.items() if k not in envelope and not k.startswith("_")}, "document_id": doc_id,
                **({"_vectors": src["_vectors"]} if src.get("_vectors") else {}),
                "_internal": {"lineage": {"source_type": "collection", "source_collection_id": cid, "source_document_id": sid,
                                          "path": f"{cid}/{target}",
                                          "chain": [{"collection_id": cid, "feature_extractor_id": "_retriever_execution_v1",
                                                     "document_id": sid, "execution_id": out["execution_id"],
                                                     "retriever_id": r["retriever_id"], "score": d.get("score")}]}}})
        if docs:
            self.upsert_documents(ns, target, list(docs.values()))
        return {"collection_id": target, "documents_written": len(docs), "documents_skipped": len(out["documents"]) - len(usable)}

    def execute_adhoc(self, ns: Namespace, body: dict) -> dict:
        """POST /v1/retrievers/execute: stages, collections and inputs given in the call, nothing saved (Mixpeek's ad hoc
        execute, which replays an execution from its resource.executed event)."""
        from .stages import scope_id

        try:
            cols = [scope_id(ns, c) for c in body.get("collection_identifiers") or body.get("collections") or []]
        except NotFound as e:
            raise ApiError(404, str(e)) from None
        flat = []
        for st in body.get("stages") or []:
            cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
            flat.append({**{k: v for k, v in st.items() if k != "config"}, **{k: v for k, v in cfg.items() if k not in st}})
        r = {"retriever_id": "adhoc", "retriever_name": "adhoc", "collection_ids": cols, "stages": flat,
             "input_schema": body.get("input_schema") or {}}
        return self._run(ns, r, body)

    def run_seeded(self, ns: Namespace, r: dict, seed: list[dict]) -> list[dict]:
        """A retriever run over these documents, as a collection it builds runs it: every result, as stored."""
        return self._run(ns, r, {}, "transform", seed=seed)["_rows"]

    def _run(self, ns: Namespace, r: dict, body: dict, mode: str | None = None, taxonomy_id: str | None = None,
             routing: dict | None = None, seed: list[dict] | None = None) -> dict:
        provided = dict(body.get("inputs") or {})
        inputs = dict(provided)
        for k, spec in (r.get("input_schema") or {}).items():
            if k not in inputs and isinstance(spec, dict) and "default" in spec:
                inputs[k] = spec["default"]
        ctx = Ctx(ns, r, inputs, r["collection_ids"])
        ctx.svc = self
        docs: list[dict] = []
        stats: dict[str, dict] = {}
        t_all = time.perf_counter()
        if body.get("filters"):
            docs = [d for d in ctx.pool() if matches(d, body["filters"])]
            ctx.first = False
        if seed is not None:
            first = next(iter(r["stages"]), {})
            if first.get("stage_id") == "feature_search":  # it searches the collections it names, else the source
                named = (first.get("parameters") or {}).get("collection_identifiers") or []
                ctx.collection_ids = [ctx.collection_id(c) for c in named] or ctx.collection_ids
            else:
                docs, ctx.first = seed, False
        for s in r["stages"]:
            t0 = time.perf_counter()
            fn = STAGES.get(s["stage_id"])
            if fn is None:
                raise ApiError(422, f"stage '{s['stage_id']}' is not available here")
            run_if = s.get("run_if") or (s.get("config") or {}).get("run_if")
            if run_if and not matches({"INPUT": inputs, "CONTEXT": ctx.context}, run_if):
                # as Mixpeek: a stage whose run_if is false is skipped, and its input passes through
                stats[s.get("stage_name") or s["stage_id"]] = {"stage_id": s["stage_id"], "skipped": "run_if",
                                                              "input_count": len(docs), "output_count": len(docs)}
                continue
            if s["stage_id"] == "attribute_filter":
                # as Mixpeek: a filter on an input the call did not pass (and the schema gives no default) is refused,
                # since it would filter nothing; skip it with run_if instead
                miss = sorted(set(re.findall(r"\{\{\s*INPUT\.([\w]+)", json.dumps(s.get("parameters") or {}))) - set(inputs))
                if miss:
                    raise ApiError(422, f"Stage '{s.get('stage_name')}' filters on input '{miss[0]}', which was not provided "
                                        "and has no default, so the stage would filter nothing. Pass the input, give it a "
                                        "default in input_schema, or skip the stage with run_if when it is absent.")
            n_in = len(docs)
            ctx.where = None
            if s.get("pre_filters") and catalog.stage_type(s["stage_id"]) == "filter":
                # as Mixpeek: a filter stage sees only the documents its pre_filters keep, before it searches
                dropped: list[str] = []
                ctx.where = stage_filter(s["pre_filters"], inputs, dropped)
                ctx.warnings.extend(f"stage '{s.get('stage_name')}': a pre_filters condition on {d.strip('{} ')} was "
                                    "dropped, because that input was not passed and has no default" for d in dropped)
                if ctx.where and not ctx.first:
                    docs = [d for d in docs if matches(d, ctx.where)]
            # a first stage reads the collection: the documents it processed are the ones it read from the store
            read_store = ctx.first and s.get("stage_type") == "filter"
            n_read = len(ctx.pool()) if read_store else n_in
            if read_store and s["stage_id"] == "attribute_filter":
                ctx.warnings.extend(w for w in self._index_advisories(ns, r, s.get("parameters") or {})
                                    if w not in ctx.warnings)
            ctx.meta = {}
            try:
                raw = catalog.resolve(s["stage_id"], s.get("parameters")) or {}
                # as Mixpeek's render_stage_parameters: INPUT and CONTEXT render in every parameter, except those a stage
                # renders itself per document (executor DEFERRED_TEMPLATE_PARAMS), which keep their INPUT-only render here
                held = DEFERRED_PARAMS + DEFERRED_PARAMS_BY_STAGE.get(s["stage_id"], ())
                params = {k: render(v, inputs, None if k in held else ctx.context) for k, v in raw.items()} \
                    if isinstance(raw, dict) else render(raw, inputs)
                from . import shared_core

                if shared_core.routed(s["stage_id"]):
                    # Mixpeek's own stage class over minipeek's store (design step 4, opt-in by MINIPEEK_SHARED_STAGES)
                    from .mvs_provider import LocalVectorStoreProvider

                    docs, smeta = shared_core.run_stage_sync_in_loop(
                        s["stage_id"], {**s, "parameters": params}, [] if ctx.first else docs, inputs, ns.id,
                        list(getattr(ctx, "collection_ids", None) or r.get("collection_ids") or []),
                        LocalVectorStoreProvider(self.store))
                    ctx.meta = {**smeta, "ran": "mixpeek stage class"}
                else:
                    docs = fn(docs, params, ctx)
            except StageError as e:
                raise ApiError(422, f"stage {s.get('stage_name')}: {e}") from None
            ctx.first = False
            ctx.where = None
            alias = s.get("output_alias") or (s.get("config") or {}).get("output_alias")
            if alias:
                # as Mixpeek (executor: state.context[output_alias] = documents): later stages read these documents
                # as CONTEXT.<alias>, whatever the stages between them do to the running list
                ctx.context[alias] = [dict(x) for x in docs]
            # the counts Mixpeek's filter and sort stages report in their metadata, beside a stage's own
            meta = {**({"documents_processed": n_read, "documents_matched": len(docs)} if s.get("stage_type") == "filter"
                       else {}),
                    # Mixpeek's attribute_filter reports its mode and counts as filter_diagnostics (diagnostics reads it)
                    **({"filter_mode": "boolean", "filter_diagnostics": {"mode": "boolean", "input_count": n_read,
                                                                         "output_count": len(docs)}}
                       if s["stage_id"] == "attribute_filter" else {}),
                    # feature_search names what it searched where, as Mixpeek's stage metadata (steps reads it)
                    **({"feature_uris": [x.get("feature_uri") for x in params.get("searches") or [] if isinstance(x, dict)],
                        "collection_ids_queried": list(r.get("collection_ids") or [])}
                       if s["stage_id"] == "feature_search" else {}),
                    **({"documents_sorted": len(docs), "sort_field": params.get("field"),
                        "sort_direction": params.get("direction")} if s.get("stage_type") == "sort" else {}),
                    **(ctx.meta or {})}
            stats[s.get("stage_name") or s["stage_id"]] = {"stage_id": s["stage_id"], "input_count": n_in,
                                                          "output_count": len(docs),
                                                          # a search stage Mixpeek may serve from its stage cache;
                                                          # minipeek has none, so it never hits
                                                          **({"cache_hit": False, "stage_cache_hit": False}
                                                             if s["stage_id"] == "feature_search" else {}),
                                                          "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                                                          **({"metadata": meta} if meta else {})}
        total = len(docs)
        page_of = _page_request(body)
        if seed is None and not page_of and not body.get("limit"):
            # Mixpeek's default page: the pipeline's declared breadth, else cursor with limit 10
            # (services._apply_declared_breadth_default)
            page_of = {"method": "cursor", "size": report.declared_breadth(r.get("stages") or []) or 10, "offset": 0}
        if page_of:
            docs = docs[page_of["offset"]: page_of["offset"] + page_of["size"]]
        elif body.get("limit"):
            docs = docs[: int(body["limit"])]
        objs: dict = {}
        out = [self._retrieved(ns, d, bool(body.get("return_vectors")), objs) for d in docs]
        events.emit("execute", ns.name, retriever=r["retriever_name"], inputs=inputs, results=len(out),
                    ms=round((time.perf_counter() - t_all) * 1000, 2))
        exe = new_id("executions")
        from .signal_store import remember_execution

        remember_execution(exe, r["retriever_id"], inputs)
        from .signal_store import record_execution

        record_execution(ns, execution_id=exe, retriever=r, status="completed",
                         duration_ms=(time.perf_counter() - t_all) * 1000, results_count=len(out),
                         execution_mode=mode or ("adhoc" if r["retriever_id"] == "adhoc" else "standard"),
                         warnings=ctx.warnings, taxonomy_id=taxonomy_id, inputs=inputs, **planner_served(routing),
                         stage_statistics={"stages": stats, "total_duration_ms": round((time.perf_counter() - t_all) * 1000, 2)})
        if r["retriever_id"] != "adhoc":
            from . import platform_events

            platform_events.executed(ns, r, exe, inputs, [d.get("document_id") for d in out])
        took = (time.perf_counter() - t_all) * 1000
        for name, st in stats.items():  # Mixpeek's StageStatistics: the stage's kind under metadata, efficiency out/in
            st.setdefault("efficiency", st["output_count"] / st["input_count"] if st.get("input_count") else 0.0)
            sid = st.pop("stage_id", None)
            st["metadata"] = {"stage_name": sid, "stage_id": sid, "stage_instance": name, **(st.get("metadata") or {})}
        interp = report.interpretation(r, provided, out)
        unread = report.unconsumed_warning(interp["ignored_input_keys"])
        warnings = list(ctx.warnings) + ([unread] if unread and unread not in ctx.warnings else [])
        return {"retriever_id": r["retriever_id"], "execution_id": exe, "status": "completed", "documents": out,
                **({"results": out} if body.get("include_legacy_results") else {}),
                "pagination": _page_answer(page_of, len(out), total, exe, list(stats)[-1] if stats else "") if page_of else
                              {"method": "cursor", "limit": int(body["limit"]) if body.get("limit") else None,
                               "returned": len(out), "total": total, "cursor": None, "has_next": False},
                "stage_statistics": {"stages": stats, "total_duration_ms": round(took, 2)},
                # Mixpeek's steps, one sentence per stage; the time is left out, it is in stage_statistics
                "steps": report.steps(stats, interp),
                "warnings": warnings, "degraded": [], "enrichment_skipped_stages": [],
                "interpretation": interp, "diagnostics": report.diagnostics(stats, len(out)),
                # minipeek reads its own store, where every acknowledged write is visible to the next read: no replica,
                # no cached page, so every execute is Mixpeek's 'strong'
                "consistency_mode": "strong",
                "completeness": {"embeddings": "complete", "page": "complete", "overall": "complete"},
                # minipeek bills nothing: Mixpeek answers a run with no billing path as unmetered
                "budget": {"credits_used": 0.0, "credits_limit": None, "time_elapsed_ms": took, "time_limit_ms": None,
                           "tokens_used": 0, "llm_calls": 0, "metering": "unmetered"},
                # Mixpeek's ExecuteRetrieverResponse.routing: present when the planner is on
                "routing": routing if routing and routing.get("adaptation") == "on" else None,
                **({"_rows": docs} if seed is not None else {})}

    def _index_advisories(self, ns: Namespace, r: dict, params: dict) -> list[str]:
        return self.filter_index_advisories(ns, r.get("collection_ids") or [], params)

    def filter_index_advisories(self, ns: Namespace, collection_ids: list[str], params: dict) -> list[str]:
        """Mixpeek's advisory for an attribute_filter reading the store on a field with no payload index: the
        namespace's indexes (its own, or Cloud's defaults) and its searched collections' are the indexed fields, and
        the collections' output_schema says which fields exist and of what type."""
        from .server import _ns_defaults

        idx = ns.record.get("payload_indexes") or _ns_defaults().get("payload_indexes") or []
        indexed = {p.get("field_name") for p in idx if isinstance(p, dict)}
        schemas: dict | None = None
        for cid in collection_ids:
            c = ns.find("collections", cid)
            if c is None:
                continue
            view = self.collection_view(ns, c)
            indexed |= {p.get("field_name") for p in view.get("payload_indexes") or [] if isinstance(p, dict)}
            props = (view.get("output_schema") or {}).get("properties") or {}
            if props:
                schemas = {**props, **(schemas or {})}
        return report.index_advisories(params, indexed, schemas, ns.id)

    def _retrieved(self, ns: Namespace, d: dict, vectors: bool, objs: dict) -> dict:
        """A retrieved document as Mixpeek's execute answers it: what brought it back (_evidence, its own piece when
        nothing was traversed), its score, edges and feature_uri, and document_blobs naming the source blobs it was
        made from (the object's file, its name, size and type)."""
        out = public(d, vectors, retrieval=True)
        out["_evidence"] = evidence_of(d)
        out.update({"score": d.get("score"), "feature_uri": d.get("feature_uri"), "edges": d.get("edges") or [],
                    "vector_hydration_incomplete": d.get("vector_hydration_incomplete")})
        it = d.get("_internal") or {}
        refs = []
        root = (it.get("lineage") or {}).get("root_object_id") or d.get("root_object_id")
        bucket = (it.get("lineage") or {}).get("root_bucket_id")
        for sb in it.get("source_blobs") or []:
            if bucket not in objs:  # the bucket's objects by id, read once per execute
                objs[bucket] = {o.get("object_id"): o for o in (ns.rows("buckets", bucket) if bucket and ns.find("buckets", bucket) else [])}
            obj = objs[bucket].get(root)
            bl = next((blob_view(b, root) for b in (obj or {}).get("blobs") or [] if b.get("property") == sb.get("blob_property")), None)
            if bl is None:
                continue
            det = bl["details"]
            refs.append({"field": bl["property"], "role": "source", "type": bl["type"],
                         "url": bl["properties"].get("url") or bl["properties"].get("value"), "filename": det.get("filename"),
                         "size_bytes": det.get("size_bytes"), "content_type": det.get("mime_type"), "checksum": det.get("hash"),
                         "created_at": None, "source_blob_id": bl["blob_id"], "presigned_url": None, "unavailable_reason": None})
        out["document_blobs"] = refs
        return out

    # ---- taxonomies ------------------------------------------------------------------------------------------
    def _config_ids(self, ns: Namespace, cfg):
        """A taxonomy config's names as ids, at any depth: `retriever: <name>` -> retriever_id, `collection: <name>`
        -> collection_id (the reverse of Mixpeek's exporter's _portable_taxonomy_config)."""
        if isinstance(cfg, dict):
            out = {}
            for k, v in cfg.items():
                if k == "retriever" and isinstance(v, str) and "retriever_id" not in cfg:
                    out["retriever_id"] = self._get(ns, "retrievers", v)["retriever_id"]
                elif k == "collection" and isinstance(v, str) and "collection_id" not in cfg:
                    out["collection_id"] = self._get(ns, "collections", v)["collection_id"]
                else:
                    out[k] = self._config_ids(ns, v)
            return out
        if isinstance(cfg, list):
            return [self._config_ids(ns, x) for x in cfg]
        return cfg

    COLLECTION_MUTABLE = ("collection_name", "description", "taxonomy_applications", "enabled", "schedule",
                          "alert_applications", "cluster_applications", "retriever_enrichments", "tiering",
                          "input_mappings", "document_schema", "schema_validation", "feature_extractor_parameters",
                          "field_passthrough", "include_all_source_fields", "metadata")

    def patch_collection(self, ns: Namespace, ident: str, updates: dict) -> dict:
        """PATCH /v1/collections/{c}: Mixpeek's mutable fields (CollectionMutableField) and its refusals. source
        only detaches ({"type": "none"}); input_mappings, feature_extractor_parameters and field_passthrough land on
        the feature extractor; anything else is refused naming the mutable fields and the clone route."""
        if not isinstance(updates, dict):
            raise ApiError(422, "the body is the fields to change")
        c = dict(self._get(ns, "collections", ident))
        updates = dict(updates)
        if "source" in updates:
            src = updates.pop("source")
            if (src.get("type") if isinstance(src, dict) else src) != "none":
                raise ApiError(422, 'source can only be DETACHED via {"type": "none"} (makes the collection standalone '
                                    "after a completed migration). Changing source between bucket/collection types is "
                                    "immutable; clone the collection instead (POST /v1/collections/{id}/clone).")
            c["source"] = {"type": "none"}
        rejected = sorted(k for k in updates if k not in self.COLLECTION_MUTABLE)
        if rejected:
            raise ApiError(422, f"Cannot update immutable fields: {', '.join(rejected)}. Mutable fields: "
                                f"{', '.join(sorted(self.COLLECTION_MUTABLE))}. To change immutable fields like "
                                "'source', clone the collection instead (POST /v1/collections/{collection_id}/clone).")
        if updates.get("document_schema") is not None:
            from .doc_schema import schema_error

            err = schema_error(updates["document_schema"])
            if err:
                raise ApiError(422, f"Invalid document_schema: {err}")
        fe = dict(c.get("feature_extractor") or {})
        for k, v in updates.items():
            if k == "input_mappings":
                fe["input_mappings"] = v
            elif k == "feature_extractor_parameters":
                fe["parameters"] = {**(fe.get("parameters") or {}), **(v or {})}
            elif k == "field_passthrough":
                fe["field_passthrough"] = v
            elif k == "retriever_enrichments":
                c[k] = self.validate_retriever_enrichments(ns, v, check_retrievers=True)
            elif k == "taxonomy_applications":
                c[k] = [{**a, "taxonomy_id": self._get(ns, "taxonomies", a.get("taxonomy_id") or a.get("taxonomy"))["taxonomy_id"]}
                        for a in v or []]
                self._attachable(ns, c, c[k])
            else:
                c[k] = v
        c["feature_extractor"] = fe
        c["updated_at"] = now()
        ns.put("collections", c)
        return self.collection_view(ns, c)

    def taxonomy_attach_error(self, ns: Namespace, tax: dict, coll: dict) -> str | None:
        """Why a taxonomy cannot attach to a collection, as Mixpeek's attach check refuses it: a source_type vector
        input names a vector the collection stores, by its index's name, column name or storage name (never a generic
        "embedding")."""
        maps = (tax.get("config") or {}).get("input_mappings") or []
        vec = [m.get("path") for m in maps if isinstance(m, dict) and m.get("source_type") == "vector"]
        if not vec:
            return None
        names: set = set()
        shown = self.collection_view(ns, coll) if coll.get("collection_id") else coll  # one being created is not stored yet
        for v in shown.get("vector_indexes") or []:
            idx = v.get("index") if isinstance(v.get("index"), dict) else {}
            names |= {v.get("name"), v.get("column_name"), idx.get("name")}
        valid = sorted(n for n in names - {None, ""} if isinstance(n, str))
        label = coll.get("collection_name") or coll.get("collection_id")
        for path in vec:
            if path in valid:
                continue
            if not valid:
                return f"Collection '{label}' has no vector fields"
            return f"Vector path '{path}' not found among collection '{label}' vector indexes. Valid paths: {', '.join(valid)}"
        return None

    def _attachable(self, ns: Namespace, coll: dict, apps: list[dict]) -> None:
        for a in apps or []:
            tax = ns.find("taxonomies", a.get("taxonomy_id") or a.get("taxonomy") or "")
            err = self.taxonomy_attach_error(ns, tax, coll) if tax is not None else None
            if err:
                raise ApiError(400, err)

    def create_taxonomy(self, ns: Namespace, body: dict) -> dict:
        """A flat taxonomy, from inline labels (the manifest form, with match_on) or the API form (a retriever over
        a label collection)."""
        rec = {"taxonomy_name": body.get("taxonomy_name") or body.get("name"), "description": body.get("description"),
               "config": body.get("config") or {}, "labels": body.get("labels") or [], "match_on": body.get("match_on"),
               "match_field": body.get("match_field"), "target_field": body.get("target_field") or "taxonomy", "created_at": now()}
        # names resolve to ids when the taxonomy is made, as Mixpeek's API stores them; a missing retriever or source
        # collection fails here, not as a taxonomy that matches nothing (Cloud's manifest path kept names and enriched
        # zero documents, measured 12-09)
        cfg = rec["config"] = dict(rec["config"])
        cfg = rec["config"] = self._config_ids(ns, cfg)  # `retriever: <name>` / `collection: <name>`, as Cloud's apply
        if cfg.get("retriever_id"):
            cfg["retriever_id"] = self._get(ns, "retrievers", cfg["retriever_id"])["retriever_id"]
        if (cfg.get("source_collection") or {}).get("collection_id"):
            cfg["source_collection"] = {**cfg["source_collection"], "collection_id": self._get(
                ns, "collections", cfg["source_collection"]["collection_id"])["collection_id"]}
        if rec["labels"]:
            if not rec["match_on"]:
                raise ApiError(422, "a taxonomy with inline labels needs match_on, the feature URI the labels are embedded in")
            out = embed.parse_uri(rec["match_on"])[2]
            texts = [f"{l['label']}: {l.get('description') or ''}".strip() for l in rec["labels"]]
            rec["label_vectors"] = embed.embedder(out).text(texts, role="document").tolist()
        try:
            out = ns.put("taxonomies", rec)
            events.emit("resource", ns.name, action="created", type="taxonomy", name=rec["taxonomy_name"])
            platform_events.change(ns, "taxonomy.created", "insert",
                                   {"taxonomy_id": out.get("taxonomy_id"), "taxonomy_name": out.get("taxonomy_name"),
                                    "taxonomy_type": (out.get("config") or {}).get("taxonomy_type") or "flat",
                                    "namespace_id": ns.id, "version": out.get("version", 1)})
            return out
        except Conflict as e:
            raise ApiError(409, str(e)) from None

    def apply_taxonomy(self, ns: Namespace, tax: dict, coll_ident: str | None, document_ids: list[str] | None = None,
                       samples: list[dict] | None = None) -> dict:
        """Label a collection's documents and write them; with `samples`, label copies of those documents and write
        nothing (Cloud's taxonomy execute, a test of the config)."""
        if samples is not None:
            c, rows = {"collection_id": None}, [copy.deepcopy(d) for d in samples]
            sel = rows
        else:
            c = self._get(ns, "collections", coll_ident)
            rows = ns.rows("collections", c["collection_id"])
            sel = [d for d in rows if document_ids is None or d["document_id"] in set(document_ids)]
        field = tax.get("target_field") or "taxonomy"
        n = skipped = 0
        if tax.get("labels"):
            out = embed.parse_uri(tax["match_on"])[2]
            lv = np.asarray(tax["label_vectors"], dtype=np.float32)
            for d in sel:
                v = embed.match_vector(d, out, tax.get("match_field"))
                if v is None:
                    skipped += 1
                    continue
                sc = lv @ np.asarray(v, dtype=np.float32)
                i = int(np.argmax(sc))
                # As Mixpeek stores it: the label string at the target field, its score on the taxonomy's assignment
                # under enrichments.taxonomies, so a filter or an acceptance step on product_category reads the label.
                d[field] = tax["labels"][i]["label"]
                d.setdefault("enrichments", {}).setdefault("taxonomies", []).append(
                    {"taxonomy_id": tax["taxonomy_id"], "label": tax["labels"][i]["label"], "score": float(sc[i])})
                n += 1
        else:
            cfg = tax["config"]
            ret = cfg.get("retriever_id") or cfg.get("retriever")
            top_k = int(cfg.get("top_k") or 1)
            prefix = re.sub(r"[^a-z0-9]+", "_", (tax["taxonomy_id"][4:] if tax["taxonomy_id"].startswith("tax_")
                                                 else tax["taxonomy_id"]).lower()).strip("_") or "taxonomy"
            base = f"_taxonomy_{prefix}_"
            missing_what = None
            for d in sel:
                inputs = {}
                for m in cfg.get("input_mappings") or []:
                    st = m.get("source_type", "payload")
                    inputs[m["input_key"]] = (m.get("override") if st == "literal" else
                                              _vector_at(d, m.get("path")) if st == "vector" else get(d, m.get("path")))
                    if st != "literal" and inputs[m["input_key"]] in (None, "", []):
                        missing_what = (f"vector {m.get('path')}" if st == "vector"
                                        else f"text at match_field {m.get('path')!r}")
                if missing_what and any(v in (None, "", []) for v in inputs.values()):
                    skipped += 1  # nothing to match on: named below, never matched against an empty query
                    continue
                res = self.execute(ns, ret, {"inputs": inputs, "limit": top_k}, mode="taxonomy",
                                   taxonomy_id=tax["taxonomy_id"])["documents"]
                if not res:
                    continue
                top = res[0]
                fields = (cfg.get("source_collection") or {}).get("enrichment_fields")
                if fields:
                    # as Mixpeek merges them (engine/taxonomies/modules/enrichment.merge_enrichment_fields): each field at
                    # the document's top level under its own name or target_field; replace takes the best match's
                    # value, append collects the values of the first top_k matches
                    for f in fields:
                        f = {"field_path": f} if isinstance(f, str) else f
                        name = f.get("target_field") or f["field_path"]
                        if (f.get("merge_mode") or "replace") == "append" and top_k > 1:
                            vals = []
                            for x in res[:top_k]:
                                v = get(x, f["field_path"])
                                if v is not None:
                                    vals.extend(v if isinstance(v, list) else [v])
                            d[name] = vals or None
                        else:
                            d[name] = get(top, f["field_path"])
                else:
                    d.setdefault("_internal", {})["_taxonomy_data"] = {k: v for k, v in top.items() if not k.startswith("_")}
                # As Mixpeek materialises a flat taxonomy (engine/taxonomies/processors.materialized_assignment_fields):
                # the best match under _internal._taxonomy_<prefix>_*, and with top_k above 1 every kept match, ranked
                label = lambda x: x.get("label") or x.get("name") or x.get("title") or x.get("cluster_label")  # noqa: E731
                it = d.setdefault("_internal", {})
                it.update({f"{base}taxonomy_id": tax["taxonomy_id"], f"{base}id": top.get("document_id"),
                           f"{base}label": label(top), f"{base}score": top.get("score"),
                           f"{base}source_document_id": d.get("document_id")})
                if top_k > 1:
                    it[f"{base}assignments"] = [{"id": x.get("document_id"), "label": label(x), "score": x.get("score")}
                                                for x in res[:top_k]]
                n += 1
        if samples is not None:
            return {"labelled": sel, "documents_enriched": n, "documents_skipped": skipped}
        ns.write_rows("collections", c["collection_id"], rows)
        from . import triggers  # the assignments, for a taxonomy drift trigger's label distribution

        if tax.get("labels"):
            assigned = [d.get(field) for d in sel if isinstance(d.get(field), str)]
        else:
            assigned = [(d.get("_internal") or {}).get(f"{base}label") for d in sel]
        triggers.record_assignments(ns, tax["taxonomy_id"], assigned)
        out = {"taxonomy_id": tax["taxonomy_id"], "collection_id": c["collection_id"], "documents_enriched": n}
        if skipped:
            # named, so a taxonomy that matched nothing reads as unmatched documents rather than an empty success
            out["documents_skipped"] = skipped
            out["warnings"] = [f"{skipped} document(s) have no vector for {tax.get('match_on')} and no text at "
                               f"match_field {tax.get('match_field')!r}, so they were not classified"
                               if tax.get("labels") else
                               f"{skipped} document(s) have no {missing_what}, so they were not classified"]
        return out

    # ---- clusters --------------------------------------------------------------------------------------------
    def create_cluster(self, ns: Namespace, body: dict) -> dict:
        rec = {"cluster_name": body.get("cluster_name") or body.get("name") or new_id("clusters"),
               "collection_ids": [self._get(ns, "collections", c)["collection_id"] for c in body.get("collection_ids") or body.get("source_collections") or []],
               "vector_config": body.get("vector_config") or {"feature_uri": body.get("feature_uri"),
                                                              "clustering_method": ((body.get("algorithm") or {}).get("name") or "kmeans"),
                                                              "kmeans_parameters": (body.get("algorithm") or {}).get("parameters") or {}},
               "filters": body.get("filters"), "enrich_source_collection": bool(body.get("enrich_source_collection")),
               "description": body.get("description"), "created_at": now()}
        try:
            out = ns.put("clusters", rec)
            events.emit("resource", ns.name, action="created", type="cluster", name=rec["cluster_name"])
            platform_events.change(ns, "cluster.created", "insert",
                                   {"cluster_id": out.get("cluster_id"), "cluster_name": out.get("cluster_name"),
                                    "cluster_type": "vector", "namespace_id": ns.id,
                                    "collection_ids": list(rec["collection_ids"]),
                                    "output_collection_ids": list(rec["collection_ids"])})
            return out
        except Conflict as e:
            raise ApiError(409, str(e)) from None

    def execute_cluster(self, ns: Namespace, ident: str) -> dict:
        cl = self._get(ns, "clusters", ident)
        vc = cl["vector_config"]
        method = vc.get("clustering_method") or "kmeans"
        if method != "kmeans":
            raise ApiError(422, f"clustering_method '{method}' is not available here; minipeek runs kmeans")
        out = embed.parse_uri(vc["feature_uri"])[2]
        docs = [(cid, d) for cid in cl["collection_ids"] for d in ns.rows("collections", cid)
                if (d.get("_vectors") or {}).get(out) is not None and matches(d, cl.get("filters"))]
        if not docs:
            raise ApiError(422, f"no documents carry {vc['feature_uri']} in the cluster's collections")
        x = np.asarray([d["_vectors"][out] for _, d in docs], dtype=np.float32)
        kp = vc.get("kmeans_parameters") or vc.get("algorithm_params") or {}
        k = min(int(kp.get("n_clusters") or 8), len(docs))
        labels, centers = kmeans(x, k, int(kp.get("max_iter") or 300), int(kp.get("random_state") or 42))
        groups = []
        for g in range(k):
            members = [docs[i][1]["document_id"] for i in np.where(labels == g)[0]]
            groups.append({"cluster_id": f"cl_{g}", "label": f"cluster {g}", "num_members": len(members),
                           "member_document_ids": members})
        run = {"run_id": new_id("executions"), "cluster_id": cl["cluster_id"], "status": "COMPLETED", "groups": groups,
               "centroids": centers.tolist(), "completed_at": now()}
        # As Mixpeek writes a run (engine/clusters/entrypoint.py): an output collection named after the cluster, one
        # centroid document per cluster (is_centroid, cluster_id, cluster_label, member_count, the centroid as its
        # vector) and the members (is_centroid false, their cluster and distance to it). A flat taxonomy whose
        # retriever searches the centroids turns the clusters into labels (clusters -> taxonomies).
        oname = cl.get("output_collection_name") or cl["cluster_name"]
        oc = ns.find("collections", oname)
        if oc is None:
            oc = ns.put("collections", {"collection_name": oname, "description": f"output of cluster {cl['cluster_name']}",
                                        "source": {"type": "cluster", "cluster_ids": [cl["cluster_id"]]},
                                        "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1"},
                                        "taxonomy_applications": [], "metadata": {"cluster_id": cl["cluster_id"]},
                                        "enabled": True, "created_at": now(),
                                        "vector_indexes": [{"feature_uri": vc["feature_uri"], "name": out}]})
        cl["output_collection_name"], cl["output_collection_ids"] = oname, [oc["collection_id"]]
        odocs = []
        for g in range(k):
            idx = np.where(labels == g)[0]
            gid, glabel = f"cl_{g}", f"Cluster {g}"
            dist = np.linalg.norm(x[idx] - centers[g], axis=1) if len(idx) else np.zeros(0)
            odocs.append({"document_id": f"doc_c{cl['cluster_id']}_{g}", "cluster_id": gid, "is_centroid": True,
                          "cluster_label": glabel, "member_count": int(len(idx)), "member_ids": [],
                          "metadata": {"source_cluster_ref": cl["cluster_id"], "variance": float(dist.var()) if len(dist) else None,
                                       "intra_cluster_distance_mean": float(dist.mean()) if len(dist) else None,
                                       "intra_cluster_distance_max": float(dist.max()) if len(dist) else None},
                          "_vectors": {out: centers[g].astype(np.float32).tolist()}})
            for j, i in enumerate(idx):
                src = docs[i][1]
                odocs.append({"document_id": f"doc_m{cl['cluster_id']}_{src['document_id']}", "cluster_id": gid,
                              "is_centroid": False, "cluster_label": glabel, "source_document_id": src["document_id"],
                              "distance_to_centroid": float(dist[j]),
                              "metadata": {"source_cluster_ref": cl["cluster_id"]},
                              "_vectors": {out: x[i].tolist()}})
        ns.write_rows("collections", oc["collection_id"], [{**d, "collection_id": oc["collection_id"]} for d in odocs])
        run["output_collection_id"] = oc["collection_id"]
        cl["last_run"] = run
        ns.put("clusters", cl)
        if cl.get("enrich_source_collection"):
            for cid in cl["collection_ids"]:
                rows = ns.rows("collections", cid)
                by = {did: g["cluster_id"] for g in groups for did in g["member_document_ids"]}
                for d in rows:
                    if d["document_id"] in by:
                        d[f"cluster_{cl['cluster_name']}"] = by[d["document_id"]]
                ns.write_rows("collections", cid, rows)
        return {k: v for k, v in run.items() if k != "centroids"}

    # ---- the manifest ----------------------------------------------------------------------------------------
    def apply_manifest(self, text: str, mode: str = "upsert", dry_run: bool = False, params: dict | None = None) -> dict:
        from .manifest import apply

        r = apply(self, text, mode=mode, dry_run=dry_run, params=params or {})
        if not dry_run:
            nsr = next((x for x in r["resources"] if x["resource_type"] == "namespace"), {})
            events.emit("apply", nsr.get("name"), created=r["created_count"], updated=r["updated_count"], failed=r["failed_count"])
        return r

    def export_manifest(self, ns: Namespace, seed: bool = True, manifest_name: str | None = None) -> str:
        from .manifest import export

        return export(self, ns, seed=seed, manifest_name=manifest_name)


@functools.lru_cache(maxsize=1)
def _extractor_outputs() -> dict:
    p = Path(__file__).parent / "contract" / "extractor_outputs.json"
    return json.loads(p.read_text())["extractors"] if p.exists() else {}


def _schema_field(spec: dict) -> dict:
    """A bucket schema property as Cloud answers it inside an output_schema: every key its field model declares."""
    return {"type": None, "default": None, "items": None, "properties": None, "examples": None, "description": None,
            "enum": None, "required": False, **copy.deepcopy(spec if isinstance(spec, dict) else {})}


def _vector_index(vi: dict, known: dict) -> dict:
    """A collection's vector index as Cloud describes it for the same extractor output (display_name, description,
    type and the index's own descriptor), with the dimensions and inference names of the embedder minipeek runs for
    that output: the hashing embedder under MINIPEEK_EMBEDDINGS=hash, else the model contract/embeddings.json names."""
    desc = (known.get("vector_indexes") or {}).get(vi.get("name") or "")
    if not desc:
        return vi
    out = {**vi, **copy.deepcopy(desc)}
    idx = out.get("index")
    if isinstance(idx, dict):
        local = embed.local_model(vi.get("name") or "")
        idx.update({"dimensions": local["dimensions"], "inference_name": local["model"],
                    "inference_service_id": local["model"]})
    return out


@functools.lru_cache(maxsize=1)
def _passthrough_base() -> dict:
    p = Path(__file__).parent / "contract" / "passthrough_output_base.json"
    return json.loads(p.read_text())["properties"] if p.exists() else {}


def kmeans(x: np.ndarray, k: int, iters: int = 300, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ then Lloyd, in numpy."""
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.asarray(c)[None]) ** 2).sum(-1), axis=1)
        c.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
    centers = np.asarray(c)
    labels = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        labels = np.argmin(((x[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        new = np.asarray([x[labels == g].mean(0) if np.any(labels == g) else centers[g] for g in range(k)])
        if np.allclose(new, centers, atol=1e-6):
            break
        centers = new
    return labels, centers


# ---- retriever enrichments: Mixpeek's models (shared/retriever_enrichments/models.py) and task helpers
# (engine/retriever_enrichments/tasks.py, engine/pipelines/helpers/post_processing.py) ------------------------------
_ENRICH_SOURCE_TYPES = ("document_field", "constant", "source_blob")
_FLAT_SOURCE_TYPE_HINTS = {"payload": "document_field", "vector": "document_field", "literal": "constant",
                           "blob": "source_blob"}
_WRITE_BACK_MODES = ("first", "all_as_array", "concat")
_IDENTITY_FIELDS = ("document_id", "collection_id")


def _enrichment_config(c: Any, i: int) -> dict:
    """One RetrieverEnrichmentConfig, validated, with Mixpeek's defaults (execution_phase 4, priority 0, enabled,
    mode first, source path and value null)."""
    where = f"retriever_enrichments[{i}]"
    if not isinstance(c, dict):
        raise ApiError(422, f"{where}: a RetrieverEnrichmentConfig object")
    if not isinstance(c.get("retriever_id"), str) or not c["retriever_id"]:
        raise ApiError(422, f"{where}.retriever_id: Field required")
    ims, wbs = c.get("input_mappings"), c.get("write_back_fields")
    if not isinstance(ims, list) or not ims:
        raise ApiError(422, f"{where}.input_mappings: List should have at least 1 item")
    if not isinstance(wbs, list) or not wbs:
        raise ApiError(422, f"{where}.write_back_fields: List should have at least 1 item")
    mappings = []
    for j, m in enumerate(ims):
        w = f"{where}.input_mappings[{j}]"
        if isinstance(m, dict) and "source" not in m and "source_type" in m:  # EnrichmentInputMapping's flat-shape hint
            hint = _FLAT_SOURCE_TYPE_HINTS.get(m.get("source_type"))
            raise ApiError(422, f"{w}: Enrichment input mappings nest under 'source': "
                                '{"input_key": ..., "source": {"source_type": ..., "path" or "value": ...}}. '
                                f"Got source_type={m.get('source_type')!r} at the top level, which is the flat "
                                "retriever/taxonomy InputMapping shape, not an enrichment input mapping."
                                + (f" Use '{hint}' for source_type here." if hint else ""))
        if not isinstance(m, dict) or not isinstance(m.get("input_key"), str):
            raise ApiError(422, f"{w}.input_key: Field required")
        src = m.get("source")
        if not isinstance(src, dict):
            raise ApiError(422, f"{w}.source: Field required")
        if src.get("source_type") not in _ENRICH_SOURCE_TYPES:
            raise ApiError(422, f"{w}.source.source_type: Input should be {', '.join(map(repr, _ENRICH_SOURCE_TYPES))}")
        mappings.append({"input_key": m["input_key"], "source": {"source_type": src["source_type"],
                                                                  "path": src.get("path"), "value": src.get("value")}})
    fields = []
    for j, f in enumerate(wbs):
        w = f"{where}.write_back_fields[{j}]"
        if not isinstance(f, dict):
            raise ApiError(422, f"{w}: a WriteBackFieldMapping object")
        for k in ("source_field", "target_field"):
            if not isinstance(f.get(k), str):
                raise ApiError(422, f"{w}.{k}: Field required")
        mode = f.get("mode") or "first"
        if mode not in _WRITE_BACK_MODES:
            raise ApiError(422, f"{w}.mode: Input should be {', '.join(map(repr, _WRITE_BACK_MODES))}")
        fields.append({"source_field": f["source_field"], "target_field": f["target_field"], "mode": mode,
                       "type": f.get("type")})
    phase = c.get("execution_phase", 4)
    if phase not in (1, 2, 3, 4) or isinstance(phase, bool):
        raise ApiError(422, f"{where}.execution_phase: Input should be 1, 2, 3 or 4")
    prio = c.get("priority", 0)
    if not isinstance(prio, int) or isinstance(prio, bool) or not 0 <= prio <= 1000:
        raise ApiError(422, f"{where}.priority: an integer from 0 to 1000")
    sf = c.get("scroll_filters")
    if sf is not None and not isinstance(sf, dict):
        raise ApiError(422, f"{where}.scroll_filters: a LogicalOperator (AND/OR/NOT of conditions)")
    return {"retriever_id": c["retriever_id"], "input_mappings": mappings, "write_back_fields": fields,
            "execution_phase": phase, "priority": prio, "scroll_filters": sf, "enabled": bool(c.get("enabled", True))}


def _enrichment_inputs(mappings: list[dict], doc: dict) -> dict:
    """tasks._build_retriever_inputs: a document_field read by dot path (document_id and collection_id also from
    _internal), a constant as given; a field that resolves to nothing is left out, and source_blob is not read."""
    out: dict = {}
    for m in mappings:
        key, src = m.get("input_key"), m.get("source") or {}
        if not key:
            continue
        if src.get("source_type") == "document_field":
            path = src.get("path") or ""
            v = get(doc, path) if path else None
            if v is None and path in _IDENTITY_FIELDS:
                v = (doc.get("_internal") or {}).get(path)
            if v is not None:
                out[key] = v
        elif src.get("source_type") == "constant":
            out[key] = src.get("value")
    return out


def _write_back(results: list[dict], fields: list[dict]) -> dict:
    """tasks._extract_write_back_fields: first takes the top result's value, all_as_array every result's, concat
    joins them with ', '; a value that is missing is left out."""
    out: dict = {}
    for f in fields:
        src, tgt, mode = f.get("source_field") or "", f.get("target_field") or "", f.get("mode") or "first"
        if not src or not tgt:
            continue
        if mode == "first":
            v = get(results[0], src)
            if v is not None:
                out[tgt] = v
            continue
        vals = [v for v in (get(r, src) for r in results) if v is not None]
        if vals:
            out[tgt] = vals if mode == "all_as_array" else ", ".join(str(v) for v in vals)
    return out


def _add_enrichment_results(agg: dict, res: dict, cid: str) -> None:
    """post_processing.execute_collection_retriever_enrichments: one collection's counts into the batch's."""
    agg["collections_processed"] += 1
    agg["total_processed"] += res.get("processed", 0)
    agg["total_enriched"] += res.get("enriched", 0)
    agg["total_errors"] += res.get("errors", 0)
    for k, v in (res.get("skipped") or {}).items():
        agg["skipped"][k] = agg["skipped"].get(k, 0) + v
    if res.get("stage_calls_skipped_on_error"):
        agg["stage_calls_skipped_on_error"] = agg.get("stage_calls_skipped_on_error", 0) + int(res["stage_calls_skipped_on_error"])
    if len(agg["error_details"]) < 20:
        for err in (res.get("error_details") or [])[:5]:
            agg["error_details"].append({**err, "collection_id": cid})


class _BatchProgress:
    """Mixpeek's BatchProgress for a running batch, kept on bt["progress"] (a plain dict, saved with the batch).

    minipeek runs a batch one collection at a time, so its unit is a source row through one collection: total is
    the rows queued for every collection reached so far (a collection's rows join it when its tier starts, so it
    grows as a tier hands its documents down), processed counts the rows finished, and percent never goes back
    when total grows. batch_count counts finished collections. The batch view shows it only while the batch is
    PROCESSING, as Mixpeek's progress is None before and after."""

    def __init__(self, bt: dict):
        self.t0, self.done, self.total, self.collections = time.time(), 0, 0, 0
        self.view = bt["progress"] = {"processed": 0, "total": 0, "percent": 0.0, "items_per_second": None,
                                      "eta_seconds": None, "batch_count": 0, "errors": 0, "first_error": None,
                                      "extraction_first_error": None, "documents_skipped": 0}

    def add(self, rows: int) -> None:
        self.total += rows
        self._show()

    def start(self, rows: int) -> "_CollectionShare":
        return _CollectionShare(self, rows)

    def _show(self) -> None:
        v = self.view
        v["processed"], v["total"] = self.done, self.total
        pct = min(100.0 * self.done / self.total, 100.0) if self.total else 0.0
        v["percent"] = round(max(v["percent"] or 0.0, pct), 1)
        elapsed = time.time() - self.t0
        rate = self.done / elapsed if self.done and elapsed > 0 else None
        v["items_per_second"] = round(rate, 3) if rate else None
        v["eta_seconds"] = round(max(self.total - self.done, 0) / rate, 1) if rate else None


class _CollectionShare:
    """One collection's rows within a batch's progress: a tick per row extract.run finishes, and the rest on finish
    (rows the batch's dedup skipped, or a plugin that runs every row at once)."""

    def __init__(self, progress: _BatchProgress, rows: int):
        self.p, self.base, self.rows, self.count = progress, progress.done, rows, 0

    def tick(self) -> None:
        if self.count < self.rows:  # the one-row-at-a-time retry after a failed run does not count a row twice
            self.count += 1
            self.p.done += 1
            self.p._show()

    def finish(self, errors: int, first_error: str | None) -> None:
        self.p.done = self.base + self.rows
        self.p.collections += 1
        v = self.p.view
        v["batch_count"], v["errors"] = self.p.collections, errors
        v["first_error"] = v["extraction_first_error"] = first_error[:500] if first_error else None
        self.p._show()


def _enrichment_outcome(results: dict | None) -> tuple[dict | None, bool]:
    """post_processing.retriever_enrichment_outcome: what the batch records (zeros included, once a pass ran) and
    whether it fell short (an error or a skipped document)."""
    if not results or not results.get("collections_processed"):
        return None, False
    skipped = dict(results.get("skipped") or {})
    record: dict = {"processed": results.get("total_processed", 0), "enriched": results.get("total_enriched", 0),
                    "errors": results.get("total_errors", 0), "skipped": skipped}
    if results.get("stage_calls_skipped_on_error"):
        record["stage_calls_skipped_on_error"] = results["stage_calls_skipped_on_error"]
    if results.get("error_details"):
        record["errors_sample"] = [{"document_id": e.get("document_id"), "error": str(e.get("error", "Unknown"))[:200],
                                    "error_type": e.get("error_type", "Unknown"), "collection_id": e.get("collection_id")}
                                   for e in results["error_details"][:10]]
    return record, bool(record["errors"]) or any(skipped.values())
