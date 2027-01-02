"""The HTTP API: Mixpeek's paths, bodies and the X-Namespace header, so a Mixpeek client points here unchanged.

    minipeek serve                      # http://127.0.0.1:8088
    client = Mixpeek(api_key="local", base_url="http://127.0.0.1:8088")

Any bearer key is accepted: this is a local tool, bound to 127.0.0.1 unless you say otherwise. A page
on another site is refused (callers.py).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml
import time

from .filters import matches
import os

from fastapi import Body, FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from . import __version__, plugins, uploads
from .service import ApiError, Service, error_envelope, page_info, public
from .store import NotFound, Store


def create_app(store: Store | None = None) -> FastAPI:
    plugins.load()
    svc = Service(store)
    app = FastAPI(title="minipeek", version=__version__,
                  description="A local, single-process Mixpeek: same API, same manifests, .mvs on disk.")

    from .fill import FillResponses

    app.add_middleware(FillResponses)  # innermost: the recorders below record the filled answer
    if os.environ.get("MINIPEEK_RECORD_REQUESTS"):  # scripts/refresh_contract.py: the bodies Mixpeek's CI validates
        app.add_middleware(_RecordRequests, path=os.environ["MINIPEEK_RECORD_REQUESTS"])
    if os.environ.get("MINIPEEK_RECORD_CALLS"):  # scripts/replay.py: whole calls, to replay on another host
        app.add_middleware(_RecordCalls, path=os.environ["MINIPEEK_RECORD_CALLS"])

    from .callers import LocalCallers

    app.add_middleware(LocalCallers)  # outermost: a page on another site reaches no route

    @app.exception_handler(ApiError)
    async def _api_error(_req: Request, e: ApiError):
        return JSONResponse(error_envelope(e.status, e.message, **e.detail), status_code=e.status)

    @app.exception_handler(NotFound)
    async def _nf(_req: Request, e: NotFound):
        return JSONResponse(error_envelope(404, str(e)), status_code=404)

    @app.exception_handler(Exception)
    async def _unhandled(req: Request, e: Exception):
        """An error minipeek did not expect: the traceback goes to stderr (the server's log) and the answer names the
        error, instead of a bare "Internal Server Error" (Mixpeek's staging job, 12-09, could not tell a 500's cause)."""
        import sys
        import traceback

        print(f"unhandled error on {req.method} {req.url.path}:", file=sys.stderr)
        traceback.print_exception(e, file=sys.stderr)
        sys.stderr.flush()
        return JSONResponse(error_envelope(500, f"{type(e).__name__}: {e}"[:1000]), status_code=500)

    NS = Header(None, alias="X-Namespace")

    from . import links

    def _signed(out, request: Request, ns, on) -> object:
        """return_presigned_urls: local files the answer names become links to /minipeek/media (links.py)."""
        if not (on and isinstance(out, (dict, list))):
            return out
        return links.sign(out, links.public_base(str(request.base_url)), ns.id)

    @app.get("/minipeek/media/{namespace_id}", include_in_schema=False)  # plays the object store for a presigned GET
    def media_file(namespace_id: str, ref: str = Query(...), w: int | None = Query(None, ge=16, le=4096)):
        """The file a return_presigned_urls link names: served only when a document or object of this namespace names
        it, as /ui/media decides (Namespace.media_refs). Outside /v1: Mixpeek's link goes to its object store."""
        from fastapi.responses import FileResponse, RedirectResponse

        from . import extract, media

        if ref not in svc.ns(namespace_id).media_refs(extract.MEDIA_FIELDS):
            raise ApiError(404, "no document or object in this namespace names that file")
        if ref.startswith(("http://", "https://")):
            return RedirectResponse(ref)
        path = media.local_path(ref)
        # w: a still no wider than w pixels, made once (media.thumbnail)
        return FileResponse(media.thumbnail(path, w) if w else path)

    # Readiness: /healthz said ok while the first list still waited on reading the namespace's documents (about 100 s
    # after a restart of a 6,700-photo store, 12-26). A background thread reads every namespace at start; /readyz
    # answers 503 with its progress until it is done, and 200 after.
    warm = {"ready": False, "loaded": 0, "total": None, "error": None}

    def _warm() -> None:
        try:
            spaces = list(svc.store.namespaces())
            warm["total"] = len(spaces)
            for ns in spaces:
                with ns._lock:
                    ns._sync()
                warm["loaded"] += 1
        except Exception as exc:  # noqa: BLE001 - a namespace that fails to read is reported, not raised
            warm["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            warm["ready"] = True

    import threading

    threading.Thread(target=_warm, name="minipeek-warm", daemon=True).start()

    @app.get("/v1/health")
    @app.get("/healthz")
    def health():
        """Liveness: the server answers. ``ready`` says whether every namespace has been read (see /readyz)."""
        return {"status": "ok", "version": __version__, "store": str(svc.store.root), "ready": warm["ready"]}

    @app.get("/readyz")
    def ready():
        """200 once every namespace's documents have been read at start, 503 with the progress until then."""
        from fastapi.responses import JSONResponse

        body = {"ready": warm["ready"], "namespaces_loaded": warm["loaded"], "namespaces": warm["total"]}
        if warm["error"]:
            body["error"] = warm["error"]
        return JSONResponse(body, status_code=200 if warm["ready"] else 503)

    # namespaces
    def ns_view(rec: dict) -> dict:
        """A namespace as Cloud answers it: with no feature_extractors or payload_indexes declared, Cloud's defaults
        for a new namespace (contract/namespace_defaults.json, as Cloud answered on 12-10), and mode null unless one
        was set. Answer only: the stored record, and so an exported manifest, keeps what was declared."""
        d = _ns_defaults()
        out = dict(rec)
        if not out.get("feature_extractors"):
            out["feature_extractors"] = d.get("feature_extractors", [])
            out.setdefault("vector_inference_map", d.get("vector_inference_map"))
        if not out.get("payload_indexes"):
            out["payload_indexes"] = d.get("payload_indexes", [])
        if out.get("mode") == "managed" and not rec.get("_mode_set"):
            out["mode"] = None
        out.pop("_mode_set", None)
        return out

    @app.post("/v1/namespaces")
    def create_namespace(body: dict = Body(...)):
        return ns_view(svc.create_namespace(body))

    @app.get("/v1/namespaces")
    @app.post("/v1/namespaces/list")
    def list_namespaces():
        rows = [ns_view(n.record) for n in svc.store.namespaces()]
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.post("/v1/namespaces/standalone")
    def create_standalone_namespace(body: dict = Body(default={})):
        """A namespace written directly (documents/upsert with your own vectors) and searched by retrievers, as
        Mixpeek's standalone MVS namespace: its id is the one given."""
        nid = body.get("namespace_id") or body.get("namespace_name")
        if not nid:
            raise ApiError(422, "namespace_id is required")
        return svc.create_namespace({"namespace_name": nid, "namespace_id": nid, "mode": "standalone",
                                     "description": body.get("description")})

    @app.post("/v1/namespaces/stats/batch")
    def namespace_stats_batch(body: dict = Body(...)):
        """NamespaceStatsBatchResponse: {stats: {namespace_id: NamespaceStatsResponse}}."""
        out = {}
        for nid in body.get("namespace_ids") or []:
            try:
                out[nid] = {**namespace_stats(nid), "namespace_id": nid}  # keyed and named as the caller asked
            except ApiError:
                continue
        return {"stats": out}

    @app.get("/v1/namespaces/{ident}/stats")
    def namespace_stats(ident: str):
        """NamespaceStatsResponse: counts read from the namespace's store (exact here, so complete)."""
        from .signal_store import is_system

        ns = svc.ns(ident)
        cols = [c for c in ns.list("collections") if not is_system(c)]
        return {"namespace_id": ns.id, "bucket_count": len(ns.list("buckets")), "collection_count": len(cols),
                "object_count": sum(len(ns.rows("buckets", b["bucket_id"])) for b in ns.list("buckets")),
                "document_count": sum(len(ns.rows("collections", c["collection_id"])) for c in cols),
                "document_count_complete": True, "readiness": "ready"}

    @app.get("/v1/namespaces/{ident}")
    def get_namespace(ident: str):
        return ns_view(svc.ns(ident).record)

    from . import source_adapter as sa

    def _sa(fn, *a):
        try:
            return fn(*a)
        except sa.AdapterError as e:
            raise ApiError(e.status, str(e)) from None

    @app.get("/v1/buckets/{b}/source-adapter/status")
    def source_adapter_status(b: str, x_namespace: str = NS):
        return _sa(sa.status, svc, svc.ns(x_namespace), b)

    @app.post("/v1/buckets/{b}/source-adapter/refresh")
    def source_adapter_refresh(b: str, x_namespace: str = NS):
        return _sa(sa.refresh, svc, svc.ns(x_namespace), b)

    from . import snapshots as snap

    def _sn(fn, *a):
        try:
            return fn(*a)
        except snap.SnapshotError as e:
            raise ApiError(e.status, str(e)) from None

    SN = "/v1/namespaces/{ident}/snapshots"

    @app.post(SN)
    def create_snapshot(ident: str, body: dict | None = Body(None)):
        rec = _sn(snap.take, svc, svc.ns(ident), body)
        return {"task_id": rec["task_id"], "snapshot_id": rec["snapshot_id"],
                "message": f"Snapshot {rec['snapshot_id']} of {rec['namespace_name']} taken"}

    @app.post(SN + "/list")
    def list_snapshots(ident: str, body: dict | None = Body(None)):
        return _sn(snap.list_, svc, svc.ns(ident), body)

    @app.get(SN + "/{sid}")
    def get_snapshot(ident: str, sid: str):
        return _sn(snap.detail, svc, svc.ns(ident), sid)

    @app.delete(SN + "/{sid}")
    def delete_snapshot(ident: str, sid: str):
        return _sn(snap.delete, svc, svc.ns(ident), sid)

    @app.get(SN + "/{sid}/verify")
    def verify_snapshot(ident: str, sid: str):
        return _sn(snap.verify, svc, svc.ns(ident), sid)

    @app.post(SN + "/{sid}/restore")
    def restore_snapshot(ident: str, sid: str, body: dict | None = Body(None)):
        return _sn(snap.restore, svc, svc.ns(ident), sid, body)

    @app.post("/v1/namespaces/{ident}/clone")
    def clone_namespace(ident: str, body: dict = Body(...)):
        out = _sn(snap.clone, svc, svc.ns(ident), body)
        out["namespace"] = ns_view(out["namespace"])
        return out

    @app.put("/v1/namespaces/{ident}")
    def put_namespace(ident: str, body: dict = Body(default={})):
        """Cloud's PUT: payload_indexes replaces the custom indexes, namespace_name renames (409 when taken), hold."""
        ns = svc.ns(ident)
        unknown = set(body) - {"namespace_name", "payload_indexes", "hold"}
        if unknown:
            raise ApiError(422, f"PUT takes namespace_name, payload_indexes and hold; use PATCH for {sorted(unknown)}")
        new = body.get("namespace_name")
        if new and new != ns.name and svc.store.find_namespace(new) is not None:
            raise ApiError(409, f"a namespace named '{new}' already exists")
        keep = {k: body[k] for k in ("namespace_name", "payload_indexes", "hold") if k in body}
        svc.store.update_namespace(ns, keep)
        return ns_view(svc.ns(ns.id).record)

    @app.patch("/v1/namespaces/{ident}")
    def update_namespace(ident: str, body: dict = Body(default={})):
        """description, feature_extractors, payload_indexes; spend_budget is kept on the record and not enforced
        (minipeek bills nothing: docs/PARITY.md, auth and billing are no-ops)."""
        ns = svc.ns(ident)
        keep = {k: body[k] for k in ("description", "feature_extractors", "payload_indexes", "spend_budget", "metadata")
                if k in body}
        svc.store.update_namespace(ns, keep)
        return ns_view(svc.ns(ident).record)

    @app.delete("/v1/namespaces/{ident}")
    def delete_namespace(ident: str):
        svc.ns(ident)
        return {"deleted": svc.store.delete_namespace(ident)["namespace_id"]}

    @app.post("/v1/namespaces/{ident}/documents/upsert")
    def byo_upsert(ident: str, body: dict = Body(...)):
        """Documents with your own vectors. With no collection_id they go to the namespace's direct-upsert collection,
        as Mixpeek's do; a document's payload fields are its fields (filters and results read them by name)."""
        ns = svc.ns(ident)
        cid = body.get("collection_id")
        if not cid:
            have = ns.find("collections", "_direct_upsert")
            if have is None:
                have = ns.put("collections", {"collection_name": "_direct_upsert", "source": {"type": "direct"},
                                              "feature_extractor": {"feature_extractor_name": "passthrough_extractor",
                                                                    "version": "v1"},
                                              "taxonomy_applications": [], "metadata": {}, "enabled": True,
                                              "vector_indexes": []})
                ns.write_rows("collections", have["collection_id"], [])
            cid = have["collection_id"]
        docs = []
        for d in body.get("documents") or []:
            pay = d.get("payload") if isinstance(d.get("payload"), dict) else {}
            docs.append({**{k: v for k, v in d.items() if k != "payload"}, **pay})
        r = svc.upsert_documents(ns, cid, docs)
        return {**r, "inserted": r.get("upserted", 0)}

    # buckets and objects
    @app.post("/v1/buckets")
    def create_bucket(body: dict = Body(...), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        rec = svc.create_bucket(ns, body)
        return {**rec, "object_count": 0, "total_size_bytes": 0}  # as Cloud answers a new bucket

    @app.get("/v1/buckets")
    @app.post("/v1/buckets/list")
    def list_buckets(x_namespace: str = NS):
        rows = svc.ns(x_namespace).list("buckets")
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.get("/v1/buckets/{b}")
    def get_bucket(b: str, x_namespace: str = NS):
        """BucketResponse, with object_count read from the store (exact)."""
        ns = svc.ns(x_namespace)
        rec = svc._get(ns, "buckets", b)
        return {**rec, "object_count": len(ns.rows("buckets", rec["bucket_id"])), "failed_object_count": 0}

    @app.delete("/v1/buckets/{b}")
    def delete_bucket(b: str, x_namespace: str = NS):
        return {"deleted": svc.ns(x_namespace).delete("buckets", b)["bucket_id"]}

    @app.post("/v1/inference")
    def inference(body: dict = Body(...), x_namespace: str = NS):
        """Realtime embedding, as Mixpeek's POST /v1/inference: a feature_uri (or inference_name) and inputs, answered
        with the vector under data.embedding. Each input is read as Mixpeek reads a content query: text, or a URL,
        path or data URI embedded as a picture or a video frame."""
        from . import embed
        from .stages import _content_vec

        uri = body.get("feature_uri") or body.get("inference_name")
        if not uri:
            raise ApiError(422, "POST /v1/inference needs feature_uri (e.g. mixpeek://text_extractor@v1) and inputs")
        values = [v for v in (body.get("inputs") or {}).values() if isinstance(v, str) and v]
        if not values:
            raise ApiError(422, "POST /v1/inference needs inputs with a text, URL or path to embed (e.g. {'text': '...'})")
        e = embed.embedder(embed.parse_uri(uri)[2])
        vec = _content_vec(values[0], e)
        return {"success": True, "feature_uri": uri, "data": {"embedding": [float(x) for x in vec]}}

    @app.post("/v1/buckets/{b}/objects")
    def create_object(b: str, body: dict = Body(...), auto_process: bool = Query(False), x_namespace: str = NS):
        """auto_process=true, as on Mixpeek: the object goes into a batch of its own, submitted in the same call (here
        the batch runs before the call returns)."""
        ns = svc.ns(x_namespace)
        obj = svc.create_object(ns, b, body)
        if auto_process:
            svc.create_batch(ns, b, {"object_ids": [obj["object_id"]], "auto_submit": True})
        return svc.object_view(ns, obj, created=True)

    @app.post("/v1/buckets/{b}/objects/batch")
    def create_objects(b: str, body: dict = Body(...), auto_process: bool = Query(False), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        objs = svc.create_objects(ns, b, body.get("objects") or [])
        if auto_process and objs:
            svc.create_batch(ns, b, {"object_ids": [o["object_id"] for o in objs], "auto_submit": True})
        return {"objects": [svc.object_view(ns, o, created=True) for o in objs], "succeeded": len(objs)}

    from . import object_ops as oo

    def _oo(fn, *a):
        try:
            return fn(*a)
        except oo.ObjectError as e:
            raise ApiError(e.status, str(e)) from None
        except dq.QueryError as e:
            raise ApiError(422, str(e)) from None

    @app.get("/v1/buckets/{b}/objects")
    def list_objects_get(b: str, request: Request, x_namespace: str = NS):
        return svc.list_objects(svc.ns(x_namespace), b, {}, dict(request.query_params))

    @app.put("/v1/buckets/{b}/objects/{o}")
    def put_object(b: str, o: str, body: dict = Body(default={}), x_namespace: str = NS):
        return _oo(oo.update, svc, svc.ns(x_namespace), b, o, body)

    @app.delete("/v1/buckets/{b}/objects/{o}", status_code=204)
    def delete_object(b: str, o: str, x_namespace: str = NS):
        _oo(oo.delete, svc, svc.ns(x_namespace), b, o)
        return Response(status_code=204)

    @app.post("/v1/buckets/{b}/objects/bulk-soft-delete")
    def bulk_soft_delete(b: str, body: dict = Body(...), x_namespace: str = NS):
        return _oo(oo.soft_delete, svc, svc.ns(x_namespace), b, body)

    @app.post("/v1/buckets/{b}/objects/aggregate")
    def aggregate_objects(b: str, body: dict = Body(...), x_namespace: str = NS):
        return _oo(oo.aggregate, svc, svc.ns(x_namespace), b, body)

    @app.post("/v1/buckets/{b}/objects/list")
    def list_objects(b: str, request: Request, body: dict | None = Body(None), x_namespace: str = NS):
        return svc.list_objects(svc.ns(x_namespace), b, body, dict(request.query_params))

    @app.patch("/v1/buckets/{b}/objects/{o}")
    def patch_object(b: str, o: str, body: dict = Body(default={}), x_namespace: str = NS):
        """PatchObjectRequest: the fields given (edges, metadata, key_prefix, ...) are merged into the object."""
        ns = svc.ns(x_namespace)
        bid = svc._get(ns, "buckets", b)["bucket_id"]
        row = next((r for r in ns.rows("buckets", bid) if r["object_id"] == o), None)
        if row is None:
            raise ApiError(404, f"object '{o}' not found")
        new = {**row, **{k: v for k, v in body.items() if k not in ("object_id", "bucket_id", "document_id", "collection_id", "_internal", "_vectors", "created_at") and k != "skip_duplicates"}, "updated_at": time.time()}
        ns.upsert_rows("buckets", bid, [new], "object_id")
        return new

    @app.get("/v1/buckets/{b}/objects/{o}")
    def get_object(b: str, o: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        row = next((r for r in ns.rows("buckets", svc._get(ns, "buckets", b)["bucket_id"]) if r["object_id"] == o), None)
        if row is None:
            raise ApiError(404, f"object '{o}' not found")
        return svc.object_view(ns, row, count=True)

    # batches
    @app.post("/v1/buckets/{b}/batches")
    def create_batch(b: str, body: dict = Body(default={}), auto_submit: bool = Query(False), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = svc.create_batch(ns, b, {**body, "auto_submit": False})
        if body.get("auto_submit") or auto_submit:
            bt = submit_async(ns, b, bt["batch_id"])
        return svc.batch_view(ns, bt)

    @app.post("/v1/buckets/{b}/batches/{bid}/estimate-cost")
    def estimate(b: str, bid: str, x_namespace: str = NS):
        return svc.estimate_batch(svc.ns(x_namespace), b, bid)

    def submit_async(ns, b: str, bid: str) -> dict:
        """As Mixpeek runs a batch: the submit answers at once with the task PROCESSING, and the batch runs behind it
        (a thread here, the engine on Cloud); the client polls GET /v1/tasks/{id}. Running it inside the submit made
        every batch read as taking no time (dev_e2e_test's batch_duration_s contract, 12-09)."""
        import threading

        import uuid

        bt = svc._batch(ns, bid)
        bt.update({"status": "PROCESSING", "submitted_at": time.time(), "task_id": str(uuid.uuid4())})
        import copy

        at_submit = copy.deepcopy(bt)  # the answer is the batch as submitted, not whatever the thread has made of it

        def run():
            try:
                svc.submit_batch(ns, b, bid)
            except Exception as e:  # noqa: BLE001 - the task reports it, as a failed engine task does
                bt.update({"status": "FAILED", "errors": [*(bt.get("errors") or []), {"error": f"{type(e).__name__}: {e}"}],
                           "completed_at": time.time()})
                ns.save()

        threading.Thread(target=run, name=f"batch-{bid}", daemon=True).start()
        return at_submit

    @app.post("/v1/collections/{collection_identifier}/trigger", status_code=202)
    def trigger_collection(collection_identifier: str, body: dict = Body(default={}), x_namespace: str = NS):
        """Mixpeek's TriggerCollectionResponse: process a collection's sources through it (the parent's documents
        for a collection over a collection), then the collections it feeds. The batch runs behind the answer."""
        ns = svc.ns(x_namespace)
        bt = svc.trigger_batch(ns, collection_identifier, body or {})
        coll = svc._get(ns, "collections", collection_identifier)
        src = coll.get("source") or {}
        trig = bt["trigger"]
        count = (sum(len(ns.rows("collections", c)) for c in trig["source_collection_ids"])
                 if trig.get("source_collection_ids") is not None else None)
        view = svc.batch_view(ns, submit_async(ns, bt["bucket_id"], bt["batch_id"]))
        return {"batch_id": bt["batch_id"], "task_id": view["task_id"], "collection_id": coll["collection_id"],
                "source_bucket_ids": None if src.get("type") == "collection" else [bt["bucket_id"]],
                "source_collection_ids": trig.get("source_collection_ids"),
                "object_count": None if src.get("type") == "collection" else len(bt["object_ids"]),
                "batch_ids": [bt["batch_id"]], "task_ids": [view["task_id"]], "batch_count": 1,
                "document_count": count, "total_tiers": view["total_tiers"],
                "message": f"Processing {coll['collection_name']} and the collections it feeds", "estimate": None}

    @app.post("/v1/buckets/{b}/batches/{bid}/submit")
    def submit(b: str, bid: str, x_namespace: str = NS):
        """Mixpeek's TaskResponse for the submit: the batch's own task id (a UUID, not the batch id), PENDING as
        queued, and in additional_data the batch, its tiers and its objects."""
        ns = svc.ns(x_namespace)
        view = svc.batch_view(ns, submit_async(ns, b, bid))
        return {"task_id": view["task_id"], "task_type": "api_buckets_batches_process", "status": "PENDING",
                "inputs": None, "outputs": None, "error": None, "cancellation": None, "queue_position": None,
                "estimated_wait_minutes": None,
                "additional_data": {"bucket_id": view["bucket_id"], "batch_id": bid, "namespace_id": ns.id,
                                    "current_tier": 0, "total_tiers": view["total_tiers"],
                                    "collection_ids": view["collection_ids"], "object_count": len(view["object_ids"]),
                                    "sample_object_ids": view["object_ids"][:10]}}

    # tasks: a submitted batch's task (Mixpeek's TaskResponse), PROCESSING until its thread finishes. GET by the task
    # id the submit answered; the batch id finds it too.
    def _task(task_id: str) -> dict:
        from . import evaluations

        t = evaluations.task(svc, task_id)
        if t is not None:
            return t
        from . import doc_edits

        t = doc_edits.task(task_id)
        if t is not None:
            return t
        t = uploads.task(svc, task_id)
        if t is not None:
            return t
        for n in svc.store.namespaces():
            bt = n.batches.get(task_id) or next((x for x in n.batches.values() if x.get("task_id") == task_id), None)
            if bt is not None:
                st = str(bt.get("status") or "PENDING")
                bid = bt["batch_id"]
                return {"task_id": bt.get("task_id") or task_id, "task_type": "api_buckets_batches_process", "status": st,
                        # Mixpeek's create_task for a batch sets neither: the batch carries both
                        "inputs": None, "outputs": None,
                        "additional_data": {"batch_id": bid, "namespace_id": n.id},
                        "error": "; ".join(e.get("error", "") for e in bt.get("errors") or [])[:2000] or None,
                        "cancellation": None, "queue_position": None, "estimated_wait_minutes": None}
        raise ApiError(404, f"task '{task_id}' not found")

    @app.get("/v1/tasks/{task_id}")
    def get_task(task_id: str):
        return _task(task_id)

    @app.delete("/v1/tasks/{task_id}")
    def delete_task(task_id: str):
        _task(task_id)  # a finished task has nothing to cancel
        return {"task_id": task_id, "status": "COMPLETED", "message": "the task had already finished"}

    @app.post("/v1/tasks/list")
    def list_tasks(body: dict = Body(default={})):
        rows = [_task(bid) for n in svc.store.namespaces() for bid, bt in n.batches.items() if bt.get("task_id")]
        if body.get("status"):
            rows = [r for r in rows if r["status"].lower() == str(body["status"]).lower()]
        off, lim = int(body.get("offset") or 0), int(body.get("limit") or 100)
        return {"results": rows[off: off + lim], "pagination": {"total": len(rows), "offset": off, "limit": lim}}

    @app.get("/v1/batches/{bid}")
    def get_batch_any_bucket(bid: str, x_namespace: str = NS):
        """Cloud's: one batch by id when its bucket isn't known."""
        ns = svc.ns(x_namespace)
        return svc.batch_view(ns, svc._batch(ns, bid))

    @app.get("/v1/buckets/{b}/batches/{bid}")
    def get_batch(b: str, bid: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        return svc.batch_view(ns, svc._batch(ns, bid))

    # the rest of a batch's life, on Mixpeek's routes and answers (api/buckets/batches/controllers.py)
    def _bt_in(ns, b, bid):
        bt = svc._batch(ns, bid)
        if bt["bucket_id"] != svc._get(ns, "buckets", b)["bucket_id"]:
            raise ApiError(404, f"batch '{bid}' not found in bucket '{b}'")
        return bt

    @app.post("/v1/buckets/{b}/batches/{bid}/objects")
    def add_batch_objects(b: str, bid: str, body: dict = Body(...), skip_validation: bool = False, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        if bt["status"] != "DRAFT":
            raise ApiError(400, f"batch '{bid}' is {bt['status']}; objects are added to a DRAFT batch only")
        ids = body.get("object_ids") or []
        if not skip_validation:
            have = {r["object_id"] for r in ns.rows("buckets", bt["bucket_id"])}
            missing = [i for i in ids if i not in have]
            if missing:
                raise ApiError(404, f"objects not in the bucket: {missing[:10]}")
        bt["object_ids"] = list(dict.fromkeys([*bt["object_ids"], *ids]))
        ns.save()
        return svc.batch_view(ns, bt)

    @app.patch("/v1/buckets/{b}/batches/{bid}")
    def patch_batch(b: str, bid: str, body: dict = Body(default={}), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        unknown = set(body) - {"metadata", "batch_name"}
        if unknown:
            raise ApiError(422, f"a batch's {sorted(unknown)} can't be changed; metadata can")
        if "metadata" in body:
            bt["metadata"] = {**(bt.get("metadata") or {}), **(body["metadata"] or {})}
        if "batch_name" in body:
            bt["batch_name"] = body["batch_name"]
        ns.save()
        return svc.batch_view(ns, bt)

    @app.delete("/v1/buckets/{b}/batches/{bid}")
    def delete_batch(b: str, bid: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        if bt["status"] in ("PROCESSING", "QUEUED", "PENDING"):
            bt["status"] = "CANCELED"
        ns.batches.pop(bid, None)
        ns.save()
        return {"message": f"Batch {bid} deleted", "success": True}

    @app.delete("/v1/buckets/{b}/batches/{bid}/documents")
    def delete_batch_documents(b: str, bid: str, x_namespace: str = NS):
        """Cloud's: every document the batch produced, at every tier: those rooted at its objects in the collections
        it ran (its collection_ids, or every collection its bucket feeds, directly or through other collections)."""
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        roots = set(bt.get("object_ids") or [])
        cols = ns.list("collections")
        fed = {c["collection_id"] for c in cols if bt["bucket_id"] in ((c.get("source") or {}).get("bucket_ids") or [])}
        if bt.get("collection_ids"):
            fed &= set(bt["collection_ids"])
        grew = True
        while grew:
            more = {c["collection_id"] for c in cols if set((c.get("source") or {}).get("collection_ids") or []) & fed} - fed
            fed |= more
            grew = bool(more)
        deleted = 0
        for cid in fed:
            rows = ns.rows("collections", cid)
            keep = [d for d in rows if d.get("root_object_id") not in roots]
            if len(keep) != len(rows):
                deleted += len(rows) - len(keep)
                ns.write_rows("collections", cid, keep)
        return {"message": f"Deleted all documents produced by batch '{bid}'.", "batch_id": bid, "deleted": deleted}

    @app.post("/v1/buckets/{b}/batches/{bid}/cancel")
    def cancel_batch(b: str, bid: str, reason: str | None = None, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        reached = bt["status"] in ("DRAFT", "PROCESSING", "QUEUED", "PENDING")
        if reached:
            bt["status"] = "CANCELED"
            bt["cancellation"] = {"reason": reason, "canceled_at": time.time()}
            ns.save()
        # Mixpeek's TaskResponse for a cancel: the batch's task id ("" for a batch never submitted), and what the
        # cancel dispatched to (CancellationOutcome). minipeek runs no Ray jobs, so all three counts are 0.
        return {"task_id": bt.get("task_id") or "", "task_type": "api_buckets_batches_process", "status": bt["status"],
                "inputs": None, "outputs": None, "additional_data": None, "error": None,
                "cancellation": {"ray_jobs_requested": 0, "ray_jobs_accepted": 0, "ray_jobs_refused": 0},
                "queue_position": None, "estimated_wait_minutes": None}

    @app.post("/v1/buckets/{b}/batches/submit-all")
    def submit_all(b: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bid_b = svc._get(ns, "buckets", b)["bucket_id"]
        drafts = [x for x in ns.batches.values() if x["bucket_id"] == bid_b and x["status"] == "DRAFT"]
        if not drafts:
            return {"message": "No DRAFT batches found in this bucket.", "submitted": [], "failed": [], "total": 0}
        submitted, failed = [], []
        for x in drafts:
            if not x.get("object_ids"):
                failed.append({"batch_id": x["batch_id"], "error": "No objects or tiers"})
                continue
            submit_async(ns, b, x["batch_id"])
            submitted.append(x["batch_id"])
        return {"message": f"Submitted {len(submitted)} of {len(drafts)} DRAFT batches.", "submitted": submitted,
                "failed": failed, "total": len(drafts)}

    @app.post("/v1/buckets/{b}/batches/bulk-submit")
    def bulk_submit(b: str, body: dict = Body(default={}), x_namespace: str = NS):
        import secrets as _s

        ns = svc.ns(x_namespace)
        bk = svc._get(ns, "buckets", b)
        ids = [r["object_id"] for r in ns.rows("buckets", bk["bucket_id"]) if matches(r, body.get("filters"))]
        ids = list(dict.fromkeys(ids))[: int(body["max_objects"])] if body.get("max_objects") else list(dict.fromkeys(ids))
        size = max(int(body.get("chunk_size") or 1000), 1)
        out, failed = [], 0
        for i in range(0, len(ids), size):
            x = svc.create_batch(ns, b, {"object_ids": ids[i: i + size], "collection_ids": body.get("collection_ids") or [],
                                         "dedup_strategy": body.get("dedup_strategy")})
            submit_async(ns, b, x["batch_id"])
            out.append({"batch_id": x["batch_id"], "object_count": len(ids[i: i + size]), "status": "PROCESSING"})
        return {"batch_group_id": f"bgrp_{_s.token_hex(6)}", "total_objects": len(ids), "total_batches": len(out),
                "submitted": len(out), "failed": failed, "chunk_size": size, "batches": out}

    @app.post("/v1/buckets/{b}/batches/{bid}/resubmit")
    def resubmit_batch(b: str, bid: str, from_tier: int = 0, auto_submit: bool = True, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        if bt["status"] in ("PROCESSING", "QUEUED", "PENDING"):
            raise ApiError(400, f"batch '{bid}' is still {bt['status']}; resubmit takes a finished batch")
        bt.update({"status": "DRAFT", "errors": [], "documents_written": {}, "task_id": None})
        ns.save()
        if not auto_submit:
            return {"batch_id": bid, "status": "DRAFT", "submitted": False, "from_tier": from_tier,
                    "object_count": len(bt["object_ids"]), "message": "Batch reset to DRAFT; submit it to run it."}
        snap = submit_async(ns, b, bid)
        return {"batch_id": bid, "status": snap["status"], "submitted": True, "from_tier": from_tier,
                "object_count": len(bt["object_ids"]), "task_id": snap["task_id"], "message": "Batch resubmitted."}

    def _failures(bt):
        return [{"object_id": e.get("object_id"), "source_document_id": e.get("source_document_id"),
                 "collection_id": e.get("collection_id"), "tier_num": e.get("tier", 0), "error": e.get("error")}
                for e in bt.get("errors") or []]

    @app.get("/v1/buckets/{b}/batches/{bid}/failed-documents")
    def failed_documents(b: str, bid: str, tier_num: int | None = None, collection_id: str | None = None,
                         limit: int = 100, offset: int = 0, x_namespace: str = NS):
        bt = _bt_in(svc.ns(x_namespace), b, bid)
        rows = [f for f in _failures(bt) if (tier_num is None or f["tier_num"] == tier_num)
                and (not collection_id or f["collection_id"] == collection_id)]
        by: dict = {}
        for f in rows:
            by[f["collection_id"]] = by.get(f["collection_id"], 0) + 1
        return {"batch_id": bid, "total_failures": len(rows), "limit": limit, "offset": offset,
                "failed_documents": rows[offset: offset + limit], "summary": {"by_collection": by}}

    @app.post("/v1/buckets/{b}/batches/{bid}/retry")
    def retry_batch(b: str, bid: str, body: dict = Body(default={}), x_namespace: str = NS):
        """Runs the failed objects again in a follow-up batch; minipeek's failures carry no transient/permanent
        split, so transient_only and all retry the same records."""
        ns = svc.ns(x_namespace)
        bt = _bt_in(ns, b, bid)
        if bt["status"] in ("PROCESSING", "QUEUED", "PENDING"):
            raise ApiError(400, f"batch '{bid}' is still processing")
        if bt["status"] == "COMPLETED":
            raise ApiError(400, f"batch '{bid}' completed with no failures; resubmit it to run it again")
        objs = list(dict.fromkeys(f["object_id"] for f in _failures(bt) if f["object_id"]
                                  and (not body.get("tier_nums") or f["tier_num"] in body["tier_nums"])))
        if not objs:
            return {"batch_id": bid, "retry_status": "nothing_to_retry", "message": "No failed objects to retry.",
                    "tiers_retried": [], "total_documents_retried": 0}
        x = svc.create_batch(ns, b, {"object_ids": objs})
        submit_async(ns, b, x["batch_id"])
        return {"batch_id": bid, "retry_status": "retried", "message": f"Retrying {len(objs)} failed objects.",
                "tiers_retried": sorted({f["tier_num"] for f in _failures(bt)}), "total_documents_retried": len(objs),
                "follow_up_batch_id": x["batch_id"]}

    # uploads: Mixpeek's create, PUT, confirm, with this server's own URL in place of a presigned S3 one (uploads.py)
    @app.post("/v1/buckets/{b}/uploads")
    def create_upload(b: str, request: Request, body: dict = Body(...), x_namespace: str = NS):
        from . import links

        return uploads.create(svc, svc.ns(x_namespace), b, body, links.public_base(str(request.base_url)))

    @app.post("/v1/buckets/{b}/uploads/batch")
    def create_uploads_batch(b: str, request: Request, body: dict = Body(...), x_namespace: str = NS):
        from . import links

        return uploads.create_batch(svc, svc.ns(x_namespace), b, body, links.public_base(str(request.base_url)))

    @app.post("/v1/buckets/{b}/uploads/confirm/batch")
    def confirm_uploads_batch(b: str, body: dict = Body(...), x_namespace: str = NS):
        return uploads.confirm_batch(svc, svc.ns(x_namespace), b, body)

    @app.put("/minipeek/uploads/{b}/{uid}/content", include_in_schema=False)  # plays S3 for a presigned PUT: outside /v1, Mixpeek has no such route
    async def put_upload(b: str, uid: str, request: Request, namespace: str | None = Query(None), x_namespace: str = NS):
        return uploads.write(svc.ns(x_namespace or namespace), uid, await request.body())

    @app.post("/v1/buckets/{b}/uploads/{uid}/confirm")
    def confirm_upload(b: str, uid: str, body: dict = Body(default={}), x_namespace: str = NS):
        return uploads.confirm(svc, svc.ns(x_namespace), b, uid, body)

    @app.get("/v1/buckets/{b}/uploads/{uid}")
    def get_upload(b: str, uid: str, x_namespace: str = NS):
        return uploads.get(svc.ns(x_namespace), uid)

    @app.post("/v1/buckets/{b}/batches/list")
    @app.post("/v1/batches/list")
    def list_batches(b: str | None = None, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        # a bucket's route lists that bucket's batches alone, as Cloud's does (404 for an unknown bucket)
        bid = svc._get(ns, "buckets", b)["bucket_id"] if b else None
        rows = [svc.batch_view(ns, x) for x in ns.batches.values() if bid is None or x.get("bucket_id") == bid]
        return {"results": rows, "pagination": page_info(len(rows))}

    # collections and documents
    @app.post("/v1/collections")
    def create_collection(body: dict = Body(...), x_namespace: str = NS):
        return svc.create_collection(svc.ns(x_namespace), body)

    @app.get("/v1/collections")
    @app.post("/v1/collections/list")
    def list_collections(x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        # each bucket's system collection first, as Cloud lists them. Cloud's mxp_ event collections exist once Cloud
        # has recorded events or webhook deliveries in them; minipeek keeps those as events, not collections
        rows = [svc.system_collection_view(ns, b) for b in ns.list("buckets")] + \
               [svc.collection_view(ns, c) for c in ns.list("collections")]
        taxa = {a.get("taxonomy_id") for c in rows for a in c.get("taxonomy_applications") or []}
        docs = sum(int(c.get("document_count") or 0) for c in rows)
        return {"results": rows, "pagination": page_info(len(rows)), "total_count": len(rows), "warnings": [],
                "stats": {"total_documents": docs, "avg_documents_per_collection": docs / len(rows) if rows else 0.0,
                          "collections_with_taxonomies": sum(1 for c in rows if c.get("taxonomy_applications")),
                          "total_feature_extractors": sum(1 for c in rows if c.get("feature_extractor")),
                          "total_taxonomies": len(taxa - {None}), "total_retrievers": len(ns.list("retrievers"))}}

    @app.get("/v1/collections/{c}")
    def get_collection(c: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        sb = None if ns.find("collections", c) else svc.system_bucket(ns, c)
        if sb is not None:  # a bucket's system collection, as the collections list shows it
            return {**svc.system_collection_view(ns, sb), "document_count_source": "live"}
        # document_count is counted for this request, which Mixpeek names `live`; nothing to do, so no next_steps
        return {**svc.collection_view(ns, svc._get(ns, "collections", c)), "document_count_source": "live"}

    @app.patch("/v1/collections/{collection_identifier}")
    def patch_collection(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        return svc.patch_collection(ns, collection_identifier, body)

    @app.delete("/v1/collections/{c}")
    def delete_collection(c: str, x_namespace: str = NS):
        return {"deleted": svc.ns(x_namespace).delete("collections", c)["collection_id"]}

    @app.post("/v1/collections/{c}/documents/list")
    def list_documents(c: str, request: Request, body: dict | None = Body(None), include_total: bool = Query(False),
                       return_presigned_urls: bool = Query(False), x_namespace: str = NS):
        ns, body = svc.ns(x_namespace), dict(body or {})
        sign = body.pop("return_presigned_urls", False) or return_presigned_urls
        out = svc.list_documents(ns, c, {**body, **({"include_total": True} if include_total else {})})
        return _signed(out, request, ns, sign)

    @app.get("/v1/collections/{c}/documents")
    def list_documents_get(c: str, request: Request, limit: int = Query(10), offset: int = Query(0),
                           return_vectors: bool = Query(False), return_presigned_urls: bool = Query(False),
                           x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        out = svc.list_documents(ns, c, {"limit": limit, "offset": offset, "return_vectors": return_vectors})
        return _signed(out, request, ns, return_presigned_urls)

    @app.get("/v1/collections/{c}/documents/count")
    def count_documents(c: str, x_namespace: str = NS):
        return {"count": svc.list_documents(svc.ns(x_namespace), c, {"limit": 0, "include_total": True})["total_documents"]}

    # bulk and batch edits (Mixpeek's Collection Documents routes), before /documents/{d} so `bulk` and `batch`
    # are not read as document ids
    from . import doc_edits as de

    def _de(fn, *a):
        try:
            return fn(*a)
        except de.EditError as e:
            raise ApiError(422, str(e)) from None

    # documents by id across the namespace (Mixpeek's Documents routes)
    @app.post("/v1/documents/list")
    def list_documents_anywhere(request: Request, body: dict = Body(default={}), limit: int | None = None,
                                offset: int | None = None, x_namespace: str = NS):
        ns, body = svc.ns(x_namespace), dict(body)
        sign = body.pop("return_presigned_urls", False)
        return _signed(_de(de.list_anywhere, svc, ns, body, limit, offset), request, ns, sign)

    @app.post("/v1/documents/list/batch")
    def list_documents_batch(body: dict = Body(...), x_namespace: str = NS):
        qs = body.get("queries")
        if not isinstance(qs, list) or not qs or len(qs) > 10:
            raise ApiError(422, "queries holds 1 to 10 {key, request}")
        if any(not isinstance(q, dict) or not q.get("key") or not isinstance(q.get("request"), dict) for q in qs):
            raise ApiError(422, "each query is {key, request}: a key and a POST /v1/documents/list body")
        ns = svc.ns(x_namespace)
        out = []
        for q in qs:  # one failed query never fails the others
            try:
                out.append({"key": q["key"], "response": de.list_anywhere(svc, ns, q["request"]), "error": None})
            except Exception as e:  # noqa: BLE001
                out.append({"key": q["key"], "response": None, "error": str(e)[:500]})
        return {"results": out}

    @app.get("/v1/documents/{document_id}")
    def get_document_anywhere(document_id: str, return_vectors: bool = False, x_namespace: str = NS):
        from .service import public

        hit = de.find(svc.ns(x_namespace), document_id)
        if hit is None:
            raise ApiError(404, f"document '{document_id}' not found in this namespace")
        return public(hit[1], return_vectors)

    @app.patch("/v1/documents/{document_id}")
    def patch_document_anywhere(document_id: str, body: dict = Body(default={}), x_namespace: str = NS):
        return _de(de.update_anywhere, svc.ns(x_namespace), document_id, body)

    @app.put("/v1/documents/{document_id}")
    def put_document_anywhere(document_id: str, body: dict = Body(default={}), x_namespace: str = NS):
        return _de(de.update_anywhere, svc.ns(x_namespace), document_id, body)

    @app.patch("/v1/collections/{collection_identifier}/documents/bulk")
    def bulk_update_documents(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        return _de(de.bulk, svc, svc.ns(x_namespace), collection_identifier, body)

    @app.post("/v1/collections/{collection_identifier}/documents/batch")
    def batch_update_documents(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        return _de(de.batch_update, svc, svc.ns(x_namespace), collection_identifier, body)

    @app.delete("/v1/collections/{collection_identifier}/documents/batch")
    def batch_delete_documents(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        return _de(de.batch_delete, svc, svc.ns(x_namespace), collection_identifier, body)

    @app.put("/v1/collections/{collection_identifier}/documents/{document_id}")
    def replace_document(collection_identifier: str, document_id: str, body: dict = Body(...), x_namespace: str = NS):
        return _de(de.replace, svc, svc.ns(x_namespace), collection_identifier, document_id, body)

    @app.patch("/v1/collections/{c}/documents/{d}")
    def patch_document(c: str, d: str, body: dict = Body(default={}), x_namespace: str = NS):
        """PatchDocumentRequest: the fields given are merged into the document (ids and system fields stay)."""
        ns = svc.ns(x_namespace)
        cid = svc._get(ns, "collections", c)["collection_id"]
        rows = ns.rows("collections", cid)
        hit = next((x for x in rows if x["document_id"] == d), None)
        if hit is None:
            raise ApiError(404, f"document '{d}' not found")
        new = de._merge(hit, body)  # Mixpeek's PATCH: null removes a field, metadata merges by key
        ns.upsert_rows("collections", cid, [new], "document_id")
        from .service import public

        return public(new, False)

    @app.delete("/v1/collections/{c}/documents/{d}")
    def delete_document(c: str, d: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        cid = svc._get(ns, "collections", c)["collection_id"]
        rows = ns.rows("collections", cid)
        if not any(x["document_id"] == d for x in rows):
            raise ApiError(404, f"document '{d}' not found")
        ns.write_rows("collections", cid, [x for x in rows if x["document_id"] != d])
        return {"document_id": d, "deleted": True}

    @app.post("/v1/documents/batch-get")
    def batch_get_documents(request: Request, body: dict = Body(...), x_namespace: str = NS):
        """Mixpeek's BatchGetDocumentsRequest -> BatchGetDocumentsResponse: the documents with these ids, from any
        collection in the namespace, and the ids not found. return_presigned_urls defaults to true here, as on Mixpeek:
        a local file a document names becomes a link to /minipeek/media; false answers the stored paths."""
        ids = body.get("document_ids")
        if not isinstance(ids, list) or not ids or len(ids) > 1000 or not all(isinstance(i, str) for i in ids):
            raise ApiError(422, "document_ids is a list of 1 to 1000 document ids")
        unknown = set(body) - {"document_ids", "return_presigned_urls"}
        if unknown:
            raise ApiError(422, f"unknown field(s) {sorted(unknown)}")
        from .service import public

        ns = svc.ns(x_namespace)
        wanted, found = set(ids), {}
        for col in ns.list("collections"):
            for row in ns.rows("collections", col["collection_id"]):
                if row["document_id"] in wanted and row["document_id"] not in found:
                    found[row["document_id"]] = public(row, False)
            if len(found) == len(wanted):
                break
        out = {"documents": [found[i] for i in dict.fromkeys(ids) if i in found],
               "not_found": [i for i in dict.fromkeys(ids) if i not in found]}
        return _signed(out, request, ns, body.get("return_presigned_urls", True) is not False)

    @app.get("/v1/collections/{c}/documents/{d}")
    def get_document(c: str, d: str, request: Request, return_vectors: bool = False,
                     return_presigned_urls: bool = False, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        hit = next((x for x in ns.rows("collections", svc._get(ns, "collections", c)["collection_id"]) if x["document_id"] == d), None)
        if hit is None:
            raise ApiError(404, f"document '{d}' not found")
        from .service import public

        return _signed(public(hit, return_vectors), request, ns, return_presigned_urls)

    @app.post("/v1/collections/{c}/documents")
    def create_document(c: str, body: dict = Body(...), x_namespace: str = NS):
        """Mixpeek's create: the one document written, as DocumentResponse."""
        ns = svc.ns(x_namespace)
        did = svc.upsert_documents(ns, c, [body])["document_ids"][0]
        cid = svc._get(ns, "collections", c)["collection_id"]
        out = public(next(d for d in ns.rows("collections", cid) if d["document_id"] == did))
        out.pop("metadata", None)  # DocumentResponse declares no metadata; Cloud keeps it and does not echo it
        # the schema version the document was written in: v1, metadata kept nested under `metadata`, as minipeek
        # stores it (Mixpeek's create_payload: the request's, else v1 unless the flat schema is enabled)
        out["document_schema_version"] = body.get("document_schema_version") or "v1"
        return out

    # retrievers
    @app.post("/v1/retrievers/{r}/clone")
    def clone_retriever(r: str, body: dict = Body(...), x_namespace: str = NS):
        """Cloud's clone: a new retriever from this one's configuration, with any field the body names replaced."""
        ns = svc.ns(x_namespace)
        src = svc._get(ns, "retrievers", r)
        if not body.get("retriever_name"):
            raise ApiError(422, "retriever_name is required: the clone's name")
        keys = ("description", "stages", "input_schema", "budget_limits", "tags", "planner", "read_consistency",
                "display_config")
        new = {k: copy.deepcopy(src[k]) for k in keys if src.get(k) is not None}
        new["collection_identifiers"] = list(src.get("collection_ids") or [])
        new.update({k: v for k, v in body.items() if v is not None})
        made = svc.create_retriever(ns, new)
        return {"retriever": made, "source_retriever_id": src["retriever_id"]}

    @app.post("/v1/collections/{c}/clone")
    def clone_collection(c: str, body: dict = Body(...), x_namespace: str = NS):
        """Cloud's clone: a new, empty collection from this one's configuration, with any field the body names
        replaced; its documents come from processing its source, as on Cloud."""
        ns = svc.ns(x_namespace)
        src = svc._get(ns, "collections", c)
        if not body.get("collection_name"):
            raise ApiError(422, "collection_name is required: the clone's name")
        keys = ("description", "source", "feature_extractor", "enabled", "metadata", "taxonomy_applications",
                "retriever_transform", "schedule", "alert_applications", "cluster_applications", "tiering",
                "retriever_enrichments")
        new = {k: copy.deepcopy(src[k]) for k in keys if src.get(k) is not None}
        new.update({k: v for k, v in body.items() if v is not None})
        made = svc.create_collection(ns, new)
        return {"collection": made, "source_collection_id": src["collection_id"]}

    @app.post("/v1/retrievers")
    def create_retriever(body: dict = Body(...), x_namespace: str = NS):
        r = retriever_view(svc.create_retriever(svc.ns(x_namespace), body))
        return {"retriever": r, **r}

    @app.get("/v1/retrievers")
    @app.post("/v1/retrievers/list")
    def list_retrievers(x_namespace: str = NS):
        rows = [retriever_view(x) for x in svc.ns(x_namespace).list("retrievers")]
        return {"results": rows, "pagination": page_info(len(rows)), "total": len(rows), "warnings": []}

    @app.get("/v1/retrievers/stages")
    def stages():
        from .stages import STAGES

        return {"results": [{"stage_id": s} for s in sorted(STAGES)]}

    # benchmarks: Mixpeek's replay of recorded sessions through a baseline and candidates (minipeek/benchmarks.py),
    # run in the request. Registered before /v1/retrievers/{r}, which would take "benchmarks" as a retriever.
    @app.post("/v1/retrievers/benchmarks")
    def create_benchmark(body: dict = Body(...), x_namespace: str = NS):
        from . import benchmarks as bm

        try:
            return bm.create(svc, svc.ns(x_namespace), body)
        except bm.BenchmarkError as e:
            raise ApiError(422, str(e)) from None

    @app.get("/v1/retrievers/benchmarks")
    def list_benchmarks(retriever_id: str | None = Query(None), status: str | None = Query(None),
                        page: int = Query(1), page_size: int = Query(20), x_namespace: str = NS):
        from . import benchmarks as bm

        try:
            return bm.listing(svc.ns(x_namespace), retriever_id, status, page, page_size)
        except bm.BenchmarkError as e:
            raise ApiError(400, str(e)) from None

    @app.get("/v1/retrievers/benchmarks/{benchmark_id}")
    def get_benchmark(benchmark_id: str, x_namespace: str = NS):
        from . import benchmarks as bm

        try:
            return bm.get(svc.ns(x_namespace), benchmark_id)
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None

    @app.delete("/v1/retrievers/benchmarks/{benchmark_id}", status_code=204)
    def delete_benchmark(benchmark_id: str, x_namespace: str = NS):
        from fastapi import Response

        from . import benchmarks as bm

        try:
            bm.delete(svc.ns(x_namespace), benchmark_id)
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None
        return Response(status_code=204)

    from . import executions as exx

    def _ex(fn, *a):
        try:
            return fn(*a)
        except exx.ExecutionError as e:
            raise ApiError(e.status, str(e)) from None

    @app.get("/v1/retrievers/{r}/executions/{e}")
    def execution_detail(r: str, e: str, x_namespace: str = NS):
        return _ex(exx.detail, svc, svc.ns(x_namespace), r, e)

    @app.get("/v1/retrievers/{r}/executions/{e}/status")
    def execution_status(r: str, e: str, x_namespace: str = NS):
        return _ex(exx.status, svc, svc.ns(x_namespace), r, e)

    @app.get("/v1/retrievers/{r}/executions/{e}/profile")
    def execution_profile(r: str, e: str, x_namespace: str = NS):
        return _ex(exx.profile, svc, svc.ns(x_namespace), r, e)

    @app.post("/v1/retrievers/{r}/execute/explain")
    def execute_explain(r: str, body: dict | None = Body(None), x_namespace: str = NS):
        return _ex(exx.explain, svc, svc.ns(x_namespace), r, body)

    @app.post("/v1/retrievers/{r}/execute/batch")
    def execute_batch(r: str, body: dict = Body(...), x_namespace: str = NS):
        return _ex(exx.batch, svc, svc.ns(x_namespace), r, body)

    @app.post("/v1/retrievers/executions/list")
    def list_adhoc_executions(body: dict | None = Body(None), limit: int = 20, offset: int = 0, x_namespace: str = NS):
        """Cloud's namespace list of ad-hoc retriever executions, newest first; status and a time range filter it,
        count_only answers the total alone."""
        from .signal_store import EXECUTIONS, flush_executions, list_executions, rows as srows

        ns = svc.ns(x_namespace)
        b = body or {}
        flush_executions(ns)
        out = list_executions(ns, "adhoc", {"status": b["status"]} if b.get("status") else {}, 0, 10 ** 9)["results"]
        if b.get("start_time"):
            out = [x for x in out if str(x.get("created_at") or "") >= str(b["start_time"])]
        if b.get("end_time"):
            out = [x for x in out if str(x.get("created_at") or "") <= str(b["end_time"])]
        if b.get("count_only"):
            return {"results": [], "total": len(out), "pagination": page_info(len(out))}
        lim = min(int(limit), 100)
        return {"results": out[offset: offset + lim], "total": len(out), "pagination": page_info(len(out), offset, lim)}

    @app.get("/v1/retrievers/typeahead")
    def retriever_typeahead(q: str = Query(..., min_length=1, max_length=200), fields: str | None = None,
                            limit: int = Query(10, ge=1, le=50), x_namespace: str = NS):
        """Prefix suggestions for a search box: field values, collection names, recent searches (as Mixpeek's)."""
        return dq.typeahead(svc.ns(x_namespace), q, [f.strip() for f in fields.split(",")] if fields else None, limit)

    @app.get("/v1/retrievers/{r}")
    def get_retriever(r: str, x_namespace: str = NS):
        return retriever_view(svc._get(svc.ns(x_namespace), "retrievers", r))

    @app.patch("/v1/retrievers/{retriever_id}")
    def patch_retriever(retriever_id: str, body: dict = Body(...), x_namespace: str = NS):
        """Mixpeek's PatchRetrieverResponse: {retriever}. Where a planner block and its evolution hold are changed."""
        return {"retriever": svc.patch_retriever(svc.ns(x_namespace), retriever_id, body)}

    @app.delete("/v1/retrievers/{r}")
    def delete_retriever(r: str, x_namespace: str = NS):
        return {"deleted": svc.ns(x_namespace).delete("retrievers", r)["retriever_id"]}

    # signals: as Mixpeek keeps them, rows in the namespace's mxp_ collections (signal_store)
    @app.post("/v1/retrievers/interactions")
    def create_interaction(body: dict = Body(...), x_namespace: str = NS):
        from . import signal_store as ss

        try:
            [iid] = ss.create_interactions(svc.ns(x_namespace), [body])
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        return {"interaction_id": iid, "status": "recorded"}

    @app.post("/v1/retrievers/interactions/batch")
    def create_interactions(body: dict = Body(...), x_namespace: str = NS):
        from . import signal_store as ss

        try:
            ids = ss.create_interactions(svc.ns(x_namespace), body.get("interactions") or [])
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        return {"interaction_ids": ids, "count": len(ids)}

    @app.post("/v1/retrievers/interactions/list")
    def list_interactions(body: dict = Body(default={}), x_namespace: str = NS):
        from . import signal_store as ss

        return ss.listing(svc.ns(x_namespace), ss.INTERACTIONS, body)

    @app.get("/v1/retrievers/interactions/{interaction_id}")
    def get_interaction(interaction_id: str, x_namespace: str = NS):
        """Mixpeek's InteractionResponse; 404 when there is no such interaction."""
        from . import signal_store as ss

        got = ss.get_interaction(svc.ns(x_namespace), interaction_id)
        if got is None:
            raise ApiError(404, "Interaction not found")
        return got

    @app.delete("/v1/retrievers/interactions/{interaction_id}")
    def delete_interaction(interaction_id: str, x_namespace: str = NS):
        """Idempotent, as Mixpeek's: 200 with a message even when the interaction is already gone."""
        from . import signal_store as ss

        return ss.delete_interaction(svc.ns(x_namespace), interaction_id)

    @app.post("/v1/retrievers/{retriever_id}/executions/list")
    def list_executions(retriever_id: str, body: dict = Body(default={}),
                        limit: int | None = Query(None, ge=1, le=1000), offset: int | None = Query(None, ge=0, le=10000),
                        x_namespace: str = NS):
        """Mixpeek's ListExecutionsResponse: this retriever's runs, newest first, each with the inputs it ran with."""
        from . import signal_store as ss

        ns = svc.ns(x_namespace)
        rid = svc._get(ns, "retrievers", retriever_id)["retriever_id"]
        try:
            return ss.list_executions(ns, rid, body, offset or 0, limit or 20)
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None

    # annotations: Mixpeek's AnnotationModel, BulkAnnotationsRequest and ListAnnotationsRequest (minipeek/annotations.py)
    @app.post("/v1/annotations")
    def create_annotation(body: dict = Body(...), x_namespace: str = NS):
        from . import annotations as an
        from . import signal_store as ss

        try:
            [row] = an.create(svc.ns(x_namespace), [body])
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        return an.response(row)

    @app.post("/v1/annotations/bulk")
    def bulk_annotations(body: dict = Body(...), x_namespace: str = NS):
        """Mixpeek's {create, update, delete}. The earlier {annotations: [...]} body is still taken, as creates, and
        its answer also carries the created annotations."""
        from . import annotations as an
        from . import signal_store as ss

        ns = svc.ns(x_namespace)
        legacy = "annotations" in body
        if legacy and any(k in body for k in ("create", "update", "delete")):
            raise ApiError(422, "send {create, update, delete} or {annotations}, not both")
        try:
            out = an.bulk(ns, {"create": body.get("annotations") or []} if legacy else body)
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        if legacy:
            if out["failed_count"]:
                bad = [r["error"] for r in out["results"] if not r["success"]]
                raise ApiError(422, f"{out['failed_count']} annotation(s) refused: {bad[0]}")
            ids = {r["annotation_id"] for r in out["results"]}
            rows = [an.response(r) for r in ss.rows(ns, ss.ANNOTATIONS) if r.get("annotation_id") in ids]
            out.update({"annotations": rows, "count": len(rows)})
        return out

    @app.post("/v1/annotations/list")
    def list_annotations(body: dict = Body(default={}), skip: int | None = Query(None, ge=0),
                         limit: int | None = Query(None, ge=1), x_namespace: str = NS):
        from . import annotations as an
        from . import signal_store as ss

        try:
            return an.listing(svc.ns(x_namespace), body, skip, limit)
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None

    @app.get("/v1/annotations/stats")
    def annotation_stats(document_id: str | None = Query(None), collection_id: str | None = Query(None),
                         x_namespace: str = NS):
        """Mixpeek's AnnotationStatsResponse. Registered before /v1/annotations/{annotation_id}, which would take
        "stats" as an id."""
        from . import annotations as an

        return an.stats(svc.ns(x_namespace), document_id, collection_id)

    @app.get("/v1/annotations/{annotation_id}")
    def get_annotation(annotation_id: str, x_namespace: str = NS):
        from . import annotations as an

        try:
            return an.response(an.get_row(svc.ns(x_namespace), annotation_id))
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None

    @app.patch("/v1/annotations/{annotation_id}")
    def patch_annotation(annotation_id: str, body: dict = Body(...), x_namespace: str = NS):
        from . import annotations as an
        from . import signal_store as ss

        try:
            return an.patch(svc.ns(x_namespace), annotation_id, body)
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None

    @app.delete("/v1/annotations/{annotation_id}")
    def delete_annotation(annotation_id: str, x_namespace: str = NS):
        from . import annotations as an

        try:
            return an.delete(svc.ns(x_namespace), annotation_id)
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None

    @app.get("/v1/annotations/{annotation_id}/versions")
    def annotation_versions(annotation_id: str, x_namespace: str = NS):
        from . import annotations as an

        try:
            return an.versions(an.get_row(svc.ns(x_namespace), annotation_id))
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None

    @app.get("/v1/annotations/{annotation_id}/versions/{version}")
    def annotation_at_version(annotation_id: str, version: int, x_namespace: str = NS):
        from . import annotations as an

        try:
            row = an.get_row(svc.ns(x_namespace), annotation_id)
        except KeyError as e:
            raise ApiError(404, str(e).strip('"')) from None
        at = an.at_version(row, version)
        if at is None:
            raise ApiError(404, f"Annotation '{annotation_id}' has no version {version} (current: {row.get('version') or 1})")
        return an.response(at)

    # evaluation datasets (Mixpeek's core API; minipeek/eval_datasets.py)
    @app.post("/v1/retrievers/evaluations/datasets")
    def create_dataset(body: dict = Body(...), x_namespace: str = NS):
        from . import eval_datasets as ed

        try:
            return ed.create(svc.ns(x_namespace), body)
        except FileExistsError as e:
            raise ApiError(409, str(e)) from None
        except ed.DatasetError as e:
            raise ApiError(422, str(e)) from None

    @app.get("/v1/retrievers/evaluations/datasets")
    def list_datasets(page: int = Query(1), page_size: int = Query(20), x_namespace: str = NS):
        from . import eval_datasets as ed

        return ed.listing(svc.ns(x_namespace), page, page_size)

    @app.get("/v1/retrievers/evaluations/datasets/{dataset_identifier}")
    def get_dataset(dataset_identifier: str, x_namespace: str = NS):
        from . import eval_datasets as ed

        try:
            return ed.get(svc.ns(x_namespace), dataset_identifier)
        except KeyError as e:
            raise ApiError(404, str(e).strip("'")) from None

    @app.post("/v1/retrievers/{retriever_id}/evaluations/generate-from-interactions")
    def generate_from_interactions(retriever_id: str, body: dict = Body(default={}), x_namespace: str = NS):
        from . import eval_datasets as ed

        ns = svc.ns(x_namespace)
        rid = svc._get(ns, "retrievers", retriever_id)["retriever_id"]
        try:
            return ed.from_interactions(ns, rid, body)
        except ed.DatasetError as e:
            raise ApiError(422, str(e)) from None

    # evaluation runs (Mixpeek's StartEvaluationRequest / EvaluationRecord; minipeek/evaluations.py), run in the request
    @app.post("/v1/retrievers/{retriever_id}/evaluations", status_code=202)
    def start_evaluation(retriever_id: str, body: dict = Body(...), x_namespace: str = NS):
        from . import evaluations as ev

        try:
            return ev.run(svc, svc.ns(x_namespace), retriever_id, body)
        except KeyError as e:
            raise ApiError(404, str(e).strip("'")) from None
        except ev.EvaluationError as e:
            raise ApiError(422, str(e)) from None

    @app.get("/v1/retrievers/{retriever_id}/evaluations/{evaluation_id}")
    def get_evaluation(retriever_id: str, evaluation_id: str, x_namespace: str = NS):
        from . import evaluations as ev

        ns = svc.ns(x_namespace)
        rid = svc._get(ns, "retrievers", retriever_id)["retriever_id"]
        try:
            return ev.get(ns, rid, evaluation_id)
        except KeyError as e:
            raise ApiError(404, str(e).strip("'")) from None

    @app.get("/v1/retrievers/{retriever_id}/evaluations")
    def list_evaluations(retriever_id: str, status: str | None = Query(None), dataset_name: str | None = Query(None),
                         page: int = Query(1), page_size: int = Query(20), x_namespace: str = NS):
        from . import evaluations as ev

        ns = svc.ns(x_namespace)
        rid = svc._get(ns, "retrievers", retriever_id)["retriever_id"]
        try:
            return ev.listing(ns, rid, status, dataset_name, page, page_size)
        except ev.EvaluationError as e:
            raise ApiError(422, str(e)) from None

    @app.post("/v1/retrievers/execute")
    def execute_adhoc(request: Request, body: dict = Body(...), return_presigned_urls: bool = Query(False),
                      x_namespace: str = NS):
        ns, body = svc.ns(x_namespace), dict(body)
        sign = body.pop("return_presigned_urls", False) or return_presigned_urls
        return _signed(svc.execute_adhoc(ns, body), request, ns, sign)

    @app.get("/v1/events")
    def list_events(event_type: str | None = Query(None), limit: int | None = Query(None),
                    page_size: int | None = Query(None), cursor: str | None = Query(None),
                    next_cursor: str | None = Query(None), after: str | None = Query(None),
                    namespace_id: str | None = Query(None), collection_id: str | None = Query(None),
                    x_namespace: str = NS):
        """ListEventsResponse: the change feed after the cursor, ascending seq; a namespace narrows it."""
        from . import platform_events

        scope = x_namespace or namespace_id
        return platform_events.listing(svc.ns(scope) if scope else None, event_type, limit or page_size or 100,
                                       cursor or next_cursor or after, collection_id)

    @app.post("/v1/retrievers/{r}/execute")
    def execute(r: str, request: Request, body: dict = Body(default={}), return_presigned_urls: bool = Query(False),
                x_namespace: str = NS):
        """Mixpeek's execute. return_presigned_urls (body or query) turns the local files the results name into
        links to this server, as Mixpeek signs stored media."""
        ns, body = svc.ns(x_namespace), dict(body)
        sign = body.pop("return_presigned_urls", False) or return_presigned_urls
        return _signed(svc.execute(ns, r, body), request, ns, sign)

    # taxonomies
    @app.post("/v1/taxonomies")
    def create_taxonomy(body: dict = Body(...), x_namespace: str = NS):
        return svc.create_taxonomy(svc.ns(x_namespace), body)

    @app.get("/v1/taxonomies/{t}")
    def get_taxonomy(t: str, version: int | None = None, x_namespace: str = NS):
        """TaxonomyResponse; `version` reads an earlier saved version, as on Cloud."""
        tax = svc._get(svc.ns(x_namespace), "taxonomies", t)
        if version is None or version == tax.get("version", 1):
            return tax_view(tax)
        h = next((h for h in tax.get("versions") or [] if h["version"] == version), None)
        if h is None:
            raise ApiError(404, f"taxonomy '{t}' has no version {version}")
        return tax_view(tax, h)

    def tax_view(tax: dict, version: dict | None = None) -> dict:
        cfg = (version or tax).get("config") or {}
        return {"taxonomy_id": tax["taxonomy_id"], "taxonomy_name": tax.get("taxonomy_name"),
                "description": tax.get("description"), "config": cfg, "retriever_id": cfg.get("retriever_id"),
                "input_mappings": cfg.get("input_mappings"), "nodes": tax.get("labels") or None, "ready": True,
                "version": (version or tax).get("version", 1), "metadata": tax.get("metadata") or {},
                "created_at": (version or tax).get("created_at", tax.get("created_at"))}

    from . import taxonomy_promote as tp

    def _tp(fn, *a):
        try:
            return fn(*a)
        except tp.PromoteError as e:
            raise ApiError(e.status, str(e)) from None

    @app.post("/v1/taxonomies/from-documents")
    def taxonomy_from_documents(body: dict = Body(...), x_namespace: str = NS):
        return _tp(tp.from_documents, svc, svc.ns(x_namespace), body)

    @app.post("/v1/taxonomies/{t}/nodes/from-documents")
    def taxonomy_node_from_documents(t: str, body: dict = Body(...), x_namespace: str = NS):
        return _tp(tp.add_node, svc, svc.ns(x_namespace), t, body)

    from . import taxonomy_analytics as ta  # Cloud's step analytics; AnalyticsError is an ApiError
    TA = "/v1/taxonomies/{t}/analytics"

    @app.post(TA + "/transitions")
    def analytics_transitions(t: str, body: dict = Body(...), x_namespace: str = NS):
        return ta.transitions(svc, svc.ns(x_namespace), t, body)

    @app.post(TA + "/paths")
    def analytics_paths(t: str, body: dict = Body(...), x_namespace: str = NS):
        return ta.paths(svc, svc.ns(x_namespace), t, body)

    @app.get(TA + "/available-steps")
    def analytics_steps(t: str, request: Request, x_namespace: str = NS):
        return ta.available_steps(svc, svc.ns(x_namespace), t, dict(request.query_params))

    @app.get(TA + "/runs")
    def analytics_runs(t: str, request: Request, x_namespace: str = NS):
        return ta.list_runs(svc, svc.ns(x_namespace), t, dict(request.query_params))

    @app.get(TA + "/runs/{run_id}")
    def analytics_run(t: str, run_id: str, x_namespace: str = NS):
        return ta.get_run(svc, svc.ns(x_namespace), t, run_id)

    @app.post(TA + "/runs/{run_id}/rerun")
    def analytics_rerun(t: str, run_id: str, x_namespace: str = NS):
        return ta.rerun(svc, svc.ns(x_namespace), t, run_id)

    @app.patch("/v1/taxonomies/{t}")
    def patch_taxonomy(t: str, body: dict = Body(default={}), x_namespace: str = NS):
        """Cloud's PATCH: taxonomy_name, description and metadata only; the config changes through versions or a clone."""
        ns = svc.ns(x_namespace)
        tax = svc._get(ns, "taxonomies", t)
        bad = set(body) - {"taxonomy_name", "description", "metadata"}
        if bad:
            raise ApiError(422, f"a taxonomy's {sorted(bad)} can't be patched: save a new version "
                                f"(POST /v1/taxonomies/{{id}}/versions) or clone it")
        tax.update({k: v for k, v in body.items() if v is not None})
        ns.put("taxonomies", tax)
        return tax_view(tax)

    @app.delete("/v1/taxonomies/{t}")
    def delete_taxonomy(t: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        tax = svc._get(ns, "taxonomies", t)
        ns.delete("taxonomies", tax["taxonomy_id"])
        return {"message": f"Taxonomy {tax['taxonomy_id']} deleted", "success": True}

    @app.post("/v1/taxonomies/{t}/clone")
    def clone_taxonomy(t: str, body: dict = Body(...), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        src = svc._get(ns, "taxonomies", t)
        if not body.get("taxonomy_name"):
            raise ApiError(422, "taxonomy_name is required: the clone's name")
        new = {k: copy.deepcopy(src.get(k)) for k in ("description", "config", "labels", "match_on", "match_field",
                                                       "target_field")}
        new.update({k: v for k, v in body.items() if v is not None})
        made = svc.create_taxonomy(ns, new)
        return {"taxonomy": tax_view(made), "source_taxonomy_id": src["taxonomy_id"]}

    @app.post("/v1/taxonomies/{t}/versions")
    def new_taxonomy_version(t: str, body: dict = Body(...), x_namespace: str = NS):
        """Cloud's versions: the body's config becomes the next version and the current one; earlier ones stay."""
        ns = svc.ns(x_namespace)
        tax = svc._get(ns, "taxonomies", t)
        if not isinstance(body.get("config"), dict):
            raise ApiError(422, 'send {"config": {...}}, the new version\'s config')
        hist = tax.setdefault("versions", [{"version": tax.get("version", 1), "config": copy.deepcopy(tax.get("config")),
                                            "created_at": tax.get("created_at")}])
        cfg = svc._config_ids(ns, dict(body["config"]))
        v = {"version": max(h["version"] for h in hist) + 1, "config": cfg, "created_at": time.time()}
        hist.append(v)
        tax.update({"config": cfg, "version": v["version"]})
        ns.put("taxonomies", tax)
        return tax_view(tax)

    @app.get("/v1/taxonomies/{t}/versions")
    def list_taxonomy_versions(t: str, x_namespace: str = NS):
        tax = svc._get(svc.ns(x_namespace), "taxonomies", t)
        hist = tax.get("versions") or [{"version": tax.get("version", 1), "config": tax.get("config"),
                                        "created_at": tax.get("created_at")}]
        rows = [tax_view(tax, h) for h in sorted(hist, key=lambda h: -h["version"])]
        return {"results": rows, "pagination": {"total": len(rows)}, "total_count": len(rows), "stats": None}

    @app.get("/v1/taxonomies")
    @app.post("/v1/taxonomies/list")
    def list_taxonomies(x_namespace: str = NS):
        """Cloud's TaxonomyResponse rows, 10 to a page by default, with the namespace's taxonomy stats."""
        rows = [tax_view(t) for t in svc.ns(x_namespace).list("taxonomies")]
        flat = sum(1 for t in rows if (t["config"].get("taxonomy_type") or "flat") == "flat")
        return {"results": rows, "pagination": page_info(len(rows), 0, 10), "total_count": len(rows),
                "stats": {"total_taxonomies": len(rows), "flat_taxonomies": flat, "hierarchical_taxonomies": len(rows) - flat,
                          "taxonomies_with_retrievers": sum(1 for t in rows if t.get("retriever_id"))}}

    def _tax_test(t: str, body: dict, x_namespace: str):
        """Cloud's taxonomy execute: a test of the taxonomy on 1 to 5 sample documents (source_documents, or the
        first five of source_collection_id), answered at once as JoinResponse and saved nowhere. To label a
        collection, use POST /v1/collections/{c}/apply-taxonomy."""
        ns = svc.ns(x_namespace)
        tax = svc._get(ns, "taxonomies", t)
        docs = body.get("source_documents")
        if not docs and body.get("source_collection_id"):
            cid = svc._get(ns, "collections", body["source_collection_id"])["collection_id"]
            docs = ns.rows("collections", cid)[:5]
        if not docs:
            raise ApiError(422, "send source_documents (1 to 5 sample documents) or source_collection_id; to label a "
                                "whole collection use POST /v1/collections/{collection}/apply-taxonomy")
        docs = [d if isinstance(d, dict) else {"document_id": str(d)} for d in docs][:5]
        out = svc.apply_taxonomy(ns, tax, None, samples=docs)
        res = [public(d) for d in out["labelled"]]
        return {"stats": {"source_documents": len(docs), "enriched": out["documents_enriched"],
                          "unmatched": len(docs) - out["documents_enriched"]},
                "results": res, "matches": [{"document_id": d.get("document_id"),
                                             "matched": i < len(res)} for i, d in enumerate(out["labelled"])]}

    @app.post("/v1/taxonomies/{t}/execute")
    def execute_taxonomy(t: str, body: dict = Body(default={}), x_namespace: str = NS):
        return _tax_test(t, body, x_namespace)

    @app.post("/v1/taxonomies/execute/{t}")
    def execute_taxonomy_verb_first(t: str, body: dict = Body(default={}), x_namespace: str = NS):
        return _tax_test(t, body, x_namespace)

    @app.post("/v1/collections/{c}/apply-taxonomy")
    def apply_taxonomy_route(c: str, body: dict = Body(...), x_namespace: str = NS):
        """Cloud's backfill: label the collection's existing documents with the taxonomy and write them. It answers
        a task (run before the answer here); scroll_filters narrows the documents."""
        import secrets as _s

        ns = svc.ns(x_namespace)
        if not body.get("taxonomy_id"):
            raise ApiError(422, "taxonomy_id is required")
        tax = svc._get(ns, "taxonomies", body["taxonomy_id"])
        col = svc._get(ns, "collections", c)
        ids = None
        if body.get("scroll_filters"):
            from .doc_queries import coerce_filters

            f = coerce_filters(body["scroll_filters"])
            ids = [d["document_id"] for d in ns.rows("collections", col["collection_id"]) if matches(d, f)]
        n = len(ids) if ids is not None else len(ns.rows("collections", col["collection_id"]))
        svc.apply_taxonomy(ns, tax, col["collection_id"], ids)
        return {"task_id": f"task_{_s.token_hex(8)}", "status": "COMPLETED", "collection_id": col["collection_id"],
                "taxonomy_id": tax["taxonomy_id"], "estimated_documents": n, "already_running": False}

    # clusters
    # cluster triggers (Mixpeek's Cluster Triggers routes), registered before /v1/clusters/{id} routes
    from . import cluster_triggers as ct

    def _trig(fn, *a):
        try:
            return fn(*a)
        except ct.TriggerError as e:
            raise ApiError(422, str(e)) from None

    def _cluster_trigger(x_namespace, tid):
        try:
            return ct.get(svc.ns(x_namespace), tid)
        except NotFound as e:
            raise ApiError(404, str(e)) from None

    @app.post("/v1/clusters/triggers")
    def create_cluster_trigger(body: dict = Body(...), x_namespace: str = NS):
        return _trig(ct.create, svc, svc.ns(x_namespace), body)

    @app.post("/v1/clusters/triggers/list")
    def list_cluster_triggers(body: dict | None = Body(None), x_namespace: str = NS):
        return ct.listing(svc.ns(x_namespace), body or {})

    @app.get("/v1/clusters/triggers/{tid}")
    def get_cluster_trigger(tid: str, x_namespace: str = NS):
        try:
            return ct.public(ct.get(svc.ns(x_namespace), tid), svc.ns(x_namespace))
        except NotFound as e:
            raise ApiError(404, str(e)) from None

    @app.patch("/v1/clusters/triggers/{tid}")
    def update_cluster_trigger(tid: str, body: dict = Body(...), x_namespace: str = NS):
        _cluster_trigger(x_namespace, tid)
        return _trig(ct.update, svc.ns(x_namespace), tid, body)

    @app.delete("/v1/clusters/triggers/{tid}")
    def delete_cluster_trigger(tid: str, x_namespace: str = NS):
        _cluster_trigger(x_namespace, tid)
        return ct.delete(svc.ns(x_namespace), tid)

    @app.post("/v1/clusters/triggers/{tid}/pause")
    def pause_cluster_trigger(tid: str, x_namespace: str = NS):
        _cluster_trigger(x_namespace, tid)
        return ct.set_status(svc.ns(x_namespace), tid, "paused")

    @app.post("/v1/clusters/triggers/{tid}/resume")
    def resume_cluster_trigger(tid: str, x_namespace: str = NS):
        _cluster_trigger(x_namespace, tid)
        return ct.set_status(svc.ns(x_namespace), tid, "active")

    @app.post("/v1/clusters/triggers/{tid}/history")
    def cluster_trigger_history(tid: str, body: dict | None = Body(None), x_namespace: str = NS):
        _cluster_trigger(x_namespace, tid)
        return ct.history(svc.ns(x_namespace), tid, body or {})

    # aggregate and distinct over a collection's documents (Mixpeek's Collection Documents routes)
    from . import doc_queries as dq

    def _dq(fn, *a):
        try:
            return fn(*a)
        except dq.QueryError as e:
            raise ApiError(422, str(e)) from None

    @app.post("/v1/collections/{collection_identifier}/documents/aggregate")
    def aggregate_documents(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        return _dq(dq.aggregate, svc, svc.ns(x_namespace), collection_identifier, body)

    @app.post("/v1/collections/{collection_identifier}/documents/distinct")
    def distinct_values(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        return _dq(dq.distinct, svc, svc.ns(x_namespace), collection_identifier, body)

    @app.post("/v1/collections/{collection_identifier}/documents/schema/validate")
    def validate_document_schema(collection_identifier: str, body: dict = Body(...), x_namespace: str = NS):
        from .doc_edits import validate_schema

        return validate_schema(svc, svc.ns(x_namespace), collection_identifier, body)

    # lineage and the decomposition tree (Mixpeek's Document Lineage and Collection Documents routes)
    from . import lineage as lg

    def _lg(fn, *a):
        try:
            return fn(*a)
        except lg.LineageError as e:
            raise ApiError(404, str(e)) from None

    @app.get("/v1/collections/{collection_identifier}/documents/{document_id}/ancestors")
    def document_ancestors(collection_identifier: str, document_id: str, x_namespace: str = NS):
        return _lg(lg.ancestors, svc, svc.ns(x_namespace), collection_identifier, document_id)

    @app.get("/v1/collections/{collection_identifier}/documents/{document_id}/descendants")
    def document_descendants(collection_identifier: str, document_id: str, x_namespace: str = NS):
        return _lg(lg.descendants, svc, svc.ns(x_namespace), collection_identifier, document_id)

    @app.get("/v1/collections/{collection_id}/documents/{document_id}/lineage")
    def document_lineage(collection_id: str, document_id: str, x_namespace: str = NS):
        return _lg(lg.lineage, svc, svc.ns(x_namespace), collection_id, document_id)

    @app.get("/v1/objects/{object_id}/documents")
    def object_documents(object_id: str, collection_ids: list[str] | None = Query(None), x_namespace: str = NS):
        return _lg(lg.object_documents, svc.ns(x_namespace), object_id, collection_ids)

    @app.get("/v1/objects/{object_id}/decomposition-tree")
    def decomposition_tree(object_id: str, include_document_ids: bool = False, x_namespace: str = NS):
        return _lg(lg.decomposition_tree, svc.ns(x_namespace), object_id, include_document_ids)

    # a namespace's own models (Mixpeek's namespace models routes): upload an archive, deploy it, name it by model_id
    from . import models_registry as mr

    def _ns_of(namespace_id):
        return svc.ns(namespace_id)

    def _mr(fn, *a):
        try:
            return fn(*a)
        except mr.ModelError as e:
            raise ApiError(422, str(e)) from None
        except FileExistsError as e:
            raise ApiError(409, str(e)) from None

    @app.post("/v1/namespaces/{namespace_id}/models")
    async def upload_model(namespace_id: str, request: Request):
        form = await request.form()
        f = form.get("file")
        if f is None or not hasattr(f, "read"):
            raise ApiError(422, "file is required: the model archive (.tar.gz)")
        data = await f.read()
        fields = {k: form.get(k) for k in ("name", "version", "model_format", "framework", "task_type", "num_cpus",
                                           "num_gpus", "memory_gb") if form.get(k) not in (None, "")}
        return _mr(mr.upload, svc, _ns_of(namespace_id), data, fields)

    @app.get("/v1/namespaces/{namespace_id}/models")
    def list_models(namespace_id: str):
        return mr.listing(_ns_of(namespace_id))

    @app.get("/v1/namespaces/{namespace_id}/models/available")
    def available_models(namespace_id: str):
        ns = _ns_of(namespace_id)  # organization models: minipeek has one local organization and none of its own
        return {"success": True, "models": [], "total": 0, "namespace_id": ns.id}

    @app.post("/v1/namespaces/{namespace_id}/models/org/{model_id}/enable")
    def enable_org_model(namespace_id: str, model_id: str, body: dict | None = Body(None)):
        raise ApiError(404, f"organization model '{model_id}' not found: minipeek has no organization models; upload "
                            "it to the namespace with POST /v1/namespaces/{namespace_id}/models")

    @app.post("/v1/namespaces/{namespace_id}/models/org/{model_id}/disable")
    def disable_org_model(namespace_id: str, model_id: str):
        raise ApiError(404, f"organization model '{model_id}' not found")

    @app.get("/v1/namespaces/{namespace_id}/models/{model_id}")
    def get_model(namespace_id: str, model_id: str):
        return mr.get(_ns_of(namespace_id), model_id)

    @app.delete("/v1/namespaces/{namespace_id}/models/{model_id}")
    def delete_model(namespace_id: str, model_id: str):
        return mr.delete(svc, _ns_of(namespace_id), model_id)

    @app.post("/v1/namespaces/{namespace_id}/models/{model_id}/deploy")
    def deploy_model(namespace_id: str, model_id: str):
        return mr.deploy(svc, _ns_of(namespace_id), model_id)

    # triggers (Mixpeek's Triggers routes: cluster, taxonomy_enrichment and retriever_execution actions)
    from . import triggers as tg

    @app.post("/v1/triggers")
    def create_trigger(body: dict = Body(...), x_namespace: str = NS):
        return _trig(tg.create, svc, svc.ns(x_namespace), body)

    @app.get("/v1/triggers")
    @app.post("/v1/triggers/list")
    def list_triggers(body: dict | None = Body(None), x_namespace: str = NS):
        return tg.listing(svc.ns(x_namespace), body or {})

    @app.get("/v1/triggers/{tid}")
    def get_trigger(tid: str, x_namespace: str = NS):
        return tg.public(svc._get(svc.ns(x_namespace), "triggers", tid))

    @app.patch("/v1/triggers/{tid}")
    def update_trigger(tid: str, body: dict = Body(...), x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return _trig(tg.update, svc.ns(x_namespace), tid, body)

    @app.delete("/v1/triggers/{tid}")
    def delete_trigger(tid: str, x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return tg.delete(svc.ns(x_namespace), tid)

    @app.post("/v1/triggers/{tid}/pause")
    def pause_trigger(tid: str, x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return tg.update(svc.ns(x_namespace), tid, {"status": "paused"})

    @app.post("/v1/triggers/{tid}/resume")
    def resume_trigger(tid: str, x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return tg.update(svc.ns(x_namespace), tid, {"status": "active"})

    @app.post("/v1/triggers/{tid}/execute")
    def execute_trigger(tid: str, x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return tg.execute(svc, svc.ns(x_namespace), tid)

    @app.get("/v1/triggers/{tid}/history")
    def trigger_history(tid: str, offset: int = 0, limit: int = 50, x_namespace: str = NS):
        svc._get(svc.ns(x_namespace), "triggers", tid)
        return tg.history(svc.ns(x_namespace), tid, offset, limit)

    @app.post("/v1/clusters")
    def create_cluster(body: dict = Body(...), x_namespace: str = NS):
        return svc.create_cluster(svc.ns(x_namespace), body)

    @app.get("/v1/clusters")
    @app.post("/v1/clusters/list")
    def list_clusters(x_namespace: str = NS):
        rows = svc.ns(x_namespace).list("clusters")
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.post("/v1/clusters/{c}/execute")
    def execute_cluster(c: str, x_namespace: str = NS):
        return svc.execute_cluster(svc.ns(x_namespace), c)

    @app.patch("/v1/clusters/{c}")
    def patch_cluster(c: str, body: dict = Body(...), x_namespace: str = NS):
        """Partially Update Cluster (PatchClusterRequest): name, description, metadata, filters, sample_size and
        algorithm_params; each takes effect on the next execute, as on Mixpeek."""
        ns = svc.ns(x_namespace)
        cl = svc._get(ns, "clusters", c)
        for k in ("cluster_name", "description", "metadata", "filters", "sample_size"):
            if body.get(k) is not None:
                cl[k] = body[k]
        if body.get("algorithm_params") is not None:
            vc = cl.setdefault("vector_config", {})
            vc["kmeans_parameters"] = {**(vc.get("kmeans_parameters") or {}), **body["algorithm_params"]}
        ns.put("clusters", cl)
        return get_cluster(cl["cluster_id"], x_namespace)

    @app.get("/v1/clusters/{c}")
    def get_cluster(c: str, x_namespace: str = NS):
        """Get Cluster: Mixpeek's ClusterMetadata fields only (status, num_clusters, last_run_id, output collections)."""
        ns = svc.ns(x_namespace)
        cl = svc._get(ns, "clusters", c)
        run = cl.get("last_run") or {}
        groups = run.get("groups") or []
        vc = cl.get("vector_config") or {}
        return {"cluster_id": cl["cluster_id"], "cluster_name": cl.get("cluster_name"), "namespace_id": ns.id,
                "description": cl.get("description"), "cluster_type": "vector",
                "input_collections": cl.get("collection_ids") or [], "feature_uris": [vc.get("feature_uri")] if vc.get("feature_uri") else [],
                "algorithm": vc.get("clustering_method") or "kmeans",
                "algorithm_params": vc.get("kmeans_parameters") or vc.get("algorithm_params") or {},
                "filters": cl.get("filters"), "status": (run.get("status") or "PENDING").lower(),
                "num_clusters": len(groups) if run else None,
                "num_documents_clustered": sum(g.get("num_members", 0) for g in groups) if run else None,
                "last_run_id": run.get("run_id"), "last_executed_at": run.get("completed_at"),
                "completed_at": run.get("completed_at"), "created_at": cl.get("created_at"),
                "output_collection_ids": cl.get("output_collection_ids") or [],
                "output_collection_names": [cl["output_collection_name"]] if cl.get("output_collection_name") else [],
                "enrich_source": bool(cl.get("enrich_source_collection")), "metadata": cl.get("metadata") or {}}

    @app.get("/v1/clusters/{c}/groups")
    def cluster_groups(c: str, x_namespace: str = NS):
        """List Cluster Groups: Mixpeek's ClusterGroupsResponse."""
        cl = svc._get(svc.ns(x_namespace), "clusters", c)
        run = cl.get("last_run") or {}
        groups = [{"cluster_id": g["cluster_id"], "label": g.get("label"), "summary": g.get("summary"),
                   "keywords": g.get("keywords") or [], "member_count": g.get("num_members", 0)}
                  for g in run.get("groups") or []]
        return {"cluster_id": cl["cluster_id"], "run_id": run.get("run_id"), "total_groups": len(groups),
                "total_documents": sum(g["member_count"] for g in groups), "member_counts_stale": False,
                "groups": groups}

    # storage connections and bucket syncs (connections.py, syncs.py), on Mixpeek's routes and models
    from . import connections as cx
    from . import syncs as sy

    def _cx(fn, *a, **k):
        try:
            return fn(*a, **k)
        except KeyError as e:
            raise ApiError(404, str(e).strip("'\"")) from None
        except cx.ConnectionError_ as e:
            raise ApiError(422, str(e)) from None

    def _sy(fn, *a, **k):
        try:
            return fn(*a, **k)
        except sy.SyncError as e:
            raise ApiError(e.status, str(e)) from None
        except KeyError as e:
            raise ApiError(404, str(e).strip("'\"")) from None
        except cx.ConnectionError_ as e:
            raise ApiError(422, str(e)) from None

    @app.post("/v1/organizations/connections")
    def connection_create(body: dict = Body(...)):
        return _cx(cx.create, svc.store, body)

    @app.post("/v1/organizations/connections/list")
    def connection_list(body: dict | None = Body(None), limit: int = 20, offset: int = 0):
        return _cx(cx.list_, svc.store, body, limit, offset)

    @app.get("/v1/organizations/connections/{connection_identifier}")
    def connection_get(connection_identifier: str):
        return _cx(cx.get, svc.store, connection_identifier)

    @app.patch("/v1/organizations/connections/{connection_identifier}")
    def connection_patch(connection_identifier: str, body: dict = Body(...)):
        return _cx(cx.patch, svc.store, connection_identifier, body)

    @app.delete("/v1/organizations/connections/{connection_identifier}")
    def connection_delete(connection_identifier: str):
        return _cx(cx.delete, svc.store, connection_identifier)

    @app.post("/v1/organizations/connections/{connection_identifier}/test")
    def connection_test(connection_identifier: str):
        return _cx(cx.test, svc.store, connection_identifier)

    @app.get("/v1/organizations/connections/{connection_identifier}/folders")
    def connection_folders(connection_identifier: str, path: str | None = None):
        return _cx(cx.folders, svc.store, connection_identifier, path)

    @app.get("/v1/organizations/connections/{connection_identifier}/files")
    def connection_files(connection_identifier: str, path: str | None = None, max_results: int | None = None):
        return _cx(cx.files, svc.store, connection_identifier, path, max_results)

    SY = "/v1/buckets/{bucket_id}/syncs"

    @app.post(SY)
    def sync_create(bucket_id: str, body: dict = Body(...), x_namespace: str = NS):
        return _sy(sy.create, svc, svc.ns(x_namespace), bucket_id, body)

    @app.post(SY + "/list")
    def sync_list(bucket_id: str, body: dict | None = Body(None), limit: int = 20, offset: int = 0, x_namespace: str = NS):
        return _sy(sy.list_, svc, svc.ns(x_namespace), bucket_id, body, limit, offset)

    @app.get(SY + "/{sync_config_id}")
    def sync_get(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.get, svc, svc.ns(x_namespace), bucket_id, sync_config_id)

    @app.patch(SY + "/{sync_config_id}")
    def sync_patch(bucket_id: str, sync_config_id: str, body: dict = Body(...), x_namespace: str = NS):
        return _sy(sy.patch, svc, svc.ns(x_namespace), bucket_id, sync_config_id, body)

    @app.delete(SY + "/{sync_config_id}")
    def sync_delete(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.delete, svc, svc.ns(x_namespace), bucket_id, sync_config_id)

    @app.post(SY + "/{sync_config_id}/trigger")
    def sync_trigger(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.trigger, svc, svc.ns(x_namespace), bucket_id, sync_config_id)

    @app.post(SY + "/{sync_config_id}/pause")
    def sync_pause(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.set_paused, svc, svc.ns(x_namespace), bucket_id, sync_config_id, True)

    @app.post(SY + "/{sync_config_id}/resume")
    def sync_resume(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.set_paused, svc, svc.ns(x_namespace), bucket_id, sync_config_id, False)

    @app.post(SY + "/{sync_config_id}/unlock")
    def sync_unlock(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.unlock, svc, svc.ns(x_namespace), bucket_id, sync_config_id)

    @app.get(SY + "/{sync_config_id}/metrics")
    def sync_metrics(bucket_id: str, sync_config_id: str, x_namespace: str = NS):
        return _sy(sy.metrics, svc, svc.ns(x_namespace), bucket_id, sync_config_id)

    @app.post(SY + "/{sync_config_id}/jobs")
    def sync_jobs(bucket_id: str, sync_config_id: str, body: dict | None = Body(None), limit: int = 20, offset: int = 0,
                  x_namespace: str = NS):
        return _sy(sy.jobs, svc, svc.ns(x_namespace), bucket_id, sync_config_id, body, limit, offset)

    @app.get(SY + "/{sync_config_id}/jobs/{sync_job_id}")
    def sync_job(bucket_id: str, sync_config_id: str, sync_job_id: str, x_namespace: str = NS):
        return _sy(sy.job, svc, svc.ns(x_namespace), bucket_id, sync_config_id, sync_job_id)

    @app.post(SY + "/{sync_config_id}/dlq")
    def sync_dlq(bucket_id: str, sync_config_id: str, body: dict | None = Body(None), x_namespace: str = NS):
        return _sy(sy.dlq, svc, svc.ns(x_namespace), bucket_id, sync_config_id, body)

    @app.post(SY + "/{sync_config_id}/dlq/requeue")
    def sync_dlq_requeue(bucket_id: str, sync_config_id: str, body: dict | None = Body(None), x_namespace: str = NS):
        return _sy(sy.requeue, svc, svc.ns(x_namespace), bucket_id, sync_config_id, body)

    @app.post(SY + "/{sync_config_id}/dlq/bulk-mark-failed")
    def sync_dlq_mark(bucket_id: str, sync_config_id: str, body: dict = Body(...), x_namespace: str = NS):
        return _sy(sy.mark_failed, svc, svc.ns(x_namespace), bucket_id, sync_config_id, body)

    # the manifest
    @app.post("/v1/manifest/apply", openapi_extra={"requestBody": {"content": {
        "multipart/form-data": {"schema": {"type": "object", "properties": {"manifest_file": {"type": "string", "format": "binary"}}}},
        "application/x-yaml": {"schema": {"type": "string"}}}}})
    async def manifest_apply(request: Request, mode: str = Query("upsert"), dry_run: bool = Query(False),
                             wait_for_seed: bool = Query(False)):
        """Apply a namespace manifest: a multipart `manifest_file` (as Mixpeek takes it) or the YAML as the body.
        The multipart `parameters` field (a JSON object, as on Mixpeek) or query `param.<name>=<value>` sets a
        manifest parameter. Seeds run before the answer here; as on Mixpeek, each is a `seed` resource, and
        seed_batches reports them only when the caller asked to wait for them (wait_for_seed)."""
        text, params = await _manifest_form(request)
        header = request.headers.get("x-namespace")
        caller = svc.store.find_namespace(header) if header else None
        try:
            out = svc.apply_manifest(text, mode=mode, dry_run=dry_run, params=params)
        except (ValueError, KeyError) as e:
            raise ApiError(422, f"manifest: {e}") from None
        if not wait_for_seed:
            out["seed_batches"] = []
        declared = {r["name"] if r["resource_type"] == "namespace" else r.get("namespace")
                    for r in out.get("resources") or []} - {None}
        warning = None  # caller_namespace.apply_warning
        if header and caller is None:
            warning = (f"X-Namespace '{header}' names no namespace in this organization, and apply does not read it: "
                       f"it builds in the namespaces the manifest declares ({', '.join(sorted(declared)) or 'none'}).")
        elif caller is not None and caller.name not in declared and caller.id not in declared:
            warning = (f"X-Namespace is '{caller.name}' ({caller.id}), but the manifest declares "
                       f"{', '.join(sorted(declared)) or 'no namespace'}, so apply builds there and nothing goes into "
                       f"'{caller.name}' or reads its buckets. To build in '{caller.name}', name it under namespaces: "
                       f"and apply with mode=create_missing.")
        if warning:
            out["warnings"] = [*(out.get("warnings") or []), warning]
        return {**out, **_next_steps(out, str(request.base_url).rstrip("/"))}

    def _next_steps(out: dict, base: str) -> dict:
        """Mixpeek's apply extras: next_steps (for each retriever a real apply made or found, its execute URL on this
        server, a first query with each required input as a <placeholder>, a curl and the UI that shows it),
        readiness (empty: no extractor here needs a Ray Serve app) and rollback_orphans (empty: nothing is left
        half-made)."""
        steps = []
        order = out.pop("_declared_retrievers", None) or []  # Mixpeek lists them as the manifest declares them
        rank = {n: i for i, n in enumerate(order)}
        made = sorted(out.get("resources") or [], key=lambda r: rank.get(r.get("name"), len(rank))
                      if r.get("resource_type") == "retriever" else len(rank))
        for r in made if out.get("success") and not out.get("dry_run") else []:
            n = svc.store.find_namespace(r.get("namespace") or "") if r.get("resource_type") == "retriever" else None
            ret = n.find("retrievers", r.get("resource_id") or r["name"]) if n is not None else None
            if ret is None:
                continue
            schema = ret.get("input_schema") or {}
            schema = schema.get("properties", schema) if isinstance(schema, dict) else {}
            need = [k for k, v in schema.items() if not isinstance(v, dict) or v.get("required", True)] or list(schema)
            inputs = {k: f"<{k}>" for k in need}
            url = f"{base}/v1/retrievers/{ret['retriever_id']}/execute"
            steps.append({"retriever": ret["retriever_name"], "retriever_id": ret["retriever_id"], "namespace": r["namespace"],
                          "execute_url": url, "inputs": inputs, "inputs_proven": False,
                          "curl": f"curl -X POST {url} -H 'X-Namespace: {n.id}' -H 'Content-Type: application/json' "
                                  f"-d '{json.dumps({'inputs': inputs})}'", "studio_url": f"{base}/ui/"})
        return {"next_steps": steps, "readiness": [], "rollback_orphans": []}

    async def _manifest_form(request: Request) -> tuple[str, dict]:
        """manifest_file (multipart, as Mixpeek takes it) or the YAML as the body; parameters a JSON object."""
        params: dict = {}
        if request.headers.get("content-type", "").startswith("multipart/"):
            form = await request.form()
            f = form.get("manifest_file")
            if f is None:
                raise ApiError(422, "send the manifest as the multipart field manifest_file")
            text = (await f.read()).decode() if hasattr(f, "read") else str(f)
            if form.get("parameters"):
                try:
                    params = json.loads(form["parameters"])
                except ValueError:
                    raise ApiError(422, "parameters must be a JSON object") from None
        else:
            text = (await request.body()).decode()
        params.update({k[len("param."):]: v for k, v in request.query_params.items() if k.startswith("param.")})
        return text, params

    @app.post("/v1/manifest/validate")
    async def manifest_validate(request: Request):
        from .manifest_check import validate

        return validate(svc, *(await _manifest_form(request)))

    @app.post("/v1/manifest/generate")
    def manifest_generate(body: dict | None = Body(None), description: str | None = None,
                          manifest_name: str = "generated-manifest"):
        """Cloud's generate: a model writes the manifest, validated and repaired up to twice (manifest_check.py)."""
        from . import llm
        from .manifest_check import generate

        b = body or {}
        try:
            return generate(svc, b.get("description") or description, b.get("manifest_name") or manifest_name,
                            inventory=b.get("inventory"))
        except llm.LLMUnavailable as e:
            raise ApiError(503, f"manifest generate needs a model: {e}") from None
        except ValueError as e:
            raise ApiError(422, str(e)) from None

    @app.post("/v1/manifest/lint")
    async def manifest_lint(request: Request, skip_rules: list[str] = Query(default=[])):
        """Cloud's lint rules, with its codes and messages (manifest_lint.py); skip_rules repeats, as on Cloud."""
        from .manifest_lint import lint

        text, params = await _manifest_form(request)
        return lint(text, params, [x for x in skip_rules if x] or None)

    @app.post("/v1/manifest/diff")
    async def manifest_diff(request: Request, against_revision: int | None = Query(None, ge=1)):
        from .manifest_check import diff

        try:
            return diff(svc, *(await _manifest_form(request)), against_revision=against_revision)
        except (ValueError, yaml.YAMLError) as e:
            raise ApiError(422, f"manifest: {e}") from None

    @app.post("/v1/manifest/export")
    def manifest_export_post(body: dict | list | None = Body(None), manifest_name: str = "exported-manifest",
                             detail: str = "config", x_namespace: str = NS):
        """Cloud's POST export: {namespace_ids, manifest_name, detail} or a bare list of namespace ids, else the
        X-Namespace header; answers {manifest, format, manifest_name, warnings}."""
        if isinstance(body, dict):
            ids, manifest_name, detail = body.get("namespace_ids"), body.get("manifest_name") or manifest_name, \
                body.get("detail") or detail
        else:
            ids = body
        ids = ids or ([x_namespace] if x_namespace else [])
        if len(ids) != 1:
            raise ApiError(422, "minipeek exports one namespace per call: name it in namespace_ids or X-Namespace")
        if detail == "stats":
            raise ApiError(422, "detail stats (the read-only status section) isn't exported by minipeek; use config")
        text = svc.export_manifest(svc.ns(ids[0]), manifest_name=manifest_name)
        warns = [ln[len("# warning:"):].strip() for ln in text.splitlines() if ln.startswith("# warning:")]
        return {"manifest": text, "format": "yaml", "manifest_name": manifest_name, "warnings": warns}

    @app.get("/v1/manifest/export", response_class=PlainTextResponse)
    def manifest_export(x_namespace: str = NS, namespace_id: str | None = None, seed: bool = True):
        """A namespace as a manifest: `namespace_id` (Mixpeek's query parameter) or the X-Namespace header."""
        return svc.export_manifest(svc.ns(namespace_id or x_namespace), seed=seed)

    from .ui import mount

    mount(app, svc)
    return app



class _RecordRequests:
    """Appends each /v1 request's method, path and JSON body to a JSONL file (contract/requests.jsonl, through
    scripts/refresh_contract.py). Mixpeek's CI validates every recorded body with Mixpeek's own request models."""

    def __init__(self, app, path: str):
        self.app, self.path = app, path

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            return await self.app(scope, receive, send)
        chunks, more = [], True
        while more:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            more = msg.get("more_body", False)
        raw = b"".join(chunks)
        try:
            body = json.loads(raw) if raw.strip() else None
        except ValueError:
            body = None
        sent, status = False, {}

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        async def send_(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
            await send(msg)

        await self.app(scope, replay, send_)
        if body is not None:  # with minipeek's answer: Mixpeek should accept what was accepted and refuse what was refused
            with open(self.path, "a") as f:
                f.write(json.dumps({"method": scope["method"], "path": scope["path"], "body": body,
                                    "status": status.get("code")}, sort_keys=True) + "\n")


class _RecordCalls:
    """Appends every /v1 call to a JSONL file: method, path, query string, X-Namespace, the JSON body, the status and
    the JSON answer, so scripts/replay.py can send the same calls to another host (Mixpeek Cloud) and compare the
    answers. Authorization is never written."""

    def __init__(self, app, path: str):
        self.app, self.path = app, path

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            return await self.app(scope, receive, send)
        chunks, more = [], True
        while more:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            more = msg.get("more_body", False)
        raw = b"".join(chunks)
        sent, status, out = False, {}, []

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        async def send_(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
                status["type"] = dict(msg.get("headers") or []).get(b"content-type", b"").decode()
            elif msg["type"] == "http.response.body":
                out.append(msg.get("body", b""))
            await send(msg)

        await self.app(scope, replay, send_)

        def js(b: bytes):
            try:
                return json.loads(b) if b.strip() else None
            except ValueError:
                return None
        headers = dict(scope.get("headers") or [])
        ctype = headers.get(b"content-type", b"").decode()
        rec = {"method": scope["method"], "path": scope["path"], "query": scope.get("query_string", b"").decode(),
               "namespace": headers.get(b"x-namespace", b"").decode() or None,
               "body": js(raw) if "json" in ctype or not ctype else None,
               "body_type": None if "json" in ctype or not raw else ctype.split(";")[0],
               "form": _text_form(ctype, raw) if ctype.startswith("multipart/") else None,
               "status": status.get("code"),
               "response": js(b"".join(out)) if "json" in status.get("type", "") else None}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def _text_form(ctype: str, raw: bytes) -> dict | None:
    """A multipart body's fields, kept when every part is text (a manifest and its parameters), so a replay can send
    the same form; None when any part is binary, since file bytes are not recorded."""
    from email.parser import BytesParser
    from email.policy import HTTP

    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + raw)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        try:
            text = part.get_payload(decode=True).decode("utf-8")
        except (UnicodeDecodeError, AttributeError):
            return None
        out[name] = {"text": text, "filename": part.get_filename(), "content_type": part.get_content_type()}
    return out or None


def retriever_view(rec: dict) -> dict:
    """A retriever as Mixpeek answers it (RetrieverModel): each stage's stage_id and parameters under `config`, beside
    its stage_name and stage_type; collection_identifiers as created; budget_limits and tags. Storage keeps
    minipeek's own form, which execution reads."""
    out = dict(rec)
    stages = []
    for st in rec.get("stages") or []:
        st = dict(st)
        sid = st.pop("stage_id", None)
        stages.append({**st, "config": {"stage_id": sid, "parameters": st.get("parameters") or {}}})
    out["stages"] = stages
    out.setdefault("collection_identifiers", list(rec.get("collection_ids") or []))
    out.setdefault("budget_limits", {"max_credits": None, "max_time_ms": None})
    out.setdefault("tags", [])
    return out


def _ns_defaults() -> dict:
    p = Path(__file__).parent / "contract" / "namespace_defaults.json"
    return json.loads(p.read_text()) if p.exists() else {}
