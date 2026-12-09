"""The HTTP API: Mixpeek's paths, bodies and the X-Namespace header, so a Mixpeek client points here unchanged.

    minipeek serve                      # http://127.0.0.1:8088
    client = Mixpeek(api_key="local", base_url="http://127.0.0.1:8088")

Any bearer key is accepted: this is a local tool, bound to 127.0.0.1 unless you say otherwise.
"""

from __future__ import annotations

import json
import os

from fastapi import Body, FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from . import __version__, plugins, uploads
from .service import ApiError, Service
from .store import NotFound, Store


def create_app(store: Store | None = None) -> FastAPI:
    plugins.load()
    svc = Service(store)
    app = FastAPI(title="minipeek", version=__version__,
                  description="A local, single-process Mixpeek: same API, same manifests, .mvs on disk.")

    if os.environ.get("MINIPEEK_RECORD_REQUESTS"):  # scripts/refresh_contract.py: the bodies Mixpeek's CI validates
        app.add_middleware(_RecordRequests, path=os.environ["MINIPEEK_RECORD_REQUESTS"])

    @app.exception_handler(ApiError)
    async def _api_error(_req: Request, e: ApiError):
        return JSONResponse({"success": False, "status": e.status, "error": {"message": e.message, **e.detail}},
                            status_code=e.status)

    @app.exception_handler(NotFound)
    async def _nf(_req: Request, e: NotFound):
        return JSONResponse({"success": False, "status": 404, "error": {"message": str(e)}}, status_code=404)

    NS = Header(None, alias="X-Namespace")

    @app.get("/v1/health")
    @app.get("/healthz")
    def health():
        return {"status": "ok", "version": __version__, "store": str(svc.store.root)}

    # namespaces
    @app.post("/v1/namespaces")
    def create_namespace(body: dict = Body(...)):
        return svc.create_namespace(body)

    @app.get("/v1/namespaces")
    @app.post("/v1/namespaces/list")
    def list_namespaces():
        rows = [n.record for n in svc.store.namespaces()]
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

    @app.get("/v1/namespaces/{ident}")
    def get_namespace(ident: str):
        return svc.ns(ident).record

    @app.patch("/v1/namespaces/{ident}")
    def update_namespace(ident: str, body: dict = Body(default={})):
        """description, feature_extractors, payload_indexes; spend_budget is kept on the record and not enforced
        (minipeek bills nothing: docs/PARITY.md, auth and billing are no-ops)."""
        ns = svc.ns(ident)
        keep = {k: body[k] for k in ("description", "feature_extractors", "payload_indexes", "spend_budget", "metadata")
                if k in body}
        svc.store.update_namespace(ns, keep)
        return svc.ns(ident).record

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
        return svc.create_bucket(svc.ns(x_namespace), body)

    @app.get("/v1/buckets")
    @app.post("/v1/buckets/list")
    def list_buckets(x_namespace: str = NS):
        rows = svc.ns(x_namespace).list("buckets")
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.get("/v1/buckets/{b}")
    def get_bucket(b: str, x_namespace: str = NS):
        return svc._get(svc.ns(x_namespace), "buckets", b)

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
        return obj

    @app.post("/v1/buckets/{b}/objects/batch")
    def create_objects(b: str, body: dict = Body(...), auto_process: bool = Query(False), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        objs = svc.create_objects(ns, b, body.get("objects") or [])
        if auto_process and objs:
            svc.create_batch(ns, b, {"object_ids": [o["object_id"] for o in objs], "auto_submit": True})
        return {"objects": objs, "succeeded": len(objs)}

    @app.post("/v1/buckets/{b}/objects/list")
    def list_objects(b: str, body: dict | None = Body(None), x_namespace: str = NS):
        return svc.list_objects(svc.ns(x_namespace), b, body)

    @app.get("/v1/buckets/{b}/objects/{o}")
    def get_object(b: str, o: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        row = next((r for r in ns.rows("buckets", svc._get(ns, "buckets", b)["bucket_id"]) if r["object_id"] == o), None)
        if row is None:
            raise ApiError(404, f"object '{o}' not found")
        return row

    # batches
    @app.post("/v1/buckets/{b}/batches")
    def create_batch(b: str, body: dict = Body(default={}), auto_submit: bool = Query(False), x_namespace: str = NS):
        return svc.create_batch(svc.ns(x_namespace), b, {**body, "auto_submit": body.get("auto_submit") or auto_submit})

    @app.post("/v1/buckets/{b}/batches/{bid}/estimate-cost")
    def estimate(b: str, bid: str, x_namespace: str = NS):
        return svc.estimate_batch(svc.ns(x_namespace), b, bid)

    @app.post("/v1/buckets/{b}/batches/{bid}/submit")
    def submit(b: str, bid: str, x_namespace: str = NS):
        bt = svc.submit_batch(svc.ns(x_namespace), b, bid)
        return {"task_id": bid, "status": bt["status"], "additional_data": {"batch_id": bid}, "batch": bt}

    # tasks: a batch runs in the submit call here, so its task is the batch, already finished (Mixpeek's TaskResponse)
    def _task(task_id: str) -> dict:
        for n in svc.store.namespaces():
            bt = n.batches.get(task_id)
            if bt is not None:
                st = str(bt.get("status") or "PENDING")
                return {"task_id": task_id, "task_type": "api_buckets_batches_process", "status": st,
                        "inputs": {"batch_id": task_id, "bucket_id": bt.get("bucket_id"), "namespace_id": n.id},
                        "outputs": {"documents_written": bt.get("documents_written") or {}},
                        "additional_data": {"batch_id": task_id, "namespace_id": n.id},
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
        rows = [_task(bid) for n in svc.store.namespaces() for bid in n.batches]
        if body.get("status"):
            rows = [r for r in rows if r["status"].lower() == str(body["status"]).lower()]
        off, lim = int(body.get("offset") or 0), int(body.get("limit") or 100)
        return {"results": rows[off: off + lim], "pagination": {"total": len(rows), "offset": off, "limit": lim}}

    @app.get("/v1/buckets/{b}/batches/{bid}")
    def get_batch(b: str, bid: str, x_namespace: str = NS):
        return svc._batch(svc.ns(x_namespace), bid)

    # uploads: Mixpeek's create, PUT, confirm, with this server's own URL in place of a presigned S3 one (uploads.py)
    @app.post("/v1/buckets/{b}/uploads")
    def create_upload(b: str, request: Request, body: dict = Body(...), x_namespace: str = NS):
        return uploads.create(svc, svc.ns(x_namespace), b, body, str(request.base_url))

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
        rows = list(svc.ns(x_namespace).batches.values())
        return {"results": rows, "pagination": {"total": len(rows)}}

    # collections and documents
    @app.post("/v1/collections")
    def create_collection(body: dict = Body(...), x_namespace: str = NS):
        return svc.create_collection(svc.ns(x_namespace), body)

    @app.get("/v1/collections")
    @app.post("/v1/collections/list")
    def list_collections(x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        rows = [svc.collection_view(ns, c) for c in ns.list("collections")]
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.get("/v1/collections/{c}")
    def get_collection(c: str, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        return svc.collection_view(ns, svc._get(ns, "collections", c))

    @app.delete("/v1/collections/{c}")
    def delete_collection(c: str, x_namespace: str = NS):
        return {"deleted": svc.ns(x_namespace).delete("collections", c)["collection_id"]}

    @app.post("/v1/collections/{c}/documents/list")
    def list_documents(c: str, body: dict | None = Body(None), x_namespace: str = NS):
        return svc.list_documents(svc.ns(x_namespace), c, body)

    @app.get("/v1/collections/{c}/documents/count")
    def count_documents(c: str, x_namespace: str = NS):
        return {"count": svc.list_documents(svc.ns(x_namespace), c, {"limit": 0})["total_documents"]}

    @app.get("/v1/collections/{c}/documents/{d}")
    def get_document(c: str, d: str, return_vectors: bool = False, x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        hit = next((x for x in ns.rows("collections", svc._get(ns, "collections", c)["collection_id"]) if x["document_id"] == d), None)
        if hit is None:
            raise ApiError(404, f"document '{d}' not found")
        from .service import public

        return public(hit, return_vectors)

    @app.post("/v1/collections/{c}/documents")
    def create_document(c: str, body: dict = Body(...), x_namespace: str = NS):
        return svc.upsert_documents(svc.ns(x_namespace), c, [body])

    # retrievers
    @app.post("/v1/retrievers")
    def create_retriever(body: dict = Body(...), x_namespace: str = NS):
        r = svc.create_retriever(svc.ns(x_namespace), body)
        return {"retriever": r, **r}

    @app.get("/v1/retrievers")
    @app.post("/v1/retrievers/list")
    def list_retrievers(x_namespace: str = NS):
        rows = svc.ns(x_namespace).list("retrievers")
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.get("/v1/retrievers/stages")
    def stages():
        from .stages import STAGES

        return {"results": [{"stage_id": s} for s in sorted(STAGES)]}

    @app.get("/v1/retrievers/{r}")
    def get_retriever(r: str, x_namespace: str = NS):
        return svc._get(svc.ns(x_namespace), "retrievers", r)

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

    @app.post("/v1/annotations")
    def create_annotation(body: dict = Body(...), x_namespace: str = NS):
        from . import signal_store as ss

        try:
            [row] = ss.create_annotations(svc.ns(x_namespace), [body])
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        return row

    @app.post("/v1/annotations/bulk")
    def create_annotations(body: dict = Body(...), x_namespace: str = NS):
        from . import signal_store as ss

        try:
            rows = ss.create_annotations(svc.ns(x_namespace), body.get("annotations") or [])
        except ss.SignalError as e:
            raise ApiError(422, str(e)) from None
        return {"annotations": rows, "count": len(rows)}

    @app.post("/v1/annotations/list")
    def list_annotations(body: dict = Body(default={}), x_namespace: str = NS):
        from . import signal_store as ss

        return ss.listing(svc.ns(x_namespace), ss.ANNOTATIONS, body)

    @app.post("/v1/retrievers/execute")
    def execute_adhoc(body: dict = Body(...), x_namespace: str = NS):
        return svc.execute_adhoc(svc.ns(x_namespace), body)

    @app.get("/v1/events")
    def list_events(event_type: str | None = Query(None), limit: int = Query(100), cursor: str | None = Query(None),
                    x_namespace: str = NS):
        from . import platform_events

        return platform_events.listing(svc.ns(x_namespace), event_type, limit, cursor)

    @app.post("/v1/retrievers/{r}/execute")
    def execute(r: str, body: dict = Body(default={}), x_namespace: str = NS):
        return svc.execute(svc.ns(x_namespace), r, body)

    # taxonomies
    @app.post("/v1/taxonomies")
    def create_taxonomy(body: dict = Body(...), x_namespace: str = NS):
        return svc.create_taxonomy(svc.ns(x_namespace), body)

    @app.get("/v1/taxonomies")
    @app.post("/v1/taxonomies/list")
    def list_taxonomies(x_namespace: str = NS):
        rows = [{k: v for k, v in t.items() if k != "label_vectors"} for t in svc.ns(x_namespace).list("taxonomies")]
        return {"results": rows, "pagination": {"total": len(rows)}}

    @app.post("/v1/taxonomies/{t}/execute")
    def execute_taxonomy(t: str, body: dict = Body(default={}), x_namespace: str = NS):
        ns = svc.ns(x_namespace)
        tax = svc._get(ns, "taxonomies", t)
        target = body.get("target_collection_id") or body.get("source_collection_id")
        if not target:
            raise ApiError(422, "send target_collection_id, the collection to enrich")
        return svc.apply_taxonomy(ns, tax, target)

    # clusters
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

    @app.get("/v1/clusters/{c}")
    def get_cluster(c: str, x_namespace: str = NS):
        """The cluster with its run state, as Mixpeek's GET answers: status, cluster_count (a run finishes inside the
        execute call here, so it reads completed once one has run)."""
        cl = svc._get(svc.ns(x_namespace), "clusters", c)
        run = cl.get("last_run") or {}
        groups = run.get("groups") or []
        return {**{k: v for k, v in cl.items() if k != "last_run"},
                "status": (run.get("status") or "PENDING").lower(), "cluster_count": len(groups),
                "num_clusters": len(groups), "last_execution_id": run.get("run_id"),
                "output_collection_ids": cl.get("output_collection_ids") or []}

    @app.get("/v1/clusters/{c}/groups")
    def cluster_groups(c: str, x_namespace: str = NS):
        cl = svc._get(svc.ns(x_namespace), "clusters", c)
        return {"results": (cl.get("last_run") or {}).get("groups") or []}

    # the manifest
    @app.post("/v1/manifest/apply", openapi_extra={"requestBody": {"content": {
        "multipart/form-data": {"schema": {"type": "object", "properties": {"manifest_file": {"type": "string", "format": "binary"}}}},
        "application/x-yaml": {"schema": {"type": "string"}}}}})
    async def manifest_apply(request: Request, mode: str = Query("upsert"), dry_run: bool = Query(False)):
        """Apply a namespace manifest: a multipart `manifest_file` (as Mixpeek takes it) or the YAML as the body.
        Query `param.<name>=<value>` sets a manifest parameter."""
        if request.headers.get("content-type", "").startswith("multipart/"):
            form = await request.form()
            f = form.get("manifest_file")
            if f is None:
                raise ApiError(422, "send the manifest as the multipart field manifest_file")
            text = (await f.read()).decode()
        else:
            text = (await request.body()).decode()
        params = {k[len("param."):]: v for k, v in request.query_params.items() if k.startswith("param.")}
        try:
            return svc.apply_manifest(text, mode=mode, dry_run=dry_run, params=params)
        except (ValueError, KeyError) as e:
            raise ApiError(422, f"manifest: {e}") from None

    @app.get("/v1/manifest/export", response_class=PlainTextResponse)
    def manifest_export(x_namespace: str = NS, namespace_id: str | None = None, seed: bool = True):
        """A namespace as a manifest: `namespace_id` (Mixpeek's query parameter) or the X-Namespace header."""
        return svc.export_manifest(svc.ns(namespace_id or x_namespace), seed=seed)

    _native(app, svc)
    from .ui import mount

    mount(app, svc)
    return app



def _native(app: FastAPI, svc: Service) -> None:
    """minipeek's own operations, beside Mixpeek's paths (under /minipeek, so a Mixpeek client never meets them):
    explore runs in the background and is followed by its experiment id, as the UI follows it."""
    import json
    import threading

    from fastapi import HTTPException

    runs: dict[str, dict] = {}

    @app.post("/minipeek/explore", tags=["minipeek"], summary="Find the best decomposition for a goal and sample files")
    def explore_start(body: dict = Body(..., examples=[{"goal": "find furniture by description", "samples": "./samples",
                                                         "criteria": "favor recall, top 10"}])):
        """Starts explore in the background. Body: goal, samples (a path), and optionally examples (a list, a path, or a
        .mvs export of Mixpeek signals), criteria (words or {metric, k, max_query_ms, min_gain, judge}) and name. Returns a
        run id; follow it at GET /minipeek/explore/{run_id} and see it live at /#/explore."""
        if not body.get("goal") or not body.get("samples"):
            raise HTTPException(422, "goal and samples are required")
        from .explore import explore, summary

        rid = f"run_{len(runs) + 1}_{int(__import__('time').time())}"
        runs[rid] = {"run_id": rid, "status": "running"}

        def go():
            try:
                rec = explore(svc, body["goal"], body["samples"], body.get("examples"), body.get("name"),
                              criteria=body.get("criteria"), mixpeek_api=body.get("mixpeek_api"))
                runs[rid].update(status="done", experiment_id=rec["id"], summary=summary(rec), namespace=rec["namespace"],
                                 winner=rec["winner"], winner_score=rec.get("winner_score"))
            except Exception as e:  # reported on the run, never swallowed
                runs[rid].update(status="failed", error=f"{type(e).__name__}: {e}")

        threading.Thread(target=go, daemon=True).start()
        return runs[rid]

    @app.get("/minipeek/explore/{run_id}", tags=["minipeek"], summary="An explore run: running, done (with its summary) or failed")
    def explore_get(run_id: str):
        if run_id not in runs:
            raise HTTPException(404, f"no run {run_id}")
        return runs[run_id]

    @app.get("/minipeek/experiments", tags=["minipeek"], summary="Every experiment in this store, newest first")
    def experiments():
        d = svc.store.root / "experiments"
        out = []
        for f in sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if d.is_dir() else []:
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue
            out.append({k: r.get(k) for k in ("id", "goal", "status", "winner", "winner_score", "namespace", "seconds", "criteria")})
        return {"results": out}

    @app.get("/minipeek/experiments/{experiment_id}", tags=["minipeek"], summary="One experiment's full record")
    def experiment(experiment_id: str):
        f = svc.store.root / "experiments" / f"{experiment_id}.json"
        if "/" in experiment_id or ".." in experiment_id or not f.exists():
            raise HTTPException(404, f"no experiment {experiment_id}")
        return json.loads(f.read_text())

    @app.post("/minipeek/signals/import", tags=["minipeek"], summary="Mixpeek signals and annotations as examples")
    def signals_import(body: dict = Body(..., examples=[{"source": "./export"}, {"source": "mixpeek://my-namespace",
                                                                                  "api": "https://api.mixpeek.com"}])):
        """source: a .mvs export of a Mixpeek namespace, or mixpeek://NAMESPACE with api (the key from MIXPEEK_API_KEY).
        Optional: relevance_field, min_interactions, relevant_labels, min_sources, or_reviewed, retriever_id, out (a path
        to write examples.json). Returns the examples and a report."""
        from . import signals

        kw = {k: body[k] for k in ("relevance_field", "min_interactions", "relevant_labels", "min_sources", "or_reviewed",
                                   "retriever_id", "source_field") if k in body}
        src = str(body.get("source") or "")
        if src.startswith("mixpeek://"):
            ex, rep = signals.from_api(body.get("api") or "https://api.mixpeek.com", src[len("mixpeek://"):], **kw)
        else:
            ex, rep = signals.from_mvs(src, body.get("namespace"), **kw)
        if body.get("out"):
            __import__("pathlib").Path(body["out"]).write_text(json.dumps(ex, indent=1))
        return {"examples": ex, "report": rep}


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
