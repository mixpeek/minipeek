"""The UI's own routes: the page, the graph a manifest draws, the example, and media for result cards."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import yaml
from fastapi import HTTPException, Body, FastAPI, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import media, trials
from .service import ApiError, Service

UI = Path(__file__).parent / "ui"
EXAMPLE = Path(__file__).parent / "examples" / "ads.manifest.yaml"
EDGE = {"extractor": "#22c55e", "search": "#ef4444", "reads": "#64748b", "enriches": "#f59e0b", "source": "#22c55e"}


def graph(text: str) -> dict:
    """Nodes in columns (buckets, then each collection layer, then retrievers) and the edges between them."""
    try:
        m = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        return {"error": f"YAML: {e}".splitlines()[0], "nodes": [], "edges": [], "counts": {}}
    if not isinstance(m, dict):
        return {"error": "a manifest is a YAML mapping", "nodes": [], "edges": [], "counts": {}}
    nodes, edges = [], []
    cols = {c.get("name"): c for c in m.get("collections") or [] if isinstance(c, dict)}
    depth: dict[str, int] = {}

    def d(name, seen=()):
        if name in depth:
            return depth[name]
        src = (cols.get(name) or {}).get("source") or {}
        if src.get("type") == "collection" and src.get("collection") in cols and name not in seen:
            depth[name] = d(src["collection"], seen + (name,)) + 1
        else:
            depth[name] = 1
        return depth[name]

    spec = lambda x: yaml.safe_dump(x, sort_keys=False, width=100)  # noqa: E731
    for b in m.get("buckets") or []:
        props = list(((b.get("schema") or {}).get("properties") or {}).keys())
        nodes.append({"id": "b:" + b["name"], "type": "bucket", "label": b["name"], "col": 0,
                      "sub": ", ".join(props[:3]) + ("…" if len(props) > 3 else ""), "spec": spec(b)})
    for t in m.get("taxonomies") or []:
        nodes.append({"id": "t:" + t["name"], "type": "taxonomy", "label": t["name"], "col": 0,
                      "sub": f"taxonomy · {len(t.get('labels') or t.get('nodes') or [])} labels", "spec": spec(t)})
    for name, c in cols.items():
        fe = c.get("feature_extractor") or {}
        p = fe.get("parameters") or {}
        sub = fe.get("feature_extractor_name", "passthrough")
        if p.get("split_method"):
            sub += f" · {p['split_method']}" + (f" {p['time_split_interval']}s" if p.get("time_split_interval") else "")
        nodes.append({"id": "c:" + name, "type": "collection", "label": name, "col": d(name), "sub": sub, "spec": spec(c)})
        src = c.get("source") or {}
        if src.get("type", "bucket") == "bucket" and src.get("bucket"):
            edges.append({"from": "b:" + src["bucket"], "to": "c:" + name, "color": EDGE["extractor"], "label": fe.get("feature_extractor_name", "")})
        elif src.get("collection"):
            edges.append({"from": "c:" + src["collection"], "to": "c:" + name, "color": EDGE["extractor"], "label": fe.get("feature_extractor_name", "")})
        for a in c.get("taxonomy_applications") or []:
            edges.append({"from": "t:" + str(a.get("taxonomy")), "to": "c:" + name, "color": EDGE["enriches"], "dash": "5 3", "label": "enriches"})
    last = max([n["col"] for n in nodes] + [0]) + 1
    for r in m.get("retrievers") or []:
        stages = [s.get("stage_id") for s in r.get("stages") or []]
        nodes.append({"id": "r:" + r["name"], "type": "retriever", "label": r["name"], "col": last,
                      "sub": " → ".join(stages[:3]) + (" …" if len(stages) > 3 else ""), "spec": spec(r)})
        for c in r.get("collections") or []:
            edges.append({"from": "c:" + c, "to": "r:" + r["name"], "color": EDGE["search"], "label": "search"})
        for s in r.get("stages") or []:
            tgt = (s.get("parameters") or {}).get("target_collection_id")
            if tgt in cols:
                edges.append({"from": "c:" + tgt, "to": "r:" + r["name"], "color": EDGE["reads"], "dash": "2 3", "label": "reads"})
    for cl in m.get("clusters") or []:
        nodes.append({"id": "k:" + cl["name"], "type": "cluster", "label": cl["name"], "col": last,
                      "sub": "cluster · " + ((cl.get("algorithm") or {}).get("name") or "kmeans"), "spec": spec(cl)})
        for c in cl.get("source_collections") or []:
            edges.append({"from": "c:" + c, "to": "k:" + cl["name"], "color": EDGE["enriches"], "dash": "5 3", "label": "groups"})
    counts = {k: len(m.get(k) or []) for k in ("buckets", "collections", "retrievers", "taxonomies", "clusters")}
    counts["seed objects"] = sum(len(s.get("objects") or []) for s in m.get("seed") or [])
    return {"nodes": nodes, "edges": edges, "counts": counts}


#: a walkthrough step's view -> the keys that name a resource, and the kind each one names
WALK_VIEWS = {"browse": {"collection": "collections"}, "run": {"retriever": "retrievers", "also_run": "retrievers"},
              "taxonomy": {"taxonomy": "taxonomies"}, "graph": {}}
WALK_KIND = {"collections": "collection", "retrievers": "retriever", "taxonomies": "taxonomy"}


def walkthrough(svc: Service, path: str | None) -> dict:
    """The walkthrough file (YAML or JSON) at `path`, each step checked against its namespace:
    {"namespace": ..., "title": ..., "steps": [{"title", "says", "view": browse | run | taxonomy | graph, ...}]}.
    A step that names a collection, retriever or taxonomy the namespace lacks carries the reason in its `errors`."""
    if not path:
        return {"steps": []}
    try:
        w = yaml.safe_load(Path(path).expanduser().read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        return {"steps": [], "error": f"could not read the walkthrough at {path}: {e}".splitlines()[0]}
    if not isinstance(w, dict) or not isinstance(w.get("steps") or [], list):
        return {"steps": [], "error": f"the walkthrough at {path} is not a mapping with a list of steps"}
    name = str(w.get("namespace") or "")
    ns = svc.store.find_namespace(name) if name else None
    out = {**w, "steps": []}
    if ns is None:
        out["error"] = f"no namespace {name!r}: apply its manifest first" if name else "the walkthrough names no namespace"
    for s in w.get("steps") or []:
        s = dict(s) if isinstance(s, dict) else {"title": str(s)}
        view, errors = s.get("view"), []
        if view not in WALK_VIEWS:
            errors.append(f"view {view!r} is not one of {', '.join(WALK_VIEWS)}")
        for key, kind in WALK_VIEWS.get(view, {}).items():
            if not s.get(key):
                if key != "also_run":
                    errors.append(f"a {view} step needs `{key}`")
            elif ns is not None and ns.find(kind, str(s[key])) is None:
                errors.append(f"no {WALK_KIND[kind]} named {s[key]!r} in {name}")
        out["steps"].append({**s, "errors": errors})
    return out


def mount(app: FastAPI, svc: Service) -> None:
    app.mount("/ui/static", StaticFiles(directory=UI), name="ui-static")

    @app.get("/", include_in_schema=False)
    def root(request: Request):
        q = request.url.query  # keep ?manifest=... on the way to the page
        if os.environ.get("MINIPEEK_ANNOTATE_TASK") and not q:  # started to label: open on the annotate page
            return RedirectResponse("/ui/annotate")
        if os.environ.get("MINIPEEK_JUDGE_TASKS") and not q:  # started to judge: open on the judge page
            return RedirectResponse("/ui/judge")
        return RedirectResponse("/ui/" + ("?" + q if q else ""))

    @app.get("/ui/manifest", include_in_schema=False)
    def ui_manifest(url: str = Query(...)):
        """The manifest behind /ui/?manifest=<url or path>: a template link (as Studio's apply page takes) or a file on
        this machine. The page then applies it with POST /v1/manifest/apply, the same call the Designer makes."""
        if url.startswith(("https://", "http://")):
            req = urllib.request.Request(url, headers={"User-Agent": "minipeek"})
            try:
                data = urllib.request.urlopen(req, timeout=20).read(2_000_001)
            except OSError as e:
                raise HTTPException(502, f"could not fetch {url}: {e}") from None
        else:
            p = Path(url.removeprefix("file://")).expanduser()
            if not p.is_file():
                raise HTTPException(404, f"no manifest at {url}")
            data = p.read_bytes()[:2_000_001]
        if len(data) > 2_000_000:
            raise HTTPException(413, "manifest is over 2 MB")
        return PlainTextResponse(data.decode("utf-8", "replace"))

    @app.get("/ui/", include_in_schema=False)
    def page():
        return FileResponse(UI / "index.html")

    @app.get("/ui/experiments", include_in_schema=False)
    def experiments():
        d = svc.store.root / "experiments"
        out = []
        for f in sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if d.is_dir() else []:
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue
            if r.get("kind") == "extractor":
                out.append({k: r.get(k) for k in ("id", "goal", "kind", "status", "created_at", "metric", "k")} |
                           {"variants": len(r["candidates"]), "score": (r.get("winner_score") or {}).get(r["metric"])})
                continue
            best = max((v["score"]["f2"] for v in r.get("variants", []) if "score" in v), default=None)
            out.append({"id": r["id"], "goal": r.get("goal"), "status": r.get("status"), "winner": r.get("winner"),
                        "f2": best, "samples": r.get("samples"), "created_at": r.get("created_at"), "variants": len(r.get("variants", []))})
        return {"results": out}

    @app.get("/ui/experiments/{eid}", include_in_schema=False)
    def experiment(eid: str):
        f = svc.store.root / "experiments" / f"{eid}.json"
        if "/" in eid or ".." in eid or not f.exists():
            raise HTTPException(404, f"no experiment {eid}")
        return json.loads(f.read_text())

    @app.get("/ui/trials", include_in_schema=False)
    def trials_list():
        return {"results": trials.listing(svc.store.root)}

    @app.get("/ui/trials/board", include_in_schema=False)
    def trials_board(dataset: str = Query(...), by: str | None = None):
        try:
            return trials.board(svc.store.root, dataset, by)
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/ui/trials/objects", include_in_schema=False)
    def trials_objects(dataset: str = Query(...), n: int = Query(...), by: str = Query(...)):
        try:
            return {"results": trials.objects(svc.store.root, dataset, n, by)}
        except ValueError as e:
            raise HTTPException(404, str(e)) from None

    @app.get("/ui/judge", include_in_schema=False)
    def judge_page():
        """A page for a person to judge query/candidate pairs; each verdict is a POST /v1/annotations (Mixpeek's call)."""
        return FileResponse(UI / "judge.html")

    @app.get("/ui/judge/tasks", include_in_schema=False)
    def judge_tasks():
        """The tasks the judge page shows, from the JSON file named by MINIPEEK_JUDGE_TASKS:
        {"namespace": ..., "instructions": ..., "tasks": [{"id", "title", "text", "candidates": [{"id", "title", "text", "notes"}]}]}"""
        path = os.environ.get("MINIPEEK_JUDGE_TASKS")
        if not path or not Path(path).is_file():
            raise HTTPException(404, "no judge tasks: start minipeek with MINIPEEK_JUDGE_TASKS=<tasks.json>")
        return json.loads(Path(path).read_text())

    @app.get("/ui/annotate", include_in_schema=False)
    def annotate_page():
        """A page for a person to label media (spans, values, text); each object's labels are one annotation, saved with
        POST /v1/annotations and edited with PATCH, Mixpeek's calls (minipeek/annotate.py)."""
        return FileResponse(UI / "annotate.html")

    def _annotate_task(request: Request) -> dict:
        from . import annotate

        q = request.query_params
        if q.get("ns"):  # a namespace's bucket or collection, the label set in the query
            if not (q.get("bucket") or q.get("collection")):
                raise HTTPException(422, "name a bucket or a collection beside ns")
            values = dict(v.split(":", 1) if ":" in v else (v, "text") for v in (q.get("values") or "").split(",") if v)
            return {"dataset": q.get("dataset") or q.get("bucket") or q.get("collection"), "version": 1,
                    "by": q.get("by") or "owner", "namespace": q["ns"], "labels": [x for x in (q.get("labels") or "").split(",") if x],
                    "values": values, "transcribe": q.get("transcribe") == "1", "objects": [],
                    "source": {"namespace": q["ns"], "bucket": q.get("bucket"), "collection": q.get("collection")}}
        path = os.environ.get("MINIPEEK_ANNOTATE_TASK")
        if not path:
            raise HTTPException(404, "no annotate task: run `minipeek annotate TASK.yaml`, or open "
                                     "/ui/annotate?ns=NS&bucket=B (or &collection=C)&labels=a,b")
        try:
            return annotate.load_task(path)
        except annotate.AnnotateError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/ui/annotate/task", include_in_schema=False)
    def annotate_task(request: Request):
        """The label set and the objects to label, from the task file named by MINIPEEK_ANNOTATE_TASK, or from
        ?ns=&bucket= / ?ns=&collection= with labels=a,b&values=name:number,name:text in the query."""
        from . import annotate

        return annotate.page_task(svc, _annotate_task(request))

    @app.get("/ui/annotate/media", include_in_schema=False)
    def annotate_media(request: Request, id: str = Query(...)):
        """A media file the task names; nothing else on disk is served."""
        o = next((o for o in _annotate_task(request)["objects"] if o["id"] == id), None)
        if o is None:
            raise HTTPException(404, f"the task names no object {id}")
        if o["path"].startswith(("http://", "https://")):
            return RedirectResponse(o["path"])
        if not Path(o["path"]).is_file():
            raise HTTPException(404, f"no file for object {id}")
        return FileResponse(o["path"])

    @app.get("/ui/walkthrough/steps", include_in_schema=False)
    def walkthrough_steps():
        """The steps the Walkthrough view shows, from the file named by MINIPEEK_WALKTHROUGH; no file, no steps."""
        return walkthrough(svc, os.environ.get("MINIPEEK_WALKTHROUGH"))

    @app.get("/ui/app.js", include_in_schema=False)
    def js():
        return FileResponse(UI / "app.js", media_type="text/javascript")

    @app.get("/ui/style.css", include_in_schema=False)
    def css():
        return FileResponse(UI / "style.css", media_type="text/css")

    @app.post("/ui/graph", include_in_schema=False)
    def ui_graph(body: dict = Body(...)):
        return graph(body.get("yaml") or "")

    @app.get("/ui/example", response_class=PlainTextResponse, include_in_schema=False)
    def example():
        return EXAMPLE.read_text()

    @app.get("/ui/events", include_in_schema=False)
    async def ui_events(request: Request, ns: str | None = None, since: int = 0):
        """Server-sent events: every line of the store's event log from `since` (a byte offset; 0 = the last 200
        events), then each new one as it is written by any process."""
        import asyncio

        from . import events

        async def gen():
            evs, off = events.tail(0)
            if since:
                evs, off = events.tail(since)
            else:
                evs = evs[-200:]
            while True:
                for e in evs:
                    if ns and e.get("namespace") not in (ns, None):
                        continue
                    yield f"id: {off}\ndata: {json.dumps(e, default=str)}\n\n"
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.5)
                evs, off = events.tail(off)
                if not evs:
                    yield ": keepalive\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/ui/media", include_in_schema=False)
    def ui_media(ns: str = Query(...), ref: str = Query(...)):
        """A blob or clip a document or object of this namespace names; nothing else on disk is served."""
        n = svc.ns(ns)
        known = set()
        for b in n.list("buckets"):
            for o in n.rows("buckets", b["bucket_id"]):
                known.update(str(bl.get("data")) for bl in o.get("blobs") or [])
        for c in n.list("collections"):
            for d in n.rows("collections", c["collection_id"]):
                known.update(str(d.get(k)) for k in ("video_segment_url", "source_video_url", "image_url") if d.get(k))
        if ref not in known:
            raise ApiError(404, "no document or object in this namespace names that blob")
        if ref.startswith(("http://", "https://")):
            return RedirectResponse(ref)
        return FileResponse(media.local_path(ref))


__all__ = ["graph", "mount", "walkthrough", "json"]
