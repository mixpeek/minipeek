"""A local MCP server over stdio, so an agent can build and test a namespace: `minipeek mcp`.

    claude mcp add minipeek -- minipeek mcp
    # or in any MCP client config: {"command": "minipeek", "args": ["mcp"], "env": {"MINIPEEK_HOME": "..."}}

JSON-RPC 2.0, one message per line, standard library only. The tools call the same service as the HTTP API.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable

from . import __version__, plugins
from .service import ApiError, Service
from .store import Store

PROTOCOL = "2024-11-05"


def _tools(svc: Service) -> dict[str, tuple[str, dict, Callable[[dict], Any]]]:
    def ns(a):
        return svc.ns(a["namespace"])

    def describe(a):
        n = ns(a)
        return {"namespace": n.record,
                "buckets": [{"name": b["bucket_name"], "objects": len(n.rows("buckets", b["bucket_id"])), "schema": b.get("bucket_schema")} for b in n.list("buckets")],
                "collections": [{"name": c["collection_name"], "documents": len(n.rows("collections", c["collection_id"])),
                                 "feature_extractor": c.get("feature_extractor"), "feature_uris": [v["feature_uri"] for v in c.get("vector_indexes") or []]}
                                for c in n.list("collections")],
                "retrievers": [{"name": r["retriever_name"], "stages": [s["stage_id"] for s in r["stages"]], "input_schema": r.get("input_schema")} for r in n.list("retrievers")],
                "taxonomies": [t["taxonomy_name"] for t in n.list("taxonomies")], "clusters": [c["cluster_name"] for c in n.list("clusters")]}

    def sql(a):
        from .sql import query

        r = query(ns(a), a["query"])
        return {"columns": r.columns, "rows": [list(x) for x in r.fetchmany(int(a.get("limit") or 200))]}

    S = {"type": "string"}
    return {
        "list_namespaces": ("List the local namespaces.", {"type": "object", "properties": {}},
                            lambda a: [n.record for n in svc.store.namespaces()]),
        "describe_namespace": ("Buckets, collections (with document counts and feature URIs), retrievers, taxonomies and clusters of one namespace.",
                               {"type": "object", "properties": {"namespace": S}, "required": ["namespace"]}, describe),
        "apply_manifest": ("Apply a Mixpeek namespace manifest (YAML text). Seeds are extracted at once.",
                           {"type": "object", "properties": {"manifest": S, "mode": {"type": "string", "enum": ["upsert", "create_missing", "create"]},
                                                             "dry_run": {"type": "boolean"}, "params": {"type": "object"}}, "required": ["manifest"]},
                           lambda a: svc.apply_manifest(a["manifest"], mode=a.get("mode", "upsert"), dry_run=bool(a.get("dry_run")), params=a.get("params"))),
        "export_manifest": ("Export a namespace as a manifest Mixpeek applies unchanged.",
                            {"type": "object", "properties": {"namespace": S, "seed": {"type": "boolean"}}, "required": ["namespace"]},
                            lambda a: svc.export_manifest(ns(a), seed=a.get("seed", True))),
        "execute_retriever": ("Run a retriever with inputs; returns documents with scores, evidence and per-stage statistics.",
                              {"type": "object", "properties": {"namespace": S, "retriever": S, "inputs": {"type": "object"}, "limit": {"type": "integer"},
                                                                "filters": {"type": "object"}}, "required": ["namespace", "retriever"]},
                              lambda a: svc.execute(ns(a), a["retriever"], {"inputs": a.get("inputs") or {}, "limit": a.get("limit"), "filters": a.get("filters")})),
        "create_retriever": ("Create a retriever from a Mixpeek retriever body (retriever_name, collection_identifiers, stages, input_schema).",
                             {"type": "object", "properties": {"namespace": S, "retriever": {"type": "object"}}, "required": ["namespace", "retriever"]},
                             lambda a: svc.create_retriever(ns(a), a["retriever"])),
        "list_documents": ("List a collection's documents, with Mixpeek filters.",
                           {"type": "object", "properties": {"namespace": S, "collection": S, "filters": {"type": "object"}, "limit": {"type": "integer"},
                                                             "offset": {"type": "integer"}}, "required": ["namespace", "collection"]},
                           lambda a: svc.list_documents(ns(a), a["collection"], {"filters": a.get("filters"), "limit": a.get("limit", 20), "offset": a.get("offset", 0)})),
        "run_cluster": ("Run a cluster and return its groups.", {"type": "object", "properties": {"namespace": S, "cluster": S}, "required": ["namespace", "cluster"]},
                        lambda a: svc.execute_cluster(ns(a), a["cluster"])),
        "evaluate_retriever": ("Score a retriever against labels (a Mixpeek evaluation dataset: queries with query_input, relevant_documents, optional family; relevance_field). Returns precision, recall, F1, F2 and NDCG@10 overall and per family.",
                               {"type": "object", "properties": {"namespace": S, "retriever": S, "dataset": {"type": "object"}, "k": {"type": "integer"},
                                                                 "split": {"type": "string", "enum": ["all", "tuning", "heldout"]}}, "required": ["namespace", "retriever", "dataset"]},
                               lambda a: _eval(svc, a)),
        "tune_retriever": ("Search variants of a retriever (each layer's vectors, fused layers, k and score cutoffs, one per root, a hop to the parent) by F2 minus half its standard error on the tuning queries, then confirm on the held-out third. Saves the winner as save_as only if it beats the baseline on held-out with no family worse.",
                           {"type": "object", "properties": {"namespace": S, "retriever": S, "dataset": {"type": "object"}, "k": {"type": "integer"},
                                                             "rounds": {"type": "integer"}, "save_as": S}, "required": ["namespace", "retriever", "dataset"]},
                           lambda a: _tune(svc, a)),
        "sql": ("Run SQL over the namespace's documents, read from its .mvs files (each collection is a table). Needs duckdb.",
                {"type": "object", "properties": {"namespace": S, "query": S, "limit": {"type": "integer"}}, "required": ["namespace", "query"]}, sql),
    }


def _eval(svc, a):
    from .evaluate import evaluate

    r = evaluate(svc, svc.ns(a["namespace"]), a["retriever"], a["dataset"], int(a.get("k") or 10), a.get("split") or "all")
    return {"overall": r["overall"], "families": r["families"], "worst_queries": sorted(r["queries"], key=lambda q: q["f2"])[:5]}


def _tune(svc, a):
    from .evaluate import tune

    ns = svc.ns(a["namespace"])
    r = tune(svc, ns, a["retriever"], a["dataset"], int(a.get("k") or 10), int(a.get("rounds") or 2), log=lambda *_: None)
    if a.get("save_as") and r["accepted"]:
        svc.create_retriever(ns, {**r["body"], "retriever_name": a["save_as"], "description": f"{a['retriever']}, tuned ({r['picked']})"})
        r["saved_as"] = a["save_as"]
    r["tried"] = sorted((x for x in r["tried"] if "f2" in x), key=lambda x: -x["f2"])[:12]
    return r


def serve(store: Store | None = None, stdin=None, stdout=None) -> None:
    plugins.load()
    svc = Service(store)
    tools = _tools(svc)
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout

    def send(msg):
        stdout.write(json.dumps(msg, default=str) + "\n")
        stdout.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:  # a notification
            continue
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": params.get("protocolVersion", PROTOCOL),
                                                          "capabilities": {"tools": {}},
                                                          "serverInfo": {"name": "minipeek", "version": __version__}}})
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": n, "description": d, "inputSchema": s}
                                                                    for n, (d, s, _f) in tools.items()]}})
        elif method == "tools/call":
            name = params.get("name")
            if name not in tools:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}})
                continue
            try:
                out = tools[name][2](params.get("arguments") or {})
                text = out if isinstance(out, str) else json.dumps(out, default=str, indent=1)
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": False}})
            except ApiError as e:
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{e.status}: {e.message}"}], "isError": True}})
            except Exception as e:  # the agent sees the cause; the server keeps running
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"}],
                                                              "isError": True}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method {method} not found"}})
