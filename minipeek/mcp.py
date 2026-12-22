"""A local MCP server over stdio, so an agent can build and test a namespace: `minipeek mcp`.

    <your client's add command> minipeek -- minipeek mcp
    # or in any MCP client config: {"command": "minipeek", "args": ["mcp"], "env": {"MINIPEEK_HOME": "..."}}

JSON-RPC 2.0, one message per line, standard library only. The tools call the same service as the HTTP API.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback
from typing import Any, Callable

from . import __version__, plugins
from .service import ApiError, Service
from .store import Store

PROTOCOL = "2024-11-05"
INSTRUCTIONS = ("minipeek is a local Mixpeek and a set of research tools. You decide the approach: which models, code, "
                "decomposition and steps to use. minipeek gives you tools and makes the output conform to Mixpeek. Tools: "
                "research_papers, research_models and research_datasets search arXiv and the Hugging Face Hub; "
                "dataset_import turns rows into an answer key; measure scores predictions against a frozen key and board "
                "ranks every trial. To write an extractor, call author_init with a goal and a key, edit the record it "
                "makes (any code), call author_trial as often as you like (tuning objects only), and author_choose once "
                "when you are done (held-out, read once). apply_manifest, execute_retriever and the rest run Mixpeek's "
                "API locally. explore is one optional, built-in search strategy with fixed moves; call it only when you "
                "want that strategy. minipeek reads the paths you pass itself.")


def _push(svc: Service, a: dict) -> dict:
    from . import cloud

    kw = {k: a[k] for k in ("target", "documents", "dry_run", "email", "accept_terms", "template", "max_usd", "wait",
                            "accept_gaps", "retriever", "query") if a.get(k) is not None}
    code, r = cloud.push(svc, a["namespace"], a.get("api") or "https://api.mixpeek.com", **kw)
    return {**r, "exit_code": code}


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

    # names an agent reaches for before it has read the schema (seen: samples_path, questions_path)
    EXPLORE_ALIASES = {"samples": ("samples_path", "sample_path", "path", "folder", "data", "files", "directory"),
                       "examples": ("examples_path", "questions", "questions_path", "queries", "labels", "test_questions"),
                       "goal": ("query", "task", "description", "objective"), "criteria": ("metric", "metrics")}

    def explore_tool(a):
        from .explore import explore, summary

        a = dict(a)
        for want, names in EXPLORE_ALIASES.items():
            if a.get(want) is None:
                hit = next((n for n in names if a.get(n) is not None), None)
                if hit:
                    a[want] = a.pop(hit)
        missing = [k for k in ("goal", "samples") if not a.get(k)]
        if missing:
            raise ValueError(f"explore needs {' and '.join(missing)}: goal is what the user wants to find, in their "
                             "words; samples is the path to their files (a folder or one file)")
        rec = explore(svc, a["goal"], a["samples"], a.get("examples"), a.get("name"), criteria=a.get("criteria"),
                      mixpeek_api=a.get("mixpeek_api"))
        return summary(rec, os.environ.get("MINIPEEK_UI_URL", "http://127.0.0.1:8088"))

    def import_signals(a):
        from . import signals

        kw = {k: a[k] for k in ("relevance_field", "min_interactions", "relevant_labels", "min_sources", "or_reviewed", "retriever_id") if k in a}
        src = a["source"]
        ex, rep = (signals.from_api(a.get("api") or "https://api.mixpeek.com", src[len("mixpeek://"):], **kw)
                   if src.startswith("mixpeek://") else signals.from_mvs(src, a.get("namespace"), **kw))
        if a.get("out"):
            open(os.path.expanduser(a["out"]), "w").write(json.dumps(ex, indent=1))
        return {"report": rep, "examples": ex[:50], "examples_total": len(ex), "written_to": a.get("out")}

    def experiments(a):
        from . import experiments as exps

        if a.get("id"):
            r = exps.get(svc.store.root, a["id"])
            if r is None:
                raise KeyError(f"no experiment {a['id']}")
            return r
        return [{k: r.get(k) for k in ("id", "goal", "status", "winner", "winner_score", "namespace", "seconds")}
                for r in exps.recent(svc.store.root)[:20]]

    def research_tool(kind):
        def run(a):
            from . import research

            return research.SEARCH[kind](a["query"], int(a.get("n") or 10), a.get("task"))
        return run

    def board(a):
        from . import trials

        return trials.board(svc.store.root, a["dataset"], a.get("by")) if a.get("dataset") else trials.listing(svc.store.root)

    S = {"type": "string"}
    N = {"type": "integer", "description": "How many results (default 10)"}
    return {
        "research_papers": ("Search arXiv for papers. Returns title, id, url, summary, authors and dates.",
                            {"type": "object", "properties": {"query": S, "n": N}, "required": ["query"]},
                            research_tool("papers")),
        "research_models": ("Search the Hugging Face Hub for models, most downloaded first. Returns id, url, task, "
                            "library, downloads, likes and licence.",
                            {"type": "object", "properties": {"query": S, "n": N, "task": {
                                "type": "string", "description": "A pipeline tag, such as image-classification"}},
                             "required": ["query"]}, research_tool("models")),
        "research_datasets": ("Search the Hugging Face Hub for datasets. Returns id, url, size, task, licence, and "
                              "commercial: whether dataset_import takes it without explore_only.",
                              {"type": "object", "properties": {"query": S, "n": N, "task": {
                                  "type": "string", "description": "A task category"}}, "required": ["query"]},
                              research_tool("datasets")),
        "dataset_import": ("Turn rows (a .jsonl, .json or .csv file, a folder of them, or a Hugging Face dataset id) into "
                           "an answer key for measure, and write it with its sidecar. A licence that does not allow "
                           "commercial use is refused unless explore_only.",
                           {"type": "object", "properties": {
                               "source": S, "key": {"type": "string", "description": "The key file to write"},
                               "dataset": S, "truth": {"type": "string", "enum": ["person", "source", "model"]},
                               "id": {"type": "string", "description": "The field naming each object"},
                               "licence": S, "explore_only": {"type": "boolean"}, "split": S, "text": S, "spans": S,
                               "length": S, "media": S, "values": {"type": "object", "description": "{name: field}"},
                               "heldout_share": {"type": "number"}},
                            "required": ["source", "key", "dataset", "truth", "id"]}, _dataset_import),
        "measure": ("Score an extractor's predictions against an answer key, and against baselines, and keep it as a "
                    "trial. Returns the trial number, scores, missing and refused objects, and the verdict.",
                    {"type": "object", "properties": {
                        "key": {"type": "string", "description": "Path to the answer key (YAML or JSON)"},
                        "predicted": {"description": "Predictions: a path to JSON, or {object id: {spans, values, text}}",
                                      "anyOf": [{"type": "string"}, {"type": "object"}]},
                        "baselines": {"type": "object", "description": "{name: path or predictions}"},
                        "primary": S, "split": {"type": "string", "enum": ["all", "tuning", "heldout"]},
                        "name": {"type": "string", "description": "The candidate's name"}, "note": S,
                        "cost": {"type": "number", "description": "Measured US dollars per object"},
                        "seconds": {"type": "number", "description": "Measured seconds per object"}},
                     "required": ["key", "predicted"]}, lambda a: _measure(svc, a)),
        "board": ("Every trial measure kept for a dataset: the best, and the cheapest and fastest that tie with it. "
                  "Without dataset, one line per dataset.",
                  {"type": "object", "properties": {"dataset": S, "by": {"type": "string", "description": "The measure to rank on"}}},
                  board),
        "import_signals": ("Turn a Mixpeek namespace's signals (interactions: clicks, purchases, feedback; annotations: "
                           "labels on results) into examples for the next explore round, by Mixpeek's own dataset rules. "
                           "source is a .mvs export of the namespace or mixpeek://NAMESPACE (live, with MIXPEEK_API_KEY). "
                           "Pass out to write examples.json, then give that path to explore as examples.",
                           {"type": "object", "properties": {"source": S, "api": S, "namespace": S, "out": S,
                                                             "relevance_field": S, "min_interactions": {"type": "integer"}},
                            "required": ["source"]}, import_signals),
        "experiments": ("List recent explore experiments, or read one in full by id (every decomposition, its scores "
                        "and its profile).", {"type": "object", "properties": {"id": S}}, experiments),
        "explore": (
            "Optional: one built-in search strategy, with moves minipeek fixed in advance. Use it when you want that "
            "strategy; for your own approach use the other tools. It reads the files itself. One call "
            "reads the samples, builds decompositions as trees of tiers (videos cut into scenes, scenes into frames, the "
            "text read from frames and images, speech transcribed, documents split into passages or pages; models; how "
            "tiers are fused and reranked), scores each one, keeps changing one thing at a time (two when one alone gains "
            "nothing) until the metric stops improving, tunes the winner, checks it on held-out examples, and saves it "
            "as a searchable namespace. The user watches every step live in the UI. "
            "Pass the user's goal in their words and the path to their samples (a folder or files: text, PDFs, images, "
            "videos, audio, or .jsonl/.json/.csv rows; a row may point at several files, such as a product's photos; a "
            "media file's same-name .txt or .json is read as its description). If the user said what they would search "
            "for and which files should come back, pass those as examples. If they gave searches without answers, pass "
            "them with empty expect and put what makes a result right in criteria (an LLM judges). Otherwise leave "
            "examples out and minipeek checks each sample against its own words. It returns a summary of what it tried.",
            {"type": "object", "properties": {
                "goal": {"type": "string", "description": "What the user wants to find, in their words"},
                "samples": {"type": "string", "description": "Path to a folder (or one file) of sample data"},
                "examples": {"description": "Optional. Searches with the files that should come back: a list of "
                             "{query, expect: [file names]}, the path to a JSON file of them (pass the path as the user gave it: "
                             "explore reads it, matches the names to the samples and reports any it can't match), a .mvs export of a Mixpeek "
                             "namespace (its signals become examples), or mixpeek://NAMESPACE. An examples.json in the "
                             "samples folder is used on its own.",
                             "anyOf": [{"type": "string"},
                                       {"type": "array", "items": {"type": "object", "properties": {"query": S, "expect": {"type": "array", "items": S}},
                                                                   "required": ["query", "expect"]}}]},
                "name": {"type": "string", "description": "Optional namespace name; made from the goal if left out"},
                "criteria": {"description": "Optional. What 'best' means, in the user's words or as JSON: the metric to "
                             "maximize (f2, f1, ndcg10, recall, precision, mrr), k, a latency budget (max_query_ms), and what "
                             "counts as relevant (judged by an LLM when there are no examples). Pass what the user said; "
                             "leave it out if they said nothing.",
                             "anyOf": [{"type": "string"}, {"type": "object"}]},
                "mixpeek_api": {"type": "string", "description": "Optional. A Mixpeek API URL to confirm the finalists on "
                                "(needs MIXPEEK_API_KEY where minipeek runs): the winner is picked on Mixpeek's own scores and "
                                "left there as a namespace. Pass it when the user wants the result in Mixpeek."}},
             "required": ["goal", "samples"]}, explore_tool),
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
        "push_to_mixpeek": (
            "Move a local namespace to Mixpeek and check it answers there as it does here. In order: check the manifest "
            "against what Mixpeek runs (each gap names what to change), find the key (MIXPEEK_API_KEY or the one saved "
            "by an earlier signup) or sign up with email and accept_terms, quote the indexing cost, validate, apply, "
            "push the documents with their vectors (documents: true), and run the same query on both sides. "
            "status waiting_for_person means the key needs two things only the person can finish: tell them the "
            "person_must lines word for word, then call this tool again with the same arguments; it resumes. "
            "status refused_gaps lists what to change in gaps. Never returns the key.",
            {"type": "object", "properties": {
                "namespace": S, "api": {"type": "string", "description": "Default https://api.mixpeek.com"},
                "target": {"type": "string", "description": "The namespace name on Mixpeek, default the same name"},
                "documents": {"type": "boolean", "description": "Also upsert the documents with their vectors"},
                "dry_run": {"type": "boolean"},
                "email": {"type": "string", "description": "With no key: the email of the person you work for, to sign up"},
                "accept_terms": {"type": "boolean", "description": "The person accepts https://mixpeek.com/terms; needed to sign up"},
                "template": {"type": "string", "description": "The template or listing the namespace came from"},
                "max_usd": {"type": "number", "description": "Refuse when the indexing quote is above this"},
                "wait": {"type": "number", "description": "Seconds to poll for a new key to become active (default 0)"},
                "accept_gaps": {"type": "boolean"}, "retriever": S, "query": S},
             "required": ["namespace"]},
            lambda a: _push(svc, a)),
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
        "author_init": ("Start writing an extractor: make a workspace holding a record to edit (plugin.yaml, run.py), the tuning objects' media and answers, and GOAL.md. The key's held-out objects stay out of it. Optional: record (a folder to start from), baseline (the record to beat), name.",
                        {"type": "object", "properties": {"workspace": S, "goal": S, "key": S, "media": S, "record": S, "baseline": S, "name": S},
                         "required": ["workspace", "goal", "key"]},
                        lambda a: _author("init", svc, a)),
        "author_trial": ("Run the workspace's record on the tuning objects in its own environment, score it, keep the trial on the board, and answer the score with what each object missed, what raised, and each declared step's output where it missed. params may pick a step's method: {\"steps\": {\"name\": \"method\"}}.",
                         {"type": "object", "properties": {"workspace": S, "params": {"type": "object"}}, "required": ["workspace"]},
                         lambda a: _author("trial", svc, a)),
        "author_status": ("The workspace's goal, trials, rounds, best trial and choice.", {"type": "object", "properties": {"workspace": S}, "required": ["workspace"]},
                          lambda a: _author("status", svc, a)),
        "author_choose": ("Score the best trial's record (or trial n) and the baseline on the held-out objects, once per extractor and key version, and keep it only when it beats the baseline there by margin. Writes choice.json; a win is copied to WORKSPACE/chosen, which publish accepts. Declare the margin before you call it: there is no second read.",
                          {"type": "object", "properties": {"workspace": S, "margin": {"type": "number"}, "trial": {"type": "integer"}}, "required": ["workspace", "margin"]},
                          lambda a: _author("choose", svc, a)),
        "sql": ("Run SQL over the namespace's documents, read from its .mvs files (each collection is a table). Needs duckdb.",
                {"type": "object", "properties": {"namespace": S, "query": S, "limit": {"type": "integer"}}, "required": ["namespace", "query"]}, sql),
    }


def _read(x):
    return json.loads(open(os.path.expanduser(x)).read()) if isinstance(x, str) else x


def _measure(svc, a):
    from . import events, measure, trials

    key = measure.load_key(os.path.expanduser(a["key"]))
    base = {n: _read(p) for n, p in (a.get("baselines") or {}).items()}
    measure.trial(os.path.expanduser(a["key"]), key, svc.store.root)
    r = json.loads(json.dumps(measure.run(key, _read(a["predicted"]), base, a.get("primary"), a.get("split") or "all",
                                          a.get("name") or "candidate"), default=str))
    n = trials.record(svc.store.root, r, a.get("note"), a.get("cost"), a.get("seconds"))["n"]
    events.emit("measure", None, trial=n, measure=r["verdict"]["measure"], score=r["verdict"]["score"],
                candidate=r["candidate"], dataset=f"{r['dataset']}@{r['version']}", split=r["split"], n=r["objects"])
    return {"trial": n, **{k: r[k] for k in ("dataset", "version", "measures", "objects", "missing", "refused", "verdict")}}


def _dataset_import(a):
    from . import datasets

    k, side = datasets.key(a["source"], dataset=a["dataset"], truth=a["truth"], id_field=a["id"], licence=a.get("licence"),
                           explore_only=bool(a.get("explore_only")), split=a.get("split") or "test", text=a.get("text"),
                           spans=a.get("spans"), length=a.get("length"), media=a.get("media"), values=a.get("values"),
                           heldout_share=1 / 3 if a.get("heldout_share") is None else float(a["heldout_share"]))
    return datasets.write(os.path.expanduser(a["key"]), k, side)


def _author(action, svc, a):
    from . import author

    ws = os.path.expanduser(a["workspace"])
    if action == "init":
        st = author.init(ws, a["goal"], os.path.expanduser(a["key"]), record=a.get("record"), baseline=a.get("baseline"),
                         media=a.get("media"), name=a.get("name"))
        return {"workspace": ws, "tuning": len(st["tuning"]), "heldout": st["heldout_count"], "brief": open(os.path.join(ws, "GOAL.md")).read()}
    if action == "trial":
        rec = author.trial(ws, svc.store.root, params=a.get("params"))
        return {"trial": rec["n"], "score": rec["score"], "metric": rec["metric"], "errors": rec["errors"],
                "report": open(os.path.join(ws, "LAST.md")).read()}
    if action == "choose":
        from .choose import line

        final = author.choose(ws, svc.store.root, float(a["margin"]), trial_n=a.get("trial"))
        return {"verdict": line(final), "outcome": final.get("outcome"), "promotable": final.get("promotable"), "heldout": final.get("heldout")}
    return author.status(ws)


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
                                                          "instructions": INSTRUCTIONS,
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
                with contextlib.redirect_stdout(sys.stderr):  # stdout carries the protocol: a tool's prints go to stderr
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
