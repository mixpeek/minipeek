"""minipeek's command line.

    minipeek                            # API + UI on http://127.0.0.1:8088, and the MCP command to add
    minipeek registry find "face" --kind extractor  # look up a pipeline by task
    minipeek language SPEC.yaml [FOLDER]          # a typed tree of classes -> one manifest, filled from the registry
    minipeek explore "find X" ./samples [--example "query => file"]   # the best decomposition, measured
    minipeek eval NS RETRIEVER labels.json        # F1, F2, NDCG@10, per family
    minipeek trial RETRIEVER labels.json BASE NEXT --minimum 0.9 --out RUN
    minipeek tune NS RETRIEVER labels.json --save-as better   # search variants, confirm on held-out
    minipeek research papers|models|datasets "a query" [-n 10] [--task T] [--json]   # arXiv and the Hugging Face Hub
    minipeek serve [--host 127.0.0.1] [--port 8088]
    minipeek annotate TASK.yaml [--port 8088]     # label media by hand on /ui/annotate
    minipeek annotate TASK.yaml --export KEY.yaml # those labels as an answer key (truth: person)
    minipeek apply manifest.yaml [--param namespace=my-ns] [--mode upsert|create_missing|create] [--dry-run]
    minipeek search NAMESPACE RETRIEVER "a query" [--input key=value ...] [--limit 10]
    minipeek ls [NAMESPACE]
    minipeek export NAMESPACE [-o manifest.yaml] [--no-seed]
    minipeek export NAMESPACE --mvs DIR           # the namespace as .mvs (DIR/ns/<id>/) + its manifest
    minipeek push NAMESPACE [--documents] [--json]   # check, key or --email signup, quote, apply, verify; rerun resumes
    minipeek import-mvs DIR --api https://api.mixpeek.com [--target NS]   # a .mvs namespace into Mixpeek
    minipeek sql NAMESPACE "select ..."           # needs duckdb
    minipeek mcp                                 # MCP server over stdio

The store lives in MINIPEEK_HOME (default ~/.minipeek).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from . import __version__, defaults, plugins
from .service import ApiError, Service
from .store import Store


def _kv(items):
    out = {}
    for x in items or []:
        k, _, v = x.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _read_manifest(ref: str) -> str:
    """A manifest from a path or an https URL (a URL used to raise FileNotFoundError)."""
    if ref.startswith(("http://", "https://", "file://", "data:")):
        from . import media
        return media.read_bytes(ref).decode("utf-8")
    return open(ref).read()


MEDIA_TYPES = {"video": (".mp4", ".mov", ".webm", ".mkv", ".m4v"), "image": (".jpg", ".jpeg", ".png", ".webp"),
               "audio": (".wav", ".mp3", ".m4a", ".flac", ".ogg")}


def tree_lines(ns) -> list[str]:
    """Each collection under the one it reads (a bucket at the top), with its document count: the namespace's levels."""
    colls = ns.list("collections")
    by_id = {c["collection_id"]: c for c in colls}
    kids: dict = {}
    for c in colls:
        src = c.get("source") or {}
        parent = src.get("collection_id") or next((x["collection_id"] for x in colls if x["collection_name"] == src.get("collection")), None) \
            if src.get("type") == "collection" else f"bucket:{src.get('bucket') or src.get('bucket_id') or '?'}"
        kids.setdefault(parent, []).append(c)
    out = []

    def walk(pid, depth):
        for c in sorted(kids.get(pid, []), key=lambda x: x["collection_name"]):
            n = len(ns.rows("collections", c["collection_id"]))
            fe = (c.get("feature_extractor") or {}).get("feature_extractor_name", "")
            out.append(f"{'  ' * depth}{c['collection_name']}  {n} documents  ({fe})")
            walk(c["collection_id"], depth + 1)

    for root in sorted(k for k in kids if isinstance(k, str) and k.startswith("bucket:")):
        out.append(root.removeprefix("bucket:"))
        walk(root, 1)
    orphans = [k for k in kids if not (isinstance(k, str) and k.startswith("bucket:")) and k not in by_id]
    for k in orphans:
        walk(k, 1)
    return out


def _seeded(text: str, folder: str) -> str:
    """The manifest with its first bucket seeded from a folder: each media file whose type a blob property of that bucket
    takes becomes an object, named by its file name (asset_id)."""
    import yaml as _yaml

    m = _yaml.safe_load(text) or {}
    bucket = (m.get("buckets") or [{}])[0]
    props = (bucket.get("schema") or {}).get("properties") or {}
    blob = {t: k for k, v in props.items() for t in MEDIA_TYPES if (v or {}).get("type") == t}
    objs = []
    for p in sorted(Path(folder).expanduser().iterdir()):
        kind = next((t for t, exts in MEDIA_TYPES.items() if p.suffix.lower() in exts), None)
        if kind in blob:
            objs.append({"blobs": {blob[kind]: str(p.resolve())}, "asset_id": p.stem})
    if not objs:
        raise SystemExit(f"no file in {folder} is a type bucket {bucket.get('name')!r} takes ({', '.join(blob) or 'none'})")
    # after the manifest's own seeds (a taxonomy's label rows), so its labels exist before the folder's files are labelled
    m["seed"] = list(m.get("seed") or []) + [{"bucket": bucket["name"], "objects": objs}]
    return _yaml.safe_dump(m, sort_keys=False)


def _measure(svc, a) -> int:
    from . import events, measure, revisions, trials

    read = lambda p: json.load(open(p))  # noqa: E731
    try:
        if a.check:
            wrong = measure.check(read(a.check))
            print(f"differs: {', '.join(wrong)}" if wrong else "the same")
            return 1 if wrong else 0
        if a.freeze:
            print(json.dumps(measure.freeze(a.freeze, svc.store.root), indent=1))
            return 0
        if a.score_report and not (a.rerun and a.facts):
            print("--score-report needs --rerun and --facts", file=sys.stderr)
            return 2
        if not a.key or bool(a.predicted) == bool(a.collection):
            print("measure needs KEY and either PREDICTED or --namespace, --collection and --match", file=sys.stderr)
            return 2
        if a.evidence and not a.source:
            print("--evidence needs --source: where the committed result can be read", file=sys.stderr)
            return 2
        if bool(a.retriever) != bool(a.searches) or (a.retriever and not a.namespace):
            print("--retriever, --searches and --namespace go together", file=sys.stderr)
            return 2
        tags = dict(t.split("=", 1) for t in a.tag if "=" in t)
        if len(tags) != len(a.tag):
            print("--tag is NAME=VALUE, each name once", file=sys.stderr)
            return 2
        key, rev = measure.load_key(a.key), None
        if a.collection:
            if not (a.namespace and a.match):
                print("--collection needs --namespace and --match", file=sys.stderr)
                return 2
            ns = svc.ns(a.namespace)
            rows = ns.rows("collections", ns.get("collections", a.collection)["collection_id"])
            pred = measure.from_documents(rows, a.match, a.start_field, a.end_field, a.label_field, a.value_field, a.text_field)
            rev = revisions.latest(svc.store.root, ns.name)
        else:
            pred = read(a.predicted)
        base = {}
        for b in a.baseline:
            name, eq, path = b.partition("=")
            if not eq:
                print("--baseline is NAME=predictions.json", file=sys.stderr)
                return 2
            base[name] = read(path)
        when = measure.trial(a.key, key, svc.store.root)
        r = measure.run(key, pred, base, a.primary, a.split, a.name, rev)
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1, default=str) + "\n")
        if a.evidence:
            measure.add_evidence(a.evidence, measure.evidence(json.loads(json.dumps(r)), a.source))
        if a.score_report:
            import yaml

            rep = measure.score_report(json.loads(json.dumps(r)), read(a.rerun), yaml.safe_load(open(a.facts)) or {}, when)
            rep = measure.keep_history(a.score_report, rep)
            Path(a.score_report).write_text(yaml.safe_dump(rep, sort_keys=False, allow_unicode=True))
        found = None
        if a.retriever:
            from .evaluate import _body, evaluate

            ns = svc.ns(a.namespace)
            found = {"retriever": a.retriever, "stages": [s.get("stage_id") for s in _body(svc, ns, a.retriever)["stages"]],
                     **evaluate(svc, ns, a.retriever, read(a.searches), split=a.split)}
            if not found["queries"]:
                raise measure.MeasureError(f"{a.searches} has no {a.split} searches")
        n = trials.record(svc.store.root, json.loads(json.dumps(r)), a.note, a.cost, a.seconds, a.setting, a.next, tags, found)["n"]
    except ValueError as e:
        print(f"measure: {e}", file=sys.stderr)
        return 2
    events.emit("measure", a.namespace, trial=n, measure=r["verdict"]["measure"], score=r["verdict"]["score"], candidate=a.name, dataset=f"{r['dataset']}@{r['version']}", split=a.split,
                revision=rev, best=r["verdict"]["wins"], n=r["objects"], **r["measures"])
    print(json.dumps({"trial": n, **{k: r[k] for k in ("measures", "objects", "missing", "refused", "verdict", "revision")},
                      **({"search": found["overall"]} if found else {})}, indent=1))
    return 0


def _publish(svc, a) -> int:
    from . import cloud, publish
    from .push import PushError

    try:
        if a.dry_run:
            print(json.dumps({k: v for k, v in publish.plan(a.folder, a.public).items() if k != "archive"}, indent=1))
            return 0
        key, _ = cloud.resolve_key(svc.store.root, a.api)
        if not key:
            print("publish needs a Mixpeek API key: set MIXPEEK_API_KEY", file=sys.stderr)
            return 4
        r = publish.publish(a.folder, a.api, key, a.public)
        if a.public and a.wait and not r["refused"]:
            sub = publish.wait(a.api, key, r["submission_id"], a.wait, say=lambda x: print(x, file=sys.stderr))
            r.update(status=sub.get("status"), refused=sub.get("status") == "rejected",
                     problems=sub.get("problems") or ([sub["rejection_reason"]] if sub.get("rejection_reason") else r["problems"]))
    except PushError as e:
        print(f"publish: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, indent=1))
    return 2 if r["refused"] else 0


def _trials(svc, a) -> int:
    from . import measure, trials

    try:
        out = trials.board(svc.store.root, a.dataset, a.by) if a.dataset else trials.listing(svc.store.root)
    except measure.MeasureError as e:
        print(f"board: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    num = lambda x, f="{:.4f}": "-" if x is None else f.format(x)  # noqa: E731
    if not a.dataset:
        for r in out:
            print(f"{r['dataset']}: {r['trials']} trials, best {r['best'] or '-'} {r['by']} {num(r['score'])} ({r['split']}, against {r['basis']})")
        return 0
    for t in out["tables"]:
        print(f"{out['dataset']}@{t['version']}, {t['split']}{', ' + t['setting'] if t['setting'] else ''}, {t['by']} against {t['basis']}")
        for r in t["trials"]:
            is_ = [w for w in ("best", "cheapest", "fastest") if t[w] == r["n"]]
            print(f"  {r['n']:>3}  {num(r['score'])}  ${num(r['cost_usd'], '{:.5f}')}  {num(r['seconds'], '{:.2f}')} s  {r['name']}"
                  f"{' [' + ', '.join(is_) + ']' if is_ else ''}{'  refused ' + str(r['refused']) if r['refused'] else ''}  {r['note'] or ''}")
    return 0


def _inspect(store, a) -> int:
    from . import state

    if a.name:
        try:
            for r in state.rows_of(store.root, a.name, vectors=a.vectors):
                print(json.dumps(r, default=str, ensure_ascii=False))
        except KeyError as e:
            print(f"inspect: {e.args[0]}", file=sys.stderr)
            return 2
        return 0
    rows = state.listing(store.root)
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"store {store.root}")
    for r in rows:
        label = r["name"] if r["name"] == r["id"] else f"{r['name']} ({r['id']})"
        print(f"  {r['kind']:<6} {label:<48} {r['rows']:>7} rows  head {r['head']}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["language"]:  # its own parser, so `minipeek language --help` prints its options
        from . import language as lg

        return lg.main(argv[1:])
    ap = argparse.ArgumentParser(prog="minipeek", description="A local, single-process Mixpeek.")
    ap.add_argument("--home", help="store directory (MINIPEEK_HOME, default ~/.minipeek)")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("explore", help="goal + sample files -> the best decomposition, iterated until F1/F2 stop improving."
                                       " Any method is open: train, fine-tune, implement a paper, pull any model or dataset; an LLM prompt is the last resort. Scored only on a person's labels or the source's facts.")
    s.add_argument("goal", help="what you want to find, in your words")
    s.add_argument("samples", nargs="+", help="a folder or files: text, images, videos, or .jsonl/.json/.csv rows")
    s.add_argument("--example", action="append", default=[], help='a search and the files it should find: "a red sofa => sofa1.jpg, sofa2.jpg"')
    s.add_argument("--examples", help="a JSON file [{\"query\": ..., \"expect\": [files]}], a folder of Mixpeek .mvs exports, or mixpeek://NAMESPACE")
    s.add_argument("--name", help="the namespace to save the winner as (made from the goal if left out)")
    s.add_argument("--criteria", help='what "best" means: plain words ("favor recall, top 10, under 50 ms", or what counts as '
                                      'relevant, judged by an LLM when there are no examples) or JSON {metric, k, max_query_ms, min_gain, judge}')
    s.add_argument("--confirm-on", metavar="API", help="a Mixpeek API (MIXPEEK_API_KEY) to confirm the finalists on: the "
                                                      "winner is picked on Mixpeek's scores and left there as a namespace")
    s = sub.add_parser("import-signals", help="Mixpeek interactions and annotations (a .mvs export, or mixpeek://NS) as examples.json")
    s.add_argument("source", help="a .mvs export directory, local:NAMESPACE (this store's own signals), or mixpeek://NAMESPACE "
                                  "(with --api and MIXPEEK_API_KEY)")
    s.add_argument("--api", default="https://api.mixpeek.com")
    s.add_argument("--namespace", help="which ns/<id> in the export, when it holds several")
    s.add_argument("--relevance-field", default="source", help="the content field that names a sample (default source)")
    s.add_argument("--min-interactions", type=int, default=1)
    s.add_argument("--into", metavar="NAMESPACE", help="SOURCE is an interaction or annotation export (JSONL or JSON): "
                                                   "write it into this namespace's signal collections")
    s.add_argument("--out", default="examples.json")
    s = sub.add_parser("simulate", help="a simulated user searches a retriever and clicks or annotates, recorded as signals")
    s.add_argument("namespace")
    s.add_argument("retriever")
    s.add_argument("--questions", required=True, help="JSON: [{query, expect: [sample names]}], or queries alone with --judge")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--field", default="source", help="the result field that names a sample")
    s.add_argument("--annotate", action="store_true", help="also annotate every shown result relevant or irrelevant")
    s.add_argument("--judge", metavar="CRITERIA", help="an LLM decides relevance (bills the configured provider)")
    s = sub.add_parser("train", help="teacher to student: --flag fits the no-match flag on a collection's taxonomy features "
                                     "(docs/TRAINING.md); otherwise a judge grades a retriever's results and students are gated."
                                     " Any method is open: train, fine-tune, implement a paper, pull any model or dataset; an LLM prompt is the last resort. Scored only on a person's labels or the source's facts. A student may learn from teacher labels; what publishes names every weight and dataset licence.")
    s.add_argument("namespace")
    s.add_argument("target", help="--flag: the collection of queries (articles); otherwise: the retriever")
    s.add_argument("--flag", action="store_true")
    s.add_argument("--rank", help="--flag: the taxonomy prefix whose top pick is served")
    s.add_argument("--signals", default="", help="--flag: other taxonomy prefixes, comma-separated")
    s.add_argument("--rerankers", default="", help="--flag: taxonomy prefixes whose retriever reranks")
    s.add_argument("--fields", default="", help="--flag: numeric document fields, comma-separated")
    s.add_argument("--matches", default="", help="--flag: a=b field pairs compared for equality, comma-separated")
    s.add_argument("--min-overlap", dest="min_overlap", type=int, default=10,
                   help="--flag: a teacher with fewer matched gold answers is not gated (kept or dropped per --unjudged)")
    s.add_argument("--unjudged", choices=["keep", "drop"], default="keep",
                   help="--flag: what happens to a teacher under --min-overlap")
    s.add_argument("--teacher-weight", dest="teacher_weight", type=float, default=1.0,
                   help="--flag with --score-on: the sample weight of a teacher-labelled training row")
    s.add_argument("--gold-dataset", dest="gold_dataset",
                   help="--flag: a frozen evaluation dataset id (from annotations) for the human truth, instead of --gold")
    s.add_argument("--teacher-dataset", dest="teacher_dataset",
                   help="--flag: a frozen evaluation dataset id whose annotation sources are the teachers, instead of --teacher")
    s.add_argument("--teacher-sources", dest="teacher_sources",
                   help="--flag: the sources in --teacher-dataset to use as teachers, comma-separated (default: all)")
    s.add_argument("--dataset-api", dest="dataset_api",
                   help="--flag: read --gold-dataset and --teacher-dataset from this Mixpeek host (e.g. https://api.mixpeek.com, "
                        "with MIXPEEK_API_KEY) instead of this namespace")
    s.add_argument("--dataset-namespace", dest="dataset_namespace",
                   help="--flag with --dataset-api: the host's namespace holding the datasets")
    s.add_argument("--eval-retriever", dest="eval_retriever",
                   help="--flag with --score-on: score each fold through the evaluations API on this retriever (its "
                        "match_flag and no_match_cutoff stages are the fold's model)")
    s.add_argument("--eval-dataset", dest="eval_dataset", help="--flag with --eval-retriever: the dataset the folds are scored on")
    s.add_argument("--spec", help="a YAML file of these options (keys as the flag names with _ for -, e.g. train_on), "
                                   "plus promote: {retriever, bar, stage}: the whole training run as one command; a flag "
                                   "given on the command line wins")
    s.add_argument("--key-field", dest="key_field",
                   help="--flag with a dataset: the labelled document's field holding the key the ranked lists carry (vid)")
    s.add_argument("--keys", help="--flag: the field holding each taxonomy's ranked shared key: a template "
                                   "('{prefix}_vids') or a JSON map {prefix: field}")
    s.add_argument("--teacher", action="append", default=[], metavar="NAME=FILE",
                   help="--flag: a teacher's answers (teacher.jsonl: id, best, relevant); repeat for each teacher")
    s.add_argument("--gold", help="--flag: JSON {query id: [relevant ids]} human labels ([] = none fit)")
    s.add_argument("--given", help="--flag: JSON {query id: [relevant ids]}, another truth to report")
    s.add_argument("--train-on", dest="train_on", default="consensus", choices=["consensus", "teacher", "human", "both"],
                   help="labels the flag trains on (teacher = the gated consensus)")
    s.add_argument("--score-on", dest="score_on", choices=["human", "consensus"],
                   help="labels the folds are split and scored on; human: human labels score, teacher labels only train")
    s.add_argument("--id-field", default="document_id", help="--flag: the query document field the labels key on")
    s.add_argument("--dataset", help="judge mode: JSON [{query, expect}] human labels (the gate)")
    s.add_argument("--unlabelled", help="judge mode: JSON list of queries for the teacher")
    s.add_argument("--criteria", help="judge mode: what relevant means")
    s.add_argument("--teacher-k", type=int, default=20)
    s.add_argument("--field", default="source")
    s.add_argument("--no-reranker", action="store_true")
    s = sub.add_parser("up", help="start the API, the UI and print the MCP command (the default)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s.add_argument("--example", action="store_true", help="apply the notes example first (12 notes, a search, a labelled set to tune against)")
    s = sub.add_parser("eval", help="score a retriever against labels (F1, F2, NDCG@10)")
    s.add_argument("namespace")
    s.add_argument("retriever")
    s.add_argument("dataset", help="a Mixpeek evaluation dataset JSON file")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--split", default="all", choices=["all", "tuning", "heldout"])
    s = sub.add_parser("trial", help="compare extraction pipelines in local namespaces and follow them in Experiments")
    s.add_argument("retriever", help="same named retriever in each namespace")
    s.add_argument("dataset", type=Path, help="evaluation dataset JSON with a stable relevance_field")
    s.add_argument("namespaces", nargs="+", help="baseline namespace followed by one or more alternatives")
    s.add_argument("--change", action="append", help="one short description per namespace, in order")
    s.add_argument("--goal", help="task shown in Experiments")
    s.add_argument("--out", type=Path, required=True, help="new private directory for labels, manifests and scores")
    s.add_argument("--minimum", required=True, type=float, help="held-out score required, between 0 and 1")
    s.add_argument("--metric", choices=["f2", "f1", "precision", "recall", "ndcg10", "mrr"], default="f2")
    s.add_argument("-k", type=int, default=1)
    s.add_argument("--register", metavar="NAME@VERSION", help="on a passing trial, send the named winning plugin YAML "
                   "to your private Mixpeek registry for validation (can incur charges)")
    s.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL") or "https://api.mixpeek.com",
                   help="Mixpeek API for --register")
    s = sub.add_parser("tune", help="search variants of a retriever, confirm on held-out, keep the winner."
                                      " Any method is open: train, fine-tune, implement a paper, pull any model or dataset; an LLM prompt is the last resort. Scored only on a person's labels or the source's facts.")
    s.add_argument("namespace")
    s.add_argument("retriever")
    s.add_argument("dataset")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--rounds", type=int, default=2)
    s.add_argument("--patience", type=int, help="stop after this many variants in a row that each gain less than --min-gain")
    s.add_argument("--min-gain", type=float, default=0.0, help="the gain that counts, in points of the objective (0.01 is one point)")
    s.add_argument("--save-as", help="save the accepted winner as a new retriever with this name")
    s.add_argument("--out", help="write the full search record (every candidate's scores) as JSON")
    s = sub.add_parser("measure", help="score what an extractor wrote against an answer key, and against baselines")
    s.add_argument("key", nargs="?", help="the answer key, YAML or JSON (its format: python -m pydoc minipeek.measure)")
    s.add_argument("predicted", nargs="?", help="predictions JSON; or --namespace and --collection for what a run wrote")
    s.add_argument("--namespace")
    s.add_argument("--collection")
    s.add_argument("--match", help="the document field that holds the key's object id")
    s.add_argument("--label-field")
    s.add_argument("--text-field")
    s.add_argument("--value-field", action="append", default=[])
    s.add_argument("--start-field", default="start_time")
    s.add_argument("--end-field", default="end_time")
    s.add_argument("--baseline", action="append", default=[], help="NAME=predictions.json, repeatable")
    s.add_argument("--primary", help="the measure a winner is picked on (default: the key's)")
    s.add_argument("--split", default="all", choices=["all", "tuning", "heldout"])
    s.add_argument("--name", default="candidate", help="what to call this candidate")
    s.add_argument("-o", "--out", help="write the result, with all it was computed from")
    s.add_argument("--evidence", metavar="RECORD", help="add the held-out score to this registry record's evidence")
    s.add_argument("--source", help="with --evidence: where the committed result can be read")
    s.add_argument("--score-report", metavar="SCORE.yaml", help="write the report Mixpeek's publishing check reads; needs --rerun and --facts")
    s.add_argument("--rerun", help="with --score-report: the candidate's predictions from a second run")
    s.add_argument("--facts", help="with --score-report: YAML with code_hash, commit, cost_per_item_usd, not_tried, looked_at, "
                                   "and kinds ({NAME: published}) for baselines that are published methods")
    s.add_argument("--check", metavar="RESULT", help="compute a saved result again; exit 1 when it differs")
    s.add_argument("--freeze", metavar="KEY", help="mark an answer key final, before the first trial")
    s.add_argument("--note", help="the hypothesis: what this trial changed and why it should help")
    s.add_argument("--next", help="what to try after this one")
    s.add_argument("--cost", type=float, help="measured US dollars per object")
    s.add_argument("--seconds", type=float, help="measured seconds per object")
    s.add_argument("--setting", choices=["isolated", "chained"],
                   help="isolated: given correct inputs; chained: from the raw file, with the errors of the steps before it")
    s.add_argument("--tag", action="append", default=[], help="NAME=VALUE kept with the trial, repeatable")
    s.add_argument("--retriever", help="with --namespace and --searches: score this retriever, all its stages, in the same trial")
    s.add_argument("--searches", help="with --retriever: labelled searches, as `minipeek eval` reads them")
    s = sub.add_parser("publish", help="send an extractor to Mixpeek's registry: private to the key's organization, or --public")
    s.add_argument("folder", help="the record: plugin.yaml and what it uses")
    s.add_argument("--public", action="store_true", help="for everyone: needs a Mixpeek admin key and score.yaml")
    s.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL") or "https://api.mixpeek.com")
    s.add_argument("--dry-run", action="store_true", help="say what would be sent, and send nothing")
    s.add_argument("--wait", type=float, default=0, metavar="SECONDS",
                   help="with --public: follow checking, landing, building and published for this long")
    s = sub.add_parser("facts", help="an answer key of media files' running time and frame, read by decoding them "
                                     "(truth: source), for measure to score any extractor against")
    s.add_argument("files", nargs="+")
    s.add_argument("--key", required=True, help="the answer key to write (its digests go beside it, <key>.sources.json)")
    s.add_argument("--dataset", required=True)
    s.add_argument("--version", type=int, default=1)
    s.add_argument("--heldout", nargs="*", help="the file stems kept for confirming, named before the first trial")
    s = sub.add_parser("dataset", help="any dataset (rows in jsonl/json/csv, or a Hugging Face id) into an answer key, "
                                       "its licence recorded; a non-commercial or unknown licence needs --explore-only")
    s.add_argument("source")
    s.add_argument("--key", required=True)
    s.add_argument("--dataset", required=True)
    s.add_argument("--truth", required=True, choices=["person", "source", "model"])
    s.add_argument("--id", required=True, help="the field naming each object")
    s.add_argument("--licence", help="the data's licence (SPDX id); a hub dataset's card is read when this is left out")
    s.add_argument("--explore-only", action="store_true", help="import data that may not score a publication")
    s.add_argument("--split", default="test", help="a hub dataset's split")
    s.add_argument("--text"), s.add_argument("--spans"), s.add_argument("--length"), s.add_argument("--media")
    s.add_argument("--value", action="append", default=[], metavar="NAME=FIELD")
    s.add_argument("--heldout-share", type=float, default=1 / 3)
    s = sub.add_parser("research", help="find papers on arXiv, or models and datasets on the Hugging Face Hub, to try "
                                        "against an answer key; a dataset says if its licence allows publishing")
    s.add_argument("kind", choices=("papers", "models", "datasets"))
    s.add_argument("query")
    s.add_argument("-n", type=int, default=10, help="how many results (default 10)")
    s.add_argument("--task", help="models: a pipeline tag; datasets: a task category")
    s.add_argument("--json", action="store_true", help="print the results as JSON")
    s = sub.add_parser("tune-extractor", help="search an extractor's parameters on the tuning split of an answer key. "
                                              "Every trial goes on the board. Held-out objects are never run")
    s.add_argument("record", nargs="?", help="the record folder: plugin.yaml and run.py with run(item, params)")
    s.add_argument("--callable", metavar="MODULE:FUNCTION", help="a function run(item, params), instead of a record")
    s.add_argument("--key", required=True, help="the answer key")
    s.add_argument("--space", help="YAML or JSON: each parameter's type and range, and fixed values")
    s.add_argument("--candidates", help="instead of --space: YAML or JSON list of params to try, in order")
    s.add_argument("--patience", type=int, help="stop after this many trials in a row with no gain above --min-gain")
    s.add_argument("--min-gain", type=float, default=0.0, help="the gain that counts as an improvement")
    s.add_argument("--media", help="the sidecar with each object's media path (default: KEY.sources.json)")
    s.add_argument("--trials", type=int, default=20, help="how many trials at most")
    s.add_argument("--minutes", type=float, help="start no new trial after this many minutes")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--metric", help="the measure to optimize (default: the key's primary)")
    s.add_argument("--search", choices=["auto", "optuna", "random"], default="auto",
                   help="auto uses Optuna when it is installed, else a seeded random search")
    s.add_argument("--name", help="what to call the candidate on the board (default: the record's name)")
    s.add_argument("--out", help="write the best params, the score and every trial as JSON")
    s = sub.add_parser("choose", help="try a list of extractor candidates against a baseline, keep one only when it beats "
                                      "the baseline by a declared margin on held-out, read once per extractor and key version; resumes after a stop")
    s.add_argument("record", nargs="?", help="the record folder: plugin.yaml and run.py with run(item, params)")
    s.add_argument("--callable", metavar="MODULE:FUNCTION", help="a function run(item, params), instead of a record")
    s.add_argument("--key", required=True, help="the answer key")
    s.add_argument("--candidates", required=True, help="YAML or JSON list of params, or of {name, params}")
    s.add_argument("--baseline", required=True,
                   help="the configuration to beat: a candidate's name, or a YAML or JSON file of params")
    s.add_argument("--margin", type=float, required=True, help="how much a candidate must beat the baseline by")
    s.add_argument("--metric", help="the measure (default: the key's primary)")
    s.add_argument("--minutes", type=float, help="start no new trial after this many minutes, summed over every launch")
    s.add_argument("--patience", type=int, help="stop after this many trials in a row that do not beat the best by the margin")
    s.add_argument("--media", help="the sidecar with each object's media path (default: KEY.sources.json)")
    s.add_argument("--run", help="the run's name (default: a hash of what it declares)")
    s.add_argument("--out", help="also write the final record here (a record folder gets it as choice.json)")
    s.add_argument("--json", action="store_true", help="print the final record instead of the one-line verdict")
    s = sub.add_parser("author", help="the harness for a coding agent (any you bring) that "
                                      "writes an extractor: tuning objects and answers in a workspace, every trial "
                                      "scored and kept, held-out sealed until choose")
    s.add_argument("action", choices=["init", "trial", "run", "choose", "status"])
    s.add_argument("ws", help="the workspace folder")
    s.add_argument("--goal", help="init: what the extractor is to do, in words")
    s.add_argument("--key", help="init: the answer key (frozen)")
    s.add_argument("--media", help="init: the sidecar with each object's media path (default: KEY.sources.json)")
    s.add_argument("--record", help="init: a record folder to start from (default: an empty run.py)")
    s.add_argument("--baseline", help="init: the record to beat, for choose")
    s.add_argument("--name", help="init: the new record's name (default: authored_extractor)")
    s.add_argument("--params", help="trial: params as JSON, e.g. a step's method")
    s.add_argument("--agent", help="run: an agent named in contract/local.json (agents), or a command with {prompt_file}")
    s.add_argument("--rounds", type=int, default=8, help="run: at most this many rounds")
    s.add_argument("--minutes", type=float, help="run: start no round after this many minutes")
    s.add_argument("--patience", type=int, default=3, help="run: stop after this many rounds without a gain")
    s.add_argument("--round-minutes", type=float, default=30, help="run: one round's time limit for the agent")
    s.add_argument("--margin", type=float, help="choose: how much the record must beat the baseline by on held-out")
    s.add_argument("--trial", type=int, help="choose: the trial whose record to choose (default: the best)")
    from . import fit as _fit

    _fit.add_parsers(sub)
    from . import verdict_files as _vf

    _vf.add_parser(sub)
    from . import ledger as _ledger

    _ledger.add_parser(sub)
    from . import preflight as _pre

    _pre.add_parser(sub)
    from . import hosted as _hosted

    _hosted.add_parser(sub)
    from . import share as _share

    _share.add_parser(sub)
    from . import rubric as _rubric

    _rubric.add_parser(sub)
    s = sub.add_parser("board", help="every trial `measure` kept: the best one, and the cheapest and fastest that tie with it")
    s.add_argument("dataset", nargs="?")
    s.add_argument("--by", help="the measure to rank on (default: the one the latest trial was decided on)")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("annotate", help="label media by hand on a local page (spans, values, text), then --export the "
                                        "labels as an answer key (truth: person) for measure")
    s.add_argument("task", help="the task file: dataset, by, labels, values, and media, sidecar or source")
    s.add_argument("--export", nargs="?", const="", metavar="KEY.yaml",
                   help="write the answer key (default: the task's key) instead of starting the page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s = sub.add_parser("apply")
    s.add_argument("manifest")
    s.add_argument("--seed-folder", metavar="DIR",
                   help="seed the manifest's first bucket with every media file in DIR (each file's name is its asset_id)")
    s.add_argument("--param", action="append")
    s.add_argument("--mode", default="upsert", choices=["upsert", "create_missing", "create"])
    s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("search")
    s.add_argument("namespace")
    s.add_argument("retriever")
    s.add_argument("query", nargs="?")
    s.add_argument("--input", action="append")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--rollup", metavar="LEVEL", help="one result per ancestor: root (the object), or a level's name")
    s.add_argument("--json", action="store_true", help="each result as one whole line of JSON, for a script to read")
    s = sub.add_parser("tree", help="a namespace's levels as a tree: each collection under the one it reads, with its "
                                    "document count and depth")
    s.add_argument("namespace")
    s = sub.add_parser("inspect", help="what the store keeps: every state table and namespace (rows, head), or one's rows as "
                       "JSON lines. All of it is in the MVS format")
    s.add_argument("name", nargs="?", help="a state table (store, trials, ns-<id>, ...) or a namespace, by name or id")
    s.add_argument("--json", action="store_true", help="the listing as JSON")
    s.add_argument("--vectors", action="store_true", help="print vectors' values, not only their lengths")
    s = sub.add_parser("ls")
    s.add_argument("namespace", nargs="?")
    s = sub.add_parser("export")
    s.add_argument("namespace")
    s.add_argument("-o", "--out")
    s.add_argument("--no-seed", action="store_true")
    s.add_argument("--mvs", metavar="DIR", help="copy the namespace's .mvs files to DIR/ns/<id>/ and write its manifest beside them")
    s = sub.add_parser("push", help="move a namespace to Mixpeek: check, key (or sign up), quote, apply, documents, "
                       "verify; rerun to resume",
                       description="Moves a namespace to Mixpeek and checks it answers there as it does here. Safe to "
                       "rerun: it resumes with the saved key and creates only what is missing. Exit codes: 0 done, "
                       "1 error, 2 refused before anything was written (a gap, an error from Mixpeek's validate, "
                       "the quote over --max-usd), 3 waiting on the person (save a card, confirm the email), 4 no key.")
    s.add_argument("namespace")
    s.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL") or "https://api.mixpeek.com",
                   help="Mixpeek's API (MIXPEEK_API_URL, default https://api.mixpeek.com)")
    s.add_argument("--target", help="the namespace name on Mixpeek (default: the same name)")
    s.add_argument("--documents", action="store_true", help="also upsert the documents with their vectors, so "
                   "Mixpeek extracts nothing")
    s.add_argument("--dry-run", action="store_true", help="check, quote, validate and plan the apply; write nothing")
    s.add_argument("--mode", default="create_missing", help="the apply mode (default create_missing: a rerun "
                   "creates only what is missing)")
    s.add_argument("--json", action="store_true", help="print one JSON result (steps, gaps, quote, person_must, reach)")
    s.add_argument("--email", default=os.environ.get("MIXPEEK_SIGNUP_EMAIL"),
                   help="with no key: sign up for one for the person with this email (MIXPEEK_SIGNUP_EMAIL)")
    s.add_argument("--accept-terms", action="store_true", default=os.environ.get("MIXPEEK_ACCEPT_TERMS") == "1",
                   help="the person accepts https://mixpeek.com/terms (MIXPEEK_ACCEPT_TERMS=1); needed to sign up")
    s.add_argument("--template", help="the template or listing the namespace came from, recorded at signup")
    s.add_argument("--wait", type=float, default=0, metavar="SECONDS",
                   help="poll this long for a new key to become active (default 0: exit 3 and rerun later)")
    s.add_argument("--max-usd", type=float, help="refuse when Mixpeek's quote to index is above this")
    s.add_argument("--queries-per-month", type=int, default=0, help="for the monthly part of the quote")
    s.add_argument("--accept-gaps", action="store_true", help="push even when the check finds a blocking gap")
    s.add_argument("--no-verify", action="store_true", help="skip running the same query on both sides")
    s.add_argument("--retriever", help="the retriever to verify with (default: the first with one required input)")
    s.add_argument("--query", help="the query to verify with (default: the first words of the first object)")
    s.add_argument("--verify-timeout", type=float, default=300, metavar="SECONDS",
                   help="how long to wait for the seed to be extracted and searchable on Mixpeek")
    sub.add_parser("mcp", help="a local MCP server over stdio")
    s = sub.add_parser("registry", help="find versioned extractors, models and stages in Mixpeek's free registry")
    s.add_argument("action", choices=["find"])
    s.add_argument("query")
    s.add_argument("--kind", choices=["extractor", "model", "stage"])
    s.add_argument("--max-size-mb", type=float)
    s.add_argument("--commercial-only", action="store_true", help="only models whose licence allows commercial use")
    s = sub.add_parser("import-mvs", help="import a .mvs namespace (an export directory or a ns/<id> prefix) into Mixpeek")
    s.add_argument("dir")
    s.add_argument("--manifest", help="the namespace manifest (default DIR/namespace.manifest.yaml)")
    s.add_argument("--namespace", help="which ns/<id> under DIR, when it holds several")
    s.add_argument("--api", default="https://api.mixpeek.com")
    s.add_argument("--target")
    s = sub.add_parser("sql", help="DuckDB over a namespace, or --postgres: a PostgreSQL that reads every namespace in place")
    s.add_argument("namespace", nargs="?")
    s.add_argument("query", nargs="?")
    s.add_argument("--postgres", action="store_true",
                   help="start mvs-format's mvs-postgres on this store (Docker) and print its connection string")
    s.add_argument("--port", type=int, default=5433)
    s.add_argument("--rebuild", action="store_true", help="rebuild the mvs-postgres image from mvs-format main")
    s.add_argument("--parquet", metavar="DIR", help="write each collection and bucket of NAMESPACE as DIR/<table>.parquet")
    s = sub.add_parser("watermark", help="embed or decode an invisible watermark in an image")
    s.add_argument("action", choices=("embed", "decode"))
    s.add_argument("image")
    s.add_argument("--out", help="embed: where to write the marked PNG")
    s.add_argument("--payload", help="embed: the bits to carry, e.g. 0101...")
    s.add_argument("--model-type", default="Q")
    s.add_argument("--encoding", default="BCH_SUPER")
    s = sub.add_parser("language", help="a language (a typed tree of classes) -> every place filled by a registry function, a "
                                        "taxonomy or the LLM record, written as one manifest; with a folder, applied to it",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "dataset":  # needs no store
        from . import datasets

        try:
            key, side = datasets.key(a.source, dataset=a.dataset, truth=a.truth, id_field=a.id, licence=a.licence,
                                     explore_only=a.explore_only, split=a.split, text=a.text, spans=a.spans,
                                     length=a.length, media=a.media, heldout_share=a.heldout_share,
                                     values=dict(v.split("=", 1) for v in a.value))
            out = datasets.write(a.key, key, side)
        except (datasets.DatasetError, OSError, ValueError) as e:
            ap.error(str(e))
        print(json.dumps(out))
        return 0
    if a.cmd == "research":  # needs no store
        from . import research

        try:
            rows = research.SEARCH[a.kind](a.query, a.n, a.task)
        except research.ResearchError as e:
            print(f"research: {e}", file=sys.stderr)
            return 1
        print(json.dumps(rows, indent=1) if a.json else research.table(a.kind, rows))
        return 0
    if a.cmd in ("fit", "predict"):  # needs the store's plane and trial log, not the service
        from . import fit

        return fit.main_fit(a) if a.cmd == "fit" else fit.main_predict(a)
    if a.cmd == "tune-extractor":  # needs the store's trial log, not the service
        from . import tune_extractor

        return tune_extractor.main(a)
    if a.cmd == "author":
        from . import author

        return author.main(a)
    if a.cmd == "rubric":  # reads the files the other commands wrote: no store
        return _rubric.main(a)
    if a.cmd == "share":  # a file and Mixpeek's upload API: no store
        from . import share

        try:
            return share.main(a)
        except (share.ShareError, OSError) as e:
            print(f"minipeek share: {e}", file=sys.stderr)
            return 2
    if a.cmd == "hosted":  # files and, with --go, the vendors: no store
        from . import hosted

        try:
            return hosted.main(a)
        except (hosted.HostedError, hosted.measure.MeasureError, OSError) as e:
            print(f"minipeek hosted: {e}", file=sys.stderr)
            return 2
    if a.cmd == "preflight":  # files and, when reachable, Mixpeek's own validator: no store
        from . import preflight

        try:
            return preflight.main(a)
        except (preflight.PreflightError, OSError) as e:
            print(f"minipeek preflight: {e}", file=sys.stderr)
            return 2
    if a.cmd in ("ledger", "key"):  # the held-out ledger and answer-key tools: files only, no store
        from . import ledger

        try:
            return ledger.main(a)
        except (ledger.LedgerError, ledger.measure.MeasureError) as e:
            print(f"minipeek {a.cmd}: {e}", file=sys.stderr)
            return 2
    if a.cmd == "judge":  # prediction files any code made: the store's state tables and trial log only
        from . import verdict_files

        return verdict_files.main(a)
    if a.cmd == "choose":  # needs the store's state tables and trial log, not the service
        from . import choose

        return choose.main(a)
    if a.cmd == "facts":  # needs no store
        from . import facts

        try:
            key, digests = facts.key(a.files, a.dataset, a.version, a.heldout)
        except (facts.FactsError, OSError, subprocess.SubprocessError) as e:
            ap.error(str(e))
        if os.path.exists(a.key):
            ap.error(f"{a.key} exists: a key is never rewritten, give the new one a new version")
        Path(a.key).write_text(yaml.safe_dump(key, sort_keys=False))
        Path(a.key + ".sources.json").write_text(json.dumps(digests, indent=1))
        print(json.dumps({"key": a.key, "objects": len(key["objects"]), "heldout": len(a.heldout or [])}))
        return 0
    if a.cmd == "watermark":  # needs no store

        from . import watermark as wm

        data = Path(a.image).read_bytes()
        if a.action == "embed":
            if not a.out or not a.payload:
                ap.error("watermark embed needs --out and --payload")
            Path(a.out).write_bytes(wm.embed(data, a.payload, a.model_type, a.encoding))
            print(f"  wrote {a.out}")
        else:
            print(json.dumps(wm.decode(data, a.model_type, a.encoding)))
        return 0
    if a.cmd is None:
        a = ap.parse_args(["up"] + (argv or sys.argv[1:]))

    if a.cmd == "up":
        import uvicorn

        from .server import create_app

        store = Store(a.home)
        if a.example:

            plugins.load()
            Service(store).apply_manifest((Path(__file__).parent / "examples" / "notes.manifest.yaml").read_text())
        url = f"http://{a.host}:{a.port}"
        if a.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"  warning: {a.host} is reachable from other machines, and minipeek has no auth: anyone who can reach "
                  "it can read and change your namespaces and run code_execution stages", file=sys.stderr)
        print(f"""
  minipeek {__version__}   store {store.root}

  UI        {url}/
  API       {url}/v1   (point a Mixpeek client here: base_url="{url}")
  OpenAPI   {url}/openapi.json   docs {url}/docs
  MCP       {defaults.get('mcp_clients.add_command')} --home {store.root} mcp
""", flush=True)
        uvicorn.run(create_app(store), host=a.host, port=a.port, log_level="warning", timeout_graceful_shutdown=3,
                    timeout_keep_alive=int(os.environ.get("MINIPEEK_KEEP_ALIVE_S", "75")))
        return 0

    if a.cmd == "annotate":
        from . import annotate

        try:
            task = annotate.load_task(a.task)
        except annotate.AnnotateError as e:
            ap.error(str(e))
        svc = Service(Store(a.home))
        if a.export is not None:
            out = a.export or task.get("key")
            if not out:
                ap.error("name the key: --export KEY.yaml, or key: in the task")
            if os.path.exists(out):
                ap.error(f"{out} exists: a key is never rewritten, give the new one a new version")
            try:
                key, side = annotate.key(svc, task)
            except (annotate.AnnotateError, ApiError) as e:
                ap.error(str(e))
            Path(out).write_text(yaml.safe_dump(key, sort_keys=False, allow_unicode=True))
            Path(out + ".sources.json").write_text(json.dumps(side, indent=1))
            print(json.dumps({"key": out, "objects": len(key["objects"]), "unlabelled": len(side["unlabelled"]),
                              "heldout": len(key.get("heldout_ids") or []), "labelled_by": key["labelled_by"]}))
            return 0
        import uvicorn

        from .server import create_app

        os.environ["MINIPEEK_ANNOTATE_TASK"] = task["path"]
        if not task.get("source"):
            annotate.ensure_namespace(svc, task["namespace"])
        print(f"\n  label {task['dataset']} as {task['by']}:  http://{a.host}:{a.port}/ui/annotate\n"
              f"  then:  minipeek annotate {a.task} --export KEY.yaml\n", flush=True)
        uvicorn.run(create_app(svc.store), host=a.host, port=a.port, log_level="warning", timeout_graceful_shutdown=3)
        return 0
    if a.cmd == "serve":
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(Store(a.home)), host=a.host, port=a.port,
                    log_level=os.environ.get("MINIPEEK_LOG_LEVEL", "warning"), timeout_graceful_shutdown=3,
                    # an idle connection stays open longer than uvicorn's 5 s default: a client reusing a pooled
                    # connection as the server closes it gets a reset (httpx.ReadError), which a slow host (CI at nice
                    # 19, a batch thread busy) made frequent in Mixpeek's staging job, 12-09
                    timeout_keep_alive=int(os.environ.get("MINIPEEK_KEEP_ALIVE_S", "75")))
        return 0
    if a.cmd == "mcp":
        from .mcp import serve

        serve(Store(a.home))
        return 0
    if a.cmd == "inspect":  # needs only the store
        return _inspect(Store(a.home), a)
    plugins.load()
    svc = Service(Store(a.home))
    try:
        if a.cmd == "apply":
            text = _read_manifest(a.manifest)
            if a.seed_folder:
                text = _seeded(text, a.seed_folder)
            r = svc.apply_manifest(text, mode=a.mode, dry_run=a.dry_run, params=_kv(a.param))
            for x in r["resources"]:
                print(f"{x['status']:>12}  {x['resource_type']:<11} {x['name']}" + (f"  ({x['error']})" if x.get("error") else ""))
            for b in r["seed_batches"]:
                print(f"{'seeded':>12}  {b['bucket']}: {b['status']} {json.dumps(b['documents_written'])}"
                      + (f" errors: {json.dumps(b['errors'])}" if b.get("errors") else ""))
            for w in r["warnings"]:
                print("     warning ", w)
            return 0 if r["success"] else 1
        if a.cmd == "tree":
            for line in tree_lines(svc.ns(a.namespace)):
                print(line)
            return 0
        if a.cmd == "search":
            inputs = {"query": a.query} if a.query is not None else {}
            inputs.update(_kv(a.input))
            r = svc.execute(svc.ns(a.namespace), a.retriever, {"inputs": inputs, "limit": a.limit,
                                                                **({"settings": {"rollup": a.rollup}} if a.rollup else {})})
            for d in r["documents"]:
                keep = {k: v for k, v in d.items() if k not in ("_internal", "_evidence") and not isinstance(v, (list, dict))}
                print(json.dumps(keep, default=str) if a.json else json.dumps(keep, default=str)[:300])
            st = r["stage_statistics"]
            print(f"-- {len(r['documents'])} results in {st['total_duration_ms']} ms: " +
                  ", ".join(f"{k} {v['input_count']}->{v['output_count']}" for k, v in st["stages"].items()), file=sys.stderr)
            return 0
        if a.cmd == "ls":
            for ns in svc.store.namespaces():
                if a.namespace and a.namespace not in (ns.name, ns.id):
                    continue
                print(f"{ns.name} ({ns.id})")
                for b in ns.list("buckets"):
                    print(f"  bucket     {b['bucket_name']}: {len(ns.rows('buckets', b['bucket_id']))} objects")
                for c in ns.list("collections"):
                    fe = c.get("feature_extractor") or {}
                    print(f"  collection {c['collection_name']}: {len(ns.rows('collections', c['collection_id']))} documents "
                          f"({fe.get('feature_extractor_name')}@{fe.get('version', 'v1')})")
                for r in ns.list("retrievers"):
                    print(f"  retriever  {r['retriever_name']}: " + " -> ".join(s['stage_id'] for s in r['stages']))
                for t in ns.list("taxonomies"):
                    print(f"  taxonomy   {t['taxonomy_name']}")
                for cl in ns.list("clusters"):
                    print(f"  cluster    {cl['cluster_name']}")
            return 0
        if a.cmd == "export" and a.mvs:
            from .mvs_import import export

            ns = svc.ns(a.namespace)
            d = export(ns, svc.export_manifest(ns, seed=False), a.mvs)
            wal = sorted((d / "wal").iterdir())
            print(f"{d}  ({len(wal)} commits, {sum(f.stat().st_size for f in wal)} bytes)")
            return 0
        if a.cmd == "export":
            text = svc.export_manifest(svc.ns(a.namespace), seed=not a.no_seed)
            if a.out:
                open(a.out, "w").write(text)
            else:
                sys.stdout.write(text)
            return 0
        if a.cmd == "registry":
            from . import registry

            print(json.dumps(registry.find(a.query, kind=a.kind, max_size_mb=a.max_size_mb, commercial_only=a.commercial_only), indent=1))
            return 0
        if a.cmd == "push":
            from . import cloud

            say = (lambda s: None) if a.json else (lambda s: print(s, file=sys.stderr, flush=True))
            code, r = cloud.push(svc, a.namespace, a.api, target=a.target, documents=a.documents, dry_run=a.dry_run,
                                 mode=a.mode, email=a.email, accept_terms=a.accept_terms, template=a.template,
                                 wait=a.wait, max_usd=a.max_usd, queries_per_month=a.queries_per_month,
                                 accept_gaps=a.accept_gaps, verify=not a.no_verify, retriever=a.retriever,
                                 query=a.query, verify_timeout=a.verify_timeout, say=say)
            if a.json:
                print(json.dumps(r, indent=1, default=str))
            else:
                for g in next((s.get("gaps") or [] for s in r["steps"] if s["step"] == "check"), []):
                    print(f"  {'gap' if g['blocking'] else 'note'}  {g['where']}: {g['what']}. Fix: {g['fix']}.")
                for i, p in enumerate(r.get("person_must") or [], 1):
                    print(f"  person {i}. {p}")
                print(f"  {r['status']}" + (f": {r['next']}" if r.get("next") else "") +
                      (f"\n  rerun: {r['rerun']}" if r.get("rerun") else ""))
                for k, v in (r.get("reach") or {}).items():
                    print(f"  {k:<12} {v}")
            return code
        if a.cmd == "measure":
            return _measure(svc, a)
        if a.cmd == "publish":
            return _publish(svc, a)
        if a.cmd == "board":
            return _trials(svc, a)
        if a.cmd in ("eval", "tune"):
            from .evaluate import evaluate, tune

            ds = json.load(open(a.dataset))
            ns = svc.ns(a.namespace)
            if a.cmd == "eval":
                r = evaluate(svc, ns, a.retriever, ds, a.k, a.split)
                print(json.dumps({"overall": r["overall"], "families": r["families"]}, indent=1))
                return 0
            r = tune(svc, ns, a.retriever, ds, a.k, a.rounds, patience=a.patience, min_gain=a.min_gain)
            if a.out:
                json.dump(r, open(a.out, "w"), indent=1, default=str)
            if a.save_as and r["accepted"]:
                svc.create_retriever(ns, {**r["body"], "retriever_name": a.save_as,
                                          "description": f"{a.retriever}, tuned by minipeek ({r['picked']})"})
                print(f"saved as {a.save_as}; `minipeek export {a.namespace}` writes it into the manifest")
            print(json.dumps({k: r[k] for k in ("picked", "accepted", "heldout", "worse_families", "stopped")}, indent=1))
            return 0
        if a.cmd == "trial":
            from .experiments import ExtractorTrial

            changes = a.change or a.namespaces
            if len(set(a.namespaces)) != len(a.namespaces) or len(changes) != len(a.namespaces) or len(changes) < 2:
                ap.error("supply distinct namespaces, baseline first, with one --change each or no --change")
            try:
                data = json.loads(a.dataset.read_text())
                for n in a.namespaces:
                    svc.ns(n).get("retrievers", a.retriever)
                a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
                trial = ExtractorTrial(svc, a.out, a.goal or data["dataset_name"], a.retriever, data,
                                       minimum=a.minimum, k=a.k, metric=a.metric)
                for n, change in zip(a.namespaces, changes):
                    trial.score(n, change)
                winner = trial.confirm()
                result = {k: trial.report[k] for k in ("id", "winner", "accepted", "decision", "winner_score")}
                if a.register and winner:
                    from .registration import register

                    result["registry"] = register(trial, a.register, api=a.api)
                print(json.dumps(result, indent=1))
                return 2 if a.register and not winner else 0
            except (ValueError, OSError, KeyError) as e:
                ap.error(str(e))
        if a.cmd == "import-mvs":
            from .mvs_import import import_dataset

            print(json.dumps(import_dataset(a.dir, a.api, target=a.target, manifest=a.manifest, namespace=a.namespace), indent=1))
            return 0
        if a.cmd == "train":
            from . import train

            ns = svc.ns(a.namespace)
            csv = lambda v: [x for x in (v or "").split(",") if x]  # noqa: E731
            promote = None
            if a.spec:  # R9: the whole run from one file; a flag on the command line wins over the file
                import yaml as _yaml

                spec = _yaml.safe_load(open(a.spec)) or {}
                promote = spec.pop("promote", None)
                given = {x.lstrip("-").split("=")[0].replace("-", "_") for x in (argv or sys.argv[1:]) if x.startswith("--")}
                for k, v in spec.items():
                    if not hasattr(a, k):
                        print(f"train --spec: unknown option {k!r}", file=sys.stderr)
                        return 2
                    if k in given:
                        continue
                    if k == "keys" and isinstance(v, dict):
                        v = json.dumps(v)
                    elif isinstance(v, list) and k not in ("teacher",):
                        v = ",".join(map(str, v))
                    setattr(a, k, v)
            if a.flag:
                if not (a.rank and (a.gold or a.gold_dataset)
                        and (a.teacher or a.teacher_dataset or a.train_on == "human")):
                    print("train --flag needs --rank, --gold or --gold-dataset, and --teacher NAME=FILE or "
                          "--teacher-dataset (unless --train-on human)", file=sys.stderr)
                    return 2
                cites = {}
                teachers = {n: train.load_answers(f) for n, f in (t.split("=", 1) for t in a.teacher)}
                if a.teacher_dataset:
                    tds = (train.fetch_dataset(a.dataset_api, a.teacher_dataset, a.dataset_namespace) if a.dataset_api
                           else a.teacher_dataset)
                    tl = train.labels_from_dataset(ns, tds, id_field=a.id_field, key_field=a.key_field,
                                                   sources=csv(a.teacher_sources) or None)
                    teachers.update(tl["answers"])
                    cites["teacher_dataset"] = tl["cite"]
                if a.gold_dataset:
                    gds = (train.fetch_dataset(a.dataset_api, a.gold_dataset, a.dataset_namespace) if a.dataset_api
                           else a.gold_dataset)
                    gl = train.labels_from_dataset(ns, gds, id_field=a.id_field, key_field=a.key_field)
                    gold = gl["gold"]
                    cites["gold_dataset"] = gl["cite"]
                else:
                    gold = {k: set(v) for k, v in json.load(open(a.gold)).items()}
                given = {k: set(v) for k, v in json.load(open(a.given)).items()} if a.given else None
                keys = a.keys
                if keys and keys.lstrip().startswith("{") and keys.rstrip().endswith("}") and ":" in keys:
                    keys = json.loads(keys)  # {prefix: field}; a template like '{prefix}_vids' has no colon
                rec = train.flag_run(svc, ns, a.target, rank=a.rank, signals=csv(a.signals), rerankers=csv(a.rerankers),
                                     fields=csv(a.fields), matches=[m.split("=", 1) for m in csv(a.matches)],
                                     keys=keys, teachers=teachers, gold=gold, given=given, id_field=a.id_field,
                                     train_on=a.train_on, score_on=a.score_on, min_overlap=a.min_overlap,
                                     unjudged=a.unjudged, teacher_weight=a.teacher_weight, cites=cites,
                                     eval_retriever=a.eval_retriever, eval_dataset=a.eval_dataset)
            else:
                if not (a.dataset and a.unlabelled and a.criteria):
                    print("train needs --dataset, --unlabelled and --criteria (or --flag)", file=sys.stderr)
                    return 2

                from .judge import Judge

                judge = Judge(a.criteria, a.criteria, {}, Path(svc.store.root) / "judge")
                rec = train.run(svc, ns, a.target, json.load(open(a.dataset)), json.load(open(a.unlabelled)), judge,
                                k=a.teacher_k, field=a.field, reranker=not a.no_reranker)
            if promote and not rec.get("error"):
                rec["promotion"] = train.promote(svc, ns, rec["training_run_id"], promote["retriever"],
                                                 float(promote["bar"]), promote.get("stage") or "shadow")
            print(json.dumps(rec, default=str))
            return 0 if not rec.get("error") else 1
        if a.cmd == "simulate":
            from . import simulate

            qs = json.load(open(a.questions))
            judge = None
            if a.judge:

                from .judge import Judge

                judge = Judge(a.judge, a.judge, {}, Path(svc.store.root) / "judge")
            print(json.dumps(simulate.run(svc, svc.ns(a.namespace), a.retriever, qs, a.k, a.field, a.annotate, judge)))
            return 0
        if a.cmd == "import-signals":
            from . import signals

            kw = {"relevance_field": a.relevance_field, "min_interactions": a.min_interactions}
            if a.into:
                from .simulate import import_rows

                text = open(a.source).read().strip()
                rows = json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
                print(json.dumps({**import_rows(svc.ns(a.into), rows), "into": a.into}))
                return 0
            if a.source.startswith("local:"):
                ex, rep = signals.from_namespace(svc.ns(a.source[len("local:"):]), **kw)
            elif a.source.startswith("mixpeek://"):
                ex, rep = signals.from_api(a.api, a.source[len("mixpeek://"):], **kw)
            else:
                ex, rep = signals.from_mvs(a.source, a.namespace, **kw)
            open(a.out, "w").write(json.dumps(ex, indent=1))
            print(json.dumps({**rep, "out": a.out}, indent=1))
            return 0
        if a.cmd == "explore":
            from .explore import explore, summary

            from .explore import load_examples

            ex = list(a.example) + (load_examples(a.examples, a.samples) or [] if a.examples else [])
            print(summary(explore(svc, a.goal, a.samples if len(a.samples) > 1 else a.samples[0], ex or None, a.name,
                                  criteria=a.criteria, mixpeek_api=a.confirm_on)))
            return 0
        if a.cmd == "sql":
            if a.postgres:
                from .sql import postgres

                info = postgres(svc.store, port=a.port, rebuild=a.rebuild)
                print(f"  PostgreSQL   {info['dsn']}   (read only; container {info['container']})")
                for name, schema in sorted(info["schemas"].items()):
                    print(f"  {name:<28} schema {schema}")
                print("  Every collection is a view in its namespace's schema; SELECT * FROM mvs.columns describes them.")
                print("  Trino, ClickHouse, DuckDB and postgres_fdw connect the same way: mvs-format docs/sql/.")
                return 0
            if a.parquet and a.namespace:
                from .sql import to_parquet

                for t, rows in to_parquet(svc.ns(a.namespace), a.parquet).items():
                    print(f"  {a.parquet}/{t}.parquet  {rows} rows")
                return 0
            if not (a.namespace and a.query):
                print("minipeek sql NAMESPACE QUERY, or minipeek sql --postgres", file=sys.stderr)
                return 2
            from .sql import query

            print(query(svc.ns(a.namespace), a.query))
            return 0
    except ApiError as e:
        print(f"error {e.status}: {e.message}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
