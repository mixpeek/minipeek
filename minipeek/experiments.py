"""Compare extraction pipelines in the same experiment store used by explore, the UI and MCP.

An experiment is a row experiment:<id> of the store's `experiments` state table (state.py). A work directory the
caller names keeps what is theirs: the frozen dataset, each candidate's manifest and trial.json."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from . import events, state
from .evaluate import evaluate, held_of


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _save(path: Path, data: dict) -> None:
    # A web client or an agent can be following the experiment while a worker writes it.
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(payload)
    os.replace(stream.name, path)


def _import(t, root: Path) -> None:
    """<store>/experiments/<id>.json, as an older minipeek kept them: imported once, each file renamed."""
    d = Path(root) / "experiments"
    files = sorted(d.glob("*.json"), key=lambda f: f.stat().st_mtime) if d.is_dir() else []
    rows = {}
    for f in files:
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        rows[f"experiment:{r.get('id') or f.stem}"] = r
    if rows:
        state.import_rows(t, rows)
        for f in files:
            state.mark_imported(f)


def table(root: str | Path):
    return state.table(root, "experiments", _import)


def put(root: str | Path, rec: dict, allow_nan: bool = True) -> dict:
    """Keep the experiment `rec` (its "id" names it), replacing what was kept under that id."""
    row = json.loads(json.dumps(rec, default=str, allow_nan=allow_nan))
    table(root).put({f"experiment:{row['id']}": row})
    return row


def get(root: str | Path, eid: str) -> dict | None:
    return table(root).get(f"experiment:{eid}")


def recent(root: str | Path) -> list[dict]:
    """Every experiment, the one written last first."""
    t = table(root)
    rows = t.rows("experiment:")
    return [rows[i] for i in sorted(rows, key=lambda i: t.commit_of(i) or 0, reverse=True)]


def passes(baseline: dict, candidate: dict, minimum: float, metric: str = "f2") -> bool:
    """Require strict improvement with no regressions on the same held-out cases."""
    before = {q["query_id"]: q[metric] for q in baseline["queries"]}
    after = {q["query_id"]: q[metric] for q in candidate["queries"]}
    score = candidate["overall"][metric]
    return (before.keys() == after.keys() and len(before) == len(baseline["queries"]) == len(candidate["queries"]) > 0
            and all(math.isfinite(v) for v in [score, *before.values(), *after.values()])
            and score >= minimum and score > baseline["overall"][metric] and all(after[q] >= before[q] for q in before))


class ExtractorTrial:
    """One frozen evaluation dataset and a sequence of candidate namespaces, baseline first.

    Use a fresh work directory. An experiment stores metrics, stable case IDs, changes and manifest hashes.
    Labels, query text, manifests and full push receipts stay in the work directory.
    """

    def __init__(self, svc, out: Path, goal: str, retriever: str, dataset: dict, *, minimum: float,
                 k: int = 1, metric: str = "f2"):
        if not 0 <= minimum <= 1 or metric not in ("f1", "f2", "precision", "recall", "ndcg10", "mrr") or k < 1:
            raise ValueError("set a supported score, minimum in [0, 1] and k >= 1")
        ids = [q["query_id"] for q in dataset["queries"]]
        if len(ids) < 2 or len(set(ids)) != len(ids) or not dataset.get("relevance_field"):
            raise ValueError("supply distinct query ids for tuning and held-out, and a stable relevance_field")
        held = held_of(dataset)
        if not held.issubset(ids):
            raise ValueError("heldout_ids must match the query ids and their types")
        frozen = json.dumps(dataset, sort_keys=True, indent=2, allow_nan=False) + "\n"
        self.svc, self.out, self.data = svc, Path(out), json.loads(frozen)
        self.out.mkdir(exist_ok=True, parents=True)
        with (self.out / "dataset.json").open("x") as f:
            f.write(frozen)
        self.root = svc.store.root
        self.id = f"extractor-{os.urandom(6).hex()}"
        self.report = {"id": self.id, "goal": goal, "kind": "extractor", "created_at": _now(),
                       "dataset_sha256": digest(frozen), "dataset_name": dataset["dataset_name"],
                       "queries": len(ids), "heldout_count": len(held),
                       "metric": metric, "k": k, "minimum": minimum, "retriever": retriever,
                       "candidates": {}, "accepted": False, "progress": []}
        self.save("Dataset", "complete")

    def save(self, phase: str, state: str, note: str = "", *, status: str = "running") -> None:
        """Record a transition, including a blocked stage or a decision to stop locally."""
        r = self.report
        r["status"] = status
        r["progress"].append({"phase": phase, "state": state, "at": _now(), "note": note})
        _save(self.out / "trial.json", r)
        # Never expose arbitrary Cloud response bodies through the experiment UI.
        visible = {k: v for k, v in r.items() if k not in ("plan", "push")}
        put(self.root, visible, allow_nan=False)

    def score(self, namespace: str, change: str) -> None:
        """Score a built namespace on the tuning fold. The first one is the baseline."""
        r = self.report
        if "decision" in r or r["status"] != "running":
            raise ValueError("this trial is closed")
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", namespace) or namespace in r["candidates"]:
            raise ValueError("supply a distinct namespace name")
        ns = self.svc.ns(namespace)
        # a stage or extractor that could not run leaves its collection short or empty, and the batch records why;
        # scoring that namespace would compare what failed to build (12-21: a missing template library tied two
        # candidates at 0.25), so refuse it before any score, naming the first error
        failed = [e for bt in (getattr(ns, "batches", None) or {}).values() for e in bt.get("errors") or []]
        if failed:
            self.save("Iterations", "failed", "build failed", status="failed")
            raise ValueError(f"{namespace} did not build: {len(failed)} error(s); first: {failed[0].get('error')}")
        text = self.svc.export_manifest(ns)
        with (self.out / f"{namespace}.yaml").open("x") as f:
            f.write(text)
        entry = {"change": change, "manifest_sha256": digest(text), "started": _now()}
        # A manifest pins the name and version. Also pin the bytes of any local YAML behind them.
        from .registration import fingerprints

        if hashes := fingerprints(text):
            entry["plugins"] = hashes
        r["candidates"][namespace] = entry
        self.save("Iterations", "running", change)
        try:
            entry["tuning"] = evaluate(self.svc, ns, r["retriever"], self.data, k=r["k"], split="tuning")
        except Exception as exc:
            entry["error"] = type(exc).__name__
            self.save("Iterations", "failed", entry["error"], status="failed")
            raise
        entry["finished"] = _now()
        events.emit("candidate", namespace, experiment=r["id"], retriever=r["retriever"], candidate=namespace,
                    round=len(r["candidates"]) - 1, manifest_sha256=entry["manifest_sha256"],
                    dataset_sha256=r["dataset_sha256"], **entry["tuning"]["overall"])
        self.save("Iterations", "complete", change)

    def confirm(self, *, deploy: bool = False) -> str | None:
        """Freeze the tuning winner. Compare it to the baseline once, on the held-out third."""
        r = self.report
        entries = r["candidates"]
        if len(entries) < 2 or "decision" in r or r["status"] != "running":
            raise ValueError("need a baseline and an alternative in an open trial")
        metric = r["metric"]
        baseline = next(iter(entries))
        best = max(entries, key=lambda n: entries[n]["tuning"]["overall"][metric])
        r["decision"] = "No tuning improvement"
        if best != baseline:
            self.save("Held-out", "running", best)
            try:
                for n in (baseline, best):
                    ns = self.svc.ns(n)
                    if digest(self.svc.export_manifest(ns)) != entries[n]["manifest_sha256"]:
                        raise ValueError("manifest changed after scoring")
                    entries[n]["heldout"] = evaluate(self.svc, ns, r["retriever"], self.data, k=r["k"], split="heldout")
            except Exception as exc:
                self.save("Held-out", "failed", type(exc).__name__, status="failed")
                raise
            r["accepted"] = passes(entries[baseline]["heldout"], entries[best]["heldout"], r["minimum"], metric)
            r["decision"] = "Quality checks passed" if r["accepted"] else "Required score or improvement missed, or a case regressed"
        r["winner"] = best if r["accepted"] else baseline
        r["namespace"] = r["winner"]
        r["winner_score"] = entries[r["winner"]].get("heldout", {}).get("overall")
        events.emit("decision", best, experiment=r["id"], retriever=r["retriever"], accepted=r["accepted"], picked=r["winner"])
        self.save("Held-out", "complete" if r["accepted"] else "stopped", r["decision"],
                  status=("running" if deploy else "local") if r["accepted"] else "kept baseline")
        return best if r["accepted"] else None


def save_progress(home: Path, run_id: str, goal: str, items: list[dict]) -> str:
    """Publish an atomic local progress snapshot for a set of extraction tasks in Experiments; returns its id.

    Each item has an id, name, status and optionally a blocker, an experiment id and a history of
    timestamped findings or scores. The caller owns its journal. Copy display fields only.
    """
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", run_id):
        raise ValueError("invalid run id")
    group = {}
    for task in items:
        if not task.get("id") or task["id"] in group or not task.get("status"):
            raise ValueError("each task needs a distinct id and status")
        row = {k: task[k] for k in ("name", "status", "blocker", "experiment") if task.get(k)}
        row["history"] = [{k: e[k] for k in ("at", "kind", "change", "metric", "before", "after", "basis", "run")
                           if e.get(k) is not None} for e in task.get("history", [])]
        group[task["id"]] = row
    eid = f"progress-{run_id}"
    now = _now()
    started = (get(home, eid) or {}).get("created_at") or now
    put(home, {"kind": "extractor", "metric": "progress", "id": eid, "status": "running"
               if any(t["status"] in ("running", "queued") for t in group.values()) else "stopped",
               "goal": goal, "created_at": started, "updated_at": now, "candidates": group}, allow_nan=False)
    return eid
