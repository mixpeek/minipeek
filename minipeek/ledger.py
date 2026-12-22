"""The held-out ledger: one durable authority for final-test reads across homes and boxes.

A home's own `choices` table stops a second held-out read in that home. It cannot see another home, so a fresh home (or
a box) could read the same test set again. For coordinated runs, point every home that may read held-out at one ledger
directory (MINIPEEK_HELDOUT_LEDGER, or --ledger), kept by the coordinator:

    minipeek ledger register KEY --task T     the coordinator opens a task for this test set (once per task)
    minipeek judge SPEC.yaml                   reserves, scores, records; a second, different submission is refused
    minipeek ledger status KEY                 every task's state for this test set

Identities:
- the test set is the digest of its held-out objects and their answers (not the dataset name or version), so a renamed
  dataset, key version or extractor does not make an exposed test set blind again;
- the task is the coordinator's stable id, registered before any read; a read for an unregistered task is refused;
- the attempt is the digest of the frozen submission (prediction files, code digest, metric, margin).

A reservation is a file created with O_CREAT|O_EXCL and fsynced before scoring, so of two concurrent submissions
exactly one gets it, on one machine or on a shared filesystem with POSIX exclusive create (a local disk, NFSv3 or
later). The same attempt coming back (a retry, a crash before the result was written) resumes: it scores the same
frozen bytes and, once a result is stored, gets that stored result back. A different attempt is refused and named.

Candidate boxes need none of this: they run `minipeek key dev` (a development key with no held-out answers) and
`judge --no-heldout`. What a home without a ledger guarantees: one read per extractor name and key version in that
home's store, nothing across homes.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

from . import choose, measure

ENV = "MINIPEEK_HELDOUT_LEDGER"


class LedgerError(choose.ChooseError):
    pass


class Refused(LedgerError, choose.Refused):
    pass


def root(given: str | Path | None = None) -> Path | None:
    p = given or os.environ.get(ENV)
    return Path(p).expanduser() if p else None


def _canon(x) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str).encode()


def test_set_id(key: dict) -> str:
    """The held-out objects and their answers, as a digest: what a read exposes."""
    held = sorted(measure.split_ids(key, "heldout"))
    body = {i: {k: v for k, v in key["objects"][i].items()} for i in held}
    return "ts-" + hashlib.sha256(_canon(body)).hexdigest()[:24]


def attempt_id(parts: dict) -> str:
    return "at-" + hashlib.sha256(_canon(parts)).hexdigest()[:24]


def file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _task_name(task: str) -> str:
    t = str(task or "").strip()
    if not t or "/" in t or t.startswith("."):
        raise LedgerError(f"a task id is a non-empty name with no slash: {task!r}")
    return t


def _write_new(path: Path, rec: dict) -> bool:
    """Create path holding rec, only if it does not exist: True when this call created it."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "wb") as f:
        f.write(_canon(rec))
        f.flush()
        os.fsync(f.fileno())
    _sync_dir(path.parent)
    return True


def _replace(path: Path, rec: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}")
    with open(tmp, "wb") as f:
        f.write(_canon(rec))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _sync_dir(path.parent)


def _sync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _read(path: Path) -> dict | None:
    for _ in range(50):  # a creator writes right after the exclusive create; an empty file means it is mid-write
        try:
            b = path.read_bytes()
        except FileNotFoundError:
            return None
        if b:
            return json.loads(b)
        time.sleep(0.02)
    raise LedgerError(f"{path} stayed empty: a reservation was created and never written; the coordinator decides it")


def register(ledger: Path, key: dict, task: str, note: str = "") -> dict:
    """Open a task for this test set. Registering it again is a no-op that returns the first registration."""
    ts = test_set_id(key)
    d = ledger / ts / "tasks"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"task": _task_name(task), "test_set": ts, "dataset": key["dataset"], "version": key["version"],
           "heldout": len(measure.split_ids(key, "heldout")), "registered_at": _now(), "note": note}
    p = d / f"{rec['task']}.json"
    _write_new(p, rec)
    return _read(p)


def reserve(ledger: Path, key: dict, task: str, attempt: str, who: dict | None = None) -> dict:
    """Reserve this task's one read of the test set for this attempt. Returns the ledger record: state reserved (score
    now, then call finish) or scored (return its stored result). Refuses another attempt and an unregistered task."""
    ts, task = test_set_id(key), _task_name(task)
    if not (ledger / ts / "tasks" / f"{task}.json").exists():
        raise Refused(f"task {task} is not registered for test set {ts} ({key['dataset']}@{key['version']}) in the "
                      f"ledger at {ledger}: the coordinator opens it with `minipeek ledger register`")
    d = ledger / ts / "reads"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{task}.json"
    mine = {"task": task, "test_set": ts, "attempt": attempt, "state": "reserved", "reserved_at": _now(),
            "by": {"host": socket.gethostname(), "pid": os.getpid(), **(who or {})}}
    if _write_new(p, mine):
        return mine
    first = _read(p)
    if first.get("attempt") != attempt:
        raise Refused(f"test set {ts} ({key['dataset']}@{key['version']}) was already {first.get('state')} for task "
                      f"{task} by attempt {first.get('attempt')} at {first.get('reserved_at')}; it is read once. A "
                      "renamed run, extractor or key version is the same test set: build a new one to look again")
    return first  # the same frozen attempt: resume (reserved) or the stored result (scored)


def finish(ledger: Path, key: dict, task: str, attempt: str, result: dict) -> dict:
    ts, task = test_set_id(key), _task_name(task)
    p = ledger / ts / "reads" / f"{task}.json"
    cur = _read(p)
    if not cur or cur.get("attempt") != attempt:
        raise LedgerError(f"the reservation for task {task} is not this attempt's ({attempt}); nothing was recorded")
    if cur.get("state") == "scored":
        return cur
    rec = {**cur, "state": "scored", "scored_at": _now(), "result": result}
    _replace(p, rec)
    return rec


def status(ledger: Path, key: dict) -> dict:
    ts = test_set_id(key)
    tasks = sorted(p.stem for p in (ledger / ts / "tasks").glob("*.json")) if (ledger / ts / "tasks").exists() else []
    reads = {p.stem: {k: v for k, v in (_read(p) or {}).items() if k != "result"}
             for p in sorted((ledger / ts / "reads").glob("*.json"))} if (ledger / ts / "reads").exists() else {}
    return {"test_set": ts, "dataset": key["dataset"], "version": key["version"], "tasks": tasks, "reads": reads}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def development_key(key: dict, official_sha: str) -> dict:
    """The key a candidate box gets: the tuning objects only, with a validation split of its own drawn from them by
    whole groups. The official held-out objects and answers are not in it."""
    tune = measure.split_ids(key, "tuning")
    out = {k: v for k, v in key.items() if k not in ("objects", "heldout_ids")}
    out["objects"] = {i: key["objects"][i] for i in tune}
    out["dataset"] = f"{key['dataset']}-dev"
    out["development_of"] = {"dataset": key["dataset"], "version": key["version"], "key_sha256": official_sha}
    return out


def summary(key: dict) -> dict:
    """What a key's split is: groups, folds with their independent groups, retired objects and the blind test."""
    fo = measure.folds(key)
    return {"dataset": key["dataset"], "version": key["version"],
            "independent_groups": len({measure.group_of(key, i) for i in key["objects"]}),
            "folds": {f: {"objects": len(ids), "groups": sorted({measure.group_of(key, i) for i in ids})}
                      for f, ids in fo.items()},
            "retired": measure.split_ids(key, "diagnostic"),
            "blind_test": None if measure.no_blind_test(key) else {
                "objects": len(measure.heldout_set(key)),
                "groups": len({measure.group_of(key, i) for i in measure.heldout_set(key)})}}


def add_parser(sub) -> None:
    p = sub.add_parser("ledger", help="the held-out ledger shared by coordinated runs: register a task, see a test set")
    s = p.add_subparsers(dest="ledger_cmd", required=True)
    for name, h in (("register", "open a task's one held-out read of this key's test set"),
                    ("status", "every task's state for this key's test set")):
        q = s.add_parser(name, help=h)
        q.add_argument("key")
        q.add_argument("--ledger", help=f"the ledger directory (default ${ENV})")
        if name == "register":
            q.add_argument("--task", required=True)
            q.add_argument("--note", default="")
    k = sub.add_parser("key", help="answer-key tools: `key dev` writes the development key a candidate box gets")
    ks = k.add_subparsers(dest="key_cmd", required=True)
    dv = ks.add_parser("dev", help="the tuning objects only, with their own validation split; no held-out answers")
    dv.add_argument("key")
    dv.add_argument("--out", required=True)
    sp = ks.add_parser("split", help="write a coordinator's split manifest (folds, retired, test, links) into a key, "
                                     "refused where they disagree")
    sp.add_argument("key")
    sp.add_argument("--manifest", required=True, help="JSON or YAML: folds (or development_folds) {name: {families, "
                                                      "objects or ads}}, retired, test, links")
    sp.add_argument("--link", action="append", default=None, help="families that are one group, comma-separated")
    sp.add_argument("--out", required=True)
    ck = ks.add_parser("check", help="a key's groups, folds and splits; with --fold and --train, whether those rows may "
                                     "train a model that scores that fold")
    ck.add_argument("key")
    ck.add_argument("--fold")
    ck.add_argument("--train", help="a file of object ids, one per line or a JSON list")


def main(a) -> int:
    import yaml

    if getattr(a, "key_cmd", None) == "split":
        man = yaml.safe_load(Path(a.manifest).read_text())
        links = [x.split(",") for x in a.link] if a.link else None
        out = measure.apply_split(yaml.safe_load(Path(a.key).read_text()), man, links)
        key = measure.load_key(out)  # every fold, group and link rule holds, or nothing is written
        Path(a.out).write_text(yaml.safe_dump(out, sort_keys=False))
        print(json.dumps(summary(key)))
        return 0
    if getattr(a, "key_cmd", None) == "check":
        key = measure.load_key(a.key)
        if a.train:
            raw = Path(a.train).read_text()
            ids = json.loads(raw) if raw.lstrip().startswith("[") else [x.strip() for x in raw.splitlines() if x.strip()]
            measure.check_training(key, a.fold, ids)
        print(json.dumps(summary(key), indent=1))
        return 0
    if getattr(a, "key_cmd", None) == "dev":
        raw = Path(a.key).read_bytes()
        key = measure.load_key(yaml.safe_load(raw))
        dev = development_key(key, hashlib.sha256(raw).hexdigest())
        measure.load_key(dev)  # its own split must hold too
        Path(a.out).write_text(yaml.safe_dump(dev, sort_keys=False))
        print(f"{a.out}: {len(dev['objects'])} development objects of {len(key['objects'])}; no held-out answers")
        return 0
    led = root(a.ledger)
    if led is None:
        print(f"minipeek ledger: name the ledger directory (--ledger or ${ENV})")
        return 2
    key = measure.load_key(a.key)
    if a.ledger_cmd == "register":
        led.mkdir(parents=True, exist_ok=True)
        print(json.dumps(register(led, key, a.task, a.note)))
    else:
        print(json.dumps(status(led, key), indent=1))
    return 0
