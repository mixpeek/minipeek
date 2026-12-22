"""The harness for a coding agent that writes an extractor: the agent writes the code, minipeek keeps the measurement.

    minipeek author init WS --goal "one piece per shot" --key KEY.yaml [--record FOLDER] [--baseline FOLDER]
    minipeek author trial WS                     # run the record on the tuning objects, score it, keep the trial
    minipeek author run WS --agent NAME|"CMD {prompt_file}" [--rounds 8] [--minutes 60] [--patience 3]
    minipeek author choose WS --margin 0.02      # the authored record against the baseline, held-out read once
    minipeek author status WS

Any coding agent can be the author: one named in contract/local.json (agents), or a command of your own. It edits WS/record
(plugin.yaml and run.py, and any other file it wants). The code has no limit: any library, model, LLM call, program or
chain of steps, as long as `run(item, params)` answers the pieces for one object. What the harness holds is the
measurement:

- The record runs in its own environment, made from its requirements.lock (or the `requires` list in plugin.yaml) and
  nothing else, so what it needs is declared and pinned. Each object runs under the record's timeout.
- The workspace holds the tuning objects only: their media under WS/media and their answers in WS/answers.tuning.yaml.
  The held-out objects, their answers and their scores stay out of it, and no command the agent is given reads them.
  The full key lives outside the workspace; run the agent in a sandbox that cannot read it for a seal that does not
  rely on the agent keeping to its tools.
- `author trial` scores on the tuning split only and keeps every trial on the board (`minipeek board`), with what was
  missed: each object's score, the answers it got wrong, what raised, and what each declared step said on the objects
  it missed. WS/LAST.md is that report in words, for the agent's next round.
- `author choose` runs `minipeek choose` with the authored record and the baseline record as the two candidates: the
  held-out objects are read once, and the record is kept only when it beats the baseline there by the margin declared
  before the first trial. That writes choice.json into the record, which `minipeek publish` requires.

Declared steps (optional). A record may list its steps in plugin.yaml, each with the forms it reads and writes:

    steps:
      - {name: candidates, reads: {video: video}, writes: {times: seconds_list}, methods: [histogram, edges], method: histogram}
      - {name: verify, reads: {times: seconds_list}, writes: {cuts: seconds_list}}

run.py says what each step made with `trace(name, value)` and which method to use with `method(params, name)`, both
from the module `minipeek_steps` the harness provides:

    from minipeek_steps import trace, method
    def run(item, params):
        times = candidates(item["path"], method(params, "candidates"))
        trace("candidates", times)
        ...

The report then shows each step's output on the objects that missed, so the agent (or a person) sees which step lost
an answer, and a candidate may swap one step's method with params {"steps": {"candidates": "edges"}}. It is still one
extractor: Mixpeek sees one record, one plugin.yaml, one run.py.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from . import measure, trials
from . import tune_extractor as te

# The harness's own record of a workspace (goal, key path, rounds, trials) lives in minipeek's store, outside the
# workspace: it names the full key, and an agent reads every file in its workspace.
def agents() -> dict[str, list[str]]:
    """The coding agents known by name, as data (contract/local.json, agents): each one's command for one round."""
    from . import defaults

    return {k: v for k, v in (defaults.get("agents") or {}).items() if not k.startswith("_")}
STUB = '''"""{goal}"""


def run(item, params):
    """item: {{"path": the media file, "id": its id}}. Answer a list of pieces, e.g. [{{"start": 0.0, "end": 2.5}}]."""
    return []
'''


class AuthorError(ValueError):
    pass


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- the record and its steps -------------------------------------------------------------------------------------
def load_record(folder: str | Path) -> dict:
    f = Path(folder) / "plugin.yaml"
    if not f.is_file() or not (Path(folder) / "run.py").is_file():
        raise AuthorError(f"{folder} is no record: it needs plugin.yaml and run.py")
    try:
        rec = yaml.safe_load(f.read_text()) or {}
    except yaml.YAMLError as e:
        raise AuthorError(f"{f}: {str(e).splitlines()[0]}") from None
    if not isinstance(rec, dict):
        raise AuthorError(f"{f} is not a mapping")
    check_steps(rec)
    return rec


def check_steps(rec: dict) -> list[dict]:
    """The record's declared steps, checked: each has a unique name, reads and writes are {key: form}, and a default
    method is one of its methods."""
    steps = rec.get("steps") or []
    if not isinstance(steps, list):
        raise AuthorError("steps is a list")
    seen = set()
    for s in steps:
        if not isinstance(s, dict) or not s.get("name"):
            raise AuthorError("each step is a mapping with a name")
        if s["name"] in seen:
            raise AuthorError(f"two steps are named {s['name']}")
        seen.add(s["name"])
        for side in ("reads", "writes"):
            v = s.get(side, {})
            if not isinstance(v, dict) or any(not isinstance(t, str) for t in v.values()):
                raise AuthorError(f"step {s['name']}: {side} is {{key: form}}")
        ms = s.get("methods")
        if ms is not None and (not isinstance(ms, list) or not ms):
            raise AuthorError(f"step {s['name']}: methods is a non-empty list")
        if s.get("method") is not None and ms and s["method"] not in ms:
            raise AuthorError(f"step {s['name']}: method {s['method']} is not one of its methods")
    return steps


def requirements(folder: str | Path, rec: dict) -> list[str]:
    """What the record's environment holds: requirements.lock when there is one, else plugin.yaml's requires."""
    lock = Path(folder) / "requirements.lock"
    if lock.is_file():
        out = []
        for ln in lock.read_text().splitlines():  # pip's lock format: "name==version \" then "--hash=..." lines
            ln = ln.split("#", 1)[0].strip().rstrip("\\").strip()
            if ln and not ln.startswith("-"):
                out.append(ln)
        return sorted(out)
    req = rec.get("requires") or rec.get("requirements") or []
    if not isinstance(req, list):
        raise AuthorError("requires is a list of packages")
    return sorted(str(r) for r in req)


_WORKER = r'''
import importlib.util, json, sys, traceback, types
steps = types.ModuleType("minipeek_steps")
_trace = {}
_defaults = json.loads(sys.argv[2])
def trace(name, value):
    _trace[str(name)] = value
def method(params, name, default=None):
    chosen = ((params or {}).get("steps") or {}).get(name)
    return chosen if chosen is not None else _defaults.get(name, default)
steps.trace, steps.method = trace, method
sys.modules["minipeek_steps"] = steps
spec = importlib.util.spec_from_file_location("record_run", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0])
out = sys.stdout
sys.stdout = sys.stderr          # what the record prints goes to the log, never into the answers
try:
    spec.loader.exec_module(mod)
except BaseException as e:
    out.write(json.dumps({"fatal": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}) + "\n"); out.flush()
    sys.exit(0)
out.write(json.dumps({"ready": True}) + "\n"); out.flush()
for line in sys.stdin:
    req = json.loads(line)
    _trace.clear()
    try:
        pieces = mod.run(req["item"], req["params"])
        out.write(json.dumps({"pieces": pieces, "steps": dict(_trace)}, default=str) + "\n")
    except BaseException as e:
        out.write(json.dumps({"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:],
                              "steps": dict(_trace)}, default=str) + "\n")
    out.flush()
'''


class RecordRunner:
    """A record's run(item, params), called in its own environment in a separate process. Calling it answers the
    pieces, or raises what the record raised. `steps[object id]` keeps what each declared step traced."""

    def __init__(self, folder: str | Path, log: str | Path | None = None):
        self.folder = Path(folder).resolve()
        self.rec = load_record(self.folder)
        self.name = f"{self.rec.get('name') or self.folder.name}@{self.rec['version']}" if self.rec.get("version") else str(self.rec.get("name") or self.folder.name)
        self.timeout = float((self.rec.get("resources") or {}).get("timeout_s") or 600)
        self.defaults = {s["name"]: s.get("method") for s in check_steps(self.rec) if s.get("method") is not None}
        self.steps: dict[str, dict] = {}
        self.log = Path(log) if log else None
        self._p = None
        self._lock = threading.Lock()

    def python(self) -> str:
        from .cards import CardError, environment
        try:
            return environment({"requirements": requirements(self.folder, self.rec), "tools": self.rec.get("tools") or []})
        except CardError as e:
            raise AuthorError(f"{self.name}: {e}") from None

    def _start(self):
        err = open(self.log, "a") if self.log else subprocess.DEVNULL
        self._p = subprocess.Popen([self.python(), "-c", _WORKER, str(self.folder / "run.py"), json.dumps(self.defaults)],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                                   cwd=str(self.folder), env={**os.environ, "PYTHONNOUSERSITE": "1"})
        first = self._read(120)
        if "fatal" in first:
            self.close()
            raise AuthorError(f"{self.name}: run.py does not load: {first['fatal']}")

    def _read(self, timeout: float) -> dict:
        box: list = []
        t = threading.Thread(target=lambda: box.append(self._p.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not box:
            self.close()
            raise TimeoutError(f"no answer in {timeout:.0f} s (the record's timeout_s)")
        if not box[0]:
            code = self._p.poll()
            self._p = None
            raise RuntimeError(f"the record's process ended (exit {code})")
        return json.loads(box[0])

    def __call__(self, item: dict, params: dict) -> Any:
        with self._lock:
            if self._p is None or self._p.poll() is not None:
                self._start()
            self._p.stdin.write(json.dumps({"item": item, "params": params}, default=str) + "\n")
            self._p.stdin.flush()
            got = self._read(self.timeout)
        oid = str(item.get("id"))
        self.steps[oid] = got.get("steps") or {}
        if "error" in got:
            raise RuntimeError(got["error"])
        return got["pieces"]

    def close(self):
        if self._p is not None:
            try:
                self._p.kill()
            except OSError:
                pass
            self._p = None


# ---- the workspace ------------------------------------------------------------------------------------------------
def _state_file(ws: Path) -> Path:
    home = Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek")
    return home / "author" / (hashlib.sha256(str(Path(ws).resolve()).encode()).hexdigest()[:20] + ".json")


def _state(ws: Path) -> dict:
    f = _state_file(ws)
    if not f.is_file():
        raise AuthorError(f"{ws} is not an author workspace: run `minipeek author init` first")
    return json.loads(f.read_text())


def _save(ws: Path, st: dict) -> None:
    f = _state_file(ws)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, default=str) + "\n")
    tmp.replace(f)


def init(ws: str | Path, goal: str, key_path: str | Path, *, record: str | Path | None = None,
         baseline: str | Path | None = None, media: str | Path | None = None, name: str | None = None) -> dict:
    """Make a workspace: the record to edit, the tuning media and answers, and the goal. The held-out objects stay out."""
    ws, key_path = Path(ws).resolve(), Path(key_path).resolve()
    if _state_file(ws).exists():
        raise AuthorError(f"{ws} is already a workspace")
    key = measure.load_key(key_path)
    ids, held = measure.split_ids(key, "tuning"), measure.split_ids(key, "heldout")
    if not ids or not held:
        raise AuthorError("the key needs objects in both the tuning and the held-out split")
    every = te.media_of(media or f"{key_path}.sources.json")
    if lost := [i for i in ids + held if i not in every]:
        raise AuthorError(f"no media for {len(lost)} object(s): {', '.join(lost[:5])}")
    if baseline:
        load_record(baseline)
    ws.mkdir(parents=True, exist_ok=True)
    rec_dir = ws / "record"
    if record:
        load_record(record)
        shutil.copytree(record, rec_dir, ignore=shutil.ignore_patterns("choice.json", "__pycache__", "score.yaml"))
    else:
        rec_dir.mkdir()
        (rec_dir / "plugin.yaml").write_text(yaml.safe_dump(
            {"name": name or "authored_extractor", "version": "v1", "visibility": "private", "description": goal,
             "reads": {"video": "video"}, "writes": {}, "pieces": True, "code": "run.py", "requires": [],
             "resources": {"cpus": 1, "memory_gb": 2, "timeout_s": 600}}, sort_keys=False))
        (rec_dir / "run.py").write_text(STUB.format(goal=goal.replace('"""', "'")))
    md = ws / "media"
    md.mkdir()
    for i in ids:
        entry = every[i]
        if isinstance(entry, dict):  # a record that reads fields: the object's fields, and its file when it has one
            (md / f"{i}.json").write_text(json.dumps({k: v for k, v in entry.items() if k != "path"}, indent=1))
            if entry.get("path"):
                src = Path(entry["path"])
                (md / f"{i}{src.suffix}").symlink_to(src.resolve())
            continue
        src = Path(entry)
        (md / f"{i}{src.suffix}").symlink_to(src.resolve())
    answers = {k: key[k] for k in ("dataset", "version", "truth", "measures", "primary", "iou", "tolerance_s",
                                   "number_tolerance", "allow_overlap") if k in key}
    answers["objects"] = {i: key["objects"][i] for i in ids}
    (ws / "answers.tuning.yaml").write_text(yaml.safe_dump(answers, sort_keys=False))
    st = {"goal": goal, "key": str(key_path), "media": str(Path(media).resolve()) if media else None,
          "baseline": str(Path(baseline).resolve()) if baseline else None, "created": _now(),
          "tuning": ids, "heldout_count": len(held), "trials": [], "rounds": []}
    _save(ws, st)
    (ws / "GOAL.md").write_text(brief(ws, st, key))
    return st


def brief(ws: Path, st: dict, key: dict) -> str:
    """What the agent is told: the goal, the contract and the rules of the measurement."""
    primary = key.get("primary") or next(m for m in key["measures"] if m not in measure.LOWER)
    return f"""# Goal

{st['goal']}

## What you edit

`record/` is one extractor. `record/run.py` defines `run(item, params)`: item is {{"path": a media file, "id": its id}},
or, for an object given by its fields, those fields with its id (media/<id>.json shows them), and it answers a list of pieces, each a dict. A piece with start and end (seconds) is a span; any other key is a value.
Write any code you like: models, libraries, programs, LLM calls, a chain of several steps. Declare every package in
`record/plugin.yaml` under `requires` (or pin them in `record/requirements.lock`) and every program under `tools`;
the record runs in an environment holding only those. Optional: list your steps in plugin.yaml (`steps:`, each with a
name, the forms it reads and writes, and its methods) and call `trace(name, value)` / `method(params, name)` from
`minipeek_steps`, and the report shows each step's output where you missed.

## How you are measured

- `minipeek author trial {ws}` runs the record on the {len(st['tuning'])} tuning objects in `media/`, scores it on
  `{primary}` against `answers.tuning.yaml`, keeps the trial on the board and writes `LAST.md`: the score, what each
  object missed, and what raised. Run it as often as you like.
- {st['heldout_count']} more objects are held out. You never see them or their score. When you are done, the owner
  runs `minipeek author choose`, which scores your record and the baseline on them once.
- Do not hard-code answers for the tuning objects: the held-out objects are different files, and code that only
  remembers the tuning answers loses there.
"""


def misses(key: dict, oid: str, pred: dict | None) -> dict:
    """What one object got wrong, in the key's own terms: cuts missed and extra, values wrong, text."""
    o, p = key["objects"][oid], pred or {}
    out: dict = {}
    if o.get("spans") is not None:
        tol = float(key.get("tolerance_s", 0.5))
        want, got = measure.cuts(o["spans"]), measure.cuts(p.get("spans") or [])
        free, missed = list(got), []
        for w in want:
            near = min(free, key=lambda g: abs(g - w), default=None)
            if near is not None and abs(near - w) <= tol:
                free.remove(near)
            else:
                missed.append(round(w, 3))
        out.update(cuts_expected=len(want), cuts_found=len(got), missed_cuts=missed,
                   extra_cuts=[round(x, 3) for x in free])
    if o.get("values"):
        wrong = {k: {"want": v, "got": (p.get("values") or {}).get(k)} for k, v in o["values"].items()
                 if (p.get("values") or {}).get(k) != v}
        if wrong:
            out["wrong_values"] = wrong
    return out


def trial(ws: str | Path, root: str | Path, *, params: dict | None = None, note: str = "") -> dict:
    """Run the workspace's record on the tuning objects, score it, keep the trial and write LAST.md."""
    from .choose import code_hash

    ws = Path(ws).resolve()
    st = _state(ws)
    key = measure.load_key(st["key"])
    every = te.media_of(st["media"] or f"{st['key']}.sources.json")
    ids = measure.split_ids(key, "tuning")
    runner = RecordRunner(ws / "record", log=ws / "record.log")
    code = code_hash(ws / "record")
    t0 = time.monotonic()
    try:
        runner._start()  # a record that does not load stops here, by name, before any object is tried
        got = te.score_params(runner, key, {i: every[i] for i in ids}, ids, dict(params or {}), root,
                              name=runner.name, split="tuning", held=set(measure.split_ids(key, "heldout")),
                              tags={"author": str(ws), "code_hash": code, "note": note})
    finally:
        runner.close()
    r = got["result"]
    primary = key.get("primary") or next(m for m in key["measures"] if m not in measure.LOWER)
    objs = {}
    for i in ids:
        miss = misses(key, i, got["predictions"].get(i))
        if i in got["errors"]:
            miss["error"] = got["errors"][i]
        if r:
            miss["score"] = r["per_object"].get(i, {}).get(primary)
        if (miss.get("missed_cuts") or miss.get("extra_cuts") or miss.get("wrong_values") or "error" in miss) and runner.steps.get(i):
            miss["steps"] = runner.steps[i]
        objs[i] = miss
    n = len(st["trials"]) + 1
    snap = ws / ".trials" / f"{n:03d}"
    shutil.copytree(ws / "record", snap, ignore=shutil.ignore_patterns("__pycache__", "choice.json"))
    rec = {"n": n, "at": _now(), "code_hash": code, "params": params or {}, "metric": primary,
           "score": got["score"](primary), "measures": r and r["measures"], "board": got["board"],
           "errors": len(got["errors"]), "seconds_per_object": round(got["seconds"], 3),
           "wall_s": round(time.monotonic() - t0, 1), "objects": objs, "snapshot": str(snap)}
    (ws / ".trials" / f"{n:03d}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    st["trials"].append({k: rec[k] for k in ("n", "at", "code_hash", "score", "board", "errors", "snapshot")})
    _save(ws, st)
    (ws / "LAST.md").write_text(report(rec, st))
    return rec


def report(rec: dict, st: dict) -> str:
    best = max((t["score"] for t in st["trials"] if t["score"] is not None), default=None)
    lines = [f"# Trial {rec['n']} on the tuning objects", "",
             f"{rec['metric']}: {rec['score']} (best so far {best}); errors: {rec['errors']} object(s); "
             f"{rec['seconds_per_object']} s per object", ""]
    if rec["measures"]:
        lines += ["All measures: " + ", ".join(f"{k} {v}" for k, v in rec["measures"].items()), ""]
    wrong = lambda o: ("error" in o or o.get("missed_cuts") or o.get("extra_cuts") or o.get("wrong_values")  # noqa: E731
                       or (o.get("score") is not None and o["score"] < 1))
    bad = sorted(((i, o) for i, o in rec["objects"].items() if wrong(o)),
                 key=lambda x: (x[1].get("score") is not None, x[1].get("score") or 0))
    lines += ["## What was missed, worst first", ""]
    for i, o in bad[:25]:
        parts = [f"score {o.get('score')}"]
        if "error" in o:
            parts.append(f"raised {o['error']}")
        if o.get("missed_cuts"):
            parts.append(f"missed cuts at {o['missed_cuts']}")
        if o.get("extra_cuts"):
            parts.append(f"extra cuts at {o['extra_cuts']}")
        if o.get("wrong_values"):
            parts.append(f"wrong values {json.dumps(o['wrong_values'], default=str)}")
        lines.append(f"- {i}: " + "; ".join(parts))
        if o.get("steps"):
            lines.append(f"  steps: {json.dumps(o['steps'], default=str)[:600]}")
    if not bad:
        lines.append("Nothing: every tuning object is right.")
    return "\n".join(lines) + "\n"


# ---- the loop ------------------------------------------------------------------------------------------------------
def agent_command(agent: str, prompt: str, prompt_file: Path) -> list[str]:
    tmpl = agents().get(agent)
    if tmpl:
        if not shutil.which(tmpl[0]):
            raise AuthorError(f"{tmpl[0]} is not on PATH")
        store = os.environ.get("MINIPEEK_HOME") or str(Path.home() / ".minipeek")
        return [x.replace("{prompt}", prompt).replace("{store}", store) for x in tmpl]
    return [x.replace("{prompt_file}", str(prompt_file)) for x in shlex.split(agent)]


def round_prompt(ws: Path, st: dict, n: int) -> str:
    last = (ws / "LAST.md").read_text() if (ws / "LAST.md").exists() else "No trial yet."
    return (f"You are writing an extractor in {ws}. Read {ws}/GOAL.md first. This is round {n}. "
            f"Improve record/run.py (and plugin.yaml) so it scores higher on the tuning objects, then run "
            f"`minipeek author trial {ws}` to check, as often as you like. Stop when this round's change is done.\n\n"
            f"The last trial:\n\n{last}")


def run(ws: str | Path, root: str | Path, agent: str, *, rounds: int = 8, minutes: float | None = None,
        patience: int | None = 3, round_minutes: float = 30, min_gain: float = 0.0,
        say: Callable[[str], None] = lambda s: None) -> dict:
    """Rounds of: the agent edits the record, then the harness scores it. Stops after `rounds`, `minutes`, or
    `patience` rounds in a row that did not beat the best by more than `min_gain`."""
    ws = Path(ws).resolve()
    st = _state(ws)
    t0, streak = time.monotonic(), 0
    if not st["trials"]:
        trial(ws, root, note="start")
        st = _state(ws)
    best = max((t["score"] for t in st["trials"] if t["score"] is not None), default=None)
    say(f"start: best {best}")
    for k in range(1, rounds + 1):
        if minutes is not None and time.monotonic() - t0 >= minutes * 60:
            st["stop"] = f"minutes: {minutes}"
            break
        n = len(st["rounds"]) + 1
        prompt = round_prompt(ws, st, n)
        pf = ws / ".prompt.md"
        pf.write_text(prompt)
        cmd = agent_command(agent, prompt, pf)
        a0 = time.monotonic()
        with open(ws / f".agent-{n:03d}.log", "w") as log:
            try:
                p = subprocess.run(cmd, cwd=ws, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   timeout=round_minutes * 60)
                code = p.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        before = st["trials"][-1]["code_hash"] if st["trials"] else None
        from .choose import code_hash
        if code != 0 and code_hash(ws / "record") == before:  # the agent failed and changed nothing: stop, say why
            st["rounds"].append({"n": n, "agent": agent, "exit": code, "agent_s": round(time.monotonic() - a0, 1),
                                 "trial": None, "score": None, "improved": False})
            st["stop"] = f"the agent exited {code} without changing the record; see .agent-{n:03d}.log"
            _save(ws, st)
            say(st["stop"])
            break
        rec = trial(ws, root, note=f"round {n} by {agent}")
        st = _state(ws)
        improved = rec["score"] is not None and (best is None or rec["score"] > best + min_gain)
        st["rounds"].append({"n": n, "agent": agent, "exit": code, "agent_s": round(time.monotonic() - a0, 1),
                             "trial": rec["n"], "score": rec["score"], "improved": improved})
        _save(ws, st)
        say(f"round {n}: agent exit {code}, score {rec['score']} ({'better' if improved else 'not better'} than {best})")
        if improved:
            best, streak = rec["score"], 0
        else:
            streak += 1
            if patience is not None and streak >= patience:
                st["stop"] = f"patience: {patience} round(s) without a gain"
                break
    else:
        st["stop"] = f"rounds: {rounds}"
    _save(ws, st)
    return {"best": best, "rounds": len(st["rounds"]), "stop": st.get("stop"), "best_trial": best_trial(st)}


def best_trial(st: dict) -> dict | None:
    scored = [t for t in st["trials"] if t["score"] is not None and not t["errors"]]
    return max(scored, key=lambda t: (t["score"], -t["n"]), default=None)


def status(ws: str | Path) -> dict:
    ws = Path(ws).resolve()
    st = _state(ws)
    return {"goal": st["goal"], "trials": len(st["trials"]), "rounds": st["rounds"], "best": best_trial(st),
            "stop": st.get("stop"), "choice": st.get("choice")}


def choose(ws: str | Path, root: str | Path, margin: float, *, trial_n: int | None = None, minutes: float | None = None,
           say: Callable[[str], None] = lambda s: None) -> dict:
    """The authored record (its best trial, or `trial_n`) against the baseline record, through `minipeek choose`:
    held-out read once, kept only on a held-out win by the margin. The chosen version is copied back into record/
    with its choice.json."""
    from . import choose as ch

    ws = Path(ws).resolve()
    st = _state(ws)
    if not st.get("baseline"):
        raise AuthorError("the workspace has no baseline record: `author init --baseline FOLDER`")
    pick = next((t for t in st["trials"] if t["n"] == trial_n), None) if trial_n else best_trial(st)
    if not pick:
        raise AuthorError("no scored trial to choose from" if not trial_n else f"no trial {trial_n}")
    snap = Path(pick["snapshot"])
    authored, base = RecordRunner(snap, log=ws / "record.log"), RecordRunner(st["baseline"], log=ws / "baseline.log")
    try:
        cands = [{"name": f"authored-t{pick['n']}", "params": {}, "record": str(snap)}]
        bl = {"name": "baseline", "params": {}, "record": str(st["baseline"])}
        fns = {str(snap): (authored, ch.code_hash(snap)), str(st["baseline"]): (base, ch.code_hash(st["baseline"]))}
        final = ch.choose(authored, authored.name, fns[str(snap)][1], st["key"], cands, bl, margin, root,
                          media=st["media"], minutes=minutes, say=say, fns=fns)
    finally:
        authored.close()
        base.close()
    body = json.dumps(final, indent=1, default=str) + "\n"
    (snap / "choice.json").write_text(body)
    if final.get("promotable"):
        out = ws / "chosen"
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(snap, out)
    st["choice"] = {"trial": pick["n"], "outcome": final.get("outcome"), "promotable": final.get("promotable"),
                    "folder": str(ws / "chosen") if final.get("promotable") else str(snap), "at": _now()}
    _save(ws, st)
    return final


def main(a) -> int:
    from .store import Store

    root = Store(a.home).root
    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    try:
        if a.action == "init":
            if not (a.goal and a.key):
                raise AuthorError("init needs --goal and --key")
            out = init(a.ws, a.goal, a.key, record=a.record, baseline=a.baseline, media=a.media, name=a.name)
            out = {"workspace": str(Path(a.ws).resolve()), "tuning": len(out["tuning"]), "heldout": out["heldout_count"]}
        elif a.action == "trial":
            rec = trial(a.ws, root, params=json.loads(a.params) if a.params else None)
            print((Path(a.ws) / "LAST.md").read_text(), file=sys.stderr)
            out = {k: rec[k] for k in ("n", "score", "metric", "errors", "board", "code_hash")}
        elif a.action == "run":
            if not a.agent:
                raise AuthorError("run needs --agent")
            out = run(a.ws, root, a.agent, rounds=a.rounds, minutes=a.minutes, patience=a.patience,
                      round_minutes=a.round_minutes, say=say)
        elif a.action == "choose":
            if a.margin is None:
                raise AuthorError("choose needs --margin, declared before the held-out read")
            from .choose import line
            final = choose(a.ws, root, a.margin, trial_n=a.trial, say=say)
            print(line(final), file=sys.stderr)
            out = final
        else:
            out = status(a.ws)
    except (AuthorError, ValueError, OSError) as e:
        print(f"author: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, default=str))
    return 0
