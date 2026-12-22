"""Search an extractor's parameters on the tuning split of an answer key, every trial on the board.

    minipeek tune-extractor RECORD_FOLDER --key KEY.yaml --space space.yaml [--trials 30] [--minutes 20] [--seed 0]
    minipeek tune-extractor --callable mymod:run --key KEY.yaml --space space.yaml [--media other.sources.json]
    minipeek tune-extractor RECORD_FOLDER --key KEY.yaml --candidates candidates.yaml [--patience 3 --min-gain 0.01]

The extractor is a record folder (plugin.yaml and run.py) whose `run(item, params)` returns the pieces for one object,
or any `module:function` with the same signature. The item is {"path": media path, "id": object id}. Each piece with a
start or end is a span ({start, end, label, text}); any other field is a value, and a piece with only text adds to the
object's text; a span's other fields are not scored. A function may also return the prediction itself, {spans, values, text}.

The space names each parameter, and `fixed` holds the ones that do not change:

    threshold: {type: float, low: 0.1, high: 0.9}
    window:    {type: int, low: 1, high: 16, log: true}
    method:    {type: categorical, choices: [energy, histogram]}
    fixed:     {fps: 4}

Instead of a space, `--candidates` takes an explicit list, tried in the order written. Each entry is a mapping of
params, or {name, params}. A top-level `fixed` may hold the params every candidate shares:

    fixed: {fps: 4}
    candidates:
      - {name: low, params: {threshold: 0.2}}
      - {threshold: 0.5}

`--patience N` stops after N trials in a row that each beat the best so far by `--min-gain` or less.

The search is Optuna's TPE when it is installed (pip install minipeek[tune]), else a seeded random search. Each trial
runs the function over the tuning objects only, scores them with measure.run(split="tuning") and keeps the result in
the trial log, so `minipeek board` shows every trial. The held-out objects are never run and their media is never read.
A function that raises on an object leaves that object without a prediction, which scores it as failed.

Tune prints the best parameters and the one command to confirm them on held-out. Run that once, after tuning.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from . import measure, trials

KINDS = ("float", "int", "categorical")


class TuneError(ValueError):
    pass


def load_space(source: str | Path | dict) -> tuple[dict, dict]:
    """(the parameters searched, the fixed ones) from a YAML or JSON file, checked."""
    raw = dict(source) if isinstance(source, dict) else yaml.safe_load(Path(source).read_text())
    if not isinstance(raw, dict) or not raw:
        raise TuneError("a space is a mapping of parameter name to {type, low, high} or {type: categorical, choices}")
    fixed = raw.pop("fixed", None) or {}
    if not isinstance(fixed, dict):
        raise TuneError("fixed is a mapping of parameter name to value")
    space = {}
    for name, spec in raw.items():
        if not isinstance(spec, dict) or spec.get("type") not in KINDS:
            raise TuneError(f"{name}: type is one of {', '.join(KINDS)}")
        if name in fixed:
            raise TuneError(f"{name} is both searched and fixed")
        if spec["type"] == "categorical":
            if extra := sorted(set(spec) - {"type", "choices"}):
                raise TuneError(f"{name}: unknown field(s) {', '.join(extra)}")
            if not isinstance(spec.get("choices"), list) or not spec["choices"]:
                raise TuneError(f"{name}: choices is a non-empty list")
        else:
            if extra := sorted(set(spec) - {"type", "low", "high", "log"}):
                raise TuneError(f"{name}: unknown field(s) {', '.join(extra)}")
            lo, hi = spec.get("low"), spec.get("high")
            if not (measure._num(lo) and measure._num(hi)) or lo > hi:
                raise TuneError(f"{name}: low and high are numbers, low no more than high")
            if spec["type"] == "int" and not (float(lo).is_integer() and float(hi).is_integer()):
                raise TuneError(f"{name}: an int's low and high are whole numbers")
            if spec.get("log") and lo <= 0:
                raise TuneError(f"{name}: a log scale needs low above 0")
        space[name] = spec
    if not space:
        raise TuneError("the space searches no parameter")
    return space, fixed


def load_function(record: str | Path | None = None, target: str | None = None) -> tuple[Callable, str]:
    """(run(item, params), a name for it) from a record folder or a module:function."""
    if bool(record) == bool(target):
        raise TuneError("give a record folder or --callable module:function, one of them")
    if target:
        mod, _, fn = target.partition(":")
        if not (mod and fn):
            raise TuneError("--callable is module:function")
        if os.getcwd() not in sys.path:  # a console script does not put the folder it runs in on the path
            sys.path.insert(0, os.getcwd())
        f = getattr(importlib.import_module(mod), fn, None)
        if not callable(f):
            raise TuneError(f"{target} is not a function")
        return f, fn
    folder = Path(record)
    doc, code = folder / "plugin.yaml", folder / "run.py"
    if not (doc.is_file() and code.is_file()):
        raise TuneError(f"{folder} is no record: it needs plugin.yaml and run.py")
    rec = yaml.safe_load(doc.read_text()) or {}
    spec = importlib.util.spec_from_file_location(f"_tune_record_{abs(hash(str(folder.resolve())))}", code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "run", None)):
        raise TuneError(f"{code} has no run(item, params)")
    name = rec.get("name") or folder.resolve().name
    return mod.run, f"{name}@{rec['version']}" if rec.get("version") else str(name)


def media_of(path: str | Path) -> dict[str, Any]:
    """Each object's input from a key's sidecar ({"media": {id: path or fields}}). An entry is a media path, or, for a
    record that reads fields rather than a file, a mapping of the fields it reads (a segment, a box, lists of lines),
    with an optional "path" beside them and "params" for that object alone. Relative paths are read from the
    sidecar's folder."""
    p = Path(path)
    if not p.is_file():
        raise TuneError(f"{p}: no sidecar; `minipeek dataset --media FIELD` writes one, or point --media at one")
    doc = json.loads(p.read_text())
    m = doc.get("media") if isinstance(doc, dict) else None
    if not isinstance(m, dict) or not m:
        raise TuneError(f"{p} names no media: it needs \"media\": {{object id: path}}")
    def where(v):
        return str(v if os.path.isabs(str(v)) else p.parent / str(v))

    out: dict[str, Any] = {}
    for k, v in m.items():
        if isinstance(v, dict):
            if "params" in v and not isinstance(v["params"], dict):
                raise TuneError(f"{p}: object {k}: params is a mapping of that object's own parameters")
            out[str(k)] = {**v, **({"path": where(v["path"])} if v.get("path") else {})}
        else:
            out[str(k)] = where(v)
    return out


def item_of(entry: Any, oid: str) -> tuple[dict, dict]:
    """(the item run() is given, that object's own parameters) for one sidecar entry: {"path", "id"} for a media
    path, or the object's fields with its id for a mapping."""
    if isinstance(entry, dict):
        return {k: v for k, v in entry.items() if k != "params"} | {"id": oid}, dict(entry.get("params") or {})
    return {"path": entry, "id": oid}, {}


def prediction(out: Any) -> dict:
    """What run() returned, as the prediction measure.run reads for one object."""
    if isinstance(out, dict):
        return out
    if out is None:
        return {}
    if not isinstance(out, list) or any(not isinstance(d, dict) for d in out):
        raise TuneError("run() returns a list of dicts, or a prediction dict")
    spans, values, text = [], {}, []
    for d in out:
        if "start" in d or "end" in d:
            spans.append({k: d[k] for k in ("start", "end", "label", "text") if k in d})
            continue
        if "text" in d:
            text.append(str(d["text"]))
        for k, v in d.items():
            if k in ("start", "end", "label", "text"):
                continue
            if k in values and values[k] != v:
                raise TuneError(f"two pieces give {k} different values: {values[k]!r} and {v!r}")
            values[k] = v
    pred: dict = {}
    if spans:
        pred["spans"] = spans
    if values:
        pred["values"] = values
    if text:
        pred["text"] = " ".join(text)
    return pred


def load_candidates(source: str | Path | list | dict) -> tuple[list[dict], dict]:
    """(the candidates [{name, params}], the fixed params) from a YAML or JSON list, checked. Names are unique."""
    raw = source if isinstance(source, (list, dict)) else yaml.safe_load(Path(source).read_text())
    fixed: dict = {}
    if isinstance(raw, dict):
        if extra := sorted(set(raw) - {"fixed", "candidates"}):
            raise TuneError(f"a candidates file is a list, or {{fixed, candidates}}; unknown field(s) {', '.join(extra)}")
        fixed, raw = raw.get("fixed") or {}, raw.get("candidates")
        if not isinstance(fixed, dict):
            raise TuneError("fixed is a mapping of parameter name to value")
    if not isinstance(raw, list) or not raw:
        raise TuneError("candidates is a non-empty list of params, or of {name, params}")
    out, names = [], set()
    for i, c in enumerate(raw, 1):
        if not isinstance(c, dict):
            raise TuneError(f"candidate {i} is a mapping")
        if "params" in c:
            if extra := sorted(set(c) - {"name", "params"}):
                raise TuneError(f"candidate {i}: unknown field(s) {', '.join(extra)}")
            name, params = str(c.get("name") or f"candidate-{i}"), c["params"]
        else:
            name, params = f"candidate-{i}", c
        if not isinstance(params, dict):
            raise TuneError(f"candidate {i}: params is a mapping")
        if name in names:
            raise TuneError(f"two candidates are named {name!r}")
        names.add(name)
        out.append({"name": name, "params": {**fixed, **params}})
    return out, fixed


class _List:
    """The declared candidates, in the order written."""
    name = "list"

    def __init__(self, candidates: list[dict]):
        self.left = list(candidates)

    def ask(self) -> tuple[Any, dict]:
        c = self.left.pop(0)
        return c["name"], dict(c["params"])

    def tell(self, handle: Any, value: float) -> None:
        pass


class _Random:
    """A seeded random search, from the standard library."""
    name = "random"

    def __init__(self, space: dict, seed: int, maximize: bool):
        self.space, self.rng = space, random.Random(seed)

    def ask(self) -> tuple[Any, dict]:
        out = {}
        for n, s in self.space.items():
            if s["type"] == "categorical":
                out[n] = self.rng.choice(s["choices"])
                continue
            lo, hi = float(s["low"]), float(s["high"])
            x = math.exp(self.rng.uniform(math.log(lo), math.log(hi))) if s.get("log") else self.rng.uniform(lo, hi)
            out[n] = min(int(hi), max(int(lo), round(x))) if s["type"] == "int" else x
        return None, out

    def tell(self, handle: Any, value: float) -> None:
        pass


class _Optuna:
    name = "optuna"

    def __init__(self, space: dict, seed: int, maximize: bool):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        d = optuna.distributions
        self.dists = {n: d.CategoricalDistribution(s["choices"]) if s["type"] == "categorical"
                      else (d.IntDistribution if s["type"] == "int" else d.FloatDistribution)(
                          s["low"], s["high"], log=bool(s.get("log"))) for n, s in space.items()}
        self.study = optuna.create_study(direction="maximize" if maximize else "minimize",
                                         sampler=optuna.samplers.TPESampler(seed=seed))

    def ask(self) -> tuple[Any, dict]:
        t = self.study.ask(self.dists)
        return t, dict(t.params)

    def tell(self, handle: Any, value: float) -> None:
        self.study.tell(handle, value)


def searcher(space: dict, seed: int, maximize: bool, use_optuna: bool | None = None):
    """Optuna's TPE when it imports, else the random search."""
    if use_optuna is not False:
        try:
            return _Optuna(space, seed, maximize)
        except ImportError:
            if use_optuna:
                raise TuneError("--search optuna needs `pip install minipeek[tune]`") from None
    return _Random(space, seed, maximize)


def confirm_command(key_path: str, name: str, params: dict) -> str:
    out = f"{name.replace('@', '-').replace('/', '-')}-heldout.json"
    return " ".join(["minipeek", "measure", shlex.quote(str(key_path)), shlex.quote(out), "--split", "heldout",
                     "--name", shlex.quote(name), "--note", shlex.quote("tuned: " + json.dumps(params, sort_keys=True))])


def predict(fn: Callable, paths: dict[str, str], ids: list[str], params: dict) -> tuple[dict, dict, float]:
    """(predictions, errors, seconds per object) of fn over `ids`. An object that raises has no prediction."""
    from . import progress

    preds, errors, t0 = {}, {}, time.monotonic()
    for k_, oid in enumerate(ids):
        progress.note("object", None, extractor=getattr(fn, "name", None), object=oid, n=k_ + 1, of=len(ids))
        try:
            item, own = item_of(paths[oid], oid)
            preds[oid] = prediction(fn(item, {**params, **own}))
        except Exception as e:  # the object scores as failed, the trial goes on
            errors[oid] = f"{type(e).__name__}: {e}"
    return preds, errors, (time.monotonic() - t0) / len(ids)


def score_params(fn: Callable, key: dict, paths: dict[str, str], ids: list[str], params: dict, root: str | Path, *,
                 name: str = "candidate", split: str = "tuning", tags: dict | None = None, held: set | None = None,
                 baselines: dict[str, dict] | None = None, primary: str | None = None) -> dict:
    """Run fn over `ids` with `params`, score the predictions on `split` with measure.run and keep the trial in the trial
    log. Answers {result, board, errors, seconds, predictions, score(metric)}. A trial where every object raised gets no
    score and no board entry: an empty answer can match a key that says "nothing here"."""
    if held and (leak := [i for i in ids if i in held]):  # split_ids makes this impossible; kept so a change there
        raise TuneError(f"held-out object {leak[0]} reached the tuning loop")  # cannot leak held-out objects
    preds, errors, per_object = predict(fn, paths, ids, params)
    tags = {**(tags or {}), **({"errors": errors} if errors else {})}
    r, n = None, None
    if preds:
        r = measure.run(key, preds, baselines, primary, split=split, candidate=name)
        note = json.dumps(params, sort_keys=True, default=str) + (f"; {len(errors)} object(s) raised" if errors else "")
        n = trials.record(root, json.loads(json.dumps(r, default=str)), note=note, seconds=per_object,
                          setting="isolated", tags=json.loads(json.dumps(tags, default=str)))["n"]
    return {"result": r, "board": n, "errors": errors, "seconds": per_object, "predictions": preds,
            "score": lambda m: r["measures"].get(m) if r else None}


def better(value: float | None, than: float | None, maximize: bool, by: float = 0.0) -> bool:
    """True when `value` beats `than` by more than `by`. A tie is not better; no score is never better."""
    if value is None:
        return False
    if than is None:
        return True
    gain = value - than if maximize else than - value
    return gain > by


def tune(fn: Callable, key_path: str | Path, space: dict, root: str | Path, *, fixed: dict | None = None,
         media: str | Path | None = None, n_trials: int = 20, minutes: float | None = None, seed: int = 0,
         metric: str | None = None, name: str = "candidate", use_optuna: bool | None = None,
         candidates: list[dict] | None = None, patience: int | None = None, min_gain: float = 0.0,
         say: Callable[[str], None] = lambda s: None) -> dict:
    """Search `space` (or try `candidates` in order) for the params with the best `metric` on the key's tuning split;
    every trial goes to the trial log under `root`. The held-out objects are never run."""
    if bool(space) == bool(candidates):
        raise TuneError("give a space or a list of candidates, one of them")
    if candidates:
        n_trials = min(n_trials, len(candidates))
    if patience is not None and patience < 1:
        raise TuneError("--patience is 1 or more")
    if min_gain < 0:
        raise TuneError("--min-gain is 0 or more")
    if n_trials < 1:
        raise TuneError("--trials is 1 or more")
    if minutes is not None and minutes <= 0:
        raise TuneError("--minutes is above 0")
    key = measure.load_key(key_path)
    metric = metric or key.get("primary") or next((m for m in key["measures"] if m not in measure.LOWER), None)
    if metric not in key["measures"]:
        raise TuneError(f"{metric} is not one of the key's measures ({', '.join(key['measures'])})")
    maximize = metric not in measure.LOWER
    held = set(measure.split_ids(key, "heldout"))
    ids = measure.split_ids(key, "tuning")
    if not ids:
        raise TuneError("the tuning split holds no object")
    every = media_of(media or f"{key_path}.sources.json")
    # only the tuning objects' paths are kept; a held-out object's path is never looked at again
    paths = {i: every[i] for i in ids if i in every}
    if lost := [i for i in ids if i not in paths]:
        raise TuneError(f"no media for {len(lost)} tuning object(s): {', '.join(lost[:5])}")
    measure.trial(key_path, key, root)
    search = _List(candidates) if candidates else searcher(space, seed, maximize, use_optuna)
    start, done, best, stopped, flat = time.monotonic(), [], None, "trials", 0
    for k in range(1, n_trials + 1):
        if minutes is not None and time.monotonic() - start >= minutes * 60:
            stopped = "minutes"
            break
        handle, params = search.ask()
        params = {**params, **(fixed or {})}
        tags = {"params": params, "search": search.name, "trial": k, **({"candidate": handle} if candidates else {})}
        got = score_params(fn, key, paths, ids, params, root, name=name, tags=tags, held=held)
        value, n, errors, per_object = got["score"](metric), got["board"], got["errors"], got["seconds"]
        if not got["result"]:
            say(f"trial {k}: every object raised, not scored; first: {next(iter(errors.values()))[:200]}")
        search.tell(handle, value if value is not None else (-math.inf if maximize else math.inf))
        row = {"trial": k, "board": n, "params": params, "score": value, "errors": len(errors), "seconds": per_object,
               **({"candidate": handle} if candidates else {})}
        done.append(row)
        say(f"trial {k}: {metric} {value} {json.dumps(params, default=str)}" + (f" ({len(errors)} raised)" if errors else ""))
        flat = 0 if better(value, best and best["score"], maximize, min_gain) else flat + 1
        if better(value, best and best["score"], maximize):
            best = row
        if patience is not None and flat >= patience and k < n_trials:
            stopped = "patience"
            break
    return {"dataset": key["dataset"], "version": key["version"], "split": "tuning", "metric": metric,
            "search": search.name, "seed": seed, "stopped": stopped, "trials": len(done), "objects": len(ids),
            "best": best, "history": done, "confirm": best and confirm_command(str(key_path), name, best["params"])}


def main(a) -> int:
    """The `minipeek tune-extractor` command; `a` is its parsed arguments."""
    from .store import Store

    try:
        if bool(a.space) == bool(a.candidates):
            raise TuneError("give --space or --candidates, one of them")
        space, fixed, cands = {}, {}, None
        if a.space:
            space, fixed = load_space(a.space)
        else:
            cands, _ = load_candidates(a.candidates)
        fn, name = load_function(a.record, a.callable)
        out = tune(fn, a.key, space, Store(a.home).root, fixed=fixed, media=a.media, n_trials=a.trials,
                   minutes=a.minutes, seed=a.seed, metric=a.metric, name=a.name or name,
                   use_optuna={"auto": None, "optuna": True, "random": False}[a.search],
                   candidates=cands, patience=a.patience, min_gain=a.min_gain,
                   say=lambda s: print(s, file=sys.stderr, flush=True))
    except (ValueError, OSError, ImportError) as e:
        print(f"tune-extractor: {e}", file=sys.stderr)
        return 2
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=1, default=str))
    if out["confirm"]:
        print(f"\nRun the best params over the held-out objects, then confirm once:\n  {out['confirm']}", file=sys.stderr)
    return 0
