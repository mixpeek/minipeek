"""Choose an extractor configuration: try a list of candidates against a baseline, and keep one only when it beats the
baseline on held-out by a margin declared before the first trial.

    minipeek choose RECORD --key KEY.yaml --candidates C.yaml --baseline B --margin 0.02 [--metric M] [--minutes N] [--patience P]
    minipeek choose --callable mymod:run --key KEY.yaml --candidates C.yaml --baseline B --margin 0.02

The candidates file is the list `tune-extractor --candidates` reads. The baseline is a candidate's name (it is then the
baseline and not a candidate) or a YAML or JSON file of params. The metric defaults to the key's primary.

What a run does:

1. It declares the extractor's code hash, the key (dataset@version and its sha256), the metric, the margin, the
   baseline and the candidates, and records them before any trial. The run's name is a hash of that declaration, so a
   changed declaration is a new run. `--run NAME` names it; a different declaration under a used name is refused.
2. It scores the baseline, then each candidate in order, on the tuning split (tune_extractor.score_params, so every
   trial is on the board). A candidate is kept on tuning when it beats the baseline by at least the margin. A tie is a
   loss.
3. It stops at the end of the list, after `--minutes` (summed over every launch) or after `--patience` trials in a row
   that do not beat the best so far by the margin.
4. The tuning finalist is the best kept candidate. It is a tuning outcome only. The finalist and the baseline are then
   run once on the held-out objects and scored in one `measure` trial. A second held-out score for the same run and key
   version is refused and names the first.
5. The verdict: kept is true when the finalist beats the baseline on held-out by at least the margin AND measure's own
   verdict is a win: the lower end of the paired difference, object by object, is above 0. A tie is a loss.
   On a key marked use: proxy, fixture or explore, or whose truth is model, the best a run can say is win_on_proxy, and
   it is never promotable. A key whose model labels are declared (measure.py's labelling:) says win_on_model_labels,
   promotable; publishing it public needs score.yaml's model_labels rules (publish.public_score). Otherwise a held-out
   win is a win, and is promotable.

The record carries both results: the tuning finalist's and the held-out one. With a record folder it is written to
RECORD/choice.json, and `minipeek publish` refuses a folder whose choice.json is not a promotable held-out win.

State lives in the store's `choices` state table (state.py): run:<id> (the declaration, each trial, the verdict),
lock:<id> (the one writer), trial:<hash> (each trial's result by the hash of its inputs: code, params, key and split)
and heldout:<extractor>:<dataset>@<version>, one per extractor and key version whatever the run. A run that was stopped resumes where it was: finished trials are not run again.
A second writer on a live run is refused. A trial whose inputs were already scored returns the recorded result.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import os
import secrets
import socket
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from . import measure, state
from . import tune_extractor as te

TABLE = "choices"
PROXY_USES = ("proxy", "fixture", "explore")
OUTCOMES = ("win", "win_on_model_labels", "win_on_synthetic_data", "win_on_proxy", "no_win_keep_baseline")
#: the wins that may be published: privately all of them, publicly only what score.yaml's rules admit
PROMOTABLE = ("win", "win_on_model_labels", "win_on_synthetic_data")
RULE = ("kept when the tuning finalist beats the baseline on held-out by at least the margin and measure's verdict is a "
        "win (the paired interval's lower end above 0); a tie is a loss; "
        "a tuning finalist is not a held-out win; a result on a proxy, fixture, explore or model key is at most "
        "win_on_proxy and is never promotable; on a declared model-labelled key a win is win_on_model_labels, "
        "promotable, and public only through score.yaml's model_labels rules")


class ChooseError(ValueError):
    pass


class Refused(ChooseError):
    """Another writer holds the run, or held-out was already scored."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def code_hash(record: str | Path | None = None, fn: Callable | None = None) -> str:
    """The extractor's code: every file of the record folder (publish's list, without choice.json), or the source file
    of a function."""
    h = hashlib.sha256()
    if record:
        from .publish import files_of

        for rel in files_of(record):
            if rel.as_posix() == "choice.json":
                continue
            h.update(rel.as_posix().encode() + b"\0" + (Path(record) / rel).read_bytes() + b"\0")
        return h.hexdigest()
    try:
        h.update(Path(inspect.getsourcefile(fn)).read_bytes())
    except (TypeError, OSError):
        h.update(f"{getattr(fn, '__module__', '')}:{getattr(fn, '__qualname__', repr(fn))}".encode())
    return h.hexdigest()


def basis(key: dict) -> str:
    """held-out when a win can be promoted, model-labelled when a model's declared labels are the truth, proxy when its
    answers stand in for real ones."""
    if key.get("use", "publish") in PROXY_USES:
        return "proxy"
    if key["truth"] == "model":
        return "model-labelled" if measure.model_labelled(key) else "proxy"
    if key.get("use") == "synthetic":
        return "synthetic"
    return "held-out"


def trial_hash(code: str, params: dict, key: dict, split: str) -> str:
    """What a trial's result depends on: the code, the params, the key's version and contents, and the split."""
    return _sha({"code": code, "params": params, "key": f"{key['dataset']}@{key['version']}",
                 "key_sha256": measure._sha(key), "split": split})


def gain(value: float, base: float, maximize: bool) -> float:
    return round(value - base if maximize else base - value, 9)


def beats(value: float | None, base: float | None, maximize: bool, margin: float) -> bool:
    """True when `value` beats `base` by at least `margin`. A tie is a loss, whatever the margin."""
    if value is None or base is None:
        return False
    g = gain(value, base, maximize)
    return g > 0 and g >= margin


# ---- the one writer -----------------------------------------------------------------------------------------------
def _alive(lock: dict) -> bool:
    if lock.get("host") != socket.gethostname():
        return True  # cannot tell from here: a lock on another machine counts as held
    try:
        os.kill(int(lock["pid"]), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(root: str | Path, run_id: str, token: str) -> dict:
    """Take the run's lock in one compare-and-set commit. A live holder with another token refuses the claim; a holder
    whose process is gone (a killed run) is replaced."""
    t, rid = state.table(root, TABLE), f"lock:{run_id}"
    mine = {"token": token, "pid": os.getpid(), "host": socket.gethostname(), "at": _now()}

    def take(tb):
        cur = tb.get(rid)
        if cur and cur.get("token") != token and _alive(cur):
            raise Refused(f"run {run_id} is held by pid {cur['pid']} on {cur['host']} since {cur['at']}; "
                          "this start ran nothing and wrote nothing")
        return {rid: mine}
    t.update(take)
    return mine


def release(root: str | Path, run_id: str, token: str) -> None:
    t, rid = state.table(root, TABLE), f"lock:{run_id}"
    t.update(lambda tb: {rid: None} if (tb.get(rid) or {}).get("token") == token else {})


def _write(root: str | Path, run_id: str, token: str, changes: dict) -> None:
    """Write rows only while this writer still holds the lock, in the same commit that checks it."""
    t, rid = state.table(root, TABLE), f"lock:{run_id}"

    def put(tb):
        if (tb.get(rid) or {}).get("token") != token:
            raise Refused(f"run {run_id}: this writer no longer holds the lock; it stops")
        return changes
    t.update(put)


# ---- trials -------------------------------------------------------------------------------------------------------
def run_trial(root: str | Path, fn: Callable, code: str, key: dict, paths: dict, ids: list[str], held: set,
              cand: dict, metric: str, tags: dict) -> tuple[dict, bool]:
    """(the trial's record, whether it was reused). A trial whose inputs were scored before is not run again."""
    t = state.table(root, TABLE)
    h = trial_hash(code, cand["params"], key, "tuning")
    # a trial where an object raised is run again: what failed may be the environment (a missing package), which the
    # hash does not see, so a cached failure would outlive its fix
    if (rec := t.get(f"trial:{h}")) and not rec.get("errors"):
        return {**rec, "name": cand["name"]}, True
    got = te.score_params(fn, key, paths, ids, cand["params"], root, name=cand["name"], held=held,
                          tags={**tags, "params": cand["params"], "candidate": cand["name"], "input_hash": h})
    r = got["result"]
    rec = {"hash": h, "name": cand["name"], "params": cand["params"], "split": "tuning", "score": got["score"](metric),
           "measures": r and r["measures"], "board": got["board"], "errors": len(got["errors"]),
           "seconds": got["seconds"], "at": _now()}
    return rec, False


def heldout_id(extractor: str, key: dict) -> str:
    """One held-out read per extractor and key version, whatever the run: a new run id (a changed record, a fixed
    import) does not buy a second look. Read it again only on a newly frozen key version."""
    return f"heldout:{extractor}:{key['dataset']}@{key['version']}"


def score_heldout(root: str | Path, run_id: str, key: dict, fn: Callable, paths: dict, finalist: dict,
                  baseline: dict, metric: str, extractor: str = "", baseline_fn: Callable | None = None) -> dict:
    """Run the finalist and the baseline on the held-out objects and score them in one trial. Once per extractor and
    key version: the row is claimed first, so a second call is refused and names the first. The one exception is a
    read where every object raised: nothing was scored, so it may be tried again, and every attempt is kept."""
    from . import ledger

    if ledger.root() is not None:  # the coordinator's ledger: its reads go through judge, which carries the task
        raise ChooseError(f"a held-out ledger is set ({ledger.ENV}): the official read goes through `minipeek judge` "
                          "with the spec's task, so the ledger can reserve it. Write the finalist's and the baselines' "
                          "held-out predictions to files and judge them")
    if key.get("development_of"):
        raise ChooseError("this is a development key (minipeek key dev): its held-out objects are development data, "
                          "and the official read runs where the official key is kept")
    t = state.table(root, TABLE)
    hid = heldout_id(extractor, key)
    mark = {"run": run_id, "status": "started", "at": _now(), "finalist": finalist["name"], "attempts": []}

    def take(tb):
        if first := tb.get(hid):
            if first.get("status") != "raised":
                what = (f"board trial {first['board']}" if first.get("board")
                        else f"a read started {first['at']} that did not finish")
                raise Refused(f"held-out of {key['dataset']}@{key['version']} was already read for {extractor or 'this extractor'} "
                              f"(run {first['run']}): {what}; it is read once. Freeze a new key version to look again")
            mark["attempts"] = [*first.get("attempts", []), {k: first[k] for k in ("run", "at", "finalist", "status")}]
        return {hid: mark}
    t.update(take)
    ids = measure.split_ids(key, "heldout")
    if lost := [i for i in ids if i not in paths]:
        raise ChooseError(f"no media for {len(lost)} held-out object(s): {', '.join(lost[:5])}")
    base_preds, _, _ = te.predict(baseline_fn or fn, paths, ids, baseline["params"])
    bname = baseline["name"] if baseline["name"] != finalist["name"] else f"{baseline['name']}-baseline"
    got = te.score_params(fn, key, paths, ids, finalist["params"], root, name=finalist["name"], split="heldout",
                          baselines={bname: base_preds}, primary=None if metric in measure.LOWER else metric,
                          tags={"run": run_id, "params": finalist["params"], "candidate": finalist["name"],
                                "baseline": baseline["name"]})
    r = got["result"]
    if r is None:
        t.put({hid: {**mark, "status": "raised", "first_error": str(next(iter(got["errors"].values()), ""))[:500] if isinstance(got["errors"], dict) else str((got["errors"] or [""])[0])[:500]}})
        raise ChooseError("every held-out object raised for the finalist; nothing was scored, so it may be tried again")
    # measure's own rule, on the declared metric in its direction: the lower end of the paired difference, object by
    # object, is above 0 and nothing was refused. A margin alone never makes a win.
    up = metric not in measure.LOWER
    mine, theirs = measure.items(key, r, metric), measure.items(key, r["baselines"][bname], metric)
    diff = {k: (mine[k] - theirs[k]) if up else (theirs[k] - mine[k]) for k in mine if k in theirs}
    lower = round(measure.lower_end(diff), 4) if diff else None
    out = {**mark, "status": "scored", "board": got["board"], "finalist_score": r["measures"].get(metric),
           "baseline_score": r["baselines"][bname]["measures"].get(metric),
           "interval": {"lower_end": lower}, "measure_wins": lower is not None and lower > 0 and not r["refused"],
           "objects": r["objects"], "refused": len(r["refused"]), "missing": len(r["missing"])}
    t.put({hid: out})
    return out


# ---- the run ------------------------------------------------------------------------------------------------------
def _best(row: dict, maximize: bool) -> float | None:
    s = [x["score"] for x in [row["baseline_tuning"], *row["trials"]] if x["score"] is not None]
    return (max(s) if maximize else min(s)) if s else None


def _streak(row: dict) -> int:
    n = 0
    for x in reversed(row["trials"]):
        if x["improved"]:
            break
        n += 1
    return n


def _measure_wins(held: dict) -> bool:
    """measure's verdict on the held-out read; a read stored before it was kept counts only on a lower end above 0."""
    if "measure_wins" in held:
        return bool(held["measure_wins"])
    low = (held.get("interval") or {}).get("lower_end")
    return isinstance(low, (int, float)) and low > 0 and not held.get("refused")


def _same(a, b) -> bool:
    return a is not None and b is not None and str(a).strip().lower() == str(b).strip().lower()


def verdict(row: dict, held: dict | None, labeller_family: str | None = None) -> dict:
    """The final record: the tuning finalist's result and the held-out result, side by side, and what they decide.
    kept needs both the margin and measure's own verdict (the paired interval's lower end above 0). On a model-labelled
    key it names the comparator's family and whether it is independent of the labeller, and a finalist of the
    labeller's own family is never promotable."""
    d, maximize = row["declaration"], row["declaration"]["direction"] == "max"
    kept_on_tuning = [x for x in row["trials"] if x["kept"]]
    fin = None
    for x in kept_on_tuning:  # the first of equals wins: the list's order is the tie-break
        if fin is None or gain(x["score"], fin["score"], maximize) > 0:
            fin = x
    by_margin = bool(held) and beats(held["finalist_score"], held["baseline_score"], maximize, d["margin"])
    kept = by_margin and _measure_wins(held)
    outcome = ({"held-out": "win", "model-labelled": "win_on_model_labels",
                "synthetic": "win_on_synthetic_data"}.get(d["basis"], "win_on_proxy") if kept
               else "no_win_keep_baseline")
    fin_decl = next((c for c in d.get("candidates") or [] if fin and c.get("name") == fin["name"]), {})
    labelled = d["basis"] == "model-labelled"
    comparator = {"name": d["baseline"]["name"], "family": d["baseline"].get("family"),
                  "independent": (None if not labelled or d["baseline"].get("family") is None and "family" not in d["baseline"]
                                  else not _same(d["baseline"].get("family"), labeller_family))}
    finalist_independent = not (labelled and _same(fin_decl.get("family"), labeller_family))
    promotable = outcome in PROMOTABLE and finalist_independent
    why_not = (None if promotable or not kept else
               f"the finalist is the labeller's own model family ({labeller_family}); its win on those labels is not independent")
    return {
        "run": row["run"], "extractor": d["extractor"], "code_hash": d["code_hash"], "key": d["key"],
        "key_sha256": d["key_sha256"], "basis": d["basis"], "metric": d["metric"], "direction": d["direction"],
        "margin": d["margin"], "declared_at": row["declared_at"],
        "baseline": {**d["baseline"], "tuning": row["baseline_tuning"]["score"]},
        "tuning_finalist": fin and {"name": fin["name"], "params": fin["params"], "score": fin["score"],
                                    "gain": fin["gain"], "board": fin["board"], "status": "tuning only"},
        "heldout": held and {"finalist": held["finalist_score"], "baseline": held["baseline_score"],
                             "gain": gain(held["finalist_score"], held["baseline_score"], maximize),
                             "board": held["board"], "objects": held["objects"],
                             "interval_lower_end": (held.get("interval") or {}).get("lower_end"),
                             "beats_by_margin": by_margin, "measure_wins": _measure_wins(held), "at": held["at"],
                             "comparator": comparator},
        "kept": kept, "outcome": outcome, "promotable": promotable, **({"not_promotable": why_not} if why_not else {}),
        "chosen": fin["name"] if promotable else d["baseline"]["name"],
        "trials": len(row["trials"]), "stop": row["stop"], "rule": RULE,
    }


def choose(fn: Callable, extractor: str, code: str, key_path: str | Path, candidates: list[dict], baseline: dict,
           margin: float, root: str | Path, *, metric: str | None = None, minutes: float | None = None,
           patience: int | None = None, media: str | Path | None = None, run: str | None = None,
           say: Callable[[str], None] = lambda s: None, clock: Callable[[], float] = time.monotonic,
           fns: dict[str, tuple[Callable, str]] | None = None) -> dict:
    """Run (or resume) a choice and answer its final record.

    A candidate (or the baseline) may name a `record` of its own: then `fns[record]` is its (function, code hash), and
    it runs that code in place of `fn`. That is how two different records are compared, such as an authored extractor
    against the one it would replace."""
    fns = fns or {}

    def fn_of(c: dict) -> tuple[Callable, str]:
        if c.get("record"):
            if c["record"] not in fns:
                raise ChooseError(f"candidate {c['name']} names record {c['record']}, which was not loaded")
            return fns[c["record"]]
        return fn, code

    def declared(c: dict) -> dict:  # a record is declared by its code, not by where its folder sits
        return {k: v for k, v in c.items() if k != "record"} | ({"code_hash": fn_of(c)[1]} if c.get("record") else {})
    if not margin >= 0:
        raise ChooseError("--margin is 0 or more")
    if minutes is not None and minutes <= 0:
        raise ChooseError("--minutes is above 0")
    if patience is not None and patience < 1:
        raise ChooseError("--patience is 1 or more")
    if not candidates:
        raise ChooseError("there is no candidate to try")
    if baseline["name"] in {c["name"] for c in candidates}:
        raise ChooseError(f"the baseline's name {baseline['name']!r} is also a candidate's")
    key = measure.load_key(key_path)
    metric = metric or key.get("primary") or next((m for m in key["measures"] if m not in measure.LOWER), None)
    if metric not in key["measures"]:
        raise ChooseError(f"{metric} is not one of the key's measures ({', '.join(key['measures'])})")
    maximize = metric not in measure.LOWER
    ids, held_ids = measure.split_ids(key, "tuning"), measure.split_ids(key, "heldout")
    if not ids or not held_ids:
        raise ChooseError("the key needs objects in both the tuning and the held-out split")
    every = te.media_of(media or f"{key_path}.sources.json")
    tuning_paths = {i: every[i] for i in ids if i in every}
    if lost := [i for i in ids if i not in tuning_paths]:
        raise ChooseError(f"no media for {len(lost)} tuning object(s): {', '.join(lost[:5])}")
    decl = {"extractor": extractor, "code_hash": code, "key": f"{key['dataset']}@{key['version']}",
            "key_sha256": measure._sha(key), "truth": key["truth"], "use": key.get("use", "publish"),
            "basis": basis(key), "metric": metric, "direction": "max" if maximize else "min", "margin": margin,
            "baseline": declared(baseline), "candidates": [declared(c) for c in candidates]}
    run_id = run or "c" + _sha(decl)[:12]
    rid, token = f"run:{run_id}", secrets.token_hex(8)
    t = state.table(root, TABLE)
    claim(root, run_id, token)
    try:
        row = t.get(rid)
        if row and row["declaration"] != decl:
            raise ChooseError(f"run {run_id} declared another extractor, key, metric, margin, baseline or candidate list; "
                              "a changed declaration is a new run: name another --run")
        labeller = (key.get("labelling") or {}).get("family")
        if row and row["status"] == "done":
            say(f"run {run_id} is done; nothing to do. Held-out was scored once and is not scored again")
            done = t.get(heldout_id(extractor, key))  # judged again from the stored read, under today's rule
            held = done if done and done.get("status") == "scored" and done.get("run") == run_id else None
            return verdict(row, held, labeller) if held else row["final"]
        if row is None:
            measure.trial(key_path, key, root)
            row = {"run": run_id, "declaration": decl, "declared_at": _now(), "status": "running", "elapsed_s": 0.0,
                   "baseline_tuning": None, "trials": [], "launches": [], "stop": None, "final": None}
        else:
            say(f"run {run_id} resumed: {len(row['trials'])} of {len(candidates)} candidate(s) already tried, not run again")
        row["launches"].append({"at": _now(), "pid": os.getpid(), "minutes": minutes, "patience": patience,
                                "tried_before": len(row["trials"])})
        _write(root, run_id, token, {rid: row})
        prior, t0 = row["elapsed_s"], clock()
        elapsed = lambda: prior + clock() - t0  # noqa: E731
        tags = {"run": run_id, "search": "choose"}

        def one(cand):
            cfn, ccode = fn_of(cand)
            rec, reused = run_trial(root, cfn, ccode, key, tuning_paths, ids, set(held_ids), cand, metric, tags)
            if not reused and not rec["errors"]:
                _write(root, run_id, token, {f"trial:{rec['hash']}": {k: v for k, v in rec.items() if k != "name"}})
            return rec, reused

        if row["baseline_tuning"] is None:
            rec, reused = one(baseline)
            row["baseline_tuning"] = {**rec, "reused": reused}
            row["elapsed_s"] = elapsed()
            _write(root, run_id, token, {rid: row})
            say(f"baseline {baseline['name']}: {metric} {rec['score']}" + (" (recorded)" if reused else ""))
        base = row["baseline_tuning"]["score"]
        if base is None:
            raise ChooseError(f"the baseline {baseline['name']!r} scored nothing on tuning: every object raised")
        tried = {x["name"] for x in row["trials"]}
        stop = f"candidates exhausted: all {len(candidates)} tried"
        for cand in candidates:
            if cand["name"] in tried:
                continue
            if patience is not None and _streak(row) >= patience:
                stop = f"patience: {patience} trial(s) in a row did not beat the best by the margin"
                break
            if minutes is not None and elapsed() >= minutes * 60:
                stop = f"minutes: {minutes} minute(s) passed"
                break
            best = _best(row, maximize)
            rec, reused = one(cand)
            x = {**rec, "reused": reused, "gain": None if rec["score"] is None else gain(rec["score"], base, maximize),
                 "kept": beats(rec["score"], base, maximize, margin),
                 "improved": beats(rec["score"], best, maximize, margin)}
            row["trials"].append(x)
            row["elapsed_s"] = elapsed()
            _write(root, run_id, token, {rid: row})
            say(f"{cand['name']}: {metric} {rec['score']} gain {x['gain']} {'kept' if x['kept'] else 'rejected'}"
                + (" (recorded)" if reused else ""))
        row["stop"] = stop
        _write(root, run_id, token, {rid: row})
        fin = verdict(row, None)["tuning_finalist"]
        held = None
        if fin:
            fin_cand = next((c for c in candidates if c["name"] == fin["name"]), {})
            fin_fn = fn_of(fin_cand)[0] if fin_cand else fn
            done = t.get(heldout_id(extractor, key))
            if done and done.get("status") == "scored" and done.get("run") == run_id:  # scored, then stopped before the verdict was written
                held = done
            else:
                held_paths = {i: every[i] for i in held_ids if i in every}
                held = score_heldout(root, run_id, key, fin_fn, held_paths, fin, baseline, metric, extractor,
                                     baseline_fn=fn_of(baseline)[0])
        final = verdict(row, held, labeller)
        row.update(status="done", final=final, elapsed_s=elapsed())
        _write(root, run_id, token, {rid: row})
        return final
    finally:
        release(root, run_id, token)


def line(final: dict) -> str:
    """The verdict in one line."""
    fin, h = final["tuning_finalist"], final["heldout"]
    if not fin:
        return (f"{final['outcome']}: no candidate beat {final['baseline']['name']} on tuning by {final['margin']}; "
                f"keep the baseline ({final['stop']})")
    return (f"{final['outcome']}: tuning finalist {fin['name']} ({fin['score']}) against {final['baseline']['name']} "
            f"on held-out {h['finalist']} vs {h['baseline']}, gain {h['gain']}, margin {final['margin']}; "
            f"kept {str(final['kept']).lower()}, promotable {str(final['promotable']).lower()}, chosen {final['chosen']}")


def load_baseline(spec: str, candidates: list[dict]) -> tuple[dict, list[dict]]:
    """(the baseline, the candidates without it). A candidate's name takes that candidate; else a params file."""
    for c in candidates:
        if c["name"] == spec:
            return c, [x for x in candidates if x is not c]
    p = Path(spec)
    if not p.is_file():
        raise ChooseError(f"--baseline {spec!r} is neither a candidate's name nor a file")
    raw = yaml.safe_load(p.read_text())
    if not isinstance(raw, dict):
        raise ChooseError(f"{p}: a baseline is a mapping of params, or {{name, params}}")
    if "params" in raw:
        return {"name": str(raw.get("name") or "baseline"), "params": raw["params"]}, candidates
    return {"name": "baseline", "params": raw}, candidates


def main(a) -> int:
    """The `minipeek choose` command; `a` is its parsed arguments."""
    from .store import Store

    try:
        cands, _ = te.load_candidates(a.candidates)
        base, cands = load_baseline(a.baseline, cands)
        fn, name = te.load_function(a.record, a.callable)
        final = choose(fn, name, code_hash(a.record, fn), a.key, cands, base, a.margin, Store(a.home).root,
                       metric=a.metric, minutes=a.minutes, patience=a.patience, media=a.media, run=a.run,
                       say=lambda s: print(s, file=sys.stderr, flush=True))
    except Refused as e:
        print(f"choose: refused: {e}", file=sys.stderr)
        return 4
    except (ValueError, OSError, ImportError) as e:
        print(f"choose: {e}", file=sys.stderr)
        return 2
    body = json.dumps(final, indent=1, default=str) + "\n"
    if a.record:
        (Path(a.record) / "choice.json").write_text(body)
    if a.out:
        Path(a.out).write_text(body)
    print(body if a.json else line(final), end="" if a.json else "\n")
    return 0

