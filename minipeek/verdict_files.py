"""`minipeek judge`: judge predictions that any code made: the method is free, the verdict is minipeek's.

    minipeek judge SPEC.yaml [--no-heldout] [--out choice.json] [--table]

A model working an extractor may bring any method (its own training script, any library, any fold scheme) and hand
over prediction files. judge records what made each one (the code's hash, the command, the Python environment's
packages), scores every candidate and baseline on the tuning split, names the tuning finalist, and then, unless
--no-heldout, reads the held-out predictions of the finalist and of every baseline once and gives measure's verdict
against all of them.

The spec:

    name: section_splitter          # the extractor: one held-out read per name and key version, as choose keeps
    key: sections.key.yaml
    metric: span_f1                 # default: the key's primary
    margin: 0.02                    # declared before the first read: how much the finalist must beat each baseline by
    candidates:
    - name: crf-v3
      tuning: out/crf-v3.tuning.json      # {object id: prediction}, the form `minipeek measure` reads
      heldout: out/crf-v3.heldout.json    # read only if this candidate is the finalist
      code: train_crf.py                  # a file or a folder; its sha256 is recorded
      command: python train_crf.py --c 0.3
      python: .venv/bin/python            # whose installed packages are recorded (default: this interpreter)
      models: []                          # model ids it runs, as score.yaml records them
    baselines:
    - {name: majority, tuning: out/maj.tuning.json, heldout: out/maj.heldout.json}
    rivals: [out/plain/rivals.yaml]       # optional: every vendor `minipeek hosted run` measured joins the baselines;
                                          # {file: ..., prefix: plain-} renames them when two runs name the same vendors
    variants: [out/improved/rivals.yaml]  # optional: every vendor of that run joins the CANDIDATES. Your own method run
                                          # with another model is a variant, not a rival: the tuning split picks one, and
                                          # only that one meets the rivals on held-out. As a baseline it would tie the
                                          # method with itself

Comparing decomposition strategies. A target representation can be made in one call or by several extractors that
feed each other. Each way is one entry: `steps:` lists its extractors in order ([{name, reads, writes}], or names),
`cost_usd_per_item` and `seconds_per_item` say what an item costs and takes, and `one_shot: true` marks a single call
of a hosted model, the baseline every decomposition has to beat. Strategies that are different methods go under
candidates; --table prints one row each (extractors, tuning and held-out scores, cost, time, what it depends on), and
the same rows are kept in the record as `strategies`, losers included. Candidates that were not picked are scored on
held-out in the same single read and shown as `also_read`; they never change the verdict.

The verdict follows choose's rule: kept when the finalist beats every baseline on held-out by at least the margin AND
measure's own verdict is a win (each paired interval's lower end above 0, nothing refused). The outcome words, the
proxy and model-labelled rules and the held-out seal are choose's, so `minipeek publish` reads the choice.json judge
writes exactly as it reads choose's. minipeek cannot know what the code read: the record says the held-out answers
were not sealed from it, and keeps its hash so a reader can check.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from . import choose, measure, state, trials


class JudgeError(ValueError):
    pass


SPEC = {"name", "key", "metric", "margin", "candidates", "baselines", "task", "rivals", "variants"}
ENTRY = {"name", "tuning", "heldout", "code", "command", "python", "models", "note",
         # a strategy says what it is made of and what an item costs, so the choice is on accuracy, cost and time together
         "steps", "cost_usd_per_item", "seconds_per_item", "one_shot"}


def code_sha(path: str | Path) -> str:
    p = Path(path)
    if p.is_dir():
        return choose.code_hash(record=p)
    if p.is_file():
        return hashlib.sha256(p.read_bytes()).hexdigest()
    raise JudgeError(f"code {p} is not a file or a folder")


def environment(python: str | None = None) -> dict:
    """The interpreter that made the predictions: its version and its installed packages, hashed and listed."""
    exe = python or sys.executable
    try:
        ver = subprocess.run([exe, "-c", "import sys, platform; print(sys.version.split()[0], platform.platform())"],
                             capture_output=True, text=True, timeout=60, check=True).stdout.strip()
        pkgs = subprocess.run([exe, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        raise JudgeError(f"python {exe} could not be read: {e}") from None
    lines = sorted(x for x in pkgs.stdout.splitlines() if x.strip()) if pkgs.returncode == 0 else []
    return {"python": exe, "version": ver, "packages_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
            "packages": lines, **({} if lines else {"packages_unread": (pkgs.stderr or "pip freeze failed")[:300]})}


def _entry(e: Any, base: Path, role: str) -> dict:
    # a candidate is picked on the tuning split, so it needs tuning predictions; a baseline is what the finalist must
    # beat on held-out, so it may come with held-out predictions alone
    if not isinstance(e, dict) or not e.get("name") or not (e.get("tuning") or (role == "baselines" and e.get("heldout"))):
        raise JudgeError(f"each of {role} is a mapping with name and tuning (and heldout)"
                         + ("; a baseline may have heldout alone" if role == "baselines" else ""))
    if extra := sorted(set(e) - ENTRY):
        raise JudgeError(f"{role} {e['name']}: unknown field(s) {', '.join(extra)}")
    if "models" in e and (not isinstance(e["models"], list) or not all(isinstance(x, str) and x for x in e["models"])):
        raise JudgeError(f"{role} {e['name']}: models is a list of model ids, [] for a rule")
    out = {**e}
    for f in ("tuning", "heldout", "code"):
        if e.get(f):
            out[f] = str(Path(e[f]) if Path(e[f]).is_absolute() else base / e[f])
    if e.get("python") and not Path(e["python"]).is_absolute():
        out["python"] = str(base / e["python"])
    return out


def load_spec(path: str | Path) -> dict:
    p = Path(path)
    doc = yaml.safe_load(p.read_text())
    if not isinstance(doc, dict):
        raise JudgeError(f"{p} is not a mapping")
    if extra := sorted(set(doc) - SPEC):
        raise JudgeError(f"unknown field(s) in the spec: {', '.join(extra)}")
    base = p.resolve().parent
    doc["baselines"] = list(doc.get("baselines") or [])
    doc["candidates"] = list(doc.get("candidates") or [])
    # what `minipeek hosted run` wrote. rivals: each measured vendor is a baseline, another method the finalist must
    # beat. variants: each is a candidate, the same method run with another model; the tuning split picks among them
    files = [("baselines", rv) for rv in doc.pop("rivals", None) or []] + [("candidates", rv) for rv in doc.pop("variants", None) or []]
    for role, rv in files:
        rv = rv if isinstance(rv, dict) else {"file": rv}
        f = Path(rv["file"]) if Path(rv["file"]).is_absolute() else base / rv["file"]
        for b in (yaml.safe_load(f.read_text()) or {}).get("baselines") or []:
            e = {k: v for k, v in b.items() if k in ENTRY}
            e["name"] = str(rv.get("prefix") or "") + e["name"]  # two runs of the same vendors need different names
            for part in ("tuning", "heldout"):  # the prediction files sit beside the rivals file
                if e.get(part):
                    e[part] = str(f.parent / Path(e[part]).name)
            if e.get("code") and not Path(e["code"]).exists():
                e.pop("code")
            doc[role].append(e)
    for f in ("name", "key", "margin", "candidates", "baselines"):
        if doc.get(f) in (None, "", []):
            raise JudgeError(f"the spec needs {f}")
    if not isinstance(doc["margin"], (int, float)) or doc["margin"] < 0:
        raise JudgeError("margin is a number from 0 up, declared before the first read")
    spec = {**doc, "key": str(Path(doc["key"]) if Path(doc["key"]).is_absolute() else base / doc["key"]),
            "candidates": [_entry(e, base, "candidates") for e in doc["candidates"]],
            "baselines": [_entry(e, base, "baselines") for e in doc["baselines"]]}
    names = [e["name"] for e in spec["candidates"] + spec["baselines"]]
    if len(set(names)) != len(names):
        raise JudgeError("every candidate and baseline needs its own name")
    return spec


def _preds(path: str, split_ids: set, held: set, role: str) -> dict:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise JudgeError(f"{role}: {path} is not readable JSON: {e}") from None
    if not isinstance(doc, dict):
        raise JudgeError(f"{role}: {path} is {{object id: prediction}}")
    if leak := sorted(set(doc) & held) if held else []:
        raise JudgeError(f"{role}: {path} holds predictions for {len(leak)} held-out object(s) ({', '.join(leak[:3])}): "
                         "the tuning file carries tuning objects only")
    return {k: v for k, v in doc.items() if k in split_ids}


def judge(spec_path: str | Path, root: str | Path, no_heldout: bool = False, python_env: bool = True,
          ledger_dir: str | Path | None = None) -> dict:
    """Tuning finalist, then (unless no_heldout) the one held-out read. With a ledger (ledger_dir, or
    MINIPEEK_HELDOUT_LEDGER) the read is reserved there first under the spec's task, so no other home can read the same
    test set for that task again; see minipeek/ledger.py."""
    from . import ledger

    spec = load_spec(spec_path)
    key = measure.load_key(spec["key"])
    metric = spec.get("metric") or key.get("primary") or next(m for m in key["measures"] if m not in measure.LOWER)
    if metric not in key["measures"]:
        raise JudgeError(f"{metric} is not one of the key's measures ({', '.join(key['measures'])})")
    up = metric not in measure.LOWER
    tune, held = set(measure.split_ids(key, "tuning")), measure.heldout_set(key)
    made = {}
    for e in spec["candidates"]:
        made[e["name"]] = {"code": e.get("code"), "code_sha256": code_sha(e["code"]) if e.get("code") else None,
                           "command": e.get("command"), "models": e.get("models"),
                           "environment": environment(e.get("python")) if python_env else None,
                           "heldout_sealed_from_code": False}
    measure.trial(spec["key"], key)
    # tuning: every candidate against every baseline
    base_t = {b["name"]: _preds(b["tuning"], tune, held, f"baseline {b['name']}") for b in spec["baselines"] if b.get("tuning")}
    tuning = {}
    for e in spec["candidates"]:
        r = measure.run(key, _preds(e["tuning"], tune, held, f"candidate {e['name']}"), baselines=base_t,
                        primary=metric if up else None, split="tuning", candidate=e["name"])
        n = trials.record(root, json.loads(json.dumps(r, default=str)), note=f"judge {spec['name']}: {e['name']} (tuning)",
                          setting="isolated", tags={"judge": spec["name"], "candidate": e["name"],
                                                    "code_sha256": made[e["name"]]["code_sha256"]})["n"]
        score = r["measures"].get(metric)
        beats_all = all(choose.beats(score, b["measures"].get(metric), up, spec["margin"]) for b in r["baselines"].values())
        tuning[e["name"]] = {"score": score, "board": n, "beats_every_baseline_by_margin": beats_all,
                             "baselines": {b: x["measures"].get(metric) for b, x in r["baselines"].items()}}
    ranked = sorted(tuning, key=lambda n: (tuning[n]["score"] is None, -(tuning[n]["score"] or 0) if up else (tuning[n]["score"] or 0)))
    finalist = ranked[0]
    out = {"judge": spec["name"], "key": f"{key['dataset']}@{key['version']}", "key_sha256": measure._sha(key),
           "metric": metric, "margin": spec["margin"], "rule": choose.RULE, "made_by": made, "tuning": tuning,
           "finalist": finalist, "baselines": [b["name"] for b in spec["baselines"]], "basis": choose.basis(key)}
    if no_heldout:
        return {**out, "outcome": "tuning_finalist_only", "kept": False, "promotable": False,
                "heldout": None, "note": "--no-heldout: held-out was not read; the finalist is a tuning result only"}
    if key.get("development_of"):
        raise JudgeError("this is a development key (minipeek key dev): its held-out objects are development data. "
                         "Use --no-heldout here; the official held-out read runs where the official key is kept")
    fin = next(e for e in spec["candidates"] if e["name"] == finalist)
    if not fin.get("heldout") or any(not b.get("heldout") for b in spec["baselines"]):
        raise JudgeError("the held-out read needs heldout files for the finalist and every baseline")
    # the frozen submission: what a retry must send again byte for byte to resume rather than be refused
    attempt = ledger.attempt_id({"finalist": finalist, "metric": metric, "margin": spec["margin"],
                                 "code_sha256": made[finalist]["code_sha256"],
                                 "files": {e["name"]: ledger.file_sha(e["heldout"]) for e in [fin, *spec["baselines"]]}})
    led = ledger.root(ledger_dir)
    if led is not None:
        if not spec.get("task"):
            raise JudgeError(f"a held-out read under the ledger ({led}) names its task: the spec's task, as the "
                             "coordinator registered it")
        res = ledger.reserve(led, key, spec["task"], attempt, who={"judge": spec["name"], "home": str(root)})
        if res.get("state") == "scored":  # a retry of the read already recorded: its stored result, not a new look
            return {**res["result"], "ledger": {"test_set": res["test_set"], "task": res["task"], "attempt": attempt,
                                                "replayed": True}}
    t = state.table(root, choose.TABLE)
    hid = choose.heldout_id(spec["name"], key)
    if first := t.get(hid):
        # the same frozen bytes again resume an interrupted read; under the ledger, which decided above, they also
        # replay a finished one. Anything else is a second look.
        if first.get("attempt") != attempt or (first.get("status") != "started" and led is None):
            raise choose.Refused(f"held-out of {key['dataset']}@{key['version']} was already read for {spec['name']} "
                                 f"({first.get('run')}, board trial {first.get('board')}); it is read once. Freeze a new "
                                 "key version to look again")
    t.put({hid: {"run": f"judge:{spec['name']}", "status": "started", "finalist": finalist, "attempt": attempt}})
    base_h = {b["name"]: _preds(b["heldout"], held, set(), f"baseline {b['name']}") for b in spec["baselines"]}
    r = measure.run(key, _preds(fin["heldout"], held, set(), f"candidate {finalist}"), baselines=base_h,
                    primary=metric if up else None, split="heldout", candidate=finalist)
    v = measure.verdict(key, metric, r, r["baselines"]) if up else None
    n = trials.record(root, json.loads(json.dumps(r, default=str)), note=f"judge {spec['name']}: {finalist} (held-out)",
                      setting="isolated", tags={"judge": spec["name"], "candidate": finalist,
                                                "code_sha256": made[finalist]["code_sha256"]})["n"]
    score = r["measures"].get(metric)
    by_margin = all(choose.beats(score, b["measures"].get(metric), up, spec["margin"]) for b in r["baselines"].values())
    lows = {b: x["lower_end"] for b, x in (v or {}).get("baselines", {}).items()}
    low = min(lows.values()) if lows else None
    wins = bool(v and v["wins"])
    kept = by_margin and wins
    lab = key.get("labelling") if measure.model_labelled(key) else None
    runs_labeller = bool(lab and lab["model"].strip().lower() in {x.strip().lower() for x in fin.get("models") or []})
    basis = out["basis"]
    outcome = ({"held-out": "win", "model-labelled": "win_on_model_labels",
                "synthetic": "win_on_synthetic_data"}.get(basis, "win_on_proxy") if kept
               else "no_win_keep_baseline")
    promotable = kept and basis in ("held-out", "model-labelled", "synthetic") and not runs_labeller
    held_rec = {"status": "scored", "board": n, "finalist_score": score,
                "baseline_scores": {b: x["measures"].get(metric) for b, x in r["baselines"].items()},
                "beats_every_baseline_by_margin": by_margin, "measure_wins": wins, "interval_lower_end": low,
                "lower_end_by_baseline": lows, "objects": r["objects"], "refused": len(r["refused"])}
    # the candidates that were not picked, read in this same single read: shown beside the verdict, never part of it,
    # so a comparison of strategies keeps every loser's number
    also = {}
    for e in spec["candidates"]:
        if e["name"] != finalist and e.get("heldout"):
            also[e["name"]] = measure.score(key, _preds(e["heldout"], held, set(), f"candidate {e['name']}"), "heldout")["measures"].get(metric)
    if also:
        held_rec["also_read"] = also
    t.put({hid: {"run": f"judge:{spec['name']}", "status": "scored", "board": n, "finalist": finalist, "attempt": attempt}})
    rec = {**out, "heldout": held_rec, "kept": kept, "outcome": outcome, "promotable": promotable,
           **({"not_promotable": "the finalist runs the labeller's own model"} if kept and runs_labeller else {})}
    if led is not None:
        rec = json.loads(json.dumps(rec, default=str))
        done = ledger.finish(led, key, spec["task"], attempt, rec)
        rec = {**done["result"], "ledger": {"test_set": done["test_set"], "task": done["task"], "attempt": attempt}}
    return rec


def strategies(spec: dict, rec: dict) -> list[dict]:
    """Every candidate and baseline as one row: what it is made of (its steps: the extractors, which feeds which), its
    scores, what an item costs and takes, and what it depends on. The losers stay in the record."""
    held = rec.get("heldout") or {}
    rows = []
    for role, entries in (("candidate", spec["candidates"]), ("baseline", spec["baselines"])):
        for e in entries:
            steps = e.get("steps") or []
            t = (rec.get("tuning") or {}).get(e["name"], {}).get("score") if role == "candidate" else next(
                (x["baselines"].get(e["name"]) for x in (rec.get("tuning") or {}).values()), None)
            h = (held.get("finalist_score") if e["name"] == rec.get("finalist") else
                 (held.get("baseline_scores") or {}).get(e["name"], (held.get("also_read") or {}).get(e["name"])))
            rows.append({"name": e["name"], "role": "finalist" if e["name"] == rec.get("finalist") else role,
                         "one_shot": bool(e.get("one_shot")) or len(steps) <= 1,
                         "steps": [x.get("name") if isinstance(x, dict) else str(x) for x in steps],
                         "tuning": t, "heldout": h, "cost_usd_per_item": e.get("cost_usd_per_item"),
                         "seconds_per_item": e.get("seconds_per_item"), "depends_on": e.get("models")})
    return rows


def ship(rows: list[dict], margin: float, higher: bool = True) -> dict | None:
    """Which route to ship once the blind test is read, by the method's tie rule (docs/METHOD.md, 7). Routes within
    the margin of the best held-out score are a tie on accuracy. Among them: the cheapest per item (an unknown cost
    after a known one), then one with no outside dependency, then the fastest, then the one with the fewest steps.
    It is the answer to "what do I run", and is given whether or not the finalist won."""
    read = [r for r in rows if r.get("heldout") is not None]
    if not read:
        return None
    best = max(r["heldout"] for r in read) if higher else min(r["heldout"] for r in read)
    tied = [r for r in read if (best - r["heldout"] if higher else r["heldout"] - best) <= margin]
    pick = min(tied, key=lambda r: (r["cost_usd_per_item"] is None, r["cost_usd_per_item"] or 0.0, bool(r["depends_on"]),
                                    r["seconds_per_item"] is None, r["seconds_per_item"] or 0.0, len(r["steps"]), r["name"]))
    return {"route": pick["name"], "heldout": pick["heldout"], "best_heldout": best,
            "tied_within_margin": sorted(r["name"] for r in tied if r is not pick),
            "rule": "within the margin of the best: the cheapest per item, then no outside dependency, then the fastest, then the fewest steps"}


def table(rows: list[dict], metric: str) -> str:
    def cell(v):
        return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else ", ".join(map(str, v)) if isinstance(v, list) else str(v))

    head = ["strategy", "role", "extractors", f"{metric} tuning", "held-out", "USD per item", "seconds per item", "depends on"]
    body = [[r["name"], r["role"], ("one call" if r["one_shot"] and not r["steps"] else " -> ".join(r["steps"])),
             cell(r["tuning"]), cell(r["heldout"]), cell(r["cost_usd_per_item"]), cell(r["seconds_per_item"]), cell(r["depends_on"])]
            for r in rows]
    width = [max(len(str(x[i])) for x in [head] + body) for i in range(len(head))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(row, width)).rstrip() for row in [head] + body)


def main(a) -> int:
    from .store import Store

    try:
        rec = judge(a.spec, Store(a.home).root, no_heldout=a.no_heldout, ledger_dir=getattr(a, "ledger", None))
    except (JudgeError, measure.MeasureError, choose.ChooseError, OSError) as e:
        print(f"judge: {e}", file=sys.stderr)
        return 2
    rec["strategies"] = strategies(load_spec(a.spec), rec)
    if (sh := ship(rec["strategies"], rec.get("margin") or 0.0)) is not None:
        rec["ship"] = sh
    text = json.dumps(rec, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text if a.json else
          f"{rec['outcome']}: finalist {rec['finalist']}"
          + (f", held-out {rec['heldout']['finalist_score']} (lower end {rec['heldout']['interval_lower_end']})"
             if rec.get("heldout") else " (tuning only)"))
    if getattr(a, "table", False) and not a.json:
        print(table(rec["strategies"], rec.get("metric") or "score"))
    if rec.get("ship") and not a.json:
        sh = rec["ship"]
        print(f"ship: {sh['route']} ({sh['heldout']})" + (f", tied within the margin with {', '.join(sh['tied_within_margin'])}" if sh["tied_within_margin"] else ""))
    return 0


def add_parser(sub) -> None:
    s = sub.add_parser("judge", help="score prediction files any code made (code and environment recorded): tuning "
                                     "finalist, then one held-out read against every baseline, measure's verdict")
    s.add_argument("spec", help="YAML: name, key, metric, margin, candidates and baselines with their prediction files")
    s.add_argument("--no-heldout", action="store_true", help="stop at the tuning finalist; held-out is not read")
    s.add_argument("--out", help="write the record here (a record folder's choice.json, for publish)")
    s.add_argument("--ledger", help="the coordinator's held-out ledger (default $MINIPEEK_HELDOUT_LEDGER): one read per "
                                    "test set and task across every home")
    s.add_argument("--json", action="store_true", help="print the whole record")
    s.add_argument("--table", action="store_true", help="also print every strategy: its extractors, scores, cost and time per item")
