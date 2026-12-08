"""The registry's real-use questions: the lookups explore made in matrix runs, answered by what each run picked.

    python3 registry/marketplace/use_evals.py MATRIX.json [EXPERIMENT.json ...]   # appends to use_lookups.jsonl
    python3 registry/marketplace/use_evals.py --rebuild                           # use_lookups.jsonl -> evals.json

Every explore run looks the registry up once, with its goal and the kinds of data it was given
(minipeek.registry.lookup_query), and records the models and stages its winner ran (registry.picked) and whether that
beat round 0 on its held-out questions. Older matrix rows, from before explore logged the lookup, are read the same
way from their tree: the query's kinds are then the winner tree's buckets.

use_lookups.jsonl keeps every lookup, won or lost, one line per run (keyed by run id, newest wins). A run that won
becomes a question, family "use", whose right answers are the models it ran: a registry that serves explore well
names them in its top three. The 240 synthetic questions stay as they are; these sit beside them in evals.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
LOG = HERE / "use_lookups.jsonl"
EVALS = HERE.parent / "evals.json"


def _rows(path: Path):
    try:
        d = json.loads(path.read_text())
    except ValueError:  # a run that died before writing its record
        return
    if isinstance(d, dict) and "rows" in d:
        yield from (r for r in d["rows"] if isinstance(r, dict))
    elif isinstance(d, dict) and d.get("goal") and d.get("status"):  # one explore record (experiments/<id>.json)
        yield {"id": d.get("id"), "goal": d["goal"], "status": d["status"], "winner": d.get("winner"),
               "tree_json": d.get("tree"), "explore_heldout": d.get("heldout"), "registry": d.get("registry"),
               "kinds": sorted(d.get("samples") or {})}
    elif isinstance(d, list):
        yield from (r for r in d if isinstance(r, dict))


def lookup(r: dict) -> dict | None:
    from minipeek import registry

    if r.get("status") != "done" or not r.get("goal") or not r.get("tree_json"):
        return None
    reg = r.get("registry") or {}
    kinds = reg.get("kinds") or r.get("kinds") or sorted({b["bucket"] for b in r["tree_json"]})
    h = r.get("explore_heldout") or {}
    won = reg.get("won")
    if won is None and h.get("winner") is not None and h.get("baseline") is not None:
        won = h["winner"] > h["baseline"] + 1e-9
    return {"run": r.get("id"), "query": reg.get("query") or registry.lookup_query(r["goal"], kinds),
            "goal": r["goal"], "kinds": sorted(reg.get("kinds") or kinds), "winner": r.get("winner"),
            "picked": reg.get("picked") or registry.picked(r["tree_json"], r.get("winner") or ""),
            "won": won, "heldout": {k: h.get(k) for k in ("metric", "baseline", "winner", "queries")},
            "returned": (reg.get("models") or []) + (reg.get("stages") or []) or None,
            "logged": "explore" if reg.get("query") else "from the matrix row"}


def rebuild() -> dict:
    seen: dict[str, dict] = {}
    for line in LOG.read_text().splitlines() if LOG.exists() else []:
        x = json.loads(line)
        seen[x["run"]] = x
    # one question per distinct lookup: the union of what its winning runs picked (feature_search is in every answer,
    # so it says nothing about the lookup and is left out)
    from minipeek import registry

    qs: dict[tuple, set] = {}
    for x in seen.values():
        if not x["won"]:
            continue
        for kind in ("model", "stage"):  # explore looks models and stages up apart (registry.lookup_query)
            q = registry.lookup_query(x["goal"], x["kinds"], kind=kind)
            qs.setdefault((q, kind), set()).update(s for s in x["picked"] if s.startswith(kind + ":") and s != "stage:feature_search")
    use = [{"q": q, "expect": sorted(v), "inputs": {"kind": kind}, "family": "use"} for (q, kind), v in sorted(qs.items()) if v]
    ev = json.loads(EVALS.read_text())
    ev["questions"] = [q for q in ev["questions"] if q.get("family") != "use"] + use
    note = (" Family use: lookups explore made in matrix runs (marketplace/use_lookups.jsonl), each answered by the "
            "models its winning decomposition ran, from runs that beat round 0 (marketplace/use_evals.py).")
    if note not in ev.get("about", ""):
        ev["about"] = ev.get("about", "") + note
    EVALS.write_text(json.dumps(ev, indent=1) + "\n")
    return {"runs": len(seen), "won": sum(1 for x in seen.values() if x["won"]), "questions": len(use)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    if a.files:
        have = {json.loads(l)["run"]: l for l in LOG.read_text().splitlines()} if LOG.exists() else {}
        n = 0
        for f in a.files:
            for r in _rows(Path(f)):
                x = lookup(r)
                if x and x["run"]:
                    have[x["run"]] = json.dumps(x, sort_keys=True)
                    n += 1
        LOG.write_text("".join(v + "\n" for _, v in sorted(have.items())))
        print(json.dumps({"read": n, "logged": len(have)}))
    if a.rebuild or a.files:
        print(json.dumps(rebuild()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
