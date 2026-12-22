"""The trial log: every `minipeek measure` run kept with what it tried, what it cost and how fast it was.

    minipeek measure KEY PREDICTED --note "cut on audio energy too" --cost 0.0004 --seconds 1.2
    minipeek board                                 # each answer key, its trials and the leader
    minipeek board DATASET --by cut_f1             # every trial, and which is best, cheapest and fastest
    minipeek measure KEY PREDICTED --namespace NS --retriever R --searches labels.json      # search quality counts too

A trial is one row of the store's `trials` state table (state.py), trial:<dataset>:<n>: the measure result with all it
was computed from, and
  note      the hypothesis          next   what to try after it        tags  anything else, NAME=VALUE
  setting   isolated (given correct inputs) or chained (from the raw file, with the errors of the steps before it)
  cost_usd, seconds   per object, as the person or agent running it measured them; empty when nobody did
  search    the same trial through a retriever, stages and all: NDCG@10, recall and the rest, query by query

Trials are compared only when they answer the same questions: one answer key's exact contents, one split and one setting
at a time. The best trial has the highest score. The cheapest and the fastest are picked among those that tie with it:
the lower end of the 95% interval of the paired difference is not above zero (measure.lower_end). A trial whose cost or
time nobody measured is never called cheapest or fastest.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import measure, state

SEARCH = ("ndcg10", "f2", "f1", "recall", "precision", "mrr")  # evaluate()'s per-query scores, as search_<name>
SETTINGS = ("isolated", "chained")


def _rid(dataset: str, n: int) -> str:
    return f"trial:{dataset}:{n}"


def _import(t, root: Path) -> None:
    """<store>/trials/<dataset>/<n>.json, as an older minipeek kept trials: imported once, each file renamed."""
    d = root / "trials"
    files = sorted((f for f in d.glob("*/*.json") if f.stem.isdigit()), key=lambda f: (f.parent.name, int(f.stem))) if d.is_dir() else []
    rows = {}
    for f in files:
        rec = json.loads(f.read_text())
        rows[_rid(rec["result"]["dataset"], int(rec.get("n") or f.stem))] = rec
    if rows:
        state.import_rows(t, rows)
        for f in files:
            state.mark_imported(f)


def _log(root: str | Path):
    return state.table(root, "trials", _import)


def record(root: str | Path, result: dict, note: str | None = None, cost_usd: float | None = None,
           seconds: float | None = None, setting: str | None = None, next: str | None = None,
           tags: dict | None = None, search: dict | None = None) -> dict:
    """Keep one trial; answers it with its number."""
    if setting is not None and setting not in SETTINGS:
        raise measure.MeasureError(f"setting is one of {', '.join(SETTINGS)}")
    for name, v in (("cost", cost_usd), ("seconds", seconds)):
        if v is not None and not 0 <= v < float("inf"):
            raise measure.MeasureError(f"{name} is a number from 0 up")
    t = {"at": time.time(), "note": note, "setting": setting, "cost_usd": cost_usd, "seconds": seconds, "next": next,
         "tags": tags or {}, "search": search, "result": result}
    ds, got = result["dataset"], {}

    def next_number(tb):  # two processes may finish at once: the commit that loses its number runs this again
        got["n"] = 1 + max((p["n"] for p in _of(tb, ds)), default=0)
        got["row"] = json.loads(json.dumps({"n": got["n"], **t}, default=str))
        return {_rid(ds, got["n"]): got["row"]}
    _log(root).update(next_number)
    from . import progress

    tg = tags or {}
    progress.note("trial", root, dataset=f"{ds}@{result.get('version')}", split=result.get("split"),
                  extractor=tg.get("judge") or tg.get("model") or tg.get("extractor"),
                  candidate=tg.get("candidate") or result.get("candidate"), note=note, trial=got["n"],
                  score={m: v for m, v in (result.get("measures") or {}).items() if isinstance(v, (int, float))},
                  seconds=seconds)
    return got["row"]


def _of(tb, dataset: str) -> list[dict]:
    return [p for p in tb.rows(f"trial:{dataset}:").values() if p["result"]["dataset"] == dataset]


def load(root: str | Path, dataset: str) -> list[dict]:
    return sorted(_of(_log(root), dataset), key=lambda p: p["n"])


def measures_of(t: dict) -> list[str]:
    """What a trial can be ranked on: the key's measures from 0 to 1, then its search scores."""
    s = (t.get("search") or {}).get("overall") or {}
    return [m for m in t["result"]["measures"] if m not in measure.LOWER] + [f"search_{m}" for m in SEARCH if m in s]


def _items(t: dict, by: str) -> dict[str, float]:
    if by.startswith("search_"):
        return {f"{q['query_id']}/{q['query_id']}": q[by[7:]] for q in (t.get("search") or {}).get("queries") or []}
    return measure.items(t["result"]["inputs"]["key"], t["result"], by)


def _score(t: dict, by: str) -> float | None:
    return ((t.get("search") or {}).get("overall") or {}).get(by[7:]) if by.startswith("search_") else t["result"]["measures"].get(by)


def _groups(ts: list[dict]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for t in ts:
        out.setdefault((t["result"]["key_sha256"], t["result"]["split"], t.get("setting")), []).append(t)
    return out


def _table(ts: list[dict], by: str) -> dict:
    """Trials that answer the same questions, and the picks among them on `by`."""
    scored = [t for t in ts if _score(t, by) is not None]
    whole = [t for t in scored if not t["result"]["refused"]]
    best = max(whole, key=lambda t: _score(t, by), default=None)
    ties, rows = [], []
    for t in ts:
        behind = None
        if best is not None and t in whole:
            a, b = _items(best, by), _items(t, by)
            if a.keys() == b.keys():
                behind = round(measure.lower_end({k: a[k] - b[k] for k in a}), 4)
                if behind <= 0:
                    ties.append(t)
        r = t["result"]
        s = (t.get("search") or {}).get("overall")
        rows.append({k: t.get(k) for k in ("n", "at", "note", "next", "setting", "cost_usd", "seconds", "tags")}
                    | {"name": r["candidate"], "score": _score(t, by), "measures": r["measures"], "objects": r["objects"],
                       "refused": len(r["refused"]), "missing": len(r["missing"]), "revision": r["revision"],
                       "wins": r["verdict"]["wins"], "decided_on": r["verdict"]["measure"], "baselines": r["verdict"]["baselines"],
                       "search": s and {**s, "retriever": t["search"].get("retriever"), "stages": t["search"].get("stages")},
                       "ties_best": t in ties})
    least = lambda k: min((t for t in ties if t.get(k) is not None), key=lambda t: (t[k], -_score(t, by)), default={}).get("n")  # noqa: E731
    r = ts[0]["result"]
    return {"split": r["split"], "setting": ts[0].get("setting"), "version": r["version"], "key_sha256": r["key_sha256"],
            "truth": r["truth"], "basis": measure.basis_words((r.get("inputs") or {}).get("key") or {"truth": r["truth"]}), "by": by, "trials": rows, "best": best and best["n"],
            "cheapest": least("cost_usd"), "fastest": least("seconds")}


def board(root: str | Path, dataset: str, by: str | None = None) -> dict:
    """Every trial of one answer key, in tables whose trials can be compared, the latest table first."""
    ts = load(root, dataset)
    if not ts:
        raise measure.MeasureError(f"no trials of {dataset!r}")
    can = list(dict.fromkeys(m for t in ts for m in measures_of(t)))
    by = by or ts[-1]["result"]["verdict"]["measure"]
    if by not in can:
        raise measure.MeasureError(f"no trial has {by}; rank on one of {', '.join(can)}")
    tables = [_table(g, by) for g in _groups(ts).values()]
    return {"dataset": ts[-1]["result"]["dataset"], "by": by, "rank_on": can,
            "tables": sorted(tables, key=lambda x: -x["trials"][-1]["n"])}


def objects(root: str | Path, dataset: str, n: int, by: str) -> list[dict]:
    """One trial object by object (or search by search), the worst first, with each baseline's score beside it."""
    t = next((t for t in load(root, dataset) if t["n"] == n), None)
    if t is None:
        raise measure.MeasureError(f"no trial {n} of {dataset!r}")
    if by not in measures_of(t):
        raise measure.MeasureError(f"trial {n} has no {by}")
    key = t["result"]["inputs"]["key"]
    base = {} if by.startswith("search_") else {b: measure.items(key, s, by) for b, s in t["result"]["baselines"].items()}
    refused = {} if by.startswith("search_") else t["result"]["refused"]
    rows = [{"object": k.split("/", 1)[1], "score": v, "baselines": {b: s.get(k) for b, s in base.items()},
             "why": refused.get(k.split("/", 1)[1])} for k, v in _items(t, by).items()]
    return sorted(rows, key=lambda r: (r["score"], r["object"]))


def listing(root: str | Path) -> list[dict]:
    """One line per answer key, the latest first: how many trials, and the leader of its latest table."""
    out = []
    for ds in dict.fromkeys(p["result"]["dataset"] for p in _log(root).rows("trial:").values()):
        if ts := load(root, ds):
            t = board(root, ds)["tables"][0]
            lead = next((r for r in t["trials"] if r["n"] == t["best"]), None)
            out.append({"dataset": ts[-1]["result"]["dataset"], "trials": len(ts), "at": ts[-1]["at"], "by": t["by"],
                        "basis": t["basis"], "truth": t["truth"], "split": t["split"], "best": lead and lead["name"],
                        "score": lead and lead["score"]})
    return sorted(out, key=lambda r: -r["at"])
