"""`minipeek routes`: from the representation you have to the one you want, through extractors that fit by type.

    minipeek routes CATALOG.yaml --have video --want sections        every route, with its cost and time per item
    minipeek routes CATALOG.yaml --readers timeline                  every extractor that can read a representation
    minipeek routes CATALOG.yaml --have video --want sections hooks  several targets: shared steps are counted once
    minipeek routes CATALOG.yaml --have video --want sections --judge   candidate entries for a `minipeek judge` spec

A representation is a named set of typed fields. An extractor reads fields and writes fields, as a record's
plugin.yaml already says (`reads:`, `writes:`). Nothing else is declared: an extractor can run when every field it
reads is there with the same type, and a route is a sequence of extractors that ends with every field of the wanted
representation there. One call of a hosted model that reads the raw input and writes the target is a route of one
step, so it sits in the same list as every decomposition.

The catalog:

    representations:
      video:    {fields: {video: file}}
      timeline: {fields: {cuts: json, words: json, text_lines: json}}
      sections: {fields: {spans: json}}
    extractors:
      cutter:      {reads: {video: file}, writes: {cuts: json}, cost_usd_per_item: 0.0, seconds_per_item: 0.4}
      transcriber: {record: records/transcriber/v1}        # reads, writes and parameters come from its plugin.yaml
      reader:      {reads: {video: file}, writes: {spans: json}, cost_usd_per_item: 0.045, seconds_per_item: 8, one_shot: true}
    pipelines:
      timeline_builder: [cutter, transcriber, text_reader]  # a pipeline is one extractor: what its steps read and do
                                                            # not make themselves, to everything they write

A pipeline may be a step of another pipeline. Cost and time per item are summed over a route's steps; an extractor
with no number counts as unknown, and the route says so. `compose` writes a route as one record folder whose run.py
runs the steps in order, each on the fields made so far, so a route is published and judged like any extractor.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml


class RouteError(ValueError):
    pass


def load(path: str | Path) -> dict:
    p = Path(path)
    doc = yaml.safe_load(p.read_text()) or {}
    reps = {n: dict((r or {}).get("fields") or {}) for n, r in (doc.get("representations") or {}).items()}
    if not reps:
        raise RouteError(f"{p}: representations is missing: each is a name with fields: {{field: type}}")
    ex: dict[str, dict] = {}
    for n, e in (doc.get("extractors") or {}).items():
        e = dict(e or {})
        if e.get("record"):
            folder = Path(e["record"]) if Path(e["record"]).is_absolute() else p.parent / e["record"]
            plug = yaml.safe_load((folder / "plugin.yaml").read_text()) or {}
            e = {"reads": plug.get("reads") or {}, "writes": plug.get("writes") or {}, **e, "record": str(folder)}
        if not isinstance(e.get("reads"), dict) or not isinstance(e.get("writes"), dict) or not e["writes"]:
            raise RouteError(f"extractor {n}: reads and writes are {{field: type}}, and it writes at least one field")
        ex[n] = e
    for n, steps in (doc.get("pipelines") or {}).items():
        ex[n] = {"steps": list(steps)}
    for n in list(ex):
        if "steps" in ex[n]:
            ex[n] = pipeline(ex, n)
    return {"path": p, "representations": reps, "extractors": ex}


def pipeline(ex: dict, name: str, seen: tuple = ()) -> dict:
    """A pipeline as one extractor: it reads what its steps read and do not make themselves, and writes all they write."""
    if name in seen:
        raise RouteError(f"pipeline {name} contains itself: {' -> '.join(seen + (name,))}")
    steps = ex[name]["steps"]
    reads: dict = {}
    made: dict = {}
    cost: float | None = 0.0
    secs: float | None = 0.0
    for s in steps:
        if s not in ex:
            raise RouteError(f"pipeline {name}: no extractor named {s}")
        e = pipeline(ex, s, seen + (name,)) if "steps" in ex[s] and "reads" not in ex[s] else ex[s]
        for f, t in e["reads"].items():
            if f in made:
                if made[f] != t:
                    raise RouteError(f"pipeline {name}: {s} reads {f} as {t}, but an earlier step writes it as {made[f]}")
            else:
                reads[f] = t
        made.update(e["writes"])
        cost = None if cost is None or e.get("cost_usd_per_item") is None else cost + e["cost_usd_per_item"]
        secs = None if secs is None or e.get("seconds_per_item") is None else secs + e["seconds_per_item"]
    return {"steps": steps, "reads": reads, "writes": made, "cost_usd_per_item": cost, "seconds_per_item": secs}


def can_read(e: dict, fields: dict) -> bool:
    return all(fields.get(f) == t for f, t in e["reads"].items())


def readers(cat: dict, representation: str) -> list[str]:
    """Every extractor that can run on a representation alone: each field it reads is one of its fields, same type."""
    fields = _fields(cat, [representation])
    return sorted(n for n, e in cat["extractors"].items() if e["reads"] and can_read(e, fields))


def _fields(cat: dict, names: list[str]) -> dict:
    out: dict = {}
    for n in names:
        if n not in cat["representations"]:
            raise RouteError(f"no representation named {n}; the catalog has {', '.join(sorted(cat['representations']))}")
        out.update(cat["representations"][n])
    return out


def find(cat: dict, have: list[str], want: list[str], max_steps: int = 6, limit: int = 50) -> list[dict]:
    """Every route from `have` to `want`, shortest first: a list of extractor names where each one can read what is
    there when it runs, every step adds a field that was missing, and every field of `want` is there at the end. A
    step that adds nothing new is never taken, so a route has no idle steps."""
    start, goal = _fields(cat, have), _fields(cat, want)
    ex = cat["extractors"]
    found: list[tuple] = []
    seen_sets: set = set()

    def walk(fields: dict, steps: tuple):
        if all(fields.get(f) == t for f, t in goal.items()):
            if frozenset(steps) not in seen_sets:
                seen_sets.add(frozenset(steps))
                found.append(steps)
            return
        if len(steps) >= max_steps or len(found) >= limit:
            return
        for n in sorted(ex):
            e = ex[n]
            if n in steps or not can_read(e, fields) or all(fields.get(f) == t for f, t in e["writes"].items()):
                continue
            walk({**fields, **e["writes"]}, steps + (n,))

    walk(start, ())
    # a route with a step it does not need is another route with noise: keep the ones no shorter route is inside
    minimal = [s for s in found if not any(set(o) < set(s) for o in found)]
    return sorted((describe(cat, list(s)) for s in minimal), key=lambda r: (len(r["steps"]), r["cost_usd_per_item"] is None, r["cost_usd_per_item"] or 0))


def describe(cat: dict, steps: list[str]) -> dict:
    ex = cat["extractors"]
    cost = None if any(ex[s].get("cost_usd_per_item") is None for s in steps) else round(sum(ex[s]["cost_usd_per_item"] for s in steps), 6)
    secs = None if any(ex[s].get("seconds_per_item") is None for s in steps) else round(sum(ex[s]["seconds_per_item"] for s in steps), 3)
    return {"steps": steps, "one_shot": len(steps) == 1 and bool(ex[steps[0]].get("one_shot")), "cost_usd_per_item": cost,
            "seconds_per_item": secs, "unknown_cost": [s for s in steps if ex[s].get("cost_usd_per_item") is None]}


def shared(cat: dict, have: list[str], wants: list[str]) -> dict:
    """The cheapest route to each of several targets, and the cost when a step two targets share is run once."""
    best = {}
    for w in wants:
        r = find(cat, have, [w])
        if not r:
            raise RouteError(f"no route from {', '.join(have)} to {w}")
        best[w] = min(r, key=lambda x: (x["cost_usd_per_item"] is None, x["cost_usd_per_item"] or 0, len(x["steps"])))
    ex = cat["extractors"]

    def leaves(names: list[str]) -> list[str]:  # a pipeline is its steps: one of them is never counted beside it
        out: list[str] = []
        for n in names:
            out += leaves(ex[n]["steps"]) if "steps" in ex[n] else [n]
        return out

    once = sorted({s for r in best.values() for s in leaves(r["steps"])})
    known = all(ex[s].get("cost_usd_per_item") is not None for s in once)
    apart = None if any(r["cost_usd_per_item"] is None for r in best.values()) else round(sum(r["cost_usd_per_item"] for r in best.values()), 6)
    return {"routes": best, "steps_run_once": once,
            "shared_steps": sorted(s for s in once if sum(s in leaves(r["steps"]) for r in best.values()) > 1),
            "cost_usd_per_item_apart": apart,
            "cost_usd_per_item_shared": round(sum(ex[s]["cost_usd_per_item"] for s in once), 6) if known else None}


RUN = '''"""{name}: a route of {n} extractors run in order, each on the fields made so far. Written by `minipeek routes
--compose`; the steps are the record folders named in STEPS."""
import importlib.util
from pathlib import Path

STEPS = {steps!r}


def _load(folder):
    spec = importlib.util.spec_from_file_location("step_" + Path(folder).parent.name, Path(folder) / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(item, params=None):
    fields = dict(item)
    for name, folder in STEPS:
        out = _load(folder).run(fields, (params or {{}}).get(name))
        fields.update(out or {{}})
    return {{k: fields[k] for k in {writes!r} if k in fields}}
'''


def compose(cat: dict, steps: list[str], out: str | Path, name: str, version: str = "v1") -> dict:
    """A route as one record folder: it reads what the route reads, writes what it writes, and runs the steps' records."""
    ex = cat["extractors"]
    flat: list[str] = []
    for s in steps:
        flat += ex[s]["steps"] if "steps" in ex[s] else [s]
    if missing := [s for s in flat if not ex[s].get("record")]:
        raise RouteError(f"a composed record runs record folders; these steps name none: {', '.join(missing)}")
    as_one = pipeline({**ex, name: {"steps": flat}}, name)
    d = Path(out) / name / version
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.py").write_text(RUN.format(name=name, n=len(flat), steps=[(s, ex[s]["record"]) for s in flat], writes=sorted(as_one["writes"])))
    (d / "plugin.yaml").write_text(yaml.safe_dump({
        "name": name, "version": version, "visibility": "private",
        "description": "A route of extractors run in order: " + " -> ".join(flat) + ".",
        "reads": as_one["reads"], "writes": as_one["writes"], "pieces": False, "code": "run.py", "requires": ["minipeek"],
        "tools": [], "parameters": {}, "resources": {"cpus": 1, "memory_gb": 1, "timeout_s": 600}}, sort_keys=False))
    return {"record": str(d), "steps": flat, "reads": as_one["reads"], "writes": as_one["writes"]}


def add_parser(sub) -> None:
    p = sub.add_parser("routes", help="routes from the representation you have to the one you want, through extractors that fit by type")
    p.add_argument("catalog")
    p.add_argument("--have", nargs="+", help="the representation(s) you start from")
    p.add_argument("--want", nargs="+", help="the representation(s) you want; several: shared steps are counted once")
    p.add_argument("--readers", metavar="REPRESENTATION", help="list every extractor that can read it")
    p.add_argument("--judge", action="store_true", help="print each route as a candidate entry for a `minipeek judge` spec")
    p.add_argument("--compose", nargs="+", metavar="STEP", help="write these steps, in order, as one record folder")
    p.add_argument("--name", help="with --compose: the record's name")
    p.add_argument("--out", default="record", help="with --compose: where the record folder goes")
    p.add_argument("--max-steps", type=int, default=6)


def main(a) -> int:
    cat = load(a.catalog)
    if a.readers:
        print(json.dumps({"representation": a.readers, "readers": readers(cat, a.readers)}, indent=1))
        return 0
    if a.compose:
        if not a.name:
            raise RouteError("--compose needs --name")
        print(json.dumps(compose(cat, a.compose, a.out, a.name), indent=1))
        return 0
    if not a.have or not a.want:
        raise RouteError("say --have and --want, or --readers, or --compose")
    if len(a.want) > 1:
        print(json.dumps(shared(cat, a.have, a.want), indent=1))
        return 0
    found = find(cat, a.have, a.want, a.max_steps)
    if a.judge:
        print(yaml.safe_dump({"candidates": [{"name": "-".join(r["steps"]), "steps": r["steps"], "one_shot": r["one_shot"],
                                             "cost_usd_per_item": r["cost_usd_per_item"], "seconds_per_item": r["seconds_per_item"],
                                             "tuning": f"out/{'-'.join(r['steps'])}.tuning.json"} for r in found]}, sort_keys=False))
    else:
        print(json.dumps({"have": a.have, "want": a.want, "routes": found}, indent=1))
    return 0 if found else 1
