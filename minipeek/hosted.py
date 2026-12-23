"""`minipeek hosted`: every vendor's hosted model as a rival, on the same cases as the candidates.

    minipeek hosted list [--live]        each vendor: the model it runs with, how it is reached, or why it is absent
    minipeek hosted run SPEC.yaml        the plan: vendors, models, calls. Nothing is sent
    minipeek hosted run SPEC.yaml --go   send, and write one prediction file per vendor

Which vendors there are, the model each runs with and the date those were read are data (contract/local.json,
llm.hosted). A vendor is reached with its own key when that key is in the environment, else through the aggregator's
one key. A vendor with neither is absent, with the reason written down: the comparison says which vendors it lacks.

The spec:

    key: sections.key.yaml
    items: items.json            # {object id: {text: "...", images: [paths], video: path}}: what a model is shown
    prompt: prompt.txt           # the instruction, the same for every vendor
    schema: prediction.schema.json   # optional: the JSON a model must answer with, in the form `minipeek measure` reads
    out: out/hosted
    vendors: [google, meta]      # default: every vendor in the table
    models: {google: <model id>} # optional: pin a model per vendor (default: the table's)
    max_calls: 500               # refused when the plan needs more

A model is shown an object's items and the prompt, never the key's answers. Only tuning objects are sent unless
--heldout (refused on a key with test: null). Every call may bill and sends the items to that vendor: the plan is
printed first and nothing is sent without --go. Answers are cached per vendor, model, prompt and item, so a rerun
sends only what is missing.

It writes out/<vendor>.tuning.json (and .heldout.json), and out/rivals.yaml: a `baselines:` list ready for a
`minipeek judge` spec, plus `absent:` (vendor and reason).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from . import defaults, measure


class HostedError(ValueError):
    pass


SPEC = {"key", "items", "prompt", "schema", "out", "vendors", "models", "max_calls"}


def table() -> dict:
    return defaults.get("llm.hosted") or {}


def route(vendor: str, model: str | None = None) -> dict:
    """How `vendor` is reached now: {vendor, provider, model, via} or {vendor, absent: why}."""
    from . import llm

    t, specs = table(), llm._providers()
    v = (t.get("vendors") or {}).get(vendor)
    if v is None:
        raise HostedError(f"unknown vendor {vendor!r}; the table has {', '.join(sorted(t.get('vendors') or {}))}")
    wanted = []
    direct = v.get("provider")
    if direct:
        if llm._key(specs[direct]):
            if model or v.get("model"):
                return {"vendor": vendor, "provider": direct, "model": model or v["model"], "via": "direct"}
            wanted.append(f"a model named for {vendor} in the spec's models")
        else:
            wanted.append((specs[direct].get("keys") or [direct])[0])
    agg = t.get("aggregator")
    if agg and v.get("aggregated"):
        if llm._key(specs[agg]):
            m = model or v["aggregated"]
            if "/" not in m:
                m = v["aggregated"].split("/")[0] + "/" + m
            return {"vendor": vendor, "provider": agg, "model": m, "via": "aggregator"}
        wanted.append((specs[agg].get("keys") or [agg])[0])
    return {"vendor": vendor, "absent": "no key: set " + " or ".join(wanted)}


def routes(vendors: list[str] | None = None, models: dict | None = None) -> list[dict]:
    return [route(v, (models or {}).get(v)) for v in (vendors or list(table().get("vendors") or {}))]


def live(fetch: Callable[[str], dict] | None = None) -> dict[str, list[str]]:
    """Per vendor, the catalog's models released after the table's date, newest first: what a rerun should consider."""
    import urllib.request

    t = table()
    if fetch is None:
        def fetch(url: str) -> dict:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=30) as r:
                return json.loads(r.read())
    since = time.mktime(time.strptime(t["as_of"], "%Y-%m-%d"))
    rows = fetch(t["catalog"]).get("data") or []
    out: dict[str, list[str]] = {}
    for vendor, v in (t.get("vendors") or {}).items():
        prefix = (v.get("aggregated") or "").split("/")[0]
        new = sorted((r for r in rows if prefix and r["id"].startswith(prefix + "/") and ":" not in r["id"]
                      and (r.get("created") or 0) > since), key=lambda r: -(r.get("created") or 0))
        out[vendor] = [r["id"] for r in new]
    return out


def _sha(x: Any) -> str:
    return hashlib.sha256(x if isinstance(x, bytes) else json.dumps(x, sort_keys=True).encode()).hexdigest()


def load(spec_path: str | Path) -> dict:
    p = Path(spec_path)
    spec = yaml.safe_load(p.read_text()) or {}
    if not isinstance(spec, dict) or (extra := set(spec) - SPEC):
        raise HostedError(f"{p}: unknown field(s) {sorted(extra) if isinstance(spec, dict) else spec!r}; a spec has {sorted(SPEC)}")
    for need in ("key", "items", "prompt", "out"):
        if not spec.get(need):
            raise HostedError(f"{p}: {need} is missing")
    here = p.parent
    at = lambda x: (here / x) if not Path(x).is_absolute() else Path(x)  # noqa: E731
    items = json.loads(at(spec["items"]).read_text())
    if not isinstance(items, dict) or any(not isinstance(v, dict) or not (set(v) & {"text", "images", "video"}) for v in items.values()):
        raise HostedError("items is {object id: {text, images, video}}, each with at least one of them")
    return {"path": p, "here": here, "key_path": at(spec["key"]), "key": measure.load_key(at(spec["key"])), "items": items,
            "instruction": at(spec["prompt"]).read_text(), "prompt_path": at(spec["prompt"]),
            "schema": json.loads(at(spec["schema"]).read_text()) if spec.get("schema") else None, "out": at(spec["out"]),
            "vendors": spec.get("vendors"), "models": spec.get("models") or {}, "max_calls": int(spec.get("max_calls") or 500)}


def _ask(r: dict, instruction: str, item: dict, schema: dict | None, here: Path) -> tuple[Any, dict]:
    from . import llm

    at = lambda x: (here / x) if not Path(x).is_absolute() else Path(x)  # noqa: E731
    _, parsed = llm.generate(instruction, text=item.get("text"), images=[at(i).read_bytes() for i in item.get("images") or []] or None,
                             video=at(item["video"]) if item.get("video") else None, schema=schema, model=r["model"],
                             provider_name=r["provider"], temperature=None)
    return parsed, {k: llm.LAST.get(k, 0) for k in ("tokens_in", "tokens_out")}


def plan(s: dict, heldout: bool = False) -> dict:
    """What a run would send: per vendor its route and how many calls are not yet cached."""
    splits = {"tuning": measure.split_ids(s["key"], "tuning")}
    if heldout:
        splits["heldout"] = measure.split_ids(s["key"], "heldout")
    ids = [i for part in splits.values() for i in part]
    if missing := [i for i in ids if i not in s["items"]]:
        raise HostedError(f"items lacks {len(missing)} object(s) of the key, such as {missing[0]}")
    rows = []
    for r in routes(s["vendors"], s["models"]):
        if "absent" not in r:
            done = _cache(s, r)
            r["calls"] = sum(1 for i in ids if _cache_id(s, r, i) not in done)
        rows.append(r)
    return {"splits": splits, "ids": ids, "routes": rows, "calls": sum(r.get("calls", 0) for r in rows)}


def _cache_id(s: dict, r: dict, oid: str) -> str:
    return _sha([r["model"], s["instruction"], s["schema"], s["items"][oid], oid])


def _cache(s: dict, r: dict) -> dict:
    f = s["out"] / f"{r['vendor']}.calls.jsonl"
    return {x["cache"]: x for x in map(json.loads, f.read_text().splitlines())} if f.exists() else {}


def run(spec_path: str | Path, go: bool = False, heldout: bool = False, ask: Callable | None = None, log=print) -> dict:
    s = load(spec_path)
    p = plan(s, heldout)
    if not go:
        return {"sent": False, **p}
    if p["calls"] > s["max_calls"]:
        raise HostedError(f"the plan needs {p['calls']} calls, over max_calls {s['max_calls']}")
    s["out"].mkdir(parents=True, exist_ok=True)
    ask = ask or _ask
    baselines, absent = [], []
    for r in p["routes"]:
        if "absent" in r:
            absent.append({"vendor": r["vendor"], "reason": r["absent"]})
            continue
        done, f = _cache(s, r), s["out"] / f"{r['vendor']}.calls.jsonl"
        tokens = {"tokens_in": 0, "tokens_out": 0}
        errors = 0
        for oid in p["ids"]:
            cid = _cache_id(s, r, oid)
            if cid not in done:
                row = {"cache": cid, "id": oid, "model": r["model"], "via": r["via"]}
                try:
                    parsed, used = ask(r, s["instruction"], s["items"][oid], s["schema"], s["here"])
                    if not isinstance(parsed, dict):
                        raise HostedError("the answer was not a JSON object")
                    row.update(prediction=parsed, **used)
                except Exception as e:  # the object has no prediction and scores as missed; the run goes on
                    row["error"] = f"{type(e).__name__}: {e}"[:400]
                done[cid] = row
                with open(f, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            row = done[cid]
            errors += "error" in row
            for k in tokens:
                tokens[k] += int(row.get(k) or 0)
        entry = {"name": f"hosted-{r['vendor']}", "models": [r["model"]], "code": str(s["prompt_path"]),
                 "command": f"minipeek hosted run {s['path']} --go",
                 "note": f"reached {r['via']}; {errors} of {len(p['ids'])} objects had no answer; "
                         f"{tokens['tokens_in']} tokens in, {tokens['tokens_out']} out"}
        for split, ids in p["splits"].items():
            preds = {i: done[_cache_id(s, r, i)]["prediction"] for i in ids if "prediction" in done[_cache_id(s, r, i)]}
            out = s["out"] / f"{r['vendor']}.{split}.json"
            out.write_text(json.dumps(preds, indent=1))
            entry[split] = str(out)
        baselines.append(entry)
        if log:
            log(f"{r['vendor']}: {r['model']} ({r['via']}), {len(p['ids']) - errors} of {len(p['ids'])} answered")
    t = table()
    rivals = {"made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "table_as_of": t.get("as_of"),
              "prompt_sha256": _sha(s["instruction"].encode()), "baselines": baselines, "absent": absent}
    (s["out"] / "rivals.yaml").write_text(yaml.safe_dump(rivals, sort_keys=False))
    return {"sent": True, "rivals": str(s["out"] / "rivals.yaml"), **rivals}


def add_parser(sub) -> None:
    p = sub.add_parser("hosted", help="every vendor's hosted model as a rival on the same cases")
    s = p.add_subparsers(dest="hosted_cmd", required=True)
    ls = s.add_parser("list", help="each vendor: its model and route, or why it is absent")
    ls.add_argument("--live", action="store_true", help="also read the catalog: models each vendor released since the table's date")
    r = s.add_parser("run", help="plan the calls; with --go, send them and write one prediction file per vendor")
    r.add_argument("spec")
    r.add_argument("--go", action="store_true", help="send: every call may bill and shows the items to that vendor")
    r.add_argument("--heldout", action="store_true", help="also the held-out objects (their items, never their answers)")


def main(a) -> int:
    if a.hosted_cmd == "list":
        out: dict = {"as_of": table().get("as_of"), "vendors": routes()}
        if a.live:
            out["released_since"] = live()
        print(json.dumps(out, indent=1))
        return 0
    r = run(a.spec, go=a.go, heldout=a.heldout)
    if not r["sent"]:
        print(json.dumps({"plan": r["routes"], "objects": len(r["ids"]), "calls": r["calls"],
                          "next": "nothing was sent; rerun with --go"}, indent=1))
    else:
        print(json.dumps({k: r[k] for k in ("rivals", "absent")}, indent=1))
    return 0
