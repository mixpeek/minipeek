"""`minipeek hosted`: every vendor's hosted model as a rival, on the same cases as the candidates.

    minipeek hosted list [--live]        each vendor: the model it runs with, how it is reached, or why it is absent
    minipeek hosted run SPEC.yaml        the plan: vendors, models, calls. Nothing is sent
    minipeek hosted run SPEC.yaml --go   send, and write one prediction file per vendor
    minipeek hosted record SPEC.yaml --vendor V --name N    the winning vendor's setup as a record folder to publish
    minipeek hosted manifest SPEC.yaml --vendor V --name N  the same setup as a namespace manifest with no code, for Cloud
    minipeek hosted rerun SPEC.yaml RECORD [--go]   run that record on the spec's objects and score it against the key
    minipeek hosted label LABEL.yaml [--go]   an answer key labelled by one model in two or more passes (agreements only)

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
    providers: {<vendor>: <name>}  # optional: reach a vendor through a provider you name (llm.providers in
                                 # contract/local.json), such as a command on this machine that runs under an
                                 # account. Its calls are not billed per call; cost is not counted
    max_calls: 500               # refused when the plan needs more
    max_usd: 5                   # optional: stop asking once the hosts' own count of this run's cost reaches it
    workers: 6                   # optional: how many vendors are asked at the same time (default: the table's).
                                 # Each vendor still gets one call at a time
    max_tokens: 8000             # optional: the longest answer asked for (default: the table's). A host that reserves a
                                 # request's largest possible cost refuses the next ones when no limit is given
    share: {bucket: B, namespace: NS}   # optional: a video goes to a chat-protocol vendor as a link (`minipeek share`
                                        # uploads it to this Mixpeek bucket), not inside the request
    frames: {spread: 3, last: 5, last_seconds: 6}   # optional: an item's video is shown as pictures taken at these
                                 # times (or `frames: 8`, evenly spread), with a line saying when each was taken
    shots_pick: similar          # optional: which examples. order (default): the next ones by id. similar: the tuning
                                 # objects whose text is most like this object's, plus a little per shared item trait
    shots: 8                     # optional: worked examples. Each object is asked with the key's answers to up to
                                 # this many OTHER tuning objects (never its own, its group's or a held-out one's)

A model is shown an object's items and the prompt, never the key's answer to that object. With `shots`, it is also
shown other tuning objects with their answers, which teaches it the key's conventions the way a person is briefed.
A held-out object's examples come from tuning objects only, so its score stays blind. Only tuning objects are sent unless
--heldout (refused on a key with test: null). Every call may bill and sends the items to that vendor: the plan is
printed first and nothing is sent without --go. Answers are cached per vendor, model, prompt and item, so a rerun
sends only what is missing; a failed call is not kept and is asked again. A key that runs out of credit ends its
calls at once: the vendors left are absent and marked fixable, and one that answered only in part is marked incomplete. When a vendor's own key does not answer
(no credit, no access), the vendor is reached through the aggregator for the rest of the run.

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


SPEC = {"key", "items", "prompt", "schema", "out", "vendors", "models", "max_calls", "share", "shots", "max_tokens",
        "workers", "frames", "max_usd", "shots_pick", "providers"}
ANSWER = ("spans", "values", "text")  # the parts of a key's object that are its answer, in the form a prediction has


def table() -> dict:
    return defaults.get("llm.hosted") or {}


def route(vendor: str, model: str | None = None, provider: str | None = None) -> dict:
    """How `vendor` is reached now: {vendor, provider, model, via} or {vendor, absent: why}. A spec may name the
    provider itself (`providers: {vendor: name}`), such as a command on this machine that runs under an account."""
    from . import llm

    t, specs = table(), llm._providers()
    v = (t.get("vendors") or {}).get(vendor)
    if v is None:
        raise HostedError(f"unknown vendor {vendor!r}; the table has {', '.join(sorted(t.get('vendors') or {}))}")
    if provider:
        if provider not in specs:
            raise HostedError(f"providers names {provider!r} for {vendor}; the providers are {', '.join(sorted(specs))}")
        command = specs[provider]["protocol"] == "command"
        if not command and specs[provider].get("needs_key") and not llm._key(specs[provider]):
            return {"vendor": vendor, "absent": "no key: set " + (specs[provider].get("keys") or [provider])[0]}
        return {"vendor": vendor, "provider": provider, "via": "command" if command else "named",
                "model": model or (None if command else v.get("model")) or (specs[provider].get("default_model") if not command else None)
                or (f"{provider} default" if command else v["aggregated"])}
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


def _aggregated(r: dict, model: str | None = None) -> dict | None:
    """The same vendor through the aggregator, when its key is here; None when it is not."""
    from . import llm

    t = table()
    v, agg = t["vendors"][r["vendor"]], t.get("aggregator")
    if not agg or not v.get("aggregated") or not llm._key(llm._providers()[agg]):
        return None
    m = model or v["aggregated"]
    return {"vendor": r["vendor"], "provider": agg, "via": "aggregator", **({"share": r["share"]} if r.get("share") else {}),
            "model": m if "/" in m else v["aggregated"].split("/")[0] + "/" + m}


def _named(r: dict) -> None:
    """A measured run names its model. A command that runs under an account uses that account's own model when none
    is passed, and that changes without notice: two runs a day apart can be two models under one name."""
    if str(r.get("model", "")).endswith(" default"):
        raise HostedError(f"{r['vendor']} is reached through the command {r['provider']} with no model named, so the "
                          f"account's own model would answer and nothing would record which: name it (models: {{{r['vendor']}: <model id>}})")


def routes(vendors: list[str] | None = None, models: dict | None = None, providers: dict | None = None) -> list[dict]:
    return [route(v, (models or {}).get(v), (providers or {}).get(v)) for v in (vendors or list(table().get("vendors") or {}))]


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
            "share": spec.get("share"), "shots": int(spec.get("shots") or 0), "providers": spec.get("providers") or {}, "shots_pick": _pick(spec.get("shots_pick")), "frames": spec.get("frames"), "max_usd": float(spec["max_usd"]) if spec.get("max_usd") is not None else None, "workers": int(spec.get("workers") or table().get("workers") or 1),
            "max_tokens": int(spec.get("max_tokens") or table().get("max_tokens") or 0) or None, "vendors": spec.get("vendors"), "models": spec.get("models") or {}, "max_calls": int(spec.get("max_calls") or 500)}


def _pick(how: Any) -> str:
    if how not in (None, "order", "similar"):
        raise HostedError(f"shots_pick is order or similar, not {how!r}")
    return how or "order"


def _nearest(s: dict, oid: str, pool: list[str]) -> list[str]:
    """The pool ordered by likeness to the object: the cosine of their texts' vectors, plus a little for every trait
    they share (an item may carry `traits: {name: value}`, such as its format or whether it has speech)."""
    if "_vectors" not in s:  # every item's text once, by minipeek's own text embedder
        from . import embed

        ids = sorted(i for i, it in s["items"].items() if (it or {}).get("text"))
        vecs = embed.embedder(defaults.get("llm.shots_similar_output")).text([s["items"][i]["text"] for i in ids])
        s["_vectors"] = dict(zip(ids, vecs))
    me, mine = s["_vectors"].get(oid), (s["items"].get(oid) or {}).get("traits") or {}
    if me is None:
        return pool

    def likeness(i: str) -> float:
        theirs = (s["items"][i] or {}).get("traits") or {}
        shared = sum(1 for k, v in mine.items() if theirs.get(k) == v)
        return float(me @ s["_vectors"][i]) + float(defaults.get("llm.shots_trait_bonus")) * shared

    return sorted(pool, key=lambda i: (-likeness(i), i))


def instruction(s: dict, oid: str) -> str:
    """What one object is asked: the prompt, then with `shots` the worked examples. An example is a tuning object from
    another group that has text to show; the nearest in id order after the object come first, so examples differ per
    object and do not depend on what else is in the run. With shots_pick: similar they are the ones most like the
    object, still never from its own group."""
    if not s.get("shots"):
        return s["instruction"]
    key, mine = s["key"], measure.group_of(s["key"], oid)
    pool = sorted(i for i in measure.split_ids(key, "tuning") if i != oid and measure.group_of(key, i) != mine
                  and (s["items"].get(i) or {}).get("text") and any(k in key["objects"][i] for k in ANSWER))
    pool = _nearest(s, oid, pool) if s.get("shots_pick") == "similar" else [i for i in pool if i > oid] + [i for i in pool if i < oid]
    parts = [s["instruction"].rstrip(), "", defaults.get("llm.shots_intro")]
    for n, i in enumerate(pool[: s["shots"]], 1):
        answer = {k: key["objects"][i][k] for k in ANSWER if k in key["objects"][i]}
        parts += ["", f"Example {n}:", s["items"][i]["text"], "Answer: " + json.dumps(answer)]
    return "\n".join(parts + ["", defaults.get("llm.shots_outro")])


def frame_times(length: float, frames: Any) -> list[float]:
    """When a video's frames are taken. A number is that many, evenly spread. A mapping {spread: 3, last: 5,
    last_seconds: 6} spreads some over the whole video and puts the rest in its last seconds, where a close differs."""
    f = {"spread": int(frames)} if isinstance(frames, int) else dict(frames or {})
    n, m, tail = int(f.get("spread") or 0), int(f.get("last") or 0), float(f.get("last_seconds") or 6)
    body = length - tail if m and length > tail else length
    ts = [body * (i + 0.5) / n for i in range(n)] + [length - tail * (m - i - 0.5) / m for i in range(m) if length > 0]
    return sorted({round(max(0.0, min(t, length - 0.1)), 1) for t in ts})


def frames_of(video: Path, frames: Any) -> tuple[list[bytes], str]:
    """The pictures a model is shown in place of a video, and the line that says when each was taken."""
    from . import media

    times = frame_times(media.duration(str(video)), frames)
    return media.frames_at(str(video), times, width=384), defaults.get("llm.frames_words") + " " + ", ".join(map(str, times)) + "."


def _patiently(ask: Callable, wait: Callable, *args) -> tuple[Any, dict]:
    """One call, asked again when the refusal is about requests still in flight (a host that reserves each request's
    largest possible cost refuses the next one until earlier ones settle). That is a wait, not an empty account."""
    for pause in (*(table().get("in_flight_waits_s") or []), None):
        try:
            return ask(*args)
        except Exception as e:
            if pause is None or "in_flight" not in str(e):
                raise
            wait(pause)
    raise AssertionError("unreachable")


def _ask(r: dict, instruction: str, item: dict, schema: dict | None, here: Path, max_tokens: int | None = None,
         frames: Any = None) -> tuple[Any, dict]:
    from . import llm

    at = lambda x: (here / x) if not Path(x).is_absolute() else Path(x)  # noqa: E731
    url = None
    if item.get("video") and frames:  # the video as a few pictures: every vendor that takes a picture can see it
        pictures, when = frames_of(at(item["video"]), frames)
        item = {"text": ((item.get("text") or "") + "\n" + when).strip(), "_pictures": pictures}
    if item.get("video") and r.get("share") and llm._providers()[r["provider"]]["protocol"] == "chat_completions":
        from . import share, state

        url = share.link(at(item["video"]), r["share"]["bucket"], r["share"]["namespace"], home=state.home(),
                         **({"api": r["share"]["api"]} if r["share"].get("api") else {}))["url"]
    def once(limit: int | None):
        return llm.generate(instruction, text=item.get("text"),
                            images=(item.get("_pictures") or [at(i).read_bytes() for i in item.get("images") or []]) or None,
                            video=at(item["video"]) if item.get("video") else None, video_url=url, schema=schema,
                            model=None if str(r["model"]).endswith(" default") else r["model"], provider_name=r["provider"], temperature=None,
                            **({"max_tokens": limit} if limit else {}))

    try:
        raw, parsed = once(max_tokens)
    except RuntimeError as e:  # a model that thinks before it answers can spend the whole limit thinking: once more, with room
        if not max_tokens or "finish: length" not in str(e):
            raise
        raw, parsed = once(max_tokens * int(table().get("length_retry_factor") or 3))
    if parsed is None:  # no schema, or a vendor that wraps its JSON in words: the outermost object in the text
        try:
            parsed = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except (json.JSONDecodeError, TypeError):
            raise HostedError(f"the answer was not a JSON object: {str(raw)[:160]!r}") from None
    return parsed, {**{k: llm.LAST.get(k, 0) for k in ("tokens_in", "tokens_out")},
                    **({"cost_usd": llm.LAST.get("cost_usd")} if llm.LAST.get("cost_usd") is not None else {})}


def plan(s: dict, heldout: bool = False, only_heldout: bool = False) -> dict:
    """What a run would send: per vendor its route and how many calls are not yet cached."""
    splits = {} if only_heldout else {"tuning": measure.split_ids(s["key"], "tuning")}
    if heldout or only_heldout:
        splits["heldout"] = measure.split_ids(s["key"], "heldout")
    ids = [i for part in splits.values() for i in part]
    if missing := [i for i in ids if i not in s["items"]]:
        raise HostedError(f"items lacks {len(missing)} object(s) of the key, such as {missing[0]}")
    rows = []
    for r in routes(s["vendors"], s["models"], s.get("providers")):
        if "absent" not in r:
            done = _cache(s, r)
            r["calls"] = sum(1 for i in ids if _cache_id(s, r, i) not in done)
        rows.append(r)
    return {"splits": splits, "ids": ids, "routes": rows, "calls": sum(r.get("calls", 0) for r in rows)}


def _cache_id(s: dict, r: dict, oid: str) -> str:
    return _sha([r["model"], instruction(s, oid), s["schema"], s["items"][oid], oid] + ([s["frames"]] if s.get("frames") else []))


def _cache(s: dict, r: dict) -> dict:
    f = s["out"] / f"{r['vendor']}.calls.jsonl"
    return {x["cache"]: x for x in map(json.loads, f.read_text().splitlines()) if "prediction" in x} if f.exists() else {}


def _say(line: str) -> None:
    import sys

    sys.stdout.write(line + "\n")  # one write per line, so lines from vendors asked side by side do not run together
    sys.stdout.flush()  # a run's output is often a file: each line lands as it is written


def run(spec_path: str | Path, go: bool = False, heldout: bool = False, ask: Callable | None = None, log=_say,
        wait: Callable = time.sleep, only_heldout: bool = False) -> dict:
    s = load(spec_path)
    p = plan(s, heldout, only_heldout)
    if not go:
        return {"sent": False, **p}
    if p["calls"] > s["max_calls"]:
        raise HostedError(f"the plan needs {p['calls']} calls, over max_calls {s['max_calls']}")
    for r in routes(s["vendors"], s["models"], s.get("providers")):
        _named(r)
    s["out"].mkdir(parents=True, exist_ok=True)
    if ask is None:
        def ask(r, ins, item, schema, here):
            return _ask(r, ins, item, schema, here, s["max_tokens"], s["frames"])
    baselines, absent, unpaid = [], [], {}
    spent = [0.0]  # what the hosts said this run's new calls cost, across vendors
    def one(r: dict) -> tuple[dict | None, dict | None]:
        if "absent" in r:
            return None, {"vendor": r["vendor"], "reason": r["absent"], "fixable": True}  # a key fixes it
        if s.get("share"):
            r["share"] = s["share"]
        done, f = _cache(s, r), s["out"] / f"{r['vendor']}.calls.jsonl"
        tokens = {"tokens_in": 0, "tokens_out": 0}
        errors, failed, fell_back, cost, took = 0, {}, None, 0.0, []
        for oid in p["ids"]:
            cid = _cache_id(s, r, oid)
            if cid not in done and s["max_usd"] is not None and spent[0] >= s["max_usd"]:
                failed[oid] = f"not asked: the run reached max_usd {s['max_usd']} (spent {round(spent[0], 4)})"
                errors += 1
                continue
            if cid not in done and r["provider"] in unpaid:  # its key ran out of credit: asking again cannot answer
                failed[oid] = unpaid[r["provider"]]
                errors += 1
                continue
            if cid not in done:
                row = {"cache": cid, "id": oid, "model": r["model"], "via": r["via"]}
                began = time.time()
                try:
                    try:
                        parsed, used = _patiently(ask, wait, r, instruction(s, oid), s["items"][oid], s["schema"], s["here"])
                    except Exception as e:
                        # the vendor's own key did not answer (no credit, no access to the model): the aggregator's may
                        other = _aggregated(r, s["models"].get(r["vendor"])) if r["via"] == "direct" else None
                        if other is None:
                            raise
                        fell_back = f"{type(e).__name__}: {e}"[:200]
                        r = other
                        cid = _cache_id(s, r, oid)
                        row.update(cache=cid, model=r["model"], via=r["via"])
                        parsed, used = ((done[cid]["prediction"], {}) if cid in done else
                                        _patiently(ask, wait, r, instruction(s, oid), s["items"][oid], s["schema"], s["here"]))
                    if not isinstance(parsed, dict):
                        raise HostedError("the answer was not a JSON object")
                    row.update(prediction=parsed, seconds=round(time.time() - began, 2), **used)
                    spent[0] += float(used.get("cost_usd") or 0)
                    done[cid] = row
                    with open(f, "a") as fh:  # only answers are kept: a failed call is asked again on the next run
                        fh.write(json.dumps(row) + "\n")
                except Exception as e:  # the object has no prediction and scores as missed; the run goes on
                    failed[oid] = f"{type(e).__name__}: {e}"[:400]
                    errors += 1
                    if log:  # said when it happens, not when the vendor is done: a bad key or prompt shows in seconds
                        log(f"{r['vendor']}: {oid} had no answer: {failed[oid][:200]}")
                    if "answered 402" in str(e) and "in_flight" not in str(e):  # payment required: every later call through this key fails the same way
                        unpaid[r["provider"]] = f"the {r['provider']} key is out of credit: " + failed[oid][:200]
                    continue
            for k in tokens:
                tokens[k] += int(done[cid].get(k) or 0)
            cost += float(done[cid].get("cost_usd") or 0)
            took.append(float(done[cid].get("seconds") or 0))
        entry = {"name": f"hosted-{r['vendor']}", "models": [r["model"]], "code": str(s["prompt_path"]),
                 "command": f"minipeek hosted run {s['path']} --go",
                 "note": (f"its own key failed ({fell_back}); " if fell_back else "") +
                         f"reached {r['via']}; {errors} of {len(p['ids'])} objects had no answer; "
                         f"{tokens['tokens_in']} tokens in, {tokens['tokens_out']} out"
                         + (f", {round(cost, 4)} USD by the host's own count" if cost else ""),
                 **({"cost_usd": round(cost, 4), "cost_usd_per_item": round(cost / max(1, len(took)), 4)} if cost else {}),
                 **({"seconds_per_item": round(sum(took) / len(took), 1)} if any(took) else {}),
                 "one_shot": True}  # one call of one hosted model per item
        for split, ids in p["splits"].items():
            preds = {i: done[_cache_id(s, r, i)]["prediction"] for i in ids if _cache_id(s, r, i) in done}
            out = s["out"] / f"{r['vendor']}.{split}.json"
            out.write_text(json.dumps(preds, indent=1))
            entry[split] = str(out)
        if errors == len(p["ids"]):  # no answer at all is no rival: say why, do not score an empty file
            return None, ({"vendor": r["vendor"], "reason": f"every call failed: {next(iter(failed.values()))}",
                           **({"fixable": True} if r["provider"] in unpaid or "max_usd" in next(iter(failed.values())) else {})})
        if failed:
            entry["failed"] = failed
            if r["provider"] in unpaid:
                entry["incomplete"] = unpaid[r["provider"]]
            elif any("max_usd" in v for v in failed.values()):
                entry["incomplete"] = "the run reached its max_usd before every object was asked"
        if log:
            log(f"{r['vendor']}: {r['model']} ({r['via']}), {len(p['ids']) - errors} of {len(p['ids'])} answered")
        return entry, None

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, s["workers"])) as pool:  # a vendor at a time each; vendors side by side
        for entry, away in pool.map(one, p["routes"]):
            if entry:
                baselines.append(entry)
            if away:
                absent.append(away)
    t = table()
    rivals = {"made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "table_as_of": t.get("as_of"),
              "prompt_sha256": _sha(s["instruction"].encode()), "shots": s["shots"],
              "cost_usd": round(sum(b.get("cost_usd") or 0 for b in baselines), 4), "spent_this_run_usd": round(spent[0], 4),
              "baselines": baselines, "absent": absent}
    (s["out"] / "rivals.yaml").write_text(yaml.safe_dump(rivals, sort_keys=False))
    return {"sent": True, "rivals": str(s["out"] / "rivals.yaml"), **rivals}


LABEL = {"dataset", "items", "prompts", "schema", "vendor", "model", "out", "key", "extend", "split", "iou", "primary",
         "prompt_version", "max_calls", "max_tokens"}


def _agree(a: dict, b: dict, iou: float) -> tuple[dict, int, int]:
    """What two passes' answers to one object have in common, and (agreed, compared) to count agreement by. A span is
    agreed when the other pass has one with the same label that overlaps it by `iou`; a value when both give the same."""
    out: dict = {}
    hit = n = 0
    if "spans" in a or "spans" in b:
        sa, sb, used, kept = a.get("spans") or [], b.get("spans") or [], set(), []
        for x in sa:
            j = next((j for j, y in enumerate(sb) if j not in used and x.get("label") == y.get("label")
                      and measure._iou(x, y) >= iou), None)
            if j is not None:
                used.add(j)
                kept.append(x)
        hit, n = hit + len(kept), n + max(len(sa), len(sb))
        out["spans"] = kept
    if "values" in a or "values" in b:
        va, vb = a.get("values") or {}, b.get("values") or {}
        same = {k: v for k, v in va.items() if k in vb and vb[k] == v}
        hit, n = hit + len(same), n + len(set(va) | set(vb))
        out["values"] = same
    return out, hit, n


def label(spec_path: str | Path, go: bool = False, ask: Callable | None = None, log=None, wait: Callable = time.sleep) -> dict:
    """An answer key labelled by one vendor's model in two or more independent passes (one prompt each). Only what
    every pass agrees on enters the key; what they disagree on is left out and counted. The key says its truth is a
    model's (labelling: model, family, passes, agreement), so a method that runs the same model cannot be published
    as the winner on it. With `extend`, the labelled objects join that key: as its blind test (`split: heldout`, the
    default) or as tuning objects."""
    p = Path(spec_path)
    spec = yaml.safe_load(p.read_text()) or {}
    if not isinstance(spec, dict) or (extra := set(spec) - LABEL):
        raise HostedError(f"{p}: unknown field(s) {sorted(extra) if isinstance(spec, dict) else spec!r}; a label spec has {sorted(LABEL)}")
    for need in ("dataset", "items", "prompts", "vendor", "out", "key"):
        if not spec.get(need):
            raise HostedError(f"{p}: {need} is missing")
    if not isinstance(spec["prompts"], list) or len(spec["prompts"]) < 2:
        raise HostedError("prompts lists one prompt file per pass, two or more: one pass cannot disagree with itself")
    at = lambda x: (p.parent / x) if not Path(x).is_absolute() else Path(x)  # noqa: E731
    items = json.loads(at(spec["items"]).read_text())
    prompts = [at(x).read_text() for x in spec["prompts"]]
    schema = json.loads(at(spec["schema"]).read_text()) if spec.get("schema") else None
    r = route(spec["vendor"], spec.get("model"))
    if "absent" in r:
        raise HostedError(f"{spec['vendor']} is absent: {r['absent']}")
    out, ids = at(spec["out"]), sorted(items)
    limit = int(spec.get("max_tokens") or table().get("max_tokens") or 0) or None
    files = [out / f"pass-{n + 1}.calls.jsonl" for n in range(len(prompts))]
    cid = lambda n, oid: _sha([r["model"], prompts[n], schema, items[oid], oid])  # noqa: E731
    done = [{x["cache"]: x for x in map(json.loads, f.read_text().splitlines())} if f.exists() else {} for f in files]
    calls = sum(1 for n in range(len(prompts)) for oid in ids if cid(n, oid) not in done[n])
    if not go:
        return {"sent": False, "model": r["model"], "via": r["via"], "objects": len(ids), "passes": len(prompts), "calls": calls}
    if calls > int(spec.get("max_calls") or 500):
        raise HostedError(f"the plan needs {calls} calls, over max_calls {int(spec.get('max_calls') or 500)}")
    out.mkdir(parents=True, exist_ok=True)
    if ask is None:
        def ask(r, ins, item, schema, here):
            return _ask(r, ins, item, schema, here, limit)
    failed: dict[str, str] = {}

    def one(job):
        n, oid = job
        if cid(n, oid) in done[n]:
            return
        try:
            parsed, _ = _patiently(ask, wait, r, prompts[n], items[oid], schema, p.parent)
            if not isinstance(parsed, dict):
                raise HostedError("the answer was not a JSON object")
            row = {"cache": cid(n, oid), "id": oid, "model": r["model"], "prediction": parsed}
            done[n][row["cache"]] = row
            with open(files[n], "a") as fh:
                fh.write(json.dumps(row) + "\n")
        except Exception as e:  # an object a pass could not label is left out of the key
            failed[f"pass {n + 1} {oid}"] = f"{type(e).__name__}: {e}"[:300]
            if log:
                log(f"pass {n + 1}: {oid} had no answer: {failed[f'pass {n + 1} {oid}'][:200]}")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=int(table().get("workers") or 1)) as pool:
        list(pool.map(one, [(n, oid) for n in range(len(prompts)) for oid in ids]))
    iou = float(spec.get("iou") or 0.5)
    objects, hit, total, left_out = {}, 0, 0, []
    for oid in ids:
        answers = [done[n][cid(n, oid)]["prediction"] for n in range(len(prompts)) if cid(n, oid) in done[n]]
        if len(answers) < len(prompts):
            left_out.append(oid)
            continue
        common = answers[0]
        for other in answers[1:]:
            common, h, t = _agree(common, other, iou)
            hit, total = hit + h, total + t
        it = items[oid]
        objects[oid] = {**({"length": it["length"]} if it.get("length") is not None else {}),
                        **({"family": str(it["group"])} if it.get("group") is not None else {}), **common}
    if not objects:
        raise HostedError(f"no object was labelled by every pass: {next(iter(failed.values()), 'nothing answered')}")
    labelling = {"model": r["model"].split("/")[-1], "family": spec["vendor"], "prompt_version": str(spec.get("prompt_version") or "v1"),
                 "prompt_sha256": _sha([x for x in prompts]), "passes": len(prompts),
                 "agreement": {"all": round(hit / total, 4) if total else 1.0},
                 "resolved_by": "not resolved: what the passes disagree on is left out of the key",
                 "labelled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    split = spec.get("split") or "heldout"
    if spec.get("extend"):
        key = yaml.safe_load(at(spec["extend"]).read_text())
        lab = key.get("labelling") or {}
        if key.get("truth") != "model" or lab.get("family") != spec["vendor"]:
            raise HostedError(f"the key being extended has truth {key.get('truth')}"
                              + (f" by {lab.get('family')}" if lab else "") + f"; labels by {spec['vendor']} cannot join "
                              "it, because one score would then rest on two kinds of truth. Label into a key of its own")
        if clash := sorted(set(key["objects"]) & set(objects)):
            raise HostedError(f"{len(clash)} labelled object(s) are already in the key being extended, such as {clash[0]}")
        key["objects"] = {**key["objects"], **objects}
        key["version"] = int(key.get("version") or 1) + 1
        key.pop("test", None)
        if split == "heldout":
            key["heldout_ids"] = sorted(set(key.get("heldout_ids") or []) | set(objects))
        key["labelling"] = {**lab, "agreement": {**(lab.get("agreement") or {}), "added": labelling["agreement"]["all"]}}
    else:
        key = {"dataset": spec["dataset"], "version": 1, "truth": "model", "labelling": labelling,
               **({"primary": spec["primary"]} if spec.get("primary") else {}), "iou": iou, "objects": objects}
    at(spec["key"]).write_text(yaml.safe_dump(key, sort_keys=False))
    measure.load_key(at(spec["key"]))  # the key it wrote loads, or this says why not
    return {"sent": True, "key": str(at(spec["key"])), "objects": len(objects), "left_out": left_out,
            "agreement": labelling["agreement"]["all"], "failed": failed, "model": r["model"]}


RECORD_RUN = '''"""{name}: one hosted model answers from an item's text (and pictures), by the prompt, the answer shape and
the worked examples beside this file. Written by `minipeek hosted record` from the run that measured it; the model
and its provider are parameters."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMES = {frames!r}


def instruction(item, shots):
    """The prompt, then worked examples from other objects: never the item's own or one of its group."""
    rows = sorted((e for e in json.loads((HERE / "examples.json").read_text())
                   if e["id"] != item.get("id") and (item.get("group") is None or e["group"] != item["group"])),
                  key=lambda e: e["id"])
    if item.get("id"):
        rows = [e for e in rows if e["id"] > item["id"]] + [e for e in rows if e["id"] < item["id"]]
    parts = [(HERE / "prompt.txt").read_text().rstrip()]
    if rows[:shots]:
        parts += ["", {intro!r}]
        for n, e in enumerate(rows[:shots], 1):
            parts += ["", f"Example {{n}}:", e["text"], "Answer: " + json.dumps(e["answer"])]
        parts += ["", {outro!r}]
    return "\\n".join(parts)


def run(item, params=None):
    from minipeek import llm

    p = params or {{}}
    schema = json.loads((HERE / "schema.json").read_text()) if (HERE / "schema.json").exists() else None
    pictures, text = [Path(x).read_bytes() for x in item.get("images") or []], item.get("text")
    if item.get("video") and FRAMES:  # the video as a few pictures, taken when the measured run took them
        from minipeek import hosted

        pictures, when = hosted.frames_of(Path(item["video"]), FRAMES)
        text = ((text or "") + "\\n" + when).strip()
    if not text and not pictures:
        return {{}}  # nothing to read or see: no answer, never a guess
    raw, parsed = llm.generate(instruction(item, int(p.get("shots", {shots}))), text=text, images=pictures or None,
                               schema=schema, model=p.get("model", {model!r}), provider_name=p.get("provider", {provider!r}),
                               temperature=None, max_tokens=int(p.get("max_tokens", {max_tokens})))
    if not isinstance(parsed, dict):
        parsed = json.loads(raw[raw.find("{{"): raw.rfind("}}") + 1])
    return parsed
'''


def record(spec_path: str | Path, vendor: str, out: str | Path, name: str, version: str = "v1") -> dict:
    """The measured setup of one vendor as a record folder: plugin.yaml, run.py, the prompt, the answer shape and the
    worked examples (every tuning object's text and answer, with its group, so an object is never shown its own).
    The record is private: its examples are the key's own objects."""
    s = load(spec_path)
    r = route(vendor, s["models"].get(vendor), (s.get("providers") or {}).get(vendor))
    if "absent" in r:
        raise HostedError(f"{vendor} is absent ({r['absent']}): a record names the model that was measured")
    _named(r)
    key, d = s["key"], Path(out) / name / version
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": i, "group": measure.group_of(key, i), "text": s["items"][i]["text"],
             "answer": {k: key["objects"][i][k] for k in ANSWER if k in key["objects"][i]}}
            for i in sorted(measure.split_ids(key, "tuning")) if (s["items"].get(i) or {}).get("text")] if s["shots"] else []
    (d / "examples.json").write_text(json.dumps(rows, indent=1))
    (d / "prompt.txt").write_text(s["instruction"])
    if s["schema"]:
        (d / "schema.json").write_text(json.dumps(s["schema"], indent=1))
    (d / "run.py").write_text(RECORD_RUN.format(name=name, intro=defaults.get("llm.shots_intro"), outro=defaults.get("llm.shots_outro"),
                                                shots=s["shots"], model=r["model"], provider=r["provider"], frames=s.get("frames"),
                                                max_tokens=s["max_tokens"] or 8000))
    video = bool(s.get("frames")) and any((it or {}).get("video") for it in s["items"].values())
    pictures = video or any((it or {}).get("images") for it in s["items"].values())
    (d / "plugin.yaml").write_text(yaml.safe_dump({
        "name": name, "version": version, "visibility": "private",
        "description": f"One hosted model answers from an item's text{' and pictures' if pictures else ''}, with "
                       f"{s['shots']} worked examples from other objects. Written from the hosted run that measured it.",
        "reads": {"text": "string", **({"video": "file"} if video else {"images": "json"} if pictures else {})}, "writes": {"answer": "json"},
        "pieces": False, "code": "run.py", "requires": ["minipeek"], "tools": ["ffmpeg"] if video else [],
        "parameters": {"provider": r["provider"], "model": r["model"], "shots": s["shots"], "max_tokens": s["max_tokens"] or 8000},
        "resources": {"cpus": 1, "memory_gb": 1, "timeout_s": 300}}, sort_keys=False))
    return {"record": str(d), "model": r["model"], "provider": r["provider"], "examples": len(rows)}


def manifest(spec_path: str | Path, vendor: str, name: str, out: str | Path | None = None) -> dict:
    """The measured setup as a namespace manifest: one bucket of items and one collection whose extractor is
    llm_function with the run's prompt and answer shape. The manifest applies here (`minipeek apply`) and is the
    form Mixpeek Cloud takes (POST /v1/manifest/apply), where llm_function is served as a model call over each
    document. A record carries code and cannot run on shared Cloud; this carries none.

    What it keeps and what it changes is written at the top of the file: the prompt and the answer shape are the
    run's own; worked examples are written into the prompt (the first `shots` tuning objects, since a deployed
    namespace has no object of its own to leave out); a video is read whole, as the extractor reads it, where the run
    showed frames; the model is named, and a target that serves another model is another route to measure."""
    s = load(spec_path)
    r = route(vendor, s["models"].get(vendor), (s.get("providers") or {}).get(vendor))
    model = None if "absent" in r or str(r.get("model", "")).endswith(" default") else r["model"].split("/")[-1]
    key = s["key"]
    video = any((it or {}).get("video") for it in s["items"].values())
    text = any((it or {}).get("text") for it in s["items"].values())
    parts = [s["instruction"].rstrip()]
    if s["shots"]:
        pool = sorted(i for i in measure.split_ids(key, "tuning") if (s["items"].get(i) or {}).get("text")
                      and any(k in key["objects"][i] for k in ANSWER))[: s["shots"]]
        parts += ["", defaults.get("llm.shots_intro")]
        for n, i in enumerate(pool, 1):
            answer = {k: key["objects"][i][k] for k in ANSWER if k in key["objects"][i]}
            parts += ["", f"Example {n}:", s["items"][i]["text"].replace("{", "{{").replace("}", "}}"),
                      "Answer: " + json.dumps(answer).replace("{", "{{").replace("}", "}}")]
        parts += ["", defaults.get("llm.shots_outro")]
    prompt = "\n".join(parts).replace("{", "{{").replace("}", "}}") if not s["shots"] else "\n".join(
        [parts[0].replace("{", "{{").replace("}", "}}"), *parts[1:]])
    if text:
        prompt += "\n\n{text}"
    reads = (["text"] if text else []) + (["video"] if video else [])
    doc = {
        "version": "1.0",
        "metadata": {"name": name, "description": f"{name}: one model call per item, as measured by `minipeek hosted run`."},
        "namespaces": [{"name": name, "description": f"{name}, from a hosted run.",
                        "feature_extractors": [{"name": "llm_function", "version": "v1"}]}],
        # llm_function is a registry extractor: the manifest declares it for the namespace, as the target's validator
        # asks (a namespace's own list names it, and `extractors` says where it comes from)
        "extractors": [{"name": "llm_function", "namespace": name, "version": "v1", "source": {"marketplace": "llm_function"}}],
        "buckets": [{"name": "items", "namespace": name, "description": "The items the extractor reads.",
                     "schema": {"properties": {**({"video": {"type": "video", "required": True}} if video else {}),
                                               **({"text": {"type": "text"}} if text else {})}}}],
        "collections": [{"name": name, "namespace": name, "description": "One answer per item.",
                         "source": {"type": "bucket", "bucket": "items"},
                         "feature_extractor": {"feature_extractor_name": "llm_function", "version": "v1",
                                               "input_mappings": {k: k for k in reads},
                                               "parameters": {"prompt": prompt, "reads": reads,
                                                              **({"output_schema": s["schema"]} if s["schema"] else {}),
                                                              **({"model": model} if model else {})}}}]}
    head = [f"# {name}: the setup `minipeek hosted run {Path(spec_path).name}` measured for {vendor}, as a namespace manifest.",
            "# Kept: the prompt and the answer shape." + (f" {s['shots']} worked examples are written into the prompt." if s["shots"] else ""),
            *( ["# Changed: the run showed each video as frames (" + json.dumps(s["frames"]) + "); this extractor reads the clip whole."] if video and s.get("frames") else []),
            f"# Model: {model or 'the one the target serves'}. A target that serves another model is another route: measure it before trusting the run's score.",
            "# Applies here with `minipeek apply`, and to Mixpeek with POST /v1/manifest/apply on a plane where the registry",
            "# extractor llm_function@v1 is active. Validate first: a plane without it refuses the manifest and says so."]
    text_out = "\n".join(head) + "\n" + yaml.safe_dump(doc, sort_keys=False, width=110)
    if out:
        Path(out).write_text(text_out)
    return {"manifest": str(out) if out else None, "namespace": name, "reads": reads, "model": model, "text": text_out}


def rerun(spec_path: str | Path, folder: str | Path, go: bool = False, heldout: bool = False) -> dict:
    """Run a record (as `hosted record` wrote it) on the spec's own objects and score it against the key: the check
    that the packaged extractor does what the measured run did. Every object is a call that may bill."""
    import importlib.util

    s = load(spec_path)
    split = "heldout" if heldout else "tuning"
    ids = measure.split_ids(s["key"], split)
    if not go:
        return {"sent": False, "objects": len(ids), "calls": len(ids)}
    m = importlib.util.spec_from_file_location("record_run", Path(folder) / "run.py")
    rec = importlib.util.module_from_spec(m)
    m.loader.exec_module(rec)
    at = lambda x: str((s["here"] / x) if not Path(x).is_absolute() else Path(x))  # noqa: E731
    params = (yaml.safe_load((Path(folder) / "plugin.yaml").read_text()) or {}).get("parameters") or {}
    failed: dict[str, str] = {}

    def one(oid: str):
        it = s["items"][oid]
        item = {"id": oid, "group": measure.group_of(s["key"], oid), **it,
                **({"video": at(it["video"])} if it.get("video") else {}),
                **({"images": [at(x) for x in it["images"]]} if it.get("images") else {})}
        try:
            return oid, rec.run(item, params)
        except Exception as e:
            failed[oid] = f"{type(e).__name__}: {e}"[:300]
            return oid, None

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=s["workers"]) as pool:
        preds = {oid: p for oid, p in pool.map(one, ids) if p is not None}
    out = Path(folder) / f"rerun.{split}.json"
    out.write_text(json.dumps(preds, indent=1))
    if not preds:
        raise HostedError(f"the record answered for no object: {next(iter(failed.values()))}")
    return {"sent": True, "predictions": str(out), "objects": len(ids), "answered": len(preds), "failed": failed,
            "measures": measure.score(s["key"], preds, split)["measures"]}


def add_parser(sub) -> None:
    p = sub.add_parser("hosted", help="every vendor's hosted model as a rival on the same cases")
    s = p.add_subparsers(dest="hosted_cmd", required=True)
    ls = s.add_parser("list", help="each vendor: its model and route, or why it is absent")
    ls.add_argument("--live", action="store_true", help="also read the catalog: models each vendor released since the table's date")
    r = s.add_parser("run", help="plan the calls; with --go, send them and write one prediction file per vendor")
    r.add_argument("spec")
    r.add_argument("--go", action="store_true", help="send: every call may bill and shows the items to that vendor")
    r.add_argument("--heldout", action="store_true", help="also the held-out objects (their items, never their answers)")
    r.add_argument("--only-heldout", dest="only_heldout", action="store_true",
                   help="the held-out objects alone: the tuning ones were answered in an earlier run, or are not wanted")
    mf = s.add_parser("manifest", help="write one vendor's measured setup as a namespace manifest (no code: it applies here and on Mixpeek Cloud)")
    mf.add_argument("spec")
    mf.add_argument("--vendor", required=True)
    mf.add_argument("--name", required=True)
    mf.add_argument("-o", "--out", default="manifest.yaml")
    rr = s.add_parser("rerun", help="run a record on the spec's objects and score it: does the packaged extractor match the measured run?")
    rr.add_argument("spec")
    rr.add_argument("record")
    rr.add_argument("--go", action="store_true", help="send: one call per object, each may bill")
    rr.add_argument("--heldout", action="store_true")
    lb = s.add_parser("label", help="an answer key labelled by one vendor's model in two or more passes; only agreements are kept")
    lb.add_argument("spec")
    lb.add_argument("--go", action="store_true", help="send: every call may bill and shows the items to that vendor")
    w = s.add_parser("record", help="write one vendor's measured setup as a record folder (prompt, examples, run.py)")
    w.add_argument("spec")
    w.add_argument("--vendor", required=True)
    w.add_argument("--name", required=True)
    w.add_argument("--version", default="v1")
    w.add_argument("--out", default="record")


def main(a) -> int:
    if a.hosted_cmd == "list":
        out: dict = {"as_of": table().get("as_of"), "vendors": routes()}
        if a.live:
            out["released_since"] = live()
        print(json.dumps(out, indent=1))
        return 0
    if a.hosted_cmd == "manifest":
        r = manifest(a.spec, a.vendor, a.name, a.out)
        print(json.dumps({k: v for k, v in r.items() if k != "text"}, indent=1))
        return 0
    if a.hosted_cmd == "rerun":
        print(json.dumps(rerun(a.spec, a.record, go=a.go, heldout=a.heldout), indent=1))
        return 0
    if a.hosted_cmd == "label":
        print(json.dumps(label(a.spec, go=a.go, log=_say), indent=1))
        return 0
    if a.hosted_cmd == "record":
        print(json.dumps(record(a.spec, a.vendor, a.out, a.name, a.version), indent=1))
        return 0
    r = run(a.spec, go=a.go, heldout=a.heldout, only_heldout=a.only_heldout)
    if not r["sent"]:
        print(json.dumps({"plan": r["routes"], "objects": len(r["ids"]), "calls": r["calls"],
                          "next": "nothing was sent; rerun with --go"}, indent=1))
    else:
        print(json.dumps({k: r[k] for k in ("rivals", "cost_usd", "spent_this_run_usd", "absent")}, indent=1))
    return 0
