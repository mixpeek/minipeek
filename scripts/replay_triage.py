"""Sort a replay's differences by whose they are, against the response models in Mixpeek's openapi.json
(minipeek/contract/response_models.json, refreshed from server/openapi.json on Mixpeek's origin/main).

    python scripts/replay_triage.py matrix/replay-result.json calls.jsonl [--md out.md]

For each field that differs, the route's response model decides:

    minipeek: missing   the model declares the field and only Cloud answered it (no default, so fill left it out)
    minipeek: extra     only minipeek answered it, under a closed object (a shape minipeek invented)
    cloud: undeclared   only Cloud answered it, under an object whose additionalProperties is false
    cloud: open         only Cloud answered it, under an object that allows keys it does not name
    minipeek: open      only minipeek answered it, under such an open object
    cloud: omitted      the model declares it and only minipeek answered it
    value               both answered it with different values or types: read case by case
    status              the two hosts answered different statuses
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minipeek import fill  # noqa: E402

DIFF = re.compile(r"^(\$[^:]*): (.*)$")


def template(method: str, path: str) -> str | None:
    for key in fill.models()["routes"]:
        m, t = key.split(" ", 1)
        if m == method.upper() and re.fullmatch(re.sub(r"\\\{\\\}", "[^/]+", re.escape(t)), path):
            return t
    return None


OPEN = {"open": True}  # a key the schema does not name but allows (additionalProperties not false)


def schema_at(schema, value, parts: list[str]):
    """The schema node at a JSON path, following the recorded value to pick anyOf branches. None when undeclared."""
    s = schema
    for p in parts:
        s = fill._branch(value, s)
        if p.startswith("["):
            if not s.get("items"):
                return None
            s, i = s["items"], int(p[1:-1])
            value = value[i] if isinstance(value, list) and i < len(value) else None
        else:
            props = s.get("properties")
            if props is None:
                ap = s.get("additionalProperties")
                if isinstance(ap, dict):
                    s = ap
                elif ap is False:
                    return None
                else:
                    return OPEN  # an object with no named properties: any key is allowed
            elif p in props:
                s = props[p]
            else:
                # JSON Schema allows keys a schema does not name unless additionalProperties is false: such a key is
                # open, which the spec permits, rather than undeclared
                return None if s.get("additionalProperties") is False else OPEN
            value = value.get(p) if isinstance(value, dict) else None
    return fill._resolve(s) if s is not None else None


def run(result: dict, calls: list[dict]) -> list[dict]:
    rows = []
    for m in result.get("mismatches") or []:
        c = calls[m["call"]] if m["call"] < len(calls) else {}
        t = template(m["method"], m["path"])
        model = fill.for_route(m["method"], t) if t else None
        for d in m.get("diffs") or [m["diff"]]:
            if d.startswith("status"):
                rows.append({"call": m["call"], "route": f"{m['method']} {t or m['path']}", "field": "", "kind": "status",
                             "detail": d})
                break
            g = DIFF.match(d)
            if not g:
                continue
            path, what = g.groups()
            parts = re.findall(r"\.([^.\[]+)|(\[\d+\])", path)
            parts = [a or b for a, b in parts]
            node = schema_at(model, c.get("response"), parts) if model else None
            declared, open_ = node is not None and node is not OPEN, node is OPEN
            if what == "only on the replay":
                kind = "minipeek: missing" if declared else "cloud: open" if open_ else "cloud: undeclared"
            elif what == "only on the recording":
                kind = "cloud: omitted" if declared else "minipeek: open" if open_ else "minipeek: extra"
            else:
                kind = "value"
            if model is None and kind != "value":
                kind += " (no model)"
            rows.append({"call": m["call"], "route": f"{m['method']} {t or m['path']}", "field": path, "kind": kind,
                         "detail": what})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("result")
    ap.add_argument("calls")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent))
    from replay import collapse_polls

    calls = collapse_polls([json.loads(x) for x in Path(a.calls).read_text().splitlines() if x.strip()])
    rows = run(json.loads(Path(a.result).read_text()), calls)
    print(Counter(r["kind"] for r in rows))
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    out = []
    for k in sorted(by):
        out.append(f"\n## {k} ({len(by[k])})\n")
        out += [f"- {r['call']} `{r['route']}` `{r['field']}` {r['detail'][:160]}" for r in by[k]]
    text = "\n".join(out) + "\n"
    if a.md:
        Path(a.md).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
