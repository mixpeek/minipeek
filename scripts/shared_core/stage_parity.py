"""Each transform stage, run by minipeek's own implementation and by Mixpeek's stage class (minipeek.shared_core),
on the same documents and parameters. Prints one JSON line: per stage, equal or the first difference.

    MINIPEEK_MIXPEEK_REPO=~/Dev/mixpeek  ~/Dev/mixpeek/server/.venv/bin/python scripts/shared_core/stage_parity.py"""
import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("MINIPEEK_MIXPEEK_REPO", str(Path.home() / "Dev" / "mixpeek"))

from minipeek import shared_core  # noqa: E402
from minipeek.stages_all import STAGES  # noqa: E402

DOCS = [{"document_id": f"d{i}", "collection_id": "c", "score": s, "title": t, "brand": b, "price": p, "tags": g}
        for i, (s, t, b, p, g) in enumerate([
            (0.91, "red shoe", "acme", 30, ["a", "b"]), (0.85, "red shoe", "acme", 30, ["b"]),
            (0.72, "blue hat", "zeta", 12, ["c"]), (0.55, "green bag", "acme", 55, []),
            (0.31, "grey sock", "omni", 4, ["a"])])]

CASES = [
    ("score_threshold", {"min_score": 0.6}),
    ("limit", {"limit": 3}),
    ("deduplicate", {"field": "title"}),
    ("deduplicate", {"fields": ["brand"], "keep": "last"}),
    ("sort_attribute", {"field": "price", "direction": "asc"}),
    ("sort_attribute", {"field": "title", "direction": "desc"}),
    ("attribute_filter", {"field": "brand", "operator": "eq", "value": "acme"}),
    ("unwind", {"field": "tags"}),
    ("json_transform", {"template": '{"document_id": "{{ DOC.document_id }}", "score": {{ DOC.score }}, "t": "{{ DOC.title }}"}'}),
    ("score_normalize", {"method": "min_max"}),
]


def mine(sid, params):
    ctx = types.SimpleNamespace(inputs={}, first=False, warnings=[], meta={}, pool=lambda: DOCS)
    return STAGES[sid]([dict(d) for d in DOCS], params, ctx)


def key(rows):
    return [(r.get("document_id"), round(float(r.get("score") or 0), 6), r.get("tags") if not isinstance(r.get("tags"), list) else None)
            for r in rows]


def main():
    if not shared_core.available():
        print(json.dumps({"skipped": "Mixpeek's server package does not import (MINIPEEK_MIXPEEK_REPO)"}))
        return 0
    out = {}
    for n, (sid, params) in enumerate(CASES):
        rec = {}
        try:
            a = mine(sid, params)
        except Exception as e:  # noqa: BLE001
            a, rec["minipeek_error"] = None, f"{type(e).__name__}: {e}"[:200]
        try:
            b, _meta = shared_core.run_stage(sid, {"parameters": params}, [dict(d) for d in DOCS])
        except Exception as e:  # noqa: BLE001
            b, rec["mixpeek_error"] = None, f"{type(e).__name__}: {e}"[:200]
        if a is not None and b is not None:
            rec["equal"] = key(a) == key(b)
            if not rec["equal"]:
                rec["minipeek"], rec["mixpeek"] = key(a)[:5], key(b)[:5]
        out[f"{sid}#{n}"] = rec
    print(json.dumps({"stages": out, "equal": sum(1 for r in out.values() if r.get("equal")), "of": len(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
