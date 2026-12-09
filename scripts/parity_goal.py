#!/usr/bin/env python3
"""Is the parity goal met? Reads docs/scoreboard.json (scripts/scoreboard.py). One JSON line; exit 0 only when all pass.

Ethan, 12-08 19:23: keep iterating until parity, speed, resource use, start/stop, model loading, functionality,
decomposition, indexing and retrieval all show diminishing returns.

An axis has reached diminishing returns when its key numbers moved less than the threshold in each of the last two
run-to-run steps (3% for times, rates and sizes, or the runs' own repeat spread when larger; 0.005 for scores). Parity is met only at full coverage: every
listed Mixpeek e2e script passing (at least four) and no route outside Mixpeek's spec; the share of all routes is
reported only (Ethan, 12-08 evening: the core APIs the full lifecycle needs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BOARD = Path(__file__).resolve().parents[1] / "docs" / "scoreboard.json"

# axis -> [(path into a run, "lower"|"higher", kind)]
AXES = {
    "speed": [("speed.import_server_s", "lower", "rel"), ("speed.cold_start_s", "lower", "rel")],
    "start_stop": [("speed.cold_start_s", "lower", "rel"), ("speed.stop_s", "lower", "rel")],
    "resources": [("speed.idle_server_mb", "lower", "rel"), ("resources.core_deps", "lower", "rel")],
    "model_loading": [("models.minilm.load_s", "lower", "rel"), ("models.e5.load_s", "lower", "rel")],
    "indexing": [("retrieval.index_texts_per_s", "higher", "rel")],
    "retrieval": [("retrieval.query_p95_ms", "lower", "rel")],
    "decomposition": [("decomposition.heldout_winner", "higher", "abs"), ("decomposition.s_per_variant", "lower", "rel")],
    "functionality": [("parity.e2e_steps", "higher", "abs")],
}


def get(run: dict, path: str):
    v = run
    for p in path.split("."):
        v = v.get(p) if isinstance(v, dict) else None
    return v


def spread_path(path: str) -> str:
    """Where a run keeps a timing's repeat spread: speed.cold_start_s -> speed._spread.cold_start_s."""
    head, _, rest = path.partition(".")
    return f"{head}._spread.{rest}"


def flat(vals: list, kind: str, spreads: list | None = None) -> bool:
    """The last two steps each moved less than the threshold: 3% (0.005 for scores), or, when larger, the spread of
    the two runs' own repeats (scoreboard best_of_3 records it): a step inside the run's own noise is not a change.
    Added 12-09 after runs 7-9 of unchanged code moved 2-5% on cold start, import and model load."""
    if len(vals) < 3 or any(v is None for v in vals[-3:]):
        return False
    a, b, c = vals[-3:]
    if kind == "abs":
        return abs(b - a) < 0.005 and abs(c - b) < 0.005
    sp = (spreads or [None] * len(vals))[-3:]
    # a run whose own repeats disagree by more than 10% measured the machine's other work, not minipeek: it cannot
    # settle an axis (12-09 runs 10-12 at load 40: one import repeat took ~20x another, and a bar widened to that
    # spread passed anything). The noise allowance is the runs' spread, capped at 10%.
    if any(isinstance(x, (int, float)) and x > 0.10 for x in sp):
        return False

    def bar(i, j):
        noise = max([x for x in (sp[i], sp[j]) if isinstance(x, (int, float))], default=0.0)
        return max(0.03, min(noise, 0.10))

    return all(abs(y - x) / max(abs(x), 1e-9) < bar(i, j) for (i, x), (j, y) in (((0, a), (1, b)), ((1, b), (2, c))))


def main() -> int:
    runs = json.loads(BOARD.read_text())["runs"] if BOARD.exists() else []
    res = {}
    last = runs[-1] if runs else {}
    p = last.get("parity") or {}
    # Ethan, 12-08 evening: minipeek is "the core Mixpeek APIs that already exist, not necessarily every Mixpeek API,
    # but the core ones needed for the full lifecycle". So parity is: every listed Mixpeek e2e script passes against
    # minipeek, and minipeek serves no route Mixpeek does not have. The share of all routes is reported, not required.
    res["parity"] = (p.get("e2e_failed") == 0 and (p.get("e2e_scripts") or 0) >= 4 and p.get("invented_routes") == 0,
                     f"e2e {p.get('e2e_scripts', '?')} scripts, failing {p.get('e2e_failed')}; invented routes "
                     f"{p.get('invented_routes', '?')}; routes {p.get('routes_served')}/{p.get('routes_in_scope')} (reported)")
    # timing axes compare like with like: runs measured best-of-3 (scoreboard run 7 on, 12-09); earlier runs took
    # medians or a single run, whose spread under a shared machine's load was larger than the 3% being judged
    timed = [r for r in runs if r.get("method") == "best_of_3"]
    for axis, keys in AXES.items():
        ok = all(flat([get(r, k) for r in timed], kind, [get(r, spread_path(k)) for r in timed]) for k, _d, kind in keys)
        now = {k.split('.')[-1]: get(last, k) for k, _d, _kind in keys}
        res[axis] = (ok, f"{now}" + ("" if ok else " (still moving, or under 3 runs)"))
    done = sum(ok for ok, _ in res.values())
    failing = [f"{a}: {n}" for a, (ok, n) in res.items() if not ok]
    print(json.dumps({"done": done, "total": len(res), "runs": len(runs),
                      "summary": f"{done} of {len(res)}" + ("; next " + failing[0] if failing else "; all at diminishing returns"),
                      "failing": failing}))
    return 0 if done == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
