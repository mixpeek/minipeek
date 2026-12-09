#!/usr/bin/env python3
"""Is the zero-model marketplace registry retriever done? (Ethan, 12-07 14:42: "a marketplace retriever ... iterate
locally on the models registry against use cases for model discovery ... then push that to mixpeek cloud ... free, no
cost, and should not require any ray serve".)

Six steps, each read from committed files in this repo, plus one live call to the listing. Prints one JSON line
{"done": N, "total": 6, "summary": ...} and exits 0 only when all six pass.

1. evals: registry/evals.json covers every family (task_modality, size_cpu, licence, pairs_with, stage_choice) with at
   least 15 questions each, 150 or more in all, about a third held out.
2. zero-model: explore has a `models: none` criterion and its test passes (tests/test_zero_model.py).
3. iterated: registry/marketplace/iterations.json holds the climb, and its winner beats the round-0 baseline on the
   held-out third (hit@3 and F2@5 not worse, one of them better).
4. confirmed: registry/marketplace/confirm.json says Mixpeek returns the same top result as local on at least 90% of
   the questions, and the hosted manifest uses no model (passthrough extraction, lexical searches only).
5. listed: registry/marketplace/listing.json names a free listing, and calling it with no key returns results now.
6. adopted: minipeek's registry lookup defaults to the listing, and mixpeek-seo was told (listing.json told_seo).
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from minipeek.traffic import mark_internal, mixpeek_headers  # noqa: E402

mark_internal()

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "registry" / "marketplace"
FAMILIES = ("task_modality", "size_cpu", "licence", "pairs_with", "stage_choice")


def _j(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def evals() -> tuple[bool, str]:
    d = _j(ROOT / "registry" / "evals.json") or {}
    qs = d.get("questions") or []
    sys.path.insert(0, str(ROOT / "registry"))
    from eval import heldout  # noqa: E402

    fam = {f: sum(1 for q in qs if q.get("family") == f) for f in FAMILIES}
    held = sum(heldout(q["q"]) for q in qs) / max(1, len(qs))
    ok = len(qs) >= 150 and all(v >= 15 for v in fam.values()) and 0.25 <= held <= 0.42
    return ok, f"{len(qs)} questions, {fam}, {held:.0%} held out"


def zero_model() -> tuple[bool, str]:
    t = ROOT / "tests" / "test_zero_model.py"
    if not t.exists():
        return False, "tests/test_zero_model.py missing"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(t)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    return r.returncode == 0, (r.stdout.strip().splitlines() or ["no output"])[-1][:120]


def iterated() -> tuple[bool, str]:
    d = _j(M / "iterations.json")
    if not d:
        return False, "no iterations.json"
    b, w = d.get("baseline_heldout") or {}, d.get("winner_heldout") or {}
    if not b or not w:
        return False, "iterations.json lacks held-out scores"
    ok = (w["hit3"] >= b["hit3"] and w["f2_5"] >= b["f2_5"] and (w["hit3"] > b["hit3"] or w["f2_5"] > b["f2_5"]))
    return ok, f"held-out hit@3 {w['hit3']:.3f} vs {b['hit3']:.3f}, F2@5 {w['f2_5']:.3f} vs {b['f2_5']:.3f}"


def confirmed() -> tuple[bool, str]:
    d = _j(M / "confirm.json")
    if not d:
        return False, "no confirm.json"
    ok = d.get("same_top1", 0) >= 0.9 and d.get("models_used") == []
    return ok, f"same top result on {d.get('same_top1', 0):.0%} of {d.get('n')} questions, models used {d.get('models_used')}"


def listed() -> tuple[bool, str]:
    d = _j(M / "listing.json")
    if not d or not d.get("execute_url"):
        return False, "no listing.json"
    if not d.get("free"):
        return False, "listing is not free"
    try:
        r = urllib.request.Request(d["execute_url"], method="POST", data=json.dumps({"inputs": {"query": "text embedding model"}}).encode(),
                                   headers=mixpeek_headers({"Content-Type": "application/json",
                                                            "X-Mixpeek-Caller": "minipeek-registry-check"}))
        with urllib.request.urlopen(r, timeout=60) as f:
            body = json.loads(f.read() or b"{}")
        n = len(body.get("documents") or body.get("results") or [])
    except Exception as e:  # noqa: BLE001
        return False, f"keyless call failed: {type(e).__name__} {str(e)[:80]}"
    return n > 0, f"{d['execute_url']} answered with {n} results"


def adopted() -> tuple[bool, str]:
    d = _j(M / "listing.json") or {}
    src = (ROOT / "minipeek" / "registry.py").read_text()
    pn = d.get("public_name") or "\0"
    ok = pn in src and "marketplace/catalog" in src and bool(d.get("told_seo"))
    return ok, f"registry.py uses the listing: {pn in src and 'marketplace/catalog' in src}; mixpeek-seo told: {bool(d.get('told_seo'))}"


def main() -> int:
    steps = [("evals", evals), ("zero-model", zero_model), ("iterated", iterated), ("confirmed", confirmed),
             ("listed", listed), ("adopted", adopted)]
    res = []
    for n, f in steps:
        try:
            ok, why = f()
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"{type(e).__name__}: {str(e)[:100]}"
        res.append((n, ok, why))
    done = sum(ok for _, ok, _ in res)
    nxt = next((f"{n}: {w}" for n, ok, w in res if not ok), "all six pass")
    print(json.dumps({"done": done, "total": len(res), "summary": f"{done} of {len(res)}; next {nxt}",
                      "steps": {n: [ok, w] for n, ok, w in res}}))
    return 0 if done == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
