"""Write minipeek's measured runs back into Mixpeek's model catalog, where the registry cards are derived.

    MIXPEEK_REGISTRY_KEY=... python3 registry/marketplace/writeback.py --mixpeek ~/Dev/mixpeek [--check]

Reads the registry's evidence bucket (minipeek.registry.record and the matrix write one object per run) and writes
server/shared/inference/catalog/evidence/minipeek/<model_id>.json in a Mixpeek checkout: one EvidenceItem of kind
minipeek_matrix per run, aggregate scores only (no queries, no documents). build.py validates the files, appends the
rows to each model's evidence, and cards.py turns them into the card's "Measured by minipeek" sentence. Stage runs
(feature_search, rerank) stay in the bucket: the catalog has records for models only.

--check exits 1 when the files in the checkout differ from what the bucket gives (nothing is written).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from catalog import registry_evidence  # noqa: E402

REL = Path("server/shared/inference/catalog/evidence/minipeek")
SOURCE = "https://github.com/mixpeek/minipeek/tree/main/matrix"


def item(e: dict) -> dict:
    out = {"dataset": str(e["dataset_id"]), "metric": str(e.get("metric") or "score"), "score": round(float(e["value"]), 4),
           "baseline": "round 0", "held_out": True, "date": str(e.get("created_at") or "")[:10],
           "source": f"{SOURCE} ({e.get('source') or 'minipeek run'})", "kind": "minipeek_matrix",
           "dataset_id": str(e["dataset_id"]), "won": bool(e.get("won"))}
    if e.get("baseline") is not None:
        out["baseline_score"] = round(float(e["baseline"]), 4)
    if e.get("delta") is not None:
        out["delta"] = round(float(e["delta"]), 4)
    if e.get("task"):
        out["task"] = str(e["task"])
    if isinstance(e.get("n_queries"), int) and e["n_queries"] > 0:
        out["n_queries"] = e["n_queries"]
    return out


def files(evidence: list[dict]) -> dict[str, str]:
    by: dict[str, list[dict]] = defaultdict(list)
    for e in evidence:
        if e.get("kind") == "model" and e.get("dataset_id") and e.get("value") is not None and e.get("created_at"):
            by[e["subject_id"]].append(item(e))
    return {mid: json.dumps({"items": sorted(rows, key=lambda r: (r["date"], r["dataset"], r["metric"], r["score"], r["source"]))},
                            indent=1, ensure_ascii=False) + "\n" for mid, rows in sorted(by.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixpeek", required=True, help="a Mixpeek checkout")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.mixpeek).expanduser() / REL
    want = files(registry_evidence())
    if not want:
        print("no evidence read (MIXPEEK_REGISTRY_KEY unset?)")
        return 1
    have = {p.stem: p.read_text() for p in d.glob("*.json")} if d.is_dir() else {}
    stale = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    if a.check:
        print("stale:", stale or "none")
        return 1 if stale else 0
    d.mkdir(parents=True, exist_ok=True)
    for k in stale:
        if k in want:
            (d / f"{k}.json").write_text(want[k])
        else:
            (d / f"{k}.json").unlink()
    print(f"{len(want)} models, {sum(w.count('minipeek_matrix') for w in want.values())} runs; rewrote {stale or 'nothing'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
