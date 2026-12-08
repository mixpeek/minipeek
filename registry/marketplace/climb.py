"""Climb the registry's zero-model retriever locally with explore (criteria: no models) and write the iteration log.

    python3 registry/marketplace/climb.py [--rounds 8]

Reads registry/marketplace/cards.jsonl and registry/evals.json; writes registry/marketplace/iterations.json (every
variant, each round, baseline and winner scores on the tuning and held-out thirds, per family) and manifest.yaml (the
winner, with its seed rows, ready for minipeek push). Runs in a throwaway minipeek store.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

GOAL = ("Find the Mixpeek models and retriever stages that fit an agent's goal: task, modality, size and CPU limits, "
        "licence, what pairs with what, and which stage does a job")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    a = ap.parse_args(argv)
    os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="registry-climb-"))
    from minipeek.explore import explore
    from minipeek.service import Service

    qs = json.loads((HERE.parent / "evals.json").read_text())["questions"]
    rec = explore(Service(), GOAL, str(HERE / "cards.jsonl"), qs, name="model-registry", max_rounds=a.rounds,
                  criteria={"models": "none", "apart_families": ["use"]})  # real use watched on its own (use_evals.py)
    (HERE / "manifest.yaml").write_text(rec.pop("manifest"))
    (HERE / "iterations.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("winner", "baseline_tune", "winner_tune", "baseline_heldout", "winner_heldout",
                                          "models_used", "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
