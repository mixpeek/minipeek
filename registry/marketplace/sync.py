"""Keep the hosted registry cards current: rebuild them from the discovery API and minipeek's evidence, then write the
ones that changed into the operations namespace (passthrough, so no model runs).

    MIXPEEK_API_KEY=... [MIXPEEK_REGISTRY_KEY=...] python3 registry/marketplace/sync.py [--dry-run]

A changed card's object is deleted and created again (the org does not re-extract an upserted object), a card the
catalog no longer has is deleted, and objects left without a document are resubmitted. Only the fields the hosted
bucket declares are written. Evidence is read with MIXPEEK_REGISTRY_KEY; writing evidence stays key-only, the
marketplace listing only searches.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

import catalog  # noqa: E402
import publish  # noqa: E402


def main(argv=None) -> int:
    publish.LOOP = os.environ.setdefault("MIXPEEK_LOOP", "minipeek-registry-sync")
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="mixpeek-operations")
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    key = os.environ["MIXPEEK_API_KEY"]
    import registry_sync as RS

    models, stages = catalog.load(None)
    rows = catalog.build(models, stages, catalog.registry_evidence(a.api))
    m = publish.renamed((HERE / "manifest.yaml").read_text(), a.namespace, "")
    bucket = next(b for b in m["buckets"] if b["name"] == publish.NAMES["rows"])
    props = set(bucket["schema"]["properties"])
    out = [{k: v for k, v in r.items() if k in props and v is not None} for r in rows]
    print(f"{len(out)} cards built ({len(models)} models, {len(stages)} stages)")
    if a.dry_run:
        return 0
    n = RS.upsert(a.api, key, publish.NAMES["rows"], out, ns=a.namespace, prune=True)
    print(f"{n} cards written")
    left = RS.fill_missing(a.api, key, publish.NAMES["rows"], publish.NAMES["rows_c"], ns=a.namespace)
    print(f"{left} cards without a document")
    (HERE / "cards.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
