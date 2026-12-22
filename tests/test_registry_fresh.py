"""The registry's cards are current: every card's model matches Mixpeek's catalog.

registry/marketplace/cards.jsonl is what the mixpeek-models listing searches. A card is stale when the model it
describes changed in Mixpeek's catalog (a licence, a size, a status, a model added or dropped) and the card did not.
Rebuild each card from the catalog with catalog.build and compare every field the catalog decides; the fields
minipeek's evidence decides (wins, losses, runs, the measured sentence in the whole-card text) are left out, since
they move with runs, not with the catalog.

Two sources, each checked when it can be reached:
- the live discovery API (GET /v1/discovery/models and /stages), skipped offline;
- generated/models.json in a mixpeek checkout (MIXPEEK_REPO, default ~/Dev/mixpeek), the file the discovery API
  serves from, skipped when no checkout is there. It has models only, so stages are checked against the API alone.

Fix a failure with `python3 registry/marketplace/catalog.py` then `registry/marketplace/sync.py`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "registry" / "marketplace"))

import catalog  # noqa: E402

EVIDENCE_FIELDS = {"card", "registry_hash", "runs", "wins", "losses"}


def _cards() -> dict[str, dict]:
    rows = [json.loads(l) for l in (ROOT / "registry" / "marketplace" / "cards.jsonl").read_text().splitlines() if l.strip()]
    return {r["key"]: r for r in rows}


#: Card fields that say what runs on the deployment answering the discovery API.
DEPLOYMENT_FIELDS = {"deployment_batch", "deployment_note", "deployment_query", "deployment_runs", "runnable"}


def _stale(built: list[dict], kinds: set[str]) -> list[str]:
    have = {k: v for k, v in _cards().items() if v["kind"] in kinds}
    want = {r["key"]: r for r in built if r["kind"] in kinds}
    out = [f"{k}: in the catalog, no card" for k in sorted(set(want) - set(have))]
    out += [f"{k}: a card, not in the catalog" for k in sorted(set(have) - set(want))]
    for k in sorted(set(have) & set(want)):
        diff = sorted(f for f in set(have[k]) | set(want[k]) if f not in EVIDENCE_FIELDS and have[k].get(f) != want[k].get(f))
        if diff:
            out.append(f"{k}: {', '.join(diff)} differ (card {have[k].get(diff[0])!r}, catalog {want[k].get(diff[0])!r})")
    return out


@pytest.mark.skipif(os.environ.get("MINIPEEK_LIVE_REGISTRY") != "1",
                    reason="the live API moves when Mixpeek edits a stage, which no minipeek commit causes: "
                           "registry-fresh.yml rebuilds the cards daily and runs this with MINIPEEK_LIVE_REGISTRY=1")
def test_cards_match_live_discovery_api():
    try:
        models, stages = catalog.load(None)
    except OSError as e:  # urllib's URLError is an OSError: offline, or the API is down
        pytest.skip(f"discovery API unreachable: {e}")
    # What runs on a deployment changes with what is served at that moment (an
    # app at zero replicas reads as not served), so it is not a staleness signal.
    stale = [s for s in _stale(catalog.build(models, stages, []), {"model", "stage"})
             if not set(s.split(": ", 1)[1].split(" differ")[0].split(", ")) <= DEPLOYMENT_FIELDS]
    assert not stale, f"{len(stale)} stale cards (live discovery API):\n" + "\n".join(stale[:30])


def test_cards_match_generated_models_json():
    p = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek")) / "server/shared/inference/catalog/generated/models.json"
    if not p.exists():
        pytest.skip(f"no mixpeek checkout at {p.parents[4]} (set MIXPEEK_REPO)")
    models = json.loads(p.read_text())["models"]
    try:  # a stage names the models it runs, which puts it in their pairs: stages come from the API
        stages, skip = catalog.load(None)[1], set()
    except OSError:
        stages, skip = [], {"pairs", "pairs_text"}
    # What runs on a deployment (deployment_*, runnable) is answered live per
    # deployment by the discovery API and is not in the generated file.
    skip |= DEPLOYMENT_FIELDS
    stale = [s for s in _stale(catalog.build(models, stages, []), {"model"})
             if not set(s.split(": ", 1)[1].split(" differ")[0].split(", ")) <= skip]
    assert not stale, f"{len(stale)} stale cards ({p}):\n" + "\n".join(stale[:30])


# ---- one derivation (12-08): Mixpeek's catalog writes the cards; minipeek keeps a byte-for-byte copy -----------------

import subprocess  # noqa: E402

from minipeek import _cards as derive  # noqa: E402


def test_vendored_derivation_is_mixpeeks():
    """minipeek/_cards.py is server/shared/inference/catalog/cards.py as committed on mixpeek's main."""
    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    if not (repo / ".git").exists():
        pytest.skip(f"no mixpeek checkout at {repo} (set MIXPEEK_REPO)")
    r = subprocess.run(["git", "-C", str(repo), "show", "origin/main:server/shared/inference/catalog/cards.py"],
                       capture_output=True)
    if r.returncode:
        pytest.skip("cards.py is not on mixpeek's origin/main yet")
    assert (ROOT / "minipeek" / "_cards.py").read_bytes() == r.stdout, \
        "copy server/shared/inference/catalog/cards.py from mixpeek's main to minipeek/_cards.py"


def test_served_cards_are_the_derivation():
    """What discovery serves (view=card, and each stage's search_text) is what the copy derives from the same records."""
    import urllib.error

    try:
        served = catalog._get("/v1/discovery/models?view=card&limit=500")
        models, stages = catalog.load(None)
    except urllib.error.HTTPError as e:
        if e.code == 422:
            pytest.skip("discovery does not serve view=card yet (the catalog change is not deployed)")
        raise
    except OSError as e:
        pytest.skip(f"discovery API unreachable: {e}")
    probe = set(derive.model_card({"id": "x"}))
    if not all(probe <= set(c) for c in served["models"]):
        pytest.skip("discovery serves cards from older rules (the catalog change is not deployed yet)")
    # Two inputs come from Mixpeek rather than the copy: each `use` snippet (built and checked by Mixpeek's own
    # validators, card_use.py) and minipeek_local.json, the table `local` is read from.
    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    r = subprocess.run(["git", "-C", str(repo), "show", "origin/main:server/shared/inference/catalog/minipeek_local.json"],
                       capture_output=True)
    if r.returncode:
        pytest.skip(f"no minipeek_local.json on mixpeek's origin/main at {repo} (set MIXPEEK_REPO)")
    table = json.loads(r.stdout)
    uses = {c["subject_id"]: c.get("use") for c in served["models"]}
    derived = derive.model_cards([{k: v for k, v in m.items() if k not in ("card", "search_text")} for m in models],
                                 uses, table)
    # The full response also includes the deployment's current availability. Apply the same overlay
    # as discovery before comparing all fields, including the disabled runnable flag.
    for model in models:
        support = model.get("deployment")
        if support and model["id"] in derived:
            card = derived[model["id"]]
            for k in ("batch", "query", "runs", "note"):
                card["deployment_" + k] = support.get(k)
            if support.get("runs") is False:
                card["runnable"] = False
    bad = [c["key"] for c in served["models"] if derived.get(c["subject_id"]) != c]
    assert not bad, f"served cards differ from the derivation: {bad[:10]}"
    by = {c["key"]: c for c in derive.stage_cards(stages, models, {s["stage_id"]: s.get("use") for s in stages}, table)}
    bad = [s["stage_id"] for s in stages
           if any(s.get(f) != by[f"stage:{s['stage_id']}"].get(f) for f in ("search_text", "use", "local", "task"))]
    assert not bad, f"served stage search_text differs from the derivation: {bad[:10]}"
