"""Mixpeek's stage parameters as one source: defaults, required parameters and allowed values, from its own models.

contract/stage_catalog.json is generated in Mixpeek's repo (server/scripts/ci/minipeek_compat.py --emit) from the
parameter model of every registered retriever stage, and Mixpeek's CI fails when this copy differs from what its
models say. Every stage here runs on resolve(stage_id, params): the caller's parameters over Mixpeek's defaults,
refused (as Mixpeek answers 422) when a required one is missing or a value is outside its enum. So a default changed
in Mixpeek changes here by regenerating the file, and a stage's own code reads a parameter without a default of its
own.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from .stages import StageError

# Stages minipeek runs that Mixpeek has no stage for yet. Stages are free in minipeek (docs/PARITY.md); each one is a
# Cloud gap listed there, and a name here that Mixpeek's catalog gains fails tests/test_catalog.py so it is re-checked.
LOCAL_ONLY = {"audio_match": "scores a query clip against each recording's audio fingerprint segments (PARITY.md)"}
# Values minipeek takes for a Mixpeek stage's parameter that Mixpeek does not take yet: (stage, parameter) -> {value: what
# it does}. Each is a Cloud gap; a value here that Mixpeek's catalog gains fails tests/test_catalog.py so it is re-checked.
LOCAL_VALUES = {("feature_search", "fusion"): {
    "zscore": "each search's scores standardised over all its candidates, a document placed by its best standing"}}


@lru_cache(maxsize=1)
def specs() -> dict[str, dict[str, dict]]:
    cat = json.loads((Path(__file__).parent / "contract" / "stage_catalog.json").read_text())
    return {s["stage_id"]: {p["name"]: p for p in s["params"]} for s in cat["stages"]}


def _template(v) -> bool:
    return isinstance(v, str) and "{{" in v


@lru_cache(maxsize=1)
def _types() -> dict[str, str]:
    cat = json.loads((Path(__file__).parent / "contract" / "stage_catalog.json").read_text())
    return {s["stage_id"]: s.get("stage_type") or s.get("category") for s in cat["stages"]}


def stage_type(stage_id: str) -> str | None:
    """filter, sort, reduce, apply or enrich, from Mixpeek's catalog: a manifest may leave stage_type out."""
    return _types().get(stage_id)


def resolve(stage_id: str, params: dict | None) -> dict:
    """The parameters a stage runs with: Mixpeek's defaults, then the caller's."""
    sp = specs().get(stage_id)
    params = dict(params or {})
    if sp is None:
        return params
    out = {n: copy.deepcopy(p["default"]) for n, p in sp.items() if not p.get("required") and p.get("default") is not None}
    out.update(params)
    missing = [n for n, p in sp.items() if p.get("required") and params.get(n) is None]
    if missing:
        raise StageError(f"{stage_id} needs {', '.join(missing)}")
    for n, v in params.items():
        allowed = (sp.get(n) or {}).get("enum")
        if allowed and v is not None and not _template(v) and v not in allowed and v not in LOCAL_VALUES.get((stage_id, n), {}):
            raise StageError(f"{stage_id} {n} is {v!r}; it takes one of {', '.join(map(str, allowed))}")
    return out
