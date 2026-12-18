"""What this package runs when a manifest names nothing more specific, as data: contract/local.json.

The code of this package names no model, provider or tool that runs one (tests/test_no_names.py). Where it needs one
(the vector a text extractor writes by default, the program that reads text off a picture, a hosted model's endpoint
and what it costs) it asks here by what the thing is for, and the answer is data that a registry record or a manifest
can replace.

    defaults.get("outputs.text")         the default text vector's name
    defaults.get("tools.ocr.program")    the program that reads text in a picture
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def data() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "contract", "local.json"), encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _prompts() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "contract", "prompts.json"), encoding="utf-8") as f:
        return json.load(f)


def get(path: str, default: Any = None) -> Any:
    cur: Any = _prompts() if path.startswith("prompts.") else data()
    path = path[len("prompts."):] if path.startswith("prompts.") else path
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def lib(path: str):
    """The library object the data names at `path` ({"module": ..., "attr": ...}): imported here, so the code that
    uses it names no library of a particular model. Raises ImportError when it is not installed."""
    import importlib

    spec = get(path)
    mod = importlib.import_module(spec["module"])
    return getattr(mod, spec["attr"]) if spec.get("attr") else mod


def prompt(key: str, **blanks) -> str:
    """The words for `key` in contract/prompts.json, with its {blanks} filled: what minipeek hands a model where a
    manifest or a caller gives none. The package's code writes no prompt of its own."""
    return get("prompts." + key).format(**blanks)
