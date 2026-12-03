"""Custom extractors: any model, workflow or code, under a name a manifest can use.

Two forms, both read from the plugin directory (MINIPEEK_PLUGINS, default <MINIPEEK_HOME>/plugins) at start:

1. Mixpeek's declarative plugin file, unchanged (the same YAML Mixpeek's standalone image reads from /data/plugins):

       name: product_copy_embedder
       version: v1
       extends: text_extractor/v1
       input: {field: content}
       output: {vector_index: {model: all_minilm_l6_v2_v1}}

   It runs the built-in it extends with the input field and model it names, so the same file works in both places.

2. A Python function, for anything else (a Hugging Face model, an OCR engine, an HTTP call, a whole workflow):

       from minipeek import extractor

       @extractor("caption_lengths", "v1", vectors={"len_vec": 2})
       def run(row, params, ctx):
           text = row.get("caption") or ""
           return [{"words": len(text.split()), "_vectors": {"len_vec": [len(text), len(text.split())]}}]

   It gets the source row (an object or a parent document), the collection's feature_extractor.parameters and a
   context, and returns the documents for that row: plain dicts, with vectors under _vectors keyed by output name.
   minipeek adds ids, lineage and field_passthrough. Its vectors are searchable as
   mixpeek://caption_lengths@v1/len_vec. To run it on Mixpeek, ship it as a Mixpeek plugin (a declarative file, or
   a pipeline Mixpeek can run); the manifest that names it doesn't change.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Callable

import yaml

REGISTRY: dict[str, dict] = {}


def extractor(name: str, version: str = "v1", vectors: dict[str, int] | None = None, description: str = ""):
    """Register a function as the extractor `name@version`."""

    def wrap(fn: Callable) -> Callable:
        REGISTRY[f"{name}@{version}"] = {"kind": "python", "fn": fn, "vectors": dict(vectors or {}),
                                         "description": description or (fn.__doc__ or "").strip()}
        return fn

    return wrap


def plugin_dir() -> Path:
    return Path(os.environ.get("MINIPEEK_PLUGINS") or Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "plugins")


def load(directory: str | Path | None = None) -> list[str]:
    """Load every plugin file in the directory; returns the names registered."""
    d = Path(directory) if directory else plugin_dir()
    if not d.is_dir():
        return []
    before = set(REGISTRY)
    for f in sorted(d.rglob("*")):
        if f.suffix in (".yaml", ".yml"):
            spec = yaml.safe_load(f.read_text()) or {}
            if not spec.get("extends"):
                continue
            base, _, base_ver = str(spec["extends"]).partition("/")
            REGISTRY[f"{spec['name']}@{spec.get('version', 'v1')}"] = {
                "kind": "declarative", "base": base, "base_version": base_ver or "v1",
                "input_field": (spec.get("input") or {}).get("field"),
                "model": ((spec.get("output") or {}).get("vector_index") or {}).get("model"),
                "description": spec.get("description", ""), "file": str(f)}
        elif f.suffix == ".py" and not f.name.startswith("_"):
            mod = importlib.util.spec_from_file_location(f"minipeek_plugin_{f.stem}", f)
            m = importlib.util.module_from_spec(mod)
            mod.loader.exec_module(m)
    return sorted(set(REGISTRY) - before)


def resolve(name: str, version: str) -> dict | None:
    return REGISTRY.get(f"{name}@{version}")
