"""Custom extractors: any model, workflow or code, under a name a manifest can use.

Two forms, both read from the plugin directory (MINIPEEK_PLUGINS, default <MINIPEEK_HOME>/plugins) at start:

1. Mixpeek's declarative plugin file, unchanged (the same YAML Mixpeek's standalone image reads from /data/plugins):

       name: product_copy_embedder
       version: v1
       extends: text_extractor/v1
       input: {field: content}
       output: {vector_index: {model: <an output name>}}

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
   mixpeek://caption_lengths@v1/len_vec by vector or document, and by text or image once it passes
   query=fn(value, kind, output), which embeds the query in the same space. To run it on Mixpeek, ship it as a Mixpeek plugin (a declarative file, or
   a pipeline Mixpeek can run); the manifest that names it doesn't change.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Callable

import yaml

REGISTRY: dict[str, dict] = {}


def extractor(name: str, version: str = "v1", vectors: dict[str, int] | None = None, description: str = "",
              reads: list[str] | None = None, writes: dict[str, str] | None = None, pieces: str | None = None,
              query: Callable | None = None):
    """Register a function as the extractor `name@version`.

    reads, writes and pieces are optional typed declarations of what the function takes and makes:
    reads lists the keys it needs on its input (types such as video, image, audio, text, spans, or a field name;
    "video|image" means either), writes maps each key it writes to its type, and pieces names the level its
    documents form when it writes several per input (scene, face, beat). They change nothing at run time.

    query embeds what a search sends, in the space of the vectors run writes: query(value, kind, output) -> vector,
    where kind is "text" (a str) or "image" (its bytes) and output is the vector's name. Taxonomy labels use it too.
    Without it the vectors can be searched by vector or by document, and a text or image query is refused."""

    def wrap(fn: Callable) -> Callable:
        REGISTRY[f"{name}@{version}"] = {"kind": "python", "fn": fn, "vectors": dict(vectors or {}),
                                         "description": description or (fn.__doc__ or "").strip(),
                                         "reads": list(reads or []), "writes": dict(writes or {}), "pieces": pieces, "query": query}
        return fn

    return wrap


def query_embedder(output: str) -> tuple[str, Callable | None] | None:
    """(extractor, its query function or None) for a vector a Python extractor declares; None when none declares it."""
    for key, plug in REGISTRY.items():
        if plug.get("kind") == "python" and output in (plug.get("vectors") or {}):
            return key, plug.get("query")
    return None


def plugin_dir() -> Path:
    return Path(os.environ.get("MINIPEEK_PLUGINS") or Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "plugins")


def load(directory: str | Path | None = None) -> list[str]:
    """Load every plugin file in the directory; returns the names registered."""
    _builtin_functions()
    d = Path(directory) if directory else plugin_dir()
    if not d.is_dir():
        return []
    before = set(REGISTRY)
    for f in sorted(d.rglob("*")):
        if f.suffix in (".yaml", ".yml"):
            raw = f.read_bytes()
            spec = yaml.safe_load(raw) or {}
            if not spec.get("extends"):
                continue
            base, _, base_ver = str(spec["extends"]).partition("/")
            REGISTRY[f"{spec['name']}@{spec.get('version', 'v1')}"] = {
                "kind": "declarative", "base": base, "base_version": base_ver or "v1",
                "input_field": (spec.get("input") or {}).get("field"),
                "model": ((spec.get("output") or {}).get("vector_index") or {}).get("model"),
                "description": spec.get("description", ""), "file": str(f), "sha256": hashlib.sha256(raw).hexdigest()}
        elif f.suffix == ".py" and not f.name.startswith("_"):
            mod = importlib.util.spec_from_file_location(f"minipeek_plugin_{f.stem}", f)
            m = importlib.util.module_from_spec(mod)
            mod.loader.exec_module(m)
    return sorted(set(REGISTRY) - before)


def cloud_index_name(repo: str, commit: str | None, model_version: str = "1.0.0") -> str:
    """The vector index Mixpeek writes for a Hugging Face extractor: the imported model's id, as
    api/models/huggingface.py names it (registry_name: hf_<repo slug> cut to fit 64 characters, then _<commit[:8]>;
    version 1.0.0) and api/models/services.py ids it (name_<version with dots as underscores>)."""
    slug = "_".join(p for p in "".join(c if c.isalnum() else "_" for c in repo.lower()).split("_") if p)
    tail = f"_{(commit or '')[:8]}"
    return (f"hf_{slug}"[: 64 - len(tail)] + tail) + "_" + model_version.replace(".", "_")


def register_huggingface(name: str, version: str, repo: str, revision: str | None, key: str, output: str | None = None,
                         catalog_id: str | None = None, commit: str | None = None, base: str = "text_extractor") -> dict:
    """A manifest extractor with source.huggingface (Mixpeek imports the Hub snapshot and serves it as a text extractor;
    the bring-your-own-model template declares its model this way). Here it runs the model's ONNX export from the
    catalog (embed.register made it runnable under `key`). Its feature URI is the one Mixpeek writes,
    mixpeek://<name>@<version>/<cloud_index_name(repo, commit)> (the document proof of 12-09 had a retriever refused on
    Cloud for naming the output `embedding`); the vectors are kept locally under `key`."""
    output = output or (cloud_index_name(repo, commit or revision) if (commit or revision) else "embedding")
    spec = {"kind": "huggingface", "base": base, "base_version": "v1", "model": key, "output": output,
            "repo": repo, "revision": revision, "commit": commit, "catalog_id": catalog_id, "input_field": None,
            "description": f"{repo} from the Hugging Face Hub (source.huggingface)"}
    REGISTRY[f"{name}@{version}"] = spec
    return spec


def register_record(name: str, version: str, plug: dict) -> dict | None:
    """A plugin record with no code of its own (a manifest's source.marketplace): one that names a model and writes a
    vector embeds with that model through the path that reads its kind of input; one with neither stores the fields
    it is given. Which path reads which input is data (contract/local.json, plugin_paths)."""
    from . import defaults, registry

    model = registry.model_of(plug)
    has_vector = "vector" in (plug.get("writes") or {}).values()
    reads = [x for r in plug.get("reads") or [] for x in str(r).split("|")]
    paths = defaults.get("plugin_paths")
    if model is None or not has_vector:
        if plug.get("models") or has_vector or set(plug.get("parameters") or {}) & set(paths["prompt_parameters"]):
            return None
        base = paths["stores"]
    else:
        category = (model.get("task") or {}).get("category")
        base = paths["by_category"].get(category) or next((paths["by_input"][k] for k in paths["input_order"] if k in reads), None)
        if base is None:
            return None
    # the vector is stored under the name the record itself writes (Mixpeek's runtime writes that name); a record that
    # names no one vector takes its model's
    own = [k for k, v in (plug.get("writes") or {}).items() if v == "vector"]
    vec = (own[0] if len(own) == 1 else registry.vector_name(model)) if model is not None and has_vector else None
    spec = {"kind": "record", "base": base, "base_version": "v1", "model": vec,
            "input_field": None, "plugin": plug["name"], "description": plug.get("description")}
    REGISTRY[f"{name}@{version}"] = spec
    return spec


def declared() -> list[dict]:
    """The manifest `extractors:` entries for the extractors registered from a manifest: source.huggingface models
    and source.catalog functions, so an exported manifest names the same sources it was applied with."""
    return [{"name": k.split("@")[0], "version": k.split("@")[1],
             # Mixpeek requires a pinned revision; the commit minipeek resolved stands in when none was given
             "source": {"huggingface": {"repo": v["repo"], **({"revision": v.get("revision") or v.get("commit")}
                                                              if (v.get("revision") or v.get("commit")) else {})}}}
            for k, v in sorted(REGISTRY.items()) if v.get("kind") == "huggingface"] + [
        # a registry plugin is named by its record's own name, the spelling Mixpeek's manifest already takes
        {"name": k.split("@")[0], "version": k.split("@")[1], "source": {"marketplace": v.get("plugin") or k.split("@")[0]}}
        for k, v in sorted(REGISTRY.items()) if v.get("card") or v.get("kind") == "record"]


def _builtin_functions() -> None:
    """The extractors minipeek ships as plugins (llm_function), registered on first use."""
    from . import llm_functions  # noqa: F401


def resolve(name: str, version: str) -> dict | None:
    if f"{name}@{version}" not in REGISTRY:
        _builtin_functions()
    return REGISTRY.get(f"{name}@{version}")
