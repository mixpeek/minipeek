"""The namespace manifest, both ways: apply a Mixpeek manifest here, and export a namespace as one Mixpeek applies.

Apply reads the same YAML `POST /v1/manifest/apply` takes: parameters (`${{ params.x }}`), namespaces, buckets,
collections (bucket or collection sources, feature_extractor, taxonomy_applications), retrievers, taxonomies
(inline labels with match_on, or a config), clusters, triggers and seed. It creates what is missing in dependency order, then
runs one batch per seeded bucket, as the platform's seed batches do. Sections minipeek doesn't run (alerts,
webhooks, storage_connections, bucket_syncs) are reported as skipped,
with the reason, and never dropped quietly.

Export writes the namespace back as a manifest with `${{ params.namespace }}` in place of the name, so the file you
tuned here applies to Mixpeek unchanged.
"""

from __future__ import annotations

from . import defaults

import copy
import re
from typing import Any

import yaml

from . import yamlio

from .store import Conflict

SKIPPED_SECTIONS = ("alerts", "webhooks")


IMAGE_TASKS = ("image-embedding", "image_embedding", "zero-shot-image-classification")


IMAGE_MODEL_TYPES = tuple(defaults.get("image_model_types"))  # Hub model types that have an image tower



# shared/manifest/models.py map_stage_collection_refs: a collection a manifest names inside a stage's parameters is
# stored as its id at apply, as spec.collections is. Ids and templates pass through; a name that resolves to nothing
# is left as written.
_STAGE_COLLECTION_LIST_KEYS = ("collection_identifiers", "collection_ids", "example_collection_ids", "centroid_collection_ids")
_STAGE_COLLECTION_ID_KEYS = ("target_collection_id", "reference_collection_id")


def _map_stage_collection_refs(value, fn):
    """A copy of stage parameters with fn applied to every collection reference in them (Mixpeek's
    map_stage_collection_refs)."""
    if isinstance(value, list):
        return [_map_stage_collection_refs(v, fn) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for k, v in value.items():
        if k in _STAGE_COLLECTION_LIST_KEYS and isinstance(v, list):
            out[k] = [fn(x) for x in v]
        elif k in _STAGE_COLLECTION_ID_KEYS and isinstance(v, str):
            out[k] = fn(v)
        elif k == "document_ref" and isinstance(v, dict) and "collection_id" in v:
            out[k] = {**v, "collection_id": fn(v["collection_id"])}
        else:
            out[k] = _map_stage_collection_refs(v, fn)
    return out


def _stage_collection_refs(value, ns):
    """At apply: each collection a stage names, as its id."""
    def one(ref):
        if not isinstance(ref, str) or not ref or ref.startswith("col_") or "{{" in ref:
            return ref
        have = ns.find("collections", ref)
        return have["collection_id"] if have else ref

    return _map_stage_collection_refs(value, one)


def _stage_collection_names(value, ns):
    """At export: each collection id a stage holds, as the name apply resolves again (Mixpeek's exporter
    _collection_refs_as_names). An id stored in a stage would not exist in the namespace the manifest is applied to."""
    from .stages import scope_name

    def one(ref):
        if isinstance(ref, str) and ref.startswith("col_") and ns.find("collections", ref):
            return scope_name(ns, ref)
        return ref

    return _map_stage_collection_refs(value, one)


def _image_model(hf: dict) -> bool:
    """As Cloud's extends_for_source (shared/extractors/org_model_source.py): framework transformers or onnx runs
    under image_extractor, sentence-transformers under text_extractor; with no framework, an image-input model
    (here: the repo's config names an image or image-text architecture) runs as an image model."""
    fw = (hf.get("framework") or "").strip().lower()
    if fw:
        return fw in ("transformers", "onnx")
    try:
        from transformers import AutoConfig

        mt = AutoConfig.from_pretrained(hf["repo"], revision=hf.get("revision")).model_type or ""
    except Exception:  # no transformers, or the config can't be read: the text path decides
        return False
    return mt.split("_")[0] in IMAGE_MODEL_TYPES


def declare_extractors(items: list[dict]) -> list[tuple[str, str, str | None]]:
    """Register each `extractors:` entry minipeek can run: a source.catalog function from the model registry
    (minipeek.cards: any record with a function block, run from that record alone); a source.huggingface text model whose catalog record (read
    from the model registry, no key) names an ONNX export, tokenizer and encoding, or any Hub cross-encoder declared
    with task: score (run with sentence-transformers, named by the rerank stage as <name>_<version>).
    -> [(name, status, error)]."""
    from . import embed, plugins, registry

    out = []
    for x in items or []:
        name, ver = x.get("name"), x.get("version", "v1")
        card = (x.get("source") or {}).get("catalog")
        market = (x.get("source") or {}).get("marketplace")
        if market and not card:  # a plugin record, by its own name: its code, its model, or the fields it stores
            if plugins.resolve(name, ver) is not None:  # minipeek ships that plugin itself: no registry read is needed
                out.append((name, "created", None))
                continue
            plug = registry.plugin(str(market), ver)
            if plug is None:
                unread = registry.unreadable()
                out.append((name, "failed", f"the model registry could not be read ({unread}), so plugin record {market}@{ver} is unknown")
                           if unread else
                           (name, "skipped", f"no plugin record {market}@{ver} in the registry minipeek reads; Mixpeek applies it"))
                continue
            if plug.get("record"):
                card = plug["record"]
            elif plugins.register_record(name, ver, plug) is not None:
                out.append((name, "created", None))
                continue
            elif plugins.resolve(name, ver) is not None:  # minipeek's own implementation of that plugin
                out.append((name, "created", None))
                continue
            else:
                out.append((name, "failed", f"plugin record {market}@{ver} names no code, model or stored fields minipeek can run"))
                continue
        if card:  # a function from the model registry: run from its record alone (minipeek.cards)
            from . import cards
            try:
                cards.register_card(name, ver, str(card).removeprefix("catalog://"))
                out.append((name, "created", None))
            except cards.CardError as e:
                out.append((name, "failed", str(e)))
            continue
        hf = (x.get("source") or {}).get("huggingface") or {}
        if not hf.get("repo"):
            out.append((name, "skipped", "minipeek runs extractors declared with source.huggingface; Mixpeek applies the rest"))
            continue
        if hf.get("task") in ("score", "rerank"):  # a cross-encoder: the rerank stage names it as <name>_<version>
            embed.register_reranker(f"{name}_{ver}", hf["repo"], hf.get("revision"), hf.get("max_tokens"),
                                    hf.get("prompt"))
            out.append((name, "created", None))
            continue
        if hf.get("task") in IMAGE_TASKS or _image_model(hf):  # a Hub image model with a text tower: image vectors, text tower queries
            key = f"{name}_{ver}_embedding"
            embed.MODELS[key] = ("hfimage", hf["repo"])
            if hf.get("revision"):
                embed.REVISION[hf["repo"]] = hf["revision"]
            plugins.register_huggingface(name, ver, hf["repo"], hf.get("revision"), key, output=key, base="image_extractor")
            out.append((name, "created", None))
            continue
        rt = registry.runtime_for_hub(hf["repo"], hf.get("revision"))
        key = f"{name}_{ver}_embedding"
        if not rt or not any(f.startswith("embed:") for f in rt.get("fits") or []) or not embed.register(key, rt):
            out.append((name, "failed", f"the model registry has no runnable text-embedding record for {hf['repo']}"
                                        + (f"@{hf['revision']}" if hf.get("revision") else "")))
            continue
        commit = ((rt.get("identity") or {}).get("revision") or rt.get("revision")
                  or (hf.get("revision") if re.fullmatch(r"[0-9a-f]{40}", hf.get("revision") or "") else None))
        plugins.register_huggingface(name, ver, hf["repo"], hf.get("revision"), key, catalog_id=rt.get("id"), commit=commit)
        out.append((name, "created", None))
    return out
BUCKET_RESERVED = ("blobs", "texts")
SEED_FIELD_TYPES = ("string", "text", "integer", "number", "boolean", "array", "object")


def _subst(x: Any, params: dict) -> Any:
    if isinstance(x, str):
        m = re.fullmatch(r"\$\{\{\s*params\.(\w+)\s*\}\}", x)
        if m:
            return params.get(m.group(1), x)
        return re.sub(r"\$\{\{\s*params\.(\w+)\s*\}\}", lambda mm: str(params.get(mm.group(1), mm.group(0))), x)
    if isinstance(x, dict):
        return {k: _subst(v, params) for k, v in x.items()}
    if isinstance(x, list):
        return [_subst(v, params) for v in x]
    return x


def _creation_order(m: dict) -> list[tuple[str, dict]]:
    """The buckets, collections, retrievers, taxonomies and clusters in the order Mixpeek's DependencyResolver creates
    them (shared/manifest/resolver.py): Kahn's algorithm over keys "<type>:<name>", the smallest ready key first. A
    collection follows its source bucket or collection and the taxonomies it applies (unless a taxonomy is itself
    built on it); a retriever follows the collections and taxonomies it names; a taxonomy its retriever and
    collections; a cluster its source collections."""
    items = {f"{k}:{x['name']}": (k, x) for k, sec in (("bucket", "buckets"), ("collection", "collections"),
                                                        ("retriever", "retrievers"), ("taxonomy", "taxonomies"),
                                                        ("cluster", "clusters"))
             for x in m.get(sec) or [] if isinstance(x, dict) and x.get("name")}
    deps: dict[str, set] = {k: set() for k in items}

    def add(key, kind, name):
        if isinstance(name, str) and f"{kind}:{name}" in items:
            deps[key].add(f"{kind}:{name}")

    def walk_refs(v, key):
        names: list = []
        _stage_collection_refs(v, _Names(names))
        for n in names:
            add(key, "collection", n)

    for key, (kind, x) in items.items():
        if kind == "collection":
            src = x.get("source") or {}
            add(key, "bucket", src.get("bucket")) if src.get("type", "bucket") == "bucket" else add(key, "collection", src.get("collection"))
            for j in src.get("join") or []:  # a joined sibling is made first
                add(key, "collection", j.get("collection"))
        elif kind == "retriever":
            for c in x.get("collections") or []:
                add(key, "collection", c)
            walk_refs(x.get("stages") or [], key)
            for st in x.get("stages") or []:
                p = ((st.get("config") or {}).get("parameters") if "parameters" not in st else st.get("parameters")) or {}
                if (st.get("stage_id") or (st.get("config") or {}).get("stage_id")) == "taxonomy_enrich":
                    add(key, "taxonomy", p.get("taxonomy") or p.get("taxonomy_id"))
        elif kind == "taxonomy":
            for k2, ref in _config_refs(x.get("config") or {}):
                add(key, k2, ref)
        elif kind == "cluster":
            for c in x.get("source_collections") or []:
                add(key, "collection", c)

    def reaches(start, target, seen=None):
        seen = seen if seen is not None else set()
        if start == target:
            return True
        seen.add(start)
        return any(reaches(d, target, seen) for d in deps.get(start, ()) if d not in seen)

    for key, (kind, x) in items.items():  # taxonomy_applications, unless the taxonomy is built on this collection
        if kind == "collection":
            for a in x.get("taxonomy_applications") or []:
                t = f"taxonomy:{a.get('taxonomy') or a.get('taxonomy_id')}"
                if t in items and not reaches(t, key):
                    deps[key].add(t)
    out, done = [], set()
    while len(done) < len(items):
        ready = [k for k in items if k not in done and deps[k] <= done]
        if not ready:
            left = ", ".join(sorted(k for k in items if k not in done))
            raise ValueError("manifest resources depend on each other in a cycle: " + left)
        k = min(ready)
        done.add(k)
        out.append(items[k])
    return out


def _config_refs(node) -> list[tuple[str, str]]:
    """resolver._config_refs: every retriever and collection a taxonomy config names, at any depth."""
    found: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for kind in ("retriever", "collection"):
            if isinstance(node.get(kind), str) and not node.get(f"{kind}_id"):
                found.append((kind, node[kind]))
        if isinstance(node.get("parent_collection"), str) and not node.get("parent_collection_id"):
            found.append(("collection", node["parent_collection"]))
        for key, kind, prefix in (("collection_id", "collection", "col_"), ("parent_collection_id", "collection", "col_"),
                                  ("retriever_id", "retriever", "ret_")):
            ref = node.get(key)
            if isinstance(ref, str) and ref and not ref.startswith(prefix):
                found.append((kind, ref))
        for v in node.values():
            found.extend(_config_refs(v))
    elif isinstance(node, list):
        for v in node:
            found.extend(_config_refs(v))
    return found


class _Names:
    """A stand-in namespace for _stage_collection_refs that records the collection names a stage refers to."""

    def __init__(self, sink: list):
        self.sink = sink

    def find(self, kind, ref):
        self.sink.append(ref)
        return None


def apply(svc, text: str, mode: str = "upsert", dry_run: bool = False, params: dict | None = None) -> dict:
    from .service import ApiError

    m = yamlio.load(text) or {}
    p = {x["name"]: x.get("default") for x in m.get("parameters") or []}
    p.update(params or {})
    m = _subst(m, p)
    from .taxonomy_labels import expand_taxonomy_labels

    try:  # inline labels become their bucket, collection, lookup retriever and seed, as Mixpeek's parse does
        m = expand_taxonomy_labels(m)
    except ValueError as e:
        raise ApiError(422, str(e)) from None
    parsed = copy.deepcopy(m)  # what a revision stores: apply fills in and renames parts of m as it goes
    results: list[dict] = []
    warnings: list[str] = []

    def res(kind, name, ns, status, rid=None, error=None):
        results.append({"resource_type": kind, "name": name, "namespace": ns, "resource_id": rid, "status": status,
                        "error": error})

    known = {"version", "metadata", "parameters", "namespaces", "buckets", "collections", "retrievers", "taxonomies",
             "clusters", "triggers", "seed", "edges", "acceptance", "extractors", "storage_connections", "bucket_syncs",
             *SKIPPED_SECTIONS}
    unknown = sorted(set(m) - known)
    if unknown:  # a misspelled section ("seeds") would otherwise do nothing, silently
        raise ApiError(422, f"unknown manifest section(s) {', '.join(unknown)}; the sections are {', '.join(sorted(known))}")
    seed_errors = check_seeds(m)
    if seed_errors:
        raise ApiError(422, "; ".join(seed_errors[:10]))
    for sec in SKIPPED_SECTIONS:
        for item in m.get(sec) or []:
            res(sec.rstrip("s"), item.get("name") or item.get("bucket") or "?", item.get("namespace"), "skipped",
                error=f"minipeek doesn't run {sec}; Mixpeek applies them from the same manifest")
    not_declared: dict = {}  # an extractor minipeek could not declare: a collection that uses it fails naming why
    if not dry_run:
        for x, (name, status, err) in zip(m.get("extractors") or [], declare_extractors(m.get("extractors") or [])):
            res("extractor", name, None, status, error=err)
            if status in ("skipped", "failed"):
                not_declared[(name, x.get("version", "v1"))] = f"{status}: {err}"
    if dry_run:
        default_ns_dry = (m.get("namespaces") or [{}])[0].get("name")
        for kind in ("namespaces", "buckets", "taxonomies", "collections", "retrievers", "clusters", "triggers"):
            for item in m.get(kind) or []:
                ns = svc.store.find_namespace(item.get("namespace") or item.get("name"))
                exists = ns is not None and (kind == "namespaces" or (_trigger_named(ns, item["name"]) if kind == "triggers"
                                                                      else ns.find(kind, item["name"])) is not None)
                res(kind[:-1] if kind != "taxonomies" else "taxonomy", item["name"], item.get("namespace"),
                    "exists" if exists else "would_create")
        gen = {b["name"]: b for b in m.get("buckets") or [] if str(b.get("description") or "").startswith("Generated for taxonomy")}
        for s in m.get("seed") or []:
            if s.get("bucket") in gen:  # a taxonomy's labels, seeded once: exists when its bucket holds them
                ns = svc.store.find_namespace(gen[s["bucket"]].get("namespace") or default_ns_dry)
                bk = ns.find("buckets", s["bucket"]) if ns else None
                if bk and len(ns.rows("buckets", bk["bucket_id"])) >= len(s.get("objects") or []):
                    res("seed", s["bucket"], s.get("namespace"), "exists")
                    continue
            res("seed", s.get("bucket"), s.get("namespace"), "would_create",
                error=f"{len(s.get('objects') or [])} objects, extracted into every collection whose source is {s.get('bucket')}")
        return _summary(results, warnings, dry_run=True, seed_batches=[])

    default_ns = (m.get("namespaces") or [{}])[0].get("name")
    for n in m.get("namespaces") or []:
        ns = svc.store.find_namespace(n["name"])
        if ns is None:
            rec = svc.create_namespace({"namespace_name": n["name"], "description": n.get("description"),
                                        "feature_extractors": n.get("feature_extractors"), "payload_indexes": n.get("payload_indexes")})
            res("namespace", n["name"], n["name"], "created", rec["namespace_id"])
        else:
            if mode == "upsert":
                svc.store.update_namespace(ns, {k: n[k] for k in ("description", "feature_extractors", "payload_indexes") if k in n})
            res("namespace", n["name"], n["name"], "updated" if mode == "upsert" else "exists", ns.id)

    def ns_of(item):
        return svc.ns(item.get("namespace") or default_ns)

    # the manifest's extractors: entries are kept on their namespace, so an export writes them again and a new
    # process registers them again (training spec G17)
    by_ns: dict = {}
    for x in m.get("extractors") or []:
        by_ns.setdefault(x.get("namespace") or default_ns, []).append({k: v for k, v in x.items() if k != "namespace"})
    for nsname, entries in by_ns.items():
        nsx = svc.store.find_namespace(nsname)
        if nsx is not None:
            keep = {(e.get("name"), e.get("version", "v1")): e for e in nsx.record.get("extractors") or []}
            keep.update({(e.get("name"), e.get("version", "v1")): e for e in entries})
            svc.store.update_namespace(nsx, {"extractors": list(keep.values())})
            svc._declared.add(nsx.id)

    def put(kind, item, create_fn, body):
        ns = ns_of(item)
        have = ns.find(kind, item["name"])
        label = {"buckets": "bucket", "collections": "collection", "retrievers": "retriever", "taxonomies": "taxonomy",
                 "clusters": "cluster"}[kind]
        if have is not None:
            if mode == "create":
                res(label, item["name"], ns.name, "failed", error=f"{label} '{item['name']}' already exists")
                return
            if mode == "create_missing":
                res(label, item["name"], ns.name, "exists", have[f"{label}_id"])
                return
            ns.delete(kind, have[f"{label}_id"]) if kind not in ("buckets", "collections") else None
            if kind in ("buckets", "collections"):
                rec = copy.deepcopy(body)
                rec.pop(f"{label}_name", None)
                updated = {**have, **_translate_update(kind, rec, ns, svc)}
                ns.put(kind, updated)
                res(label, item["name"], ns.name, "updated", have[f"{label}_id"])
                return
        try:
            rec = create_fn(ns, body)
            res(label, item["name"], ns.name, "created", rec.get(f"{label}_id"))
            if kind == "collections":  # Mixpeek names the feature URIs a created collection indexes
                uris = [v.get("feature_uri") for v in rec.get("vector_indexes") or [] if v.get("feature_uri")]
                results[-1]["feature_uris"] = uris or None
        except (ApiError, Conflict, ValueError, KeyError) as e:
            err = getattr(e, "message", str(e))
            fe = item.get("feature_extractor") or {} if kind == "collections" else {}
            why = not_declared.get((fe.get("name") or fe.get("feature_extractor_name"), fe.get("version", "v1")))
            res(label, item["name"], ns.name, "failed",
                error=f"{err}. The manifest's extractors entry for it was {why}" if why else err)
        made_for = re.match(r"Generated for taxonomy '(.+)'", str(item.get("description") or ""))
        if made_for:  # a resource a taxonomy's inline labels generated names that taxonomy
            results[-1]["generated_for"] = made_for.group(1)

    def make_bucket(b):
        put("buckets", b, svc.create_bucket, {"bucket_name": b["name"], "description": b.get("description"),
                                              "bucket_schema": b.get("schema") or {"properties": {}},
                                              "unique_key": b.get("unique_key"), "metadata": b.get("metadata")})

    def make_collection(c):
        src = c.get("source") or {}
        if src.get("type") == "none" and not ns_of(c).find("collections", c["name"]):  # Mixpeek's refusal, word for word
            res("collection", c["name"], ns_of(c).name, "failed",
                error=f"collection '{c['name']}': source.type 'none' cannot create a collection. Use type bucket or type "
                      "collection; 'none' only detaches an existing collection on update.")
            return
        source = {"type": "bucket", "bucket_ids": [src["bucket"]]} if src.get("type", "bucket") == "bucket" else \
            {"type": "none"} if src["type"] == "none" else \
            {"type": "collection", "collection_ids": [src["collection"]], **({"join": src["join"]} if src.get("join") else {}),
             **({"gather": src["gather"]} if src.get("gather") is not None else {}),
             **({"source_filters": src["source_filters"]} if src.get("source_filters") else {})}
        # taxonomy_applications attach in the pass below, once every taxonomy exists
        put("collections", c, svc.create_collection, {"collection_name": c["name"], "description": c.get("description"),
                                                      "source": source, "feature_extractor": c.get("feature_extractor"),
                                                      "retriever_transform": c.get("retriever_transform"),
                                                      "taxonomy_applications": [], "metadata": c.get("metadata")})

    def make_retriever(r):
        put("retrievers", r, svc.create_retriever, {"retriever_name": r["name"], "description": r.get("description"),
                                                    "collection_identifiers": r.get("collections") or [],
                                                    "stages": _stage_collection_refs(r.get("stages") or [], ns_of(r)), "input_schema": r.get("input_schema") or {},
                                                    **({"planner": r["planner"]} if r.get("planner") else {})})

    def make_taxonomy(t):
        cfg = copy.deepcopy(t.get("config") or {})
        if cfg.get("retriever") and cfg.get("source_collection"):  # expanded or hand-wired: Cloud stores the config only
            t = {k: v for k, v in t.items() if k not in ("labels", "nodes", "match_on", "match_field")}
        put("taxonomies", t, svc.create_taxonomy, {"taxonomy_name": t["name"], "description": t.get("description"),
                                                   "config": cfg, "match_on": t.get("match_on"),
                                                   "match_field": t.get("match_field"),
                                                   "target_field": t.get("target_field"),
                                                   "labels": t.get("labels") or [{"label": n["name"], "description": n.get("description")}
                                                                                 for n in t.get("nodes") or []]})

    def make_cluster(cl):
        put("clusters", cl, svc.create_cluster, {"cluster_name": cl["name"], "description": cl.get("description"),
                                                 "collection_ids": cl.get("source_collections") or [],
                                                 "feature_uri": cl.get("feature_uri"), "algorithm": cl.get("algorithm"),
                                                 "vector_config": cl.get("vector_config"), "filters": cl.get("filters"),
                                                 "enrich_source_collection": cl.get("enrich_source_collection")})

    make = {"bucket": make_bucket, "collection": make_collection, "retriever": make_retriever,
            "taxonomy": make_taxonomy, "cluster": make_cluster}
    synced = False
    for kind, item in _creation_order(m):
        if kind != "bucket" and not synced:  # every bucket exists: the connections and syncs that fill them
            _apply_connections_and_syncs(svc, m, ns_of, res, mode)
            synced = True
        make[kind](item)
    if not synced:
        _apply_connections_and_syncs(svc, m, ns_of, res, mode)
    for c in m.get("collections") or []:
        if not c.get("taxonomy_applications"):
            continue
        ns = ns_of(c)
        coll = ns.find("collections", c["name"])
        if coll is None:
            continue
        apps = []
        for a in c["taxonomy_applications"]:
            tax = ns.find("taxonomies", a.get("taxonomy") or a.get("taxonomy_id"))
            if tax is None:
                warnings.append(f"collection {c['name']}: taxonomy {a.get('taxonomy')} not found")
                continue
            apps.append({"taxonomy_id": tax["taxonomy_id"], "execution_mode": a.get("execution_mode", "materialize")})
        svc._attachable(ns, coll, apps)  # a taxonomy's vector input names a vector this collection stores
        if apps or coll.get("taxonomy_applications"):
            ns.put("collections", {**coll, "taxonomy_applications": apps})
    for c in m.get("collections") or []:
        _apply_retriever_enrichments(svc, ns_of(c), c, res)
        _apply_retriever_transform(ns_of(c), c, res)
    for t in m.get("triggers") or []:
        _apply_trigger(svc, ns_of(t), t, mode, res)
    seed_batches = []
    # a taxonomy's generated label bucket is seeded first: its labels must be indexed before the documents that the
    # taxonomy classifies are processed against them
    gen = {b["name"] for b in m.get("buckets") or [] if str(b.get("description") or "").startswith("Generated for taxonomy")}
    gen_desc = {b["name"]: b.get("description") for b in m.get("buckets") or []}
    for s in sorted(m.get("seed") or [], key=lambda s: s.get("bucket") not in gen):
        ns = svc.ns(s.get("namespace") or default_ns)
        bk = ns.find("buckets", s["bucket"])
        if bk is not None and s.get("objects") and len(ns.rows("buckets", bk["bucket_id"])) >= len(s["objects"]):
            # a seed an earlier apply ran: Mixpeek answers it exists and starts no second batch. A batch the process
            # died in (it never finished) is picked up where it stopped, so a re-apply completes the run.
            stopped = [x for x in ns.batches.values() if x["bucket_id"] == bk["bucket_id"] and x.get("status") in ("PROCESSING", "DRAFT")
                       and not x.get("completed_at") and x.get("batch_name") == f"seed {s['bucket']}"]
            if stopped:
                bt = svc.submit_batch(ns, s["bucket"], stopped[-1]["batch_id"], resume=True)
                seed_batches.append({"bucket": s["bucket"], "batch_id": bt["batch_id"], "status": bt["status"],
                                     "documents_written": bt.get("documents_written"), "errors": bt.get("errors")})
                res("seed", s["bucket"], None, "resumed", bt["batch_id"])
                continue
            res("seed", s["bucket"], None, "exists")
            continue
        bodies = []
        for o in s.get("objects") or []:
            b = ns.get("buckets", s["bucket"])
            types = svc._schema_types(b)
            blobs = [{"property": k, "type": types.get(k), "data": v if isinstance(v, str) else v.get("path")}
                     for k, v in (o.get("blobs") or {}).items()]
            blobs += [{"property": k, "type": "text", "data": v} for k, v in (o.get("texts") or {}).items()]
            flat = {k: v for k, v in o.items() if k not in BUCKET_RESERVED}
            # a flat property the schema types as a blob is a blob (the 20-ad manifest writes video: <url> flat)
            for k in list(flat):
                if types.get(k) in ("video", "image", "audio", "pdf", "document") and isinstance(flat[k], str):
                    blobs.append({"property": k, "type": types[k], "data": flat.pop(k)})
            bodies.append({"blobs": blobs, **flat})
        ids = [x["object_id"] for x in svc.create_objects(ns, s["bucket"], bodies)] if bodies else []
        if ids:
            bt = svc.create_batch(ns, s["bucket"], {"object_ids": ids, "batch_name": f"seed {s['bucket']}"})
            bt = svc.submit_batch(ns, s["bucket"], bt["batch_id"])
            seed_batches.append({"bucket": s["bucket"], "batch_id": bt["batch_id"], "status": bt["status"],
                                 "documents_written": bt.get("documents_written"), "errors": bt.get("errors")})
            # Mixpeek reports each seed as a resource, its batch the id, a taxonomy's labels naming the taxonomy
            import re as _re

            made_for = _re.match(r"Generated for taxonomy '(.+)'", str(gen_desc.get(s["bucket"]) or ""))
            res("seed", s["bucket"], None, "created", bt["batch_id"])
            results[-1]["generated_for"] = made_for.group(1) if made_for else None
    if m.get("edges"):
        warnings.append(f"{len(m['edges'])} edges are kept on their objects only when written inline; edges: sections are not resolved here yet")
    from . import revisions

    try:
        kept = revisions.record(svc.store.root, parsed) or None
    except OSError as e:  # as on Mixpeek, history never fails an apply
        kept = None
        warnings.append(f"the manifest's revision could not be recorded ({e}); the resources are created")
    out = _summary(results, warnings, dry_run=False, seed_batches=seed_batches, revisions=kept)
    out["_declared_retrievers"] = [r["name"] for r in m.get("retrievers") or [] if isinstance(r, dict)]
    return out



def _apply_connections_and_syncs(svc, m: dict, ns_of, res, mode: str) -> None:
    """storage_connections and bucket_syncs, as Mixpeek applies them: a connection is the organization's, matched by
    name (one that already exists, made by an org admin, is used as it is); a sync is the bucket's, matched by its
    connection and source_path, and created when the bucket has none. A sync runs when triggered here (Mixpeek's
    poller also runs a continuous one on its interval)."""
    from . import connections as cx
    from . import syncs as sy

    by_name = {c.get("name"): c for c in cx.list_(svc.store, {}, limit=10000)["results"]}
    for c in m.get("storage_connections") or []:
        have = by_name.get(c["name"])
        if have is not None:
            res("storage_connection", c["name"], None, "exists", have["connection_id"])
            continue
        try:
            rec = cx.create(svc.store, {"name": c["name"], "provider_type": c["provider"], "provider_config": c.get("config") or {},
                                        **({"description": c["description"]} if c.get("description") else {})})
            by_name[c["name"]] = rec
            res("storage_connection", c["name"], None, "created", rec["connection_id"])
        except Exception as e:  # noqa: BLE001 - reported per resource, as apply does
            res("storage_connection", c["name"], None, "failed", error=str(e)[:300])
    for s in m.get("bucket_syncs") or []:
        decl = next((x for x in m.get("buckets") or [] if x.get("name") == s.get("bucket")), {})  # a sync is its bucket's
        ns = ns_of({"namespace": s.get("namespace") or decl.get("namespace")})
        conn = by_name.get(s.get("connection"))
        if conn is None:
            res("bucket_sync", s["name"], ns.name, "failed",
                error=f"BucketSync '{s['name']}' references unknown connection '{s.get('connection')}'")
            continue
        b = ns.find("buckets", s["bucket"])
        if b is None:
            res("bucket_sync", s["name"], ns.name, "failed", error=f"BucketSync '{s['name']}' references unknown bucket '{s['bucket']}'")
            continue
        have = next((x for x in sy.list_(svc, ns, b["bucket_id"], {}, limit=10000)["results"]
                     if x.get("connection_id") == conn["connection_id"] and x.get("source_path") == s.get("source_path")), None)
        if have is not None:
            res("bucket_sync", s["name"], ns.name, "exists", have["sync_config_id"])
            continue
        body = {k: s[k] for k in ("source_path", "sync_mode", "polling_interval_seconds", "file_filters", "schema_mapping",
                                  "skip_duplicates", "skip_batch_submission", "batch_size", "description", "reconcile")
                if s.get(k) is not None}
        try:
            rec = sy.create(svc, ns, b["bucket_id"], {**body, "connection_id": conn["connection_id"],
                                                      "metadata": {"manifest_name": s["name"]}})
            res("bucket_sync", s["name"], ns.name, "created", rec["sync_config_id"])
        except Exception as e:  # noqa: BLE001
            res("bucket_sync", s["name"], ns.name, "failed", error=str(e)[:300])

def _trigger_named(ns, name: str) -> dict | None:
    from .cluster_triggers import _unified

    _unified(ns)
    return next((t for t in ns.list("triggers") if t.get("status") != "disabled"
                 and (t.get("name") or t["trigger_id"]) == name), None)


def _is_retriever_name_ref(enr) -> bool:
    """As Mixpeek's manifest tells them apart: a retriever id carries the ret_ prefix, anything else is a name."""
    ref = enr.get("retriever_id") if isinstance(enr, dict) else None
    return bool(ref) and not str(ref).startswith("ret_")


def _apply_retriever_transform(ns, spec: dict, res) -> None:
    """The retriever a collection is built by, named in the manifest, as its id once every retriever exists. A name that
    resolves to nothing fails the apply; it is never left to fail at the first batch."""
    coll = ns.find("collections", spec["name"])
    ref = (spec.get("retriever_transform") or {}).get("retriever_id")
    if not ref or coll is None:
        return
    r = ns.find("retrievers", ref)
    if r is None:
        res("collection", spec["name"], ns.name, "failed", coll["collection_id"],
            error=f"collection '{spec['name']}': retriever_transform names retriever '{ref}', which was not found")
        return
    ns.put("collections", {**coll, "retriever_transform": {**spec["retriever_transform"], "retriever_id": r["retriever_id"]}})


def _apply_retriever_enrichments(svc, ns, spec: dict, res) -> None:
    """Mixpeek's _apply_retriever_enrichments (api/manifest/services.py): after the retrievers exist, each
    enrichment's retriever_id that names a retriever is resolved to its id and the whole list is written. A name
    that resolves to nothing fails, never stored as a dangling reference; an unchanged list is not rewritten
    (exists). Only a list with a name in it is reported, as Mixpeek reports it."""
    from .service import ApiError

    enrichments = spec.get("retriever_enrichments")
    coll = ns.find("collections", spec["name"])
    if not enrichments or coll is None:
        return
    named = any(_is_retriever_name_ref(e) for e in enrichments)
    resolved = []
    try:
        for e in enrichments:
            if _is_retriever_name_ref(e):
                r = ns.find("retrievers", e["retriever_id"])
                if r is None:
                    raise ApiError(422, f"retriever '{e['retriever_id']}' not found in created resources")
                e = {**e, "retriever_id": r["retriever_id"]}
            resolved.append(e)
        resolved = svc.validate_retriever_enrichments(ns, resolved, check_retrievers=False)
    except ApiError as err:
        res("retriever_enrichment", spec["name"], ns.name, "failed", coll["collection_id"], error=err.message)
        return
    current = coll.get("retriever_enrichments") or []
    status = "exists" if current == resolved else ("updated" if current else "created")
    if status != "exists":
        ns.put("collections", {**coll, "retriever_enrichments": resolved})
    if named:
        res("retriever_enrichment", spec["name"], ns.name, status, coll["collection_id"])


def _apply_trigger(svc, ns, spec: dict, mode: str, res) -> None:
    """A trigger as Mixpeek applies one (api/manifest/services.py resolve_trigger_action and resolve_trigger_schedule):
    the action's and the schedule's name refs resolved to ids, matched to an existing trigger by name."""
    from . import triggers
    from .cluster_triggers import TriggerError
    from .service import ApiError

    at, ac = spec.get("action_type"), dict(spec.get("action_config") or {})
    try:
        ref = lambda kind, n: svc._get(ns, kind, n)[{"clusters": "cluster_id", "taxonomies": "taxonomy_id",  # noqa: E731
                                                     "collections": "collection_id", "retrievers": "retriever_id"}[kind]]
        if at == "cluster" and "cluster" in ac:
            ac["cluster_id"] = ref("clusters", ac.pop("cluster"))
        elif at == "taxonomy_enrichment" and "taxonomy" in ac:
            ac["taxonomy_id"] = ref("taxonomies", ac.pop("taxonomy"))
            if "collection" in ac:
                ac["collection_id"] = ref("collections", ac.pop("collection"))
        elif at == "retriever_execution" and "retriever" in ac:
            ac["retriever_id"] = ref("retrievers", ac.pop("retriever"))
        elif at == "collection_trigger" and "collection" in ac:
            ac["collection_id"] = ref("collections", ac.pop("collection"))
        if at == "cluster" and ac.get("output_collections") is not None:
            outs = ac.pop("output_collections")
            ac["output_collection_ids"] = [ref("collections", o) for o in ([outs] if isinstance(outs, str) else outs)]
        sc = dict(spec.get("schedule_config") or {})
        if "collection" in sc:
            sc["collection_id"] = ref("collections", sc.pop("collection"))
        if "collections" in sc:
            refs = sc.pop("collections")
            sc["collection_ids"] = [ref("collections", r) for r in (refs if isinstance(refs, list) else [refs])]
        have = _trigger_named(ns, spec["name"])
        if have is not None:
            if mode == "create":
                res("trigger", spec["name"], ns.name, "failed", error=f"trigger '{spec['name']}' already exists")
            elif mode == "create_missing":
                res("trigger", spec["name"], ns.name, "exists", have["trigger_id"])
            else:
                triggers.update(ns, have["trigger_id"], {"schedule_config": sc, "status": spec.get("status"),
                                                         "description": spec.get("description"),
                                                         "metadata": spec.get("metadata")})
                # the action's refs resolved again: a cluster or taxonomy recreated under a new id is the one the
                # manifest names, so the trigger follows it (a stale id exported as itself, 12-11)
                rec = ns.get(triggers.KIND, have["trigger_id"])
                if rec.get("action_config") != ac:
                    rec["action_config"] = ac
                    ns.put(triggers.KIND, rec)
                res("trigger", spec["name"], ns.name, "updated", have["trigger_id"])
            return
        t = triggers.create(svc, ns, {"name": spec["name"], "description": spec.get("description"),
                                      "metadata": spec.get("metadata"), "action_type": at, "action_config": ac,
                                      "trigger_type": spec.get("trigger_type"), "schedule_config": sc,
                                      "status": spec.get("status") or "active"})
        res("trigger", spec["name"], ns.name, "created", t["trigger_id"])
    except (ApiError, TriggerError, KeyError, ValueError) as e:
        res("trigger", spec.get("name") or "?", ns.name, "failed", error=getattr(e, "message", str(e)))


def _export_triggers(ns, P: str) -> list[dict]:
    """Every trigger but a deleted (disabled) one, as Mixpeek's exporter writes it: ids as names (cluster, taxonomy,
    retriever, collection, output_collections; a watched collection as collection/collections), a cron schedule as
    its expression and timezone, any other schedule as its own keys."""
    from .cluster_triggers import _unified

    _unified(ns)

    def nm(kind, rid):
        rec = ns.find(kind, rid)
        return rec[{"clusters": "cluster_name", "taxonomies": "taxonomy_name", "collections": "collection_name",
                    "retrievers": "retriever_name"}[kind]] if rec else rid
    out = []
    for t in ns.list("triggers"):
        if t.get("status") == "disabled":
            continue
        ac, at = dict(t.get("action_config") or {}), t["action_type"]
        for key, kind, as_ in (("cluster_id", "clusters", "cluster"), ("taxonomy_id", "taxonomies", "taxonomy"),
                               ("retriever_id", "retrievers", "retriever"), ("collection_id", "collections", "collection")):
            if key in ac:
                ac[as_] = nm(kind, ac.pop(key))
        if at == "cluster" and isinstance(ac.get("output_collection_ids"), list):
            ac["output_collections"] = [nm("collections", c) for c in ac.pop("output_collection_ids")]
        sc = dict(t.get("schedule_config") or {})
        if sc.get("cron_expression"):
            sc = {"cron_expression": sc["cron_expression"], **({"timezone": sc["timezone"]} if sc.get("timezone") else {})}
        else:
            if sc.get("collection_id"):
                sc["collection"] = nm("collections", sc.pop("collection_id"))
            if sc.get("collection_ids"):
                sc["collections"] = [nm("collections", c) for c in sc.pop("collection_ids")]
            sc = {k: v for k, v in sc.items() if v is not None}
        out.append({"name": t.get("name") or t["trigger_id"], "namespace": P,
                    **({"description": t["description"]} if t.get("description") else {}),
                    **({"metadata": t["metadata"]} if t.get("metadata") else {}),
                    "action_type": at, "action_config": ac, "trigger_type": t["trigger_type"], "schedule_config": sc,
                    "status": t.get("status") or "active"})
    return out


def _translate_update(kind, rec, ns, svc) -> dict:
    out = {k: v for k, v in rec.items() if v is not None}
    if kind == "collections" and "source" in out:
        src = out["source"]
        if src["type"] == "bucket":
            out["source"] = {"type": "bucket", "bucket_ids": [ns.get("buckets", i)["bucket_id"] for i in src["bucket_ids"]]}
        elif src["type"] != "none":
            out["source"] = {"type": "collection", "collection_ids": [ns.get("collections", i)["collection_id"] for i in src["collection_ids"]],
                             **({"source_filters": src["source_filters"]} if src.get("source_filters") else {})}
    return out


def check_seeds(m: dict) -> list[str]:
    """Mixpeek's seed check (shared/manifest/models.py MixpeekManifest): a bucket of rows (every property a plain field
    type, none text or media) takes objects that are fields alone; any other needs blobs or texts, and texts name only
    text properties. Checked before anything is created, as Mixpeek checks the manifest."""
    errors = []
    buckets = {b.get("name"): b for b in m.get("buckets") or []}
    for s in m.get("seed") or []:
        b = buckets.get(s.get("bucket"))
        props = ((b or {}).get("schema") or {}).get("properties") or {}
        if not props:
            continue  # a bucket this manifest does not declare: object create checks it
        types = {k: (v.get("type") if isinstance(v, dict) else v) for k, v in props.items()}
        rows_only = all(t in SEED_FIELD_TYPES and t != "text" for t in types.values())
        for i, o in enumerate(s.get("objects") or []):
            where = f"seed for bucket '{s['bucket']}': objects[{i}]"
            if not o.get("blobs") and not o.get("texts") and not rows_only:
                errors.append(f"{where}: a seed object needs a blob under blobs or inline text under texts; bucket "
                              f"'{s['bucket']}' has media or text properties, so a row of fields alone isn't one")
            for k in o.get("texts") or {}:
                if types.get(k) != "text":
                    errors.append(f"{where}.texts.{k}: inline text needs a text property of bucket '{s['bucket']}'"
                                  + (f"; '{k}' is {types[k]}" if k in types else ""))
    return errors


def _summary(results, warnings, dry_run, seed_batches, revisions=None) -> dict:
    count = lambda s: sum(1 for r in results if r["status"] == s)  # noqa: E731
    return {"success": not any(r["status"] == "failed" for r in results), "resources": results,
            "created_count": count("created"), "updated_count": count("updated"), "failed_count": count("failed"),
            "skipped_count": count("skipped"), "would_create_count": count("would_create"),
            "errors": [r for r in results if r["status"] == "failed"], "warnings": warnings, "dry_run": dry_run,
            "seed_batches": seed_batches, "revisions": revisions}


TEXT_PREFIX = "mixpeek://text_extractor@v1/"
# An object's own record fields, set by minipeek and Cloud, never seed fields: a seed carries the bucket's
# properties only (Cloud refuses any other key: lifecycle round trip, 12-11)
OBJECT_SYSTEM_FIELDS = ("object_id", "bucket_id", "blobs", "edges", "metadata", "created_at", "updated_at", "status",
                        "last_batch_id", "lifecycle_state", "soft_delete", "source_details", "key_prefix",
                        "skip_duplicates", "document_count", "consistency", "error")


def _text_by_short_form(m: dict) -> None:
    """Name text_extractor's index by its short form, mixpeek://text_extractor@v1, unless a text collection pins its
    model. The long form names one platform's text model, so on a platform with another model Mixpeek's validate
    refuses the manifest and apply skips every resource (mixpeek's test_templates_name_text_by_short_form.py)."""
    for c in m.get("collections") or []:
        fe = c.get("feature_extractor") or {}
        p = fe.get("parameters") or {}
        if (fe.get("feature_extractor_name") or fe.get("name")) == "text_extractor" and (p.get("embedding_model") or p.get("model")):
            return

    def walk(v):
        if isinstance(v, str):
            return TEXT_PREFIX[:-1] if v.startswith(TEXT_PREFIX) else v
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    for k in ("taxonomies", "retrievers", "clusters"):
        if m.get(k):
            m[k] = walk(m[k])


def _portable_config(ns, cfg):
    """A taxonomy config's ids as names, at any depth, as Mixpeek's exporter writes them (_portable_taxonomy_config):
    retriever_id -> `retriever: <name>`, collection_id -> `collection: <name>`; an id that resolves to nothing stays."""
    if isinstance(cfg, dict):
        out = {}
        for k, v in cfg.items():
            if k == "retriever_id" and isinstance(v, str) and ns.find("retrievers", v):
                out["retriever"] = ns.find("retrievers", v)["retriever_name"]
            elif k == "collection_id" and isinstance(v, str) and ns.find("collections", v):
                out["collection"] = ns.find("collections", v)["collection_name"]
            else:
                out[k] = _portable_config(ns, v)
        return out
    if isinstance(cfg, list):
        return [_portable_config(ns, x) for x in cfg]
    return cfg


def export(svc, ns, seed: bool = True, manifest_name: str | None = None) -> str:
    """The namespace as a Mixpeek manifest. Blob references that are local files can't travel: they are listed in
    the header comment, and the seed keeps only objects whose blobs are URLs."""
    P = "${{ params.namespace }}"
    from .stages import scope_name

    name = lambda kind, rid: ns.get(kind, rid)[{"buckets": "bucket_name", "collections": "collection_name",  # noqa: E731
                                               "retrievers": "retriever_name", "taxonomies": "taxonomy_name"}[kind]]
    from .signal_store import is_system

    fes = []
    for c in ns.list("collections"):
        # A retriever-built collection uses a local placeholder. Only its retriever travels to Cloud.
        if is_system(c) or c.get("retriever_transform") or (c.get("source") or {}).get("type") == "direct":
            continue
        fe = c.get("feature_extractor") or {}
        key = {"name": fe.get("feature_extractor_name"), "version": fe.get("version", "v1")}
        if key not in fes:
            fes.append(key)
    from . import plugins

    used = {(f["name"], f["version"]) for f in fes}
    kept = list(ns.record.get("extractors") or [])  # what the namespace's manifests declared, as written
    have = {(x.get("name"), x.get("version", "v1")) for x in kept}
    declared = kept + [x for x in plugins.declared() if (x["name"], x["version"]) in used and (x["name"], x["version"]) not in have]
    m: dict[str, Any] = {"version": "1.0", "metadata": {"name": manifest_name or ns.name, "description": ns.record.get("description") or
                                                       f"Exported from minipeek namespace {ns.name}"},
                         "parameters": [{"name": "namespace", "type": "string", "default": ns.name}],
                         **({"extractors": [{**x, "namespace": P} for x in declared]} if declared else {}),
                         "namespaces": [{"name": P, "description": ns.record.get("description") or ns.name,
                                         "feature_extractors": fes, **({"payload_indexes": ns.record["payload_indexes"]}
                                                                       if ns.record.get("payload_indexes") else {})}]}
    m["buckets"] = [{"name": b["bucket_name"], "namespace": P, **({"description": b["description"]} if b.get("description") else {}),
                     "schema": b.get("bucket_schema") or {"properties": {}}, **({"unique_key": b["unique_key"]} if b.get("unique_key") else {})}
                    for b in ns.list("buckets")]
    m["taxonomies"] = []
    for t in ns.list("taxonomies"):
        spec: dict[str, Any] = {"name": t["taxonomy_name"], "namespace": P}
        if t.get("description"):
            spec["description"] = t["description"]
        if t.get("labels"):
            spec.update({"type": "flat", "match_on": t["match_on"], "target_field": t.get("target_field"), "labels": t["labels"]})
            if t.get("match_field"):
                spec["match_field"] = t["match_field"]
        else:
            spec["config"] = _portable_config(ns, t["config"])
        m["taxonomies"].append(spec)
    m["collections"] = []
    for c in ns.list("collections"):
        if is_system(c) or (c.get("source") or {}).get("type") == "direct":
            continue
        src = c["source"]
        source = {"type": "bucket", "bucket": name("buckets", src["bucket_ids"][0])} if src["type"] == "bucket" else \
            {"type": "none"} if src["type"] == "none" else \
            {"type": "collection", "collection": name("collections", src["collection_ids"][0]),
             **({"source_filters": src["source_filters"]} if src.get("source_filters") else {}),
             **({"join": [{"collection": name("collections", j["collection_id"]), **({"fields": j["fields"]} if j.get("fields") else {})}
                          for j in src["join"]]} if src.get("join") else {}),
             **({"gather": src["gather"]} if src.get("gather") else {})}
        spec = {"name": c["collection_name"], "namespace": P, **({"description": c["description"]} if c.get("description") else {}),
                "source": source, "feature_extractor": c.get("feature_extractor")}
        if c.get("retriever_transform"):  # the build step in place of an extractor, its retriever by name
            t = c["retriever_transform"]
            made_by = ns.find("retrievers", t.get("retriever_id") or "")
            spec.pop("feature_extractor")
            spec["retriever_transform"] = {**t, **({"retriever_id": made_by["retriever_name"]} if made_by else {})}
        if c.get("taxonomy_applications"):
            spec["taxonomy_applications"] = [{"taxonomy": name("taxonomies", a["taxonomy_id"]),
                                              "execution_mode": a.get("execution_mode", "materialize")} for a in c["taxonomy_applications"]]
        if c.get("retriever_enrichments"):  # by retriever name, which apply resolves to the id again
            spec["retriever_enrichments"] = [
                {**e, "retriever_id": (ns.find("retrievers", e["retriever_id"]) or {}).get("retriever_name") or e["retriever_id"]}
                for e in c["retriever_enrichments"]]
        m["collections"].append(spec)
    m["retrievers"] = [{"name": r["retriever_name"], "namespace": P, **({"description": r["description"]} if r.get("description") else {}),
                        "collections": [scope_name(ns, cid) for cid in r["collection_ids"]],
                        "input_schema": r.get("input_schema") or {}, "stages": _stage_collection_names(r["stages"], ns),
                        **({"planner": _planner_spec(ns, r["planner"])} if r.get("planner") else {})} for r in ns.list("retrievers")]
    m["clusters"] = [{"name": cl["cluster_name"], "namespace": P, "source_collections": [name("collections", c) for c in cl["collection_ids"]],
                      "feature_uri": cl["vector_config"].get("feature_uri"),
                      "algorithm": {"name": cl["vector_config"].get("clustering_method") or "kmeans",
                                    "parameters": cl["vector_config"].get("kmeans_parameters") or {}},
                      **({"enrich_source_collection": True} if cl.get("enrich_source_collection") else {})}
                     for cl in ns.list("clusters")]
    m["triggers"] = _export_triggers(ns, P)
    _text_by_short_form(m)
    local = []
    if seed:
        m["seed"] = []
        for b in ns.list("buckets"):
            objs = []
            for o in ns.rows("buckets", b["bucket_id"]):
                blobs = {bl["property"]: bl["data"] for bl in o.get("blobs") or [] if bl.get("type") not in ("text", "string", None)}
                texts = {bl["property"]: bl["data"] for bl in o.get("blobs") or [] if bl.get("type") == "text"}
                bad = [v for v in blobs.values() if not str(v).startswith(("http://", "https://", "samples/"))]
                if bad:
                    local.extend(bad)
                    continue
                flat = {k: v for k, v in o.items() if k not in OBJECT_SYSTEM_FIELDS
                        and k not in blobs and k not in texts and not k.startswith("_")}
                # a text property's value goes under texts, as Mixpeek's seed takes it: a bucket with a text property
                # refuses an object of flat fields alone (measured on Cloud, 12-09)
                types = svc._schema_types(b)
                for k in [k for k in flat if types.get(k) == "text" and isinstance(flat[k], str) and flat[k].strip()]:
                    texts[k] = flat.pop(k)
                objs.append({**({"blobs": blobs} if blobs else {}), **({"texts": texts} if texts else {}), **flat})
            # Mixpeek bounds a seed block at max_objects (default 50, at most 500) and refuses a bigger one, so a
            # bucket with more objects goes as several blocks, each declaring its size
            for i in range(0, len(objs), 500):
                part = objs[i:i + 500]
                m["seed"].append({"bucket": b["bucket_name"], **({"max_objects": len(part)} if len(part) > 50 else {}),
                                  "objects": part})
        if not m["seed"]:
            del m["seed"]
    for k in ("taxonomies", "clusters", "triggers"):
        if not m[k]:
            del m[k]
    head = f"# Exported by minipeek from namespace {ns.name}. Apply with POST /v1/manifest/apply (Mixpeek) or minipeek apply.\n"
    if local:
        head += (f"# {len(local)} object(s) with local-file blobs were left out of seed: give them a URL or push them with "
                 "`minipeek push`, which uploads them.\n")
    return head + yaml.safe_dump(m, sort_keys=False, allow_unicode=True, width=120)


def _planner_spec(ns, p: dict) -> dict:
    """A stored planner block as a manifest writes it: candidates' collections by name."""
    from .stages import scope_name

    return {**p, "candidates": [{**c, "collection_identifiers": [scope_name(ns, x) for x in c["collection_identifiers"]]
                                 if c.get("collection_identifiers") else None} for c in p.get("candidates") or []]}
