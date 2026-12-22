"""Discover extractors, models and stages and record evidence from explore.

find() searches it: by default the free marketplace listing https://mixpeek.com/marketplace/mixpeek-models (Mixpeek's
operations namespace; BM25 over each model's and stage's card with no model anywhere, so it needs no key and costs no
inference; registry/marketplace/ says how it was climbed and confirmed). Results come ordered by what minipeek has
measured: wins over round 0 first, then the listing's own order. record() writes one explore result back as evidence,
which needs MIXPEEK_REGISTRY_KEY: writing stays key-only, the listing only searches.

explore consults the registry by default (12-08: it picks the models it tries per tier from what the listing returns),
with no key. MINIPEEK_REGISTRY=off turns that off for offline or private use: a lookup sends the goal's words to
Mixpeek. `minipeek registry find "..."` asks it directly. Each model's full catalog record (files, encoding, wiring,
measured local cost) comes from the public discovery API, GET /v1/discovery/models, cached a day under
<MINIPEEK_HOME>/registry; MINIPEEK_REGISTRY_CATALOG names a models.json to read instead. MIXPEEK_REGISTRY_LISTING names another
listing; MIXPEEK_REGISTRY_API another API. Offline, or on any error, find() answers from the local catalog
(contract/models.json) with no ranking."""
from __future__ import annotations

from . import defaults

import json
import os
import re
import urllib.request

from .traffic import mixpeek_headers
from datetime import date

API = os.environ.get("MIXPEEK_REGISTRY_API", "https://api.mixpeek.com")
NS = os.environ.get("MIXPEEK_REGISTRY_NAMESPACE", "model-registry")  # where record() writes evidence
LISTING = os.environ.get("MIXPEEK_REGISTRY_LISTING", "mixpeek-models")
FIELDS = ("key", "kind", "subject_id", "name", "availability", "category", "summary", "license", "size_mb", "cpu_ok",
          "commercial_use", "wins", "losses", "runs", "source", "runtime", "use", "local", "task", "variants",
          "function", "function_reads", "function_writes", "function_pieces", "modalities_in", "modalities_out", "runnable", "url", "detail")


def _key() -> str | None:
    return os.environ.get("MIXPEEK_REGISTRY_KEY")


def enabled() -> bool:
    """Whether explore consults the registry (on unless MINIPEEK_REGISTRY=off: a lookup sends the goal's words)."""
    return os.environ.get("MINIPEEK_REGISTRY", "on").lower() not in ("0", "off", "false", "no")


def _cache_dir():
    from pathlib import Path

    return Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "registry"


def catalog() -> list[dict]:
    """Every model's full catalog record: MINIPEEK_REGISTRY_CATALOG, else the discovery API (no key, cached a day),
    else the last cached copy. [] when none can be read."""
    import time

    _UNREAD.pop("catalog", None)
    path = os.environ.get("MINIPEEK_REGISTRY_CATALOG")
    if path:
        return json.load(open(path, encoding="utf-8")).get("models") or []
    d = _cache_dir()
    f = d / "models.json"
    if f.exists() and time.time() - f.stat().st_mtime < 86400:
        return json.loads(f.read_text()).get("models") or []
    try:
        r = urllib.request.Request(f"{API}/v1/discovery/models?limit=500&view=full", headers=mixpeek_headers())
        with urllib.request.urlopen(r, timeout=60) as fh:
            body = fh.read()
        d.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body)
        return json.loads(body).get("models") or []
    except Exception as e:
        if not f.exists():  # no copy at all: say so, so "no such record" is never the answer to "couldn't look"
            _UNREAD["catalog"] = f"{API} answered {type(e).__name__}: {e}; no cached copy at {f}"
        return json.loads(f.read_text()).get("models") or [] if f.exists() else []


_UNREAD: dict = {}


def unreadable() -> str | None:
    """Why the last catalog() read found no registry at all (no file, no cache, the discovery API failed), else None."""
    return _UNREAD.get("catalog")


def _catalog_file() -> dict:
    path = os.environ.get("MINIPEEK_REGISTRY_CATALOG")
    if not path:
        f = _cache_dir() / "models.json"
        path = str(f) if f.exists() else None
    try:
        return json.load(open(path, encoding="utf-8")) if path else {}
    except (OSError, ValueError):
        return {}


def plugins() -> list[dict]:
    """Every plugin record minipeek can read, in one shape (name, version, reads, writes, pieces, parameters, models,
    writes_schema when it names a schema parameter whose properties are fields it writes, and `record` when its code
    is a model record's): the catalog's own `plugins` list, and each model record that
    carries code, as the plugin it is. A plugin with code runs from its record; one with a model and a vector output
    embeds with that model; one with neither stores the fields it is given."""
    out = {}
    for r in catalog():
        f = r.get("function")
        if not f:
            continue
        c = f.get("contract") or {}
        name = f.get("name") or str(r["id"]).replace("-", "_").replace(".", "_")
        out[(name, f.get("version") or "v1")] = {
            "name": name, "version": f.get("version") or "v1", "record": r["id"], "code": True, "reads": list(c.get("reads") or []),
            "writes": dict(c.get("writes") or {}), "pieces": bool(c.get("pieces")), "parameters": dict(f.get("params") or {}),
            "description": (r.get("task") or {}).get("best_at"), "evidence": (r.get("evidence") or {}).get("items") or [],
            **({"writes_schema": c["writes_schema"]} if c.get("writes_schema") else {})}
    for p in _catalog_file().get("plugins") or []:
        reads = p.get("reads") or {}
        at = (p["name"], p.get("version") or "v1")
        # the same plugin, listed on its own and as a model record's function: it keeps the record its code is read from
        code = {k: out[at][k] for k in ("record", "writes_schema") if k in out.get(at, {})}
        out[at] = {
            **code, **p, "version": p.get("version") or "v1", "reads": list(reads.values()) if isinstance(reads, dict) else list(reads),
            "writes": dict(p.get("writes") or {}), "pieces": bool(p.get("pieces")), "parameters": dict(p.get("parameters") or {}),
            "models": list(p.get("models") or []), "code": bool(p.get("code") or p.get("record"))}
    return list(out.values())


def plugin(name: str, version: str = "v1") -> dict | None:
    return next((p for p in plugins() if p["name"] == name and p["version"] == version), None)


def model_of(plug: dict) -> dict | None:
    """The model record a plugin names (catalog://<id>), if it names one."""
    ids = [str(m).removeprefix("catalog://") for m in plug.get("models") or [] if str(m).startswith("catalog://")]
    return next((r for r in catalog() if r.get("id") in ids), None) if ids else None


def vector_name(model: dict) -> str:
    """The name a model's vectors are stored and addressed under: the last part of the address Mixpeek already gives
    them, else the model's id."""
    uris = (model.get("mixpeek_wiring") or {}).get("feature_uris") or []
    return uris[0].rsplit("/", 1)[-1] if uris else str(model["id"]).replace("-", "_").replace(".", "_")


def runtime(record: dict) -> dict:
    """What explore needs to run and push a model, from its catalog record: the card's local runtime (the same code
    Mixpeek's catalog build runs, minipeek/_cards.py), with its id and category."""
    from . import _cards

    rt = record.get("card") or {}
    if "fits" not in rt:  # discovery not yet serving cards: derive them the same way
        rt = _cards.local_runtime(record)
    return {**rt, "id": record["id"], "category": (record.get("task") or {}).get("category"),
            "size_mb": (record.get("facets") or {}).get("size_on_disk_mb"),
            "license": (record.get("identity") or {}).get("license")}


def runtime_for(model_id: str) -> dict | None:
    rec = next((m for m in catalog() if m.get("id") == model_id), None)
    return runtime(rec) if rec else None


HARVESTED: dict[str, dict] = {}  # repo -> the runtime a harvested card gave (runtime_from_card)


def runtime_for_hub(repo: str, revision: str | None = None) -> dict | None:
    got = _harvested(repo)
    if got and (not revision or not got.get("hub_revision") or got.get("hub_revision") == revision):
        return {**got, "revision": got.get("hub_revision")}
    recs = [m for m in catalog() if (m.get("identity") or {}).get("hub_id") == repo]
    rec = next((m for m in recs if not revision or (m.get("identity") or {}).get("revision") == revision), None)
    if not rec:
        return None
    rt = runtime(rec)
    if rt is not None:  # the Hub commit the catalog pins: Mixpeek names the imported model's index after it
        rt = {**rt, "revision": (rec.get("identity") or {}).get("revision")}
    return rt


def runtime_from_card(x: dict) -> dict | None:
    """A harvested Hugging Face card (source huggingface, registry/marketplace/harvest.manifest.yaml) as a runtime:
    its ONNX export, tokenizer, pooling and prefixes run here (embed.register), and Mixpeek imports the same repo at
    the same commit from a manifest extractor declared with source.huggingface. None when the card lacks any of them."""
    rt = x.get("runtime") or {}
    repo = rt.get("hf_repo")
    if x.get("source") != "huggingface" or not repo or not rt.get("onnx_files") or not rt.get("tokenizer") \
            or rt.get("pooling") not in ("cls", "mean") or not rt.get("fits"):
        return None
    slug = "_".join(p for p in "".join(c if c.isalnum() else "_" for c in repo.lower()).split("_") if p)[:48]
    ex = f"hf_{slug}"
    commit = rt.get("commit")
    out = {"id": x.get("subject_id") or f"hf:{repo}", "fits": [rt["fits"]], "local_onnx": True,
            "onnx_ref": f"hf://{repo}" + (f"@{commit}" if commit else ""), "onnx_files": list(rt["onnx_files"]),
            "tokenizer": rt["tokenizer"], "pooling": rt["pooling"], "max_tokens": rt.get("max_tokens") or 512,
            "query_prefix": rt.get("query_prefix") or "", "document_prefix": rt.get("document_prefix") or "",
            "extractor": f"{ex}@v1", "feature_uris": [f"mixpeek://{ex}@v1/embedding"], "extractor_declared": True,
            "hub_id": repo, "hub_revision": commit, "category": x.get("category"), "size_mb": x.get("size_mb"),
            "license": x.get("license")}
    HARVESTED[repo] = out  # a manifest declaring this repo with source.huggingface resolves to it (runtime_for_hub)
    _keep_harvested(repo, out)
    return out


def _harvested_file():
    return _cache_dir() / "harvested.json"


def _keep_harvested(repo: str, rt: dict) -> None:
    """Keep a harvested card's runtime beside the cached catalog: a namespace explore built with it is re-declared by a
    later process (Service.ns), which has only what is on disk."""
    f = _harvested_file()
    try:
        kept = json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        kept = {}
    if kept.get(repo) == rt:
        return
    kept[repo] = rt
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(kept, indent=1, sort_keys=True))
    os.replace(tmp, f)


def _harvested(repo: str) -> dict | None:
    if repo in HARVESTED:
        return HARVESTED[repo]
    f = _harvested_file()
    try:
        got = (json.loads(f.read_text()) if f.exists() else {}).get(repo)
    except ValueError:
        return None
    if got:
        HARVESTED[repo] = got
    return got


def candidates(items: list[dict], need: str) -> list[dict]:
    """The registry's models, in the order it returned them, that can serve `need` (a fit like "embed:text") here and
    on Mixpeek: an ONNX export with its tokenizer and encoding (so minipeek runs the vectors Mixpeek makes), and a
    feature URI with the extractor parameter or manifest declaration that selects it there."""
    out = []
    for x in items:
        if x.get("kind") != "model":
            continue
        rt = runtime_from_card(x) if x.get("source") == "huggingface" else runtime_for(x["subject_id"])
        if not rt or need not in (rt.get("fits") or []) or not rt.get("local_onnx") or not rt.get("feature_uris"):
            continue
        if not (rt.get("extractor_value") or rt.get("extractor_declared")):
            continue
        out.append({**rt, "rank": x.get("rank"), "wins": x.get("wins") or 0, "losses": x.get("losses") or 0})
    return out


def _post(path: str, body: dict) -> dict:
    r = urllib.request.Request(API + path, data=json.dumps(body).encode(), method="POST",
                               headers=mixpeek_headers({"Authorization": f"Bearer {_key()}", "X-Namespace": NS,
                                                        "Content-Type": "application/json"}))
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read() or b"{}")


# the listing answers in a few seconds; past this explore goes on with the local catalog (find's fallback)
LISTING_TIMEOUT_S = float(os.environ.get("MINIPEEK_REGISTRY_TIMEOUT_S", "10"))

def _local() -> list[dict]:
    path = os.path.join(os.path.dirname(__file__), "contract", "models.json")
    try:
        rows = json.load(open(path, encoding="utf-8")).get("models") or []
    except (OSError, ValueError):
        return []
    return [{"kind": "model", "subject_id": m["id"], "local_onnx": True, "wins": 0, "losses": 0, "runs": 0,
             "outputs": m.get("outputs") or [], "inference_names": m.get("inference_names") or []} for m in rows]


def _listing(query: str, kind: str | None = None, max_size_mb: float | None = None,
             commercial_only: bool = False) -> list[dict]:
    """The marketplace listing, called with no key (free; 10 calls a minute per address)."""
    inputs: dict = {"query": query}
    if kind:
        inputs["kind"] = kind
    if max_size_mb is not None:
        inputs["max_size_mb"] = max_size_mb
    if commercial_only:
        inputs["commercial_only"] = True
    r = urllib.request.Request(f"{API}/v1/marketplace/catalog/{LISTING}/execute", method="POST",
                               data=json.dumps({"inputs": inputs}).encode(),
                               headers=mixpeek_headers({"Content-Type": "application/json"}))
    with urllib.request.urlopen(r, timeout=LISTING_TIMEOUT_S) as f:
        body = json.loads(f.read() or b"{}")
    return body.get("documents") or body.get("results") or []


def _extractor_cards() -> list[dict]:
    """The discovery view contains built-ins and public plugins. Its lookup sends no query or credentials."""
    req = urllib.request.Request(f"{API}/v1/discovery/extractors?view=card", headers=mixpeek_headers())
    with urllib.request.urlopen(req, timeout=LISTING_TIMEOUT_S) as stream:
        return json.load(stream)


def _find_extractors(query, modality, local_only, max_size_mb, commercial_only):
    def words(text):
        return set(re.findall(r"[a-z0-9]+", text.casefold()))

    source = "registry"
    if os.environ.get("MINIPEEK_REGISTRY_CATALOG"):
        source = "local"
        cards = [{"subject_id": p["name"] + "@" + p["version"], "name": p["name"],
                  "summary": p.get("description"), "function_reads": p["reads"], "function_writes": p["writes"],
                  "modalities_in": [t for v in p["reads"] for t in str(v).split("|")],
                  "commercial_use": p.get("commercial_use"), "size_mb": p.get("size_mb"), "local": p.get("local")}
                 for p in plugins()]
    else:
        cards = _extractor_cards()
    query = query.strip()
    terms = words(query)
    ranked = []
    for card in cards:
        if modality and modality not in (card.get("modalities_in") or []):
            continue
        if local_only and card.get("local") != "yes" or commercial_only and not card.get("commercial_use"):
            continue
        if max_size_mb is not None and (card.get("size_mb") is None or card["size_mb"] > max_size_mb):
            continue
        ident = card["subject_id"]
        # A pinned name must resolve exactly, even when the requested version is unavailable.
        if "@" in query and query.casefold() != ident.casefold():
            continue
        names = words(ident)
        searchable = " ".join(str(card.get(k) or "") for k in ("task", "summary", "function_reads", "function_writes",
                                                                 "task_text", "modalities_in", "modalities_out"))
        matches = len(terms & (names | words(searchable)))
        if terms and not matches:
            continue
        item = {k: card.get(k) for k in FIELDS}
        item.update(kind="extractor", key=card.get("key") or "extractor:" + ident)
        ranked.append(((-int(query.casefold() == ident.casefold()), -matches, -len(terms & names), ident), item))
    ranked.sort(key=lambda pair: pair[0])
    return {"source": source, "items": [dict(item, rank=i) for i, (_, item) in enumerate(ranked)]}


def find(query: str, kind: str | None = None, modality: str | None = None, local_only: bool = False,
         max_size_mb: float | None = None, commercial_only: bool = False) -> dict:
    """{"source": "registry"|"local", "items": [{key, kind, subject_id, name, summary, wins, losses, ...}], "error"?}"""
    try:
        if kind == "extractor":
            return _find_extractors(query, modality, local_only, max_size_mb, commercial_only)
        docs = _listing(query, kind, max_size_mb, commercial_only)
        items = [{k: d.get(k) for k in FIELDS} | {"rank": i} for i, d in enumerate(docs)]
        for x in items:
            for f in ("wins", "losses", "runs"):
                try:
                    x[f] = int(float(x.get(f) or 0))
                except (TypeError, ValueError):
                    x[f] = 0
        items = [x for x in items if (not local_only or x.get("cpu_ok"))]
        items.sort(key=lambda x: (-(x.get("wins") or 0) + (x.get("losses") or 0), x["rank"]))
        return {"source": "registry", "listing": LISTING, "items": items}
    except Exception as ex:  # the registry is help, not a dependency: explore runs without it
        return {"source": "local", "items": [x for x in _local() if not kind or x["kind"] == kind],
                "error": f"{type(ex).__name__}: {str(ex)[:200]}"}


# The registry subject behind each thing a built-in extractor runs, and the word explore's names carry for it: data
# (contract/local.json, registry_subjects and registry_marks), so a lookup names what the registry names.
SUBJECT = defaults.get("registry_subjects")
MARK = defaults.get("registry_marks")


def used_by(winner: str, tree: str) -> list[str]:
    """The registry subjects ("model:<id>", "stage:<id>") a decomposition used, from explore's names for its parts."""
    out = set()
    if "rerank" in winner:
        out |= {"stage:rerank", SUBJECT["rerank"]}  # the stage runs that model
    out.add("stage:feature_search")  # every decomposition searches
    if any(x in tree for x in ("text", "ocr", "words", "said", "audio")):
        out.add(SUBJECT["text_small"] if MARK["text_small"] in winner else SUBJECT["text"])
    if any(x in tree for x in (MARK["image"], "video_")):
        out.add(SUBJECT["image"])
    return sorted(out)


def lookup_query(goal: str, kinds, kind: str = "model") -> str:
    """The words explore sends to the registry for a run. For models it asks for what it needs, an embedding model to
    search its kinds of data, with the goal beside it: the goal alone ("find the page that answers a question") reads
    like a stage's or an LLM's job, and matched those on 6 of the 11 lookups matrix runs made (use_evals.py). For
    stages it sends the goal and the kinds."""
    if kind == "model":
        return f"embedding model to search {', '.join(sorted(kinds))}: {goal}"
    return f"{goal} ({', '.join(sorted(kinds))})"


def picked(tree: list[dict] | None, winner: str = "") -> list[str]:
    """The registry subjects a winning decomposition ran, read from its tree (explore's rec["tree"]): the model behind
    each tier's extractor, and the stages its retriever used. Video tiers name Mixpeek's model alongside the one
    minipeek runs in its place (a local image model for the hosted multimodal one), since either is a right answer to look up."""
    out = {"stage:feature_search"}
    if "rerank" in (winner or ""):
        out |= {"stage:rerank", SUBJECT["rerank"]}

    def walk(n):
        for c in n.get("children") or []:
            ex, p = c.get("extractor") or "", c.get("parameters") or {}
            from . import embed, plugins

            plug = plugins.resolve(ex, c.get("version") or "v1") if ex else None
            if plug and plug.get("kind") == "huggingface" and plug.get("catalog_id"):
                out.add(f"model:{plug['catalog_id']}")  # a model the registry offered, declared from the Hub
            elif ex == "text_extractor" and embed.CATALOG_IDS.get(p.get("embedding_model") or "") not in (
                    None, SUBJECT["text"].split(":", 1)[1], SUBJECT["text_small"].split(":", 1)[1]):
                out.add(f"model:{embed.CATALOG_IDS[p['embedding_model']]}")
            elif ex == "text_extractor":
                mini = MARK["text_small"] in json.dumps(p) or MARK["text_small"] in (winner or "")
                out.add(SUBJECT["text_small"] if mini else SUBJECT["text"])
            elif ex == "image_extractor":
                out.add(SUBJECT["image"])
            elif ex == "multimodal_extractor":
                if p.get("run_multimodal_embedding", True):
                    out.update({SUBJECT["multimodal_hosted"], SUBJECT["image"]})
                if p.get("run_transcription"):
                    out.add(SUBJECT["speech"])
                if p.get("run_transcription_embedding") or p.get("run_ocr"):
                    out.add(SUBJECT["text"])
            walk(c)
    for root in tree or []:
        walk(root)
    return sorted(out)


def record(rec: dict, data_type: str) -> int:
    """Write one explore result (its held-out check) back as evidence rows, one per model and stage its winner used."""
    if not _key():
        return 0
    h = rec.get("heldout") or {}
    metric = (rec.get("criteria") or {}).get("metric") or "f2"
    if h.get("winner") is None or h.get("baseline") is None:
        return 0
    delta = round(h["winner"] - h["baseline"], 4)
    rows = []
    for subj in used_by(rec.get("winner") or "baseline", rec.get("tree_text") or ""):
        kind, sid = subj.split(":", 1)
        rows.append({"key": f"{subj}|{rec['id']}", "subject_id": sid, "kind": kind, "data_type": data_type,
                     "task": (rec.get("goal") or "")[:300], "dataset_id": rec.get("name") or "", "metric": metric,
                     "value": h["winner"], "baseline": h["baseline"], "won": delta > 1e-9, "delta": delta,
                     "n_queries": h.get("queries") or 0, "source": "minipeek explore", "date": date.today().isoformat(),
                     "blobs": []})
    try:
        _post("/v1/buckets/evidence/objects/batch?auto_process=true", {"objects": rows})
    except Exception:
        return 0
    return len(rows)
