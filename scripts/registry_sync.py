#!/usr/bin/env python3
"""Fill the hosted model registry (registry/manifest.yaml) from Mixpeek's public discovery API and minipeek's results.

    MIXPEEK_REGISTRY_KEY=... registry_sync.py [--api https://api.mixpeek.com] [--evidence results.json ...]

Each model (GET /v1/discovery/models) and retriever stage (GET /v1/discovery/stages) is one object in the registry
bucket: a "card" of what it is for and what it is bad at (BM25 and e5 search it), the fields explore filters on, and
its record in minipeek's runs: runs, wins, losses and the best gain over round 0, counted from the evidence bucket.
Each --evidence file (a matrix results JSON) adds rows to the evidence bucket: which models and stages a row's winner
used, on which data, with its truth score against naive. Model facts come only from the catalog (the discovery API
serves the catalog's generated models.json); the registry adds evidence and nothing else.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import argparse
import json
import os
import re
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = "model-registry"


def _traffic(h: dict) -> dict:
    """minipeek/traffic.py's rule, inline: this script runs under whichever python3 the scheduler finds, which may not
    have minipeek installed (12-09), so it imports only the standard library."""
    if os.environ.get("MIXPEEK_TRAFFIC", "").strip().lower() == "internal":
        h["X-Mixpeek-Traffic"] = "internal"
    return h


def req(api: str, key: str | None, method: str, path: str, body=None, ns: str | None = None, raw: bytes | None = None,
        ctype: str = "application/json"):
    h = _traffic({"Content-Type": ctype, "User-Agent": "minipeek"})
    if key:
        h["Authorization"] = f"Bearer {key}"
    if ns:
        h["X-Namespace"] = ns
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    r = urllib.request.Request(api + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=300) as f:
            return json.loads(f.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> {e.code}: {e.read().decode()[:400]}") from None


def model_row(m: dict) -> dict:
    t, idn, w = m.get("task") or {}, m.get("identity") or {}, m.get("mixpeek_wiring") or {}
    onnx = any(f.get("format") == "onnx" and f.get("files") for f in m.get("formats") or [])
    enc = (m.get("io") or {}).get("encoding")
    conds = "; ".join(f"{c.get('when')}: {c.get('metric')} {c.get('op')} {c.get('value')} {c.get('unit') or ''} {c.get('note') or ''}".strip()
                      for c in t.get("conditions") or [])
    card = " ".join(x for x in [
        idn.get("display_name") or m["id"], idn.get("family") or "", t.get("category") or "",
        "in: " + ", ".join(t.get("modalities_in") or []), "out: " + ", ".join(t.get("modalities_out") or []),
        "best at: " + (t.get("best_at") or ""), "worst at: " + (t.get("worst_at") or ""), conds,
        "use cases: " + ", ".join(u if isinstance(u, str) else (u.get("id") or u.get("name") or "") for u in m.get("use_cases") or []),
        "feature uris: " + ", ".join(w.get("feature_uris") or [])] if x)
    status = (m.get("run") or {}).get("status") or (m.get("facets") or {}).get("status") or ""
    card = f"{status} " + card  # served, plugin, api or not_runnable: whether Mixpeek can run it today
    return {"key": f"model:{m['id']}", "kind": "model", "subject_id": m["id"], "name": idn.get("display_name") or m["id"],
            "availability": status, "summary": (t.get("best_at") or "").split(". ")[0][:200],
            "category": t.get("category") or "", "modalities_in": ",".join(t.get("modalities_in") or []),
            "modalities_out": ",".join(t.get("modalities_out") or []), "card": card[:6000],
            "local_onnx": bool(onnx and enc), "commercial_use": bool(idn.get("commercial_use")),
            "rank_score": float(m.get("rank_score") or 0.0)}


def stage_row(s: dict) -> dict:
    uses = s.get("common_use_cases") or []
    card = " ".join([s["stage_id"], s.get("category") or "", s.get("description") or "",
                     "use cases: " + ", ".join(u if isinstance(u, str) else json.dumps(u) for u in uses)])
    return {"key": f"stage:{s['stage_id']}", "kind": "stage", "subject_id": s["stage_id"], "name": s["stage_id"],
            "availability": "stage", "summary": (s.get("description") or "")[:200],
            "category": s.get("category") or "", "modalities_in": "", "modalities_out": "", "card": card[:6000],
            "local_onnx": False, "commercial_use": True, "rank_score": 0.0}


# what a matrix row's winner used, by the names explore gives its parts
PARTS = {"e5": "model:multilingual-e5-large-instruct", "minilm": "model:all-minilm-l6-v2", "image": "model:siglip-base-patch16-224",
         "rerank": "stage:rerank", "bm25": "stage:feature_search", "dbsf": "stage:feature_search", "max": "stage:feature_search"}


def evidence_rows(results: dict, source: str) -> list[dict]:
    out = []
    for r in results.get("rows") or []:
        if r.get("status") != "done" or r.get("winner_truth") is None or r.get("naive_truth") is None:
            continue
        w, tree = r.get("winner") or "baseline", r.get("tree") or ""
        used = {PARTS["rerank"], "model:bge-reranker-v2-m3"} if "rerank" in w else set()  # the stage runs that model
        if "bm25" in w:
            used.add(PARTS["bm25"])
        used.add(PARTS["minilm"] if "minilm" in w else PARTS["e5"]) if "text" in tree or "ocr" in tree or "words" in tree else None
        if "siglip" in tree or "video_" in tree:
            used.add(PARTS["image"])
        delta = round(r["winner_truth"] - r["naive_truth"], 4)
        for subj in sorted(used):
            out.append({"key": f"{subj}|{r['id']}|{source}", "subject_id": subj.split(":", 1)[1], "kind": subj.split(":", 1)[0],
                        "data_type": r.get("dataset") or "", "task": r.get("goal") or "", "dataset_id": r.get("dataset") or "",
                        "metric": r.get("metric") or "", "value": r["winner_truth"], "baseline": r["naive_truth"],
                        "won": delta > 1e-9, "delta": delta, "n_queries": r.get("truth_queries") or 0,
                        "source": f"minipeek matrix {source}", "date": source})
    return out


def upsert(api: str, key: str, bucket: str, rows: list[dict], ns: str = NS, prune: bool = False) -> int:
    """Write rows whose content changed, as new objects. An org may block re-extraction (Ethan's personal org does:
    an upsert is stored and its documents are never rebuilt), so a changed row's old object is deleted, with its
    documents, and the row is created again; an unchanged row is left alone."""
    import hashlib

    have = {}
    cursor = None
    while True:
        page = req(api, key, "POST", f"/v1/buckets/{bucket}/objects/list", {"limit": 500, **({"cursor": cursor} if cursor else {})}, ns=ns)
        for o in page.get("results") or []:
            have[o.get("key")] = (o.get("object_id"), o.get("registry_hash"))
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            break
    todo = []
    for r in rows:
        h = r.get("registry_hash") or hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:16]
        old = have.get(r["key"])
        if old and old[1] == h:
            continue
        if old:
            req(api, key, "DELETE", f"/v1/buckets/{bucket}/objects/{old[0]}", ns=ns)
        todo.append({**r, "registry_hash": h, "blobs": []})
    if prune:  # a row the catalog no longer has leaves the registry too
        keep = {r["key"] for r in rows}
        for k, (oid, _) in have.items():
            if k not in keep:
                req(api, key, "DELETE", f"/v1/buckets/{bucket}/objects/{oid}", ns=ns)
    for i in range(0, len(todo), 100):
        req(api, key, "POST", f"/v1/buckets/{bucket}/objects/batch?auto_process=true", {"objects": todo[i:i + 100]}, ns=ns)
    return len(todo)


def fill_missing(api: str, key: str, bucket: str, collection: str, tries: int = 3, ns: str = NS) -> int:
    """Wait for the bucket's batches, then resubmit every object that has no document in the collection: a batch can
    complete with some objects unprocessed (COMPLETED_WITH_ERRORS, "N of M objects have no document"). Returns how
    many are still missing at the end."""
    import time

    missing: list[str] = []
    for _ in range(tries):
        while any(b.get("status") in ("PENDING", "PROCESSING", "QUEUED", "DRAFT_SUBMITTED")
                  for b in req(api, key, "POST", f"/v1/buckets/{bucket}/batches/list", {}, ns=ns).get("results") or []):
            time.sleep(30)
        objs = req(api, key, "POST", f"/v1/buckets/{bucket}/objects/list", {"limit": 1000}, ns=ns).get("results") or []
        docs, cursor = set(), None
        while True:
            page = req(api, key, "POST", f"/v1/collections/{collection}/documents/list",
                       {"limit": 500, **({"cursor": cursor} if cursor else {})}, ns=ns)
            docs |= {d.get("key") for d in page.get("results") or []}
            cursor = (page.get("pagination") or {}).get("next_cursor")
            if not cursor:
                break
        missing = [o["object_id"] for o in objs if o.get("key") not in docs]
        if not missing:
            return 0
        print(f"{len(missing)} objects have no document in {collection}: resubmitting")
        req(api, key, "POST", f"/v1/buckets/{bucket}/batches", {"object_ids": missing, "auto_submit": True}, ns=ns)
    return len(missing)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--evidence", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    key = os.environ.get("MIXPEEK_REGISTRY_KEY")
    models = req(a.api, None, "GET", "/v1/discovery/models?limit=500&view=full")["models"]
    stages = req(a.api, None, "GET", "/v1/discovery/stages")
    ev = []
    for f in a.evidence:
        ev += evidence_rows(json.loads(Path(f).read_text()), re.sub(r"\D", "", Path(f).stem)[-8:] or "local")
    if key:  # what explore runs wrote back (minipeek.registry.record) counts too: the registry learns from every run
        mine = {e["key"] for e in ev}
        for o in req(a.api, key, "POST", "/v1/buckets/evidence/objects/list", {"limit": 1000}, ns=NS).get("results") or []:
            if o.get("key") and o["key"] not in mine and o.get("subject_id") and o.get("delta") is not None:
                ev.append({k: o.get(k) for k in ("key", "subject_id", "kind", "data_type", "task", "dataset_id", "metric",
                                                  "value", "baseline", "won", "delta", "n_queries", "source", "date")})
    rows = {r["key"]: r for r in [model_row(m) for m in models] + [stage_row(s) for s in stages]}
    for r in rows.values():
        mine = [e for e in ev if f"{e['kind']}:{e['subject_id']}" == r["key"]]
        r.update(runs=len(mine), wins=sum(e["won"] for e in mine), losses=sum(not e["won"] for e in mine),
                 best_delta=max([e["delta"] for e in mine], default=0.0),
                 evidence="; ".join(f"{e['dataset_id']} {e['metric']} {e['value']:.3f} vs {e['baseline']:.3f}" for e in mine)[:3000])
        if mine:  # what minipeek measured is searchable too: a goal about product photos finds the model that won on them
            won = sorted({e["dataset_id"] for e in mine if e["won"]})
            r["card"] = (r["card"] + f" Measured by minipeek: won over round 0 on {len(won)} of {len(mine)} runs"
                         + (f" ({', '.join(won)})" if won else "") + ".")[:6000]
    print(f"{len(models)} models, {len(stages)} stages, {len(ev)} evidence rows")
    if a.dry_run:
        print(json.dumps(list(rows.values())[:2], indent=1)[:1500])
        return 0
    if not key:
        print("set MIXPEEK_REGISTRY_KEY to write the registry")
        return 1
    text = (ROOT / "registry" / "manifest.yaml").read_text()
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"manifest.yaml\"\r\n"
            f"Content-Type: application/x-yaml\r\n\r\n").encode() + text.encode() + f"\r\n--{b}--\r\n".encode()
    # upsert: the namespace exists after the first run, and a changed retriever or bucket schema must reach it
    applied = req(a.api, key, "POST", "/v1/manifest/apply?mode=upsert", raw=body, ctype=f"multipart/form-data; boundary={b}")
    print("manifest:", applied.get("success"), applied.get("created_count"), applied.get("errors") or "")
    print("registry objects:", upsert(a.api, key, "registry", list(rows.values())))
    if ev:
        print("evidence objects:", upsert(a.api, key, "evidence", [e for e in ev if e["key"] in {x["key"] for x in ev}]))
    left = fill_missing(a.api, key, "registry", "registry_cards")
    print("registry cards without a document:", left)
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
