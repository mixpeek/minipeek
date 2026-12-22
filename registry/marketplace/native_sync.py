"""Keep the registry's cards current on Mixpeek itself: two http_api bucket syncs on the public discovery API.

    MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py [--namespace mixpeek-operations] [--dry-run]
    MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py --status
    MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py --keyless-check     # plugin cards all public
    MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py --retire-hand-written   # after the first run

Mixpeek's catalog build writes each model's card (server/shared/inference/catalog/cards.py), and discovery serves
the cards flat: GET /v1/discovery/models?view=card and GET /v1/discovery/stages (key, search_text). This script
creates one http_api connection and one sync per listing into the bucket model_registry_cards, mapping each card's
fields onto the bucket's and search_text onto `card`, the field the retriever searches. The syncs poll daily
with reconcile on_update, on_delete and re_extract_on_update, so a card that changes (an image that ships a new
catalog) is rewritten and re-processed, and one that leaves the catalog is deleted. The collection is passthrough
and the retriever is lexical: nothing on this path runs a model (tests/test_registry_no_inference.py).

The spec is native_sync.json; tests read it too. --retire-hand-written deletes the bucket's objects that sync.py
wrote (no sync source), once the syncs have written a card for every key they had.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import publish  # noqa: E402

SPEC = json.loads((HERE / "native_sync.json").read_text())


def mapping(src: dict) -> dict:
    """Each card field from the item's own field (http_api_<name>), and the stage listing's fixed values as constants."""
    m = {t: {"target_type": "field", "source": {"type": "metadata", "key": f"http_api_{s}"}} for t, s in src["fields"].items()}
    m.update({t: {"target_type": "field", "source": {"type": "constant", "value": v}} for t, v in (src.get("constants") or {}).items()})
    m.update({t: {"target_type": "field", "source": {"type": "filename_regex", "pattern": p}} for t, p in (src.get("regex") or {}).items()})
    return {"mappings": m}


def find_connection(api, key, name):
    d, _, _ = publish.call(api, key, "POST", "/v1/organizations/connections/list", {"limit": 100})
    return next((c for c in d.get("results") or d.get("connections") or [] if c.get("name") == name), None)


def syncs(api, key, ns, bucket):
    d, _, _ = publish.call(api, key, "POST", f"/v1/buckets/{bucket}/syncs/list", {"limit": 100}, ns)
    return d.get("results") or []


def ensure_fields(api, key, ns, dry):
    """The fields the syncs map that the bucket's schema or a listing collection's passthrough lacks are added, so a
    mapped value has a place to land and reaches the documents the retriever filters on."""
    bucket = SPEC["bucket"]
    added = SPEC.get("schema_added_12_22") or {}
    b, _, _ = publish.call(api, key, "GET", f"/v1/buckets/{bucket}", ns=ns)
    schema = b.get("bucket_schema") or {"properties": {}}
    lost = {f: t for f, t in added.items() if f not in (schema.get("properties") or {})}
    if lost:
        print("add to the bucket's schema:", ", ".join(lost))
        if not dry:
            publish.call(api, key, "PATCH", f"/v1/buckets/{bucket}",
                         {"bucket_schema": {**schema, "properties": {**schema.get("properties", {}), **lost}}}, ns)
    for name in SPEC.get("passthrough_collections") or []:
        c, _, _ = publish.call(api, key, "GET", f"/v1/collections/{name}", ns=ns)
        fe = c.get("feature_extractor") or {}
        have = {p.get("source_path") for p in fe.get("field_passthrough") or []}
        want = [f for f in added if f not in have]
        if want:
            print(f"add to {name}'s passthrough:", ", ".join(want))
            if not dry:
                fe = {**fe, "field_passthrough": [*(fe.get("field_passthrough") or []), *({"source_path": f} for f in want)]}
                publish.call(api, key, "PATCH", f"/v1/collections/{name}", {"feature_extractor": fe}, ns)


def keyless_check(api, key, ns) -> list[str]:
    """Every plugin card in the bucket is one the keyless view serves (public, approved). Returns the keys that are not."""
    served, _, _ = publish.call(api, None, "GET", "/v1/discovery/extractors?view=card")
    public = {i["key"] for i in served if i.get("kind") == "plugin"}
    cards = [o for o in objects(api, key, ns, SPEC["bucket"]) if str(o.get("key") or "").startswith("plugin:")]
    extra = sorted({str(o.get("key")) for o in cards} - public)
    print(f"{len(cards)} plugin cards in the bucket, {len(public)} served keyless; not served keyless: {extra or 'none'}")
    return extra


def apply(api, key, ns, dry):
    bucket = SPEC["bucket"]
    ensure_fields(api, key, ns, dry)
    have = {s.get("description"): s for s in syncs(api, key, ns, bucket)}
    for src in SPEC["sources"]:
        conn = find_connection(api, key, src["connection_name"])
        if conn is None:
            body = {"name": src["connection_name"], "provider_type": "http_api",
                    "provider_config": {"provider_type": "http_api", **src["provider_config"]}}
            print("create connection", src["connection_name"])
            if not dry:
                conn, _, _ = publish.call(api, key, "POST", "/v1/organizations/connections", body)
        body = {"connection_id": (conn or {}).get("connection_id", "<new>"), "source_path": SPEC["api"] + src["path"],
                "sync_mode": "continuous", "polling_interval_seconds": SPEC["polling_interval_seconds"],
                "schema_mapping": mapping(src), "reconcile": SPEC["reconcile"], "description": src["description"]}
        old = have.get(src["description"])
        if old:
            print("update sync", old.get("sync_config_id"), src["description"])
            if not dry:
                publish.call(api, key, "PATCH", f"/v1/buckets/{bucket}/syncs/{old['sync_config_id']}",
                             {k: body[k] for k in ("source_path", "schema_mapping", "reconcile", "polling_interval_seconds")}, ns)
        else:
            print("create sync", src["description"])
            if not dry:
                publish.call(api, key, "POST", f"/v1/buckets/{bucket}/syncs", body, ns)


def objects(api, key, ns, bucket):
    out, cursor = [], None
    while True:
        d, _, _ = publish.call(api, key, "POST", f"/v1/buckets/{bucket}/objects/list",
                               {"limit": 500, **({"cursor": cursor} if cursor else {})}, ns)
        out += d.get("results") or []
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return out


def synced(o: dict) -> bool:
    """Written by a bucket sync: the object list marks it source storage_sync, with the sync's connection."""
    return o.get("source") == "storage_sync" or bool(o.get("connection_id"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="mixpeek-operations")
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--retire-hand-written", action="store_true")
    ap.add_argument("--keyless-check", action="store_true", help="every plugin card is one the keyless view serves")
    a = ap.parse_args(argv)
    key = os.environ["MIXPEEK_API_KEY"]
    publish.LOOP = os.environ.setdefault("MIXPEEK_LOOP", "minipeek-registry-native-sync")
    try:
        served, _, _ = publish.call(a.api, key, "GET", "/v1/discovery/models?view=card&limit=1")
    except RuntimeError as e:  # 422 until the catalog change is deployed
        served = {"error": str(e)[:120]}
    if served.get("view") != "card":
        print("discovery does not serve view=card yet (the catalog change is not deployed); nothing done")
        return 2
    if a.keyless_check:
        return 1 if keyless_check(a.api, key, a.namespace) else 0
    if a.status or a.retire_hand_written:
        objs = objects(a.api, key, a.namespace, SPEC["bucket"])
        by = {"synced": [o for o in objs if synced(o)], "hand": [o for o in objs if not synced(o)]}
        print({k: len(v) for k, v in by.items()}, [(s.get("description"), s.get("status")) for s in syncs(a.api, key, a.namespace, SPEC["bucket"])])
        if a.retire_hand_written:
            keys = {o.get("key") for o in by["synced"]}
            left = [o for o in by["hand"] if o.get("key") not in keys]
            if left:
                print(f"not retiring: {len(left)} hand-written cards have no synced twin yet, e.g. {left[0].get('key')}")
                return 1
            for o in by["hand"]:
                publish.call(a.api, key, "DELETE", f"/v1/buckets/{SPEC['bucket']}/objects/{o['object_id']}", ns=a.namespace)
            print(f"retired {len(by['hand'])} hand-written cards")
        return 0
    apply(a.api, key, a.namespace, a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
