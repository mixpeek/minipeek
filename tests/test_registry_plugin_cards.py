"""The 27 public plugin records never reached the listing: the extractors sync read /v1/discovery/extractors without
view=card and set kind, availability and runnable as constants (extractor, extractor, true), the PATCH that updates a
sync never sent its URL, and the listing's only_runnable stage dropped every plugin card (runnable false). Now every
field comes from the item, the PATCH sends source_path, and the stage keeps a card that is runnable or a public plugin."""
import json
import sys
from pathlib import Path

M = Path(__file__).resolve().parents[1] / "registry" / "marketplace"


def test_the_extractors_sync_reads_cards_and_maps_every_field_from_the_item():
    spec = json.loads((M / "native_sync.json").read_text())
    src = next(s for s in spec["sources"] if "extractors" in s["path"])
    assert src["path"].endswith("view=card") and not src.get("constants") and not src.get("regex")
    for f in ("key", "kind", "availability", "runnable", "display_name", "also_called", "visibility"):
        assert src["fields"][f] == f
    assert "provider_config" in src and not src["provider_config"].get("headers")   # keyless: public, approved only


def test_only_runnable_keeps_a_runnable_card_or_a_public_plugin_and_nothing_else():
    stages = json.loads((M / "registry_search.stages.json").read_text())
    st = next(s for s in json.dumps(stages) and _walk(stages) if s.get("stage_name") == "only_runnable")
    cond = st["parameters"]["conditions"]

    def keep(doc, c=cond):
        if "OR" in c:
            return any(keep(doc, x) for x in c["OR"])
        if "AND" in c:
            return all(keep(doc, x) for x in c["AND"])
        return doc.get(c["field"]) == c["value"]

    assert keep({"runnable": True, "kind": "model"})
    assert keep({"runnable": False, "kind": "plugin", "visibility": "public"})
    assert not keep({"runnable": False, "kind": "plugin", "visibility": "private"})
    assert not keep({"runnable": False, "kind": "plugin"})
    assert not keep({"runnable": False, "kind": "model"})


def _walk(x):
    if isinstance(x, dict):
        if "stage_name" in x:
            yield x
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


def test_a_sync_update_sends_its_url(monkeypatch):
    sys.path.insert(0, str(M))
    import native_sync

    sent = []

    def call(api, key, method, path, body=None, ns=None):
        sent.append((method, path, body))
        if path.endswith("/syncs/list"):
            return {"results": [{"description": s["description"], "sync_config_id": f"s{i}"}
                                for i, s in enumerate(native_sync.SPEC["sources"])]}, 0, 0
        if path.endswith("/connections/list"):
            return {"results": [{"name": s["connection_name"], "connection_id": "c"} for s in native_sync.SPEC["sources"]]}, 0, 0
        if path.startswith("/v1/buckets/") and method == "GET":
            return {"bucket_schema": {"properties": {f: {} for f in native_sync.SPEC["schema_added_12_22"]}}}, 0, 0
        if path.startswith("/v1/collections/") and method == "GET":
            return {"feature_extractor": {"field_passthrough": [{"source_path": f} for f in native_sync.SPEC["schema_added_12_22"]]}}, 0, 0
        return {}, 0, 0

    monkeypatch.setattr(native_sync.publish, "call", call)
    native_sync.apply("https://api", "k", "ns", dry=False)
    patches = [b for m, p, b in sent if m == "PATCH" and "/syncs/" in p]
    assert patches and all(b["source_path"].startswith("https://api.mixpeek.com/v1/discovery/") for b in patches)
    assert any(b["source_path"].endswith("/v1/discovery/extractors?view=card") for b in patches)
    assert not [p for m, p, b in sent if m == "PATCH" and "/syncs/" not in p]   # fields already there: nothing added
