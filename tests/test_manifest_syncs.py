"""storage_connections and bucket_syncs in a manifest, as Mixpeek applies them: a connection is matched by name (one an
org admin already made is used as it is), a sync by its connection and source_path, and a re-apply duplicates
neither."""
from minipeek import connections as cx
from minipeek import manifest as M
from minipeek import syncs as sy
from minipeek.service import Service
from minipeek.store import Store

MANIFEST = """
version: "1.0"
namespaces: [{name: ms}]
storage_connections:
  - {name: api-src, provider: http_api, config: {provider_type: http_api, items_path: items, item_id_field: id}}
buckets:
  - name: items
    namespace: ms
    schema: {properties: {content: {type: text}, item_id: {type: string}}}
bucket_syncs:
  - name: pull-items
    bucket: items
    connection: api-src
    source_path: https://example.invalid/api/items
    sync_mode: continuous
    polling_interval_seconds: 86400
    schema_mapping:
      mappings:
        content: {target_type: blob, source: {type: file}}
        item_id: {target_type: field, source: {type: filename_regex, pattern: '^(.+)\\\\.json$'}}
"""


def test_connections_and_syncs_apply_once(tmp_path):
    svc = Service(Store(tmp_path))
    out = M.apply(svc, MANIFEST)
    got = {(r["resource_type"], r["status"]) for r in out["resources"] if r["resource_type"] in ("storage_connection", "bucket_sync")}
    assert got == {("storage_connection", "created"), ("bucket_sync", "created")}, out["resources"]
    again = M.apply(svc, MANIFEST)
    assert {(r["resource_type"], r["status"]) for r in again["resources"]
            if r["resource_type"] in ("storage_connection", "bucket_sync")} == {("storage_connection", "exists"), ("bucket_sync", "exists")}
    ns = svc.ns("ms")
    b = ns.find("buckets", "items")
    (s,) = sy.list_(svc, ns, b["bucket_id"], {}, limit=100)["results"]
    assert s["source_path"] == "https://example.invalid/api/items" and s["polling_interval_seconds"] == 86400
    assert len(cx.list_(svc.store, {}, limit=100)["results"]) == 1


def test_an_existing_connection_is_used_by_name(tmp_path):
    svc = Service(Store(tmp_path))
    made = cx.create(svc.store, {"name": "api-src", "provider_type": "http_api", "provider_config": {"provider_type": "http_api"}})
    no_decl = MANIFEST.replace("storage_connections:\n  - {name: api-src, provider: http_api, config: {provider_type: http_api, items_path: items, item_id_field: id}}\n", "")
    out = M.apply(svc, no_decl)
    (s,) = [r for r in out["resources"] if r["resource_type"] == "bucket_sync"]
    assert s["status"] == "created"
    b = svc.ns("ms").find("buckets", "items")
    assert sy.list_(svc, svc.ns("ms"), b["bucket_id"], {}, limit=10)["results"][0]["connection_id"] == made["connection_id"]
