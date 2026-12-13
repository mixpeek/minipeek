"""Three shapes an app calls most: documents/list with select (nested metadata paths kept in their nesting, as
Mixpeek's _filter_document_fields does), a filter whose values come from an object input by position
({{INPUT.page_filter.AND[0].value}}, as Mixpeek's Jinja evaluator reads it), and execute's cursor pagination
(Mixpeek's _slice_page)."""
import base64
import json

from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service, select_fields
from minipeek.stages import render

M = """version: '1.0'
namespaces: [{name: sp}]
buckets:
- {name: items, namespace: sp, schema: {properties: {name: {type: string}, archived: {type: boolean},
   hidden: {type: boolean}, media_type: {type: string}}}}
collections:
- {name: items_c, namespace: sp, source: {type: bucket, bucket: items},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1,
     field_passthrough: [{source_path: name}, {source_path: archived}, {source_path: hidden}, {source_path: media_type}]}}
retrievers:
- name: page
  namespace: sp
  collections: [items_c]
  input_schema: {page_filter: {type: object}}
  stages:
  - stage_name: page_filter
    stage_id: attribute_filter
    stage_type: filter
    parameters:
      conditions:
        AND:
        - {field: archived, operator: ne, value: "{{INPUT.page_filter.AND[0].value}}"}
        - {field: hidden, operator: ne, value: "{{INPUT.page_filter.AND[1].value}}"}
        - {field: media_type, operator: in, value: "{{INPUT.page_filter.AND[2].value}}"}
  - {stage_name: by_name, stage_id: sort_attribute, stage_type: sort, parameters: {field: name, direction: asc}}
"""
H = {"X-Namespace": "sp"}
ITEMS = [{"name": "a", "archived": False, "hidden": False, "media_type": "video"},
         {"name": "b", "archived": True, "hidden": False, "media_type": "video"},
         {"name": "c", "archived": False, "hidden": True, "media_type": "image"},
         {"name": "d", "archived": False, "hidden": False, "media_type": "audio"},
         {"name": "e", "archived": False, "hidden": False, "media_type": "image"},
         {"name": "f", "archived": False, "hidden": False, "media_type": "video"}]
FILTER = {"AND": [{"field": "archived", "operator": "ne", "value": True},
                  {"field": "hidden", "operator": "ne", "value": True},
                  {"field": "media_type", "operator": "in", "value": ["video", "image"]}]}


def _client():
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("sp")
    svc.create_objects(ns, "items", ITEMS)
    svc.create_batch(ns, "items", {"auto_submit": True})
    return TestClient(create_app(svc.store))


def test_render_reads_list_items_by_index():
    inputs = {"page_filter": FILTER}
    assert render("{{INPUT.page_filter.AND[2].value}}", inputs) == ["video", "image"]
    assert render("{{ INPUT.page_filter.AND.0.value }}", inputs) is True
    assert render("{{INPUT.page_filter.AND[9].value}}", inputs) is None
    assert render("x={{INPUT.page_filter.AND[1].field}}", inputs) == "x=hidden"


def test_select_keeps_nesting_and_system_ids():
    doc = {"document_id": "d1", "collection_id": "c1", "title": "t", "start_time": 0.0, "nothing": None,
           "metadata": {"id": "x", "row": {"current_version": {"urls": {"poster": "p"}, "version": 2}}, "other": 1}}
    assert select_fields(doc, ["metadata.id", "metadata.row.current_version.urls", "missing.path", "nothing"]) == {
        "document_id": "d1", "collection_id": "c1", "document_blobs": [], "edges": [],
        "metadata": {"id": "x", "row": {"current_version": {"urls": {"poster": "p"}}}}}
    # Cloud's DocumentModel defaults: document_blobs and edges answer [] unless selected
    assert select_fields(doc, ["start_time"]) == {"document_id": "d1", "collection_id": "c1", "start_time": 0.0,
                                                  "document_blobs": [], "edges": []}
    assert select_fields(doc, ["*"]) is doc and select_fields(doc, None) is doc and select_fields(doc, []) is doc


def test_list_in_on_nested_metadata_with_select(home):
    c = _client()
    for i in range(1, 5):
        r = c.post("/v1/collections/items_c/documents", headers=H, json={"metadata": {
            "id": f"lib-{i}", "row": {"current_version": {"urls": {"poster": f"https://x.example/{i}.jpg"}}}}})
        assert r.status_code == 200, r.text
    r = c.post("/v1/collections/items_c/documents/list", headers=H, json={
        "filters": {"AND": [{"field": "metadata.id", "operator": "in", "value": ["lib-1", "lib-3", "lib-9"]}]},
        "limit": 10, "select": ["metadata.id", "metadata.row.current_version.urls"]})
    assert r.status_code == 200, r.text
    got = r.json()["results"]
    assert sorted(d["metadata"]["id"] for d in got) == ["lib-1", "lib-3"]
    for d in got:
        assert d["metadata"]["row"] == {"current_version": {"urls": {"poster": f"https://x.example/{d['metadata']['id'][-1]}.jpg"}}}
        # Cloud's selected row (calls 19 and 38 of the replay): the selection, the ids, and the model's list
        # defaults document_blobs and edges ([]) with _vectors naming the vectors held ([] here)
        assert {k for k, v in d.items() if v is not None} == {"document_id", "collection_id", "metadata",
                                                              "document_blobs", "edges", "_vectors"}
        assert d["document_blobs"] == d["edges"] == d["_vectors"] == []
    # the same read across the namespace trims the same way
    r = c.post("/v1/documents/list", headers=H, json={
        "filters": {"AND": [{"field": "metadata.id", "operator": "in", "value": ["lib-2"]}]}, "select": ["metadata.id"]})
    assert [d["metadata"] for d in r.json()["results"]] == [{"id": "lib-2"}]


def test_execute_filters_from_an_object_input_and_pages_by_cursor(home):
    c = _client()
    run = lambda body: c.post("/v1/retrievers/page/execute", headers=H, json=body)  # noqa: E731
    r = run({"inputs": {"page_filter": FILTER}, "pagination": {"method": "cursor", "limit": 30}}).json()
    assert [d["name"] for d in r["documents"]] == ["a", "e", "f"]  # b archived, c hidden, d audio
    assert r["pagination"] == {"method": "cursor", "limit": 30, "returned": 3, "total": 3, "cursor": None,
                               "has_next": False}
    # negative control: a filter that excludes nothing returns the rest
    none = {"AND": [{"value": "never"}, {"value": "never"}, {"value": ["video", "image", "audio"]}]}
    assert len(run({"inputs": {"page_filter": none}}).json()["documents"]) == 6
    first = run({"inputs": {"page_filter": FILTER}, "pagination": {"method": "cursor", "limit": 2}}).json()
    assert [d["name"] for d in first["documents"]] == ["a", "e"]
    p = first["pagination"]
    assert p["has_next"] and p["returned"] == 2 and p["total"] == 3
    assert json.loads(base64.urlsafe_b64decode(p["cursor"]))["offset"] == 2
    nxt = run({"inputs": {"page_filter": FILTER}, "pagination": {"method": "cursor", "limit": 2, "cursor": p["cursor"]}})
    assert [d["name"] for d in nxt.json()["documents"]] == ["f"] and nxt.json()["pagination"]["has_next"] is False
    off = run({"inputs": {"page_filter": FILTER}, "pagination": {"method": "offset", "page_size": 2, "page_number": 2}})
    assert [d["name"] for d in off.json()["documents"]] == ["f"]
    assert off.json()["pagination"] == {"method": "offset", "page_number": 2, "page_size": 2, "returned": 1, "total": 3,
                                        "has_next": False}
    assert run({"inputs": {"page_filter": FILTER}, "pagination": {"method": "cursor", "limit": 501}}).status_code == 422
