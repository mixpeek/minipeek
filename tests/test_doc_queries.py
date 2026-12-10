"""aggregate and distinct over a collection's documents, as Mixpeek's MVS aggregation computes them."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: dq}]
buckets: [{name: ads, namespace: dq, schema: {properties: {brand: {type: string}, spend: {type: number},
  day: {type: string}, tags: {type: array}}}}]
collections:
- {name: ads_c, namespace: dq, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1,
     field_passthrough: [{source_path: brand}, {source_path: spend}, {source_path: day}, {source_path: tags}]}}
"""
H = {"X-Namespace": "dq"}
ADS = [{"brand": "halden", "spend": 10, "day": "2026-12-01T10:00:00Z", "tags": ["a", "b"]},
       {"brand": "halden", "spend": 30, "day": "2026-12-02T10:00:00Z", "tags": ["a"]},
       {"brand": "brisa", "spend": 5, "day": "2026-11-15T10:00:00Z", "tags": []},
       {"brand": "kova", "spend": 50, "day": "2026-12-03T10:00:00Z"}]


def _client(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("dq")
    svc.create_objects(ns, "ads", ADS)
    svc.create_batch(ns, "ads", {"auto_submit": True})
    return TestClient(create_app(svc.store))


def test_aggregate(home):
    c = _client(home)
    agg = lambda body: c.post("/v1/collections/ads_c/documents/aggregate", headers=H, json=body)  # noqa: E731
    r = agg({"group_by": [{"field": "brand"}], "aggregations": [{"function": "count", "alias": "n"},
            {"function": "sum", "field": "spend", "alias": "spend"}], "sort_by": "spend", "sort_direction": "desc"}).json()
    assert [(x["group"]["brand"], x["metrics"]["n"], x["metrics"]["spend"]) for x in r["results"]] == [
        ("kova", 1, 50), ("halden", 2, 40), ("brisa", 1, 5)] and r["total_groups"] == 3
    month = agg({"group_by": [{"field": "day", "alias": "month", "date_part": "month"}],
                 "aggregations": [{"function": "count", "alias": "n"}], "sort_by": "group.month", "sort_direction": "asc"}).json()
    assert [(x["group"]["month"], x["metrics"]["n"]) for x in month["results"]] == [(11, 1), (12, 3)]
    having = agg({"group_by": [{"field": "brand"}], "aggregations": [{"function": "count", "alias": "n"}],
                  "having": [{"field": "n", "operator": "gte", "value": 2}]}).json()
    assert [x["group"]["brand"] for x in having["results"]] == ["halden"]
    tags = agg({"group_by": [{"field": "tags", "alias": "tag"}], "unwind": "tags",
                "aggregations": [{"function": "count", "alias": "n"}], "sort_by": "n"}).json()
    assert tags["results"][0] == {"group": {"tag": "a"}, "metrics": {"n": 2}}
    count = agg({"aggregations": [{"function": "count", "alias": "total"}], "filters": {"brand": "halden"}}).json()
    assert count["results"] == [{"group": {}, "metrics": {"total": 2}}] and count["total_groups"] == 1
    gt = agg({"aggregations": [{"function": "count", "alias": "total"}], "filters": {"spend": {"gt": 9}}}).json()
    assert gt["results"][0]["metrics"]["total"] == 3
    assert agg({"aggregations": [{"function": "sum", "field": "spend", "alias": "s"}]}).status_code == 422
    assert "range_buckets" in agg({"group_by": [{"field": "brand"}], "aggregations": [{"function": "count", "alias": "n"}],
                                   "range_buckets": [{"field": "spend", "boundaries": [0, 20]}]}).text


def test_distinct(home):
    c = _client(home)
    r = c.post("/v1/collections/ads_c/documents/distinct", headers=H, json={"field": "brand"}).json()
    assert r["values"][0] == {"value": "halden", "count": 2} and r["total_distinct"] == 3
    lim = c.post("/v1/collections/ads_c/documents/distinct", headers=H, json={"field": "brand", "limit": 1}).json()
    assert len(lim["values"]) == 1 and lim["total_distinct"] == 3


def test_document_edits(home):
    c = _client(home)
    ids = [d["document_id"] for d in c.post("/v1/collections/ads_c/documents/list", headers=H, json={"limit": 10}).json()["results"]]
    by_brand = lambda b: c.post("/v1/collections/ads_c/documents/aggregate", headers=H, json={  # noqa: E731
        "aggregations": [{"function": "count", "alias": "n"}], "filters": {"metadata.review": b}}).json()["results"][0]["metrics"]["n"]
    bulk = c.patch("/v1/collections/ads_c/documents/bulk", headers=H,
                   json={"filters": {"brand": "halden"}, "update_data": {"metadata": {"review": "valid"}}}).json()
    assert bulk["status"] == "PENDING"
    task = c.get(f"/v1/tasks/{bulk['task_id']}").json()
    assert task["status"] == "COMPLETED" and task["outputs"]["updated_count"] == 2 and by_brand("valid") == 2
    b = c.post("/v1/collections/ads_c/documents/batch", headers=H, json={"updates": [
        {"document_id": ids[0], "update_data": {"metadata": {"review": None}, "note": "x", "document_id": "hijack"}},
        {"document_id": "doc_nope", "update_data": {"note": "y"}}]}).json()
    assert (b["updated_count"], b["failed_count"]) == (1, 1) and b["results"][1]["success"] is False
    got = c.get(f"/v1/collections/ads_c/documents/{ids[0]}", headers=H).json()
    assert got["document_id"] == ids[0] and got["note"] == "x" and "review" not in (got.get("metadata") or {})
    f = c.post("/v1/collections/ads_c/documents/batch", headers=H,
               json={"filters": {"brand": "kova"}, "update_data": {"spend": 51}}).json()
    assert f["updated_count"] == 1
    put = c.put(f"/v1/collections/ads_c/documents/{ids[1]}", headers=H, json={"brand": "orrin", "document_id": "no"}).json()
    assert put["document_id"] == ids[1] and put["brand"] == "orrin" and "spend" not in put
    d = c.request("DELETE", "/v1/collections/ads_c/documents/batch", headers=H, json={"document_ids": [ids[2], "doc_nope"]}).json()
    assert (d["deleted_count"], d["failed_count"]) == (1, 1)
    d2 = c.request("DELETE", "/v1/collections/ads_c/documents/batch", headers=H, json={"filters": {"brand": "orrin"}}).json()
    assert d2["deleted_count"] == 1
    assert c.request("DELETE", "/v1/collections/ads_c/documents/batch", headers=H, json={}).status_code == 422
