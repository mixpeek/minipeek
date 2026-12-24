"""A running batch reports Mixpeek's BatchProgress (processed, total, percent) as each row finishes, and none
before or after, as Mixpeek's BatchResponse.progress."""
from fastapi.testclient import TestClient

from minipeek import extract
from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: bp}]
buckets: [{name: n, namespace: bp, schema: {properties: {text: {type: string}}}}]
collections:
- {name: first, namespace: bp, source: {type: bucket, bucket: n},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
- {name: second, namespace: bp, source: {type: collection, collection: first},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}
"""


def test_progress_rises_row_by_row_and_clears_when_done(home, monkeypatch):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("bp")
    objs = svc.create_objects(ns, "n", [{"text": f"t{i}"} for i in range(4)])
    bt = svc.create_batch(ns, "n", {"object_ids": [o["object_id"] for o in objs]})
    bid = bt["batch_id"]
    assert svc.batch_view(ns, svc._batch(ns, bid))["progress"] is None  # DRAFT: not started

    seen = []
    counted = extract._counted

    def each_row(rows, on_row):
        for row in counted(rows, on_row):
            yield row
        seen.append(svc.batch_view(ns, svc._batch(ns, bid)))  # what GET answers once the collection's rows are done

    def per_row(rows, on_row):
        def tick():
            on_row()
            seen.append(svc.batch_view(ns, svc._batch(ns, bid)))  # what GET answers after each row
        return each_row(rows, tick if on_row is not None else None)

    monkeypatch.setattr(extract, "_counted", per_row)
    svc.submit_batch(ns, "n", bid)

    live = [v for v in seen if v["status"] == "PROCESSING"]
    assert live, "no view was taken while the batch ran"
    done = [v["progress"]["processed"] for v in live]
    assert done == sorted(done) and done[0] >= 1 and done[-1] == 8, done  # 4 rows through each of 2 collections
    assert all(v["progress"]["total"] >= v["progress"]["processed"] for v in live)
    pct = [v["progress"]["percent"] for v in live]
    assert pct == sorted(pct) and 0 < pct[0] < 100 and pct[-1] == 100.0, pct
    assert {v["current_tier"] for v in live} == {0, 1}  # the second collection runs as tier 1
    assert live[-1]["progress"]["items_per_second"] is not None

    end = svc.batch_view(ns, svc._batch(ns, bid))
    assert end["status"] == "COMPLETED" and end["progress"] is None and end["documents_written"] == 8


def test_a_get_in_another_request_sees_the_saved_progress(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("bp")
    objs = svc.create_objects(ns, "n", [{"text": "a"}])
    bid = svc.create_batch(ns, "n", {"object_ids": [objs[0]["object_id"]]})["batch_id"]
    svc.submit_batch(ns, "n", bid)
    c = TestClient(create_app(svc.store))
    got = c.get(f"/v1/buckets/{ns.find('buckets', 'n')['bucket_id']}/batches/{bid}", headers={"X-Namespace": "bp"}).json()
    assert got["status"] == "COMPLETED" and got["progress"] is None
