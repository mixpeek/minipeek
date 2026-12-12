"""A collection's retriever_enrichments, run after a batch as Mixpeek's post-processing runs them
(engine/retriever_enrichments/tasks.py, engine/pipelines/helpers/post_processing.py):

- each enrichment runs its retriever per new document, inputs from document fields or constants, and writes the
  chosen result fields onto the document (first, all_as_array, concat);
- scroll_filters narrows the documents it touches;
- enrichments run one at a time, higher priority first, after the taxonomies;
- a document left unenriched (an empty answer) is counted on the batch's retriever_enrichment under its reason, and
  the batch finishes COMPLETED_WITH_ERRORS;
- PATCH refuses a retriever that does not exist; a manifest names retrievers and apply resolves them to ids.
"""
import pytest
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
NS = "enr"
H = {"X-Namespace": NS}
M = f"""version: '1.0'
namespaces: [{{name: {NS}, feature_extractors: [{{name: text_extractor, version: v1}}]}}]
buckets:
- {{name: products, namespace: {NS}, schema: {{properties: {{sku: {{type: string}}, category: {{type: string}}, price: {{type: number}}}}}}}}
- {{name: orders, namespace: {NS}, schema: {{properties: {{sku: {{type: string}}, region: {{type: string}}, text: {{type: text}}}}}}}}
collections:
- {{name: products_c, namespace: {NS}, source: {{type: bucket, bucket: products}},
   feature_extractor: {{feature_extractor_name: passthrough_extractor, version: v1, include_all_source_fields: true}}}}
- name: orders_c
  namespace: {NS}
  source: {{type: bucket, bucket: orders}}
  feature_extractor: {{feature_extractor_name: text_extractor, version: v1, input_mappings: {{text: text}},
    field_passthrough: [{{source_path: sku}}, {{source_path: region}}, {{source_path: text}}]}}
#ENR
retrievers:
- name: by_sku
  namespace: {NS}
  collections: [products_c]
  input_schema: {{sku: {{type: string}}}}
  stages:
  - {{stage_name: f, stage_id: attribute_filter, stage_type: filter, parameters: {{field: sku, operator: eq, value: "{{{{INPUT.sku}}}}"}}}}
"""

ENR = """  retriever_enrichments:
  - retriever_id: NAME
    input_mappings: [{input_key: sku, source: {source_type: document_field, path: sku}}]
    write_back_fields: [{source_field: category, target_field: product_category}]"""


def _enrichment(**kw):
    e = {"retriever_id": "by_sku",
         "input_mappings": [{"input_key": "sku", "source": {"source_type": "document_field", "path": "sku"}}],
         "write_back_fields": [{"source_field": "category", "target_field": "product_category"}]}
    e.update(kw)
    return e


@pytest.fixture()
def env(home):
    svc = Service()
    r = svc.apply_manifest(M)
    assert r["success"], r
    ns = svc.ns(NS)
    svc.create_objects(ns, "products", [{"sku": "A1", "category": "shoes", "price": 50},
                                        {"sku": "B2", "category": "hats", "price": 20}])
    assert svc.create_batch(ns, "products", {"auto_submit": True})["status"] == "COMPLETED"
    client = TestClient(create_app(svc.store))

    def patch(enrichments):
        resp = client.patch("/v1/collections/orders_c", headers=H, json={"retriever_enrichments": enrichments})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def ingest(rows):
        svc.create_objects(ns, "orders", rows)
        bt = svc.create_batch(ns, "orders", {"auto_submit": True})
        return svc.batch_view(ns, bt), {d["sku"]: d for d in ns.rows("collections", ns.find("collections", "orders_c")["collection_id"])}

    return svc, ns, client, patch, ingest


def _rid(ns, name="by_sku"):
    return ns.find("retrievers", name)["retriever_id"]


def test_enrichment_writes_a_field_from_another_collection(env):
    svc, ns, client, patch, ingest = env
    got = patch([_enrichment(retriever_id=_rid(ns))])
    stored = got["retriever_enrichments"][0]
    assert stored["priority"] == 0 and stored["execution_phase"] == 4 and stored["enabled"] is True
    assert stored["write_back_fields"][0]["mode"] == "first"

    bt, docs = ingest([{"sku": "A1", "region": "eu", "text": "two pairs"}, {"sku": "B2", "region": "us", "text": "one"}])
    assert docs["A1"]["product_category"] == "shoes" and docs["B2"]["product_category"] == "hats"
    assert bt["status"] == "COMPLETED"
    assert bt["retriever_enrichment"] == {"processed": 2, "enriched": 2, "errors": 0, "skipped": {}}
    # over HTTP the batch answers the same record
    r = client.get(f"/v1/buckets/orders/batches/{bt['batch_id']}", headers=H)
    assert r.status_code == 200 and r.json()["retriever_enrichment"]["enriched"] == 2


def test_constants_and_write_back_modes(env):
    svc, ns, client, patch, ingest = env
    rid = svc.create_retriever(ns, {"retriever_name": "all_products", "collection_identifiers": ["products_c"],
                                    "stages": [{"stage_name": "f", "stage_id": "attribute_filter", "stage_type": "filter",
                                                "parameters": {"field": "price", "operator": "gte",
                                                               "value": "{{INPUT.min_price}}"}}]})["retriever_id"]
    patch([{"retriever_id": rid,
            "input_mappings": [{"input_key": "min_price", "source": {"source_type": "constant", "value": 0}}],
            "write_back_fields": [{"source_field": "sku", "target_field": "all_skus", "mode": "all_as_array"},
                                  {"source_field": "category", "target_field": "all_categories", "mode": "concat"}]}])
    _, docs = ingest([{"sku": "Z9", "region": "eu", "text": "x"}])
    assert sorted(docs["Z9"]["all_skus"]) == ["A1", "B2"]
    assert sorted(docs["Z9"]["all_categories"].split(", ")) == ["hats", "shoes"]


def test_scroll_filters_touch_only_matching_documents(env):
    svc, ns, client, patch, ingest = env
    patch([_enrichment(retriever_id=_rid(ns),
                       scroll_filters={"AND": [{"field": "region", "operator": "eq", "value": "eu"}]})])
    bt, docs = ingest([{"sku": "A1", "region": "eu", "text": "a"}, {"sku": "B2", "region": "us", "text": "b"}])
    assert docs["A1"]["product_category"] == "shoes"
    assert "product_category" not in docs["B2"]
    assert bt["retriever_enrichment"]["processed"] == 1 and bt["status"] == "COMPLETED"


def test_enrichments_run_in_priority_order(env):
    svc, ns, client, patch, ingest = env
    rid = _rid(ns)
    # both write `label`; the lower priority runs last, so its value stands, and it reads what the first wrote
    patch([_enrichment(retriever_id=rid, priority=1,
                       input_mappings=[{"input_key": "sku", "source": {"source_type": "document_field", "path": "first_sku"}}],
                       write_back_fields=[{"source_field": "category", "target_field": "label"}]),
           _enrichment(retriever_id=rid, priority=10,
                       write_back_fields=[{"source_field": "sku", "target_field": "first_sku"},
                                          {"source_field": "price", "target_field": "label"}])])
    bt, docs = ingest([{"sku": "A1", "region": "eu", "text": "a"}])
    assert docs["A1"]["first_sku"] == "A1"
    assert docs["A1"]["label"] == "shoes"  # priority 10 wrote 50, then priority 1 (reading first_sku) wrote shoes
    assert bt["retriever_enrichment"] == {"processed": 2, "enriched": 2, "errors": 0, "skipped": {}}


def test_an_empty_answer_is_recorded_on_the_batch(env):
    svc, ns, client, patch, ingest = env
    patch([_enrichment(retriever_id=_rid(ns))])
    bt, docs = ingest([{"sku": "A1", "region": "eu", "text": "a"}, {"sku": "NOPE", "region": "eu", "text": "b"}])
    assert "product_category" not in docs["NOPE"] and docs["A1"]["product_category"] == "shoes"
    assert bt["retriever_enrichment"] == {"processed": 2, "enriched": 1, "errors": 0, "skipped": {"empty_answer": 1}}
    assert bt["status"] == "COMPLETED_WITH_ERRORS"


def test_a_failing_run_is_an_error_with_its_reason(env, monkeypatch):
    svc, ns, client, patch, ingest = env
    patch([_enrichment(retriever_id=_rid(ns))])

    def boom(*a, **k):
        raise RuntimeError("stage blew up")
    monkeypatch.setattr(svc, "execute", boom)
    bt, _ = ingest([{"sku": "A1", "region": "eu", "text": "a"}])
    rec = bt["retriever_enrichment"]
    assert rec["errors"] == 1 and rec["enriched"] == 0
    assert rec["errors_sample"][0]["error"] == "stage blew up" and rec["errors_sample"][0]["error_type"] == "RuntimeError"
    assert bt["status"] == "COMPLETED_WITH_ERRORS"


def test_patch_refuses_a_missing_retriever_and_a_bad_shape(env):
    svc, ns, client, patch, ingest = env
    r = client.patch("/v1/collections/orders_c", headers=H,
                     json={"retriever_enrichments": [_enrichment(retriever_id="ret_doesnotexist")]})
    assert r.status_code == 404 and "Retriever 'ret_doesnotexist' not found" in r.text
    flat = _enrichment(retriever_id=_rid(ns), input_mappings=[{"input_key": "sku", "source_type": "payload", "path": "sku"}])
    r = client.patch("/v1/collections/orders_c", headers=H, json={"retriever_enrichments": [flat]})
    assert r.status_code == 422 and "nest under 'source'" in r.text and "document_field" in r.text
    r = client.patch("/v1/collections/orders_c", headers=H,
                     json={"retriever_enrichments": [_enrichment(retriever_id=_rid(ns), write_back_fields=[])]})
    assert r.status_code == 422


def test_a_batch_without_enrichments_records_none(env):
    svc, ns, client, patch, ingest = env
    bt, _ = ingest([{"sku": "A1", "region": "eu", "text": "a"}])
    assert bt.get("retriever_enrichment") is None and bt["status"] == "COMPLETED"


def test_manifest_declares_enrichments_by_retriever_name(home):
    svc = Service()
    m = M.replace("#ENR", ENR.replace("NAME", "by_sku"))
    r = svc.apply_manifest(m)
    assert r["success"], r
    ns = svc.ns(NS)
    coll = ns.find("collections", "orders_c")
    assert coll["retriever_enrichments"][0]["retriever_id"] == _rid(ns)
    rows = [x for x in r["resources"] if x["resource_type"] == "retriever_enrichment"]
    assert rows and rows[0]["status"] == "created"
    # a re-apply re-creates the retriever here (a new id), and the enrichment follows it rather than dangle
    again = [x for x in svc.apply_manifest(m)["resources"] if x["resource_type"] == "retriever_enrichment"]
    coll = ns.find("collections", "orders_c")
    assert again[0]["status"] == "updated" and coll["retriever_enrichments"][0]["retriever_id"] == _rid(ns)
    # with nothing re-created, an unchanged list is not rewritten
    same = svc.apply_manifest(m, mode="create_missing")["resources"]
    assert [x["status"] for x in same if x["resource_type"] == "retriever_enrichment"] == ["exists"]

    svc.create_objects(ns, "products", [{"sku": "A1", "category": "shoes", "price": 50}])
    svc.create_batch(ns, "products", {"auto_submit": True})
    svc.create_objects(ns, "orders", [{"sku": "A1", "region": "eu", "text": "a"}])
    bt = svc.create_batch(ns, "orders", {"auto_submit": True})
    doc = ns.rows("collections", coll["collection_id"])[0]
    assert doc["product_category"] == "shoes" and bt["retriever_enrichment"]["enriched"] == 1

    # export writes the retriever's name, which applies here again
    assert "retriever_id: by_sku" in svc.export_manifest(ns, seed=False)


def test_manifest_with_an_unknown_retriever_name_fails(home):
    svc = Service()
    m = M.replace("#ENR", ENR.replace("NAME", "no_such_retriever"))
    r = svc.apply_manifest(m)
    bad = [x for x in r["resources"] if x["resource_type"] == "retriever_enrichment"]
    assert bad and bad[0]["status"] == "failed" and "no_such_retriever" in bad[0]["error"]
    assert not svc.ns(NS).find("collections", "orders_c").get("retriever_enrichments")
