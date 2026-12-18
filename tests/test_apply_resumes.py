"""A re-apply finishes a batch whose process died part way: the levels below a collection that had already been
written still run, and nothing is made twice."""
import pytest

from minipeek import extract
from minipeek.service import Service

NS = "res"
M = f"""version: '1.0'
namespaces: [{{name: {NS}, feature_extractors: [{{name: passthrough_extractor, version: v1}}]}}]
buckets:
- {{name: things, namespace: {NS}, schema: {{properties: {{sku: {{type: string}}}}}}}}
collections:
- {{name: top, namespace: {NS}, source: {{type: bucket, bucket: things}},
   feature_extractor: {{feature_extractor_name: passthrough_extractor, version: v1, include_all_source_fields: true}}}}
- {{name: below, namespace: {NS}, source: {{type: collection, collection: top}},
   feature_extractor: {{feature_extractor_name: passthrough_extractor, version: v1, include_all_source_fields: true}}}}
seed:
- {{bucket: things, namespace: {NS}, objects: [{{sku: a}}, {{sku: b}}, {{sku: c}}]}}
"""


def test_a_reapply_finishes_a_batch_that_died(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    real = extract.run

    def dies_below(ns, spec, rows, from_coll):
        if spec["collection_name"] == "below":
            raise KeyboardInterrupt  # the process is killed while the second level runs
        return real(ns, spec, rows, from_coll)

    monkeypatch.setattr(extract, "run", dies_below)
    with pytest.raises(KeyboardInterrupt):
        Service().apply_manifest(M)
    monkeypatch.setattr(extract, "run", real)

    svc = Service()  # a new process
    ns = svc.ns(NS)
    count = lambda name: len(ns.rows("collections", ns.find("collections", name)["collection_id"]))
    assert (count("top"), count("below")) == (3, 0)
    r = svc.apply_manifest(M)
    assert [x["status"] for x in r["resources"] if x["resource_type"] == "seed"] == ["resumed"]
    assert (count("top"), count("below")) == (3, 3)
    again = Service().apply_manifest(M)
    assert [x["status"] for x in again["resources"] if x["resource_type"] == "seed"] == ["exists"]
    ns = Service().ns(NS)
    assert (count("top"), count("below")) == (3, 3)
