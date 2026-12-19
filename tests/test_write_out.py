"""Execute with target_collection_id writes the results into a collection (Mixpeek's api/retrievers/write_out.py), and a
manifest that creates a collection with no source is refused with Mixpeek's message."""
import pytest
import yaml

from minipeek.service import ApiError, Service
from test_flat_taxonomy import M

SHORT = M + """- {name: all_videos, namespace: tx, collections: [vids], input_schema: {}, stages: [{stage_name: a, stage_id: attribute_filter,
   stage_type: filter, parameters: {field: title, operator: exists, value: true}}]}
"""
SHORT = SHORT.replace("retrievers:\n", """- {name: shortlist, namespace: tx, source: {type: bucket, bucket: articles}, feature_extractor: {feature_extractor_name: text_extractor, version: v1}}
retrievers:
""")


def _setup():
    svc = Service()
    r = svc.apply_manifest(SHORT)
    assert r["success"], r
    ns = svc.ns("tx")
    svc.create_objects(ns, "videos", [{"title": t} for t in ("dog training tips", "stock market news")])
    svc.create_batch(ns, "videos", {"auto_submit": True})
    return svc, ns


def test_results_are_written_once_with_vectors_and_lineage(home):
    svc, ns = _setup()
    for _ in range(2):  # the second run updates the same documents
        out = svc.execute(ns, "all_videos", {"inputs": {}, "target_collection_id": "shortlist"})
        assert out["written_to"]["documents_written"] == 2
    rows = ns.rows("collections", ns.find("collections", "shortlist")["collection_id"])
    assert sorted(d["title"] for d in rows) == ["dog training tips", "stock market news"]
    src = {d["document_id"] for d in ns.rows("collections", ns.find("collections", "vids")["collection_id"])}
    for d in rows:
        assert d["_vectors"] and d["_internal"]["lineage"]["source_document_id"] in src
        assert d["_internal"]["lineage"]["chain"][0]["execution_id"] == out["execution_id"]


def test_an_unknown_target_is_refused_before_the_retriever_runs(home, monkeypatch):
    svc, ns = _setup()
    monkeypatch.setattr(svc, "_run", lambda *a, **k: pytest.fail("the retriever ran"))
    with pytest.raises(Exception, match="nope"):
        svc.execute(ns, "all_videos", {"inputs": {}, "target_collection_id": "nope"})
    with pytest.raises(ApiError, match="stream"):
        svc.execute(ns, "all_videos", {"inputs": {}, "target_collection_id": "shortlist", "stream": True})


def test_a_collection_cannot_be_created_without_a_source(home):
    r = Service().apply_manifest(SHORT.replace("source: {type: bucket, bucket: articles}", "source: {type: none}"))
    assert not r["success"] and "source.type 'none' cannot create a collection" in str(r)


def test_a_detached_collection_exports(home):
    svc, ns = _setup()
    svc.patch_collection(ns, "shortlist", {"source": {"type": "none"}})
    c = next(c for c in yaml.safe_load(svc.export_manifest(ns, seed=False))["collections"] if c["name"] == "shortlist")
    assert c["source"] == {"type": "none"}
