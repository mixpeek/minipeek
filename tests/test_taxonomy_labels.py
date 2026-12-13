"""Inline taxonomy labels expand into a labels bucket and collection, a lookup retriever and a seed, as Mixpeek's
manifest parse does (minipeek/taxonomy_labels.py): the plan counts them, the taxonomy stores Cloud's config, the
documents get their label, a second apply adds nothing, and the export applies again."""
from fastapi.testclient import TestClient

from minipeek import manifest as M
from minipeek.server import create_app
from minipeek.service import Service
from minipeek.store import Store
from minipeek.taxonomy_labels import expand_taxonomy_labels

MANIFEST = """
version: "1.0"
namespaces: [{name: tl}]
buckets:
  - {name: notes, namespace: tl, schema: {properties: {body: {type: text}}}}
taxonomies:
  - name: mood
    namespace: tl
    type: flat
    match_on: mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1
    target_field: mood
    labels:
      - {label: happy, description: glad cheerful joyful}
      - {label: sad, description: unhappy gloomy sorrowful}
collections:
  - name: notes_c
    namespace: tl
    source: {type: bucket, bucket: notes}
    feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: body}}
    taxonomy_applications: [{taxonomy: mood, execution_mode: materialize}]
seed:
  - bucket: notes
    objects:
      - {texts: {body: glad cheerful joyful}}
"""


def test_the_expansion_is_mixpeeks_resources():
    import yaml

    m = expand_taxonomy_labels(yaml.safe_load(MANIFEST))
    assert [b["name"] for b in m["buckets"]] == ["notes", "mood-labels"]
    assert [c["name"] for c in m["collections"]] == ["notes_c", "mood-labels"]
    assert m["retrievers"][0]["name"] == "mood-lookup"
    assert m["seed"][1]["bucket"] == "mood-labels" and len(m["seed"][1]["objects"]) == 2
    cfg = m["taxonomies"][0]["config"]
    assert cfg["retriever"] == "mood-lookup" and cfg["source_collection"]["collection"] == "mood-labels"
    assert cfg["input_mappings"][0]["path"] == "text_extractor_v1_embedding"
    assert expand_taxonomy_labels(m) == m  # a second expansion recognises its own output


def test_a_bad_label_set_is_refused_with_mixpeeks_words():
    import pytest
    import yaml

    bad = yaml.safe_load(MANIFEST)
    bad["taxonomies"][0]["labels"].append({"label": "happy"})
    with pytest.raises(ValueError, match="label 'happy' is given twice"):
        expand_taxonomy_labels(bad)


def test_apply_labels_documents_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    svc = Service(Store(tmp_path / "a"))
    out = M.apply(svc, MANIFEST)
    # 7 resources and 2 seeds (the labels and the documents), each a seed resource as on Mixpeek
    assert out["failed_count"] == 0 and out["created_count"] == 9, out
    ns = svc.ns("tl")
    tax = ns.find("taxonomies", "mood")
    assert not tax.get("labels") and tax["config"]["retriever_id"].startswith("ret_")
    docs = ns.rows("collections", ns.find("collections", "notes_c")["collection_id"])
    assert docs and docs[0].get("mood") in ("happy", "sad")
    counts = {k: len(ns.list(k)) for k in ("buckets", "collections", "retrievers", "taxonomies")}
    again = M.apply(svc, MANIFEST)  # upsert replaces retrievers and taxonomies; nothing is duplicated
    assert again["failed_count"] == 0
    assert {k: len(ns.list(k)) for k in counts} == counts == {"buckets": 2, "collections": 2, "retrievers": 1,
                                                               "taxonomies": 1}
    exported = M.export(svc, ns, seed=False)
    assert "mood-lookup" in exported and "labels:" not in exported.split("taxonomies:")[1].split("\n- ")[0]
    svc2 = Service(Store(tmp_path / "b"))
    assert M.apply(svc2, exported)["failed_count"] == 0


def test_validate_counts_the_generated_resources(tmp_path):
    c = TestClient(create_app(Store(tmp_path)))
    r = c.post("/v1/manifest/validate", files={"manifest_file": ("m.yaml", MANIFEST, "application/x-yaml")}).json()
    assert r["valid"] and r["resources"]["buckets"] == 2 and r["resources"]["retrievers"] == 1
