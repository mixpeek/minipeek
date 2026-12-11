"""Three gaps the 9-template rerun on minipeek found (MF-5253, 12-10), each where Mixpeek behaves otherwise.

1. multimodal_extractor v2 names its vector gemini-embedding-2, so a retriever searching
   mixpeek://multimodal_extractor@v2/gemini-embedding-2 found no vector (video-moderation, rtsp-live-monitoring).
2. A flat taxonomy's match_field was ignored: a document with no stored vector for match_on was skipped, silently
   (creative-dna). Mixpeek embeds the document's match_field text with the match_on model.
3. A short feature URI naming a custom HF extractor (mixpeek://bge_small_hf@v1) was a 500; Mixpeek resolves it to
   the extractor's only output (bring-your-own-model).
"""
import pytest

from minipeek import embed, extract
from minipeek.service import Service


def test_multimodal_v2_embeds_and_searches_as_gemini_embedding_2():
    fe = {"feature_extractor_name": "multimodal_extractor", "version": "v2"}
    assert extract.feature_uris(fe) == ["mixpeek://multimodal_extractor@v2/gemini-embedding-2"]
    assert embed.parse_uri("mixpeek://multimodal_extractor@v2")[2] == "gemini-embedding-2"
    assert "gemini-embedding-2" in embed.MODELS  # a SigLIP stand-in, as vertex_multimodal_embedding is
    # v1 keeps its own name
    assert extract.feature_uris({**fe, "version": "v1"}) == ["mixpeek://multimodal_extractor@v1/vertex_multimodal_embedding"]


M = """version: '1.0'
namespaces: [{name: tx, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets:
- {name: scenes, namespace: tx, schema: {properties: {description: {type: text}}}}
collections:
- {name: ads, namespace: tx, source: {type: bucket, bucket: scenes}, feature_extractor: {feature_extractor_name:
   passthrough_extractor, version: v1}, field_passthrough: [{source_path: description}]}
taxonomies:
- {name: products, namespace: tx, type: flat, match_on: "mixpeek://text_extractor@v1", match_field: description,
   target_field: product_category, labels: [{label: coffee-and-tea, description: coffee beans espresso tea},
   {label: pet-supplies, description: dog food leashes cat toys}]}
"""


def test_a_flat_taxonomy_embeds_match_field_when_no_vector_is_stored(home, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("tx")
    tax = ns.find("taxonomies", "products")
    # as Cloud stores it: the field is the lookup's payload input, embedded at match time
    assert tax["config"]["input_mappings"][0] == {"input_key": "query_embedding", "source_type": "payload",
                                                 "path": "description"}
    svc.create_objects(ns, "scenes", [{"description": "coffee beans espresso tea"}, {"description": ""}])
    svc.create_batch(ns, "scenes", {"auto_submit": True})
    out = svc.apply_taxonomy(ns, tax, "ads")
    assert out["documents_enriched"] == 1
    # the one with no text is named, not silently dropped
    assert out["documents_skipped"] == 1 and "match_field 'description'" in out["warnings"][0]
    docs = svc.list_documents(ns, "ads", {"limit": 5, "return_vectors": False})["results"]
    assert [d.get("product_category") for d in docs if d.get("description")] == ["coffee-and-tea"]


def test_a_short_uri_on_a_custom_hf_extractor_resolves_to_its_only_output(monkeypatch):
    from minipeek import plugins

    monkeypatch.setitem(plugins.REGISTRY, "bge_small_hf@v1",
                        {"kind": "huggingface", "output": "embedding", "model": "BAAI/bge-small-en-v1.5"})
    assert embed.parse_uri("mixpeek://bge_small_hf@v1") == ("bge_small_hf", "v1", "BAAI/bge-small-en-v1.5")
    # the same output the documents were embedded under
    assert embed.parse_uri("mixpeek://bge_small_hf@v1/embedding")[2] == "BAAI/bge-small-en-v1.5"
    with pytest.raises(ValueError, match="no single default"):
        embed.parse_uri("mixpeek://no_such_extractor@v1")
