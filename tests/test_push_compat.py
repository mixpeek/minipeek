"""push --documents refuses vectors Mixpeek cannot take, before writing any document.

Reported 2026-12-04 (mixpeek MF-5196): under MINIPEEK_EMBEDDINGS=onnx, a multimodal_extractor collection's vectors come
from SigLIP (768 dimensions), the local stand-in for Vertex multimodal embedding, while Mixpeek's index for that output
is 1408-dimensional. push --documents applied the manifest, then died on the first image collection's upsert with a
422, leaving the namespace half pushed.
"""

import pytest

from minipeek import push


def _doc(i, vectors, embedder="google/siglip-base-patch16-224 (onnx)"):
    return {"document_id": f"d{i}", "_vectors": vectors, "_internal": {"embedder": embedder}}


def test_a_stand_in_output_is_named():
    groups = {"frames": [_doc(1, {"vertex_multimodal_embedding": [0.1] * 768})]}
    (line,) = push.incompatible_vectors(groups)
    assert "frames" in line and "vertex_multimodal_embedding" in line and "stand-in" in line and "1408" in line


def test_hash_vectors_are_named():
    groups = {"notes": [_doc(1, {"multilingual_e5_large_instruct_v1": [0.1] * 256}, embedder="hash")]}
    (line,) = push.incompatible_vectors(groups)
    assert "hash embedder" in line


def test_a_compatible_output_passes():
    groups = {"notes": [_doc(1, {"multilingual_e5_large_instruct_v1": [0.1] * 1024}, "intfloat/e5 (onnx)")]}
    assert push.incompatible_vectors(groups) == []


class _Api:
    """A Mixpeek that reports each collection's vector index and its dimension."""

    def __init__(self, dims):
        self.dims, self.calls = dims, []

    def __call__(self, api, key, ns, method, path, body=None, **_):
        self.calls.append((method, path))
        if method == "GET" and path.startswith("/v1/collections/"):
            name = path.rsplit("/", 1)[-1]
            return {"collection_id": f"col_{name}",
                    "vector_indexes": [{"name": n, "feature_uri": f"mixpeek://x@v1/{n}", "index": {"dimensions": d}}
                                       for n, d in self.dims.get(name, {}).items()]}
        return {}


def test_a_dimension_the_remote_index_does_not_have_refuses_before_any_upsert(monkeypatch):
    api = _Api({"notes": {"multilingual_e5_large_instruct_v1": 1024},
                "plugin_layer": {"my_vec": 512}})
    monkeypatch.setattr(push, "_req", api)
    groups = {"notes": [_doc(1, {"multilingual_e5_large_instruct_v1": [0.1] * 1024}, "e5 (onnx)")],
              "plugin_layer": [_doc(2, {"my_vec": [0.1] * 384}, "plugin:mine")]}
    with pytest.raises(push.PushError, match="my_vec has 384 dimensions, Mixpeek's index my_vec has 512"):
        push.upsert_collections("https://api", "k", "ns_1", groups, "minipeek://ns")
    assert not [c for c in api.calls if c[0] == "POST"], api.calls


def test_a_compatible_push_upserts(monkeypatch):
    api = _Api({"notes": {"multilingual_e5_large_instruct_v1": 1024}})
    monkeypatch.setattr(push, "_req", api)
    groups = {"notes": [_doc(1, {"multilingual_e5_large_instruct_v1": [0.1] * 1024}, "e5 (onnx)")]}
    out = push.upsert_collections("https://api", "k", "ns_1", groups, "minipeek://ns")
    assert out["notes"]["documents"] == 1
    assert ("POST", "/v1/namespaces/ns_1/documents/upsert") in api.calls


class _RecordingApi(_Api):
    def __init__(self, dims):
        super().__init__(dims)
        self.bodies = []

    def __call__(self, api, key, ns, method, path, body=None, **kw):
        if method == "POST":
            self.bodies.append(body)
        return super().__call__(api, key, ns, method, path, body, **kw)


def test_a_hugging_face_extractors_local_key_goes_to_its_one_index(monkeypatch):
    """12-09 doc_pages proof: minipeek keeps a Hugging Face extractor's vectors under <extractor>_<version>_embedding;
    Mixpeek's index is hf_<repo>_<commit>_1_0_0. With one vector on each side it is that index."""
    hf = "hf_baai_bge_small_en_v1_5_5c38ec7c_1_0_0"
    api = _RecordingApi({"ocr_text": {hf: 384}})
    monkeypatch.setattr(push, "_req", api)
    groups = {"ocr_text": [_doc(1, {"bge_small_hf_v1_embedding": [0.1] * 384}, "bge (onnx)")]}
    push.upsert_collections("https://api", "k", "ns_1", groups, "minipeek://ns")
    (body,) = api.bodies
    assert list(body["documents"][0]["vectors"]) == [hf]


def test_a_vector_with_no_index_on_mixpeek_is_refused_not_dropped(monkeypatch):
    """A vector that maps to no index of the Mixpeek collection is refused before any write."""
    api = _RecordingApi({"notes": {"a_index": 384, "b_index": 384}})
    monkeypatch.setattr(push, "_req", api)
    groups = {"notes": [_doc(1, {"unknown_vec": [0.1] * 384}, "x (onnx)")]}
    with pytest.raises(push.PushError, match="unknown_vec maps to no vector index"):
        push.upsert_collections("https://api", "k", "ns_1", groups, "minipeek://ns")
    assert not api.bodies


def test_fields_mixpeek_did_not_keep_are_reported(monkeypatch):
    class Api(_Api):
        def __call__(self, api, key, ns, method, path, body=None, **kw):
            if method == "POST" and path.endswith("/documents/upsert"):
                return {"inserted": 1, "dropped_payload_fields": {"source_video_url": "not a URL"}}
            return super().__call__(api, key, ns, method, path, body, **kw)

    monkeypatch.setattr(push, "_req", Api({"notes": {"multilingual_e5_large_instruct_v1": 1024}}))
    groups = {"notes": [_doc(1, {"multilingual_e5_large_instruct_v1": [0.1] * 1024}, "e5 (onnx)")]}
    out = push.upsert_collections("https://api", "k", "ns_1", groups, "minipeek://ns")
    assert out["notes"]["dropped_payload_fields"] == {"source_video_url": "not a URL"}
