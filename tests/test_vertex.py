"""Gemini Embedding 2 and Gemini on Vertex AI, with the network replaced: what goes in each request, the disk cache,
the caller's files reaching llm_enrich, and an MP4 with only a sound track read as audio."""

import base64
import json

import numpy as np
import pytest

from minipeek import embed, llm, media
from minipeek.stages import STAGES, Ctx

MP4_AUDIO = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 16 + b"hdlr" + b"\x00" * 8 + b"soun" + b"\x00" * 32
MP4_VIDEO = MP4_AUDIO.replace(b"soun", b"vide") + b"hdlr" + b"\x00" * 8 + b"soun"


@pytest.fixture
def vertex(monkeypatch):
    sent = []

    def post(url, body, headers):
        sent.append((url, body, headers))
        if url.endswith(":embedContent"):
            return {"embedding": {"values": [1.0, 2.0, 2.0]}}
        return {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": '{"ranking": [2, 1]}'}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}}

    monkeypatch.setenv("MINIPEEK_VERTEX_PROJECT", "proj")
    monkeypatch.setenv("MINIPEEK_LLM", "vertex")
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm, "vertex_token", lambda: "tok")
    return sent


def test_an_mp4_with_only_a_sound_track_is_audio():
    assert media.sniff_mime(MP4_AUDIO) == "audio/mp4"
    assert media.sniff_mime(MP4_VIDEO) == "video/mp4"
    assert media.sniff_mime(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8) == "image/png"
    assert media.sniff_mime(b"plain text") is None


def test_gemini_embedding_2_prefixes_text_by_role_and_sends_files_inline(vertex):
    e = embed.VertexEmbedder("gemini-embedding-2")
    v = e.text(["cats"], role="query")
    e.media([MP4_AUDIO])
    q, f = vertex[0][1]["content"]["parts"][0], vertex[1][1]["content"]["parts"][0]
    assert q == {"text": "Represent this query for retrieving relevant documents: cats"}
    assert f["inline_data"]["mime_type"] == "audio/mp4" and base64.b64decode(f["inline_data"]["data"]) == MP4_AUDIO
    assert vertex[0][0] == "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/publishers/google/models/gemini-embedding-2:embedContent"
    assert np.allclose(v[0], [1 / 3, 2 / 3, 2 / 3])


def test_the_disk_cache_embeds_a_file_once_across_processes(vertex, tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBED_CACHE_DIR", str(tmp_path))
    embed.Cached(embed.VertexEmbedder("gemini-embedding-2")).media([MP4_AUDIO])
    again = embed.Cached(embed.VertexEmbedder("gemini-embedding-2"))  # a new process's cache, same directory
    again.media([MP4_AUDIO])
    assert len(vertex) == 1 and again.hits == 1


def test_a_content_query_embeds_the_whole_file(vertex, tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "embedder", lambda out: embed.Cached(embed.VertexEmbedder("gemini-embedding-2")))
    f = tmp_path / "spot"
    f.write_bytes(MP4_AUDIO)
    docs = [{"document_id": "a", "collection_id": "c", "_vectors": {"gemini-embedding-2": [1.0, 2.0, 2.0]}}]

    class Ns:
        def all_documents(self):
            return docs

        def rows(self, *_):
            return docs

    ctx = Ctx(Ns(), {}, {"audio": str(f)}, [])
    ctx.first = False
    out = STAGES["feature_search"](docs, {"searches": [{"feature_uri": "mixpeek://multimodal_extractor@v2/gemini-embedding-2",
                                                        "query": {"input_mode": "content", "value": str(f)}}]}, ctx)
    assert [d["document_id"] for d in out] == ["a"]
    assert vertex[0][1]["content"]["parts"][0]["inline_data"]["mime_type"] == "audio/mp4"


def test_llm_enrich_sends_the_callers_file_and_renders_jinja(vertex, tmp_path):
    f = tmp_path / "spot"
    f.write_bytes(MP4_VIDEO)
    ctx = Ctx(None, {}, {"video": str(f), "v": "2.2"}, [])
    ctx.first = False
    doc = {"document_id": "grp_all", "paths": ["Sports", "Travel"]}
    out = STAGES["llm_enrich"]([doc], {
        "provider": "google", "model_name": "gemini-3.8-flash", "multimodal_inputs": {"video": "video"}, "output_field": "pick",
        "prompt": "IAB {{INPUT.v or '3.0'}}:\n{% for p in DOC.paths %}{{ loop.index }}. {{ p }}\n{% endfor %}",
        "schema": {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}}}}, ctx)
    url, body, headers = vertex[0]
    parts = body["contents"][0]["parts"]
    assert url.endswith("/models/gemini-3.8-flash:generateContent") and headers["Authorization"] == "Bearer tok"
    assert parts[0]["inline_data"]["mime_type"] == "video/mp4"
    assert parts[-1]["text"].startswith("IAB 2.2:\n1. Sports\n2. Travel\n")
    assert out[0]["pick"] == {"ranking": [2, 1]}  # the thought part is not part of the answer
    assert llm.USAGE["gemini-3.8-flash"]["input_tokens"] >= 10


def test_a_dropped_connection_is_retried(monkeypatch):
    import urllib.error

    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": 1}).encode()

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("reset")
        return Resp()

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert llm._post("https://x", {}, {}) == {"ok": 1} and len(calls) == 2


def test_a_stage_pre_filter_scopes_every_search_with_its_input_rendered(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path))
    from minipeek.service import Service
    from minipeek.store import Store

    svc = Service(Store(tmp_path))
    svc.create_namespace({"namespace_name": "pf"})
    ns = svc.ns("pf")
    svc.create_bucket(ns, {"bucket_name": "b"})
    svc.create_collection(ns, {"collection_name": "c", "source": {"type": "bucket", "bucket": "b"}})
    svc.upsert_documents(ns, "c", [{"document_id": "x", "versions": ["2.2"], "_vectors": {"v": [1.0, 0.0]}},
                                   {"document_id": "y", "versions": ["3.0"], "_vectors": {"v": [0.9, 0.1]}}])
    svc.create_retriever(ns, {"retriever_name": "r", "collection_identifiers": ["c"], "stages": [{
        "stage_name": "s", "stage_id": "feature_search",
        "pre_filters": {"AND": [{"field": "versions", "operator": "eq", "value": "{{INPUT.v or '3.0'}}"}]},
        "parameters": {"searches": [{"feature_uri": "mixpeek://passthrough_extractor@v1/v", "query": {"input_mode": "vector", "value": [1.0, 0.0]}}]}}]})
    ids = lambda inputs: [d["document_id"] for d in svc.execute(ns, "r", {"inputs": inputs})["documents"]]
    assert ids({"v": "2.2"}) == ["x"]
    assert ids({}) == ["y"]  # the expression's default


def test_an_mp4_declared_video_goes_as_video(vertex, tmp_path):
    f = tmp_path / "spot"
    f.write_bytes(MP4_AUDIO)
    ctx = Ctx(None, {}, {"audio": str(f)}, [])
    ctx.first = False
    STAGES["llm_enrich"]([{"document_id": "d"}], {"provider": "google", "multimodal_inputs": {"audio": "video"}, "prompt": "x"}, ctx)
    assert vertex[0][1]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "video/mp4"


def test_a_thinking_level_reaches_gemini_and_unset_sends_none(vertex):
    llm.generate("rank these", text="x", model="gemini-3.8-flash", thinking_level="low")
    llm.generate("rank these", text="x", model="gemini-3.8-flash")
    assert vertex[0][1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert "thinkingConfig" not in vertex[1][1]["generationConfig"]
