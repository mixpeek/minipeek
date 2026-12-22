"""A collection's vector index description named the hashing embedder for every audio, face and Python-extractor
vector, because local_model only read the text-model table. It now names what _embedder runs for that output."""
from minipeek import defaults, embed, plugins


def test_audio_and_face_indexes_name_their_own_embedders():
    audio = embed.local_model("laion__clap_htsat_tiny")
    assert audio["model"] == "laion/clap-htsat-tiny" and audio["model"] != embed.HashEmbedder.name
    face = embed.local_model(defaults.get("outputs.face"))
    assert face["model"] == defaults.get("faces.embedder_name")
    assert embed.local_model("yunet_sface")["model"] == defaults.get("faces.models")["yunet_sface"]["embedder_name"]


def test_a_python_extractors_vector_names_that_extractor(monkeypatch):
    monkeypatch.setitem(plugins.REGISTRY, ("my_shapes", "v1"), {"kind": "python", "vectors": {"shape_vec": 8}, "query": None})
    assert embed.local_model("mixpeek://my_shapes@v1/shape_vec")["model"] == "my_shapes@v1"
    assert embed.local_model("no_such_vector")["model"] == embed.HashEmbedder.name
