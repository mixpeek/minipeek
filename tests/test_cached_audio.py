"""An audio content query reaches the CLAP embedder through the embedding cache."""
from minipeek import embed


def test_the_cache_passes_audio_through():
    class Inner:
        name = "fake-clap"

        def audio(self, paths):
            return ["v:" + p for p in paths]

        def text(self, texts, role="document"):
            return texts

    c = embed.Cached(Inner())
    assert hasattr(c, "audio") and c.audio(["a.wav"]) == ["v:a.wav"]
    assert not hasattr(embed.Cached(type("NoAudio", (), {"name": "x", "text": lambda s, t, role=None: t})()), "audio")
