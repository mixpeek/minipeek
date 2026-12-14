"""embed.embedder is cached per output: explore asks for it on every query, and a commit that slipped a function between
its @lru_cache and its def made each ask load the model and parse its tokenizer again (12-13: explore 520 s -> 1500 s)."""
from minipeek import embed


def test_embedder_is_one_object_per_output(monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    embed.embedder.cache_clear()
    assert embed.embedder("multilingual_e5_large_instruct_v1") is embed.embedder("multilingual_e5_large_instruct_v1")
    assert embed.embedder.cache_info().hits >= 1
