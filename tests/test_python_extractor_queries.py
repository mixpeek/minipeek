"""A Python extractor's vectors are searched in the extractor's own space. Before, a text query for them was embedded by
the hashing embedder: the search ran, raised nothing and ranked by noise (or failed on the vector's size)."""
import numpy as np
import pytest

from minipeek import embed, plugins


@pytest.fixture(autouse=True)
def registry():
    saved = dict(plugins.REGISTRY)
    embed.embedder.cache_clear()
    yield
    plugins.REGISTRY.clear()
    plugins.REGISTRY.update(saved)
    embed.embedder.cache_clear()


def _declare(**kw):
    @plugins.extractor("colours", "v1", vectors={"colour_vec": 3}, **kw)
    def run(row, params, ctx):
        return [{"_vectors": {"colour_vec": [1, 0, 0]}}]


def test_text_and_image_queries_go_to_the_extractor():
    seen = []

    def query(value, kind, output):
        seen.append((value, kind, output))
        return {"red": [1, 0, 0]}.get(value, [0, 0, 1])

    _declare(query=query)
    e = embed.embedder("colour_vec")
    assert np.allclose(e.text(["red"], role="query"), [[1, 0, 0]])
    assert np.allclose(e.image([b"blue"]), [[0, 0, 1]])
    assert seen == [("red", "text", "colour_vec"), (b"blue", "image", "colour_vec")]


def test_without_query_a_text_search_is_refused_and_says_what_to_do():
    _declare()
    with pytest.raises(ValueError, match=r"colours@v1 .*query=fn"):
        embed.embedder("colour_vec")


def test_an_output_no_extractor_declares_is_unchanged():
    assert embed.embedder("nobody_declares_this").inner.name == "hash"
