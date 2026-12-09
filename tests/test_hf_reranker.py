"""A manifest-declared Hub cross-encoder (extractors: source.huggingface, task: score) runs in the rerank stage, with
its prompt templates and the stage's relevance_criteria as the instruction."""
import sys
import types

from minipeek import embed, manifest


def test_declared_reranker_formats_pairs_and_scores(monkeypatch):
    seen = {}

    class FakeCE:
        def __init__(self, repo, revision=None, max_length=None):
            seen["init"] = (repo, revision, max_length)

        def predict(self, pairs, batch_size=16):
            seen["pairs"] = pairs
            return [0.9 if "match" in d else 0.1 for _, d in pairs]

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCE))
    out = manifest.declare_extractors([{"name": "qwen_rr", "version": "v1", "source": {"huggingface": {
        "repo": "org/reranker-seq-cls", "revision": "abc", "task": "score", "max_tokens": 1024,
        "prompt": {"query": "<I>: {instruction}\n<Q>: {query}\n", "document": "<D>: {document}<end>"}}}}])
    assert out == [("qwen_rr", "created", None)]
    r = embed.hf_reranker("qwen_rr_v1")
    assert r.score("q1", ["a match", "other"], instruction="same story") == [0.9, 0.1]
    assert seen["init"] == ("org/reranker-seq-cls", "abc", 1024)
    assert seen["pairs"][0] == ("<I>: same story\n<Q>: q1\n", "<D>: a match<end>")
    # no instruction: the default one
    r.score("q2", ["x"])
    assert seen["pairs"][-1][0].startswith(f"<I>: {embed.DEFAULT_INSTRUCTION}")
