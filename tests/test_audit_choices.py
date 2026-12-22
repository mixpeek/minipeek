"""The modelling-choice audit (docs/AUDIT-MODELLING-CHOICES.md): minipeek refuses or asks where it used to choose."""
import json

import pytest

from minipeek import defaults, embed, explore, llm


def test_a_model_named_for_another_provider_is_refused_not_swapped(monkeypatch):
    specs = defaults.get("llm.providers")
    own = next(n for n, s in specs.items() if s.get("only_own_models") and s.get("model_prefix"))
    monkeypatch.setenv("MINIPEEK_LLM", own)
    monkeypatch.delenv("MINIPEEK_LLM_MODEL", raising=False)
    for k in specs[own].get("keys") or []:
        monkeypatch.setenv(k, "test-key-not-used")
    with pytest.raises(llm.LLMUnavailable, match="is not a"):
        llm.generate("hello", model="some-other-providers-model")


def test_an_output_no_model_serves_raises_outside_hash_mode(monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "auto")
    with pytest.raises(ValueError, match="no model serves"):
        embed._embedder("no_such_output_v1")
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")  # asked for on purpose: the hashing embedder
    assert isinstance(embed._embedder("no_such_output_v1"), embed.HashEmbedder)


def test_explore_tries_only_the_moves_and_models_the_caller_allows():
    objs = {"audios": [{"file": "a.wav"}], "texts": [{"text": "a b c"}]}
    cfg = explore.baseline_config(objs)
    every = explore.neighbors(cfg, objs)
    assert {k for x in every for k in x if x.get(k) != cfg.get(k)} > {"audio"}
    only_audio = explore.neighbors(cfg, objs, {"moves": ["audio"]})
    assert only_audio and all({k for k in x if x.get(k) != cfg.get(k)} == {"audio"} for x in only_audio)
    assert explore.neighbors(cfg, objs, {"moves": ["text_model"], "text_models": []}) == []
    assert explore.parse_criteria(None)["audit_labels"] is False  # screening the caller's labels is opt-in


def test_explore_refuses_examples_with_no_answers_and_no_judge(home, tmp_path):
    import minipeek

    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "a.txt").write_text("a red sofa")
    with pytest.raises(ValueError, match="no answers"):
        explore.explore(minipeek.local(), "find sofas", str(tmp_path / "s"), examples=[{"query": "sofa", "expect": []}])


def test_any_prompt_can_be_replaced_by_the_caller(tmp_path, monkeypatch):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"judge": {"relevant": "MINE {query}"}}))
    monkeypatch.setenv("MINIPEEK_PROMPTS", str(f))
    assert defaults.prompt("judge.relevant", goal="g", criteria="c", query="q", candidates="x") == "MINE q"
    assert defaults.prompt("judge.grade", goal="g", criteria="c", query="q", candidates="x", scale="s").startswith("You grade")
