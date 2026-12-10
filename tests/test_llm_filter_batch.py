"""llm_filter batch mode: one local-model call over every candidate, criteria as the system prompt, the candidates
listed by candidate_template inside user_template, and the ids the model names kept in order (a customer's
verifier, mxp-presales 12-10; checked against their own run: 20 of 20 prompts confirmed the same ids)."""
import types

import pytest

from minipeek import llm, stages_all


def test_one_call_keeps_the_named_ids(monkeypatch):
    seen = {}

    def fake(model, system, user, max_tokens=256, temperature=0.0):
        seen.update(model=model, system=system, user=user, max_tokens=max_tokens)
        return 'Sure: {"ids": ["mickey", "nope"]}'
    monkeypatch.setattr(llm, "mlx_chat", fake)
    docs = [{"document_id": "d1", "entity_id": "mickey", "name": "Mickey"}, {"document_id": "d2", "entity_id": "elsa", "name": "Elsa"}]
    p = {"batch": True, "provider": "mlx", "model_name": "local/qwen", "criteria": "Check IP.", "id_field": "entity_id",
         "candidate_template": "- {{ DOC.entity_id }}: {{ DOC.name }}",
         "user_template": "Prompt: {{ INPUT.query[:5] }}\n\nCandidates:\n{{ CANDIDATES }}"}
    out = stages_all.llm_filter(docs, p, types.SimpleNamespace(inputs={"query": "a mouse in red shorts"}, meta={}))
    assert [d["entity_id"] for d in out] == ["mickey"]
    assert seen["system"] == "Check IP." and seen["user"] == "Prompt: a mou\n\nCandidates:\n- mickey: Mickey\n- elsa: Elsa"
    assert seen["max_tokens"] == 60
    with pytest.raises(stages_all.StageError):
        stages_all.llm_filter(docs, {**p, "provider": "openai"}, types.SimpleNamespace(inputs={}, meta={}))
