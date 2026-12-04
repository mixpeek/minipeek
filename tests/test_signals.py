"""Mixpeek signals (as its record stores them in a .mvs namespace) become explore's examples, by Mixpeek's rules."""

import json

from minipeek import mvs, signals


def _export(tmp_path):
    p = mvs.Plane(tmp_path / "export")
    p.create("ns_cloud")
    docs = [{"document_id": f"d{i}", "collection_id": "col_c", "source": f"note{i}.txt", "text": t}
            for i, t in enumerate(["sourdough bread", "a sleepy dog", "a rain jacket", "dog food"])]
    sig = [
        # interactions, as mxp_retriever_interactions records them; the query is joined from mxp_retriever_queries
        {"signal_type": "retriever_query", "execution_id": "e1", "query_text": "dogs"},
        {"signal_type": "retriever_interaction", "execution_id": "e1", "target_document_id": "d1", "interaction_type": ["click"]},
        {"signal_type": "retriever_interaction", "execution_id": "e1", "target_document_id": "d3", "interaction_type": ["purchase"]},
        {"signal_type": "retriever_interaction", "execution_id": "e1", "target_document_id": "d2", "interaction_type": ["view"]},
        # annotations, as mxp_document_annotations records them; two annotators, the later label wins per annotator
        {"signal_type": "document_annotation", "annotation_id": "a1", "target_document_id": "d0", "label": "relevant",
         "annotator_id": "u1", "occurred_at": "2026-12-01T00:00:00Z", "annotation_payload": {"query_input": {"query": "baking"}}},
        {"signal_type": "document_annotation", "annotation_id": "a2", "target_document_id": "d2", "label": "irrelevant",
         "annotator_id": "u1", "occurred_at": "2026-12-01T00:00:00Z", "annotation_payload": {"query_input": {"query": "baking"}}},
        {"signal_type": "audit_event", "action": "login"},
    ]
    ops = [("upsert", d["document_id"], {}, d) for d in docs] + [("upsert", f"s{i}", {}, s) for i, s in enumerate(sig)]
    p.commit("ns_cloud", ops)
    return tmp_path / "export"


def test_signals_from_a_mvs_export_follow_mixpeeks_rules(tmp_path):
    ex, rep = signals.from_mvs(_export(tmp_path))
    by_q = {e["query"]: e["expect"] for e in ex}
    assert by_q["dogs"] == ["note1.txt", "note3.txt"]  # click and purchase count; a view doesn't
    assert by_q["baking"] == ["note0.txt"]  # labelled relevant; d2 was judged irrelevant
    assert rep["interactions"] == 2 and rep["annotations"] == 2 and rep["unmapped_documents"] == 0


def test_min_interactions_and_min_sources(tmp_path):
    ex, _ = signals.from_mvs(_export(tmp_path), min_interactions=3)
    assert "dogs" not in {e["query"] for e in ex}  # two distinct documents, under 3
    ex, _ = signals.from_mvs(_export(tmp_path), min_sources=2)
    assert {e["query"]: e["expect"] for e in ex}["baking"] == []  # one annotator is not two


def test_explore_takes_the_export_as_examples(home, tmp_path):
    import minipeek
    from minipeek.explore import load_examples

    ex = load_examples(str(_export(tmp_path)), str(tmp_path))
    assert {e["query"] for e in ex} == {"dogs", "baking"}
    json.dumps(ex)


def test_collection_exports_side_by_side(tmp_path):
    """Mixpeek exports one collection per .mvs tar; unpacked into one root they read as one namespace's signals."""
    p = mvs.Plane(tmp_path / "plane")
    p.create("col_content")
    p.commit("col_content", [("upsert", f"d{i}", {}, {"document_id": f"d{i}", "source": f"note{i}.txt"}) for i in range(3)])
    p.create("col_signals")
    p.commit("col_signals", [
        ("upsert", "q1", {}, {"signal_type": "retriever_query", "execution_id": "e1", "query_text": "a sleepy dog"}),
        ("upsert", "i1", {}, {"signal_type": "retriever_interaction", "execution_id": "e1", "target_document_id": "d1",
                              "interaction_type": ["click"]}),
    ])
    ex, rep = signals.from_mvs(tmp_path / "plane")
    assert ex == [{"query": "a sleepy dog", "expect": ["note1.txt"]}] and rep["unmapped_documents"] == 0
