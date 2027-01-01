"""traverse_edge lineage mode collapses sibling hits on the document they were derived from.

A shot found in frames and in shot_text is one result, and with collapse_score
sum_per_search it scores both searches once each. Two shots of one video stay
separate: before this, lineage mode matched on root_object_id and folded every
shot of a video into the first. Mixpeek's rule: LINEAGE-COLLAPSE-SCORE-SPEC.md.
"""

import json
from pathlib import Path

import pytest

from minipeek import catalog
from minipeek.stages import STAGES, Ctx, StageError, render

FIX = json.loads((Path(__file__).parent / "fixtures" / "lineage_collapse_score.json").read_text())


class Ns:
    def __init__(self, docs):
        self.docs = docs

    def find(self, kind, ident):
        return {"collection_id": ident} if kind == "collections" and ident == "shots" else None

    def rows(self, kind, cid):
        return [d for d in self.docs if d["collection_id"] == cid]

    def all_documents(self):
        return self.docs


def _hits():
    out = []
    for h in FIX["hits"]:
        out.append({"document_id": h["document_id"], "collection_id": h["collection_id"], "root_object_id": "V",
                    "score": h["contribution"],
                    "_internal": {"lineage": {"source_document_id": h["source_document_id"]},
                                  "retrieval": {"attribution": {f"search_{h['search']}": h["contribution"]}}}})
    return out


def _run(params, hits=None):
    hits = _hits() if hits is None else hits
    ctx = Ctx(Ns(FIX["shots"] + hits), {}, {}, [])
    ctx.first = False
    p = render(catalog.resolve("traverse_edge", {"follow": "lineage", "target_collection_id": "shots", **params}), {})
    return STAGES["traverse_edge"]([dict(h) for h in hits], p, ctx)


@pytest.mark.parametrize("mode", ["best", "sum_per_search"])
def test_the_worked_example_scores_each_shot_once_and_keeps_shots_apart(mode):
    out = _run({"collapse_score": mode, "include_evidence": True})
    assert [[d["document_id"], round(d["score"], 6)] for d in out] == FIX["expected"][mode]
    assert [e["document_id"] for e in out[0]["_evidence"]] == ["F1", "T1", "F3"]


def test_the_default_is_best():
    assert [d["document_id"] for d in _run({})] == ["S1", "S2"]
    assert round(_run({})[0]["score"], 6) == FIX["expected"]["best"][0][1]


def test_a_member_without_attribution_keeps_the_better_of_best_and_the_sum():
    hits = _hits()
    hits[1]["_internal"].pop("retrieval")  # T1 carries no entries
    hits[1]["score"] = 0.05
    out = _run({"collapse_score": "sum_per_search"}, hits)
    assert out[0]["document_id"] == "S1" and round(out[0]["score"], 6) == 0.05


def test_a_hit_with_no_recorded_source_is_dropped():
    hits = _hits()
    hits[2]["_internal"]["lineage"] = {}
    assert [d["document_id"] for d in _run({}, hits)] == ["S1"]


def test_collapse_score_is_refused_outside_lineage():
    ctx = Ctx(Ns(FIX["shots"]), {}, {}, [])
    with pytest.raises(StageError, match="'lineage' only"):
        STAGES["traverse_edge"]([], {"follow": "overlap", "target_collection_id": "shots",
                                     "collapse_score": "sum_per_search"}, ctx)
