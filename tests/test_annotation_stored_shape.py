"""mxp_document_annotations rows are stored under Mixpeek's record names (server/shared/collection/mxp_emit.py
annotation_signal_fields), so a .mvs of the collection holds the same rows on both hosts. The API shape is unchanged,
and rows stored under the API's names before this still read."""

from pathlib import Path

from minipeek import annotations, signal_store as ss
from minipeek.service import Service

EX = Path(__file__).resolve().parents[1] / "examples"

CLOUD_ONLY = {"annotator_id", "annotation_payload", "annotation_target", "annotation_created_at", "occurred_at",
              "occurred_at_ts"}
API_ONLY = {"actor_id", "payload", "target", "created_at", "updated_at"}


def _ns(home):
    svc = Service()
    assert svc.apply_manifest((EX / "notes.manifest.yaml").read_text())["success"]
    return svc.ns("notes-demo")


def _stored(ns):
    c = ss.collection(ns, ss.ANNOTATIONS)
    return ns.rows("collections", c["collection_id"])


def test_stored_row_uses_mixpeek_record_names(home):
    ns = _ns(home)
    [made] = annotations.create(ns, [{"document_id": "doc_1", "label": "relevant",
                                      "payload": {"query_input": {"query": "dogs"}},
                                      "target": {"rank": 2}, "metadata": {"reviewed": True}}])
    [row] = _stored(ns)
    assert CLOUD_ONLY <= set(row)
    assert not (API_ONLY & set(row))
    assert row["signal_type"] == "document_annotation"
    assert row["annotation_payload"] == {"query_input": {"query": "dogs"}}
    assert row["annotation_target"]["rank"] == 2
    assert isinstance(row["occurred_at_ts"], float)
    assert "confidence" not in row and "reasoning" not in row  # absent, as Mixpeek leaves them
    # the API answer is the same as before
    got = annotations.response(annotations.get_row(ns, made["annotation_id"]))
    assert got["payload"] == {"query_input": {"query": "dogs"}}
    assert got["document_id"] == "doc_1"
    assert got["created_at"] and got["updated_at"]


def test_edit_and_delete_keep_the_stored_shape(home):
    ns = _ns(home)
    a, b = annotations.create(ns, [{"document_id": "doc_1", "label": "relevant"},
                                   {"document_id": "doc_2", "label": "relevant"}])
    annotations.patch(ns, a["annotation_id"], {"label": "not_relevant"})
    annotations.delete(ns, b["annotation_id"])
    rows = _stored(ns)
    assert [r["annotation_id"] for r in rows] == [a["annotation_id"]]
    assert rows[0]["label"] == "not_relevant" and rows[0]["version"] == 2
    assert not (API_ONLY & set(rows[0]))


def test_a_row_stored_under_the_api_names_still_reads(home):
    ns = _ns(home)
    c = ss.collection(ns, ss.ANNOTATIONS)
    old = {"document_id": "ann_old", "annotation_id": "ann_old", "target_document_id": "doc_9", "label": "relevant",
           "payload": {"query_input": {"query": "cats"}}, "actor_id": "u1", "created_at": "2026-12-01T00:00:00+00:00",
           "updated_at": "2026-12-01T00:00:00+00:00", "version": 1, "signal_type": "document_annotation"}
    ns.upsert_rows("collections", c["collection_id"], [old], "document_id")
    got = annotations.response(annotations.get_row(ns, "ann_old"))
    assert got["payload"] == {"query_input": {"query": "cats"}}
    assert got["actor_id"] == "u1"
