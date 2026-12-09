"""The integrity guarantee (Ethan, 12-08): a namespace's digests survive its .mvs and Parquet round trips, and a
changed field, a changed vector or a missing document is named."""
from pathlib import Path

from minipeek import integrity
from minipeek.mvs_import import export
from minipeek.service import Service
from minipeek.sql import to_parquet

EX = Path(__file__).resolve().parents[1] / "examples"


def _ns(home):
    svc = Service()
    assert svc.apply_manifest((EX / "notes.manifest.yaml").read_text())["success"]
    return svc, svc.ns("notes-demo")


def test_mvs_round_trip_keeps_every_digest(home, tmp_path):
    svc, ns = _ns(home)
    want = integrity.of_namespace(ns)
    d = export(ns, svc.export_manifest(ns, seed=False), str(tmp_path / "mvs"))
    got = integrity.manifest(integrity.read_mvs(d))
    r = integrity.verify(want, got)
    assert r["ok"], r["differences"][:3]
    assert r["documents"] > 0


def test_parquet_round_trip_keeps_every_digest(home, tmp_path):
    svc, ns = _ns(home)
    want = integrity.of_namespace(ns)
    to_parquet(ns, tmp_path / "pq")
    r = integrity.verify(want, integrity.manifest(integrity.read_parquet(tmp_path / "pq")))
    assert r["ok"], r["differences"][:3]


def test_a_change_is_named(home):
    svc, ns = _ns(home)
    want = integrity.of_namespace(ns)
    name = next(iter(want["collections"]))
    rows = [dict(r) for r in ns.rows("collections", ns.find("collections", name)["collection_id"])]
    rows[0] = {**rows[0], "text": (rows[0].get("text") or "") + " changed"}
    k = next(iter(rows[1]["_vectors"]))
    rows[1] = {**rows[1], "_vectors": {k: [x + 0.001 for x in rows[1]["_vectors"][k]]}}
    got = integrity.manifest({name: rows[:-1]})
    r = integrity.verify(want, got)
    whats = {(d.get("document_id"), d["what"]) for d in r["differences"]}
    assert (rows[0]["document_id"], "fields differ") in whats
    assert (rows[1]["document_id"], "vectors differ") in whats
    assert any(w == "missing after import" for _d, w in whats)


def test_a_mvs_export_loads_into_minipeek_unchanged_and_searches(home, tmp_path):
    from minipeek.mvs_import import load_mvs

    svc, ns = _ns(home)
    want = integrity.of_namespace(ns)
    d = export(ns, svc.export_manifest(ns, seed=False), str(tmp_path / "mvs"))
    r = load_mvs(svc, d, "notes-loaded")
    assert sum(r["collections"].values()) == want["collections"][next(iter(want["collections"]))]["count"]
    got = integrity.of_namespace(svc.ns("notes-loaded"))
    v = integrity.verify(want, got)
    assert v["ok"], v["differences"][:3]
    hits = svc.execute(svc.ns("notes-loaded"), "search", {"inputs": {"query": "a lazy dog"}})["documents"]
    assert hits and hits[0].get("note_id")


def test_a_null_vector_column_is_no_vector():
    """Parquet keeps every vector column, null where a document has none (12-09 products proof: 25 documents of a
    collection with an optional vector read back as 'vectors differ')."""
    from minipeek import integrity

    a = {"document_id": "d1", "t": "x", "_vectors": {}}
    b = {"document_id": "d1", "t": "x", "_vectors": {"e5": None}}
    assert integrity.doc_digest(a) == integrity.doc_digest(b)
    c = {"document_id": "d1", "t": "x", "_vectors": {"e5": [0.1, 0.2]}}
    assert integrity.doc_digest(a) != integrity.doc_digest(c)


def test_media_locations_are_not_data():
    """A document's media location differs by side (a local file here, object storage on Mixpeek): 12-09 audio proof,
    76 documents 'fields differ' on source_video_url alone."""
    from minipeek import integrity

    a = {"document_id": "d1", "transcript": "hello", "source_video_url": "/tmp/x.wav"}
    b = {"document_id": "d1", "transcript": "hello", "source_video_url": None}
    assert integrity.doc_digest(a) == integrity.doc_digest(b)
    assert integrity.doc_digest(a) != integrity.doc_digest({**a, "transcript": "bye"})
