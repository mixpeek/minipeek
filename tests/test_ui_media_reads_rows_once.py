"""/ui/media decides what it may serve from a set built once per namespace change, so serving a page of
thumbnails reads the namespace's rows once, not once per file, and a write is seen by the next request."""
import pytest


class _CountingRow(dict):
    """A stored row that notes each time it is read: `visits` counts reads of a row after another row, so one
    pass over the namespace adds one per row, however many fields it looks at."""

    visits = 0
    _last: int | None = None

    def _note(self):
        if _CountingRow._last != id(self):
            _CountingRow.visits += 1
            _CountingRow._last = id(self)

    def get(self, *a, **kw):
        self._note()
        return super().get(*a, **kw)

    def __getitem__(self, k):
        self._note()
        return super().__getitem__(k)


def _setup(tmp_path, n_docs: int, name: str):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    st = Store()
    c = TestClient(create_app(st))
    assert c.post("/v1/namespaces", json={"namespace_name": name}).status_code in (200, 201)
    n = st.namespace(name)
    n.put("collections", {"collection_id": "col_p", "collection_name": "photos"})
    docs = []
    for i in range(n_docs):
        p = tmp_path / f"{name}-{i}.jpg"
        p.write_bytes(f"img{i}".encode())
        docs.append({"document_id": f"d{i}", "thumbnail_url": str(p)})
    n.write_rows("collections", "col_p", docs)
    return c, n, docs


def _count_row_reads(n) -> None:
    """Swap every row this namespace holds for one that counts reads (each row read once costs >= 1)."""
    n._sync()
    for g, rows in n._groups.items():
        n._groups[g] = [_CountingRow(r) for r in rows]
    _CountingRow.visits, _CountingRow._last = 0, None


@pytest.mark.parametrize("n_docs", [10, 200])
def test_a_page_of_thumbnails_reads_the_rows_once(home, tmp_path, n_docs):
    c, n, docs = _setup(tmp_path, n_docs, f"grid{n_docs}")
    _count_row_reads(n)
    page = [d["thumbnail_url"] for d in docs[:10]] * 6  # 60 thumbnails
    for ref in page:
        r = c.get("/ui/media", params={"ns": f"grid{n_docs}", "ref": ref})
        assert r.status_code == 200, r.text
    assert _CountingRow.visits == n_docs  # one pass over the rows for the whole page, not one per file
    for ref in page:
        assert c.get("/ui/media", params={"ns": f"grid{n_docs}", "ref": ref}).status_code == 200
    assert _CountingRow.visits == n_docs  # warm: serving reads no row at all


def test_a_write_is_seen_by_the_next_request(home, tmp_path):
    c, n, docs = _setup(tmp_path, 3, "edits")
    assert c.get("/ui/media", params={"ns": "edits", "ref": docs[0]["thumbnail_url"]}).status_code == 200
    added = tmp_path / "added.jpg"
    added.write_bytes(b"new")
    assert c.get("/ui/media", params={"ns": "edits", "ref": str(added)}).status_code == 404
    n.write_rows("collections", "col_p", [*docs[1:], {"document_id": "dn", "thumbnail_url": str(added)}])
    assert c.get("/ui/media", params={"ns": "edits", "ref": str(added)}).status_code == 200
    assert c.get("/ui/media", params={"ns": "edits", "ref": docs[0]["thumbnail_url"]}).status_code == 404


def test_a_deleted_collection_names_nothing(home, tmp_path):
    c, n, docs = _setup(tmp_path, 2, "gone")
    assert c.get("/ui/media", params={"ns": "gone", "ref": docs[0]["thumbnail_url"]}).status_code == 200
    n.delete("collections", "col_p")
    assert c.get("/ui/media", params={"ns": "gone", "ref": docs[0]["thumbnail_url"]}).status_code == 404
