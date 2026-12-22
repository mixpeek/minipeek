"""Every vector kind the MVS format defines (read from the pinned mvs-format package: its STRUCTURES list when it
publishes one, else the kinds its codec decodes) is written through minipeek's store, read back by the format's own
reader as that kind (never as payload), and searched through a minipeek retriever. A kind the format gains fails here
by name until minipeek handles it or NOT_YET says why; an entry in NOT_YET that now passes fails too."""
import numpy as np
import pytest

from minipeek import fmt

# kind -> (the value written for three documents, a query, the order expected)
CASES = {
    "Dense": ([[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1]], {"input_mode": "vector", "value": [1, 0, 0]}, ["d0", "d1", "d2"]),
    "Multi": ([[[1, 0], [0, 1]], [[1, 0], [1, 0]], [[0, 1], [0, 1]]],
              {"input_mode": "vector", "value": [[1, 0], [0, 1]]}, ["d0", "d1", "d2"]),
    "Sparse": ([{"indices": [1, 7], "values": [2.0, 1.0]}, {"indices": [7], "values": [1.5]}, {"indices": [3], "values": [9.0]}],
               {"input_mode": "vector", "value": {"indices": [1, 7], "values": [1.0, 1.0]}}, ["d0", "d1"]),
}
NOT_YET: dict[str, str] = {}


def _cases() -> dict:
    """kind -> ({doc id: value}, query value, expected ids): the format's own fixtures (STRUCTURES, mvs-format 0.2.1
    and later), else the cases above for an older release."""
    got = {s.get("wal_kind") or s.get("name"): (s["fixture"]["docs"], s["fixture"]["query"], s["fixture"]["expected"])
           for s in fmt.structures() if s.get("fixture")}
    return got or {k: ({f"d{i}": v for i, v in enumerate(vals)}, q["value"], want) for k, (vals, q, want) in CASES.items()}


def _home(home):
    import minipeek

    svc = minipeek.local()
    ns = svc.store.create_namespace({"namespace_name": "kinds"})
    return svc, ns


@pytest.mark.parametrize("kind", fmt.vector_kinds())
def test_each_kind_round_trips_through_the_format_and_is_searchable(kind, home):
    if kind in NOT_YET:
        pytest.xfail(NOT_YET[kind])
    cases = _cases()
    assert kind in cases, f"mvs-format defines the vector kind {kind!r}, which minipeek neither handles nor lists in NOT_YET"
    docs, qv, want = cases[kind]
    svc, ns = _home(home)
    c = ns.put("collections", {"collection_name": "k"})
    ns.write_rows("collections", c["collection_id"],
                  [{"document_id": d, "collection_id": c["collection_id"], "_vectors": {"f": v}} for d, v in docs.items()])
    theirs = fmt.lib().open(svc.store.root / "mvs").namespace(ns.id).documents()
    query = {"input_mode": "vector", "value": qv}
    for d, v in docs.items():
        doc = theirs[d]
        assert "f" in doc["vectors"] and "f" not in doc["payload"], f"{kind}: not stored as the format's vector"
        got = doc["vectors"]["f"]
        if kind == "Sparse":
            assert list(got["indices"]) == v["indices"] and np.allclose(got["values"], v["values"])
        else:
            assert np.allclose(np.asarray(got), np.asarray(v, dtype=np.float32))
    out = svc.execute_adhoc(svc.store.namespaces()[[n.id for n in svc.store.namespaces()].index(ns.id)],
                            {"collections": ["k"], "stages": [{"stage_name": "s", "stage_id": "feature_search", "parameters": {
                                "searches": [{"feature_uri": "f", "query": query, "top_k": 10}]}}]})
    assert [d["document_id"] for d in out["documents"]] == want


def test_not_yet_lists_only_kinds_the_format_has():
    assert set(NOT_YET) <= set(fmt.vector_kinds())


def test_minipeek_loads_the_format_under_its_own_name_even_when_another_mvs_is_importable(tmp_path, monkeypatch):
    import sys

    fake = tmp_path / "mvs"
    fake.mkdir()
    (fake / "__init__.py").write_text("SERVER = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "mvs", raising=False)
    import mvs  # Mixpeek's server package stands here

    assert getattr(mvs, "SERVER", False)
    assert fmt.lib().open and fmt.wal().encode_commit


def test_writing_loads_only_the_codec():
    """A process that writes and reads its own namespaces loads the format's codec, not its reader and connectors (the
    whole package added about 3 MB to the benchmark's peak)."""
    import subprocess
    import sys

    code = ("import sys, minipeek.store; "
            "print(sorted(m for m in sys.modules if m.startswith('mvs_format')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "['mvs_format.wal']", out


def test_maxsim_is_the_formats_scorer_when_the_release_has_it():
    """minipeek's MaxSim (feature_search on a multi field, search_multi, maxsim_rerank) is fmt.maxsim: the format's
    shard-exact scorer when installed, else a numpy sum within float32 rounding of it."""
    rng = np.random.default_rng(3)
    q, d = rng.standard_normal((4, 19)).astype(np.float32), rng.standard_normal((7, 19)).astype(np.float32)
    d[2] = 0
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    dn = np.where(np.linalg.norm(d, axis=1, keepdims=True) == 0, 0, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30))
    assert abs(fmt.maxsim(q, d) - float((qn @ dn.T).max(axis=1).sum())) < 1e-5
    mv = fmt.multivec()
    if mv is not None:
        assert fmt.maxsim(q, d) == mv.maxsim(q, d)
