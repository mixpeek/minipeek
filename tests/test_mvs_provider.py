import numpy as np
"""The local VectorStoreProvider (Mixpeek's storage port over minipeek's .mvs store, DESIGN.md step 3): its core
methods behave as Mixpeek's product code expects of any provider."""
import asyncio

import pytest

from minipeek.mvs_provider import LocalVectorStoreProvider, Point, VectorQuery
from minipeek.service import Service


def run(c):
    return asyncio.run(c)


def test_core_methods(home):
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: pv}]
buckets: [{name: b, namespace: pv, schema: {properties: {t: {type: string}}}}]
collections:
- {name: c1, namespace: pv, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
- {name: c2, namespace: pv, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
""")["success"]
    ns = svc.ns("pv")
    c1, c2 = (ns.get("collections", n)["collection_id"] for n in ("c1", "c2"))
    pv = LocalVectorStoreProvider(svc.store)
    pts = [Point(id="d1", vectors={"v": [1, 0, 0]}, payload={"collection_id": c1, "text": "red apple pie", "kind": "fruit", "n": 1}),
           Point(id="d2", vectors={"v": [0.9, 0.1, 0]}, payload={"collection_id": c1, "text": "green apple", "kind": "fruit", "n": 5}),
           Point(id="d3", vectors={"v": [0, 1, 0]}, payload={"collection_id": c2, "text": "blue car", "kind": "vehicle", "n": 12}),]
    assert run(pv.upsert(ns.id, pts, internal_id="org")).count == 3
    assert run(pv.namespace_exists(ns.id)) and run(pv.count(ns.id)) == 3
    assert run(pv.count(ns.id, filter_={"must": [{"key": "kind", "match": {"value": "fruit"}}]})) == 2
    got = run(pv.get_by_id(ns.id, "d3", with_vectors=True))
    assert got.id == "d3" and got.payload["collection_id"] == c2 and got.vectors["v"] == [0, 1, 0]
    assert [p.id for p in run(pv.get_many(ns.id, ["d3", "nope", "d1"]))] == ["d3", "d1"]
    r = run(pv.search_dense(ns.id, "v", [1, 0, 0], top_k=2))
    assert [p.id for p in r.results] == ["d1", "d2"] and abs(r.results[0].score - 1.0) < 1e-6 and r.total == 3
    r = run(pv.search_dense(ns.id, "v", [1, 0, 0], top_k=5, filter_={"must": [{"key": "collection_id", "match": {"value": c2}}]}))
    assert [p.id for p in r.results] == ["d3"]
    assert [p.id for p in run(pv.search_bm25(ns.id, "text", "apple", top_k=5)).results][:2] in (["d1", "d2"], ["d2", "d1"])
    h = run(pv.hybrid_search(ns.id, [VectorQuery("v", [1, 0, 0]), VectorQuery("v", [0, 1, 0])], top_k=3))
    assert {p.id for p in h.results} == {"d1", "d2", "d3"}
    s = run(pv.scroll(ns.id, sort={"document_id": "desc"}, limit=2))
    assert [d["document_id"] for d in s.documents] == ["d3", "d2"] and s.next_cursor == "2"
    assert {(f.value, f.count) for f in run(pv.facet(ns.id, "kind"))} == {("fruit", 2), ("vehicle", 1)}
    g = run(pv.scroll_grouped(ns.id, group_by={"field": "kind", "limit_per_group": 1,
                                               "sort_within_group": {"document_id": "desc"}}))
    assert [(x.key, x.count, [d["id"] for d in x.documents]) for x in g.groups] == [("fruit", 2, ["d2"]), ("vehicle", 1, ["d3"])]
    assert g.total_groups == 2
    agg = run(pv.aggregate(ns.id, aggregations=[{"type": "terms", "field": "kind"}, {"type": "count", "field": None},
                                                  {"type": "stats", "field": "n"}, {"type": "histogram", "field": "n", "interval": 5}]))
    a = agg.aggregations
    assert a["count"] == 3 and a["terms_kind"] == [{"value": "fruit", "count": 2}, {"value": "vehicle", "count": 1}]
    assert a["stats_n"] == {"count": 3, "min": 1.0, "max": 12.0, "avg": 6.0, "sum": 18.0}
    assert a["histogram_n"] == [{"bucket": 0, "count": 1}, {"bucket": 5, "count": 1}, {"bucket": 10, "count": 1}]
    with pytest.raises(NotImplementedError, match="date_histogram"):
        run(pv.aggregate(ns.id, aggregations=[{"type": "date_histogram", "field": "n"}]))
    with pytest.raises(NotImplementedError, match="aggregations"):
        run(pv.scroll_grouped(ns.id, group_by={"field": "kind"}, aggregations=[{"type": "count", "field": "kind"}]))
    cl = run(pv.cluster_vectors(ns.id, vector_field="v", k=2, max_iterations=20))
    groups = sorted(sorted(c.member_ids) for c in cl.clusters)
    assert groups == [["d1", "d2"], ["d3"]] and sum(c.size for c in cl.clusters) == 3
    assert len(run(pv.cluster_vectors(ns.id, vector_field="v", k=5)).clusters) == 3  # fewer vectors than k
    run(pv.upsert(ns.id, [Point(id="m1", payload={"collection_id": c2, "kind": "x"},
                                sparse_vectors={"sp": {"indices": [1, 5], "values": [1.0, 2.0]}},
                                multi_vectors={"mv": [[1, 0], [0, 1]]}),
                          Point(id="m2", payload={"collection_id": c2, "kind": "x"},
                                sparse_vectors={"sp": {"indices": [5, 9], "values": [0.5, 3.0]}},
                                multi_vectors={"mv": [[1, 1]]})]))
    sp = run(pv.search_sparse(ns.id, "sp", [1, 5], [1.0, 1.0]))
    assert [(p.id, p.score) for p in sp.results] == [("m1", 3.0), ("m2", 0.5)]
    mv = run(pv.search_multi(ns.id, "mv", [[1, 0], [0, 1]]))
    assert [p.id for p in mv.results] == ["m1", "m2"] and abs(mv.results[0].score - 2.0) < 1e-6
    assert abs(mv.results[1].score - 2 * 0.70710678) < 1e-5
    assert [p.id for p in run(pv.search_multi(ns.id, "mv", [[1, 0]], candidate_ids=["m2"])).results] == ["m2"]
    assert "_sparse" not in run(pv.get_by_id(ns.id, "m1")).payload
    # stored as the format's own Sparse and Multi vectors, not payload keys: the format's reader sees them as vectors
    from minipeek import fmt

    theirs = fmt.lib().open(svc.store.root / "mvs").namespace(ns.id).documents()
    m1 = next(d for d in theirs.values() if d["payload"].get("document_id") == "m1")
    assert set(m1["vectors"]) == {"sp", "mv"} and not {"_sparse", "_multi"} & set(m1["payload"])
    assert np.asarray(m1["vectors"]["mv"]).shape == (2, 2) and list(m1["vectors"]["sp"]["indices"]) == [1, 5]
    assert run(pv.delete(ns.id, ["m1", "m2"])) == 2
    import time as _t
    from datetime import datetime, timezone

    before = datetime.now(timezone.utc).isoformat()
    _t.sleep(0.01)
    run(pv.update_payload(ns.id, "d1", {"kind": "changed"}))
    v = run(pv.get_document_versions(ns.id, "d1"))
    assert len(v) >= 2 and v[-1].version == len(v) and "kind" in v[-1].changed_fields
    assert run(pv.get_by_id(ns.id, "d1")).payload["kind"] == "changed"
    assert run(pv.restore_document_version(ns.id, "d1", len(v) - 1))
    assert run(pv.get_by_id(ns.id, "d1")).payload["kind"] == "fruit"
    past = run(pv.search_at_timestamp(ns.id, vector=[1, 0, 0], timestamp=before, top_k=1))
    assert past.results[0].id == "d1" and past.results[0].payload["kind"] == "fruit"
    assert run(pv.evict(ns.id)) and run(pv.count(ns.id)) == 3  # reloaded from its files
    assert run(pv.get_index_suggestions(ns.id)) == []
    assert run(pv.clone_namespace(ns.id, "pv-copy", include_vectors=False))
    assert run(pv.count("pv-copy")) == 3 and run(pv.get_by_id("pv-copy", "d1", with_vectors=True)).vectors == {}
    assert run(pv.get_by_id(ns.id, "d1", with_vectors=True)).vectors["v"] == [1, 0, 0]  # the source is untouched
    with pytest.raises(ValueError, match="already exists"):
        run(pv.clone_namespace(ns.id, "pv-copy"))
    fruit = {"must": [{"key": "kind", "match": {"value": "fruit"}}]}
    b = run(pv.batch_update(ns.id, filter_=fruit, operations=[{"op": "$inc", "field": "n", "value": 1},
                                                               {"op": "$addToSet", "field": "tags", "value": "ripe"}]))
    assert (b.matched, b.modified) == (2, 2) and run(pv.get_by_id(ns.id, "d1")).payload["n"] == 2.0
    e = run(pv.enrich(ns.id, filter_=fruit, set_fields={"tags": ["ripe"]}))
    assert (e.matched, e.modified, e.already_tagged) == (2, 0, 2)
    assert run(pv.create_payload_index(ns.id, "kind", "keyword")) and run(pv.drop_text_index(ns.id, "text"))
    assert run(pv.update_payload(ns.id, "d2", {"kind": "veg"})) and run(pv.get_by_id(ns.id, "d2")).payload["kind"] == "veg"
    assert run(pv.delete_by_filter(ns.id, {"must": [{"key": "kind", "match": {"value": "veg"}}]})) == 1
    assert run(pv.delete(ns.id, ["d3"])) == 1 and run(pv.count(ns.id)) == 1
    # the documents are minipeek's own: the API reads what the provider wrote
    assert [d["document_id"] for d in svc.list_documents(ns, "c1", {})["results"]] == ["d1"]
    run(pv.upsert(ns.id, [Point(id="t0", payload={"collection_id": c2}),
                          Point(id="t1", payload={"collection_id": c2, "parent_document_id": "t0"}),
                          Point(id="t2", payload={"collection_id": c2, "parent_document_id": "t1", "hide": True}),
                          Point(id="t3", payload={"collection_id": c2, "parent_document_id": "t0"})]))
    tr = run(pv.tree_traversal(ns.id, root_id="t0"))
    assert tr.root.document_id == "t0" and sorted(c.document_id for c in tr.root.children) == ["t1", "t3"]
    assert tr.depth_reached == 2 and tr.nodes_visited == 4
    cut = run(pv.tree_traversal(ns.id, root_id="t0", filter_expr={"must_not": [{"key": "hide", "match": {"value": True}}]}))
    assert cut.depth_reached == 1 and cut.nodes_visited == 3 and not [c for c in cut.root.children if c.document_id == "t1"][0].children
    assert run(pv.tree_traversal(ns.id, root_id="t0", max_depth=0)).root.children == []
    with pytest.raises(NotImplementedError, match="interval_join"):
        run(pv.interval_join(ns.id))


def test_mixpeeks_feature_search_stage_runs_on_the_local_provider():
    """Design step 3's proof: Mixpeek's FeatureSearchStage through Mixpeek's MVSRetrieverAdapter over this provider,
    run in Mixpeek's server environment (skipped without a Mixpeek checkout and its venv)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "mvs" / "providers" / "retriever_adapter.py").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "feature_search_on_local_provider.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MIXPEEK_REPO": str(repo)})
    if not p.stdout.strip():
        if ("ModuleNotFoundError" in p.stderr or "ImportError" in p.stderr) and str(repo) in p.stderr.splitlines()[-2]:
            pytest.skip(f"Mixpeek's tree at {repo} does not import (a working tree mid-edit?): {p.stderr.strip().splitlines()[-1]}")
        raise AssertionError(p.stderr[-1500:])
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["ok"] and out["payload_hydrated"] and out["ranked"][0][0] == "d_dog", (out, p.stderr[-800:])
    assert "search_dense" in out["provider_calls"] and "get_many" in out["provider_calls"]


def test_hub_extractor_index_is_named_as_mixpeek_names_it():
    """A source.huggingface extractor writes the index Mixpeek names after the imported model (12-09 proof: a retriever
    naming <extractor>@v1/embedding was refused on Cloud). Both expected names are ones Mixpeek wrote or documents."""
    from minipeek.plugins import cloud_index_name

    assert cloud_index_name("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a") == \
        "hf_baai_bge_small_en_v1_5_5c38ec7c_1_0_0"
    assert cloud_index_name("google/siglip2-so400m-patch14-384", "3f1c2a9b") == \
        "hf_google_siglip2_so400m_patch14_384_3f1c2a9b_1_0_0"
    long = cloud_index_name("org/" + "x" * 80, "abcdef1234")
    assert len(long) <= 64 + len("_1_0_0") and long.endswith("_abcdef12_1_0_0")


def test_transform_stages_match_mixpeeks_own_code():
    """Design step 4: each transform stage run by minipeek and by Mixpeek's stage class (minipeek.shared_core) on the
    same documents gives the same documents in the same order (skipped without a Mixpeek checkout and its venv)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "shared" / "retrievers" / "stages" / "registry.py").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "stage_parity.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MINIPEEK_MIXPEEK_REPO": str(repo)})
    out = json.loads(p.stdout.strip().splitlines()[-1])
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    bad = {k: v for k, v in out["stages"].items() if not v.get("equal")}
    assert not bad, bad


def test_a_retriever_routes_a_stage_through_mixpeeks_code():
    """MINIPEEK_SHARED_STAGES=score_threshold: minipeek's retriever execute runs that stage through Mixpeek's class,
    in a process of its own under Mixpeek's server venv (skipped without a Mixpeek checkout)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "shared" / "retrievers" / "stages" / "registry.py").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "route_stage.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MINIPEEK_MIXPEEK_REPO": str(repo)})
    out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": p.stderr[-1500:]}
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    assert out.get("titles") == ["x3", "x4", "x5"], out


def test_point_ids_are_mixpeeks():
    """Mixpeek's store keys a document by uuid5(NAMESPACE_DNS, document_id) (its .mvs export keyed d1 this way) and a
    namespace-scoped form; the provider answers a caller that names documents by either."""
    from minipeek.mvs_provider import point_ids

    unscoped, scoped = point_ids("ns_abc", "d1")
    assert unscoped == "a40a7e57-4c4d-51b7-9e3e-a7b972231f5c" and scoped == "27118b26-911d-5791-9624-079ccc6b57b6"


def test_mixpeeks_maxsim_stage_ranks_over_the_local_provider():
    """Mixpeek's MaxSim sort stage reads token vectors through search_multi by Mixpeek's point ids; its order over
    minipeek's store equals MaxSim computed directly (skipped without a Mixpeek checkout and its venv)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo = Path(os.environ.get("MIXPEEK_REPO", Path.home() / "Dev" / "mixpeek"))
    py = Path(os.environ.get("MIXPEEK_PYTHON") or repo / "server" / ".venv" / "bin" / "python")
    if not py.exists():
        py = Path.home() / "Dev" / "mixpeek" / "server" / ".venv" / "bin" / "python"
    if not (py.exists() and (repo / "server" / "shared" / "retrievers" / "stages" / "sort" / "maxsim").exists()):
        pytest.skip("needs a Mixpeek checkout and its server venv (MIXPEEK_REPO, MIXPEEK_PYTHON)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "shared_core" / "maxsim_on_local_provider.py"
    p = subprocess.run([str(py), str(script)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "MINIPEEK_MIXPEEK_REPO": str(repo)})
    out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"error": p.stderr[-1500:]}
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    assert out.get("ok"), out
