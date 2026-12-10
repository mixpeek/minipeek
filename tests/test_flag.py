"""minipeek.flag: teachers, consensus, the cross-validated flag, and its deployment as json_transform plus
score_threshold (docs/TRAINING.md). Synthetic data; the customer's acceptance numbers are checked on local data only."""
import types

import numpy as np

from minipeek import flag
from minipeek.stages_all import json_transform, score_threshold


def test_gate_and_consensus():
    gold = {"a": {"v1"}, "b": {"v2"}, "c": set()}
    good = {"a": {"best": "v1", "relevant": ["v1"]}, "b": {"best": "v2", "relevant": []}, "c": {"best": None}}
    bad = {"a": {"best": None}, "b": {"best": None}, "c": {"best": None}}
    assert flag.gate_teacher(good, gold)["passed"] and not flag.gate_teacher(bad, gold)["passed"]
    t2 = {"a": {"best": "v3", "relevant": ["v4"]}, "b": {"best": None}, "c": {"best": None}}
    c = flag.consensus({"x": good, "y": t2}, ["a", "b", "c"])
    assert c["labels"] == {"a": {"v1", "v3", "v4"}, "b": {"v2"}, "c": set()} and c["disagreements"] == ["b"]


def test_features_read_taxonomy_assignments():
    doc = {"_internal": {"_taxonomy_rank_assignments": [{"id": "v1", "score": 0.9}, {"id": "v2", "score": 0.5}],
                         "_taxonomy_sp_assignments": [{"id": "v1", "score": 0.7}, {"id": "v3", "score": 0.6}],
                         "_taxonomy_rr_assignments": [{"id": "v2", "score": 0.8}, {"id": "v1", "score": 0.3}]},
           "iab": {"t1": 1}}
    f = flag.features(doc, "rank", ["sp"], ["rr"], ["iab.t1"])
    assert f["rank.top"] == 0.9 and abs(f["rank.gap2"] - 0.4) < 1e-9
    assert f["sp.agrees"] == 1.0 and f["agree_count"] == 1 and f["sp.top_minus_max"] == 0.0
    assert f["rr.max"] == 0.8 and f["rr.top"] == 0.3 and f["iab.t1"] == 1.0


def test_cv_fit_and_deployed_stages_agree():
    rng = np.random.default_rng(0)
    n = 60
    match = np.arange(n) % 3 != 0
    hit = match & (rng.random(n) < 0.8)
    docs = []
    for i in range(n):
        top = rng.normal(0.5, 0.1) + 0.3 * hit[i]
        rank = [{"id": "v0", "score": top}] + [{"id": f"v{j}", "score": top - 0.05 * j - rng.random() * 0.02} for j in range(1, 12)]
        sp = [{"id": "v0" if rng.random() < 0.5 else "v9", "score": 0.6}, {"id": "v3", "score": None}]
        rr = [{"id": "v2", "score": float(rng.random())}, {"id": "v0", "score": float(rng.random())}]
        docs.append({"document_id": f"d{i}", "iab": {"t1": int(rng.random() < 0.5)},
                     "_internal": {"_taxonomy_rank_assignments": rank, "_taxonomy_sp_assignments": sp,
                                   "_taxonomy_rr_assignments": rr}})
    spec = {"rank": "rank", "signals": ["sp"], "rerankers": ["rr"], "fields": ["iab.t1"]}
    feats = [flag.features(d, **spec) for d in docs]
    names = list(feats[0])
    X = np.array([[f[k] for k in names] for f in feats])
    cv = flag.cross_validate(X, {"t": (hit, match)}, "t", reps=5)
    base = flag.cross_validate(None, {"t": (hit, match)}, "t", reps=5, raw=X[:, names.index("rr.max")])
    assert cv["t"]["pass_rate"] > base["t"]["pass_rate"]
    m = flag.fit(X, names, hit, match, spec=spec)
    st = flag.stages(m)
    ctx = types.SimpleNamespace(inputs={})
    out = json_transform(docs, st[0]["parameters"], ctx)
    z = m["intercept"] + ((X - np.array(m["mean"])) / np.array(m["sd"])) @ np.array(m["weights"])
    assert np.allclose([d["p_match"] for d in out], 1 / (1 + np.exp(-z)), atol=1e-9)
    assert out[0]["document_id"] == "d0" and "_internal" in out[0]
    kept = score_threshold(out, st[1]["parameters"], ctx)
    assert {d["document_id"] for d in kept} == {f"d{i}" for i in range(n) if 1 / (1 + np.exp(-z[i])) >= m["cutoff"]}


def test_teacher_label_caches_and_drops_invented_ids(tmp_path):
    from minipeek import teachers

    seen = []

    def fake(p):
        seen.append(p)
        return {"best": "c1", "relevant": ["c1", "made-up"]}

    items = [{"id": "q1", "query": "a story", "candidates": [("c1", teachers.candidate_text(
        {"title": "T", "description": "D", "transcription": "one two three"})), ("c2", "x")]}]
    got = teachers.label(items, "fake:m", tmp_path / "t.jsonl", "same story", ask=fake, log=None)
    assert got["q1"]["best"] == "c1" and got["q1"]["relevant"] == ["c1"]
    assert "speech: one two three" in seen[0] and "same story" in seen[0]
    teachers.label(items, "fake:m", tmp_path / "t.jsonl", "same story", ask=fake, log=None)
    assert len(seen) == 1  # resumed from the cache


def test_train_flag_cli_runs_and_records(home, tmp_path, capsys):
    import json

    from minipeek import cli
    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: fl}]
buckets: [{name: a, namespace: fl, schema: {properties: {text: {type: text}}}}]
collections: [{name: arts, namespace: fl, source: {type: bucket, bucket: a},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}]
""")["success"]
    ns = svc.ns("fl")
    cid = ns.get("collections", "arts")["collection_id"]
    rng = np.random.default_rng(1)
    rows, gold, t1, t2 = [], {}, {}, {}
    for i in range(40):
        match = i % 3 != 0
        top = 0.5 + 0.3 * match + rng.normal(0, 0.05)
        rows.append({"document_id": f"q{i}", "collection_id": cid, "r_vids": [f"v{i}", "vx"], "s_vids": [f"v{i}" if match else "vy"],
                     "_internal": {"_taxonomy_r_assignments": [{"id": "d1", "score": top}, {"id": "d2", "score": top - 0.1}],
                                   "_taxonomy_s_assignments": [{"id": "e1", "score": 0.6}]}})
        ans = {"id": f"q{i}", "best": f"v{i}" if match else None, "relevant": [f"v{i}"] if match else []}
        t1[f"q{i}"] = t2[f"q{i}"] = ans
        if i < 12:
            gold[f"q{i}"] = [f"v{i}"] if match else []
    ns.write_rows("collections", cid, rows)
    for n, t in (("t1", t1), ("t2", t2)):
        (tmp_path / f"{n}.jsonl").write_text("".join(json.dumps(a) + "\n" for a in t.values()))
    (tmp_path / "gold.json").write_text(json.dumps(gold))
    rc = cli.main(["train", "fl", "arts", "--flag", "--rank", "r", "--signals", "s", "--keys", "{prefix}_vids",
                   "--teacher", f"t1={tmp_path / 't1.jsonl'}", "--teacher", f"t2={tmp_path / 't2.jsonl'}",
                   "--gold", str(tmp_path / "gold.json"), "--min-overlap", "0"])  # a small gold: judge on what overlaps
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["gates"]["t1"]["passed"] and out["cv"]["consensus"]["pass_rate"] >= 0.9
    assert out["stages"][0]["stage_id"] == "json_transform" and set(out["cutoff_cv"]) == {"mean", "sd", "min", "max"}
    assert out["model"]["spec"]["keys"] == "{prefix}_vids" and "s.agrees" in out["features"]
    assert ns.find("collections", "mxp_training_runs") is not None
    # a JSON map names each taxonomy's key field (mxp-presales G12), with the same result
    rc = cli.main(["train", "fl", "arts", "--flag", "--rank", "r", "--signals", "s",
                   "--keys", json.dumps({"r": "r_vids", "s": "s_vids"}),
                   "--teacher", f"t1={tmp_path / 't1.jsonl'}", "--teacher", f"t2={tmp_path / 't2.jsonl'}",
                   "--gold", str(tmp_path / "gold.json"), "--min-overlap", "0"])
    mapped = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and mapped["model"]["spec"]["keys"] == {"r": "r_vids", "s": "s_vids"}
    assert mapped["cv"]["consensus"] == out["cv"]["consensus"]
    # R9: the same run from one spec file; a flag given on the command line wins over the file
    import yaml

    spec = tmp_path / "train.yaml"
    spec.write_text(yaml.safe_dump({"flag": True, "rank": "r", "signals": ["s"], "keys": {"r": "r_vids", "s": "s_vids"},
                                    "teacher": [f"t1={tmp_path / 't1.jsonl'}", f"t2={tmp_path / 't2.jsonl'}"],
                                    "gold": str(tmp_path / "gold.json"), "min_overlap": 5}))
    rc = cli.main(["train", "fl", "arts", "--spec", str(spec), "--min-overlap", "0"])
    from_spec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and from_spec["cv"]["consensus"] == out["cv"]["consensus"] and from_spec["gates"]["t1"]["passed"]


def test_oof_student_never_scores_a_query_it_trained_on():
    from minipeek import train

    n = 24
    queries = [{"id": f"q{i}", "query": f"query {i}", "candidates": [(f"c{i}", f"text {i}"), ("cx", "other")]} for i in range(n)]
    teachers = {"a": {f"q{i}": {"best": f"c{i}" if i % 2 else None, "relevant": [f"c{i}"] if i % 2 else []} for i in range(n)},
                "b": {f"q{i}": {"best": f"c{i}" if i % 4 == 1 else None, "relevant": []} for i in range(n)}}
    assert train.student_target(teachers, "q1", "c1") == 1.0 and train.student_target(teachers, "q3", "c3") == 0.5
    trained_on = []

    def trainer(pairs):
        seen = {p[0] for p in pairs}
        trained_on.append(seen)
        memo = {p[0]: p[2] for p in pairs if p[1].startswith("text")}
        return lambda qd: [(1.0 if q in seen else -1.0) + memo.get(q, 0.0) for q, _ in qd]

    extra = train.oof_student(queries, teachers, trainer)
    tr, te = list(range(0, n, 2)), list(range(1, n, 2))
    X = extra(tr, te)
    assert X.shape == (n, 2) and len(trained_on) == 3
    # every query was scored by a student that had not seen it: the fake student says -1 for unseen queries
    assert all(X[i, 1] <= 0 for i in range(n))
    hit = np.array([i % 2 == 1 for i in range(n)])
    cv = flag.cross_validate(np.zeros((n, 1)), {"t": (hit, np.ones(n, bool))}, "t", reps=1, extra=extra)
    assert cv["t"]["folds"] == 2


def test_json_transform_keeps_the_documents_id_and_only_the_template_keys():
    """Mixpeek (MF-5282): a transformed document is the template's keys plus document_id; score and the other
    platform fields come back only when the template names them."""
    out = json_transform([{"document_id": "d1", "score": 0.9, "title": "x", "collection_id": "c"}],
                         {"template": '{"t": "{{ DOC.title }}"}'}, types.SimpleNamespace(inputs={}))
    assert out == [{"t": "x", "document_id": "d1"}]


def test_human_labels_score_and_teacher_labels_only_train():
    """Ethan's rule (12-09): with score_on, the folds are split and scored on the human-labelled queries only, the
    flag trains on the chosen sources' labels, and a held-out query is never trained on."""
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(size=(n, 2))
    truth = X[:, 0] > 0
    human = np.zeros(n, bool)
    human[:40] = True                                   # 40 human-labelled queries
    noisy = truth ^ (rng.random(n) < 0.15)              # teachers are right 85% of the time, on every query
    truths = {"human": (truth, np.ones(n, bool), human), "consensus": (noisy, np.ones(n, bool), np.ones(n, bool))}
    seen = []

    def extra(tr, te):
        seen.append((set(tr), set(te)))
        return np.zeros((n, 1))

    cv = flag.cross_validate(X, truths, ["consensus"], reps=3, score_on="human", extra=extra)
    assert cv["scored_on"] == "human" and cv["trained_on"] == ["consensus"]
    assert cv["human"]["folds"] == 6
    for tr, te in seen:
        assert te <= set(range(40)) and len(te) == 20      # folds are halves of the human queries
        assert not (tr & te) and len(tr) == n - 20         # everything else trains, the held-out half never
    both = flag.cross_validate(X, truths, ["human", "consensus"], reps=3, score_on="human")
    only_h = flag.cross_validate(X, truths, ["human"], reps=3, score_on="human")
    assert both["human"]["folds"] == only_h["human"]["folds"] == 6
    # unset, the earlier behaviour: split, trained and scored on one truth, every query scored
    old = flag.cross_validate(X, {"t": (truth, np.ones(n, bool))}, "t", reps=3)
    assert old["t"]["folds"] == 6 and "scored_on" not in old


class _FakeSvc:
    def __init__(self, rows):
        self.rows = rows

    def list_documents(self, ns, collection, body):
        return {"results": self.rows}


def _rows(n=60, seed=1):
    rng = np.random.default_rng(seed)
    rows, gold = [], {}
    for i in range(n):
        good = i % 3 != 0                                   # two in three queries have a match, served on top
        top = rng.uniform(0.6, 0.9) if good else rng.uniform(0.1, 0.4)
        rows.append({"document_id": f"q{i}", "rank_vids": [f"v{i}", f"w{i}"],
                     "_taxonomy_rank_assignments": [{"id": f"v{i}", "score": top}, {"id": f"w{i}", "score": top - 0.05}]})
        gold[f"q{i}"] = {f"v{i}"} if good else set()
    return rows, gold


def test_human_only_training_needs_no_teacher(monkeypatch):
    """mxp-presales G13: train_on=human trains and scores on the gold alone; no teacher is required."""
    from minipeek import signal_store, train

    monkeypatch.setattr(signal_store, "write", lambda *a, **k: None)
    rows, gold = _rows()
    rec = train.flag_run(_FakeSvc(rows), None, "articles", rank="rank", signals=[], keys="{prefix}_vids",
                         teachers={}, gold=gold, train_on="human", reps=3)
    assert "error" not in rec, rec
    assert rec["train_on"] == "human" and rec["score_on"] == "human" and rec["teachers"] == []
    assert rec["cv"]["human"]["pass_rate"] > 0.8


def test_a_teacher_with_too_little_gold_overlap_is_not_gated(monkeypatch):
    """mxp-presales G14: 3 of 4 gold answers is not evidence; under min_overlap the teacher is kept unjudged (or
    dropped with unjudged=drop), and its missing gold queries are listed for labelling."""
    from minipeek import signal_store, train

    monkeypatch.setattr(signal_store, "write", lambda *a, **k: None)
    rows, gold = _rows()
    few = {q: {"best": next(iter(g)) if g else None, "relevant": list(g)} for q, g in list(gold.items())[:6]}
    few["q1"] = {"best": "w1", "relevant": []}             # one wrong: 3 of 4 matched gold answers right
    g = flag.gate_teacher(few, gold, min_overlap=10)
    assert g["passed"] is None and "under min_overlap" in g["unjudged"] and "q7" in g["gold_missing"]
    assert flag.gate_teacher(few, gold)["passed"] is False  # the old gate, judged on 4 answers
    keys = dict(rank="rank", signals=[], keys="{prefix}_vids", gold=gold, reps=3, train_on="both", score_on="human")
    kept = train.flag_run(_FakeSvc(rows), None, "articles", teachers={"fable": few}, **keys)
    assert kept["teachers"] == ["fable"], kept.get("error")
    dropped = train.flag_run(_FakeSvc(rows), None, "articles", teachers={"fable": few}, unjudged="drop", **keys)
    assert dropped.get("error") == "no teacher passed the gate"


def test_teacher_truth_is_where_the_teachers_agree():
    """Round 17's rule (mxp-presales G15): a teacher training row is a query whose served top every teacher judges the
    same way; a split query is no row at all."""
    a = {"q1": {"best": "v1", "relevant": []}, "q2": {"best": None, "relevant": []}, "q3": {"best": "x", "relevant": ["v3"]}}
    b = {"q1": {"best": "v1", "relevant": []}, "q2": {"best": "v2", "relevant": []}, "q3": {"best": None, "relevant": []}}
    top = {"q1": "v1", "q2": "v2", "q3": "v3", "q4": "v4"}
    assert flag.agreed({"a": a, "b": b}, ["q1", "q2", "q3", "q4"], top) == {"q1": True}
    assert flag.agreed({"a": a}, ["q1", "q2", "q3"], top, min_teachers=1) == {"q1": True, "q2": False, "q3": True}


def test_both_trains_on_agreed_teacher_rows_and_reports_them(monkeypatch):
    from minipeek import signal_store, train

    monkeypatch.setattr(signal_store, "write", lambda *a, **k: None)
    rows, gold = _rows(90)
    t1 = {f"q{i}": {"best": f"v{i}" if i % 3 else None, "relevant": []} for i in range(90)}
    t2 = {f"q{i}": {"best": f"v{i}" if i % 3 else None, "relevant": []} for i in range(90) if i % 7}
    human = {q: g for q, g in gold.items() if int(q[1:]) < 30}
    rec = train.flag_run(_FakeSvc(rows), None, "articles", rank="rank", signals=[], keys="{prefix}_vids",
                         teachers={"t1": t1, "t2": t2}, gold=human, train_on="both", score_on="human", reps=3,
                         teacher_weight=0.3, min_overlap=0)
    assert "error" not in rec, rec
    assert rec["teacher_rows"] == sum(1 for i in range(90) if i % 7)  # both answered and agreed
    assert rec["cv"]["human"]["folds"] == 6 and rec["model"]["cutoff"] is not None


def test_labels_come_from_a_frozen_dataset(home):
    """mxp-presales R1/R3: gold and teacher answers read from a frozen evaluation dataset (its queries, its marked
    no-answer queries and its per-source provenance), mapped to the key the ranked lists carry, with a citation."""
    from minipeek import eval_datasets, train
    from minipeek.service import Service

    svc = Service()
    svc.create_namespace({"namespace_name": "fd"})
    ns = svc.ns("fd")
    ns.put("collections", {"collection_name": "videos", "source": {"type": "direct"}})
    cid = ns.find("collections", "videos")["collection_id"]
    ns.write_rows("collections", cid, [{"document_id": f"doc{i}", "vid": f"v{i}", "collection_id": cid} for i in range(3)])
    rel = lambda src, lab, rev=False: {"annotation_id": "a", "label": lab, "reviewed": rev, "source": src, "version": 1}  # noqa: E731
    d = eval_datasets.create(ns, {"dataset_name": "frozen", "queries": [
        {"query_id": "q1", "query_input": {"url": "a1"}, "relevant_documents": ["doc0"]}], "metadata": {
        "as_of": "2026-12-10T00:00:00Z",
        "no_answer_queries": [{"query_id": "q2", "query_input": {"url": "a2"}, "marked": True, "judged": []}],
        "provenance": {"q1": {"doc0": [rel("opus", "relevant"), rel("fable", "relevant")],
                              "doc1": [rel("opus", "relevant"), rel("fable", "not_relevant")]},
                       "q2": {"no_answer": [rel("opus", "no_answer")], "doc2": [rel("fable", "relevant")]}}}})
    out = train.labels_from_dataset(ns, d["dataset_id"], id_field="url", key_field="vid")
    assert out["gold"] == {"a1": {"v0"}, "a2": set()}
    assert out["answers"]["opus"] == {"a1": {"best": "v0", "relevant": ["v0", "v1"]}, "a2": {"best": None, "relevant": []}}
    assert out["answers"]["fable"]["a2"] == {"best": "v2", "relevant": ["v2"]}
    assert out["cite"]["dataset_id"] == d["dataset_id"] and out["cite"]["as_of"] == "2026-12-10T00:00:00Z"
    assert out["cite"]["queries"] == 2 and out["cite"]["unmapped_documents"] == 0
    only = train.labels_from_dataset(ns, d["dataset_id"], id_field="url", key_field="vid", sources=["fable"])
    assert set(only["answers"]) == {"fable"} and out["cite"]["best_marked"] == 0
    # a record fetched from any host (GET /v1/retrievers/evaluations/datasets/{id}) reads the same
    rec = eval_datasets.get(ns, d["dataset_id"])
    assert train.labels_from_dataset(ns, rec, id_field="url", key_field="vid")["gold"] == out["gold"]
    # the teacher's best pick is payload.best on its annotation (LABELS.md), not the first relevant label
    import json

    from minipeek import signal_store

    signal_store.write(ns, signal_store.ANNOTATIONS, [{"document_id": "ann_best", "annotation_id": "ann_best",
                                                       "label": "relevant", "payload": {"best": True}}])
    prov = json.loads(json.dumps(d["metadata"]["provenance"]))
    prov["q1"]["doc1"][0]["annotation_id"] = "ann_best"
    d2 = eval_datasets.create(ns, {"dataset_name": "frozen2", "queries": d["queries"],
                                   "metadata": {**d["metadata"], "provenance": prov}})
    marked = train.labels_from_dataset(ns, d2["dataset_id"], id_field="url", key_field="vid")
    assert marked["answers"]["opus"]["a1"] == {"best": "v1", "relevant": ["v0", "v1"]}
    assert marked["cite"]["best_marked"] == 1


def test_fold_evaluation_needs_the_flag_stages_to_replace():
    """R6: a retriever without match_flag and no_match_cutoff can't carry a fold's model; the run says so."""
    from minipeek import train

    class Svc:
        def _get(self, ns, kind, ident):
            return {"retriever_id": "ret_x", "stages": [{"stage_name": "search"}]}

    out = train.eval_folds(Svc(), None, "ret_x", "ds_x", [([0], None, None, 0.5)], ["q0"], ["f"], {}, 0.1, "url")
    assert "no match_flag" in out["error"]


def test_promotion_is_gated_on_the_bar_and_the_deployed_run(home, monkeypatch):
    """R8: a run reaches the retriever only when its score is at least the bar and at least the last promoted run's;
    it lands as a planner candidate released in shadow, and the run records the decision and the manifest diff."""
    from minipeek import signal_store, train
    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: pr}]
buckets: [{name: b, namespace: pr, schema: {properties: {text: {type: string}}}}]
collections: [{name: c, namespace: pr, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}]
retrievers:
- {name: r, namespace: pr, collections: [c], input_schema: {text: {type: string}}, stages: [
   {stage_name: match_flag, stage_id: json_transform, stage_type: apply, parameters: {template: '{"p_match": 1}'}},
   {stage_name: no_match_cutoff, stage_id: score_threshold, stage_type: reduce, parameters: {score_field: p_match, min_score: 0.5}}]}
""")["success"]
    ns = svc.ns("pr")
    flag_stages = [{"stage_name": "match_flag", "stage_id": "json_transform", "stage_type": "apply",
                    "parameters": {"template": '{"p_match": 0.9}'}},
                   {"stage_name": "no_match_cutoff", "stage_id": "score_threshold", "stage_type": "reduce",
                    "parameters": {"score_field": "p_match", "min_score": 0.4}}]
    runs = [{"document_id": f"trn_{n}", "training_run_id": f"trn_{n}", "score_on": "human",
             "cv": {"human": {"pass_rate": s}}, "stages": flag_stages} for n, s in (("a", 0.87), ("b", 0.84), ("c", 0.90))]
    signal_store.write(ns, train.TRAINING_RUNS, runs)
    a = train.promote(svc, ns, "trn_a", "r", bar=0.85)
    assert a["status"] == "promoted" and a["candidate"] == "flag-trn_a" and a["manifest_diff"]
    planner = ns.find("retrievers", "r")["planner"]
    assert planner["release"]["stage"] == "shadow" and planner["release"]["candidate"] == "flag-trn_a"
    assert train.promote(svc, ns, "trn_b", "r", bar=0.85)["why"] == "score 0.84 is under the bar 0.85"
    assert "deployed run's 0.87" in train.promote(svc, ns, "trn_b", "r", bar=0.80)["why"]
    c = train.promote(svc, ns, "trn_c", "r", bar=0.85)
    assert c["status"] == "promoted" and c["deployed_run"] == "trn_a"
    assert [x["name"] for x in ns.find("retrievers", "r")["planner"]["candidates"]] == ["flag-trn_c"]
