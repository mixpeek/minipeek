"""Decompositions as trees: text split into passages, rows that point at several files, tiers under tiers."""

import json
import shutil
import subprocess

import pytest

from minipeek import explore as ex
from minipeek.extract import split_text


def test_split_text_counts_in_the_strategys_own_unit():
    t = "One. Two! Three? Four. Five."
    assert split_text(t, {"split_by": "sentences", "chunk_size": 2}) == ["One. Two!", "Three? Four.", "Five."]
    assert split_text(t, {"split_by": "sentence", "chunk_size": 2, "chunk_overlap": 1})[:2] == ["One. Two!", "Two! Three?"]
    assert split_text("a\n\nb\n\nc", {"split_by": "paragraphs", "chunk_size": 1}) == ["a", "b", "c"]
    assert split_text("p1\fp2", {"split_by": "pages", "chunk_size": 1}) == ["p1", "p2"]
    assert split_text(t, {}) == [t]


def test_a_row_with_several_files_is_one_source(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"y")
    (tmp_path / "rows.jsonl").write_text(json.dumps({"id": "sofa", "title": "a red sofa", "images": ["a.jpg", "b.jpg"]}) + "\n")
    objs = ex.read_samples(str(tmp_path))
    assert {o["source"] for o in objs["images"]} == {"sofa"}
    assert len({o["key"] for o in objs["images"]}) == 2  # two objects, one answer
    assert objs["texts"][0]["source"] == "sofa"


def test_layers_form_a_tree_and_every_tier_passes_the_source_down():
    objs = {"videos": [{"source": "v.mp4", "file": "v.mp4"}], "texts": [{"source": "t", "text": "x " * 200}]}
    cfg = {**ex.baseline_config(objs), "video": ("scenes",), "frames": True, "ocr": True, "text_split": "paragraphs"}
    layers = ex.layers_for(cfg, objs)
    by = {l["name"]: l for l in layers}
    assert by["video_scenes_frames_read"]["parent"] == "video_scenes"
    assert by["video_scenes_frames_read_ocr"]["parent"] == "video_scenes_frames_read"
    assert by["text_e5_paragraphs"]["fe"]["parameters"]["split_by"] == "paragraphs"
    assert ex._depth(layers) == 3
    assert "videos > video_scenes > video_scenes_frames_read > video_scenes_frames_read_ocr" in ex.tree_text(layers)
    # a tier that reads text is a different tier from the same cut without it: the climb reuses a tier by name
    plain = {l["name"] for l in ex.layers_for({**cfg, "ocr": False}, objs)}
    assert "video_scenes_frames" in plain and "video_scenes_frames_read" not in plain
    no_frames = {l["name"] for l in ex.layers_for({**cfg, "frames": False}, objs)}
    assert "video_scenes_read" in no_frames and "video_scenes_read_ocr" in no_frames
    for l in layers:
        assert {"source_path": "source"} in l["fe"]["field_passthrough"]
    m = ex.manifest("t", {**objs, "videos": [{"source": "v.mp4", "key": "v.mp4", "title": "v", "file": "v.mp4"}],
                          "texts": [{"source": "t", "key": "t", "title": "t", "text": "x"}]},
                    {"layers": layers, "fusion": "rrf"}, 5, "goal")
    assert "type: collection" in m and "collection: video_scenes_frames_read" in m


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_explore_builds_a_tier_under_one_built_earlier(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i, cs in enumerate((("red", "blue"), ("green", "white"), ("yellow", "black"))):
        args = []
        for c in cs:
            args += ["-f", "lavfi", "-i", f"color=c={c}:s=64x48:d=2:r=5"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-pix_fmt", "yuv420p",
                        str(s / f"c{i}.mp4")], check=True)
    svc = Service(Store(str(tmp_path / "home")))
    rec = ex.explore(svc, "find clips by colour", str(s), [{"query": "red", "expect": ["c0.mp4"]}, {"query": "green", "expect": ["c1.mp4"]}],
                     max_rounds=2)
    framed = [v for v in rec["variants"] if v["config"].get("frames")]
    assert framed and all("error" not in v for v in framed), [v.get("error") for v in framed]
    assert all(sum(v["documents"].values()) > 0 for v in framed)
    assert framed[0]["depth"] == 2


def test_a_spent_time_budget_keeps_the_best_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i, t in enumerate(("red apples in a bowl", "a blue car on a road", "green trees by a lake")):
        (s / f"n{i}.txt").write_text(t)
    rec = ex.explore(Service(Store(str(tmp_path / "home"))), "find notes", str(s),
                     [{"query": "apples", "expect": ["n0.txt"]}], criteria={"max_minutes": 0.0})
    assert rec["status"] == "done" and "budget" in rec["stopped"]
    assert [v["id"] for v in rec["variants"]] == ["baseline"]


def test_a_path_one_character_off_is_used_and_reported(tmp_path):
    d = tmp_path / "trial_ex_abc"
    d.mkdir()
    (d / "q.json").write_text("[]")
    assert ex.resolve_path(str(tmp_path / "trial-ex_abc" / "q.json")) == d / "q.json"
    assert "used" in ex.TYPO_FIXES.pop()
    import pytest as _pt
    with _pt.raises(FileNotFoundError):
        ex.resolve_path(str(tmp_path / "nothing-like-it" / "q.json"))


def test_evidence_counts_the_questions_that_separate_the_winner():
    assert ex._sign_p(0, 0) == 1.0
    assert ex._sign_p(5, 0) == 1 / 32
    qs = [{"query_id": f"q{i}"} for i in range(6)]
    ranks_a = {f"q{i}": (["x"], 1.0) for i in range(6)}
    ranks_b = {f"q{i}": (["y" if i < 2 else "x"], 1.0) for i in range(6)}
    rank = lambda r, _qs: ranks_a if r == "a" else ranks_b  # noqa: E731
    qscore = lambda q, got: 1.0 if got == ["x"] else 0.0  # noqa: E731
    e = ex._evidence({"id": "A", "work_retriever": "a"}, {"id": "B", "work_retriever": "b"}, set(), {"queries": qs}, "f2", 5,
                     rank, qscore)
    assert (e["better"], e["worse"], e["same"], e["strength"]) == (2, 0, 4, "weak")
    assert "too few" in e["note"]
    base = {"id": "B", "work_retriever": "b"}
    assert ex._evidence(base, base, set(), {"queries": qs}, "f2", 5, rank, qscore)["strength"] == "none"


def test_label_audit_sets_aside_answers_a_reader_ranks_below_the_median():
    texts = {f"s{i}": f"item number {i} about topic {i}" for i in range(10)}
    qs = [{"query_id": "q1", "query_input": {"query": "topic 3"}, "relevant_documents": ["s3"]},
          {"query_id": "q2", "query_input": {"query": "topic 4"}, "relevant_documents": ["s9"]}]  # a wrong answer

    def score(q, docs):
        n = q.split()[-1]
        return [1.0 if d.endswith(f"topic {n}") else 0.1 * (i % 3) for i, d in enumerate(docs)]

    import numpy as np

    def embed(xs, role):  # one axis per topic number: the screen reads the topic
        out = np.zeros((len(xs), 10))
        for i, x in enumerate(xs):
            out[i, int(x.split()[-1]) % 10] = 1.0
        return out

    a = ex.audit_labels(qs, texts, embed, score)
    assert a["checked"] == 2 and a["screened"] == 1 and [x["query_id"] for x in a["suspect"]] == ["q2"]
    assert a["suspect"][0]["reads_as"] == "s4"
    assert ex.audit_labels(qs, {"a": "x y z"}, embed, score)["checked"] == 0  # too few samples with words to read against
    assert ex._passages("x" * 1200)[1].startswith("x") and len(ex._passages("x" * 1200)) == 3


def test_a_large_corpus_climbs_on_a_sample_and_the_winner_holds_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    monkeypatch.setenv("MINIPEEK_EXPLORE_SAMPLE", "12")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i in range(30):
        (s / f"n{i:02d}.txt").write_text(f"note {i} about {['apples', 'cars', 'lakes'][i % 3]} and colour {i}")
    ex_ = [{"query": f"colour {i}", "expect": [f"n{i:02d}.txt"]} for i in range(9)]
    rec = ex.explore(Service(Store(str(tmp_path / "home"))), "find notes", str(s), ex_, max_rounds=1,
                     criteria={"audit_labels": False})
    assert rec["climbed_on"] == {"texts": 12} and rec["samples"] == {"texts": 30}
    assert rec["heldout"]["queries"] == 3 and rec.get("heldout_on") == "every sample"
    svc = Service(Store(str(tmp_path / "home")))
    ns = svc.ns(rec["namespace"])
    assert sum(len(ns.rows("collections", c["collection_id"])) for c in ns.list("collections")) == 30


def test_finalists_are_scored_on_mixpeek_and_the_pick_is_mixpeeks(monkeypatch):
    from minipeek import confirm as cf

    answers = {"mp-winner": ["b"], "mp-round0": ["a"]}  # Mixpeek's results for each finalist's namespace
    calls = []

    def req(api, key, ns, method, path, body=None, **_):
        calls.append((method, path, ns))
        if path.endswith("/execute"):
            return {"documents": [{"source": s} for s in answers[ns]]}
        return {}

    monkeypatch.setattr(cf, "_req", req)
    monkeypatch.setattr(cf, "push_manifest", lambda *a, **k: {"success": True, "failed_count": 0})
    monkeypatch.setattr(cf, "push_documents", lambda *a, **k: {"collections": {"c": {"documents": 3}}})
    monkeypatch.setattr(cf.time, "sleep", lambda s: None)
    qs = [{"query_id": "q1", "query_input": {"query": "x"}}]
    res = cf.confirm(None, [{"label": "winner", "id": "W", "namespace": "l1"}, {"label": "round0", "id": "R", "namespace": "l2"}],
                     qs, {"q1": {"a"}}, 5, "http://mp", key="k", prefix="mp",
                     local_rank=lambda f, q: ["b"] if f["label"] == "winner" else ["a"])
    assert res["finalists"]["winner"]["score"]["f2"] == 0.0 and res["finalists"]["round0"]["score"]["f2"] == 1.0
    assert res["finalists"]["winner"]["same_top_k_as_local"] == "1 of 1"
    assert not [c for c in calls if c[0] == "DELETE"]  # this run's own names: nothing to clear first


def test_words_keeps_title_cards_and_drops_ocr_noise():
    from minipeek.looks import _words

    assert _words("War Hazard Eliminated") == ["War", "Hazard", "Eliminated"]
    assert _words("xkcd ttq zzv") == [] and _words("a b") == []


def test_a_chosen_text_model_is_written_where_mixpeek_reads_it():
    objs = {"texts": [{"source": "t", "text": "x " * 20}]}
    cfg = {**ex.baseline_config(objs), "text_model": "minilm"}
    (layer,) = [l for l in ex.layers_for(cfg, objs) if l["bucket"] == "texts"]
    assert layer["fe"]["parameters"] == {"embedding_model": "all_minilm_l6_v2_v1"}


def test_a_bm25_decomposition_declares_the_text_index_mixpeek_searches():
    import yaml

    objs = {"texts": [{"source": "t", "key": "t", "title": "t", "text": "x y z"}]}
    cfg = {**ex.baseline_config(objs), "hybrid": "bm25"}
    v = {"layers": ex.layers_for(cfg, objs), "fusion": "rrf", "hybrid": "bm25", "text_field": ex._text_field(cfg, objs)}
    (ns,) = yaml.safe_load(ex.manifest("n", objs, v, 5, "g"))["namespaces"]
    assert ns["payload_indexes"] == [{"field_name": "text", "type": "text"}]
    v0 = {**v, "hybrid": None}
    assert "payload_indexes" not in yaml.safe_load(ex.manifest("n", objs, v0, 5, "g"))["namespaces"][0]


def test_a_finalist_mixpeek_cannot_build_is_skipped_and_named(monkeypatch):
    from minipeek import confirm as cf

    def req(api, key, ns, method, path, body=None, **_):
        return {"documents": [{"source": "a"}]} if path.endswith("/execute") else {}

    monkeypatch.setattr(cf, "_req", req)
    monkeypatch.setattr(cf, "push_manifest", lambda svc, ns, *a, **k: {"success": ns != "l2", "failed_count": int(ns == "l2"),
                                                                       "errors": ["needs Vertex credentials"]})
    monkeypatch.setattr(cf, "push_documents", lambda *a, **k: {"collections": {"c": {"documents": 1}}})
    monkeypatch.setattr(cf.time, "sleep", lambda s: None)
    res = cf.confirm(None, [{"label": "winner", "id": "W", "namespace": "l1"}, {"label": "runner-up", "id": "R", "namespace": "l2"}],
                     [{"query_id": "q1", "query_input": {"query": "x"}}], {"q1": {"a"}}, 5, "http://mp", key="k", prefix="mp")
    assert res["finalists"]["winner"]["score"]["f2"] == 1.0
    assert "Vertex" in res["finalists"]["runner-up"]["error"] and "score" not in res["finalists"]["runner-up"]


def test_a_split_layer_counts_its_passages_for_the_budget():
    objs = {"texts": [{"source": "a", "text": "One. Two. Three. Four."}, {"source": "b", "text": "Five."}]}
    whole = ex._layer("t", "texts", "text_extractor", {"text": "text"}, ex.TEXT_URI)
    split = ex._layer("s", "texts", "text_extractor", {"text": "text"}, ex.TEXT_URI, params={"split_by": "sentences", "chunk_size": 1})
    pic = ex._layer("i", "images", "image_extractor", {"image": "image"}, ex.IMAGE_URI)
    assert ex._embed_units([whole], objs) == 2 and ex._embed_units([split], objs) == 5 and ex._embed_units([pic], objs) == 0


def test_a_rerank_that_cannot_fit_the_budget_is_skipped_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i in range(30):
        (s / f"n{i:02d}.txt").write_text(f"budget note {i} on {['pears', 'boats', 'hills'][i % 3]} and shade {i}")
    monkeypatch.setattr(ex, "_ce_rate", lambda memo, *a: memo.append(600.0) or 600.0)  # ten minutes a pair
    rec = ex.explore(Service(Store(str(tmp_path / "home"))), "find notes", str(s),
                     [{"query": f"colour {i}", "expect": [f"n{i:02d}.txt"]} for i in range(9)],
                     max_rounds=1, criteria={"max_minutes": 30, "audit_labels": False})
    skipped = [v for v in rec["variants"] if "rerank" in v["id"] and (v.get("error") or "").startswith("skipped")]
    assert skipped and "pairs to rerank" in skipped[0]["error"], [(v["id"], v.get("error")) for v in rec["variants"]]
    assert rec["status"] == "done"


def test_max_fusion_across_models_is_refused_as_mixpeek_refuses_it(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from PIL import Image

    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    Image.new("RGB", (8, 8), "red").save(s / "a.png")
    (s / "a.txt").write_text("a red square on white")
    objs = ex.read_samples(str(s))
    cfg = {**ex.baseline_config(objs), "captions": True}  # the picture (SigLIP) and its own words (e5)
    assert len(ex.layers_for(cfg, objs)) == 2
    assert all(n.get("fusion") != "max" for n in ex.neighbors(cfg, objs))  # never proposed across models
    v = {"layers": ex.layers_for(cfg, objs), "fusion": "max", "hybrid": None, "rerank": None,
         "text_field": ex._text_field(cfg, objs)}
    svc = Service(Store(str(tmp_path / "home")))
    svc.apply_manifest(ex.manifest("m", objs, v, 5, "g"))
    with pytest.raises(Exception, match="compares raw scores, and these searches are in different embedding spaces"):
        svc.execute(svc.ns("m"), "search", {"inputs": {"query": "red"}})


def test_only_the_finalists_of_a_round_are_reranked_the_rest_are_ranked_by_their_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    from minipeek.service import Service
    from minipeek.store import Store

    s = tmp_path / "s"
    s.mkdir()
    for i in range(30):
        (s / f"n{i:02d}.txt").write_text(f"finalist note {i} on {['pears', 'boats', 'hills'][i % 3]}. It is long. And {i}.")
    plain = ex.baseline_config
    monkeypatch.setattr(ex, "baseline_config", lambda objs: {**plain(objs), "rerank": True})  # start from a reranking one
    monkeypatch.setattr(ex, "RERANK_FINALISTS", 1)  # short notes offer two reranked neighbours a round: keep one
    rec = ex.explore(Service(Store(str(tmp_path / "home"))), "find notes", str(s),
                     [{"query": f"note {i}", "expect": [f"n{i:02d}.txt"]} for i in range(9)],
                     max_rounds=1, criteria={"audit_labels": False})
    r1 = [v for v in rec["variants"] if v["round"] == 1]
    probes = [v for v in r1 if v.get("probe")]
    reranked = [v for v in r1 if not v.get("probe") and v["config"].get("rerank") and not v.get("lookahead")]
    assert len(probes) >= 2 and all("probe_recall" in v for v in probes), [(v["id"], v.get("error")) for v in r1]
    assert len(reranked) <= ex.RERANK_FINALISTS, [v["id"] for v in reranked]
    fin = rec["rerank_finalists"][0]
    assert fin["recall_at"] == max(10, 3 * rec["k"]) and len(fin["kept"]) == 1 and fin["not_reranked"]
    assert rec["winner"] and not rec["winner"].endswith("+probe")


def test_a_finalist_whose_search_mixpeek_refuses_is_named_and_the_rest_confirmed(monkeypatch):
    from minipeek import confirm as cf

    def req(api, key, ns, method, path, body=None, **_):
        if path.endswith("/execute") and ns.endswith("runner-up"):
            raise cf.PushError("POST /v1/retrievers/search/execute -> 400: Rerank found 50 document(s) but none carry")
        return {"documents": [{"source": "a"}]} if path.endswith("/execute") else {}

    monkeypatch.setattr(cf, "_req", req)
    monkeypatch.setattr(cf, "push_manifest", lambda *a, **k: {"success": True, "failed_count": 0})
    monkeypatch.setattr(cf, "push_documents", lambda *a, **k: {"collections": {"c": {"documents": 1}}})
    monkeypatch.setattr(cf.time, "sleep", lambda s: None)
    res = cf.confirm(None, [{"label": "winner", "id": "W", "namespace": "l1"}, {"label": "runner-up", "id": "R", "namespace": "l2"}],
                     [{"query_id": "q1", "query_input": {"query": "x"}}], {"q1": {"a"}}, 5, "http://mp", key="k", prefix="mp")
    assert res["finalists"]["winner"]["score"]["f2"] == 1.0
    assert "search refused" in res["finalists"]["runner-up"]["error"] and "score" not in res["finalists"]["runner-up"]


def test_confirm_carries_extracted_text_through_a_no_op_tier():
    import yaml

    from minipeek.push import preextracted

    man = {"namespaces": [{"name": "n", "feature_extractors": [{"name": "image_extractor", "version": "v1"},
                                                               {"name": "multimodal_extractor", "version": "v1"},
                                                               {"name": "text_extractor", "version": "v1"}]}],
           "buckets": [{"name": "images", "schema": {"properties": {"image": {"type": "image"}}}}],
           "collections": [{"name": "image_siglip", "feature_extractor": {"feature_extractor_name": "image_extractor"}},
                           {"name": "image_ocr", "feature_extractor": {"feature_extractor_name": "multimodal_extractor",
                                                                       "parameters": {"run_ocr": True}}},
                           {"name": "image_ocr_text", "feature_extractor": {"feature_extractor_name": "text_extractor",
                                                                            "input_mappings": {"text": "ocr_text"}}}],
           "retrievers": [{"stages": [{"parameters": {"searches": [{"collection_identifiers": ["image_siglip"]},
                                                                   {"collection_identifiers": ["image_ocr_text"]}]}}]}]}
    out = yaml.safe_load(preextracted(yaml.safe_dump(man)))
    tiers = {c["name"]: c["feature_extractor"]["feature_extractor_name"] for c in out["collections"]}
    assert tiers == {"image_siglip": "image_extractor", "image_ocr": "passthrough_extractor", "image_ocr_text": "text_extractor"}
    assert out["buckets"][0]["schema"]["properties"]["ocr_text"] == {"type": "text"}
    assert {x["name"] for x in out["namespaces"][0]["feature_extractors"]} == {"image_extractor", "text_extractor", "passthrough_extractor"}
    # a multimodal tier that is searched itself keeps its extractor
    man["retrievers"][0]["stages"][0]["parameters"]["searches"].append({"collection_identifiers": ["image_ocr"]})
    assert yaml.safe_load(preextracted(yaml.safe_dump(man)))["collections"][1]["feature_extractor"]["feature_extractor_name"] == "multimodal_extractor"


def test_local_models_come_from_the_catalog_contract():
    import json
    import os

    from minipeek import embed

    c = json.load(open(os.path.join(os.path.dirname(embed.__file__), "contract", "models.json")))
    dims = json.load(open(os.path.join(os.path.dirname(embed.__file__), "contract", "embeddings.json")))["outputs"]
    for m in c["models"]:
        o, e = m["onnx"], m["encoding"]
        for out in m["outputs"]:
            assert embed.ONNX[out] == (o["repo"], tuple(o["files"]), o["tokenizer"], e["max_tokens"]), out
            if out in dims and e.get("dims"):  # the dimension minipeek pushes is the catalog's
                assert dims[out]["dimensions"] == e["dims"], out
        for name in m["inference_names"]:
            assert embed.RERANKERS[name][0] == o["repo"]
        assert embed.REVISION.get(o["repo"]) == o["revision"]
    assert embed.PREFIX["multilingual_e5_large_instruct_v1"] == {"query": "query: ", "document": "passage: "}
