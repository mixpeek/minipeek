"""Teacher to student, locally: a strong judge labels, small models learn, and only held-out human labels decide.

    minipeek train NAMESPACE RETRIEVER --dataset human.json --criteria "what relevant means" [--teacher-k 20]

The inputs are Mixpeek's own, so the same run moves to Mixpeek Cloud (research/teacher-student/DESIGN.md in mixpeek):

1. teach: the retriever's top `k` results for each unlabelled query are graded by the judge (judge.grade_many: a grade
   0 to 3 per result and "none fit"), and written as annotations (POST /v1/annotations rows, mxp_document_annotations),
   actor_type agent.
2. students, smallest first:
   - flag: the no-match cutoff on the retriever's top score, fitted on the teacher's none_fit calls
     (score_threshold.min_score);
   - reranker: a small cross-encoder distilled from the teacher's grades (MSE on grade/3), exported to ONNX and named
     by the rerank stage's inference_name.
3. gate: the retriever with the students is scored against the retriever without them on the human-labelled
   evaluation dataset only; the students are kept only when they win on the contract (a relevant top result, or
   no result when nothing fits).

Nothing here bills unless the judge does (its provider and call cap are the judge's). Torch is needed for the
reranker student only (pip install minipeek[train]).
"""
from __future__ import annotations

from . import defaults

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

from . import embed, signal_store

TRAINING_RUNS = "mxp_training_runs"


def _docs(svc, ns, retriever: str, query: str, k: int) -> list[dict]:
    return (svc.execute(ns, retriever, {"inputs": {"query": query}}).get("documents") or [])[:k]


def _text(d: dict, field: str | None) -> str:
    if field and d.get(field):
        return str(d[field])
    return " ".join(str(d.get(f)) for f in ("title", "text", "description", "transcription") if d.get(f))[:2000]


def teach(svc, ns, retriever: str, queries: list[str], judge, k: int = 20, field: str = "source") -> list[dict]:
    """Grade the retriever's top k for each query and record the grades as annotations. -> one row per query."""
    shown = [(q, _docs(svc, ns, retriever, q, k)) for q in queries]
    graded = judge.grade_many([(q, [str(d.get(field)) for d in docs]) for q, docs in shown], per_call=k)
    ann, rows = [], []
    for (q, docs), g in zip(shown, graded):
        if not g.get("judged"):
            continue
        rows.append({"query": q, "grades": g["grades"], "none_fit": g["none_fit"],
                     "scores": [d.get("score") for d in docs], "documents": docs})
        for d in docs:
            v = g["grades"].get(str(d.get(field)), 0)
            ann.append({"document_id": d["document_id"], "label": "relevant" if v >= 2 else "irrelevant",
                        "confidence": round(v / 3, 3), "payload": {"query_input": {"query": q}},
                        "metadata": {"teacher_grade": v, "none_fit": g["none_fit"], "teacher": judge.criteria[:200]},
                        "actor_id": "teacher", "actor_type": "agent"})
    if ann:
        signal_store.create_annotations(ns, ann, actor="teacher")
    return rows


def fit_flag(rows: list[dict]) -> dict:
    """The cutoff on the top score that best separates the teacher's none_fit queries from the rest."""
    pts = sorted((r["scores"][0] if r["scores"] and r["scores"][0] is not None else 0.0, r["none_fit"]) for r in rows)
    if not pts:
        return {"min_score": None, "accuracy": None}
    best = (sum(not nf for _s, nf in pts) / len(pts), pts[0][0] - 1e-9)  # cutoff under everything: nothing flagged
    for i in range(len(pts)):
        cut = pts[i][0] + 1e-9  # flag every query whose top score is at or under pts[i]
        acc = sum((s < cut) == nf for s, nf in pts) / len(pts)
        if acc > best[0]:
            best = (acc, cut)
    return {"min_score": round(best[1], 6), "accuracy": round(best[0], 4), "queries": len(pts),
            "none_fit": sum(nf for _s, nf in pts)}


def distil_reranker(rows: list[dict], out_dir: str | Path, field: str | None = None,
                    base: str = defaults.get("students.reranker_base"), epochs: int = 2, batch: int = 16,
                    lr: float = 2e-5, log=None) -> dict:
    """A cross-encoder trained on the teacher's grades (MSE to grade / 3 through a sigmoid), saved as ONNX with its
    tokenizer in out_dir, and registered so a rerank stage names it by inference_name = the folder's name. A plain
    torch loop: no trainer, no experiment tracker; `log(epoch, loss)` receives each epoch's mean loss."""
    import random

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pairs = [(r["query"], _text(d, field), r["grades"].get(str(d.get("source")), 0) / 3) for r in rows for d in r["documents"]]
    if len(pairs) < 20:
        return {"error": f"{len(pairs)} graded pairs; too few to train"}
    torch.manual_seed(0)
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.train()
    for ep in range(epochs):
        rng.shuffle(pairs)
        tot = 0.0
        for i in range(0, len(pairs), batch):
            chunk = pairs[i: i + batch]
            enc = tok([p[0] for p in chunk], [p[1] for p in chunk], padding=True, truncation=True, max_length=256,
                      return_tensors="pt")
            y = torch.tensor([p[2] for p in chunk], dtype=torch.float32)
            loss = torch.nn.functional.mse_loss(torch.sigmoid(model(**enc).logits.view(-1)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(chunk)
        losses.append(round(tot / len(pairs), 5))
        if log:
            log(ep, losses[-1])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out))
    model.eval()
    enc = tok(["a query"], ["a document"], return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc]

    class _Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *args):
            return self.m(**dict(zip(names, args))).logits

    torch.onnx.export(_Logits(model), tuple(enc[n] for n in names), str(out / "model.onnx"), input_names=names,
                      output_names=["logits"], dynamic_axes={n: {0: "b", 1: "t"} for n in names} | {"logits": {0: "b"}},
                      opset_version=17)
    name = out.name
    embed.RERANKERS[name] = (str(out), ("model.onnx",), "tokenizer.json", 256)
    embed.reranker.cache_clear()
    meta = {"inference_name": name, "base": base, "pairs": len(pairs), "epochs": epochs, "loss_by_epoch": losses,
            "target": "sigmoid(logit) to teacher grade / 3, MSE"}
    (out / "minipeek.json").write_text(json.dumps(meta, indent=1))
    return {**meta, "dir": str(out)}


def load_students(models_dir: str | Path) -> list[str]:
    """Register every student trained before (a folder with minipeek.json) so retrievers that name them run."""
    names = []
    for meta in Path(models_dir).glob("*/minipeek.json"):
        d = meta.parent
        embed.RERANKERS[d.name] = (str(d), ("model.onnx",), "tokenizer.json", 256)
        names.append(d.name)
    if names:
        embed.reranker.cache_clear()
    return names


def contract(svc, ns, retriever: str, dataset: list[dict], field: str = "source") -> dict:
    """The contract pass rate on human labels: a query passes when its top result is relevant, or when nothing is
    relevant and nothing is returned."""
    ok = 0
    for q in dataset:
        docs = svc.execute(ns, retriever, {"inputs": {"query": q["query"]}})["documents"]
        want = set(map(str, q.get("expect") or []))
        top = [str(d.get(field)) for d in docs[:1]]
        ok += (bool(top) and top[0] in want) if want else not top
    return {"pass_rate": round(ok / max(1, len(dataset)), 4), "queries": len(dataset)}


def with_students(stages: list[dict], reranker: str | None, min_score: float | None) -> list[dict]:
    """The retriever's stages with the students added: rerank (by the trained inference_name) before the cutoff, and
    score_threshold at the fitted min_score. A rerank stage already there gets the student's name."""
    out = copy.deepcopy(stages)
    rr = next((s for s in out if s.get("stage_id") == "rerank"), None)
    if reranker:
        if rr:
            rr.setdefault("parameters", {})["inference_name"] = reranker
        else:
            out.append({"stage_name": "student_rerank", "stage_id": "rerank", "stage_type": "sort",
                        "parameters": {"inference_name": reranker, "top_n": 20}})
    if min_score is not None:
        out.append({"stage_name": "no_match_flag", "stage_id": "score_threshold", "stage_type": "reduce",
                    "parameters": {"min_score": min_score}})
    return out


def run(svc, ns, retriever: str, human: list[dict], unlabelled: list[str], judge, k: int = 20,
        field: str = "source", models_dir: str | Path | None = None, reranker: bool = True) -> dict[str, Any]:
    """teach -> students -> gate on the human labels. Returns the record; the winning stages are applied as a new
    retriever named <retriever>-students when the students win."""
    rows = teach(svc, ns, retriever, unlabelled, judge, k, field)
    rec: dict[str, Any] = {"taught": len(rows), "judge_calls": judge.calls, "unjudged": judge.unjudged}
    rec["flag"] = fit_flag(rows)
    name = None
    if reranker:
        d = Path(models_dir or Path(svc.store.root) / "models") / f"{retriever}-student"
        rec["reranker"] = distil_reranker(rows, d, None)
        name = rec["reranker"].get("inference_name")
    r = svc._get(ns, "retrievers", retriever)
    base_stages = r["stages"]
    cand = with_students(base_stages, name, rec["flag"].get("min_score"))
    new_name, i = f"{retriever}-students", 1
    while ns.find("retrievers", new_name):
        i += 1
        new_name = f"{retriever}-students-{i}"
    svc.create_retriever(ns, {"retriever_name": new_name, "collection_identifiers": r["collection_ids"],
                              "stages": cand, "input_schema": r.get("input_schema") or {}})
    rec["baseline"] = contract(svc, ns, retriever, human, field)
    rec["students"] = contract(svc, ns, new_name, human, field)
    rec["kept"] = rec["students"]["pass_rate"] > rec["baseline"]["pass_rate"]
    rec["retriever"] = new_name if rec["kept"] else retriever
    # the run's record goes into the namespace's MVS, beside the teacher's annotations (mxp_training_runs), so it is
    # exported, queried and pushed like any collection; no outside tracker
    import secrets
    import time as _t

    rid = f"trn_{secrets.token_hex(6)}"
    signal_store.write(ns, TRAINING_RUNS, [{"document_id": rid, "training_run_id": rid, "retriever": retriever,
                                            "candidate_retriever": new_name, "signal_type": "training_run",
                                            "created_at": _t.time(), **{k: v for k, v in rec.items() if k != "retriever"},
                                            "shipped_retriever": rec["retriever"]}])
    rec["training_run_id"] = rid
    return rec


# ---- the customer shape (docs/TRAINING.md): two gated teachers, consensus truth, a cross-validated logistic flag over
# the features the collection's flat taxonomies wrote at ingest, deployed as json_transform plus score_threshold.

def load_answers(path: str | Path) -> dict[str, dict]:
    """A teacher's answers, one JSON object per line: {"id", "best", "relevant"} (the training spec's teacher.jsonl)."""
    return {r["id"]: r for r in map(json.loads, open(path)) if r.get("id")}


def flag_run(svc, ns, collection: str, *, rank: str, signals: list[str], rerankers: list[str] | None = None,
             fields: list[str] | None = None, matches: list | None = None, keys=None,
             teachers: dict[str, dict], gold: dict[str, set],
             given: dict[str, set] | None = None, id_field: str = "document_id", C: float = 0.1,
             reps: int = 25, student=None, student_reps: int = 3, train_on: str = "consensus",
             score_on: str | None = None, min_overlap: int = 10, unjudged: str = "keep",
             teacher_weight: float = 1.0, min_teachers: int = 2, cites: dict | None = None,
             eval_retriever: str | None = None, eval_dataset: str | None = None) -> dict[str, Any]:
    """Every document of `collection` is a query; its taxonomy assignments are the features. Teachers that fail the
    gate on `gold` are left out of the consensus. Reports the CV contract pass rate on the consensus truth (the
    decision number), the gold subset and the `given` truth, beside the raw rank-threshold baseline; fits the flag on
    every query, and records it with its deployable stages in mxp_training_runs. student: an oof_student(...)
    feature source; the flag with its out-of-fold scores is cross-validated too (cv_student, student_reps
    repetitions, since each split trains three students).

    train_on and score_on (the rule, 12-09: human labels score, teacher labels only train): score_on="human"
    splits and scores only the gold queries; train_on is "human", "teacher" (the gated consensus) or "both" (a query's
    human label where it has one, else the teachers'), and the held-out fold is never trained on. The defaults keep
    the earlier run: train and score on the consensus."""
    import numpy as np

    from . import flag

    rows = svc.list_documents(ns, collection, {"limit": 1_000_000})["results"]
    ids = [str(r.get(id_field)) for r in rows]
    # min_overlap: a teacher with fewer matched gold answers is not judged; unjudged="keep" keeps it (recorded), "drop"
    # leaves it out (training spec G14). Human-only training needs no teacher at all (G13).
    gates = {n: flag.gate_teacher(t, gold, min_overlap=min_overlap) for n, t in teachers.items()}
    kept = {n: t for n, t in teachers.items()
            if gates[n]["passed"] or (gates[n]["passed"] is None and unjudged == "keep")}
    if train_on == "human":
        score_on = score_on or "human"
    elif not kept:
        return {"error": "no teacher passed the gate", "gates": gates}
    cons = flag.consensus(kept, ids)
    spec = {"rank": rank, "signals": signals, "rerankers": rerankers or [], "fields": fields or [],
            "matches": [list(m) for m in matches or []], "keys": keys}
    feats = [flag.features(r, rank, signals, rerankers or [], fields or [], [tuple(m) for m in matches or []], keys)
             for r in rows]
    names = list(feats[0])
    X = np.array([[f[n] for n in names] for f in feats], dtype=float)
    top = [(flag.keys_of(r, rank, keys) or [None])[0] for r in rows]

    def truth(lab):
        return (np.array([top[i] in lab.get(ids[i], set()) for i in range(len(ids))]),
                np.array([bool(lab.get(ids[i])) for i in range(len(ids))]),
                np.array([ids[i] in lab for i in range(len(ids))]))

    if not any(top):
        return {"error": f"no query has a top pick for rank '{rank}': check the taxonomy prefix"
                         + (f" and that the documents carry {flag.key_path(keys, rank)}" if keys else ""), "gates": gates}
    truths = {"consensus": truth(cons["labels"])} if kept else {}
    if score_on is not None or train_on != "consensus":
        truths["human"] = truth(gold)
    if kept and train_on in ("teacher", "both"):
        # round 17's teacher truth: the served top fits, as at least min_teachers kept teachers all agree; a query they
        # split on is not a training row (the union consensus trains on their noise)
        agr = flag.agreed(kept, ids, dict(zip(ids, top)), min(min_teachers, len(kept)))
        truths["teacher"] = (np.array([bool(agr.get(q)) for q in ids]), np.array([bool(agr.get(q)) for q in ids]),
                             np.array([q in agr for q in ids]))
    for name, (h, m, _l) in truths.items():
        h, m = h[_l], m[_l]  # a source's labelled queries only
        if len(set(h)) < 2:
            return {"error": f"the {name} truth has only one class (served top relevant: {bool(h[0])} for every query); "
                             "the flag needs both", "gates": gates}
    if given:
        truths["given"] = truth(given)
    subsets = {"gold": [i for i, q in enumerate(ids) if q in gold]}
    rec: dict[str, Any] = {"queries": len(ids), "gates": gates, "teachers": sorted(kept),
                           "disagreements": cons["disagreements"], "features": names}
    sources = {"consensus": ["consensus"], "teacher": ["teacher"], "human": ["human"], "both": ["human", "teacher"]}
    if train_on not in sources:
        return {"error": f"train_on must be one of {', '.join(sorted(sources))}", "gates": gates}
    tr_names = sources[train_on]
    if score_on is not None and score_on not in truths:
        return {"error": f"score_on must be one of {', '.join(sorted(truths))}", "gates": gates}
    cvk = {"score_on": score_on, "teacher_weight": teacher_weight} if score_on else {}
    rec["train_on"], rec["score_on"] = train_on, score_on or "consensus"
    if "teacher" in truths:
        rec["teacher_rows"] = int(truths["teacher"][2].sum())
    rec["baseline"] = flag.cross_validate(None, truths, tr_names, reps=reps, subsets=subsets, raw=X[:, 0], **cvk)
    folds: list = []
    hook = ({"on_fold": lambda te, sc, m, cut: folds.append((te, sc, m, cut))} if eval_retriever and eval_dataset
            and score_on else {})
    rec["cv"] = flag.cross_validate(X, truths, tr_names, C=C, reps=reps, subsets=subsets, **cvk, **hook)
    if folds:
        rec["cv_eval"] = eval_folds(svc, ns, eval_retriever, eval_dataset, folds, ids, names, spec, C, id_field)
    rec["cutoff_cv"] = rec["cv"].pop("cutoff", None)
    if student is not None:
        rec["cv_student"] = flag.cross_validate(X, truths, tr_names, C=C, reps=student_reps, subsets=subsets,
                                                extra=student, **cvk)
        rec["cv_student"].pop("cutoff", None)
    rec["baseline"].pop("cutoff", None)
    # the deployed flag fits on every query the training sources labelled (the human rows win where both did)
    lab_any = np.zeros(len(ids), bool)
    fit_hit, fit_match = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    for nm in reversed(tr_names):
        h, m_, lab = truths[nm]
        fit_hit, fit_match, lab_any = np.where(lab, h, fit_hit), np.where(lab, m_, fit_match), lab_any | lab
    if train_on == "consensus" and not score_on:  # the earlier run: every query, an unanswered one as no match
        lab_any, fit_hit, fit_match = np.ones(len(ids), bool), truths["consensus"][0], truths["consensus"][1]
    w = cut_rows = None
    if score_on and train_on != "consensus":
        rows_i = np.flatnonzero(lab_any)
        own = truths[score_on][2][rows_i]
        w = np.where(own, 1.0, float(teacher_weight))
        cut_rows = [k for k in range(len(rows_i)) if own[k]]
        hs_, ms_ = truths[score_on][0][rows_i], truths[score_on][1][rows_i]
        fit_hit_c, fit_match_c = fit_hit.copy(), fit_match.copy()  # the cutoff reads the human labels on human rows
        fit_hit_c[rows_i[own]], fit_match_c[rows_i[own]] = hs_[own], ms_[own]
        fit_hit, fit_match = fit_hit_c, fit_match_c
    model = flag.fit(X[lab_any], names, fit_hit[lab_any], fit_match[lab_any], C=C, spec=spec, w=w, cut_rows=cut_rows)
    rec["model"] = model
    rec["stages"] = flag.stages(model)
    key = score_on or "consensus"
    rec["kept"] = rec["cv"][key]["pass_rate"] > rec["baseline"][key]["pass_rate"]
    import secrets
    import time as _t

    # what the run read (R3): the frozen datasets, and the namespace's content as one integrity digest
    if cites:
        rec["datasets"] = cites
    try:
        from . import integrity

        rec["namespace_digest"] = integrity.of_namespace(ns)["digest"]
    except Exception as e:  # noqa: BLE001 - a run is still recorded; the record says why it has no digest
        rec["namespace_digest"] = None
        rec["namespace_digest_error"] = str(e)[:200]
    rid = f"trn_{secrets.token_hex(6)}"
    signal_store.write(ns, TRAINING_RUNS, [{"document_id": rid, "training_run_id": rid, "kind": "flag",
                                            "collection": collection, "signal_type": "training_run",
                                            "created_at": _t.time(), **rec}])
    rec["training_run_id"] = rid
    return rec


# ---- a student reranker, out of fold (training spec round 14) --------------------------------------------------------

def student_target(teachers: dict[str, dict], qid: str, cid: str) -> float:
    """The share of teachers that call cid relevant to qid (relevant or best): 1, 0.5 or 0 with two teachers."""
    votes = [cid in set(t[qid].get("relevant") or []) | ({t[qid].get("best")} - {None}) for t in teachers.values() if qid in t]
    return sum(votes) / len(votes) if votes else 0.0


def torch_student(pairs: list[tuple[str, str, float]], base: str = defaults.get("students.reranker_base"),
                  epochs: int = 2, batch: int = 16, lr: float = 2e-5):
    """A cross-encoder trained on (query, candidate text, target) with BCE on the logit; -> score(pairs) -> floats."""
    import random

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(0)
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = list(pairs)
    model.train()
    for _ in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), batch):
            chunk = data[i: i + batch]
            enc = tok([p[0] for p in chunk], [p[1] for p in chunk], padding=True, truncation=True, max_length=384,
                      return_tensors="pt")
            y = torch.tensor([p[2] for p in chunk], dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.view(-1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    def score(qd: list[tuple[str, str]]) -> list[float]:
        with torch.no_grad():
            enc = tok([q for q, _ in qd], [d for _, d in qd], padding=True, truncation=True, max_length=384,
                      return_tensors="pt")
            return model(**enc).logits.view(-1).tolist()

    return score


def oof_student(queries: list[dict], teachers: dict[str, dict], trainer=torch_student):
    """queries: [{"id", "query", "candidates": [(cid, text), ...]}] in the flag's row order, candidates ranked (the
    first is the served top). -> extra(tr, te) for flag.cross_validate: two features per query, the student's max
    over the candidates and its score for the top. The training fold's scores come from an inner 2-fold (each half
    scored by a student trained on the other half); the held-out fold's from a student trained on the whole training
    fold. trainer(pairs) -> score(qd); torch_student by default."""
    import numpy as np

    def pairs(idx):
        return [(queries[i]["query"][:800], text, student_target(teachers, queries[i]["id"], cid))
                for i in idx for cid, text in queries[i]["candidates"]]

    def feats(score, idx, out):
        for i in idx:
            c = queries[i]["candidates"]
            s = score([(queries[i]["query"][:800], text) for _, text in c]) if c else [0.0]
            out[i] = [float(np.max(s)), float(s[0])]

    def extra(tr, te):
        out: dict[int, list] = {}
        half = len(tr) // 2
        inner = (list(tr[:half]), list(tr[half:]))
        for a, b in (inner, inner[::-1]):
            feats(trainer(pairs(a)), b, out)
        feats(trainer(pairs(tr)), te, out)
        return np.array([out.get(i, [0.0, 0.0]) for i in range(len(queries))])

    return extra


# ---- labels from frozen evaluation datasets (training spec R1 and R3) -----------------------------------------------

def _doc_keys(ns, doc_ids: set[str], key_field: str | None) -> dict[str, str]:
    """document_id -> the shared key a ranked list carries (key_field on the labelled document, e.g. vid)."""
    if not key_field:
        return {d: d for d in doc_ids}
    out, left = {}, set(doc_ids)
    for c in ns.list("collections"):
        if not left:
            break
        for r in ns.rows("collections", c["collection_id"]):
            d = r.get("document_id")
            if d in left and r.get(key_field) is not None:
                out[d] = str(r[key_field])
                left.discard(d)
    return out


def fetch_dataset(api: str, dataset_id: str, namespace: str, key: str | None = None) -> dict:
    """A frozen evaluation dataset as any Mixpeek host serves it: GET /v1/retrievers/evaluations/datasets/{id}, the
    same route on minipeek and on Mixpeek Cloud, so training reads the labels a host froze by changing only the host."""
    import os

    from .push import _req

    return _req(api, key or os.environ.get("MIXPEEK_API_KEY", ""), namespace, "GET",
                f"/v1/retrievers/evaluations/datasets/{dataset_id}")


def labels_from_dataset(ns, dataset_id, *, id_field: str, key_field: str | None = None,
                        sources: list[str] | None = None) -> dict:
    """A frozen evaluation dataset (eval_datasets, from annotations as of a cutoff) as flag_run's inputs:
    gold {query: relevant keys} from the dataset's queries and its marked no-answer queries (an empty set), and
    answers {source: {query: {best, relevant}}} per annotation source from metadata.provenance (a source's relevant
    labels; no_answer is best None). A query is the row whose id_field equals its query_input's id_field. The record
    names the dataset, its as_of and its content hash, so a run can cite exactly what it trained on."""
    import hashlib
    import json

    from . import eval_datasets

    d = dataset_id if isinstance(dataset_id, dict) else eval_datasets.get(ns, dataset_id)  # a record from any host
    dataset_id = d.get("dataset_id")
    meta = d.get("metadata") or {}

    def qid(q):
        qi = q.get("query_input") or {}
        return str(qi.get(id_field) if id_field in qi else next(iter(qi.values()), q.get("query_id")))
    entries = [(q["query_id"], qid(q), q.get("relevant_documents") or []) for q in d["queries"]]
    entries += [(q["query_id"], qid(q), []) for q in meta.get("no_answer_queries") or []]
    prov = meta.get("provenance") or {}
    docs = {x for _, _, rel in entries for x in rel} | {x for p in prov.values() for x in p if x != "no_answer"}
    key = _doc_keys(ns, docs, key_field)
    gold = {a: {key[x] for x in rel if x in key} for _, a, rel in entries}
    # the teacher's best pick is payload.best on its annotation (LABELS.md), read from the annotation itself since
    # provenance keeps only label and source; without it, best is the first relevant label in the record's order
    from . import signal_store as _ss

    best_of = {r["annotation_id"]: bool((r.get("payload") or {}).get("best"))
               for r in _ss.rows(ns, _ss.ANNOTATIONS) if r.get("annotation_id")} if prov else {}
    marked = 0
    answers: dict[str, dict] = {}
    for q_id, a, _ in entries:
        for doc, anns in (prov.get(q_id) or {}).items():
            for ann in anns:
                src = str(ann.get("source"))
                if sources and src not in sources:
                    continue
                ans = answers.setdefault(src, {}).setdefault(a, {"best": None, "relevant": []})
                if doc != "no_answer" and ann.get("label") == "relevant" and doc in key:
                    ans["relevant"].append(key[doc])
                    if best_of.get(ann.get("annotation_id")):
                        ans["best"], marked = key[doc], marked + 1
                    elif ans["best"] is None:
                        ans["best"] = key[doc]
    digest = hashlib.sha256(json.dumps(d["queries"], sort_keys=True).encode()).hexdigest()[:16]
    return {"gold": gold, "answers": answers,
            "cite": {"dataset_id": dataset_id, "dataset_name": d.get("dataset_name"), "as_of": meta.get("as_of"),
                     "queries": len(entries), "content_sha": digest, "unmapped_documents": len(docs - set(key)),
                     "best_marked": marked}}


def eval_folds(svc, ns, retriever: str, dataset: str, folds: list, ids: list[str], names: list[str], spec: dict,
               C: float, id_field: str) -> dict:
    """Training spec R6: each CV fold scored by Mixpeek's evaluations API, not by the flag's own contract. A fold's model
    becomes the retriever's flag stages (match_flag, no_match_cutoff replaced), and runs as an evaluation candidate
    over the human dataset with metrics hit at 1 and unjudged "false" (an unjudged top counts as wrong). The fold's
    score is pass_rate_at_1 over its held-out queries: a hit at 1 for an answerable query, nothing returned for one
    marked no_answer."""
    import statistics

    from . import eval_datasets, evaluations, flag

    r = svc._get(ns, "retrievers", retriever)
    base = r["stages"]
    names_in = [s.get("stage_name") for s in base]
    if "match_flag" not in names_in or "no_match_cutoff" not in names_in:
        return {"error": f"retriever {retriever} has no match_flag and no_match_cutoff stages to replace"}
    d = eval_datasets.get(ns, dataset)
    q_art = {q["query_id"]: str((q.get("query_input") or {}).get(id_field))
             for q in list(d["queries"]) + list((d.get("metadata") or {}).get("no_answer_queries") or [])}
    cands = []
    for i, (te, sc, m, cut) in enumerate(folds):
        model = {"spec": spec, "features": names, "mean": sc.mean_.tolist(), "sd": sc.scale_.tolist(),
                 "weights": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "cutoff": float(cut), "C": C}
        new = {s["stage_name"]: s for s in flag.stages(model)}
        cands.append({"name": f"fold{i}", "stages": [new.get(s.get("stage_name"), s) for s in base]})
    evals, scores = [], []
    cfg = {"metrics": ["hit"], "k_values": [1], "unjudged": "false"}
    for j in range(0, len(cands), 10):
        out = evaluations.run(svc, ns, r["retriever_id"], {"dataset_name": d["dataset_id"], "evaluation_config": cfg,
                                                          "candidates": cands[j: j + 10]})
        evals += [c["evaluation_id"] for c in out["candidates"]]
    for (te, *_), eid in zip(folds, evals):
        held = {ids[i] for i in te}
        rows = [x for x in evaluations.get(ns, r["retriever_id"], eid)["query_results"]
                if q_art.get(x.get("query_id")) in held and x.get("status") != "skipped"]
        passed = [(x.get("retrieved_count", 1) == 0) if x.get("no_answer") else bool((x.get("metrics") or {}).get("hit_at_1"))
                  for x in rows]
        if passed:
            scores.append(sum(passed) / len(passed))
    return {"pass_rate_at_1": round(statistics.mean(scores), 4) if scores else None,
            "sd": round(statistics.pstdev(scores), 4) if scores else None, "folds": len(scores),
            "metric": "evaluations pass_rate_at_1, unjudged false, per held-out fold", "dataset_id": d["dataset_id"],
            "retriever_id": r["retriever_id"], "evaluation_ids": evals}



# ---- promotion, gated (training spec R8) ----------------------------------------------------------------------------

def run_score(run: dict) -> float | None:
    """A training run's score: its evaluations pass_rate_at_1 when it has one (R6), else its CV pass rate on the truth
    it was scored on."""
    ev = (run.get("cv_eval") or {}).get("pass_rate_at_1")
    if ev is not None:
        return float(ev)
    cv = (run.get("cv") or {}).get(run.get("score_on") or "consensus") or {}
    return cv.get("pass_rate")


def promote(svc, ns, run_id: str, retriever: str, bar: float, stage: str = "shadow") -> dict:
    """A training run's flag into the retriever, gated: its score is at least `bar` and at least the score of the
    run promoted last on this retriever. Then its stages (match_flag, no_match_cutoff) become a planner candidate,
    released at `stage` (shadow first: it serves the default path and records what the candidate would have done).
    Uses PATCH /v1/retrievers/{id} with the planner block, as on Mixpeek. The run's record gets the decision, the
    score it was judged on, the manifest diff and its hash."""
    import difflib
    import hashlib

    runs = signal_store.rows(ns, TRAINING_RUNS)
    run = next((r for r in runs if r.get("training_run_id") == run_id), None)
    if run is None:
        raise KeyError(f"training run '{run_id}' not found")
    r = svc._get(ns, "retrievers", retriever)
    score = run_score(run)
    prior = sorted((x for x in runs if (x.get("promotion") or {}).get("status") == "promoted"
                    and (x.get("promotion") or {}).get("retriever_id") == r["retriever_id"]),
                   key=lambda x: (x.get("promotion") or {}).get("at") or 0)
    deployed = prior[-1] if prior else None
    deployed_score = run_score(deployed) if deployed else None
    decision = {"retriever_id": r["retriever_id"], "at": time.time(), "score": score, "bar": bar,
                "deployed_run": deployed and deployed["training_run_id"], "deployed_score": deployed_score}
    why = None
    if score is None:
        why = "the run has no score"
    elif score < bar:
        why = f"score {score} is under the bar {bar}"
    elif deployed_score is not None and score < deployed_score:
        why = f"score {score} is under the deployed run's {deployed_score} ({deployed['training_run_id']})"
    if why:
        decision.update(status="refused", why=why)
    else:
        new = {s["stage_name"]: s for s in run.get("stages") or []}
        base = r["stages"]
        if not set(new) <= {s.get("stage_name") for s in base}:
            decision.update(status="refused", why=f"retriever {retriever} has no {sorted(set(new))} stages to replace")
        else:
            before = svc.export_manifest(ns, seed=False)
            name = f"flag-{run_id}"
            planner = dict(r.get("planner") or {})
            cands = [c for c in planner.get("candidates") or [] if not str(c.get("name", "")).startswith("flag-")]
            cands.append({"name": name, "stages": [new.get(s.get("stage_name"), s) for s in base]})
            planner.update(candidates=cands[-4:], release={"candidate": name, "stage": stage})
            planner.setdefault("adaptation", "off")
            svc.patch_retriever(ns, r["retriever_id"], {"planner": planner})
            after = svc.export_manifest(ns, seed=False)
            diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), "before", "after"))
            decision.update(status="promoted", candidate=name, release_stage=stage, manifest_diff=diff,
                            manifest_sha=hashlib.sha256(after.encode()).hexdigest()[:16])
    signal_store.write(ns, TRAINING_RUNS, [{**run, "promotion": decision}])
    return decision
