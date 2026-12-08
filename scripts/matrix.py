"""The entry-point matrix: explore from many starting points, each row scored on the truth afterwards.

    python scripts/matrix.py [--ci] [--only id,id] [--data DIR] [--out results.json] [--md results.md]
                             [--check baseline.json]

Each scenario in matrix/scenarios.yaml runs in a process of its own (so its wall time and peak memory are its own):
build the dataset (matrix/build.py), give explore what the row says it sees (labelled examples, the questions alone,
nothing, a noisy copy, or five files), let it run to diminishing returns, then score its winner and the naive
decomposition (round 0) on the truth: the held-out third for labelled rows, every question for the others.

Recorded per row: rounds to diminishing returns, the winner's tree and depth, truth score against the naive baseline,
wall time, peak memory, model cost, and whether it was one shot (finished in one call with no correction, winner at
least as good as naive on the truth, inside any latency budget).

--ci runs the synthetic rows with the hash embedder (the bytes are fixed, so the numbers are too); --check fails when a
row that was one shot in the baseline file no longer is.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MINIPEEK_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "matrix"))

import yaml  # noqa: E402


def scenarios(ci: bool, only: list[str] | None) -> list[dict]:
    rows = yaml.safe_load((ROOT / "matrix" / "scenarios.yaml").read_text())["scenarios"]
    if only:
        rows = [r for r in rows if r["id"] in only]
    elif ci:
        rows = [r for r in rows if r.get("ci")]
    return rows


# ---- what explore sees ---------------------------------------------------------------------------------------------------

def _names(samples: Path) -> list[str]:
    from minipeek.explore import read_samples

    return sorted({o["source"] for v in read_samples(str(samples)).values() for o in v})


def view(sc: dict, built: Path, truth: list[dict], work: Path) -> tuple[Path, list | None, list[dict]]:
    """(samples dir, examples for explore, truth to score on) for the scenario's examples mode."""
    src = built / "samples"
    mode = sc["examples"]
    if mode in ("labelled", "questions", "none"):
        ex = truth if mode == "labelled" else [{"query": t["query"], "expect": []} for t in truth] if mode == "questions" else None
        return src, ex, truth
    s = work / "samples"
    if s.exists():
        shutil.rmtree(s)
    rng = random.Random(sc["id"])
    if mode == "tiny":
        counts: dict[str, int] = {}
        for t in truth:
            for e in t["expect"]:
                counts[e] = counts.get(e, 0) + 1
        keep = set(sorted(counts, key=lambda n: (-counts[n], n))[:5])
        _copy_subset(src, s, keep)
        sub = [{**t, "expect": [e for e in t["expect"] if e in keep]} for t in truth]
        sub = [t for t in sub if t["expect"]]
        return s, sub, sub
    if mode == "noisy":
        shutil.copytree(src, s, symlinks=True)
        _distractors(s, rng, max(3, len(_names(src)) // 5))
        names = _names(src)
        ex = []
        for t in truth:
            e = list(t["expect"])
            if e and rng.random() < 0.25:
                e = [rng.choice([n for n in names if n not in e] or names)]
            ex.append({"query": t["query"], "expect": e})
        return s, ex, truth
    raise ValueError(f"examples mode {mode!r}")


def _copy_subset(src: Path, dst: Path, keep: set[str]) -> None:
    dst.mkdir(parents=True)
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.name.startswith("."):  # ._name: the AppleDouble a macOS tar carries beside each file
            continue
        rel = p.relative_to(src)
        if p.suffix in (".jsonl",):
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            rows = [r for r in rows if str(r.get("id")) in keep]
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            (dst / rel).write_text("".join(json.dumps(r) + "\n" for r in rows))
        elif p.name in keep or p.with_suffix(p.suffix).name in keep or any(p.stem == Path(k).stem for k in keep) or len(rel.parts) > 1:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(p, dst / rel)


def _distractors(s: Path, rng: random.Random, n: int) -> None:
    """Unrelated files of the same kind as the samples: junk text, noise images, test-pattern video, a hum."""
    files = [p for p in s.rglob("*") if p.is_file() or p.is_symlink()]
    exts = {p.suffix.lower() for p in files}
    words = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor".split()
    for i in range(n):
        if ".jsonl" in exts:
            f = next(p for p in files if p.suffix == ".jsonl")
            with open(f, "a") as fh:
                fh.write(json.dumps({"id": f"junk-{i}", "title": " ".join(rng.choice(words) for _ in range(5))}) + "\n")
        elif exts & {".txt", ".md"}:
            (s / f"junk-{i}.txt").write_text(" ".join(rng.choice(words) for _ in range(60)))
        elif exts & {".jpg", ".png"}:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"nullsrc=s=64x64,geq=random(1)*255:128:128",
                            "-frames:v", "1", str(s / f"junk-{i}.jpg")], check=True, timeout=60)
        elif ".mp4" in exts:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=96x64:d=4:r=5", "-pix_fmt", "yuv420p",
                            str(s / f"junk-{i}.mp4")], check=True, timeout=60)
        elif ".wav" in exts:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f={200 + 40 * i}:d=8", str(s / f"junk-{i}.wav")],
                           check=True, timeout=60)


# ---- one row ---------------------------------------------------------------------------------------------------------

def run_one(sc: dict, data: Path) -> dict:
    import build as mb
    from minipeek import explore as ex
    from minipeek.evaluate import _agg, heldout_ids, score_query
    from minipeek.service import Service
    from minipeek.store import Store

    built = data / sc["dataset"]
    t0 = time.time()
    truth = mb.build(sc["dataset"], built)
    build_s = round(time.time() - t0, 1)
    work = Path(tempfile.mkdtemp(prefix=f"matrix-{sc['id']}-"))
    samples, examples, score_truth = view(sc, built, truth, work)
    svc = Service(Store(str(work / "home")))
    crit = sc.get("criteria")
    k = sc.get("k") or (crit.get("k") if isinstance(crit, dict) else None)
    # every row gets a time budget inside the runner's per-row limit, so explore finishes with its best rather than
    # being killed (plain-words criteria are the judge's)
    crit = {**({"judge": crit} if isinstance(crit, str) else (crit or {})), "max_minutes": sc.get("max_minutes", 75)}
    out: dict = {"id": sc["id"], "dataset": sc["dataset"], "examples": sc["examples"], "criteria": crit, "goal": sc["goal"],
                 "questions": len(truth), "build_s": build_s}
    t1 = time.time()
    if sc.get("no_key"):  # the row is about running with no model key at all
        for v in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "MINIPEEK_LLM"):
            os.environ.pop(v, None)
    api = os.environ.get("MATRIX_MIXPEEK_API") if sc.get("confirm") else None
    out["confirm_on"] = api
    try:
        rec = ex.explore(svc, sc["goal"], str(samples), examples, name=sc["id"], k=k, criteria=crit,
                         max_rounds=int(sc.get("max_rounds") or 6), mixpeek_api=api)
    except Exception as e:  # a row that fails is recorded, never dropped
        out.update({"status": "failed", "error": f"{type(e).__name__}: {str(e)[:600]}", "explore_s": round(time.time() - t1, 1),
                    "one_shot": False})
        return out
    out["explore_s"] = round(time.time() - t1, 1)
    metric = rec["criteria"]["metric"]
    kk = rec["k"]
    # the naive decomposition, applied beside the winner (vectors are cached, so this is quick)
    objs = ex.read_samples(str(samples))
    base_cfg = ex.baseline_config(objs)
    variant = {"layers": ex.layers_for(base_cfg, objs), "fusion": "rrf", "text_field": ex._text_field(base_cfg, objs)}
    svc.apply_manifest(ex.manifest(f"{rec['namespace']}-naive", objs, variant, kk, sc["goal"]))
    labelled_in = sc["examples"] in ("labelled", "noisy", "tiny")
    qids = [f"q{i + 1:02d}" for i in range(len(score_truth))]
    if labelled_in and len(qids) >= 9:  # the third explore held back (it scores the same ids the same way)
        held, truth_on = heldout_ids(rec["name"], qids), "held-out"
    elif labelled_in:
        held, truth_on = set(qids), "every question (under 9: explore holds none back, so these are its tuning questions)"
    else:
        held, truth_on = set(qids), "every question (explore saw none of the answers)"
    on = [t for q, t in zip(qids, score_truth) if q in held]

    def truth_score(ns_name: str, retr: str) -> dict:
        ns = svc.ns(ns_name)
        rows = []
        for t in on:
            t2 = time.time()
            got = [d.get("source") for d in svc.execute(ns, retr, {"inputs": {"query": t["query"]}})["documents"]]
            rows.append({**score_query(got, set(t["expect"]), kk), "ms": (time.time() - t2) * 1000})
        return _agg(rows)

    win = truth_score(rec["namespace"], rec["retriever"]) if on else {}
    naive = truth_score(f"{rec['namespace']}-naive", "search") if on else {}
    budget = rec["criteria"].get("max_query_ms")
    winner_row = next((v for v in rec["variants"] if v["id"] == rec["winner"]), {})
    last_gain = max((r["round"] for r in rec["rounds"] if r.get("kept")), default=0)
    out.update({
        "status": rec["status"], "metric": metric, "k": kk, "self_check": rec["self_check"],
        "winner": rec["winner"], "tree": rec.get("tree_text"), "depth": rec.get("depth"), "tree_json": rec.get("tree"),
        "registry": rec.get("registry"),  # the lookup, what the run picked and whether it won (use_evals.py)
        "rounds_run": len(rec["rounds"]) - 1, "rounds_to_plateau": last_gain, "decompositions_tried": len(rec["variants"]),
        "stopped": rec.get("stopped"), "truth_on": truth_on,
        "truth_queries": len(on), "winner_truth": win.get(metric), "naive_truth": naive.get(metric),
        "winner_truth_f2": win.get("f2"), "naive_truth_f2": naive.get("f2"),
        "winner_p95_ms": winner_row.get("p95_ms"), "explore_heldout": rec.get("heldout"),
        "warnings": rec.get("warnings")[:5], "judge": rec.get("judge"), "judge_error": rec["criteria"].get("judge_error"),
        "variant_errors": [f"{v['id']}: {v['error'][:160]}" for v in rec["variants"] if v.get("error")][:5],
        "llm_usd": round(((rec.get("profile") or {}).get("counts") or {}).get("llm_usd") or 0.0, 4),
        "experiment": rec["id"],
        "evidence": rec.get("evidence"), "climbed_on": rec.get("climbed_on"),
        "label_audit": {kk: (len(v) if kk == "suspect" else v) for kk, v in (rec.get("label_audit") or {}).items()},
        "examples_from": rec.get("examples_from"),
        "mixpeek": ({kk: v for kk, v in rec["mixpeek"].items() if kk in ("picked", "note", "error", "kept_namespace", "seconds")}
                    | {"finalists": {lbl: {kk: f.get(kk) for kk in ("id", "score", "same_top_k_as_local", "same_order_as_local")}
                                     for lbl, f in (rec["mixpeek"].get("finalists") or {}).items()}}
                    if rec.get("mixpeek") else None),
    })
    reasons = []
    if not on:
        reasons.append("no truth questions to score on")
    elif (win.get(metric) or 0) + 1e-9 < (naive.get(metric) or 0):
        reasons.append(f"winner {win.get(metric)} < naive {naive.get(metric)} {metric} on the truth")
    if budget and (winner_row.get("p95_ms") or 0) > budget:
        reasons.append(f"p95 {winner_row.get('p95_ms')} ms over the {budget} ms budget")
    unmatched = [w for w in rec.get("warnings") or [] if w.startswith("example ") and "no sample matches" in w]
    if unmatched:  # the label audit's own report is a warning too, and isn't one of these
        reasons.append(f"{len(unmatched)} example(s) did not match a sample")
    if rec["criteria"].get("judge_error"):
        reasons.append("the judge could not run: " + rec["criteria"]["judge_error"][:120])
    if api and (rec.get("mixpeek") or {}).get("error"):
        reasons.append("not confirmed on Mixpeek: " + rec["mixpeek"]["error"][:120])
    out["one_shot"] = not reasons
    out["not_one_shot_because"] = reasons
    # a tie with naive is a tie: one shot (nothing went wrong) and no win
    if on:
        d = (win.get(metric) or 0) - (naive.get(metric) or 0)
        out["outcome"] = "win" if d > 1e-9 else ("tie" if d > -1e-9 else "loss")

    def searched(nodes):  # leaf-to-root count of the tiers a search reads, over a tree's buckets
        n = 0
        for x in nodes or []:
            n += int(bool(x.get("searched"))) + searched(x.get("children"))
        return n
    out["branches"] = sum(searched(b.get("children")) for b in rec.get("tree") or [])
    flat = [v for v in rec["variants"] if "score" in v and not v.get("probe") and not v.get("over_budget") and v.get("depth") == 1]
    if flat:
        best1 = max(flat, key=lambda v: v["score"].get(metric) or 0)
        out["best_one_tier"] = {"id": best1["id"], "tuning": best1["score"].get(metric),
                                "winner_tuning": (winner_row.get("score") or {}).get(metric)}
    shutil.rmtree(work, ignore_errors=True)
    return out


def child(sc: dict, data: Path, timeout: int) -> dict:
    """Run one row in a process of its own; its wall time and peak memory are measured from outside."""
    spec = Path(tempfile.mkstemp(prefix="matrix-spec-", suffix=".json")[1])
    res = Path(tempfile.mkstemp(prefix="matrix-res-", suffix=".json")[1])
    spec.write_text(json.dumps({"scenario": sc, "data": str(data), "out": str(res)}))
    t0 = time.time()
    errf = Path(tempfile.mkstemp(prefix="matrix-err-", suffix=".log")[1])
    with open(errf, "wb") as fe:
        p = subprocess.Popen([sys.executable, __file__, "--run-one", str(spec)], stdout=subprocess.DEVNULL, stderr=fe)
    import threading

    timer = threading.Timer(timeout, p.kill)
    timer.start()
    _pid, _status, ru = os.wait4(p.pid, 0)  # this child's own peak memory, not the run's
    timer.cancel()
    peak_mb = round(ru.ru_maxrss / (1 << 20) if sys.platform == "darwin" else ru.ru_maxrss / 1024, 1)
    err = errf.read_bytes()
    errf.unlink(missing_ok=True)
    try:
        out = json.loads(res.read_text())
    except (ValueError, OSError):
        out = {"id": sc["id"], "status": "crashed", "one_shot": False,
               "error": err.decode(errors="replace")[-800:] or f"exit status {_status}"}
    out["wall_s"] = round(time.time() - t0, 1)
    out["peak_rss_mb"] = peak_mb
    spec.unlink(missing_ok=True)
    res.unlink(missing_ok=True)
    return out


def _ev(r: dict) -> str:
    e = r.get("evidence") or {}
    if not e:
        return ""
    if e.get("strength") == "none" and "better" not in e:
        return "round 0 kept"
    return f"{e.get('strength')}: +{e.get('better')}/-{e.get('worse')} of {e.get('questions')}, p={e.get('p')}"


def _b1(r: dict) -> str:
    b = r.get("best_one_tier") or {}
    if not b or b.get("tuning") is None:
        return ""
    return f"{b['id']} {b['tuning']:.3f} vs {b.get('winner_tuning') or 0:.3f}"


def table(rows: list[dict]) -> str:
    one = sum(1 for r in rows if r.get("one_shot"))
    wins = sum(1 for r in rows if r.get("one_shot") and r.get("outcome") == "win")
    ties = sum(1 for r in rows if r.get("one_shot") and r.get("outcome") == "tie")
    lines = [f"{one} of {len(rows)} rows one shot: {wins} beat naive on the truth, {ties} tied it.", "",
             "| row | data | sees | metric | rounds | tree (winner) | depth | branches | best one-tier (tuning) | truth: winner vs naive | evidence | wall s | peak MB | USD | one shot |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") not in ("done",):
            lines.append(f"| {r['id']} | {r.get('dataset', '')} | {r.get('examples', '')} | | | {r.get('status')}: {str(r.get('error', ''))[:90]} | | | | | | "
                         f"{r.get('wall_s', '')} | {r.get('peak_rss_mb', '')} | | no |")
            continue
        wt, nt = r.get("winner_truth"), r.get("naive_truth")
        lines.append(f"| {r['id']} | {r['dataset']} | {r['examples']} | {r['metric']}@{r['k']} | {r['rounds_to_plateau']}/{r['rounds_run']} | "
                     f"{r.get('tree') or ''} ({r['winner']}) | {r.get('depth')} | {r.get('branches', '')} | {_b1(r)} | "
                     f"{'' if wt is None else f'{wt:.3f}'} vs {'' if nt is None else f'{nt:.3f}'} | {_ev(r)} | {r.get('wall_s')} | {r.get('peak_rss_mb')} | "
                     f"{r.get('llm_usd') or 0:.3f} | {(r.get('outcome') or 'yes') if r.get('one_shot') else 'no: ' + '; '.join(r.get('not_one_shot_because') or [])[:120]} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci", action="store_true", help="the synthetic rows, hash embedder")
    ap.add_argument("--only", help="comma-separated row ids")
    ap.add_argument("--data", default=str(Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "matrix-data"))
    ap.add_argument("--out")
    ap.add_argument("--md")
    ap.add_argument("--check", help="a results file: fail when a row it records as one shot no longer is")
    ap.add_argument("--timeout", type=int, default=5400, help="seconds per row")
    ap.add_argument("--run-one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.run_one:
        spec = json.loads(Path(a.run_one).read_text())
        Path(spec["out"]).write_text(json.dumps(run_one(spec["scenario"], Path(spec["data"])), default=str))
        return 0
    if a.ci:
        os.environ.setdefault("MINIPEEK_EMBEDDINGS", "hash")
    data = Path(a.data).expanduser()
    rows = []
    for sc in scenarios(a.ci, a.only.split(",") if a.only else None):
        print(f"{sc['id']}: running", file=sys.stderr, flush=True)
        r = child(sc, data, a.timeout)
        rows.append(r)
        print(f"{sc['id']}: {r.get('status')} {r.get('winner', '')} truth {r.get('winner_truth')} vs naive {r.get('naive_truth')} "
              f"one_shot={r.get('one_shot')} {r.get('wall_s')} s {r.get('error', '')[:200] if r.get('error') else ''}", file=sys.stderr, flush=True)
        if a.out:  # written after every row, so a long run can be read while it goes
            Path(a.out).write_text(json.dumps({"embeddings": os.environ.get("MINIPEEK_EMBEDDINGS", "auto"), "rows": rows}, indent=1, default=str))
    md = table(rows)
    print(md)
    if a.md:
        Path(a.md).write_text(md + "\n")
    if a.check:
        base = {r["id"]: r for r in json.loads(Path(a.check).read_text())["rows"]}
        lost = [r["id"] for r in rows if base.get(r["id"], {}).get("one_shot") and not r.get("one_shot")]
        if lost:
            print(f"no longer one shot: {', '.join(lost)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
