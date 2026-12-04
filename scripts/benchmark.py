"""explore on public retrieval benchmarks (BEIR format), so "the best decomposition" has an outside yardstick.

    python scripts/benchmark.py scifact [--queries 100] [--out bench.json]

Reads the dataset from the Hugging Face cache (mteb/<name>: corpus.jsonl, queries.jsonl, qrels/test.jsonl), writes
it as a user would hand it over (the corpus as rows, the test queries as examples.json), runs explore with k = 10,
and reports NDCG@10 per decomposition tried, so the winner can be compared with published scores for the same model.
"""

from __future__ import annotations

import os

# a shared machine: every thread pool capped at 4 unless the caller says otherwise (a full-core run belongs on a box of its own)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MINIPEEK_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load(name: str):
    from huggingface_hub import snapshot_download

    d = Path(snapshot_download(f"mteb/{name}", repo_type="dataset"))
    corpus = [json.loads(x) for x in (d / "corpus.jsonl").read_text().splitlines() if x.strip()]
    queries = {q["_id"]: q["text"] for q in (json.loads(x) for x in (d / "queries.jsonl").read_text().splitlines() if x.strip())}
    rel: dict[str, list[str]] = {}
    for x in (d / "qrels" / "test.jsonl").read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if float(r.get("score", 1)) > 0:
                rel.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
    return corpus, queries, rel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--queries", type=int, default=100, help="test queries to use (a seeded sample); 0 for all")
    ap.add_argument("--out")
    a = ap.parse_args()
    corpus, queries, rel = load(a.name)
    qids = sorted(q for q in rel if q in queries)
    if a.queries and a.queries < len(qids):
        qids = sorted(random.Random(7).sample(qids, a.queries))
    work = Path(tempfile.mkdtemp(prefix=f"bench-{a.name}-"))
    s = work / "samples"
    s.mkdir()
    with open(s / "corpus.jsonl", "w") as f:
        for doc in corpus:
            f.write(json.dumps({"_id": str(doc["_id"]), "title": doc.get("title") or "", "text": doc.get("text") or ""}) + "\n")
    (s / "examples.json").write_text(json.dumps([{"query": queries[q], "expect": rel[q]} for q in qids]))
    import minipeek
    from minipeek.explore import explore, summary

    t = time.time()
    rec = explore(minipeek.local(), f"find {a.name} documents that answer a query", str(s), k=10, name=a.name)
    out = {"dataset": a.name, "documents": len(corpus), "queries": len(qids), "seconds": round(time.time() - t, 1),
           "variants": [{"id": v["id"], "round": v.get("round"), "ndcg10": (v.get("score") or {}).get("ndcg10"),
                         "f2": (v.get("score") or {}).get("f2"), "apply_s": v.get("apply_s"), "query_ms": v.get("query_ms"),
                         "error": v.get("error")} for v in rec["variants"]],
           "winner": rec["winner"], "winner_score": rec.get("winner_score"), "heldout": rec.get("heldout"),
           "stopped": rec.get("stopped"), "peak_rss_mb": rec.get("peak_rss_mb")}
    print(summary(rec))
    print(json.dumps({k: out[k] for k in ("dataset", "documents", "queries", "seconds", "winner", "winner_score", "peak_rss_mb")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
