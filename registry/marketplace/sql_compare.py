"""SQL on the registry cards against the BM25 listing, on the same 257 questions (Ethan, 12-08 11:47).

    MIXPEEK_API_KEY=... python3 registry/marketplace/sql_compare.py [--local-only]

Every arm reads the same rows (cards.jsonl, which is what collection model_registry_cards holds), applies the
listing's filters (runnable = true always; kind, max_size_mb and commercial_only when a question passes them),
returns the top 5 as the listing's short record, and is scored with minipeek's score_one. No model runs anywhere.

Arms:
  bm25_listing_local    the published retriever, run by minipeek on this machine (the manifest publish.py pushes)
  bm25_listing_mixpeek  the same retriever on Mixpeek (POST /v1/retrievers/model_registry_search/execute)
  duckdb_like           DuckDB, local: score = how many of the query's words (stopwords dropped) the card contains
                        (ILIKE '%word%'), ties to the shorter card
  duckdb_fts            DuckDB's fts extension (PRAGMA create_fts_index, match_bm25), local
  duckdb_sql_bm25       BM25 written in plain SQL (tokenize, tf, df, idf, k1 1.2, b 0.75), local; no extension, so it
                        also runs where extensions are refused
  mixpeek_sql_like      duckdb_like's statement on Mixpeek's SQL over collections (POST /v1/namespaces/{ns}/sql)
  mixpeek_sql_bm25      duckdb_sql_bm25's statement there

Latency: local arms are timed in this process; Mixpeek arms include the network round trip from this machine.
Tokens: len(json.dumps(records)) / 4 of what the arm returns (score_one's measure, as in confirm.json).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

SHORT = ("key", "kind", "subject_id", "name", "availability", "category", "summary", "license", "size_mb", "cpu_ok",
         "commercial_use", "wins", "losses")
STOP = set("a an and any are as at be by can do does for from get give has have how i if in into is it its me my need "
           "of on one or our over so some than that the their them then there these this those to up us use used using "
           "want we what when where which who will with without you your which best good find model models stage "
           "stages".split())
TABLE = "model_registry_cards"


def words(q: str) -> list[str]:
    return list(dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", q.lower()) if len(w) > 1 and w not in STOP))


def where(inp: dict) -> str:
    c = ["runnable"]
    if inp.get("kind") in ("model", "stage"):
        c.append(f"kind = '{inp['kind']}'")
    if isinstance(inp.get("max_size_mb"), (int, float)):
        c.append(f"size_mb <= {float(inp['max_size_mb'])}")
    if inp.get("commercial_only") is True:
        c.append("commercial_use")
    return " AND ".join(c)


def cols() -> str:
    return ", ".join(SHORT)


def like_sql(q: str, inp: dict, table: str = TABLE) -> str:
    ws = words(q) or ["_"]
    score = " + ".join(f"(card ILIKE '%{w}%')::INT" for w in ws)
    return (f"SELECT {cols()} FROM (SELECT *, {score} AS s FROM {table} WHERE {where(inp)}) "
            f"WHERE s > 0 ORDER BY s DESC, length(card), key LIMIT 5")


def bm25_sql(q: str, inp: dict, table: str = TABLE, k1: float = 1.2, b: float = 0.75) -> str:
    """BM25 over card, statistics over every row (as an index holds them), the filters applied after."""
    ws = words(q) or ["_"]
    qv = ", ".join(f"('{w}')" for w in ws)
    return f"""
WITH toks AS (SELECT key, unnest(regexp_split_to_array(lower(card), '[^a-z0-9]+')) AS w FROM {table}),
dl AS (SELECT key, count(*) AS len FROM toks WHERE w <> '' GROUP BY key),
st AS (SELECT count(*) AS n, avg(len) AS avgdl FROM dl),
q(w) AS (VALUES {qv}),
tf AS (SELECT t.key, t.w, count(*) AS tf FROM toks t JOIN q USING (w) GROUP BY t.key, t.w),
df AS (SELECT w, count(DISTINCT key) AS df FROM tf GROUP BY w),
sc AS (SELECT tf.key, sum(ln(1 + (st.n - df.df + 0.5) / (df.df + 0.5))
                          * tf.tf * {k1 + 1} / (tf.tf + {k1} * (1 - {b} + {b} * dl.len / st.avgdl))) AS s
       FROM tf JOIN df USING (w) JOIN dl USING (key), st GROUP BY tf.key)
SELECT {cols()} FROM sc JOIN {table} c USING (key)
WHERE {where(inp)}
ORDER BY sc.s DESC, c.key LIMIT 5"""


def records(cur_cols: list[str], rows: list) -> list[dict]:
    return [dict(zip(cur_cols, r)) for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--namespace", default="mixpeek-operations")
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    a = ap.parse_args(argv)
    os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="registry-sql-"))
    os.environ.setdefault("MIXPEEK_LOOP", "minipeek-registry-sql-compare")
    import duckdb
    import yaml

    import publish
    from minipeek.explore_zero import agg, heldout, score_one
    from minipeek.service import Service

    cards = [json.loads(l) for l in (HERE / "cards.jsonl").read_text().splitlines() if l.strip()]
    qs = json.loads((HERE.parent / "evals.json").read_text())["questions"]
    schema = {"kind", "max_size_mb", "commercial_only"}

    db = duckdb.connect()
    db.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM read_json_auto(?)", [str(HERE / "cards.jsonl")])
    fts_note = None
    try:
        db.execute("INSTALL fts; LOAD fts;")
        db.execute(f"PRAGMA create_fts_index('{TABLE}', 'key', 'card', stopwords='english', overwrite=1)")
    except Exception as e:  # noqa: BLE001
        fts_note = f"fts extension unavailable: {type(e).__name__}: {str(e)[:200]}"

    def fts_sql(q: str, inp: dict) -> str:
        qq = " ".join(words(q)).replace("'", "")
        return (f"SELECT {cols()} FROM (SELECT *, fts_main_{TABLE}.match_bm25(key, '{qq}') AS s FROM {TABLE} "
                f"WHERE {where(inp)}) WHERE s IS NOT NULL ORDER BY s DESC, key LIMIT 5")

    def local(sql_of):
        def run(q, inp):
            cur = db.execute(sql_of(q, inp))
            return records([d[0] for d in cur.description], cur.fetchall())
        return run

    svc = Service()
    m = publish.renamed((HERE / "manifest.yaml").read_text(), a.namespace, "")
    r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    assert r.get("success"), r.get("errors")
    ns = svc.ns(a.namespace)

    def bm25_local(q, inp):
        return svc.execute(ns, publish.NAMES["search"], {"inputs": {"query": q, **inp}})["documents"]

    arms = {"bm25_listing_local": bm25_local, "duckdb_like": local(like_sql), "duckdb_sql_bm25": local(bm25_sql)}
    if not fts_note:
        arms["duckdb_fts"] = local(fts_sql)
    if not a.local_only:
        key = os.environ["MIXPEEK_API_KEY"]

        def bm25_mixpeek(q, inp):
            d, _, _ = publish.call(a.api, key, "POST", f"/v1/retrievers/{publish.NAMES['search']}/execute",
                                   {"inputs": {"query": q, **inp}}, a.namespace)
            return d.get("documents") or []

        def mixpeek_sql(sql_of):
            def run(q, inp):
                d, _, _ = publish.call(a.api, key, "POST", f"/v1/namespaces/{a.namespace}/sql",
                                       {"query": sql_of(q, inp), "max_rows": 5})
                return records([c["name"] for c in d["columns"]], d["rows"])
            return run

        arms.update(bm25_listing_mixpeek=bm25_mixpeek, mixpeek_sql_like=mixpeek_sql(like_sql),
                    mixpeek_sql_bm25=mixpeek_sql(bm25_sql))

    out = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n": len(qs), "cards": len(cards),
           "fts_note": fts_note, "arms": {}}
    for name, run in arms.items():
        rows, ms, errors = [], [], 0
        for x in qs:
            inp = {k: v for k, v in (x.get("inputs") or {}).items() if k in schema}
            t = time.perf_counter()
            try:
                docs = run(x["q"], inp)
            except Exception as e:  # noqa: BLE001 - a refused statement scores as an empty answer, and is counted
                docs, errors = [], errors + 1
                if errors <= 2:
                    print(name, "error:", str(e)[:300], file=sys.stderr)
            ms.append((time.perf_counter() - t) * 1000)
            docs = [{k: d.get(k) for k in SHORT} if name.startswith(("duckdb", "mixpeek_sql")) else d for d in docs]
            sc = score_one([d.get("key") for d in docs], set(x["expect"]), len(json.dumps(docs, default=str)))
            rows.append({"held": heldout(x["q"]), "family": x.get("family") or "-", **sc})
        syn = [r for r in rows if r["family"] != "use"]
        out["arms"][name] = {
            "synthetic_heldout": agg([r for r in syn if r["held"]]), "synthetic_all": agg(syn),
            "use_all": agg([r for r in rows if r["family"] == "use"]),
            "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(sorted(ms)[int(0.95 * len(ms)) - 1], 1),
            "errors": errors}
        s = out["arms"][name]
        print(f"{name:22s} held hit3 {s['synthetic_heldout']['hit3']:.3f} f2 {s['synthetic_heldout']['f2_5']:.3f} "
              f"use hit3 {s['use_all']['hit3']:.3f} p50 {s['p50_ms']} ms tok {s['synthetic_all']['tokens']:.0f} err {errors}")
    (HERE / "sql_compare.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
