"""The fixed benchmark: one deterministic set, explore end to end, and the numbers CI holds minipeek to.

    python scripts/bench_fixed.py [--out bench.json] [--check docs/bench-baseline.json] [--margin 0.3] [--repeat 3]

The set (built under a temp dir, the same bytes every run): 300 text notes on 10 topics, 30 images with a sidecar
description each, 4 videos of coloured scenes, and 30 example searches with the files they should find. explore runs
on it with the hash embedder, so the numbers measure minipeek itself (extraction, storage, search, the loop), not a
model's speed.

Recorded: time to first result (the baseline scored), time per iteration (each decomposition after it), total time,
peak RSS, CPU seconds, and the decompositions tried. --check fails (exit 1) when time to first result, time per
iteration or peak RSS is worse than the baseline file by more than --margin (a fraction).

--repeat N runs the set N times, each in a process of its own, and holds the fastest run's times to the baseline (the
largest peak RSS). Shared CI runners differ by 2x in speed from one job to the next (12-22: three runs of one commit
read 0.37 to 1.6 s to first result, on commits that did not touch that path); a slowdown minipeek causes shows in
every run, so the fastest of three still catches it.
"""

from __future__ import annotations

import os

# a shared machine: every thread pool capped at 4 unless the caller says otherwise (a full-core run belongs on a box of its own)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MINIPEEK_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOPICS = {
    "bread": ["sourdough starter", "proofing dough overnight", "a crusty loaf", "rye flour", "baking at high heat"],
    "dogs": ["a puppy learning to sit", "walking the dog at dawn", "a dog that barks at the mail", "grooming a terrier", "dog food"],
    "travel": ["packing a carry-on", "a train across the Alps", "jet lag after a long flight", "a cheap hostel", "a passport renewal"],
    "money": ["a monthly budget", "paying off a credit card", "an index fund", "saving for a house", "tax receipts"],
    "garden": ["tomatoes on the balcony", "composting kitchen scraps", "pruning roses", "watering in a heat wave", "seed starting"],
    "fitness": ["a morning run", "stretching after lifting", "a rest day", "a 5k race", "a yoga class"],
    "coffee": ["a pour-over", "grinding beans", "an espresso shot", "cold brew", "a milk frother"],
    "books": ["a mystery novel", "a book club", "a library card", "reading before bed", "a used bookstore"],
    "music": ["learning guitar chords", "a vinyl record", "a jazz concert", "practicing scales", "a playlist for work"],
    "home": ["fixing a leaky tap", "painting the hallway", "a squeaky door", "a new rug", "cleaning the oven"],
}
COLORS = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple"]


def build(root: Path) -> Path:
    rnd = random.Random(42)
    s = root / "samples"
    s.mkdir(parents=True)
    notes = []
    for i in range(300):
        topic = list(TOPICS)[i % 10]
        a, b = rnd.sample(TOPICS[topic], 2)
        text = f"Note {i}: thinking about {a}, and also {b}. " + " ".join(rnd.sample(TOPICS[topic], 3))
        (s / f"note{i:03d}.txt").write_text(text)
        notes.append((f"note{i:03d}.txt", topic, a, b))
    for i in range(30):
        c = COLORS[i % len(COLORS)]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={c}:s=64x64:d=1", "-frames:v", "1",
                        str(s / f"img{i:02d}.jpg")], check=True)
        (s / f"img{i:02d}.json").write_text(json.dumps({"title": f"a {c} square {i}", "description": f"a plain {c} square, picture {i}"}))
    for i in range(4):
        cs = rnd.sample(COLORS, 3)
        inputs, filt = [], []
        for j, c in enumerate(cs):
            inputs += ["-f", "lavfi", "-i", f"color=c={c}:s=96x64:d=2:r=5"]
            filt.append(f"[{j}:v]")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", "".join(filt) + f"concat=n={len(cs)}:v=1:a=0",
                        "-pix_fmt", "yuv420p", str(s / f"clip{i}.mp4")], check=True)
    ex = []
    for t in TOPICS:
        for phrase in TOPICS[t][:3]:
            ex.append({"query": phrase, "expect": [n for n, topic, a, b in notes if topic == t and phrase in (a, b)]})
    (s / "examples.json").write_text(json.dumps(ex))
    return s


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--check")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    if a.repeat > 1:
        runs = []
        for i in range(a.repeat):
            f = Path(tempfile.mkdtemp(prefix="minipeek-bench-run-")) / "run.json"
            subprocess.run([sys.executable, __file__, "--out", str(f)], check=True)
            runs.append(json.loads(f.read_text()))
        out = min(runs, key=lambda r: r.get("time_to_first_result_s") or float("inf"))
        out = {**out, "runs": len(runs),
               **{m: min(r[m] for r in runs if r.get(m) is not None) for m in ("time_to_first_result_s", "time_per_iteration_s")
                  if any(r.get(m) is not None for r in runs)},
               "peak_rss_mb": max(r.get("peak_rss_mb") or 0 for r in runs),
               "every_run": [{m: r.get(m) for m in ("time_to_first_result_s", "time_per_iteration_s", "total_s")} for r in runs]}
        print(json.dumps(out, indent=1))
        return _check(a, out)
    # the store goes on a memory-backed directory when the machine has one: the gate is on minipeek's own compute, and
    # a runner with a slow disk doubled the apply phase (file writes) while every compute phase stayed as fast
    # (12-23: time to first result 1.5 to 2.8 s on such a runner against 0.33 to 0.65 s on the others)
    shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    work = Path(tempfile.mkdtemp(prefix="minipeek-bench-", dir=shm))
    os.environ["MINIPEEK_HOME"] = str(work / "home")
    os.environ.setdefault("MINIPEEK_EMBEDDINGS", "hash")
    os.environ["MINIPEEK_CACHE"] = str(work / "cache")
    # minipeek's own compute only: the registry lookup is a network call to Mixpeek (on by default since 061c69e,
    # 12-08), which put 6 to 17 s of round trips into time_to_first_result on CI against a 0.82 s baseline
    os.environ.setdefault("MINIPEEK_REGISTRY", "off")
    samples = build(work)
    import minipeek
    from minipeek.explore import explore

    svc = minipeek.local()
    t0, c0 = time.time(), time.process_time()
    rec = explore(svc, "find notes, pictures and clips about a topic", str(samples), name="bench")
    total = time.time() - t0
    vs = [v for v in rec["variants"] if v.get("profile")]
    first = rec.get("time_to_first_result_s")
    per = [v["profile"]["wall_s"] for v in vs[1:]]
    if not vs:  # a minipeek from before per-round profiles: the average over every decomposition
        per = [total / max(1, len(rec["variants"]))] * max(1, len(rec["variants"]) - 1)
    out = {"variants": len(rec["variants"]), "winner": rec["winner"], "f2": (rec.get("winner_score") or {}).get("f2"),
           "time_to_first_result_s": first, "time_per_iteration_s": round(sum(per) / len(per), 3) if per else None,
           "total_s": round(total, 2), "cpu_s": round(time.process_time() - c0, 2), "peak_rss_mb": rss_mb(),
           "phases_s": rec.get("profile", {}).get("phases_s")}
    print(json.dumps(out, indent=1))
    return _check(a, out)


def _check(a, out) -> int:
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    if a.check:
        base = json.loads(Path(a.check).read_text())
        base = base.get("ci", base)
        bad = []
        for m in ("time_to_first_result_s", "time_per_iteration_s", "peak_rss_mb"):
            if base.get(m) and out.get(m) is not None and out[m] > base[m] * (1 + a.margin):
                bad.append(f"{m}: {out[m]} vs baseline {base[m]} (+{a.margin:.0%} allowed)")
        if bad:
            print("REGRESSION: " + "; ".join(bad))
            return 1
        print(f"within {a.margin:.0%} of the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
