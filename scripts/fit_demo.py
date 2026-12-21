"""Train a model offline, restart clean from MVS, and score it on held-out labels a person made.

    python scripts/fit_demo.py [--out DIR]

No network and no model download: the features are the hashing embedder's (MINIPEEK_EMBEDDINGS=hash). The steps:

1. A key of 60 short texts in 3 topics, labelled by a person (truth: person, labelled_by set, as
   `minipeek annotate --export` writes it). A third of them, 21, are held out.
2. `fit` trains a linear model on the 39 tuning objects. It checks the weights moved from their start and the loss fell.
3. A new Python process runs `minipeek predict`. It has a fresh MINIPEEK_HOME pointing at the same store, and nothing
   else: the in-memory model is gone. It reads the weights from MVS and predicts the 21 held-out objects.
4. `minipeek measure --split heldout` scores them, with the majority class as a baseline in the same call.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO))

TOPICS = {
    "sport": "goal match team score league coach striker penalty stadium referee season win",
    "cooking": "oven recipe flour butter simmer garlic sauce bake onion pepper salt dough",
    "weather": "rain storm forecast cloud wind sunny humid thunder snow cold degrees front",
}
FILLER = "the a today we then it this new very good".split()


def make_key(folder: Path, n: int = 60, seed: int = 7, truth: str = "person") -> Path:
    """A synthetic answer key of short texts, each with a topic value, and the sidecar naming each text file."""
    rng = random.Random(seed)
    media = folder / "media"
    media.mkdir(parents=True, exist_ok=True)
    objects, paths, held = {}, {}, []
    names = sorted(TOPICS)
    for i in range(n):
        topic = names[i % len(names)]
        words = rng.sample(TOPICS[topic].split(), 4) + rng.sample(FILLER, 3)
        rng.shuffle(words)
        oid = f"t{i:03d}"
        (media / f"{oid}.txt").write_text(" ".join(words))
        objects[oid] = {"values": {"topic": topic}}
        paths[oid] = f"media/{oid}.txt"
        if (i // 3) % 3 == 0:  # whole runs of three, so each topic is held out alike
            held.append(oid)
    key = {"dataset": "topics-demo", "version": 1, "truth": truth, "primary": "value_accuracy",
           "heldout_ids": held, "use": "publish", "licence": "cc0-1.0", "objects": objects}
    if truth == "person":
        key["labelled_by"] = "reviewer-1"
    k = folder / "topics.key.yaml"
    k.write_text(yaml.safe_dump(key, sort_keys=False))
    (folder / "topics.key.yaml.sources.json").write_text(json.dumps({"media": paths}, indent=1))
    return k


def majority(key_path: Path) -> dict:
    """The tuning split's most common topic, predicted for every held-out object."""
    from minipeek import measure

    key = measure.load_key(key_path)
    seen = [key["objects"][i]["values"]["topic"] for i in measure.split_ids(key, "tuning")]
    top = max(sorted(set(seen)), key=seen.count)
    return {i: {"values": {"topic": top}} for i in measure.split_ids(key, "heldout")}


def cli(args: list[str], env: dict) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, "-m", "minipeek", *args], env=env, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise SystemExit(f"minipeek {args[0]} failed: {p.stderr[-2000:]}")
    return p


def demo(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    store = out / "store"
    env = {**os.environ, "MINIPEEK_HOME": str(store), "MINIPEEK_EMBEDDINGS": "hash", "HF_HUB_OFFLINE": "1",
           "MINIPEEK_REGISTRY": "off", "PYTHONPATH": os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")])}
    os.environ.update({k: env[k] for k in ("MINIPEEK_HOME", "MINIPEEK_EMBEDDINGS", "HF_HUB_OFFLINE", "MINIPEEK_REGISTRY")})
    from minipeek import fit

    key = make_key(out)
    # 1 and 2: train, in this process
    got = fit.fit(key, target="topic", name="topics", version="1", home=store, learner="linear", embed="text",
                  epochs=300, seed=0)
    f = got["fit"]
    assert f["weights_moved_l2"] > 0, "the weights did not move"
    assert f["final_loss"] < f["initial_loss"], "the loss did not fall"
    held = set(json.loads(json.dumps(yaml.safe_load(key.read_text())["heldout_ids"])))
    model = fit.Model.load("topics@1", store)
    assert not held & set(model.card["training_ids"]), "a held-out object was trained on"
    # 3: a clean restart. Nothing of the model stays in this process, and no file copy of it exists outside MVS
    del model
    fit._cached.cache_clear()
    gc.collect()
    preds = out / "preds.json"
    cli(["predict", "--model", "topics@1", "--key", str(key), "--split", "heldout", "-o", str(preds)], env)
    base = out / "majority.json"
    base.write_text(json.dumps(majority(key)))
    # 4: the held-out score and the majority baseline, from one measure call
    r = json.loads(cli(["measure", str(key), str(preds), "--split", "heldout", "--baseline", f"majority={base}",
                        "--name", "topics@1", "--note", "fit demo, held-out confirm"], env).stdout)
    score = r["verdict"]["score"]
    base_score = r["verdict"]["baselines"]["majority"]["score"]
    return {"initial_loss": round(f["initial_loss"], 4), "final_loss": round(f["final_loss"], 4),
            "weights_moved_l2": round(f["weights_moved_l2"], 4), "training_objects": got["training_objects"],
            "tuning_value_accuracy": got["tuning"]["value_accuracy"], "heldout_objects": r["objects"],
            "heldout_value_accuracy": score, "majority_baseline": base_score, "wins": r["verdict"]["wins"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="where the key, the store and the predictions go (default: a new temp folder)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="minipeek-fit-demo-"))
    print(json.dumps(demo(out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
