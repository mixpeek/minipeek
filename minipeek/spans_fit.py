"""A trained model for spans: `minipeek fit KEY --target spans`. No call to any outside service at run time.

What it learns. Every `step` seconds of an object is one training row: where that moment falls (from the start, from
the end, the object's length) and, for a video, the picture at that moment as a few numbers (the image embedder's
vector, projected to `dims` directions found on the training objects) and how much the picture changed since the last
step. A linear classifier says, for each step, how likely each label is. A decoder then picks whole spans: the best
sequence of spans covering the object, where a label may follow another only if it did so in a training object, a
span's length is weighed against the lengths seen for its label, and an object may start only as training objects
started. So the output keeps the order and the shape the key's spans have.

What it is trained on. The key's tuning split only. A key whose truth is a model's labels (a teacher's) may train;
the card says so. The tuning score is out of fold: each source group is predicted by a model trained on the others.

Where it lives. One MVS namespace, as every `minipeek fit` model: the weights, the projection, the label order, the
transitions, starts and lengths, and a card. `minipeek predict --model N@V --key KEY` and `fit --export-record` work
as for any fitted model.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import fit as _fit
from . import measure, trials

LEARNER = "span-steps"
POS = 9  # the number of position features


def _steps(length: float, step: float) -> np.ndarray:
    n = max(1, int(length / step))
    return np.minimum((np.arange(n) + 0.5) * step, max(0.0, length - 0.05))


def _position(ts: np.ndarray, length: float, change: np.ndarray) -> np.ndarray:
    return np.stack([ts / length, (length - ts) / length, np.minimum(ts, 10) / 10, np.minimum(length - ts, 10) / 10,
                     np.full(len(ts), length / 60), (ts < 3).astype(float), (length - ts < 4).astype(float),
                     change, np.r_[change[1:], 0]], 1)


def raw_features(item: dict, step: float, output: str | None) -> tuple[np.ndarray, np.ndarray | None, float]:
    """(step times, the picture's vector at each step or None, the object's length)."""
    from . import media

    path = item.get("path")
    length = float(item["length"]) if item.get("length") is not None else float(media.duration(str(path)))
    ts = _steps(length, step)
    if not output or not path:
        return ts, None, length
    from . import embed

    # the pictures' vectors are kept by the file's own bytes, the step and the embedder: a second fit, a learning curve
    # or a prediction on the same file reads them back (decoding and embedding a frame a step is most of a fit's time)
    import hashlib

    st = Path(path).stat()
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read(1 << 20))
    h.update(f"{st.st_size}:{step}:{output}:{len(ts)}".encode())
    kept = media.cache_dir() / f"steps-{h.hexdigest()[:24]}.npy"
    if kept.exists():
        return ts, np.load(kept), length
    frames = media.frames_at(str(path), [float(t) for t in ts], width=224)
    vec = embed.embedder(output).image(frames)
    if len(vec) < len(ts):  # a video shorter than its stated length: the last picture stands for the rest
        vec = np.vstack([vec, np.repeat(vec[-1:], len(ts) - len(vec), 0)]) if len(vec) else np.zeros((len(ts), 1), np.float32)
    vec = np.asarray(vec[: len(ts)], dtype=np.float32)
    kept.parent.mkdir(parents=True, exist_ok=True)
    tmp = kept.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, vec)
    os.replace(tmp, kept)
    return ts, vec, length


def _design(ts: np.ndarray, vec: np.ndarray | None, length: float, proj: dict | None) -> np.ndarray:
    if vec is None or proj is None:
        return _position(ts, length, np.zeros(len(ts))).astype(np.float32)
    change = np.r_[0, 1 - (vec[1:] * vec[:-1]).sum(1)]
    p = (vec - proj["mean"]) @ proj["components"].T
    return np.hstack([p, np.vstack([p[:1], p[:-1]]), np.vstack([p[1:], p[-1:]]), _position(ts, length, change)]).astype(np.float32)


def _projection(vecs: list[np.ndarray], dims: int) -> dict:
    x = np.vstack(vecs)
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return {"mean": mean.astype(np.float32), "components": vt[: min(dims, len(vt))].astype(np.float32)}


def _rows(key: dict, ids: list[str], feats: dict, labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in ids:
        ts, x = feats[i]["ts"], feats[i]["x"]
        y = np.full(len(ts), -1)
        for k, t in enumerate(ts):
            for s in key["objects"][i].get("spans") or []:
                if s["start"] <= t < s["end"] and s.get("label") in labels:
                    y[k] = labels.index(s["label"])
        xs.append(x[y >= 0])
        ys.append(y[y >= 0])
    return np.vstack(xs), np.concatenate(ys)


def _shape(key: dict, ids: list[str], labels: list[str]) -> dict[str, np.ndarray]:
    """Which label follows which, how an object starts, and each label's span lengths, counted on the training objects."""
    k = len(labels)
    trans, starts, lens = np.zeros((k, k)), np.zeros(k), collections.defaultdict(list)
    for i in ids:
        sp = [s for s in key["objects"][i].get("spans") or [] if s.get("label") in labels]
        if sp:
            starts[labels.index(sp[0]["label"])] += 1
        for a, b in zip(sp, sp[1:]):
            trans[labels.index(a["label"]), labels.index(b["label"])] += 1
        for s in sp:
            lens[labels.index(s["label"])].append(s["end"] - s["start"])
    durs = np.array([[np.mean(lens[r]), max(np.std(lens[r]), 1.0)] if lens[r] else [0.0, 0.0] for r in range(k)])
    return {"trans": trans, "starts": starts, "durs": durs}


def decode(logp: np.ndarray, shape: dict, length: float, step: float, labels: list[str]) -> list[dict]:
    """The best sequence of spans over the steps: each step's label likelihood summed inside a span, a span's length
    weighed against the lengths of its label, and only transitions and starts that training objects had."""
    n, k = logp.shape
    cum = np.vstack([np.zeros(k), np.cumsum(logp, 0)])
    trans, starts, durs = shape["trans"], shape["starts"], shape["durs"]
    total = trans.sum() + 1e-9
    longest = int(120 / step)

    def weigh(r: int, d: float) -> float:
        mu, sd = durs[r]
        return -6.0 if sd == 0 else -0.25 * ((d * step - mu) / sd) ** 2

    best, back = np.full((n + 1, k), -1e18), {}
    for t in range(1, n + 1):
        for r in range(k):
            for s in range(max(0, t - longest), t):
                seg = cum[t, r] - cum[s, r] + weigh(r, t - s)
                if s == 0:
                    v = seg + np.log((starts[r] + 0.05) / (starts.sum() + 0.05 * k))
                    if v > best[t, r]:
                        best[t, r], back[(t, r)] = v, (0, -1)
                else:
                    for q in range(k):
                        if q == r or trans[q, r] == 0:
                            continue
                        v = best[s, q] + seg + np.log(trans[q, r] / total)
                        if v > best[t, r]:
                            best[t, r], back[(t, r)] = v, (s, q)
    r, t, spans = int(np.argmax(best[n])), n, []
    while t > 0 and (t, r) in back:
        s, q = back[(t, r)]
        spans.append({"start": round(s * step, 2), "end": round(float(length) if t == n else t * step, 2), "label": labels[r]})
        t, r = s, q
    return spans[::-1]


def _train(key: dict, ids: list[str], feats: dict, labels: list[str], epochs: int, lr: float, l2: float, seed: int):
    x, y = _rows(key, ids, feats, labels)
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.0
    tensors, history = _fit.fit_linear((x - mu) / sd, y, len(labels), "classify", epochs, lr, l2, seed)
    return {**tensors, "x_norm": np.stack([mu, sd]), **_shape(key, ids, labels)}, history


def _predict_one(t: dict, feat: dict, labels: list[str], step: float) -> dict:
    mu, sd = t["x_norm"]
    out = ((feat["x"] - mu) / sd) @ t["W"] + t["b"]
    out = out - out.max(1, keepdims=True)
    logp = out - np.log(np.exp(out).sum(1, keepdims=True))
    return {"spans": decode(logp, {k: t[k] for k in ("trans", "starts", "durs")}, feat["length"], step, labels)}


def fit(key_path: str | Path, *, name: str, version: str, home: str | Path | None = None, media: str | Path | None = None,
        embed_output: str | None = None, pictures: bool = True, step: float = 1.0, dims: int = 8, epochs: int = 400,
        lr: float = 0.5, l2: float = 1e-2, seed: int = 0, say: Callable[[str], None] = lambda s: None) -> dict:
    from . import defaults

    ns = _fit.namespace(name, version)
    root = _fit._root(home)
    plane = _fit._plane(root)
    if plane.exists(ns):
        raise _fit.FitError(f"model {name}@{version} exists: a version is never overwritten, give it a new one")
    key = measure.load_key(key_path)
    ids = [i for i in measure.split_ids(key, "tuning") if key["objects"][i].get("spans")]
    if set(ids) & measure.heldout_set(key):
        raise _fit.FitError("a held-out object reached the training set")
    labels = sorted({s["label"] for i in ids for s in key["objects"][i]["spans"] if s.get("label")})
    if len(ids) < 3 or len(labels) < 2:
        raise _fit.FitError(f"--target spans needs 3 or more tuning objects with labelled spans and 2 or more labels; "
                            f"this key has {len(ids)} and {len(labels)}")
    output = (embed_output or defaults.get("outputs.image")) if pictures else None
    items = _fit.items_of(key, ids, key_path, media, need=pictures)
    raw = {}
    for it in items:
        say(f"features {it['id']}")
        raw[it["id"]] = raw_features(it, step, output)
    groups = {i: measure.group_of(key, i) for i in ids}

    def featurize(train: list[str]) -> tuple[dict, dict | None]:
        proj = _projection([raw[i][1] for i in train], dims) if output else None
        return {i: {"ts": raw[i][0], "x": _design(raw[i][0], raw[i][1], raw[i][2], proj), "length": raw[i][2]} for i in ids}, proj

    preds = {}
    for g in sorted(set(groups.values())):  # out of fold: a group is predicted by a model that never saw it
        train = [i for i in ids if groups[i] != g]
        if len({groups[i] for i in train}) < 2:
            raise _fit.FitError("out-of-fold scoring needs 3 or more source groups in the tuning split")
        feats, _ = featurize(train)
        t, _ = _train(key, train, feats, labels, epochs, lr, l2, seed)
        for i in ids:
            if groups[i] == g:
                preds[i] = _predict_one(t, feats[i], labels, step)
    feats, proj = featurize(ids)
    tensors, history = _train(key, ids, feats, labels, epochs, lr, l2, seed)
    if proj:
        tensors.update(proj_mean=proj["mean"], proj_components=proj["components"])
    metric = "labelled_span_f1"
    r = measure.run(key, preds, split="tuning", primary=metric if metric in key["measures"] else None, candidate=f"{name}@{version}")
    card = {"name": name, "version": version, "learner": LEARNER, "target": "spans", "task": "spans", "classes": labels,
            "features": {"kind": "steps", "output": output, "step": step, "dims": dims if output else 0},
            "fit": {"epochs": epochs, "lr": lr, "l2": l2, "seed": seed, **{k: v for k, v in history.items() if k != "loss_curve"}},
            "key": {"dataset": key["dataset"], "version": key["version"], "sha256": measure._sha(key), "truth": key["truth"]},
            "teacher_labels": key["truth"] == "model", "training_ids": ids,
            "metrics": {"tuning": r["measures"], "measured_on": metric, "tuning_is": "out_of_fold_by_source"},
            "folds": {"by": "source", "count": len(set(groups.values()))},
            "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    _fit.save(plane, card, {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()})
    n = trials.record(root, json.loads(json.dumps(r, default=str)), note=f"fit {LEARNER} step {step} dims {dims}",
                      setting="isolated", tags={"model": f"{name}@{version}", "namespace": ns, "learner": LEARNER,
                                                "tuning_is": "out_of_fold_by_source"})["n"]
    return {"model": f"{name}@{version}", "namespace": ns, "learner": LEARNER, "task": "spans", "trial": n,
            "training_objects": len(ids), "labels": labels, "tuning": r["measures"], "tuning_is": "out_of_fold_by_source",
            "folds": card["folds"], "teacher_labels": card["teacher_labels"], "fit": history,
            "confirm": f"minipeek predict --model {name}@{version} --key {key_path} --split heldout -o preds.json"}


def curve(key_path: str | Path, *, media: str | Path | None = None, embed_output: str | None = None, pictures: bool = True,
          step: float = 1.0, dims: int = 8, epochs: int = 400, lr: float = 0.5, l2: float = 1e-2, draws: int = 3,
          folds: int = 5, say: Callable[[str], None] = lambda s: None) -> dict:
    """How the score grows with the number of labelled objects, read before more labels are bought. The tuning
    objects are cut into folds by source group; a fold is predicted by a model trained on n objects drawn from the
    other folds, for several n and several draws. Nothing is stored and no held-out object is read."""
    from . import defaults

    key = measure.load_key(key_path)
    ids = [i for i in measure.split_ids(key, "tuning") if key["objects"][i].get("spans")]
    labels = sorted({s["label"] for i in ids for s in key["objects"][i]["spans"] if s.get("label")})
    groups = {i: measure.group_of(key, i) for i in ids}
    names = sorted(set(groups.values()))
    folds = min(folds, len(names))
    if folds < 3 or len(labels) < 2:
        raise _fit.FitError(f"a learning curve needs 3 or more source groups and 2 or more labels; this key has "
                            f"{len(names)} and {len(labels)}")
    output = (embed_output or defaults.get("outputs.image")) if pictures else None
    raw = {}
    for it in _fit.items_of(key, ids, key_path, media, need=pictures):
        say(f"features {it['id']}")
        raw[it["id"]] = raw_features(it, step, output)
    fold = {g: k % folds for k, g in enumerate(names)}
    most = min(sum(fold[groups[i]] != k for i in ids) for k in range(folds))
    sizes = sorted({n for n in (max(3, most // 5), most * 2 // 5, most * 3 // 5, most * 4 // 5, most) if 3 <= n <= most})
    metric = "labelled_span_f1"
    points = []
    for n in sizes:
        scores = []
        for d in range(draws):
            rng, preds = np.random.default_rng(d), {}
            for k in range(folds):
                pool = [i for i in ids if fold[groups[i]] != k]
                train = sorted(rng.choice(pool, size=n, replace=False).tolist())
                proj = _projection([raw[i][1] for i in train], dims) if output else None
                feats = {i: {"ts": raw[i][0], "x": _design(raw[i][0], raw[i][1], raw[i][2], proj), "length": raw[i][2]}
                         for i in ids}
                try:
                    t, _ = _train(key, train, feats, labels, epochs, lr, l2, d)
                except Exception:  # a draw that misses a label cannot train: it has no score
                    preds = None
                    break
                preds.update({i: _predict_one(t, feats[i], labels, step) for i in ids if fold[groups[i]] == k})
            if preds:
                scores.append(float(measure.score(key, preds, "tuning")["measures"][metric]))
        if scores:
            points.append({"objects": n, "score": round(float(np.mean(scores)), 4), "draws": [round(x, 4) for x in scores]})
            say(f"{n} objects: {points[-1]['score']}")
    return {"metric": metric, "folds": folds, "points": points, **reading(points)}


def reading(points: list[dict]) -> dict:
    """What a learning curve says: the gain over its second half, set against how much one draw differs from another."""
    if len(points) < 3:
        return {"reading": "too_few_points", "words": "too few sizes to read a curve from"}
    mid, last = points[len(points) // 2 - 1 if len(points) % 2 == 0 else len(points) // 2], points[-1]
    gain = last["score"] - mid["score"]
    spread = float(np.mean([max(p["draws"]) - min(p["draws"]) for p in points if len(p["draws"]) > 1] or [0.0]))
    flat = gain <= spread
    return {"gain_second_half": round(gain, 4), "draw_spread": round(spread, 4), "reading": "flat" if flat else "rising",
            "words": (f"flat: from {mid['objects']} to {last['objects']} objects the score moved {gain:+.3f}, inside what one draw "
                      f"differs from another ({spread:.3f}). More labels of this kind are unlikely to help this model; change "
                      f"the model or what it reads before buying labels") if flat else
                     (f"rising: from {mid['objects']} to {last['objects']} objects the score gained {gain:+.3f}, more than one "
                      f"draw differs from another ({spread:.3f}). More labels should still help")}


def predict(model: Any, items: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """({object id: {"spans": [...]}}, {object id: why it has none}) from a stored span model."""
    f, t = model.card["features"], model.tensors
    proj = {"mean": t["proj_mean"], "components": t["proj_components"]} if "proj_components" in t else None
    out, errors = {}, {}
    for it in items:
        try:
            ts, vec, length = raw_features(it, f["step"], f["output"])
            out[it["id"]] = _predict_one(t, {"x": _design(ts, vec, length, proj), "length": length}, model.card["classes"], f["step"])
        except Exception as e:  # an object with no readable media has no prediction; the rest go on
            errors[it["id"]] = f"{type(e).__name__}: {e}"[:300]
    return out, errors
