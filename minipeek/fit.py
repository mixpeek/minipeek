"""Train or fine-tune a model on an answer key, keep its weights in MVS, and predict with it from any process.

    minipeek fit KEY --target VALUE --embed text --name N --version V [--learner linear] [--epochs 300] [--seed 0]
    minipeek fit KEY --target labels --features my_features/v1 --name N --version V --export-record my_model/v1
    minipeek fit KEY --target spans --name N --version V     # several labelled spans per object (spans_fit.py)
    minipeek predict --model N@V --key KEY --split heldout -o preds.json
    minipeek measure KEY preds.json --split heldout

What it learns from. The key's tuning split only: a held-out object is never read, never featurized and never in the
training ids. The target is one of the key's values (`--target NAME`), or `--target labels`: the label that covers
the most seconds of each object's spans. A value that is a string or true/false is a class; a number is regressed,
unless `--task classify` says the numbers are classes.

The features. `--features` names a record folder (plugin.yaml and run.py) or a module:function. Its `features(item)`
(or `run(item, params)` in a record without one) returns a vector or a dict of numbers for one object; item is
{"path": media path, "id": object id}, the media read from the key's sidecar (KEY.sources.json, or `--media`).
`--embed text` or `--embed image` uses minipeek's embedder over each object's media instead: the vector named by
`--embed-output` (default: the default text or image vector). MINIPEEK_EMBEDDINGS=hash makes that the deterministic
hashing embedder, which needs no download. The model card records which embedder made the training features, and
prediction refuses to run with another.

Learners, smallest first:
    linear            logistic (classes) or ridge (numbers) regression, full-batch gradient descent in numpy, seeded
    sklearn-logistic  scikit-learn's LogisticRegression, when it is installed; stored and run like linear
    mlp               a one-hidden-layer network trained with torch (pip install minipeek[train]); predicts in numpy
    finetune          a Hugging Face model fine-tuned on the media (text or image) with transformers, and LoRA when
                      peft is installed. `--base` names the model to start from (a Hub id or a local folder). Needs
                      minipeek[train]; predicting needs it too

Where the model lives. One MVS namespace in the store's plane, model-<name>-<version>, written once: a version that
exists is refused, never overwritten. It holds one row per weight tensor (vector "w": the flattened float32 values;
payload: name, shape, dtype, sha256) and one "card" row: the learner, hyperparameters, seed, feature source, the
key's dataset, version and sha256, its truth and licence, every training object id, the loss before and after
training and the tuning scores. A key whose truth is a model's labels (teacher labels) may train; the card says so,
and measure refuses such a key in a score report.

Every fit is a trial: its tuning score goes to the trial log (`minipeek board`), noted with the learner and its
parameters and tagged with the model id. Confirm on held-out once, with predict and measure.

`--export-record DIR` writes a record folder (plugin.yaml and run.py) whose run(item, params) loads the weights from
the MVS namespace, so tune-extractor, measure and publish treat the model like any other extractor. Its store is
params["home"], else MINIPEEK_HOME, else the default store.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import measure, mvs, trials

LEARNERS = ("linear", "sklearn-logistic", "mlp", "finetune")
CARD = "card"
BATCH_BYTES = 32 << 20  # one MVS commit holds at most this many bytes of weights


class FitError(ValueError):
    pass


# ---- names -----------------------------------------------------------------------------------------------------------

def namespace(name: str, version: str) -> str:
    """The MVS namespace of a model version. A version holds no dash, so the name is everything before the last one."""
    name, version = str(name), str(version)
    if not name or not version:
        raise FitError("a model needs --name and --version")
    if "-" in version:
        raise FitError(f"version {version!r} may not hold a dash")
    ns = f"model-{name}-{version}"
    if not mvs.valid_namespace_id(ns):
        raise FitError(f"{name}@{version}: a name and version are letters, digits, '_' (and '-' in the name)")
    return ns


def parse_ref(ref: str) -> tuple[str, str]:
    name, at, version = str(ref).rpartition("@")
    if not (at and name and version):
        raise FitError(f"a model is NAME@VERSION, not {ref!r}")
    namespace(name, version)
    return name, version


def _plane(home: str | Path | None):
    from .store import Store

    return Store(home).plane


def _root(home: str | Path | None) -> Path:
    from .store import Store

    return Store(home).root


# ---- targets ---------------------------------------------------------------------------------------------------------

def target_of(obj: dict, target: str) -> Any:
    """The object's answer for `target`, None when it has none."""
    if target == "labels":
        seconds: dict = {}
        for s in obj.get("spans") or []:
            if s.get("label") is not None:
                seconds[s["label"]] = seconds.get(s["label"], 0.0) + s["end"] - s["start"]
        return max(sorted(seconds, key=str), key=lambda k: seconds[k]) if seconds else None
    return (obj.get("values") or {}).get(target)


def _task(ys: list, task: str) -> str:
    if task in ("classify", "regress"):
        if task == "regress" and not all(measure._num(y) for y in ys):
            raise FitError("--task regress needs numbers; some answers are not")
        return task
    if task != "auto":
        raise FitError("--task is auto, classify or regress")
    return "regress" if all(measure._num(y) for y in ys) else "classify"


def _length(obj: dict) -> float | None:
    if measure._num(obj.get("length")):
        return float(obj["length"])
    return None


# ---- features --------------------------------------------------------------------------------------------------------

def _load_callable(ref: str) -> Callable:
    """features(item) from a record folder (run.py's `features`, else its `run(item, params)`) or a module:function."""
    folder = Path(ref)
    if folder.is_dir():
        code = folder / "run.py"
        if not code.is_file():
            raise FitError(f"{folder} is no record: it needs run.py")
        spec = importlib.util.spec_from_file_location(f"_fit_features_{abs(hash(str(folder.resolve())))}", code)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if callable(getattr(mod, "features", None)):
            return mod.features
        if callable(getattr(mod, "run", None)):
            return lambda item, _run=mod.run: _run(item, {})
        raise FitError(f"{code} has no features(item) or run(item, params)")
    mod, _, fn = ref.partition(":")
    if not (mod and fn):
        raise FitError("--features is a record folder or module:function")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    f = getattr(importlib.import_module(mod), fn, None)
    if not callable(f):
        raise FitError(f"{ref} is not a function")
    return f


class Features:
    """Turns items ({"path", "id"}) into one float matrix, the same way at fit and at predict."""

    def __init__(self, spec: dict):
        self.spec = dict(spec)
        if spec["kind"] == "function":
            self.fn = _load_callable(spec["ref"])
        elif spec["kind"] == "embed":
            if spec["modality"] not in ("text", "image"):
                raise FitError("--embed is text or image")
            from . import embed

            self.emb = embed.embedder(spec["output"])
            if spec.get("embedder") and spec["embedder"] != self.emb.name:
                raise FitError(f"the model was trained on features from the {spec['embedder']} embedder and this "
                               f"process has {self.emb.name}; set MINIPEEK_EMBEDDINGS as it was at fit")
            self.spec["embedder"] = self.emb.name
        elif spec["kind"] != "media":
            raise FitError(f"unknown feature source {spec['kind']!r}")

    def _vector(self, out: Any) -> np.ndarray:
        if isinstance(out, dict):
            names = self.spec.get("names")
            if names is None:
                names = self.spec["names"] = sorted(out)
            if lost := [n for n in names if not measure._num(out.get(n))]:
                raise FitError(f"the features hold no number for {', '.join(lost[:5])}")
            out = [out[n] for n in names]
        v = np.asarray(out, dtype=np.float64).ravel()
        if not v.size or not np.all(np.isfinite(v)):
            raise FitError("the features are no non-empty vector of finite numbers")
        return v

    def matrix(self, items: list[dict]) -> tuple[np.ndarray, list[str], dict[str, str]]:
        """(rows, the ids they are for, {id: why} for items whose features could not be made)."""
        rows, ids, errors = [], [], {}
        if self.spec["kind"] == "embed":
            got = []
            for it in items:
                try:
                    data = Path(it["path"]).read_bytes()
                    got.append((it["id"], data.decode("utf-8", "replace") if self.spec["modality"] == "text" else data))
                except (OSError, KeyError, TypeError) as e:
                    errors[it["id"]] = f"{type(e).__name__}: {e}"
            if got:
                f = self.emb.text if self.spec["modality"] == "text" else self.emb.image
                m = np.asarray(f([g[1] for g in got]), dtype=np.float64)
                rows, ids = list(m), [g[0] for g in got]
        else:
            for it in items:
                try:
                    rows.append(self._vector(self.fn(dict(it))))
                    ids.append(it["id"])
                except Exception as e:  # the object is left out, by name
                    errors[it["id"]] = f"{type(e).__name__}: {e}"
        if not rows:
            return np.zeros((0, int(self.spec.get("dim") or 0))), [], errors
        dims = {len(r) for r in rows}
        want = self.spec.get("dim") or (dims.pop() if len(dims) == 1 else None)
        if want is None:
            raise FitError(f"the feature vectors have different lengths: {sorted(dims)}")
        keep = [(r, i) for r, i in zip(rows, ids) if len(r) == want]
        for r, i in zip(rows, ids):
            if len(r) != want:
                errors[i] = f"{len(r)} features where the model has {want}"
        self.spec["dim"] = int(want)
        return np.stack([r for r, _ in keep]) if keep else np.zeros((0, want)), [i for _, i in keep], errors


def items_of(key: dict, ids: list[str], key_path: str | Path | None, media: str | Path | None, need: bool) -> list[dict]:
    """{"path", "id"} for each id, the path from the key's sidecar. Only the ids asked for are looked up."""
    side = media or (f"{key_path}.sources.json" if key_path else None)
    paths: dict[str, str] = {}
    if side and Path(side).is_file():
        from .tune_extractor import media_of

        every = media_of(side)
        paths = {i: every[i] for i in ids if i in every}
    elif need:
        raise FitError(f"{side}: no sidecar with each object's media; point --media at one")
    if need and (lost := [i for i in ids if i not in paths]):
        raise FitError(f"no media for {len(lost)} object(s): {', '.join(lost[:5])}")
    from .tune_extractor import item_of

    out = []
    for i in ids:
        it = {"id": i, **((item_of(paths[i], i)[0]) if i in paths else {})}
        if (n := _length(key["objects"][i])) is not None:
            it["length"] = n
        out.append(it)
    return out


# ---- learners --------------------------------------------------------------------------------------------------------

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _loss(task: str, out: np.ndarray, y: np.ndarray) -> float:
    if task == "classify":
        p = _softmax(out)
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))
    return float(np.mean((out[:, 0] - y) ** 2) / 2)


def forward(arch: str, t: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """The model's raw outputs for rows of features, in numpy: what predict runs for linear and mlp."""
    z = (x - t["mean"]) / t["scale"]
    if arch == "linear":
        return z @ t["W"] + t["b"]
    if arch == "mlp":
        return np.maximum(z @ t["W1"] + t["b1"], 0.0) @ t["W2"] + t["b2"]
    raise FitError(f"no numpy forward pass for {arch}")


def fit_linear(z: np.ndarray, y: np.ndarray, k: int, task: str, epochs: int, lr: float, l2: float, seed: int):
    """Logistic (softmax) or ridge regression by full-batch gradient descent. Starts from small seeded weights."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.01, (z.shape[1], k))
    b = np.zeros(k)
    w0, n = w.copy(), len(z)
    hot = np.eye(k)[y] if task == "classify" else None
    losses = []
    for e in range(epochs + 1):
        out = z @ w + b
        losses.append(_loss(task, out, y) + l2 / 2 * float(np.sum(w * w)))
        if e == epochs:
            break
        g = (_softmax(out) - hot) / n if task == "classify" else (out - y[:, None]) / n
        w -= lr * (z.T @ g + l2 * w)
        b -= lr * g.sum(axis=0)
    return {"W": w, "b": b}, {"initial_loss": losses[0], "final_loss": losses[-1],
                              "weights_moved_l2": float(np.linalg.norm(w - w0)), "loss_curve": losses[:: max(1, epochs // 20)]}


def fit_sklearn(z: np.ndarray, y: np.ndarray, k: int, task: str, epochs: int, l2: float, seed: int):
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        raise FitError("--learner sklearn-logistic needs scikit-learn (pip install scikit-learn)") from None
    if task != "classify":
        raise FitError("sklearn-logistic classifies; use linear to regress numbers")
    m = LogisticRegression(C=1.0 / max(l2 * len(z), 1e-12), max_iter=max(epochs, 100), random_state=seed).fit(z, y)
    if k == 2:  # one logit for class 1: softmax over [0, logit] is the same model
        w = np.hstack([np.zeros((z.shape[1], 1)), m.coef_.T])
        b = np.array([0.0, float(m.intercept_[0])])
    else:
        w, b = m.coef_.T.copy(), m.intercept_.copy()
    before = _loss(task, np.zeros((len(z), k)), y)
    return {"W": w, "b": b}, {"initial_loss": before, "final_loss": _loss(task, z @ w + b, y),
                              "weights_moved_l2": float(np.linalg.norm(w)), "iterations": int(np.max(m.n_iter_))}


def fit_mlp(z: np.ndarray, y: np.ndarray, k: int, task: str, epochs: int, lr: float, l2: float, seed: int, hidden: int):
    try:
        import torch
    except ImportError:
        raise FitError("--learner mlp needs torch (pip install minipeek[train])") from None
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, k))
    start = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=l2)
    x = torch.tensor(z, dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.long if task == "classify" else torch.float32)
    lossf = (lambda o: torch.nn.functional.cross_entropy(o, t)) if task == "classify" else (
        lambda o: torch.nn.functional.mse_loss(o[:, 0], t) / 2)
    losses = []
    for e in range(epochs + 1):
        loss = lossf(net(x))
        losses.append(float(loss))
        if e == epochs:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    moved = float(sum(torch.sum((p.detach() - s) ** 2) for p, s in zip(net.parameters(), start)) ** 0.5)
    l1, l2_ = net[0], net[2]
    tensors = {"W1": l1.weight.detach().numpy().T, "b1": l1.bias.detach().numpy(),
               "W2": l2_.weight.detach().numpy().T, "b2": l2_.bias.detach().numpy()}
    return {k_: v.astype(np.float64) for k_, v in tensors.items()}, {
        "initial_loss": losses[0], "final_loss": losses[-1], "weights_moved_l2": moved,
        "loss_curve": losses[:: max(1, epochs // 20)]}


# ---- fine-tuning (optional: torch, transformers, and peft for LoRA) ---------------------------------------------------

def _hf_model(base: str, modality: str, k: int, lora: dict | None):
    try:
        import torch  # noqa: F401
        import transformers as tf
    except ImportError:
        raise FitError("--learner finetune needs torch and transformers (pip install minipeek[train])") from None
    if modality == "text":
        prep = tf.AutoTokenizer.from_pretrained(base)
        model = tf.AutoModelForSequenceClassification.from_pretrained(base, num_labels=k, ignore_mismatched_sizes=True)
        if prep.pad_token is None:
            prep.pad_token = prep.eos_token or prep.unk_token
            model.config.pad_token_id = prep.pad_token_id
    else:
        prep = tf.AutoImageProcessor.from_pretrained(base)
        model = tf.AutoModelForImageClassification.from_pretrained(base, num_labels=k, ignore_mismatched_sizes=True)
    if lora:
        import peft

        model = peft.get_peft_model(model, peft.LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=0.0,
                                                           target_modules=lora["target_modules"]))
        for n, p in model.named_parameters():  # the new head learns in full
            if set(n.split(".")) & {"classifier", "score"}:
                p.requires_grad = True
    return prep, model


def _hf_inputs(prep, modality: str, data: list):
    if modality == "text":
        return prep(data, padding=True, truncation=True, max_length=256, return_tensors="pt")
    import io

    from PIL import Image

    return prep(images=[Image.open(io.BytesIO(d)).convert("RGB") for d in data], return_tensors="pt")


def _media(items: list[dict], modality: str) -> list:
    return [Path(i["path"]).read_bytes().decode("utf-8", "replace") if modality == "text" else Path(i["path"]).read_bytes()
            for i in items]


def fit_finetune(items: list[dict], y: np.ndarray, k: int, task: str, *, base: str, modality: str, epochs: int,
                 lr: float, seed: int, batch: int = 8, use_lora: bool = True):
    if task != "classify":
        raise FitError("finetune classifies; use linear or mlp to regress numbers")
    if not base:
        raise FitError("--learner finetune needs --base: the model to start from (a Hub id or a local folder)")
    import torch

    lora = None
    if use_lora:
        try:
            import peft  # noqa: F401

            lora = {"r": 8, "alpha": 16, "target_modules": "all-linear"}
        except ImportError:
            lora = None
    torch.manual_seed(seed)
    prep, model = _hf_model(base, modality, k, lora)
    data = _media(items, modality)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    start = {n: p.detach().clone() for n, p in trainable.items()}
    opt = torch.optim.AdamW(trainable.values(), lr=lr)
    target = torch.tensor(y, dtype=torch.long)

    def epoch_loss(train: bool) -> float:
        model.train(train)
        total = 0.0
        order = torch.randperm(len(data)).tolist() if train else list(range(len(data)))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            with torch.set_grad_enabled(train):
                out = model(**_hf_inputs(prep, modality, [data[i] for i in idx])).logits
                loss = torch.nn.functional.cross_entropy(out, target[idx])
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss) * len(idx)
        return total / len(data)

    before = epoch_loss(False)
    for _ in range(epochs):
        epoch_loss(True)
    after = epoch_loss(False)
    moved = float(sum(torch.sum((p.detach() - start[n]) ** 2) for n, p in trainable.items()) ** 0.5)
    tensors = {n: p.detach().float().cpu().numpy() for n, p in trainable.items()}
    model.eval()
    return tensors, {"initial_loss": before, "final_loss": after, "weights_moved_l2": moved,
                     "base": base, "lora": lora, "trainable_tensors": len(tensors)}, (prep, model)


@lru_cache(maxsize=4)
def _hf_loaded(base: str, modality: str, k: int, lora_json: str, ns: str, root: str):
    import torch

    model = _load_rows(_plane(root), ns)
    prep, net = _hf_model(base, modality, k, json.loads(lora_json))
    state = {n: torch.tensor(v) for n, v in model[1].items()}
    names = dict(net.named_parameters())
    if lost := [n for n in state if n not in names]:
        raise FitError(f"the stored weights name {len(lost)} tensor(s) the base model lacks: {', '.join(lost[:3])}")
    with torch.no_grad():
        for n, v in state.items():
            names[n].copy_(v)
    net.eval()
    return prep, net


# ---- MVS -------------------------------------------------------------------------------------------------------------

def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def save(plane, card: dict, tensors: dict[str, np.ndarray]) -> str:
    """Write one model version into its own namespace. A version that exists is refused."""
    ns = namespace(card["name"], card["version"])
    if plane.exists(ns):
        raise FitError(f"model {card['name']}@{card['version']} exists: a version is never overwritten, give it a new one")
    plane.create(ns)
    rows = []
    for i, (n, a) in enumerate(sorted(tensors.items())):
        a = np.asarray(a, dtype=np.float32)
        pay = {"kind": "tensor", "name": n, "shape": list(a.shape), "dtype": "float32", "sha256": _sha(a)}
        rows.append(("upsert", f"tensor-{i:05d}", {"w": a.ravel()}, pay, mvs._json_bytes(pay)))
    card = {**card, "tensors": sorted(tensors)}
    rows.append(("upsert", CARD, {}, {"kind": "card", **card}, mvs._json_bytes({"kind": "card", **card})))
    batch, size, n = [], 0, 0
    for op in rows:  # the card goes in the last commit: a model cut short has no card and is refused when read
        batch.append(op)
        size += op[2]["w"].nbytes if op[2] else 0
        if size >= BATCH_BYTES or op is rows[-1]:
            n += 1
            # each commit at its own number, create-only: a second writer of this version loses commit 1 and writes
            # nothing, so the version that stays is one whole model
            if not plane.commit_at(ns, n, batch):
                raise FitError(f"another process wrote {card['name']}@{card['version']} at the same time; this one is not it")
            batch, size = [], 0
    return ns


def _load_rows(plane, ns: str) -> tuple[dict, dict[str, np.ndarray]]:
    if not plane.exists(ns):
        raise FitError(f"no model in namespace {ns}")
    rows: dict[str, dict] = {}
    cards = 0
    for c in plane.read(ns):
        for op in c["ops"]:
            cards += op[0] == "upsert" and op[1] == CARD
            mvs.apply(rows, op)
    if CARD not in rows:
        raise FitError(f"{ns} has no card: its write did not finish")
    if cards != 1:
        raise FitError(f"{ns} was written more than once; it is not one model")
    card = {k: v for k, v in rows[CARD]["payload"].items() if k != "kind"}
    tensors = {}
    for rid, r in rows.items():
        p = r["payload"]
        if p.get("kind") != "tensor":
            continue
        a = np.asarray(r["vectors"]["w"], dtype=np.float32).reshape(p["shape"])
        if _sha(a) != p["sha256"]:
            raise FitError(f"{ns}: tensor {p['name']} does not match its sha256")
        tensors[p["name"]] = a
    if sorted(tensors) != sorted(card["tensors"]):
        raise FitError(f"{ns}: the card names tensors {card['tensors']} and the rows hold {sorted(tensors)}")
    return card, tensors


class Model:
    """A stored model version: its card and weights, read from MVS only."""

    def __init__(self, card: dict, tensors: dict[str, np.ndarray], root: str | None = None):
        self.card, self.tensors, self.root = card, tensors, root
        self._features: Features | None = None
        self._hf = None  # the fine-tuned network in memory, right after fit; otherwise read from MVS

    @classmethod
    def load(cls, ref: str, home: str | Path | None = None) -> "Model":
        name, version = parse_ref(ref)
        root = str(_root(home))
        card, tensors = _load_rows(_plane(root), namespace(name, version))
        return cls(card, tensors, root)

    @property
    def id(self) -> str:
        return f"{self.card['name']}@{self.card['version']}"

    def features(self) -> Features:
        if self._features is None:
            self._features = Features(self.card["features"])
        return self._features

    def outputs(self, items: list[dict], x: np.ndarray | None = None) -> np.ndarray:
        if self.card["learner"] == "finetune":
            import torch

            f = self.card["features"]
            prep, net = self._hf or _hf_loaded(self.card["fit"]["base"], f["modality"], len(self.card["classes"]),
                                   json.dumps(self.card["fit"]["lora"]), namespace(self.card["name"], self.card["version"]),
                                   self.root)
            with torch.no_grad():
                return net(**_hf_inputs(prep, f["modality"], _media(items, f["modality"]))).logits.float().numpy()
        arch = "mlp" if self.card["learner"] == "mlp" else "linear"
        return forward(arch, self.tensors, x.astype(np.float32))

    def answers(self, out: np.ndarray) -> list:
        if self.card["task"] == "classify":
            return [self.card["classes"][int(j)] for j in np.argmax(out, axis=1)]
        mu, sd = self.tensors["y_norm"]
        return [float(v) * float(sd) + float(mu) for v in out[:, 0]]

    def piece(self, item: dict, answer: Any) -> list[dict]:
        """What an extractor writes for one object: a value, or one labelled span over the object."""
        if self.card["target"] != "labels":
            return [{self.card["target"]: answer}]
        if item.get("length") is not None:
            return [{"start": 0.0, "end": float(item["length"]), "label": answer}]
        return [{"label": answer}]

    def predict(self, items: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
        """({object id: prediction as measure reads it}, {object id: why it has none})."""
        from .tune_extractor import prediction

        if self.card["learner"] == "span-steps":  # a span model: steps in, whole spans out (spans_fit.py)
            from . import spans_fit

            return spans_fit.predict(self, items)

        if self.card["learner"] == "finetune":
            ok, errors, x = [], {}, None
            for it in items:
                if it.get("path") and Path(it["path"]).is_file():
                    ok.append(it)
                else:
                    errors[it["id"]] = "no media"
        else:
            x, ids, errors = self.features().matrix(items)
            by_item = {it["id"]: it for it in items}
            ok = [by_item[i] for i in ids]
        if not ok:
            return {}, errors
        answers = self.answers(self.outputs(ok, x))
        return {it["id"]: prediction(self.piece(it, a)) for it, a in zip(ok, answers)}, errors


# ---- fit -------------------------------------------------------------------------------------------------------------

def feature_spec(features: str | None = None, embed: str | None = None, embed_output: str | None = None) -> dict:
    if bool(features) == bool(embed):
        raise FitError("give --features RECORD|module:function or --embed text|image, one of them")
    if features:
        ref = str(Path(features).resolve()) if Path(features).is_dir() else features
        return {"kind": "function", "ref": ref}
    from . import defaults

    if embed not in ("text", "image"):
        raise FitError("--embed is text or image")
    return {"kind": "embed", "modality": embed, "output": embed_output or defaults.get(f"outputs.{embed}")}


def fit(key_path: str | Path, *, target: str, name: str, version: str, home: str | Path | None = None,
        learner: str = "linear", features: str | None = None, embed: str | None = None, embed_output: str | None = None,
        media: str | Path | None = None, task: str = "auto", epochs: int = 300, lr: float | None = None,
        l2: float = 1e-3, seed: int = 0, hidden: int = 32, base: str | None = None, lora: bool = True,
        folds: str | None = None, say: Callable[[str], None] = lambda s: None) -> dict:
    """Train on the key's tuning split, write the model to MVS, log the tuning score as a trial. -> a summary.

    folds="by-source": the tuning score is out of fold. Each source (an object's `source`, else its id, as measure
    groups items) is predicted by a model trained on every other source, so the score is never one the model was
    trained on; the model stored is then trained on all of them."""
    if folds not in (None, "by-source"):
        raise FitError("--folds is by-source")
    if learner not in LEARNERS:
        raise FitError(f"--learner is one of {', '.join(LEARNERS)}")
    if epochs < 1:
        raise FitError("--epochs is 1 or more")
    ns = namespace(name, version)
    root = _root(home)
    plane = _plane(root)
    if plane.exists(ns):
        raise FitError(f"model {name}@{version} exists: a version is never overwritten, give it a new one")
    key = measure.load_key(key_path)
    if target != "labels" and not any(target in (o.get("values") or {}) for o in key["objects"].values()):
        raise FitError(f"no object in the key has a value {target!r}; --target is a value name or labels")
    held = measure.heldout_set(key)
    tuning = measure.split_ids(key, "tuning")
    if held & set(tuning):  # split_ids makes this impossible; kept so a change there cannot train on held-out objects
        raise FitError("a held-out object reached the training set")
    labelled = [i for i in tuning if target_of(key["objects"][i], target) is not None]
    if len(labelled) < 2:
        raise FitError(f"the tuning split has {len(labelled)} object(s) with a {target} answer; fitting needs 2 or more")
    if target == "labels" and (lost := [i for i in labelled if _length(key["objects"][i]) is None]):
        raise FitError(f"--target labels writes one span over each object, which needs its length: {', '.join(lost[:5])}")
    spec = {"kind": "media", "modality": embed} if learner == "finetune" else feature_spec(features, embed, embed_output)
    if learner == "finetune" and embed not in ("text", "image"):
        raise FitError("--learner finetune reads the media itself: give --embed text or --embed image")
    items = items_of(key, labelled, key_path, media, need=spec["kind"] != "function")
    measure.trial(key_path, key)

    ys_all = [target_of(key["objects"][i], target) for i in labelled]
    kind = _task(ys_all, task)
    if learner == "finetune":
        feats, ids, errors, x = None, [it["id"] for it in items], {}, None
    else:
        feats = Features(spec)
        x, ids, errors = feats.matrix(items)
        spec = feats.spec
    if errors:
        say(f"{len(errors)} object(s) left out, no features: {json.dumps(dict(list(errors.items())[:3]))}")
    if len(ids) < 2:
        raise FitError("fewer than 2 training objects have features")
    by_id = {i: target_of(key["objects"][i], target) for i in ids}
    if kind == "classify":
        classes = sorted({json.dumps(v, sort_keys=True) for v in by_id.values()})
        if len(classes) < 2:
            raise FitError("every training answer is the same class; there is nothing to learn")
        classes = [json.loads(c) for c in classes]
        index = {json.dumps(c, sort_keys=True): j for j, c in enumerate(classes)}
        y = np.array([index[json.dumps(by_id[i], sort_keys=True)] for i in ids])
        k = len(classes)
    else:
        classes, k = None, 1
        yv = np.array([float(by_id[i]) for i in ids])
        y = yv

    params = {"epochs": epochs, "l2": l2, "seed": seed}
    if learner == "finetune":
        params.update(lr=lr or 5e-4, base=base, lora=lora)
    elif learner == "linear":
        params["lr"] = lr or 0.5
    elif learner == "mlp":
        params.update(lr=lr or 0.01, hidden=hidden)
    order = {it["id"]: it for it in items}

    def train(sel: np.ndarray):
        """(tensors, history, the fine-tuned network) from the training objects at `sel`; every statistic the model
        keeps (feature scale, the numbers' mean) is read from those objects only."""
        tensors: dict[str, np.ndarray] = {}
        ys = y[sel]
        if kind == "regress":
            mu, sd = float(ys.mean()), float(ys.std() or 1.0)
            ys = (ys - mu) / sd
            tensors["y_norm"] = np.array([mu, sd])
        if learner == "finetune":
            got, hist, net = fit_finetune([order[ids[j]] for j in sel], ys, k, kind, base=base, modality=embed,
                                          epochs=epochs, lr=params["lr"], seed=seed, use_lora=lora)
            tensors.update(got)
            return tensors, hist, net
        xs = x[sel]
        mean = xs.mean(axis=0)
        scale = xs.std(axis=0)
        scale[scale < 1e-12] = 1.0
        z = (xs - mean) / scale
        tensors.update(mean=mean, scale=scale)
        if learner == "linear":
            got, hist = fit_linear(z, ys, k, kind, epochs, params["lr"], l2, seed)
        elif learner == "sklearn-logistic":
            got, hist = fit_sklearn(z, ys, k, kind, epochs, l2, seed)
        else:
            got, hist = fit_mlp(z, ys, k, kind, epochs, params["lr"], l2, seed, hidden)
        tensors.update(got)
        return tensors, hist, None

    def held_answers(tensors, net, sel: np.ndarray) -> list:
        m = Model({"learner": learner, "task": kind, "classes": classes, "target": target, "features": spec,
                   "fit": {"base": base}}, {n: np.asarray(v, dtype=np.float32) for n, v in tensors.items()}, str(root))
        m._features, m._hf = feats, net
        return m.answers(m.outputs([order[ids[j]] for j in sel], None if x is None else x[sel].astype(np.float32)))

    oof: dict | None = None
    declared = bool(measure.folds(key))
    if folds:
        # the key's declared folds when it has them (a coordinator's frozen assignment), else one fold per group
        src = [measure.fold_of(key, i) if declared else measure.group_of(key, i) for i in ids]
        groups = sorted(set(src))
        if len(groups) < 2:
            raise FitError("--folds by-source needs objects from 2 or more sources in the tuning split")
        oof = {}
        for g in groups:
            out_idx = np.array([j for j, s_ in enumerate(src) if s_ == g])
            in_idx = np.array([j for j, s_ in enumerate(src) if s_ != g])
            if declared:  # refused before anything trains: a row of this fold, its group, retired or held out
                try:
                    measure.check_training(key, g, [ids[j] for j in in_idx])
                except measure.MeasureError as e:
                    raise FitError(str(e)) from None
            if kind == "classify" and len(set(y[in_idx].tolist())) < 2:
                raise FitError(f"without source {g} the training objects hold one class; there is nothing to learn")
            t_, _, net_ = train(in_idx)
            from . import progress

            progress.note("fit fold", root, extractor=f"{name}@{version}", fold=g, of=len(groups),
                          held_out_objects=len(out_idx))
            for j, a in zip(out_idx, held_answers(t_, net_, out_idx)):
                oof[ids[j]] = tune_prediction(Model({"target": target}, {}), order[ids[j]], a)
        say(f"out of fold by source: {len(groups)} folds over {len(ids)} objects")
    try:  # the final model's rows: development objects only
        measure.check_training(key, None, ids)
    except measure.MeasureError as e:
        raise FitError(str(e)) from None
    tensors, history, trained = train(np.arange(len(ids)))
    say(f"{learner}: loss {history['initial_loss']:.4f} -> {history['final_loss']:.4f}, "
        f"weights moved {history['weights_moved_l2']:.4f}")

    card = {"name": name, "version": str(version), "learner": learner, "task": kind, "target": target, "classes": classes,
            "hyperparameters": params, "seed": seed, "features": spec,
            "key": {"dataset": key["dataset"], "version": key["version"], "key_sha256": measure._sha(key),
                    "truth": key["truth"], "labelled_by": key.get("labelled_by"), "use": key.get("use", "publish"),
                    "licence": key.get("licence")},
            "teacher_labels": key["truth"] == "model", "training_ids": ids, "fit": history,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")}
    model = Model(card, {n: np.asarray(v, dtype=np.float32) for n, v in tensors.items()}, str(root))
    if oof is not None:  # the score the board keeps is one no model was trained on
        preds = oof
    elif learner != "finetune":
        model._features = feats
        by_item = {it["id"]: it for it in items}
        preds = {i: tune_prediction(model, by_item[i], a)
                 for i, a in zip(ids, model.answers(model.outputs([], x.astype(np.float32))))}
    else:
        model._hf = trained
        preds, _ = model.predict([it for it in items if it["id"] in set(ids)])
    metric = "value_accuracy" if target != "labels" else "label_accuracy"
    if metric not in key["measures"]:
        raise FitError(f"the key does not measure {metric}, so a fit on {target} cannot be scored")
    r = measure.run(key, preds, split="tuning", primary=metric, candidate=f"{name}@{version}")
    card["metrics"] = {"tuning": r["measures"], "measured_on": metric,
                       "tuning_is": "out_of_fold_by_source" if folds else "in_sample"}
    if folds:
        card["folds"] = ({"by": "declared", "count": len(set(measure.fold_of(key, i) for i in ids)),
                          "groups": len(set(measure.group_of(key, i) for i in ids))} if declared
                         else {"by": "source", "count": len(set(measure.group_of(key, i) for i in ids))})
    if retired := measure.split_ids(key, "diagnostic"):
        card["retired_excluded"] = retired  # exposed objects: never trained on; scored apart with --split diagnostic
    if kind == "regress":
        card["metrics"]["tuning_rmse"] = float(np.sqrt(np.mean([
            (preds[i]["values"][target] - float(by_id[i])) ** 2 for i in ids])))
    save(plane, card, tensors)
    note = f"fit {learner} " + json.dumps(params, sort_keys=True, default=str)
    n = trials.record(root, json.loads(json.dumps(r, default=str)), note=note, setting="isolated",
                      tags={"model": f"{name}@{version}", "namespace": ns, "learner": learner,
                            "tuning_is": card["metrics"]["tuning_is"]})["n"]
    return {"model": f"{name}@{version}", "namespace": ns, "learner": learner, "task": kind, "trial": n,
            "training_objects": len(ids), "left_out": errors, "tuning": r["measures"], "fit": history,
            "tuning_is": card["metrics"]["tuning_is"], **({"folds": card["folds"]} if folds else {}),
            "teacher_labels": card["teacher_labels"],
            "confirm": f"minipeek predict --model {name}@{version} --key {key_path} --split heldout -o preds.json"}


def tune_prediction(model: Model, item: dict, answer: Any) -> dict:
    from .tune_extractor import prediction

    return prediction(model.piece(item, answer))


def predict(ref: str, key_path: str | Path, split: str = "heldout", home: str | Path | None = None,
            media: str | Path | None = None) -> tuple[dict, dict]:
    """Load the model from MVS and predict every object of the key's split. -> (predictions, {id: why none})."""
    model = Model.load(ref, home)
    key = measure.load_key(key_path)
    ids = measure.split_ids(key, split)
    items = items_of(key, ids, key_path, media,
                     need=model.card["features"]["kind"] != "function" and bool(model.card["features"].get("output", True)))
    return model.predict(items)


# ---- a record --------------------------------------------------------------------------------------------------------

RUN_PY = '''"""{name}@{version}, trained by `minipeek fit`. run() loads the weights from the MVS namespace {ns}."""
from minipeek import fit

MODEL = "{name}@{version}"


def run(item, params):
    return fit.run_item(MODEL, item, params or {{}})
'''


def export_record(ref: str, folder: str | Path, home: str | Path | None = None) -> Path:
    """A record folder (plugin.yaml and run.py) for a stored model."""
    import re

    import yaml

    model = Model.load(ref, home)
    c = model.card
    rec_name = re.sub(r"\W", "_", c["name"])
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{2,63}", rec_name):
        raise FitError(f"{rec_name!r}: a record's name is 3 to 64 letters, digits and underscores, starting with a letter")
    out = Path(folder)
    if (out / "plugin.yaml").exists():
        raise FitError(f"{out} already holds a record")
    out.mkdir(parents=True, exist_ok=True)
    ns = namespace(c["name"], c["version"])
    doc = {"name": rec_name, "version": str(c["version"]),
           "description": f"A {c['learner']} model of {c['target']}, trained by minipeek fit on "
                          f"{c['key']['dataset']}@{c['key']['version']} (truth: {c['key']['truth']}).",
           "weights": {"mvs_namespace": ns, "model": model.id, "learner": c["learner"],
                       "teacher_labels": c["teacher_labels"], "training_data": c["key"]}}
    (out / "plugin.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    (out / "run.py").write_text(RUN_PY.format(name=c["name"], version=c["version"], ns=ns))
    return out


@lru_cache(maxsize=8)
def _cached(ref: str, root: str) -> Model:
    return Model.load(ref, root)


def run_item(ref: str, item: dict, params: dict) -> list[dict]:
    """One object's pieces, as an extractor record's run() returns them."""
    model = _cached(ref, str(_root(params.get("home"))))
    preds, errors = model.predict([{"id": str(item.get("id", "item")), **item}])
    if errors:
        raise FitError(next(iter(errors.values())))
    oid = str(item.get("id", "item"))
    p = preds[oid]
    if model.card["target"] in ("labels", "spans"):
        return [dict(s) for s in p.get("spans") or []] or [{"label": (p.get("values") or {}).get("label")}]
    return [{model.card["target"]: p["values"][model.card["target"]]}]


# ---- the commands ----------------------------------------------------------------------------------------------------

def main_fit(a) -> int:
    try:
        if a.model:  # export a stored model, no training
            if not a.export_record:
                raise FitError("--model is for --export-record: a stored model's record folder")
            print(json.dumps({"record": str(export_record(a.model, a.export_record, a.home))}))
            return 0
        if a.curve:  # how the score grows with the label count; nothing is stored
            if a.target != "spans" or not a.key:
                raise FitError("--curve reads a learning curve for KEY --target spans")
            from . import spans_fit

            print(json.dumps(spans_fit.curve(a.key, media=a.media, embed_output=a.embed_output, pictures=a.embed != "none",
                                             epochs=max(a.epochs, 300), l2=max(a.l2, 1e-2),
                                             say=lambda s: print(s, file=sys.stderr, flush=True)), indent=1))
            return 0
        if not (a.key and a.target and a.name and a.version):
            raise FitError("fit needs KEY, --target, --name and --version")
        if a.target == "spans":  # a model that writes several labelled spans per object: its own learner
            from . import spans_fit

            out = spans_fit.fit(a.key, name=a.name, version=a.version, home=a.home, media=a.media, embed_output=a.embed_output,
                                pictures=a.embed != "none", epochs=max(a.epochs, 300), l2=max(a.l2, 1e-2), seed=a.seed,
                                say=lambda s: print(s, file=sys.stderr, flush=True))
            if a.export_record:
                out["record"] = str(export_record(out["model"], a.export_record, a.home))
            out["fit"] = {k: v for k, v in out["fit"].items() if k != "loss_curve"}
            print(json.dumps(out, indent=1, default=str))
            return 0
        out = fit(a.key, target=a.target, name=a.name, version=a.version, home=a.home, learner=a.learner,
                  features=a.features, embed=a.embed, embed_output=a.embed_output, media=a.media, task=a.task,
                  epochs=a.epochs, lr=a.lr, l2=a.l2, seed=a.seed, hidden=a.hidden, base=a.base, lora=not a.no_lora,
                  folds=a.folds, say=lambda s: print(s, file=sys.stderr, flush=True))
        if a.export_record:
            out["record"] = str(export_record(out["model"], a.export_record, a.home))
    except (ValueError, OSError, ImportError) as e:
        print(f"fit: {e}", file=sys.stderr)
        return 2
    out["fit"] = {k: v for k, v in out["fit"].items() if k != "loss_curve"}
    print(json.dumps(out, indent=1, default=str))
    return 0


def predict_record(folder: str | Path, key_path: str | Path, split: str = "heldout", media: str | None = None,
                   params: dict | None = None) -> tuple[dict, dict]:
    """(predictions, errors) of a record folder's run(item, params) over an answer key's split, in the record's own
    environment: how a held-out read, and its rerun, are made without a script outside minipeek."""
    from . import measure
    from .author import RecordRunner
    from .tune_extractor import media_of, predict as run_over

    key = measure.load_key(key_path)
    ids = list(key["objects"]) if split == "all" else measure.split_ids(key, split)
    if not ids:
        raise ValueError(f"the key has no objects in the {split} split")
    every = media_of(media or f"{key_path}.sources.json")
    if lost := [i for i in ids if i not in every]:
        raise ValueError(f"no media for {len(lost)} object(s): {', '.join(lost[:5])}")
    runner = RecordRunner(folder)
    try:
        preds, errors, _ = run_over(runner, every, ids, dict(params or {}))
    finally:
        getattr(runner, "close", lambda: None)()
    return preds, errors


def main_predict(a) -> int:
    if bool(a.model) == bool(a.record):
        print("predict: name one of --model NAME@VERSION or --record DIR", file=sys.stderr)
        return 2
    try:
        if a.record:
            preds, errors = predict_record(a.record, a.key, a.split, a.media, json.loads(a.params) if a.params else None)
        else:
            preds, errors = predict(a.model, a.key, a.split, a.home, a.media)
    except (ValueError, OSError, ImportError) as e:
        print(f"predict: {e}", file=sys.stderr)
        return 2
    text = json.dumps(preds, indent=1, default=str) + "\n"
    if a.out:
        Path(a.out).write_text(text)
        print(json.dumps({"model": a.model or a.record, "split": a.split, "objects": len(preds), "no_prediction": errors}))
    else:
        sys.stdout.write(text)
    if errors:
        print(f"predict: {len(errors)} object(s) have no prediction and score as failed", file=sys.stderr)
    return 0


def add_parsers(sub) -> None:
    s = sub.add_parser("fit", help="train or fine-tune a model on an answer key's tuning split; its weights go to MVS "
                                   "and its tuning score to the board. Held-out objects are never read")
    s.add_argument("key", nargs="?", help="the answer key")
    s.add_argument("--target", help="a value name in the key, labels (each object's main span label), or spans (several "
                                    "labelled spans per object: a step model and a decoder, see spans_fit.py)")
    s.add_argument("--curve", action="store_true", help="with --target spans: the score at several label counts (folds by "
                                                        "source group, several draws) and whether more labels would "
                                                        "help. Stores nothing")
    s.add_argument("--features", metavar="RECORD|MODULE:FUNCTION", help="features(item) -> a vector or dict of numbers")
    s.add_argument("--embed", choices=["text", "image", "none"], help="embed each object's media instead (--target "
                                                                       "spans: none trains on position alone)")
    s.add_argument("--embed-output", dest="embed_output", help="which vector --embed makes (default: the default one)")
    s.add_argument("--media", help="the sidecar with each object's media path (default: KEY.sources.json)")
    s.add_argument("--learner", choices=LEARNERS, default="linear")
    s.add_argument("--folds", choices=["by-source"], help="score tuning out of fold: each fold the key declares (else each "
                                                         "source group) predicted by a model trained on the others' "
                                                         "development objects (the stored model trains on all of them)")
    s.add_argument("--task", choices=["auto", "classify", "regress"], default="auto")
    s.add_argument("--epochs", type=int, default=300, help="gradient steps (linear, mlp) or passes (finetune)")
    s.add_argument("--lr", type=float, help="learning rate (default: 0.5 linear, 0.01 mlp, 0.0005 finetune)")
    s.add_argument("--l2", type=float, default=1e-3, help="weight decay")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hidden", type=int, default=32, help="mlp: hidden units")
    s.add_argument("--base", help="finetune: the model to start from, a Hub id or a local folder")
    s.add_argument("--no-lora", dest="no_lora", action="store_true", help="finetune: train every weight, not LoRA")
    s.add_argument("--name", help="the model's name")
    s.add_argument("--version", help="the model's version; one that exists is refused")
    s.add_argument("--export-record", dest="export_record", metavar="DIR",
                   help="also write a record folder whose run() loads the weights from MVS")
    s.add_argument("--model", metavar="NAME@VERSION", help="with --export-record: export a stored model, no training")
    s = sub.add_parser("predict", help="predict an answer key's split, for measure: a model from MVS, or a record folder "
                                       "run in its own environment (run it twice for --rerun)")
    s.add_argument("--model", metavar="NAME@VERSION")
    s.add_argument("--record", metavar="DIR", help="a record folder (plugin.yaml, run.py) instead of a stored model")
    s.add_argument("--params", help="with --record: the parameters as JSON (each object's own sidecar params win)")
    s.add_argument("--key", required=True)
    s.add_argument("--split", choices=["heldout", "tuning", "all"], default="heldout")
    s.add_argument("--media", help="the sidecar with each object's media path (default: KEY.sources.json)")
    s.add_argument("-o", "--out", help="write the predictions here (default: stdout)")
