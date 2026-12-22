"""Functions from the model registry: run any record that carries a function block, with nothing built in.

A registry record (GET /v1/discovery/models, or MINIPEEK_REGISTRY_CATALOG) can say how to run it as a function: its
contract (the typed keys it reads and writes, whether it makes pieces), pinned requirements, the programs it calls,
default parameters, and its adapter's source with a sha256. minipeek runs it from that record alone:

- the adapter's source is checked against its sha256, so what runs is what the registry published;
- its requirements go into an environment of their own, made once and cached by the set of requirements, so two
  functions never share or break each other's packages;
- the adapter runs in that environment as run(item, params) -> [piece], over JSON on a pipe.

A manifest names a card in its `extractors:` section, the way it names a Hub model:

    extractors:
      - name: shots
        version: v1
        source: {catalog: pyscenedetect-content}

and a collection uses it like any extractor (`feature_extractor_name: shots`), with its parameters. No function's
name appears in minipeek: which functions exist is the registry's, and which one a decomposition uses is the
manifest's.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import media, registry

# The adapter runs in its own environment: this loads it from its file, reads {item, params} from stdin and writes
# the pieces to stdout as JSON. Anything the adapter prints goes to stderr, so stdout stays the answer.
RUNNER = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("adapter", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
real_stdout = sys.stdout
sys.stdout = sys.stderr
spec.loader.exec_module(mod)
req = json.load(sys.stdin)
out = mod.run(req["item"], req["params"])
real_stdout.write(json.dumps(out))
"""


class CardError(RuntimeError):
    pass


def _home() -> Path:
    d = media.cache_dir() / "functions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def record(card_id: str) -> dict:
    """The registry record for card_id, with its function block checked against its hash."""
    rec = next((r for r in registry.catalog() if r.get("id") == card_id), None)
    if rec is None:
        raise CardError(f"the registry has no record {card_id!r}")
    fn = rec.get("function")
    if not fn:
        raise CardError(f"{card_id} has no function block: the registry does not say how to run it as a function")
    if hashlib.sha256(fn["source"].encode()).hexdigest() != fn.get("sha256"):
        raise CardError(f"{card_id}: the adapter's source does not match its sha256")
    return rec


def functions() -> list[dict]:
    """Every record in the registry that can run as a function."""
    return [r for r in registry.catalog() if r.get("function")]


def fits(contract: dict, reads: str | None = None, writes: str | list | None = None, pieces: bool | None = None) -> bool:
    """Whether a function's contract reads a key of type `reads`, writes a key of type `writes` (a list: exactly these
    types and no others), and makes pieces or not."""
    if reads and not any(reads in r.split("|") for r in contract.get("reads") or []):
        return False
    types = set((contract.get("writes") or {}).values())
    if isinstance(writes, list) and types != set(writes):
        return False
    if isinstance(writes, str) and writes not in types:
        return False
    return pieces is None or bool(contract.get("pieces")) == pieces


def _stem(w: str) -> str:
    return w[:5]


def _overlap(query: str, rec: dict) -> int:
    """How many of the query's words (by stem: faces finds face) a record's own description holds (name, task, what it
    is best at, its search text)."""
    t, idn = rec.get("task") or {}, rec.get("identity") or {}
    text = " ".join([rec.get("id", ""), idn.get("display_name") or "", t.get("category") or "", t.get("best_at") or "",
                     " ".join(t.get("modalities_out") or []), rec.get("search_text") or ""]).lower()
    have = {_stem(w) for w in text.replace("_", " ").replace("-", " ").replace(",", " ").replace(".", " ").split()}
    words = {w for w in query.lower().replace("-", " ").split() if len(w) > 3}
    return sum(_stem(w) in have for w in words)


def discover(reads: str | None = None, writes: str | list | None = None, pieces: bool | None = None, words: str = "") -> list[dict]:
    """The registry's functions that can fill a need, found through the registry's retriever (the mixpeek-models
    listing searched by what the need reads and writes), each read back as its full record and checked against its
    contract. The listing ranks; the contract decides. Records the listing has not indexed yet are found in the catalog."""
    query = " ".join(x for x in ["runs as a function", f"reads {reads}" if reads else "", f"writes {' '.join(writes) if isinstance(writes, list) else writes}" if writes else "",
                                 "pieces" if pieces else "", words] if x)
    by_id = {r["id"]: r for r in functions()}
    found = registry.find(query)
    ranked = []
    for x in found.get("items") or []:
        if x.get("kind") != "model":
            continue
        # a hit that is a variant of a function record ranks that record (the listing found its family)
        for i in [x.get("subject_id")] + [v.strip() for v in str(x.get("variants") or "").split(",") if v.strip()]:
            if i not in ranked:
                ranked.append(i)
    # a record the listing has not indexed yet (published since its last sync) is ranked here by the same words
    # against its own description, after every record the listing ranked
    rest = sorted((i for i in by_id if i not in ranked), key=lambda i: -_overlap(query, by_id[i]))
    order = [i for i in ranked if i in by_id] + rest
    return [by_id[i] for i in order if fits(by_id[i]["function"]["contract"], reads, writes, pieces)]


_ENV_LOCK = threading.Lock()


def environment(fn: dict) -> str:
    """The python of an environment holding fn's requirements, made once per set of requirements."""
    with _ENV_LOCK:  # rows run side by side; one of them builds the environment
        return _environment(fn)


def _environment(fn: dict) -> str:
    missing = [t for t in fn.get("tools") or [] if not shutil.which(t)]
    if missing:
        raise CardError(f"needs {', '.join(missing)} on PATH")
    reqs = sorted(fn["requirements"])
    key = hashlib.sha256(json.dumps([sys.version_info[:2], reqs]).encode()).hexdigest()[:16]
    d = _home() / f"env-{key}"
    py = d / "bin" / "python"
    if not (d / ".ready").exists():
        if d.exists():
            shutil.rmtree(d)
        subprocess.run([sys.executable, "-m", "venv", str(d)], check=True)
        uv = shutil.which("uv")
        cmd = ([uv, "pip", "install", "--python", str(py), "-q"] if uv else [str(py), "-m", "pip", "install", "-q"]) + reqs
        p = subprocess.run(cmd, capture_output=True, text=True) if reqs else None  # a function on the standard library
        if p is not None and p.returncode != 0:
            raise CardError(f"installing {' '.join(reqs)} failed: {p.stderr.strip()[-400:]}")
        (d / ".ready").write_text(json.dumps(reqs))
    return str(py)


def call(card_id: str, item: dict, params: dict | None = None, rec: dict | None = None) -> list[dict]:
    """Run a card's function on one item: {path, start, end, ...keys}. Returns its pieces (or the keys it adds)."""
    rec = rec or record(card_id)
    fn = rec["function"]
    src = _home() / "src" / f"{fn['sha256'][:24]}.py"
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(fn["source"])
    # the key is everything the function is handed. A stem's sound, a piece's picture or a box is an input too: two
    # stems of one file over the same span are different calls. An item with only a file and a span keeps the key it had.
    more = {k: v for k, v in item.items() if k not in ("path", "start", "end", "out_dir") and v is not None}
    image = runtime_image(card_id, fn)
    # what ran is part of the key: the record's image and this machine's tools give different answers (an OCR record
    # shared about 89% of its texts across the two on 20 ads, 12-19), so a result from one is never read back as the other's
    key = hashlib.sha256(json.dumps([card_id, fn["sha256"], item.get("path"), item.get("start"), item.get("end"),
                                     params] + ([more] if more else []) + ([image] if image else []),
                                    sort_keys=True, default=str).encode()).hexdigest()[:24]
    out_dir = _home() / "out" / key
    done = out_dir / "result.json"
    if done.exists():  # the same function on the same span with the same parameters: read it back
        return json.loads(done.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    args = {**(fn.get("params") or {}), **(params or {})}
    if image:
        out = _call_in_image(card_id, image, {**item, "out_dir": str(out_dir)}, args)
    else:
        if "weights_dir" not in args and models_for(card_id):  # the image carries these; on this machine they are fetched
            args["weights_dir"] = weights(card_id)
        p = subprocess.run([environment(fn), "-c", RUNNER, str(src)], input=json.dumps({"item": {**item, "out_dir": str(out_dir)},
                                                                                      "params": args}),
                           capture_output=True, text=True, timeout=_timeout())
        if p.returncode != 0:
            raise CardError(f"{card_id} failed: {p.stderr.strip()[-2000:]}")
        out = json.loads(p.stdout or "[]")
    done.write_text(json.dumps(out))
    return out


# ---- a record's weights on this machine ------------------------------------------------------------------------------
# A model record says which plugins load it (mixpeek_wiring.extractors: [{extractor: "<plugin>@<version>"}]), and a
# function record's id is its plugin's name with dashes (some_plugin@v1 is some-plugin). Each model
# record lists its files with a sha256 and pins one commit (refs: hf://<repo>@<commit>). Mixpeek's image build puts exactly those files under
# /plugin/weights/<id>/; on this machine minipeek puts them under one folder the same way, checks every sha256, and
# hands the function that folder as params.weights_dir.

_WEIGHTS_LOCK = threading.Lock()


def _hf_commit(model: dict) -> tuple[str, str]:
    pins = [r[len("hf://"):] for r in model.get("refs") or [] if str(r).startswith("hf://") and "@" in str(r)]
    if len(pins) != 1:
        raise CardError(f"model record {model.get('id')} does not pin one Hugging Face commit (refs: hf://repo@commit)")
    repo, commit = pins[0].rsplit("@", 1)
    return repo, commit


def _fetch(url: str, dest: Path, sha256: str) -> None:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "minipeek"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise CardError(f"{url} has sha256 {h.hexdigest()}, and its model record says {sha256}: not using it")
    os.replace(tmp, dest)


def _plugin_name(name: str) -> str:
    return name.split("@", 1)[0].replace("_", "-").lower()


def models_for(card_id: str) -> list[dict]:
    """The model records whose mixpeek_wiring.extractors names the function record's plugin."""
    want = _plugin_name(card_id)
    return [r for r in registry.catalog()
            if any(_plugin_name(str((e or {}).get("extractor") or "")) == want
                   for e in ((r.get("mixpeek_wiring") or {}).get("extractors") or []))]


def weights(card_id: str) -> str:
    """The folder holding every file the plugin's model records list, each checked against its sha256: <folder>/<model
    id>/<file>, the layout of /plugin/weights in the record's image.

    A plugin with one model may still read weights_dir as that model's own folder (an image built before the layout).
    For it the folder handed over is the model's folder, with a <model id>/ inside linking back to its files, so
    <weights_dir>/<file> and <weights_dir>/<model id>/<file> are both the checked file and neither reading needs a
    branch on the record."""
    root = _home() / "weights"
    models = models_for(card_id)
    with _WEIGHTS_LOCK:
        for model in models:
            mid = model["id"]
            files = (model.get("run") or {}).get("files") or {}
            if not files:
                raise CardError(f"{card_id} loads model record {mid}, which lists no files with sha256s")
            repo, commit = _hf_commit(model)
            for name, sha in sorted(files.items()):
                dest = root / mid / name
                if dest.exists() and _sha256(dest) == sha:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                _fetch(f"https://huggingface.co/{repo}/resolve/{commit}/{name}", dest, sha)
        if len(models) != 1:
            return str(root)
        mid = models[0]["id"]
        own = root / mid
        for name in models[0]["run"]["files"]:
            link = own / mid / name
            if not link.is_symlink():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(os.path.relpath(own / name, link.parent))
        return str(own)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _timeout() -> int:
    return int(os.environ.get("MINIPEEK_FUNCTION_TIMEOUT", "3600"))


# ---- a record's own image ----------------------------------------------------------------------------------------
# A record's output is decided by the libraries it runs on: an OCR record on its image's library and on a Mac's
# newer one shared about 89% of their texts on the same 20 ads. Mixpeek runs a code record in the image approved for it, so
# minipeek runs it there too when the record names one and this machine can pull it, and on this machine's tools
# otherwise. MINIPEEK_FUNCTION_RUNTIME: auto (the default: the image when it can, else this machine), image (the
# image or an error), host (this machine's tools). MINIPEEK_FUNCTION_IMAGES: a JSON file of {record id: image}; the
# registry's records do not name their image yet. MINIPEEK_DOCKER_CONTEXT: the docker context to run them in.

_IMAGE_OK: dict[str, str | None] = {}
_IMAGE_LOCK = threading.Lock()
_SAID: set[str] = set()


def _docker() -> list[str]:
    cmd = [os.environ.get("MINIPEEK_DOCKER", "docker")]
    if os.environ.get("MINIPEEK_DOCKER_CONTEXT"):
        cmd += ["--context", os.environ["MINIPEEK_DOCKER_CONTEXT"]]
    return cmd


def image_named(card_id: str, fn: dict) -> str | None:
    """The record's image from the local map (MINIPEEK_FUNCTION_IMAGES), pinned by digest, or None. Registry records do
    not name their image yet, so the map is the only source."""
    img = None
    if os.environ.get("MINIPEEK_FUNCTION_IMAGES"):
        img = json.loads(Path(os.environ["MINIPEEK_FUNCTION_IMAGES"]).expanduser().read_text()).get(card_id)
    if img and "@sha256:" not in img:
        raise CardError(f"{card_id}: its image {img} is not pinned by digest (name@sha256:...), so what runs could change")
    return img or None


def _say(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        print(f"minipeek: {msg}", file=sys.stderr)


def runtime_image(card_id: str, fn: dict) -> str | None:
    """The image to run the record in, or None to run it on this machine's tools. Says which, once per record."""
    mode = os.environ.get("MINIPEEK_FUNCTION_RUNTIME", "auto")
    if mode not in ("auto", "image", "host"):
        raise CardError(f"MINIPEEK_FUNCTION_RUNTIME is {mode!r}: use auto, image or host")
    img = image_named(card_id, fn) if mode != "host" else None
    if not img:
        if mode == "image":
            raise CardError(f"{card_id}: MINIPEEK_FUNCTION_RUNTIME=image, and MINIPEEK_FUNCTION_IMAGES names no image for it")
        return None
    with _IMAGE_LOCK:
        if img not in _IMAGE_OK:
            _IMAGE_OK[img] = _pull(img)
    why = _IMAGE_OK[img]
    if why:
        if mode == "image":
            raise CardError(f"{card_id}: its image {img} cannot run here: {why}")
        _say(f"{card_id} runs on this machine's tools, so its answer can differ from Mixpeek's: its image {img} "
             f"cannot run here ({why})")
        return None
    arch = _image_arch(img)
    here = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "amd64", "amd64": "amd64"}.get(platform.machine(), platform.machine())
    note = ""
    if arch and arch != here:
        _EMULATED.add(img)
        note = (f", as linux/{arch} under emulation on this {here} machine, which is slower than a linux/{arch} host "
                f"(Rosetta or QEMU translate every instruction); the first item's time is reported when it ends")
    _say(f"{card_id} runs in its image {img.split('@')[0].rsplit('/', 1)[-1]}@{img.split('@sha256:')[1][:12]}{note}")
    return img


_EMULATED: set[str] = set()


def _pull(img: str) -> str | None:
    """None when img is on this machine or pulls; otherwise why it cannot run here."""
    if not shutil.which(_docker()[0]):
        return f"{_docker()[0]} is not installed"
    try:
        if subprocess.run(_docker() + ["image", "inspect", img], capture_output=True, timeout=60).returncode == 0:
            return None
        p = subprocess.run(_docker() + ["pull", "-q", "--platform", "linux/amd64", img], capture_output=True, text=True,
                           timeout=1800)
    except subprocess.TimeoutExpired:
        return "docker did not answer in time"
    if p.returncode != 0:
        err = (p.stderr or p.stdout).strip().splitlines()
        return err[-1][:300] if err else f"docker pull exited {p.returncode}"
    return None


def _image_arch(img: str) -> str | None:
    p = subprocess.run(_docker() + ["image", "inspect", img, "--format", "{{.Architecture}}"], capture_output=True, text=True,
                       timeout=60)
    return p.stdout.strip() or None if p.returncode == 0 else None


def _call_in_image(card_id: str, img: str, item: dict, params: dict) -> list[dict]:
    """Run the record in its image as Mixpeek's engine does (plugins/host.py, one request a line), with no network,
    its files read-only, a writable /tmp and the item's output folder at /out."""
    mounts, inside = {}, {}
    for k, v in item.items():
        if k == "out_dir" or not isinstance(v, str) or not os.path.isfile(v):
            continue
        d = str(Path(v).resolve().parent)
        mounts.setdefault(d, f"/in/{len(mounts)}")
        inside[k] = f"{mounts[d]}/{Path(v).name}"
    out_dir = item["out_dir"]
    os.chmod(out_dir, 0o777)  # the image runs as its own user
    cmd = _docker() + ["run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-e", "HOME=/tmp",
                       "-v", f"{out_dir}:/out"]
    for d, m in mounts.items():
        cmd += ["-v", f"{d}:{m}:ro"]
    cmd += ["--entrypoint", "python", img, "/plugin/host.py", "--worker", "/plugin/run.py"]
    req = json.dumps({"item": {**item, **inside, "out_dir": "/out"}, "params": params}) + "\n"
    began = time.monotonic()
    try:
        p = subprocess.run(cmd, input=req, capture_output=True, text=True, timeout=_timeout())
    except subprocess.TimeoutExpired:
        raise CardError(f"{card_id} ran past MINIPEEK_FUNCTION_TIMEOUT ({_timeout()} s) in its image") from None
    said = next((json.loads(line) for line in reversed(p.stdout.splitlines()) if line.startswith("{")), None)
    if said is None:
        raise CardError(f"{card_id} gave no answer in its image (exit {p.returncode}): {p.stderr.strip()[-2000:]}")
    if "error" in said and "No such file or directory" in said["error"]:
        raise CardError(f"{card_id} could not read its media in its image. The container runtime shares only some "
                        f"folders with its VM (colima: your home folder): keep media and MINIPEEK_HOME under one of "
                        f"them. {said['error'][-1000:]}")
    if "error" in said:
        raise CardError(f"{card_id} failed in its image: {said['error'][-2000:]}")
    if img in _EMULATED:
        _say(f"{card_id}: its first item took {time.monotonic() - began:.1f} s in its image under emulation")
    back = {m: d for d, m in mounts.items()}
    return _outside(said["pieces"], out_dir, back)


def _outside(x, out_dir: str, back: dict):
    """The answer's paths inside the container as this machine's paths."""
    if isinstance(x, dict):
        return {k: _outside(v, out_dir, back) for k, v in x.items()}
    if isinstance(x, list):
        return [_outside(v, out_dir, back) for v in x]
    if isinstance(x, str):
        if x == "/out" or x.startswith("/out/"):
            return out_dir + x[4:]
        for m, d in back.items():
            if x == m or x.startswith(m + "/"):
                return d + x[len(m):]
    return x


VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".m4v")


def clip(path: str, a: float, b: float) -> str:
    """[a, b) of a video as its own file with its sound, cached by content."""
    key = hashlib.sha256(f"{path}:{a:.3f}:{b:.3f}".encode()).hexdigest()[:24]
    dest = _home() / "clips" / f"{key}.mp4"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(dest) + ".part.mp4"
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-i", path, "-t", f"{max(b - a, 0.05):.3f}",
                            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", tmp], capture_output=True, timeout=600)
        if p.returncode != 0:
            raise CardError(f"could not cut {a:.2f}-{b:.2f} s of {path}: {p.stderr.decode()[-200:]}")
        os.replace(tmp, dest)
    return str(dest)


def still(path: str, t: float) -> str:
    """The frame at t seconds, as a JPEG, cached."""
    key = hashlib.sha256(f"{path}:{t:.3f}".encode()).hexdigest()[:24]
    dest = _home() / "stills" / f"{key}.jpg"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1", "-vf", "scale=512:-2",
                        str(dest)], capture_output=True, timeout=120)
    return str(dest)


# a piece's keys as minipeek's documents hold them: a picture is the document's thumbnail, a sound its audio file
def _field() -> dict:
    from . import declared

    return declared.by_type()  # the registry's published rule (file_fields), one source with Mixpeek


class MappedFileMissing(CardError):
    """A collection maps a function's file to a field and the document holds nothing there."""

    def __init__(self, read: str, field: str) -> None:
        self.read, self.field = read, field
        super().__init__(f"the function reads {read} from the field {field!r}, which the collection maps, and this "
                         "document holds no file there")


_MEDIA = ("video", "audio", "image")


def _media_reads(reads) -> list[tuple[list[str], list[str]]]:
    """A contract's reads as [(the read's names, the file types it accepts)], reads of no file left out. A registry
    function lists its reads with no names (["video|audio"]), so each type it accepts stands as its name; a plugin
    record names them ({"video": "video|audio"})."""
    out = []
    for key, kind in (reads.items() if isinstance(reads, dict) else [(None, r) for r in reads or []]):
        types = [t for t in dict.fromkeys(str(kind).split("|")) if t in _MEDIA]
        if types:
            out.append(([key] if key else list(types), types))
    return out


def _mapped(mapping) -> dict:
    """A collection's input_mappings as {the read: the document's field}."""
    out = {}
    for k, m in (mapping.items() if isinstance(mapping, dict) else []):
        if isinstance(m, dict):
            m = m.get("path") or m.get("source_path") or m.get("field")
        if isinstance(m, str) and m:
            out[k] = m.removeprefix("payload.")
    return out


def _held(v) -> bool:
    # Mixpeek asks for an address a worker can fetch; a file here is a local path, so any text counts
    return isinstance(v, str) and bool(v)


def source_writes(collection_id: str | None, collections: list[dict]) -> dict:
    """The writes block of the record that made a collection's documents: the nearest record above that writes a
    file, walking up only through collections that just store fields (each with one source). {} when there is none:
    an extractor that is no record, a bucket, or more than one source ends the walk. Mixpeek's source_files."""
    from . import declared, plugins

    by_id = {c.get("collection_id"): c for c in collections or []}
    seen: set = set()
    while collection_id and collection_id not in seen:
        seen.add(collection_id)
        coll = by_id.get(collection_id)
        if coll is None:
            break
        fe = coll.get("feature_extractor") or {"feature_extractor_name": "passthrough_extractor"}
        name, ver = fe.get("feature_extractor_name"), fe.get("version") or "v1"
        spec = plugins.REGISTRY.get(f"{name}@{ver}")
        rec = spec if spec and spec.get("card") else declared._record(name, ver)
        if not (spec and spec.get("card")) and declared._stores_only(name, rec):
            src = coll.get("source") or {}
            above = list(src.get("collection_ids") or []) if src.get("type") == "collection" else []
            if len(above) != 1:
                break
            collection_id = above[0]
            continue
        return dict((rec or {}).get("writes") or {})
    return {}


def document_file(row: dict, reads, mapping=None, written: dict | None = None) -> tuple[str, str] | None:
    """The field of a document a function reads its file from, and the type it is read as: one rule with Mixpeek
    (its document_file), checked against the cases both run (tests/data/document_file_vectors.json).

    1. A field the collection maps to a read is read. When it holds nothing the document is refused by name
       (MappedFileMissing): another field's file is not the one the collection asked for.
    2. With no mapping, a file the document's own record wrote is read first, when the read accepts its type.
       `written` is that record's writes block (source_writes): whose file it is comes from the record, never from
       the path or the field's name alone.
    3. Then the read's own name, the file field of each type it accepts, and the root file a piece is a span of.

    A piece with a span (start_time, end_time and a root file) skips 1 and 2. None when no field holds a file."""
    from . import declared

    ff = declared.file_fields()
    names, root = ff["by_type"], ff["root"]
    wanted, inputs = _media_reads(reads), _mapped(mapping)
    if not wanted:
        return None
    piece = row.get("start_time") is not None and row.get("end_time") is not None and _held(row.get(root))
    mapped = []
    for keys, types in wanted:
        k = next((k for k in keys if inputs.get(k)), None)
        if k:
            mapped.append((k, inputs[k], types[0]))
    if not piece:
        for _, field, kind in mapped:
            if _held(row.get(field)):
                return field, kind
        if mapped:
            raise MappedFileMissing(mapped[0][0], mapped[0][1])
        own = {names[t] for t in (written or {}).values() if t in names}
        for _, types in wanted:
            for t in types:
                if names.get(t) in own and _held(row.get(names[t])):
                    return names[t], t
    found = [(field, kind) for _, field, kind in mapped]
    for keys, types in wanted:
        # a named read is read as the first type it accepts; an unnamed one's names are its types
        found += [(k, k if k in types else types[0]) for k in keys]
        found += [(names[t], t) for t in types if t in names]
    found.append((root, "video"))
    for field, kind in found:
        if _held(row.get(field)):
            return field, kind
    return None


def _span(row: dict, reads, mapping=None, written: dict | None = None) -> tuple[str, float | None, float | None, float]:
    """The file a function reads for this row, the span of it, and where that file sits on the root's clock."""
    from . import declared

    got = document_file(row, reads, mapping, written)
    if got is None:
        raise CardError("the row has no video or audio to read")
    field = got[0]
    ff = declared.file_fields()
    root = ff["root"]
    spanned = row.get("start_time") is not None and row.get("end_time") is not None
    if spanned and field == ff["by_type"]["video"] and _held(row.get(root)):
        field = root  # a piece's clip is its span of the root: read there, so times stay on the root's clock
    path = str(media.local_path(row[field]))
    names = {k for keys, _ in _media_reads(reads) for k in keys}
    if spanned and (field == root or field in names):
        return path, float(row["start_time"]), float(row["end_time"]), 0.0
    if field == root or field in names:
        return path, None, None, 0.0
    # a file of the document's own (a separated source's sound, a mapped clip): read all of it
    return path, None, None, float(row.get("start_time") or 0.0)


def register_card(name: str, version: str, card_id: str) -> dict:
    """Register the registry's function card_id as the extractor name@version a manifest's collections use."""
    from . import plugins

    rec = record(card_id)
    c = rec["function"]["contract"]

    def run(row, params, ctx):
        # which file: the collection's mapping, then the file the row's own record wrote (document_file)
        coll = getattr(ctx, "collection", None) or {}
        mapping = (coll.get("feature_extractor") or {}).get("input_mappings")
        written = source_writes(row.get("collection_id"), getattr(ctx, "collections", None) or [])
        if _media_reads(c["reads"]):
            path, a, b, offset = _span(row, c["reads"], mapping, written)
        else:  # a function of fields alone (a segment, a box, lists of lines): no file to find, the row's span kept
            path, offset = None, 0.0
            a, b = (row.get("start_time"), row.get("end_time")) if row.get("start_time") is not None else (None, None)
        if a is not None and b is not None and b <= a:
            return []  # an empty span holds nothing for a function to read
        root = row.get("source_video_url") or path
        item = {"path": path, "start": a, "end": b}
        if row.get("audio_url"):
            item["audio"] = str(media.local_path(row["audio_url"]))
        # the piece's own keys the function reads (a box, its text), beside its media; a collection's input_mappings
        # may hand a read a field of another name
        names = _mapped(mapping)
        reads = c["reads"].keys() if isinstance(c["reads"], dict) else c["reads"]
        for k in {x for r in reads for x in str(r).split("|")} | {"text"}:
            src = names.get(k, k)
            if k not in ("video", "audio", "image") and row.get(src) is not None:
                item[k] = row[src]
        # a parameter that names a field of the input document (spans_field) brings that field with it
        for k, v in (params or {}).items():
            if k.endswith("_field") and isinstance(v, str) and row.get(v) is not None:
                item[v] = row[v]
        got = call(card_id, item, {k: v for k, v in (params or {}).items()}, rec)
        docs = []
        for i, piece in enumerate(got):
            field = _field()
            doc = {field.get(k, k): v for k, v in piece.items() if k not in ("start", "end")}
            s = piece.get("start", a if a is not None else 0.0)
            e = piece.get("end", b)
            if c["pieces"] and a is not None and b is not None and s is not None and e is not None:
                # a piece lies inside the span it came from (a function can stamp a frame's centre past a short span)
                s, e = min(max(float(s), a), b), min(max(float(e), a), b)
                if e <= s:  # found, but stamped past a span shorter than a frame: it covers that span
                    s, e = a, b
            doc.update({"start_time": None if s is None else round(float(s) + offset, 3),
                        "end_time": None if e is None else round(float(e) + offset, 3), "source_video_url": root})
            if c["pieces"]:
                doc.setdefault("span_index", i)
                # a piece of a video gets its own clip and picture, cut from the root on the root's clock, so the next
                # level (and a person looking at it) reads just this piece
                if doc.get("start_time") is not None and doc.get("end_time") is not None and "audio_url" not in doc \
                        and str(root).lower().endswith(VIDEO_SUFFIXES):
                    doc.setdefault("video_segment_url", clip(root, doc["start_time"], doc["end_time"]))
                    doc.setdefault("thumbnail_url", still(root, (doc["start_time"] + doc["end_time"]) / 2))
            docs.append(doc)
        return docs

    plug = next((p["name"] for p in registry.plugins() if p.get("record") == card_id), None)  # the record's own name
    spec = {"kind": "python", "fn": run, "vectors": {}, "card": card_id, "plugin": plug,
            "description": (rec.get("task") or {}).get("best_at") or card_id,
            "reads": list(c["reads"]), "writes": dict(c["writes"]), "pieces": name if c["pieces"] else None}
    plugins.REGISTRY[f"{name}@{version}"] = spec
    return spec
