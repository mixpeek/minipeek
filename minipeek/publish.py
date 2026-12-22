"""Send an extractor to Mixpeek's registry, private to your organization or public.

    minipeek publish registry/my_extractor/v1               # private: only the key's organization sees it
    minipeek publish registry/my_extractor/v1 --public      # public: needs a Mixpeek admin key and score.yaml
    minipeek publish registry/my_extractor/v1 --dry-run     # what would be sent, and nothing sent

The folder holds the record: plugin.yaml, and whatever it uses (run.py, requirements.lock, score.yaml, evidence). The
key is MIXPEEK_API_KEY, or the one an earlier `minipeek push` signed up for, and it decides whose extractor this is.
Mixpeek decides whether a key may publish public, and runs its publishing check on score.yaml, so nothing here grants
either. Mixpeek's shared cloud runs a private extractor that only declares how to read and write. One that carries any of
RESTRICTED is stored and listed, and a manifest that names it is refused there; it runs in minipeek. A public one goes
through checking, landing, building and published, and `wait` follows it. A published version never changes: other files need a new version.

Three calls: POST /v1/extractors/submissions/uploads, PUT the zip to the address it answers, then confirm. The zip is
sent only when Mixpeek's answer repeats the visibility asked for, so an API that does not know the field cannot take an
extractor under another one.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import yaml

from .push import PushError, _req

MAX_BYTES = 500 * 1024 * 1024  # what Mixpeek accepts
SKIP = {"__pycache__", "node_modules", "venv"}


def files_of(folder: str | Path) -> list[Path]:
    """What goes into the zip. Hidden files (a .env, .git) and caches stay out; a link is refused, since what it points
    at may be anything on this machine."""
    root = Path(folder)
    out = []
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if any(p.startswith(".") or p in SKIP for p in rel.parts) or f.suffix == ".pyc":
            continue
        if f.is_symlink():
            raise PushError(f"{rel} is a link; put the file itself in the folder")
        if f.is_file():
            out.append(rel)
    return out


def archive(folder: str | Path, files: list[Path]) -> bytes:
    """The same files always make the same bytes, so sending a version twice is the same version."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.writestr(zipfile.ZipInfo(rel.as_posix(), (1980, 1, 1, 0, 0, 0)), (Path(folder) / rel).read_bytes(), zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def plan(folder: str | Path, public: bool = False) -> dict:
    """{name, version, description, visibility, files, archive}, or a PushError that says what the folder lacks."""
    f = Path(folder) / "plugin.yaml"
    if not f.is_file():
        raise PushError(f"{folder} has no plugin.yaml")
    try:
        rec = yaml.safe_load(f.read_text())
    except yaml.YAMLError as e:
        raise PushError(f"plugin.yaml: {str(e).splitlines()[0]}") from None
    rec = rec if isinstance(rec, dict) else {}
    name, version = rec.get("name"), rec.get("version")
    if not name or not version:
        raise PushError("plugin.yaml names no name and version")
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{2,63}", str(name)):
        raise PushError(f"{name!r}: a name is 3 to 64 letters, digits and underscores, starting with a letter")
    want = "public" if public else "private"
    if rec.get("visibility", want) != want:
        raise PushError(f"plugin.yaml says visibility: {rec['visibility']} and this would publish it {want}; "
                        + ("add --public, or change the file" if want == "private" else "change the file, or drop --public"))
    chosen(folder, public)
    files = files_of(folder)
    if public and Path("score.yaml") not in files:
        raise PushError("a public extractor needs its held-out scores: write score.yaml with "
                        "`minipeek measure --split heldout --score-report`")
    if public and model_scored(folder):
        raise PushError("score.yaml was measured against a model's labels (test.basis model_drafted): Mixpeek's public "
                        "catalogue takes a person's labels or a fact of the source; publish it to your own org instead")
    data = archive(folder, files)
    if len(data) > MAX_BYTES:
        raise PushError(f"the zip is {len(data) / 1e6:.0f} MB; Mixpeek takes up to {MAX_BYTES // 1024 ** 2} MB")
    return {"name": str(name), "version": str(version), "description": str(rec.get("description") or "")[:1000],
            "visibility": want, **({} if public else {"runs_on": where_it_runs(rec)}),
            "files": [p.as_posix() for p in files], "archive": data}


def model_scored(folder: str | Path) -> bool:
    """Whether the folder's score.yaml stands on a model's labels."""
    f = Path(folder) / "score.yaml"
    try:
        test = (yaml.safe_load(f.read_text()) or {}).get("test") or {} if f.is_file() else {}
    except yaml.YAMLError:
        return False
    return isinstance(test, dict) and (test.get("truth") == "model" or test.get("basis") == "model_drafted")


def chosen(folder: str | Path, public: bool = False) -> None:
    """A folder that carries a chooser's verdict (choice.json, from `minipeek choose`) is sent only when that verdict is a
    promotable held-out win. A tuning finalist is not a held-out win, and a win on a proxy key is not promotable. A win
    on a declared model-labelled key goes to the publisher's own org only."""
    f = Path(folder) / "choice.json"
    if not f.is_file():
        return
    try:
        c = json.loads(f.read_text())
    except ValueError:
        raise PushError("choice.json is not JSON; run `minipeek choose` again or remove it") from None
    c = c if isinstance(c, dict) else {}
    h = c.get("heldout") or {}
    low = h.get("interval_lower_end")
    if c.get("outcome") in ("win", "win_on_model_labels") and h.get("measure_wins") is not True and not (
            isinstance(low, (int, float)) and low > 0):
        raise PushError(f"choice.json says {c.get('outcome')} but measure's verdict is no win (the paired interval's "
                        f"lower end is {low}): run `minipeek choose` again to judge it under the current rule")
    if c.get("outcome") == "win_on_model_labels" and public:
        raise PushError("choice.json is a win on a model's labels: it may be published to your own org, never public")
    if not (c.get("outcome") in ("win", "win_on_model_labels") and c.get("promotable") is True and c.get("kept") is True and h.get("board")):
        raise PushError(f"choice.json says {c.get('outcome') or 'nothing'} (kept {c.get('kept')}, promotable "
                        f"{c.get('promotable')}): only a held-out win on a key that is not a proxy may be published. "
                        "A tuning finalist is not a held-out win")


RESTRICTED = ("code", "models", "weights", "price", "resources", "tools")  # what keeps a private one off shared Cloud
PUBLIC_STEPS = ("checking", "landing", "building", "published")


def where_it_runs(rec: dict) -> str:
    has = [k for k in RESTRICTED if rec.get(k)]
    if not has:
        return "Mixpeek's shared cloud and minipeek"
    return (f"minipeek. Mixpeek's shared cloud stores it and refuses a manifest that names it, because it is private and "
            f"brings {', '.join(has)}")


def wait(api: str, key: str, submission_id: str, timeout: float, say=print, every: float = 10) -> dict:
    """Follow a public submission until it is published, refused or `timeout` seconds have passed."""
    end, last = time.monotonic() + timeout, None
    while True:
        sub = _req(api, key, None, "GET", f"/v1/extractors/submissions/{submission_id}").get("submission") or {}
        status = sub.get("status")
        if status != last:
            n = f"{PUBLIC_STEPS.index(status) + 1}/{len(PUBLIC_STEPS)} " if status in PUBLIC_STEPS else ""
            say(f"{n}{status}")
            last = status
        if status in ("published", "rejected") or time.monotonic() >= end:
            return sub
        time.sleep(min(every, max(0.0, end - time.monotonic())))


def _put(url: str, data: bytes) -> None:
    """The signed address takes the zip and no key: sending ours would hand it to the storage host."""
    req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Type": "application/zip"})
    try:
        urllib.request.urlopen(req, timeout=600).close()
    except urllib.error.HTTPError as e:
        raise PushError(f"the upload was refused: {e.code} {e.read().decode('utf-8', 'replace')[:500]}") from None
    except urllib.error.URLError as e:  # the signed address is a credential, so it is not repeated
        raise PushError(f"the upload did not go through: {e.reason}") from None


def publish(folder: str | Path, api: str, key: str, public: bool = False) -> dict:
    p = plan(folder, public)
    data = p.pop("archive")
    up = _req(api, key, None, "POST", "/v1/extractors/submissions/uploads",
              {"name": p["name"], "version": p["version"], "description": p["description"], "visibility": p["visibility"],
               "file_name": "archive.zip", "file_size_bytes": len(data)})
    if up.get("visibility") != p["visibility"]:
        raise PushError(f"nothing was sent: {api} did not confirm that this extractor would be {p['visibility']}. It does "
                        f"not take extractors from minipeek yet (submission {up.get('submission_id')} was left empty)")
    _put(up["presigned_url"], data)
    done = _req(api, key, None, "POST", f"/v1/extractors/submissions/uploads/{up['submission_id']}/confirm",
                {"file_size_bytes": len(data), "etag": hashlib.md5(data).hexdigest()})
    refused = done.get("status") == "rejected"
    return {**p, "submission_id": up["submission_id"], "status": done.get("status"), "message": done.get("message"),
            "refused": refused, "problems": done.get("problems") or done.get("security_violations") or []}
