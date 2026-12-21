"""Any dataset into an answer key, with its licence carried along.

    minipeek dataset FILE_OR_HUB_ID --key K --dataset NAME --truth person --licence cc-by-4.0 \
        --id meeting --text transcript --spans segments --media audio_path [--heldout-share 0.33]

Rows come from a .jsonl, .json or .csv file, a folder of them, or a Hugging Face dataset id (with the `datasets`
package; ``--split`` picks its split). A field map names where each part of an object is: ``--id`` (required),
``--text``, ``--spans`` (a list of {start, end, label}), ``--length``, ``--media`` (the file a function reads, kept
in the key's sidecar, never in the key) and ``--value NAME=FIELD`` for extracted values.

The licence decides what the key may be used for, from data (contract/licences.json):

- a licence that allows commercial use without paying: the key may score a published extractor;
- a missing, unknown, non-commercial or research-only licence: refused, unless ``--explore-only``. Such a key says
  ``use: explore`` and `measure --score-report` refuses it, so its trials can never feed a publication.

A Hugging Face id reads its licence from the dataset card. ``--licence`` overrides it and is recorded as given by
the person who ran the import.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

_LICENCES = Path(__file__).parent / "contract" / "licences.json"


class DatasetError(ValueError):
    pass


def licence_use(licence: str | None) -> str:
    """'publish' when the licence allows commercial use without paying; 'explore' when not, or when unknown."""
    table = json.loads(_LICENCES.read_text())
    name = (licence or "").strip().lower()
    if name in table["commercial"]:
        return "publish"
    return "explore"


def _rows_from_file(p: Path) -> Iterable[dict]:
    if p.suffix == ".jsonl":
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)
    elif p.suffix == ".json":
        data = json.loads(p.read_text())
        yield from data if isinstance(data, list) else data.get("rows") or data.get("data") or []
    elif p.suffix == ".csv":
        with p.open(newline="") as f:
            yield from csv.DictReader(f)
    else:
        raise DatasetError(f"{p}: rows are read from .jsonl, .json or .csv")


def rows(source: str, split: str = "test") -> tuple[list[dict], str | None, str]:
    """(rows, the licence the source states, where they came from)."""
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix in (".jsonl", ".json", ".csv"))
        if not files:
            raise DatasetError(f"{source}: no .jsonl, .json or .csv rows in it")
        return [r for f in files for r in _rows_from_file(f)], None, str(p)
    if p.exists():
        return list(_rows_from_file(p)), None, str(p)
    try:
        from datasets import load_dataset
        from huggingface_hub import dataset_info
    except ImportError as e:
        raise DatasetError(f"{source} is no file here; a hub dataset needs `pip install minipeek[datasets]` ({e.name})")
    card = getattr(dataset_info(source), "card_data", None)
    stated = getattr(card, "license", None) if card else None
    stated = stated[0] if isinstance(stated, list) and stated else stated
    return [dict(r) for r in load_dataset(source, split=split)], stated, f"hf:{source}@{split}"


def _get(row: dict, field: str | None) -> Any:
    if not field:
        return None
    cur: Any = row
    for part in field.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def key(source: str, *, dataset: str, truth: str, id_field: str, licence: str | None = None, explore_only: bool = False,
        split: str = "test", text: str | None = None, spans: str | None = None, length: str | None = None,
        media: str | None = None, values: dict[str, str] | None = None, heldout_share: float = 1 / 3,
        version: int = 1) -> tuple[dict, dict]:
    """(answer key, sidecar) from a dataset. The sidecar holds each object's media path and the dataset's provenance."""
    if truth not in ("person", "source", "model"):
        raise DatasetError("truth is person, source or model: who made the dataset's answers")
    got, stated, origin = rows(source, split)
    lic = licence or stated
    use = licence_use(lic)
    if use == "explore" and not explore_only:
        raise DatasetError(f"licence {lic or 'not stated'} does not allow commercial use without paying; import it with "
                           "--explore-only to try methods on it, and it can never score a publication")
    objects, media_of = {}, {}
    for r in got:
        oid = _get(r, id_field)
        if oid in (None, ""):
            raise DatasetError(f"a row has no {id_field}")
        oid = str(oid).replace("/", "_")
        if oid in objects:
            raise DatasetError(f"two rows have {id_field} {oid}")
        o: dict[str, Any] = {}
        if text and _get(r, text) is not None:
            o["text"] = str(_get(r, text))
        if spans and _get(r, spans) is not None:
            raw = _get(r, spans)
            raw = json.loads(raw) if isinstance(raw, str) else raw
            o["spans"] = [{k: s[k] for k in ("start", "end", "label") if k in s} for s in raw]
        if length and _get(r, length) is not None:
            o["length"] = float(_get(r, length))
        if values:
            o["values"] = {n: _get(r, f) for n, f in values.items() if _get(r, f) is not None}
        if not o:
            raise DatasetError(f"row {oid}: none of the mapped fields is on it")
        objects[oid] = o
        if media and _get(r, media):
            media_of[oid] = str(_get(r, media))
    # a stable third held out by hash, so the split never depends on the order rows arrive in
    held = sorted(i for i in objects if int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < heldout_share)
    out = {"dataset": dataset, "version": version, "truth": truth, "use": use, "licence": lic or "not stated",
           "objects": objects}
    if held:
        out["heldout_ids"] = held
    side = {"source": origin, "licence": lic, "licence_given_by": "the importer" if licence else "the source",
            "use": use, "media": media_of}
    return out, side


def write(path: str | Path, key_: dict, side: dict) -> dict:
    """Write an answer key and its sidecar (<key>.sources.json). A key is never rewritten."""
    import yaml

    p = Path(path)
    if p.exists():
        raise DatasetError(f"{p} exists: a key is never rewritten, give the new one a new version")
    p.write_text(yaml.safe_dump(key_, sort_keys=False, allow_unicode=True))
    Path(str(p) + ".sources.json").write_text(json.dumps(side, indent=1))
    return {"key": str(p), "objects": len(key_["objects"]), "heldout": len(key_.get("heldout_ids") or []),
            "use": key_["use"], "licence": key_["licence"]}
