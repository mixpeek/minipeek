"""Check a record against the registry it is going to, before anything is sent.

    minipeek preflight registry/my_extractor/v1 --public     the record and its score.yaml, as the target will judge them
    minipeek preflight --key key.yaml --public                at the start of an experiment: may a score on this key list?

Mixpeek's registry judges a public record with its own validator (server/shared/plugins/bar.py `problems(report,
code_hash)`) and loads every record with its record loader (records.load_record and records.code_hash). Those live in
Mixpeek's repository. When a checkout is reachable (MINIPEEK_MIXPEEK_REPO, or --mixpeek-repo), preflight runs that
validator itself, and the loader and code hash too when Mixpeek's server environment imports. Otherwise it checks the
rules below, copied from the validator at the commit TARGET names; tests/test_preflight.py fails when the copy and a
reachable checkout disagree. Every report says which one ran.

Preflight never changes a record or its provenance: a basis the target does not accept is reported, not renamed. A
score on a model's labels (basis model_labels) or on made-up data (synthetic_data) stays what it is; until the target
lists the basis, it can be published privately and measured again on a key the target accepts.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import yaml

#: The target validator's rules that decide whether a score's truth can list, copied from Mixpeek's
#: server/shared/plugins/bar.py at the commit named. Data only; the validator's code stays in Mixpeek.
TARGET = {
    "validator": "Mixpeek server/shared/plugins/bar.py",
    "commit": "35d684c5f49",
    "bases": ("exact_against_source", "built_test", "model_drafted", "public_human_set", "human_labels"),
    "basis_of_truth": {"source": "exact_against_source", "person": "human_labels"},
    "truths": ("person", "source"),
    "refused_bases": ("model_drafted",),
    "min_sources": 20,
    "kinds": ("ours", "published", "baseline"),
}

#: The basis minipeek's measure writes for each kind of key.
MINIPEEK_BASIS = {"model": "model_labels", "synthetic": "synthetic_data", "built_test": "built_test"}


class PreflightError(Exception):
    pass


def _repo(given: str | Path | None) -> Path | None:
    for c in (given, os.environ.get("MINIPEEK_MIXPEEK_REPO")):
        if c and (Path(c).expanduser() / "server" / "shared" / "plugins" / "bar.py").is_file():
            return Path(c).expanduser()
    return None


def target_bar(repo: Path | None):
    """Mixpeek's validator module, loaded from the checkout's file (it imports only the standard library)."""
    if repo is None:
        return None
    path = repo / "server" / "shared" / "plugins" / "bar.py"
    spec = importlib.util.spec_from_file_location("_mixpeek_target_bar", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def target_records(repo: Path | None):
    """Mixpeek's record loader, when its server environment imports here (it needs Mixpeek's packages)."""
    if repo is None:
        return None
    server = str(repo / "server")
    added = server not in sys.path
    if added:
        sys.path.insert(0, server)
    try:
        from shared.plugins import records  # type: ignore

        return records
    except Exception:  # noqa: BLE001 - any import failure means the loader is not available here
        if added:
            sys.path.remove(server)
        return None


def rules(repo: Path | None) -> dict:
    """The target's basis rules: read from the reachable validator, else the copy in TARGET."""
    bar = target_bar(repo)
    if bar is None:
        return {**TARGET, "from": f"minipeek's copy of {TARGET['validator']} at {TARGET['commit']}"}
    return {**TARGET, "bases": tuple(bar.BASES), "basis_of_truth": dict(bar.BASIS_OF_TRUTH),
            "min_sources": bar.MIN_SOURCES, "kinds": tuple(bar.KINDS),
            "from": f"{TARGET['validator']} in {repo}"}


def _basis_of(test: dict) -> str | None:
    return test.get("basis") or {"source": "exact_against_source", "person": "human_labels"}.get(test.get("truth"))


def truth_problems(truth: str, basis: str | None, r: dict, public: bool) -> list[str]:
    """Whether the target lists a score with this truth and basis. Only public listing is judged on it."""
    if not public:
        return []
    out = []
    if basis is not None and basis not in r["bases"]:
        out.append(f"basis {basis!r} is not one the target accepts ({', '.join(r['bases'])}; {r['from']}): a score "
                   "on it cannot list publicly there. Keep the basis as measured; publish privately, or measure again "
                   "on a person's labels or a fact from the source")
    elif basis in r["refused_bases"]:
        out.append(f"basis {basis} is refused for public listing by the target ({r['from']})")
    if truth not in r["truths"]:
        out.append(f"test.truth {truth!r}: the target lists only {' or '.join(r['truths'])} ({r['from']})")
    return out


def key_problems(key_path: str | Path, public: bool = True, repo: str | Path | None = None) -> dict:
    """At the start of an experiment: whether a score measured on this key could list on the target."""
    from . import measure

    key = measure.load_key(key_path)
    r = rules(_repo(repo))
    use = key.get("use", "publish")
    basis = (MINIPEEK_BASIS.get("synthetic") if use == "synthetic" else MINIPEEK_BASIS.get("built_test")
             if use == "built_test" else MINIPEEK_BASIS["model"] if key["truth"] == "model"
             else r["basis_of_truth"].get(key["truth"]))
    found = truth_problems(key["truth"], basis, r, public)
    if use in ("explore", "proxy", "fixture"):
        found.append(f"use: {use}: measure never writes a score report on this key")
    if key.get("development_of"):
        found.append("a development key (minipeek key dev): the official key is the one a score stands on")
    if measure.no_blind_test(key):
        found.append("test: null: the key has no blind test, so no score on it can list; development folds only")
        return {"key": str(key_path), "basis": basis, "validator": r["from"], "problems": found}
    groups = {measure.group_of(key, i) for i in measure.split_ids(key, "heldout")}
    if public and len(groups) < r["min_sources"]:
        found.append(f"{len(groups)} held-out source groups; the target needs at least {r['min_sources']}")
    return {"key": str(key_path), "basis": basis, "validator": r["from"], "problems": found}


def record_problems(folder: str | Path, public: bool = False, repo: str | Path | None = None) -> dict:
    """A record and its score.yaml, as the target will judge them: its loader and code hash (when Mixpeek's server
    environment imports), its validator on score.yaml (when a checkout is reachable, else the copied rules), and
    minipeek's own public rules."""
    from . import publish

    folder = Path(folder)
    rp = _repo(repo)
    r = rules(rp)
    found, ran = [], [r["from"]]
    target_hash = None
    rec = target_records(rp)
    if rec is not None:
        ran.append("Mixpeek's record loader")
        try:
            spec = rec.load_record(folder.resolve())
            target_hash = rec.code_hash(spec)
        except Exception as e:  # noqa: BLE001 - the loader's refusal is the finding
            found.append(f"the target's record loader refuses it: {e}")
    elif not (folder / "plugin.yaml").is_file():
        found.append("no plugin.yaml: the target loads a record from it")
    score_path = folder / "score.yaml"
    if public:
        try:
            rep = yaml.safe_load(score_path.read_text()) or {}
        except (OSError, yaml.YAMLError) as e:
            return {"record": str(folder), "validators": ran, "problems": [*found, f"score.yaml cannot be read: {e}"]}
        rep = rep if isinstance(rep, dict) else {}
        test = rep.get("test") if isinstance(rep.get("test"), dict) else {}
        found += truth_problems(test.get("truth"), _basis_of(test), r, True)
        if target_hash is not None and rep.get("code_hash") != target_hash:
            found.append(f"score.yaml's code_hash ({rep.get('code_hash')}) is not this record's ({target_hash}): the "
                         "scores are of another version of the code; measure this record again")
        bar = target_bar(rp)
        if bar is not None:
            found += [f"target validator: {p}" for p in bar.problems(rep, target_hash or rep.get("code_hash") or "")
                      if not (target_hash is None and p.startswith("the scores are of another version"))]
        else:
            found += _copied_checks(rep, r)
        try:
            publish.public_score(folder)
        except publish.PushError as e:
            found.append(f"minipeek: {e}")
    if target_hash is None:
        ran.append("code hash not checked: the target's record loader needs Mixpeek's server environment "
                   "(MINIPEEK_MIXPEEK_REPO, run with its Python)")
    return {"record": str(folder), "validators": ran, "problems": list(dict.fromkeys(found))}


def _copied_checks(rep: dict, r: dict) -> list[str]:
    """The target's structural checks that decide most refusals, for when its validator is not reachable."""
    out = []
    commit = str(rep.get("commit") or "")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        out.append("commit is not a full commit id")
    if not rep.get("code_hash"):
        out.append("score.yaml has no code_hash")
    test = rep.get("test") if isinstance(rep.get("test"), dict) else {}
    for k in ("name", "version", "measure", "frozen_at", "first_trial_at"):
        if not test.get(k):
            out.append(f"test.{k} is missing")
    cands = rep.get("candidates") if isinstance(rep.get("candidates"), dict) else {}
    for n, e in cands.items():
        if not isinstance(e, dict) or e.get("kind") not in r["kinds"]:
            out.append(f"{n}: kind must be one of {', '.join(r['kinds'])}")
    items = ((cands.get(rep.get("winner")) or {}).get("items")) if isinstance(rep.get("winner"), str) else None
    if isinstance(items, dict):
        sources = {str(k).split("/", 1)[0] for k in items}
        if len(sources) < r["min_sources"]:
            out.append(f"{len(sources)} held-out sources; at least {r['min_sources']} are needed")
        if test.get("truth") == "source" and (wrong := sum(1 for v in items.values() if v < 1)):
            out.append(f"{wrong} of {len(items)} held-out items are wrong, and the truth is a fact")
    if not rep.get("not_tried"):
        out.append("not_tried names no method that was left out")
    return out


def add_parser(sub) -> None:
    p = sub.add_parser("preflight", help="check a record (or, at the start, a key) against the registry's own "
                                         "validator before anything is sent")
    p.add_argument("folder", nargs="?", help="the record folder (plugin.yaml, score.yaml)")
    p.add_argument("--key", help="an answer key: may a score measured on it list on the target?")
    p.add_argument("--public", action="store_true", help="judge public listing (private records are only loaded)")
    p.add_argument("--mixpeek-repo", help="a Mixpeek checkout whose validator to run (default $MINIPEEK_MIXPEEK_REPO)")


def main(a) -> int:
    import json

    if bool(a.folder) == bool(a.key):
        print("minipeek preflight: give a record folder or --key", file=sys.stderr)
        return 2
    out = (key_problems(a.key, a.public, a.mixpeek_repo) if a.key
           else record_problems(a.folder, a.public, a.mixpeek_repo))
    print(json.dumps(out, indent=1))
    return 1 if out["problems"] else 0
