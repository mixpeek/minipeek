"""`minipeek rubric`: the one path to a state-of-the-art extractor, stage by stage, with the evidence for each.

    minipeek rubric CASE.yaml            each stage: pass or fail, what was found, and the command that fixes it
    minipeek rubric CASE.yaml --json     the same as data; exit status 0 only when every stage passes
    minipeek rubric FOLDER --init NAME   a case to fill in: case.yaml, the criteria and the research list

A case names the files each stage leaves behind. Nothing is run or sent: the rubric reads what the other commands
wrote and says what is still missing.

    name: section_roles
    criteria: CRITERIA.md        # written before any run: the measure and its tolerance, the hard cases, the rivals
    research: research.json      # {considered: [{what, kind: paper|model|dataset|method, link, decision: in|out, why}]}
    key: sections.key.yaml       # the answer key (`minipeek dataset`, `minipeek annotate`, `minipeek facts`)
    record: record/section_roles/v1    # the extractor as it will be published
    choice: choice.json          # what `minipeek judge` or `minipeek choose` decided
    hosted: out/rivals.yaml      # what `minipeek hosted run` wrote: each vendor measured, or absent with a reason
                                 # (a list when there were several runs)
    incumbent: packaged-v1       # the baseline in the choice that is what runs today, or {none: "why nothing can run"}
    specialist: crf-paper        # the baseline that is the best published specialist, or {none: "why there is none"}
    ships: plain-call            # optional: the route of the choice that the record implements. When no candidate
                                 # beat the baseline, the decision passes only if the blind read's tie rule picked it
    excluded: {vendor: "why"}    # optional: a hosted vendor left out on purpose (a policy, a contract), with the reason
    min_groups: 20               # optional: independent source groups the key needs before a win is a claim
    published: https://...       # optional: where the record went

The stages, in order:

    criteria   fixed before results: its hash is kept beside the case on the first check and must not change after
    research   papers, models and datasets were looked at, each taken in or left out with a reason
    key        loads, says what its truth is, has a blind test, and has enough independent groups
    build      the record exists
    tune       candidates were scored on the tuning split and one is the finalist
    rivals     the choice compared against the incumbent, the best published specialist and every hosted vendor;
               a vendor is measured in full, or absent for a reason a key or credit would not fix; the vendor table is
               not stale
    decision   the finalist beat every rival on the blind test by the declared margin, and the win can be published;
               or no candidate beat the baseline and the record is the route the tie rule picked (`ships:`)
    publish    the record passes the target registry's checks

A stage that fails names its next command. A later stage is still checked, so one read shows everything missing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import yaml

from . import defaults, hosted, measure

CASE = {"name", "criteria", "research", "key", "record", "choice", "hosted", "incumbent", "specialist", "min_groups",
        "published", "excluded", "ships"}
STAGES = ("criteria", "research", "key", "build", "tune", "rivals", "decision", "publish")


class RubricError(ValueError):
    pass


def _ok(found: str) -> dict:
    return {"status": "pass", "found": found}


def _no(found: str, nxt: str) -> dict:
    return {"status": "fail", "found": found, "next": nxt}


def load(path: str | Path) -> dict:
    p = Path(path)
    case = yaml.safe_load(p.read_text()) or {}
    if not isinstance(case, dict) or (extra := set(case) - CASE):
        raise RubricError(f"{p}: unknown field(s) {sorted(extra) if isinstance(case, dict) else case!r}; a case has {sorted(CASE)}")
    if not case.get("name"):
        raise RubricError(f"{p}: name is missing")
    at = lambda x: (p.parent / x) if not Path(x).is_absolute() else Path(x)  # noqa: E731
    for k in ("criteria", "research", "key", "record", "choice"):
        case[k] = at(case[k]) if case.get(k) else None
    h = case.get("hosted") or []
    case["hosted"] = [at(x) for x in (h if isinstance(h, list) else [h])]  # one rivals file, or one per hosted run
    case["path"] = p
    return case


def _criteria(c: dict, refix: bool) -> dict:
    f = c["criteria"]
    if not f or not f.is_file() or not f.read_text().strip():
        return _no("no criteria file", "write the measure, its tolerance, the hard cases and the rivals before any run, and name it as criteria")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    lock = c["path"].with_suffix(".lock.json")
    kept = json.loads(lock.read_text()) if lock.exists() else {}
    if refix or not kept.get("criteria_sha256"):
        kept = {"criteria_sha256": sha, "fixed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **({"replaces": kept["criteria_sha256"]} if kept.get("criteria_sha256") not in (None, sha) else {})}
        lock.write_text(json.dumps(kept, indent=1))
    if kept["criteria_sha256"] != sha:
        return _no(f"the criteria changed after they were fixed on {kept['fixed_at']}",
                   f"add a dated note to the criteria saying what changed and why, then: minipeek rubric {c['path']} --refix")
    return _ok(f"fixed {kept['fixed_at']}, sha256 {sha[:12]}" + (", replacing an earlier version" if kept.get("replaces") else ""))


def _research(c: dict) -> dict:
    nxt = "minipeek research papers|models|datasets QUERY --json, then write what you took in and left out, each with why"
    f = c["research"]
    if not f or not f.is_file():
        return _no("no research file", nxt)
    rows = (json.loads(f.read_text()) or {}).get("considered") or []
    bad = [r.get("what") or "?" for r in rows if r.get("decision") not in ("in", "out") or not r.get("why")]
    took = [r for r in rows if r.get("decision") == "in"]
    if not rows or bad or not took:
        return _no(f"{len(rows)} considered, {len(took)} taken in" + (f"; without a decision and a reason: {', '.join(bad[:3])}" if bad else ""), nxt)
    kinds = sorted({str(r.get("kind")) for r in rows})
    return _ok(f"{len(rows)} considered ({', '.join(kinds)}), {len(took)} taken in")


def _key(c: dict) -> tuple[dict, dict | None]:
    if not c["key"] or not c["key"].is_file():
        return _no("no answer key", "minipeek dataset, minipeek annotate or minipeek facts makes one"), None
    try:
        key = measure.load_key(c["key"])
    except Exception as e:
        return _no(f"the key does not load: {e}"[:300], "fix the key"), None
    groups = {measure.group_of(key, i) for i in key["objects"]}
    need = int(c.get("min_groups") or defaults.get("rubric.min_groups"))
    held = measure.heldout_set(key)
    found = (f"{len(key['objects'])} objects in {len(groups)} independent groups, {len(held)} held out; "
             f"truth: {measure.basis_words(key)}")
    short = []
    if measure.no_blind_test(key):
        short.append(("it declares no blind test", "give the key a held-out split of whole groups; a win needs a blind test"))
    if len(groups) < need:
        short.append((f"a claim needs {need} groups", "add objects from more sources (or lower min_groups in the case and say why in the criteria)"))
    if short:
        return _no(found + "; " + "; ".join(x for x, _ in short), "; ".join(y for _, y in short)), key
    return _ok(found), key


def _build(c: dict) -> dict:
    r = c["record"]
    if not r or not (r / "plugin.yaml").is_file():
        return _no("no record folder with a plugin.yaml", "write the extractor as a record: minipeek author, or by hand")
    from . import choose

    return _ok(f"{r.name} of {r.parent.name}, code {choose.code_hash(record=r)[:12]}")


def _choice(c: dict) -> dict | None:
    return json.loads(c["choice"].read_text()) if c["choice"] and c["choice"].is_file() else None


def _tune(ch: dict | None) -> dict:
    if not ch or not ch.get("tuning") or not ch.get("finalist"):
        return _no("no choice file with tuning scores", "minipeek judge SPEC.yaml --no-heldout (any method made the predictions), or minipeek choose")
    t = ch["tuning"]
    return _ok(f"{len(t)} candidate(s) on the tuning split; finalist {ch['finalist']} at {t[ch['finalist']]['score']} {ch.get('metric') or ''}".rstrip())


def _rivals(c: dict, ch: dict | None) -> dict:
    if not ch:
        return _no("no choice file", "minipeek judge SPEC.yaml with the rivals as baselines")
    have, missing = set(ch.get("baselines") or []), []
    inc = c.get("incumbent")
    if isinstance(inc, dict) and inc.get("none"):  # nothing runs today on this input, or what does cannot be run on it
        inc_words = f"no incumbent: {inc['none']}"
    elif not inc:
        inc_words = ""
        missing.append("the case names no incumbent (what runs today, or {none: why})")
    elif inc not in have:
        inc_words = ""
        missing.append(f"incumbent {inc} is not a baseline of the choice")
    else:
        inc_words = f"incumbent {inc}"
    sp = c.get("specialist")
    if isinstance(sp, dict) and sp.get("none"):
        spec_words = f"no published specialist: {sp['none']}"
    elif sp and sp in have:
        spec_words = f"specialist {sp}"
    else:
        spec_words = ""
        missing.append("the best published specialist is not a baseline (name it as specialist, or {none: why})")
    t = hosted.table()
    runs = [yaml.safe_load(f.read_text()) or {} for f in c["hosted"] if f.is_file()]
    rv = runs[0] if runs else {}
    absent, fixable, part = {}, set(), {}
    for run in runs:  # a vendor counts as away only when no run measured it; a later run's reason replaces an earlier one's
        for a in run.get("absent") or []:
            absent[a["vendor"]] = a["reason"]
            (fixable.add if a.get("fixable") or a["reason"].startswith("no key") else fixable.discard)(a["vendor"])
        part.update({b["name"]: b["incomplete"] for b in run.get("baselines") or [] if b.get("incomplete")})
    whole = {b["name"] for run in runs for b in run.get("baselines") or [] if not b.get("incomplete")}
    # a vendor whose model a candidate runs was measured as that candidate, not as a rival
    runs_it = {m for who in (ch.get("made_by") or {}).values() if who.get("role") != "baseline" for m in who.get("models") or []}
    its_model = {b["name"]: set(b.get("models") or []) for run in runs for b in run.get("baselines") or []}
    # every model a strategy of the choice runs, by whatever route it was reached (a hosted run, a signed-in command)
    ran = runs_it | {m for row in ch.get("strategies") or [] for m in row.get("depends_on") or []}

    def table_ids(v: str) -> set:
        e = (t.get("vendors") or {})[v]
        agg = e.get("aggregated") or ""
        return {x for x in (e.get("model"), agg, agg.split("/")[-1]) if x}

    named = lambda v: (any(n == f"hosted-{v}" or n.endswith(f"-hosted-{v}") for n in have)  # noqa: E731
                       or bool(its_model.get(f"hosted-{v}", set()) & runs_it) or bool(table_ids(v) & ran))
    measured, away = [], []
    for v in t.get("vendors") or {}:
        if f"hosted-{v}" in part and f"hosted-{v}" not in whole:
            missing.append(f"hosted vendor {v} answered only in part: {part[f'hosted-{v}'][:80]}")
        elif named(v):
            measured.append(v)
        elif (c.get("excluded") or {}).get(v):  # left out on purpose, with the reason written in the case
            away.append(f"{v} (excluded: {str(c['excluded'][v])[:60]})")
        elif v in absent and v not in fixable:
            away.append(f"{v} ({absent[v][:60]})")
        else:
            missing.append(f"hosted vendor {v} was not measured" + (f": {absent[v]}" if v in absent else ""))
    age = (time.time() - time.mktime(time.strptime(rv.get("table_as_of") or t["as_of"], "%Y-%m-%d"))) / 86400
    limit = int(defaults.get("rubric.rechallenge_days"))
    if age > limit:
        missing.append(f"the vendor table is {int(age)} days old (limit {limit}): minipeek hosted list --live, then run the new models")
    if missing:
        return _no("; ".join(missing), "minipeek hosted run SPEC.yaml --go, add its rivals.yaml baselines and the others to the judge spec, and judge again")
    return _ok(f"{inc_words}; {spec_words}; {len(measured)} hosted vendors measured" +
               (f", absent with a reason: {', '.join(away)}" if away else ""))


def _decision(ch: dict | None, ships: str | None = None) -> dict:
    nxt = "minipeek judge SPEC.yaml (reads the held-out predictions once)"
    if not ch:
        return _no("no choice file", nxt)
    h = ch.get("heldout")
    if not h:
        return _no(f"{ch.get('outcome')}: the blind test was not read; the finalist is a tuning result only", nxt)
    words = (f"{ch['outcome']}: {ch['finalist']} {h.get('finalist_score')} on the blind test against "
             f"{len(h.get('baseline_scores') or {})} rivals, best rival {max((x for x in (h.get('baseline_scores') or {}).values() if x is not None), default=None)}, "
             f"interval lower end {h.get('interval_lower_end')}, basis {ch.get('basis')}")
    sh = ch.get("ship") or {}
    if not ch.get("kept") and ships and sh.get("route") == ships:
        # no candidate beat the baseline, and the case's record is the route the tie rule picked on the blind read:
        # the method's rule 3 (ship the baseline, keep what the others lost). The decision is made, and it says so
        rows = {r["name"]: r for r in ch.get("strategies") or []}
        behind = sorted(((n, r["heldout"]) for n, r in rows.items() if r.get("heldout") is not None and n != ships
                         and n not in sh.get("tied_within_margin", [])), key=lambda x: -x[1])
        return _ok(f"no candidate beat the baseline, so the baseline ships: {ships} {sh.get('heldout')} on the blind test"
                   + (f", tied within the margin with {', '.join(sh['tied_within_margin'])}" if sh.get("tied_within_margin") else "")
                   + (f"; next behind: {behind[0][0]} {behind[0][1]}" if behind else "") + f"; basis {ch.get('basis')}")
    if not ch.get("kept"):
        sh = ch.get("ship")
        run = (f"; by the tie rule the route to run is {sh['route']} ({sh['heldout']})"
               + (f", tied with {', '.join(sh['tied_within_margin'])}" if sh["tied_within_margin"] else "")) if sh else ""
        return _no(words + run, "run that route; to claim more, improve the method and freeze a new key version to look again")
    if not ch.get("promotable"):
        return _no(words + f"; not publishable: {ch.get('not_promotable') or 'the basis is a proxy'}", "measure on a key whose truth the registry accepts")
    return _ok(words)


def _publish(c: dict) -> dict:
    if not c["record"] or not c["record"].is_dir():
        return _no("no record", "build the record first")
    from . import preflight

    rep = preflight.record_problems(c["record"])
    if rep["problems"]:
        return _no("; ".join(rep["problems"])[:400], f"minipeek preflight {c['record']}")
    return _ok((f"published at {c['published']}" if c.get("published") else "ready: minipeek publish " + str(c["record"])) +
               f" (checked by {rep['validators'][0]})")


def check(path: str | Path, refix: bool = False) -> dict:
    c = load(path)
    key_stage, _ = _key(c)
    ch = _choice(c)
    stages = {"criteria": _criteria(c, refix), "research": _research(c), "key": key_stage, "build": _build(c),
              "tune": _tune(ch), "rivals": _rivals(c, ch), "decision": _decision(ch, c.get("ships")), "publish": _publish(c)}
    failed = [s for s in STAGES if stages[s]["status"] != "pass"]
    return {"name": c["name"], "state_of_the_art": not failed, "stages": stages,
            "next": stages[failed[0]]["next"] if failed else None, "first_open_stage": failed[0] if failed else None}


def words(r: dict) -> str:
    lines = [f"{r['name']}: " + ("every stage passes" if r["state_of_the_art"] else f"open at {r['first_open_stage']}")]
    for n, s in enumerate(STAGES, 1):
        x = r["stages"][s]
        lines.append(f"  {n}. {s:<9} {x['status'].upper():<5} {x['found']}")
        if x["status"] != "pass":
            lines.append(f"     {'':<9} next: {x['next']}")
    return "\n".join(lines)


CRITERIA = """# {name}: criteria

Written before any result. A change after results needs a dated note here, then `minipeek rubric case.yaml --refix`.

- Task: what goes in and what comes out.
- Primary measure, its tolerance, and which direction is better.
- Margin: how much the winner must beat every rival by on the blind test.
- Independent groups: what one source group is, and how many a claim needs.
- Truth: who or what made the answers, and how they were checked.
- Rivals: what runs today, the best published specialist, and every hosted vendor.
- Hard cases: the slices where a method is likely to fail.
- Inputs: results on perfect upstream input are reported apart from results on real upstream output.
"""


def init(folder: str | Path, name: str) -> dict:
    """A case to fill in: case.yaml, the criteria and the research list. Nothing that exists is overwritten."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    files = {
        "case.yaml": yaml.safe_dump({"name": name, "criteria": "CRITERIA.md", "research": "research.json", "key": "key.yaml",
                                     "record": f"record/{name}/v1", "choice": "choice.json", "hosted": "out/hosted/rivals.yaml",
                                     "incumbent": "name-of-the-baseline-that-runs-today",
                                     "specialist": {"none": "say why, or replace this with the baseline's name"}}, sort_keys=False),
        "CRITERIA.md": CRITERIA.format(name=name),
        "research.json": json.dumps({"considered": [{"what": "", "kind": "paper", "link": "", "decision": "in", "why": ""}]}, indent=1),
    }
    wrote = []
    for f, text in files.items():
        if not (d / f).exists():
            (d / f).write_text(text)
            wrote.append(f)
    return {"folder": str(d), "wrote": wrote, "next": f"fill them in, then: minipeek rubric {d / 'case.yaml'}"}


def add_parser(sub) -> None:
    p = sub.add_parser("rubric", help="the path to a state-of-the-art extractor: each stage, pass or fail, with its evidence and the next command")
    p.add_argument("case")
    p.add_argument("--json", action="store_true")
    p.add_argument("--refix", action="store_true", help="fix the criteria again after a dated change to them")
    p.add_argument("--init", metavar="NAME", help="CASE is a folder: write a case.yaml, criteria and research list to fill in")


def main(a) -> int:
    if a.init:
        print(json.dumps(init(a.case, a.init), indent=1))
        return 0
    r = check(a.case, refix=a.refix)
    print(json.dumps(r, indent=1) if a.json else words(r))
    return 0 if r["state_of_the_art"] else 1
