#!/usr/bin/env python3
"""minipeek's API coverage against Mixpeek's whole API, computed, never hand-written.

    python3 scripts/api_coverage.py [--openapi PATH] [--write matrix/results.md]

Reads Mixpeek's server/openapi.json (default: $MIXPEEK_REPO/server/openapi.json, else ../mixpeek) and minipeek's
minipeek/contract/contract.json (scripts/refresh_contract.py writes it), matches routes with path parameters
normalized, and reports every Mixpeek operation tag with how many of its operations minipeek serves and its tier:
- core: what an app's whole backend needs, served by minipeek with Mixpeek's request and response models;
- models: models, extractors and agents, after the core;
- cloud: account, billing and hosted features, answered on minipeek by a refusal that names cloud.
A route minipeek serves that Mixpeek lacks is listed separately; there must be none (tests/test_no_invented_routes.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("get", "post", "put", "patch", "delete")
MODELS = {"Custom Models", "Models", "Extractors", "Extractor Publishing", "Feature Extractors", "Namespace Extractors",
          "Features", "Agent Sessions", "Public Extractor Marketplace"}
CLOUD = {"Analytics", "Apps", "Templates", "Organization Billing", "Marketplace", "Alerts", "Support", "Notifications",
         "Public Templates API", "Published Retrievers", "Organization Connections", "Public Retriever API",
         "Taxonomy Analytics", "Public Apps API", "Organization Users", "Organization API Keys", "Organization Audit",
         "Webhooks", "Retriever API Keys", "Organizations", "Organization Usage", "Data Subject Access Requests",
         "Scaffold Templates", "Onboarding", "Authentication", "Account", "Organization Infrastructure",
         "Organization Targets", "Pricing", "Public Notifications API", "Quickstart", "Signup", "Organization Secrets"}


def norm(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path.rstrip("/"))


def tier(tag: str) -> str:
    return "cloud" if tag in CLOUD else "models" if tag in MODELS else "core"


def coverage(openapi: dict, contract: dict) -> dict:
    ours = {(m.lower(), norm(p)) for m, p in contract["routes"]}
    groups: dict[str, dict] = defaultdict(lambda: {"cloud": 0, "minipeek": 0, "missing": []})
    theirs = set()
    for p, ops in openapi["paths"].items():
        for m, op in ops.items():
            if m not in METHODS:
                continue
            key = (m, norm(p))
            theirs.add(key)
            g = groups[(op.get("tags") or ["untagged"])[0]]
            g["cloud"] += 1
            if key in ours:
                g["minipeek"] += 1
            else:
                g["missing"].append(f"{m.upper()} {p}")
    extra = sorted(f"{m.upper()} {p}" for m, p in ours - theirs)
    rows = sorted(({"tag": t, "tier": tier(t), **g} for t, g in groups.items()),
                  key=lambda r: ({"core": 0, "models": 1, "cloud": 2}[r["tier"]], r["minipeek"] - r["cloud"], r["tag"]))
    total = {t: {"cloud": sum(r["cloud"] for r in rows if r["tier"] == t),
                 "minipeek": sum(r["minipeek"] for r in rows if r["tier"] == t)} for t in ("core", "models", "cloud")}
    return {"operations": len(theirs), "served": len(ours & theirs), "minipeek_routes": len(ours), "extra": extra,
            "by_tier": total, "groups": rows}


def markdown(c: dict, openapi_src: str) -> str:
    t = c["by_tier"]
    out = ["# API coverage: minipeek against Mixpeek's whole API", "",
           "Computed by `scripts/api_coverage.py` from Mixpeek's `server/openapi.json` and minipeek's "
           "`minipeek/contract/contract.json`; rerun it whenever either changes. The goal (Ethan, 12-10): an app's whole "
           "backend runs on minipeek and moves to Mixpeek Cloud by changing only the host and the API key, with any "
           "manifest and any models. Routes are counted, not behavior; same-behavior proof per route is the "
           "record-and-replay comparison (docs/PARITY.md).", "",
           f"minipeek serves **{c['served']} of Mixpeek's {c['operations']} operations**. Routes minipeek serves that "
           f"Mixpeek lacks: **{len(c['extra'])}**" + (f" ({', '.join(c['extra'])})" if c["extra"] else "") + ".", "",
           "| tier | served / Mixpeek | what it is |", "|---|---|---|",
           f"| core | {t['core']['minipeek']} / {t['core']['cloud']} | what an app's whole backend needs; minipeek builds all of it |",
           f"| models | {t['models']['minipeek']} / {t['models']['cloud']} | models, extractors and agents, after the core |",
           f"| cloud | {t['cloud']['minipeek']} / {t['cloud']['cloud']} | account, billing and hosted features: cloud only, refused by name |",
           "", "## By group", "", "| group | tier | served / Mixpeek |", "|---|---|---|"]
    for r in c["groups"]:
        out.append(f"| {r['tag']} | {r['tier']} | {r['minipeek']} / {r['cloud']} |")
    out += ["", "## Core routes not served yet", ""]
    for r in c["groups"]:
        if r["tier"] == "core" and r["missing"]:
            out.append(f"- **{r['tag']}**: " + ", ".join(f"`{x}`" for x in sorted(r["missing"])))
    out += ["", f"Source: {openapi_src}.", ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    repo = os.environ.get("MIXPEEK_REPO") or str(ROOT.parent / "mixpeek")
    ap.add_argument("--openapi", default=str(Path(repo) / "server" / "openapi.json"))
    ap.add_argument("--write")
    a = ap.parse_args()
    openapi = json.load(open(a.openapi))
    c = coverage(openapi, json.load(open(ROOT / "minipeek" / "contract" / "contract.json")))
    if a.write:
        Path(a.write).write_text(markdown(c, f"Mixpeek openapi.json, {c['operations']} operations"))
    print(json.dumps({k: v for k, v in c.items() if k != "groups"}))
    return 1 if c["extra"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
