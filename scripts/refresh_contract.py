#!/usr/bin/env python3
"""Write minipeek/contract/contract.json (the /v1 routes minipeek serves and the manifests it ships) and
minipeek/contract/requests.jsonl (every distinct /v1 request body the HTTP test sends), which Mixpeek's CI checks
against its own OpenAPI spec, manifest model and request models.

    python3 scripts/refresh_contract.py

stage_catalog.json, beside it, is generated on the Mixpeek side (minipeek_compat.py --emit) and copied here when
minipeek implements a stage change.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minipeek.server import create_app  # noqa: E402
from minipeek.store import Store  # noqa: E402
import tempfile  # noqa: E402

app = create_app(Store(tempfile.mkdtemp()))
routes = sorted({(m, r.path) for r in app.routes if getattr(r, "path", "").startswith("/v1/") for m in (getattr(r, "methods", None) or []) if m not in ("HEAD", "OPTIONS")})
manifests = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "examples").glob("*.manifest.yaml"))
out = {"routes": [list(r) for r in routes], "manifests": manifests,
       "note": "Checked by Mixpeek CI: every route must exist in Mixpeek's OpenAPI spec and every manifest must validate as a MixpeekManifest."}
(ROOT / "minipeek" / "contract" / "contract.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"{len(routes)} routes, {len(manifests)} manifests")

# the request bodies: the HTTP API test, recorded; Mixpeek's CI validates each with its own request model
import os  # noqa: E402
import subprocess  # noqa: E402

rec = Path(tempfile.mkdtemp()) / "requests.jsonl"
subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_e2e.py::test_http_api_matches_mixpeek_paths"],
               cwd=ROOT, env={**os.environ, "MINIPEEK_RECORD_REQUESTS": str(rec)}, check=True)
# generated ids (obj_96eefdadaf) differ run to run: a fixed stand-in of the same shape keeps the file stable
import re  # noqa: E402

ids = re.compile(r"\b(obj|ns|col|ret|btch|doc|tax|clu|exec|evt|task|job)_[0-9a-f]{8,}\b")
rows = sorted({ids.sub(lambda m: m.group(1) + "_id", line) for line in rec.read_text().splitlines() if line.strip()})
(ROOT / "minipeek" / "contract" / "requests.jsonl").write_text("\n".join(rows) + "\n")
print(f"{len(rows)} request bodies")

# the response models: for each route minipeek serves, the schema Mixpeek's openapi.json declares for its success
# answer, with every component it references. minipeek/fill.py fills an answer's missing properties from it, so an
# answer carries the same keys Cloud's does (scripts/replay.py found most differences there, 12-10).
# Read the spec as committed on the Mixpeek repo's origin/main, never a checkout's working tree: a shared checkout
# can sit weeks behind, and a contract refreshed from it reported fields main declares as undeclared (12-11).
# MIXPEEK_SPEC names a file instead (CI, or a pinned copy).
repo = Path(os.environ.get("MIXPEEK_REPO") or ROOT.parent / "mixpeek")
spec_path = Path(os.environ["MIXPEEK_SPEC"]) if os.environ.get("MIXPEEK_SPEC") else repo / "server" / "openapi.json"
spec_text = None
if not os.environ.get("MIXPEEK_SPEC") and (repo / ".git").exists():
    import subprocess

    got = subprocess.run(["git", "-C", str(repo), "show", "origin/main:server/openapi.json"], capture_output=True, text=True)
    spec_text = got.stdout if got.returncode == 0 else None
    if spec_text:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "origin/main"], capture_output=True, text=True)
        print(f"spec: origin/main {sha.stdout.strip()} server/openapi.json")
if spec_text is None and spec_path.exists():
    spec_text = spec_path.read_text()
    print(f"spec: {spec_path}")
if spec_text:
    spec = json.loads(spec_text)
    comps = spec["components"]["schemas"]

    def norm(p: str) -> str:
        return re.sub(r"\{[^}]+\}", "{}", p)
    by = {(m.upper(), norm(p)): op for p, ops in spec["paths"].items() for m, op in ops.items() if isinstance(op, dict)}
    schemas, need = {}, set()

    def refs(x):
        if isinstance(x, dict):
            if "$ref" in x:
                n = x["$ref"].split("/")[-1]
                if n not in need:
                    need.add(n)
                    refs(comps.get(n))
            for v in x.values():
                refs(v)
        elif isinstance(x, list):
            for v in x:
                refs(v)
    for m, p in routes:
        op = by.get((m, norm(p)))
        if not op:
            continue
        r = op.get("responses") or {}
        r = r.get("200") or r.get("201") or {}
        sch = ((r.get("content") or {}).get("application/json") or {}).get("schema")
        if sch:
            schemas[f"{m} {norm(p)}"] = sch
            refs(sch)
    (ROOT / "minipeek" / "contract" / "response_models.json").write_text(json.dumps(
        {"routes": schemas, "components": {n: comps[n] for n in sorted(need) if n in comps}}, sort_keys=True) + "\n")
    print(f"{len(schemas)} response models, {len(need)} components")
else:
    print(f"response models not refreshed: no {spec_path}")
