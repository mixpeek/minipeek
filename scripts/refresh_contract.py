#!/usr/bin/env python3
"""Write minipeek/contract/contract.json: the /v1 routes minipeek serves and the manifests it ships, which Mixpeek's
CI checks against its own OpenAPI spec and manifest model .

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
