"""The coverage count is computed from the two contracts, and minipeek serves no route Mixpeek lacks."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = Path(os.environ.get("MIXPEEK_REPO") or ROOT.parent / "mixpeek") / "server" / "openapi.json"


@pytest.mark.skipif(not spec.exists(), reason="needs Mixpeek's server/openapi.json (MIXPEEK_REPO)")
def test_coverage_counts_and_no_extra_route():
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "api_coverage.py"), "--openapi", str(spec)],
                       capture_output=True, text=True, timeout=120)
    c = json.loads(p.stdout.strip().splitlines()[-1])
    assert p.returncode == 0 and c["extra"] == []
    assert c["served"] == c["minipeek_routes"] and c["operations"] > c["served"]
