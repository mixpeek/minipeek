"""The scheduled registry scripts import only the standard library: the scheduler runs them with whichever python3 it
finds, and on 12-09 that one had no minipeek ("No module named 'minipeek'" after a header change added the import)."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCHEDULED = ["scripts/registry_sync.py", "registry/eval.py"]


def test_scheduled_scripts_run_on_the_standard_library_alone(tmp_path):
    for rel in SCHEDULED:
        f = str(REPO / rel)
        code = (f"import os; g={{'__file__': {f!r}, '__name__': 'probe'}}; exec(compile(open({f!r}).read(), {rel!r}, 'exec'), g); "
                "os.environ['MIXPEEK_TRAFFIC']='internal'; assert g['_traffic']({})=={'X-Mixpeek-Traffic': 'internal'}; "
                "import sys; assert 'minipeek' not in sys.modules")
        # -S: no site packages, so neither minipeek nor any other installed package
        p = subprocess.run([sys.executable, "-S", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, f"{rel}: {p.stderr[-800:]}"
