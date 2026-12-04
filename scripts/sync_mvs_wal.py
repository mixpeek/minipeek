#!/usr/bin/env python3
"""Copy mvs-format's codec (python/mvs/wal.py) into minipeek/_mvs_wal.py and record where it came from.

    python scripts/sync_mvs_wal.py PATH_TO_MVS_FORMAT_CHECKOUT      # or --check, to only compare

minipeek, Mixpeek's collection export and the open format encode MVS commits with this one file. CI compares the copy
with mvs-format's main on every push (the mvs-format job) and fails when they differ: run this, then the tests.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY, PIN = ROOT / "minipeek" / "_mvs_wal.py", ROOT / "minipeek" / "_mvs_wal.UPSTREAM"


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    src = Path(args[0]) / "python" / "mvs" / "wal.py"
    theirs = src.read_bytes()
    if "--check" in sys.argv:
        if COPY.read_bytes() != theirs:
            print(f"minipeek/_mvs_wal.py differs from {src}: run python scripts/sync_mvs_wal.py {args[0]}")
            return 1
        print("minipeek/_mvs_wal.py is mvs-format's wal.py")
        return 0
    commit = subprocess.run(["git", "-C", args[0], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    COPY.write_bytes(theirs)
    PIN.write_text("github.com/mixpeek/mvs-format python/mvs/wal.py\ncommit %s\nsha256 %s\n"
                   % (commit or "unknown", hashlib.sha256(theirs).hexdigest()))
    print(f"copied {src} ({commit[:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
