"""Write a few namespaces with minipeek, then check every one with mvs-format's reader (`mvs v2-fsck --strict`).

    python scripts/mvs_check.py PATH/TO/mvs        # the reader binary built from github.com/mixpeek/mvs-format

Exit 0 when the reader finds nothing wrong in any namespace. The namespaces cover upserts, unchanged rewrites, a
changed row, a removed vector, a deleted collection (delete ops) and a body over 64 KiB (zstd).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _strip(payload: dict) -> dict:
    """A point's payload as minipeek's row: minus the collection markers the store adds when it writes."""
    from minipeek.store import _to_row

    return {k: v for k, v in _to_row(payload, {})[1].items() if k != "_vectors"}


def main() -> int:
    reader = sys.argv[1]
    home = Path(tempfile.mkdtemp(prefix="minipeek-mvs-check-"))
    os.environ["MINIPEEK_HOME"] = str(home)
    os.environ.setdefault("MINIPEEK_EMBEDDINGS", "hash")
    import minipeek

    svc = minipeek.local()
    ex = Path(__file__).resolve().parents[1] / "examples"
    svc.apply_manifest((ex / "notes.manifest.yaml").read_text())
    ns = svc.store.create_namespace({"namespace_name": "edits"})
    c = ns.put("collections", {"collection_name": "docs"})
    gone = ns.put("collections", {"collection_name": "gone"})
    rng = np.random.default_rng(0)
    rows = [{"document_id": f"d{i}", "collection_id": c["collection_id"], "title": "t" * 400, "n": i,
             "_vectors": {"a": rng.standard_normal(256).astype(np.float32), "b": rng.standard_normal(8).astype(np.float32)}}
            for i in range(300)]
    ns.write_rows("collections", c["collection_id"], rows)            # > 64 KiB: zstd
    ns.write_rows("collections", c["collection_id"], ns.rows("collections", c["collection_id"]))  # no change: no commit
    r = [dict(x) for x in ns.rows("collections", c["collection_id"])]
    r[0]["n"] = -1
    r[1]["_vectors"] = {"a": r[1]["_vectors"]["a"]}                      # a vector removed: delete, then upsert
    ns.write_rows("collections", c["collection_id"], r[:-5])            # five rows gone: deletes
    ns.write_rows("collections", gone["collection_id"], [{**x, "document_id": "g" + x["document_id"], "collection_id": gone["collection_id"]} for x in rows[:3]])
    ns.delete("collections", gone["collection_id"])
    bad = 0
    try:  # the open format's own Python reader, when installed: the same documents, byte for byte in payload
        import mvs as mvsf
    except ImportError:
        mvsf = None
    for nid in svc.store.plane.namespaces():
        if mvsf is not None:
            theirs = mvsf.open(home / "mvs").namespace(nid).documents()
            mine = {pid: p for pid, (_, p) in next(n for n in svc.store.namespaces() if n.id == nid)._points.items()}
            same = set(theirs) == set(mine) and all(
                {k: v for k, v in mine[i].items() if k != "_vectors"} == _strip(theirs[i]["payload"])
                and set((mine[i].get("_vectors") or {})) == set(theirs[i]["vectors"])
                and all(np.allclose(np.asarray(mine[i]["_vectors"][k]), theirs[i]["vectors"][k]) for k in theirs[i]["vectors"])
                for i in theirs)
            print(f"== {nid}: mvs-format's Python reader holds {len(theirs)} documents, {'the same as' if same else 'DIFFERENT from'} minipeek's")
            bad += not same
        p = subprocess.run([reader, "--root", str(home / "mvs"), "--namespace", nid, "v2-fsck", "--strict"],
                           capture_output=True, text=True)
        print(f"== {nid}: exit {p.returncode}\n{p.stdout.strip()}\n{p.stderr.strip()}".rstrip())
        bad += p.returncode != 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
