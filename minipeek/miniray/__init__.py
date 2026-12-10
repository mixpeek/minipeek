"""miniray: the slice of Ray that Mixpeek calls, in one process (threads), with Ray's import surface.

    from minipeek import miniray
    miniray.activate()        # `import ray` now gives miniray, unless real Ray was imported first
    import ray

Mixpeek's code runs unchanged on it locally; on Mixpeek Cloud the same code runs on real Ray. What it covers is the
measured call list in mixpeek research/minipeek-parity/DESIGN.md: core tasks and actors (named, killed, cancelled),
get/put/wait, resource and context queries, Ray Data (from_items, from_pandas, from_arrow, read_parquet,
read_datasource, map, map_batches with functions, classes and ActorPoolStrategy, flat_map, filter, materialize,
take_all, iter_batches, write_datasink), Ray Serve (deployment, run, get_app_handle, batch, status) and metrics.

tests/test_miniray_contract.py is the contract: the same assertions run on miniray and, with RAY_REAL=1, on real
Ray. What miniray cannot copy is listed there too: process isolation, memory limits, retries after a worker dies.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def activate(force: bool = False) -> bool:
    """Put miniray first on the path as `ray`. False when real Ray is already imported (and force is not set)."""
    if "ray" in sys.modules and not force and getattr(sys.modules["ray"], "__version__", "") != "0.0-miniray":
        return False
    if getattr(sys.modules.get("ray"), "__version__", "") == "0.0-miniray":
        return True  # already active: a re-import would split ray.train's per-worker state between two copies
    for k in [k for k in sys.modules if k == "ray" or k.startswith("ray.")]:
        del sys.modules[k]
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ray  # noqa: F401

    return True
