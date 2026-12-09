"""ray.util: metrics are no-ops here; scheduling strategies are accepted and ignored (one node)."""
from . import metrics  # noqa: F401


class _Strategy:
    def __init__(self, *a, **k):
        pass


class scheduling_strategies:  # noqa: N801 - the module Ray has, as a namespace
    NodeAffinitySchedulingStrategy = _Strategy
    PlacementGroupSchedulingStrategy = _Strategy


import sys as _sys  # noqa: E402

_sys.modules["ray.util.scheduling_strategies"] = scheduling_strategies
