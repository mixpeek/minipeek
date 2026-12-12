"""YAML through libyaml when PyYAML has it: the same documents as yaml.safe_load / yaml.safe_dump, several times
faster. explore writes and reads one manifest per variant, and the pure-Python parser was most of a run's time
(scripts/bench_fixed.py, 12-12)."""
from __future__ import annotations

from typing import Any

import yaml

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def load(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)


def dump(data: Any, **kw) -> str:
    return yaml.dump(data, Dumper=_Dumper, **kw)
