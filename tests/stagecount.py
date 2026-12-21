"""A pytest plugin that records which retriever stages ran during the run, and whether each finished at least once.

    python -m pytest -p stagecount tests     # writes stages-ran.json beside the working directory

The stage inventory (docs/INVENTORY.md) marks a stage as running locally only when this saw it finish.
"""
import functools
import json

RAN: dict[str, dict[str, int]] = {}


def pytest_configure(config):
    from minipeek import stages_all  # noqa: F401 - fills STAGES with every stage
    from minipeek.stages import STAGES

    for name, fn in list(STAGES.items()):
        @functools.wraps(fn)
        def wrapped(*a, _fn=fn, _name=name, **kw):
            seen = RAN.setdefault(_name, {"called": 0, "finished": 0})
            seen["called"] += 1
            out = _fn(*a, **kw)
            seen["finished"] += 1
            return out
        STAGES[name] = wrapped


def pytest_sessionfinish(session, exitstatus):
    with open("stages-ran.json", "w") as f:
        json.dump(RAN, f, indent=1, sort_keys=True)
