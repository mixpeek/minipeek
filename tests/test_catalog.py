"""Stage parameters come from Mixpeek's models (contract/stage_catalog.json), and no stage here says otherwise."""

import ast
import inspect

import pytest

from minipeek import catalog, stages_all  # noqa: F401  (stages_all registers every stage)
from minipeek.stages import STAGES, StageError


def test_every_stage_here_is_a_mixpeek_stage():
    assert set(STAGES) - set(catalog.LOCAL_ONLY) <= set(catalog.specs())
    assert not set(catalog.LOCAL_ONLY) & set(catalog.specs()), "Mixpeek has this stage now: run it on its parameters"
    for (stage, name), values in catalog.LOCAL_VALUES.items():
        taken = set((catalog.specs()[stage].get(name) or {}).get("enum") or [])
        assert not set(values) & taken, f"Mixpeek takes {stage} {name} {sorted(set(values) & taken)} now: follow its meaning"


def test_resolve_fills_mixpeeks_defaults_and_keeps_the_callers():
    p = catalog.resolve("feature_search", {"searches": [], "final_top_k": 7})
    assert p["final_top_k"] == 7 and p["fusion"] == catalog.specs()["feature_search"]["fusion"]["default"]
    assert catalog.resolve("limit", {})["limit"] == catalog.specs()["limit"]["limit"]["default"]


def test_resolve_refuses_what_mixpeek_refuses():
    with pytest.raises(StageError, match="fusion"):
        catalog.resolve("feature_search", {"searches": [], "fusion": "sum"})
    with pytest.raises(StageError, match="time_field"):
        catalog.resolve("temporal", {})
    assert catalog.resolve("feature_search", {"searches": [], "fusion": "{{INPUT.f}}"})  # a template is rendered later


def test_no_stage_names_a_default_other_than_mixpeeks():
    """A literal default in p.get("x", d) never applies (resolve filled x), so one that differs only misleads."""
    wrong = []
    sp = catalog.specs()
    for sid, fn in STAGES.items():
        try:
            tree = ast.parse(inspect.getsource(fn).lstrip())
        except (OSError, TypeError, IndentationError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and len(node.values) == 2:
                call, alt = node.values  # p.get("x") or d: the same claim about x's default
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "get"
                        and isinstance(call.func.value, ast.Name) and call.func.value.id == "p" and len(call.args) == 1
                        and isinstance(call.args[0], ast.Constant)):
                    spec = (sp.get(sid) or {}).get(call.args[0].value)
                    try:
                        mine = ast.literal_eval(alt)
                    except ValueError:
                        mine = None
                    # a falsy fallback (or 0, or []) keeps a caller's explicit empty value, not a default claim
                    if spec and spec.get("default") not in (None, "", [], {}, 0, False) and mine not in (None, "", 0, [], {}) \
                            and mine != spec["default"]:
                        wrong.append(f"{sid}.{call.args[0].value}: `or {mine!r}` here, {spec['default']!r} in Mixpeek")
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "p" and len(node.args) == 2
                    and isinstance(node.args[0], ast.Constant)):
                spec = (sp.get(sid) or {}).get(node.args[0].value)
                if not spec or spec.get("default") is None:
                    continue
                try:
                    mine = ast.literal_eval(node.args[1])
                except ValueError:
                    continue
                if mine != spec["default"]:
                    wrong.append(f"{sid}.{node.args[0].value}: {mine!r} here, {spec['default']!r} in Mixpeek")
    assert not wrong, "\n".join(wrong)
