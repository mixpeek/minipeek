"""Mixpeek's filter grammar over plain dicts: {"AND": [...], "OR": [...], "NOT": [...]} of {field, operator, value}.

A dotted field reads nested objects and, through an array of objects, every item's value ("some item matches"), as
the platform's store does. An unknown operator is refused, never read as "no match".
"""

from __future__ import annotations

import re
from typing import Any

OPERATORS = ("eq", "ne", "gt", "gte", "lt", "lte", "in", "nin", "exists", "contains", "starts_with", "ends_with",
             "regex", "is_null", "is_not_null", "text")


class FilterError(ValueError):
    pass


def values_at(doc: Any, path: str) -> list[Any]:
    """Every value at a dotted path; an array along the way fans out."""
    cur = [doc]
    for part in path.split("."):
        nxt = []
        for c in cur:
            for item in (c if isinstance(c, list) else [c]):
                if isinstance(item, dict) and part in item:
                    nxt.append(item[part])
        cur = nxt
    out = []
    for v in cur:
        out.extend(v) if isinstance(v, list) else out.append(v)
    return out


def get(doc: Any, path: str, default: Any = None) -> Any:
    cur = doc
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _num(x: Any) -> Any:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        try:
            return float(x.strip())
        except ValueError:
            return x
    return x


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        if isinstance(a, str):
            a = a.strip().lower() == "true" if a.strip().lower() in ("true", "false") else a
        if isinstance(b, str):
            b = b.strip().lower() == "true" if b.strip().lower() in ("true", "false") else b
        return type(a) is type(b) and a == b
    na, nb = _num(a), _num(b)
    if isinstance(na, (int, float)) and isinstance(nb, (int, float)):
        return float(na) == float(nb)
    return a == b


def _cmp(a: Any, b: Any, op: str) -> bool:
    na, nb = _num(a), _num(b)
    try:
        if op == "gt":
            return na > nb
        if op == "gte":
            return na >= nb
        if op == "lt":
            return na < nb
        return na <= nb
    except TypeError:
        return False


def condition(doc: dict, c: dict) -> bool:
    field, op, value = c.get("field"), c.get("operator", "eq"), c.get("value")
    if op not in OPERATORS:
        raise FilterError(f"unknown operator '{op}' on field '{field}'; use one of {', '.join(OPERATORS)}")
    vals = values_at(doc, field)
    present = [v for v in vals if v is not None]
    if op == "exists":
        return bool(present) == bool(value if value is not None else True)
    if op == "is_null":
        return not present
    if op == "is_not_null":
        return bool(present)
    if op == "ne":
        return not any(_eq(v, value) for v in present)
    if op == "nin":
        return not any(_eq(v, x) for v in present for x in (value or []))
    if op == "eq":
        return any(_eq(v, value) for v in present)
    if op == "in":
        return any(_eq(v, x) for v in present for x in (value or []))
    if op in ("gt", "gte", "lt", "lte"):
        return any(_cmp(v, value, op) for v in present)
    s = [str(v) for v in present]
    if op == "contains":
        return any((value in v) if isinstance(v, (list, str)) else False for v in present) or any(str(value) in x for x in s)
    if op == "starts_with":
        return any(x.startswith(str(value)) for x in s)
    if op == "ends_with":
        return any(x.endswith(str(value)) for x in s)
    if op == "regex":
        return any(re.search(str(value), x) for x in s)
    if op == "text":
        words = str(value).lower().split()
        return any(all(w in x.lower() for w in words) for x in s)
    raise FilterError(op)


def matches(doc: dict, f: dict | None) -> bool:
    """True when the document meets the filter. None or {} matches everything."""
    if not f:
        return True
    if "field" in f:
        return condition(doc, f)
    ok = True
    if "AND" in f:
        ok = ok and all(matches(doc, x) for x in f["AND"] or [])
    if "OR" in f:
        ok = ok and (any(matches(doc, x) for x in f["OR"]) if f["OR"] else True)
    if "NOT" in f:
        ok = ok and not any(matches(doc, x) for x in f["NOT"] or [])
    unknown = set(f) - {"AND", "OR", "NOT", "case_sensitive"}
    if unknown:
        raise FilterError(f"unknown filter key(s) {sorted(unknown)}; use AND, OR, NOT or a {{field, operator, value}}")
    return ok
