"""A collection's document_schema, checked as Mixpeek checks it (shared/collection/document_schema_validation.py):
JSON Schema draft-07 plus the `x-compare` keyword, which compares two fields of the object it sits on.

    "x-compare": [{"left": "start", "op": "lt", "right": "end", "message": "optional"}]

left and right are dotted paths under that object; op is lt, lte, gt, gte, eq or ne. A rule whose left or right
field is absent is skipped (`required` says which fields must be there). Two present values that cannot be ordered
against each other (a number and a string, a boolean, null, an object) are a violation, never an exception; eq and
ne compare values of any kind. A violation shows each value cut to 120 characters. A malformed rule, or more
than 200 rules in one schema, is refused when the schema is saved (schema_error); a field may be named x-compare.
"""
from __future__ import annotations

from typing import Any

# fields a document carries that are not the user's; validation skips them, as Mixpeek's does
SYSTEM_FIELDS = frozenset({"_internal", "collection_id", "document_id", "id", "metadata", "features", "enrichments",
                           "lineage", "document_schema_version", "root_object_id", "root_bucket_id", "source_type",
                           "source_collection_id", "source_document_id", "source_object_id", "lineage_path",
                           "lineage_chain", "internal_id", "namespace_id", "created_at", "updated_at"})
COMPARE_KEYWORD = "x-compare"
COMPARE_OPS = {
    "lt": ("must be less than", lambda a, b: a < b),
    "lte": ("must be at most", lambda a, b: a <= b),
    "gt": ("must be greater than", lambda a, b: a > b),
    "gte": ("must be at least", lambda a, b: a >= b),
    "eq": ("must equal", lambda a, b: a == b),
    "ne": ("must differ from", lambda a, b: a != b),
}
_MISSING = object()
# keywords whose value maps a field or definition NAME to a schema: a field may be called "x-compare"
_NAME_MAPS = frozenset({"properties", "patternProperties", "definitions", "$defs", "dependencies"})
# rules one document_schema may hold in all; the keyword applies inside items, if/then and allOf
MAX_COMPARE_RULES = 200
_SHOWN_CHARS = 120  # a violation echoes each value cut to this, since warn mode stores violations


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _SHOWN_CHARS else text[: _SHOWN_CHARS - 3] + "..."


def _at(instance: Any, path: str) -> Any:
    value = instance
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _kind(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def _compare(validator, rules, instance, schema):  # noqa: ARG001 - jsonschema's keyword signature
    import jsonschema

    if not isinstance(instance, dict) or not isinstance(rules, list):
        return
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        left, op, right = rule.get("left"), rule.get("op"), rule.get("right")
        if not isinstance(left, str) or not isinstance(right, str) or op not in COMPARE_OPS:
            continue  # refused when the schema is saved
        a, b = _at(instance, left), _at(instance, right)
        if a is _MISSING or b is _MISSING:
            continue
        must, holds = COMPARE_OPS[op]
        said = rule.get("message")
        orderable = op in ("eq", "ne") or (_kind(a) is not None and _kind(a) == _kind(b))
        try:
            held = orderable and holds(a, b)
        except TypeError:  # never an exception out of a write: values that will not compare are a violation
            orderable, held = False, False
        if not orderable:
            yield jsonschema.ValidationError(
                said or f"{left} ({_shown(a)}) and {right} ({_shown(b)}) cannot be compared: "
                        "the rule needs two numbers or two strings")
        elif not held:
            yield jsonschema.ValidationError(said or f"{left} ({_shown(a)}) {must} {right} ({_shown(b)})")


def validator(schema: dict):
    """Draft-07 plus x-compare; a schema without the keyword validates exactly as draft-07."""
    from jsonschema import Draft7Validator, validators

    return validators.extend(Draft7Validator, {COMPARE_KEYWORD: _compare})(schema)


def violations(document: dict, schema: dict) -> list[str]:
    errors = sorted(validator(schema).iter_errors(document), key=lambda e: list(e.path))
    return [f"{'.'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message}" for e in errors]


def compare_rule_error(schema: Any) -> str | None:
    """Why schema's x-compare rules cannot be saved: the first malformed rule anywhere in it, or more than
    MAX_COMPARE_RULES in all. None when they can."""
    count = [0]
    error = _compare_rule_error(schema, "", count)
    if error is None and count[0] > MAX_COMPARE_RULES:
        return f"{COMPARE_KEYWORD}: {count[0]} rules in this schema, and at most {MAX_COMPARE_RULES} are allowed"
    return error


def _compare_rule_error(schema: Any, where: str, count: list) -> str | None:
    if isinstance(schema, list):
        for i, item in enumerate(schema):
            if err := _compare_rule_error(item, f"{where}[{i}]", count):
                return err
        return None
    if not isinstance(schema, dict):
        return None
    if COMPARE_KEYWORD in schema:
        rules = schema[COMPARE_KEYWORD]
        at = f"{where or '(root)'}.{COMPARE_KEYWORD}"
        if not isinstance(rules, list) or not rules:
            return f"{at} must be a non-empty list of rules"
        count[0] += len(rules)
        for i, rule in enumerate(rules):
            if not isinstance(rule, dict):
                return f"{at}[{i}] must be an object with left, op and right"
            unknown = set(rule) - {"left", "op", "right", "message"}
            if unknown:
                return f"{at}[{i}] has unknown key(s): {', '.join(sorted(unknown))}"
            for side in ("left", "right"):
                if not isinstance(rule.get(side), str) or not rule[side].strip():
                    return f'{at}[{i}].{side} must be a field path, such as "start" or "section.start"'
            if rule.get("op") not in COMPARE_OPS:
                return f"{at}[{i}].op must be one of {', '.join(COMPARE_OPS)}"
            if "message" in rule and not isinstance(rule["message"], str):
                return f"{at}[{i}].message must be a string"
    for key, value in schema.items():
        if key == COMPARE_KEYWORD:
            continue
        here = f"{where}.{key}" if where else key
        if key in _NAME_MAPS and isinstance(value, dict):  # its keys are names; only their values are schemas
            for name, sub in value.items():
                if err := _compare_rule_error(sub, f"{here}.{name}", count):
                    return err
            continue
        if err := _compare_rule_error(value, here, count):
            return err
    return None


def schema_error(schema: dict) -> str | None:
    """Mixpeek's validate_json_schema_itself: draft-07's own check, then every x-compare rule."""
    import jsonschema
    from jsonschema import Draft7Validator

    try:
        Draft7Validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        return str(exc.message)
    return compare_rule_error(schema)


# Mixpeek's names for the same three checks, so its own test file runs against this module unchanged
def extract_user_fields(document_data: dict) -> dict:
    return {k: v for k, v in document_data.items() if k not in SYSTEM_FIELDS}


def validate_document_schema(document_data: dict, document_schema: dict) -> tuple[bool, list[str]]:
    found = violations(extract_user_fields(document_data), document_schema)
    return not found, found


validate_json_schema_itself = schema_error
