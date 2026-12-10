"""fill.py adds the keys Cloud's response model declares: defaults, nulls for nullable fields, inside lists and maps."""
from minipeek import fill


def test_fill_from_a_schema(monkeypatch):
    comps = {"Prop": {"type": "object", "properties": {"type": {"type": "string"}, "description": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                                       "required": {"type": "boolean", "default": False}}},
             "Bucket": {"type": "object", "properties": {"bucket_id": {"type": "string"}, "object_count": {"type": "integer", "default": 0},
                                                         "schema": {"type": "object", "additionalProperties": {"$ref": "#/components/schemas/Prop"}},
                                                         "tags": {"type": "array", "items": {"$ref": "#/components/schemas/Prop"}},
                                                         "must": {"type": "string"}}}}
    monkeypatch.setattr(fill, "models", lambda: {"routes": {}, "components": comps})
    out = fill.fill({"bucket_id": "b", "schema": {"text": {"type": "string"}}, "tags": [{"type": "x"}]},
                    {"$ref": "#/components/schemas/Bucket"})
    assert out == {"bucket_id": "b", "object_count": 0, "tags": [{"type": "x", "description": None, "required": False}],
                   "schema": {"text": {"type": "string", "description": None, "required": False}}}
    assert "must" not in out  # neither a default nor nullable: not guessed
