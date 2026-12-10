"""manifest_lint.lint answers with Mixpeek's LintResponse: its rule codes, severities, messages and locations."""
from minipeek.manifest_lint import lint

TEXT = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
IMAGE = "mixpeek://image_extractor@v1/google_siglip_base_v1"

NOISY = f"""
namespaces:
  - name: ns1
    feature_extractors:
      - name: text_extractor
      - name: video_extractor
buckets:
  - name: raw
  - name: spare
collections:
  - name: docs
    source: {{type: bucket, bucket: raw}}
    feature_extractor: {{name: text_extractor, version: v1}}
    taxonomy_applications: [{{taxonomy: tags}}]
  - name: pics
    source: {{type: bucket, bucket: raw}}
    feature_extractor: {{name: image_extractor, version: v1}}
  - name: orphan
    source: {{type: collection, collection: docs}}
    feature_extractor: {{name: text_extractor, version: v1}}
taxonomies:
  - name: tags
    config:
      input_mappings:
        - {{input_key: q, source_type: payload, path: "{IMAGE}"}}
retrievers:
  - name: search
    description: finds docs
    collections: [docs]
    stages:
      - {{stage_name: a, stage_id: feature_search, parameters: {{feature_uri: "{TEXT}", query: "{{{{INPUT.q}}}}"}}}}
      - {{stage_name: b, stage_id: feature_search, parameters: {{feature_uri: "{TEXT}"}}}}
      - {{stage_name: c, stage_id: rerank, parameters: {{}}}}
      - {{stage_name: d, stage_id: attribute_filter, parameters: {{}}}}
      - {{stage_name: e, stage_id: feature_search, parameters: {{feature_uri: "{IMAGE}"}}}}
  - name: broken
    collections: [pics]
    input_schema: {{}}
    stages:
      - {{stage_name: x, stage_id: rerank, parameters: {{api_key: "${{{{ secrets.LINT_TEST_KEY }}}}"}}}}
"""

CLEAN = f"""
namespaces:
  - name: ns1
    description: the docs
    feature_extractors:
      - name: text_extractor
buckets:
  - name: raw
collections:
  - name: docs
    source: {{type: bucket, bucket: raw}}
    feature_extractor: {{name: text_extractor, version: v1}}
retrievers:
  - name: search
    description: finds docs
    collections: [docs]
    input_schema:
      q: {{type: text, required: true}}
    stages:
      - {{stage_name: a, stage_id: feature_search, parameters: {{feature_uri: "{TEXT}", query: "{{{{INPUT.q}}}}"}}}}
"""


def test_noisy_manifest_matches_mixpeek(monkeypatch):
    monkeypatch.delenv("LINT_TEST_KEY", raising=False)
    out = lint(NOISY)
    got = [(r["code"], r["severity"], r["message"], r["location"]) for r in out["results"]]
    assert got == [
        ("NO_SEARCH_STAGE", "error",
         "Retriever 'broken' has no search stages (agent_search, attribute_filter, feature_search, query_expand)",
         "retrievers[1].stages"),
        ("UNUSED_EXTRACTOR", "warning",
         "Feature extractor 'video_extractor' in namespace 'ns1' is not used by any collection",
         "namespaces[0].feature_extractors[1]"),
        ("UNUSED_COLLECTION", "warning", "Collection 'orphan' is not referenced by any retriever or cluster",
         "collections[2]"),
        ("MISSING_INPUT_SCHEMA", "warning",
         "Retriever 'search' uses template variables but has no input_schema defined", "retrievers[0]"),
        # Mixpeek's rule sees "{{" in "${{ secrets.X }}" and counts it as a template, so this fires too.
        ("MISSING_INPUT_SCHEMA", "warning",
         "Retriever 'broken' uses template variables but has no input_schema defined", "retrievers[1]"),
        ("DUPLICATE_FEATURE_URI", "warning",
         f"Retriever 'search' searches feature_uri '{TEXT}' multiple times (stages [0, 1])", "retrievers[0].stages"),
        ("UNUSED_BUCKET", "warning",
         "Bucket 'spare' is not the source of any collection, so its objects are never processed", "buckets[1]"),
        ("TAXONOMY_INPUT_NOT_WRITTEN", "warning",
         f"Taxonomy 'tags' reads {IMAGE}, which collection 'docs' does not write",
         "collections[0].taxonomy_applications[0]"),
        ("RETRIEVER_FEATURE_NOT_IN_COLLECTIONS", "warning",
         f"Retriever 'search' searches {IMAGE}, but none of its collections (docs) write it",
         "retrievers[0].stages[4]"),
        ("SUBOPTIMAL_STAGE_ORDER", "info", "Retriever 'search' has filter stages after expensive stages",
         "retrievers[0].stages"),
        ("MISSING_DESCRIPTION", "info", "Namespace 'ns1' has no description", "namespaces[0]"),
        ("MISSING_DESCRIPTION", "info", "Retriever 'broken' has no description", "retrievers[1]"),
        ("MISSING_SECRET", "error", "Secret 'LINT_TEST_KEY' is referenced but not configured",
         "retrievers[1].stages[0].parameters.api_key"),
    ]
    assert out["valid"] is False
    assert out["summary"] == {"error": 2, "warning": 8, "info": 3}
    by = {(r["code"], r["location"]): r for r in out["results"]}
    assert by[("UNUSED_COLLECTION", "collections[2]")]["fix_example"] == (
        "retrievers:\n  - name: search_orphan\n    namespace: ns1\n    collections:\n      - orphan")
    assert by[("MISSING_INPUT_SCHEMA", "retrievers[0]")]["fix_example"] == (
        "input_schema:\n  q:\n    type: text\n    required: true")
    assert by[("MISSING_INPUT_SCHEMA", "retrievers[1]")]["fix_example"] == (
        "input_schema:\n  query:\n    type: text\n    required: true")
    assert by[("DUPLICATE_FEATURE_URI", "retrievers[0].stages")]["fix_example"] is None
    assert by[("TAXONOMY_INPUT_NOT_WRITTEN", "collections[0].taxonomy_applications[0]")]["suggestion"] == (
        f"Change the taxonomy input_mappings path to one of: {TEXT}; or turn on the extractor parameters on "
        f"'docs' that write {IMAGE}")
    feat = by[("RETRIEVER_FEATURE_NOT_IN_COLLECTIONS", "retrievers[0].stages[4]")]
    assert feat["suggestion"] == ("Add pics to the retriever's collections, or search a feature its collections "
                                  "write")
    assert feat["fix_example"] == "retrievers:\n  - name: search\n    collections: [docs, pics]"
    assert by[("UNUSED_BUCKET", "buckets[1]")]["fix_example"].startswith(
        "collections:\n  - name: spare_items\n    namespace: ns1\n")


def test_secret_in_environment_is_configured(monkeypatch):
    monkeypatch.setenv("LINT_TEST_KEY", "x")
    assert "MISSING_SECRET" not in {r["code"] for r in lint(NOISY)["results"]}


def test_clean_manifest_has_no_results():
    assert lint(CLEAN) == {"valid": True, "results": [], "summary": {"error": 0, "warning": 0, "info": 0}}


def test_skip_rules_drops_a_rule(monkeypatch):
    monkeypatch.setenv("LINT_TEST_KEY", "x")
    out = lint(NOISY, skip_rules=["MISSING_DESCRIPTION", "NO_SEARCH_STAGE"])
    codes = {r["code"] for r in out["results"]}
    assert "MISSING_DESCRIPTION" not in codes and "NO_SEARCH_STAGE" not in codes
    assert out["valid"] is True
    assert out["summary"] == {"error": 0, "warning": 8, "info": 1}


def test_parse_error_is_a_lint_result():
    out = lint("a: [1, 2")
    assert out["valid"] is False and out["summary"] == {"error": 1, "warning": 0, "info": 0}
    (r,) = out["results"]
    assert (r["code"], r["severity"], r["location"]) == ("PARSE_ERROR", "error", "root")
    assert r["message"].startswith("Failed to parse manifest: Invalid YAML syntax: ")
    assert r["suggestion"] == "Check YAML syntax and ensure all required fields are present"
    assert lint("")["results"][0]["message"] == "Failed to parse manifest: Manifest file is empty"
    assert lint("- a")["results"][0]["message"] == (
        "Failed to parse manifest: Manifest must be a YAML object/dictionary")


def test_parameter_substitution():
    text = CLEAN.replace("name: spare", "") + "parameters:\n  - name: col\n    default: docs\n"
    text = text.replace("collections: [docs]", "collections: [\"${{ params.col }}\"]")
    assert lint(text)["results"] == []


def test_lint_route(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    c = TestClient(create_app(Store()))
    r = c.post("/v1/manifest/lint", files={"manifest_file": ("m.yaml", b"version: '1.0'\nnamespaces: [{name: a}]\n")})
    assert r.status_code == 200 and set(r.json()) == {"valid", "results", "summary"}
