"""Export names text_extractor's index by its short form, so the manifest applies on any text model."""

import yaml

import minipeek
from minipeek import embed
from conftest import EXAMPLES


def test_the_short_form_resolves_to_the_extractor_default():
    assert embed.parse_uri("mixpeek://text_extractor@v1") == embed.parse_uri(
        "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1")


def test_export_names_text_by_short_form_and_applies_back(home):
    svc = minipeek.local()
    m = yaml.safe_load((EXAMPLES / "notes.manifest.yaml").read_text())
    assert "text_extractor@v1/" in yaml.safe_dump(m), "the example names the long form"
    m.pop("seed", None)
    r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
    assert r["success"], r["errors"]
    name = m["parameters"][0]["default"]
    text = svc.export_manifest(svc.ns(name), seed=False)
    assert "mixpeek://text_extractor@v1/" not in text
    assert "mixpeek://text_extractor@v1" in text
    exported = yaml.safe_load(text)
    exported["parameters"][0]["default"] = name + "-copy"
    r = svc.apply_manifest(yaml.safe_dump(exported, sort_keys=False))
    assert r["success"], r["errors"]
