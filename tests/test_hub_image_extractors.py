"""A Hub image model declared in a manifest (extractors: source.huggingface, task: image-embedding) becomes an image
extractor with its own text tower for text queries, as an app's manifest names CLIP or SigLIP2 (mxp-presales, 12-10)."""
from minipeek import embed, extract, plugins
from minipeek.manifest import declare_extractors


def test_a_hub_image_model_registers_as_an_image_extractor(home):
    out = declare_extractors([{"name": "clip_l", "version": "v1",
                               "source": {"huggingface": {"repo": "openai/clip-vit-large-patch14", "task": "image-embedding"}}}])
    assert out == [("clip_l", "created", None)]
    plug = plugins.resolve("clip_l", "v1")
    assert plug["base"] == "image_extractor" and plug["model"] == "clip_l_v1_embedding"
    assert embed.MODELS["clip_l_v1_embedding"] == ("hfimage", "openai/clip-vit-large-patch14")
    assert extract.feature_uris({"feature_extractor_name": "clip_l", "version": "v1"}) == ["mixpeek://clip_l@v1/clip_l_v1_embedding"]


def test_clouds_hub_form_infers_an_image_model_from_its_framework(home):
    """Cloud's form: namespace and a pinned revision, framework instead of task (CG-2, mxp-presales 12-10)."""
    out = declare_extractors([{"name": "so400m", "version": "v1", "namespace": "x",
                               "source": {"huggingface": {"repo": "google/siglip2-so400m-patch14-384",
                                                          "revision": "a" * 40, "framework": "transformers"}}}])
    assert out == [("so400m", "created", None)]
    assert plugins.resolve("so400m", "v1")["base"] == "image_extractor"
    assert embed.MODELS["so400m_v1_embedding"] == ("hfimage", "google/siglip2-so400m-patch14-384")
