"""What explore asks the registry and what it records it picked (the registry's real-use eval is built from these)."""
from minipeek import registry


def test_lookup_query_asks_for_an_embedding_model_for_the_data():
    assert registry.lookup_query("find notes about a topic", ["texts"]) == "embedding model to search texts: find notes about a topic"
    assert registry.lookup_query("find X", ["videos", "images"], kind="stage") == "find X (images, videos)"


def test_picked_reads_the_models_from_the_winning_tree():
    tree = [{"bucket": "videos", "children": [
        {"tier": "v", "extractor": "multimodal_extractor", "parameters": {"run_multimodal_embedding": True}, "children": [
            {"tier": "said", "extractor": "multimodal_extractor",
             "parameters": {"run_multimodal_embedding": False, "run_transcription": True, "run_transcription_embedding": True},
             "children": []}]}]},
        {"bucket": "texts", "children": [{"tier": "t", "extractor": "text_extractor",
                                          "parameters": {"embedding_model": "all_minilm_l6_v2_v1"}, "children": []}]}]
    got = registry.picked(tree, "minilm+rerank")
    assert set(got) == {"stage:feature_search", "stage:rerank", "model:bge-reranker-v2-m3", "model:multimodalembedding",
                        "model:siglip-base-patch16-224", "model:whisper-large-v3-turbo",
                        "model:multilingual-e5-large-instruct", "model:all-minilm-l6-v2"}
    assert registry.picked(None) == ["stage:feature_search"]
