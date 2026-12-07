"""Model-discovery questions with right answers, for the registry retriever (registry/evals.json).

Five families an agent asks when it picks models and stages (Ethan 12-06 18:10: "discover, iterate, identify ...
retriever stage discovery"), plus the 60 agent-turn questions written before (family agent_turn):

- task_modality: a task over a modality ("detect objects in photos"). Truth: the runnable models of that category
  that take that modality, computed from the cards' facets.
- size_cpu: the same with a size or CPU limit ("under 200 MB, on CPU"). The limit is also passed as structured inputs
  (max_size_mb, cpu_only), as an agent's tool call would.
- licence: commercial use or a named licence. commercial_only is passed as an input where the question asks for it.
- pairs_with: what to use beside a model or stage. Truth: the pairings the catalog states (catalog.py STATED) and
  models of different categories wired into one extractor.
- stage_choice: which retriever stage does a job. Written by hand from each stage's description.

Truth is computed from registry/marketplace/cards.jsonl, so it moves with the catalog when it is rebuilt.
    python3 registry/marketplace/make_evals.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVALS = HERE.parent / "evals.json"


def cards() -> dict[str, dict]:
    return {r["key"]: r for r in (json.loads(l) for l in (HERE / "cards.jsonl").read_text().splitlines() if l.strip())}


def M(r):  # a runnable model
    return r["kind"] == "model" and r["runnable"]


def takes(r, mod):
    return mod in r["modalities_in"]


def cat(r, c):
    return r["category"] == c


def small(r, mb):
    return r["size_mb"] is not None and r["size_mb"] <= mb


TASK = [
    ("text embedding model for semantic search over documents", lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"]),
    ("embed plain text passages so I can search them by meaning", lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"]),
    ("embed product photos for visual similarity search", lambda r: M(r) and cat(r, "embedding") and takes(r, "image")),
    ("image embedder for text-to-image search", lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and takes(r, "text")),
    ("image-to-image near duplicate search embedding", lambda r: M(r) and cat(r, "embedding") and takes(r, "image")),
    ("embedding model for video clips", lambda r: M(r) and cat(r, "embedding") and takes(r, "video")),
    ("search inside videos with a text query using one vector space", lambda r: M(r) and cat(r, "embedding") and takes(r, "video") and takes(r, "text")),
    ("embed audio clips to find similar sounds", lambda r: M(r) and cat(r, "embedding") and takes(r, "audio")),
    ("embed pdf pages and slides for retrieval", lambda r: M(r) and cat(r, "embedding") and takes(r, "document")),
    ("detect objects in images with bounding boxes", lambda r: M(r) and cat(r, "detection") and takes(r, "image")),
    ("object detector for video frames", lambda r: M(r) and cat(r, "detection")),
    ("find logos or products in a photo by drawing boxes", lambda r: M(r) and cat(r, "detection") and takes(r, "image")),
    ("segment objects in images into masks", lambda r: M(r) and cat(r, "segmentation")),
    ("pixel masks for every object in a frame", lambda r: M(r) and cat(r, "segmentation")),
    ("speech to text for podcasts and calls", lambda r: M(r) and cat(r, "transcription")),
    ("transcribe the audio track of videos", lambda r: M(r) and cat(r, "transcription")),
    ("face recognition embeddings to match people across photos", lambda r: M(r) and cat(r, "face")),
    ("detect and identify faces in video", lambda r: M(r) and cat(r, "face")),
    ("classify images into labels", lambda r: M(r) and cat(r, "classification") and takes(r, "image")),
    ("flag unsafe or nsfw images", lambda r: M(r) and cat(r, "classification") and takes(r, "image")),
    ("LLM to summarize or enrich retrieved documents", lambda r: M(r) and cat(r, "generation")),
    ("language model that writes fields from text in a pipeline", lambda r: M(r) and cat(r, "generation") and takes(r, "text")),
    ("vision language model that answers questions about images", lambda r: M(r) and cat(r, "generation") and takes(r, "image")),
    ("answer questions about what happens in a video", lambda r: M(r) and cat(r, "video_qa")),
    ("video question answering model", lambda r: M(r) and cat(r, "video_qa")),
    ("cross-encoder reranker for search results", lambda r: M(r) and cat(r, "reranking")),
    ("rerank a short candidate list of text documents", lambda r: M(r) and cat(r, "reranking")),
    ("multimodal embedding for images, video, audio and text in one space", lambda r: M(r) and cat(r, "embedding") and takes(r, "video") and takes(r, "audio")),
    ("code search embedding model", lambda r: r["key"] == "model:jina-embeddings-v2-base-code"),
    ("multilingual text embedding for many languages", lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"] and "multilingual" in (r["task_text"] + r["name_text"]).lower()),
]

SIZE = [  # (question, inputs, predicate)
    ("small text embedder under 200 MB that runs on CPU", {"max_size_mb": 200, "cpu_only": True},
     lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"] and small(r, 200) and r["cpu_ok"]),
    ("text embedding model under 1 GB for a laptop CPU", {"max_size_mb": 1000, "cpu_only": True},
     lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"] and small(r, 1000) and r["cpu_ok"]),
    ("image embedder under 400 MB that runs on CPU", {"max_size_mb": 400, "cpu_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and small(r, 400) and r["cpu_ok"]),
    ("lightweight image embedding model under 350 MB", {"max_size_mb": 350},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and small(r, 350)),
    ("image text embedding under 1 GB", {"max_size_mb": 1000},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and takes(r, "text") and small(r, 1000)),
    ("object detector under 150 MB for CPU", {"max_size_mb": 150, "cpu_only": True},
     lambda r: M(r) and cat(r, "detection") and small(r, 150) and r["cpu_ok"]),
    ("fast object detection under 300 MB", {"max_size_mb": 300},
     lambda r: M(r) and cat(r, "detection") and small(r, 300)),
    ("detector that runs on CPU without a GPU", {"cpu_only": True},
     lambda r: M(r) and cat(r, "detection") and r["cpu_ok"]),
    ("segmentation model under 500 MB", {"max_size_mb": 500},
     lambda r: M(r) and cat(r, "segmentation") and small(r, 500)),
    ("segmentation that runs on CPU", {"cpu_only": True},
     lambda r: M(r) and cat(r, "segmentation") and r["cpu_ok"]),
    ("face model under 300 MB", {"max_size_mb": 300},
     lambda r: M(r) and cat(r, "face") and small(r, 300)),
    ("face recognition on CPU", {"cpu_only": True},
     lambda r: M(r) and cat(r, "face") and r["cpu_ok"]),
    ("image classifier under 400 MB on CPU", {"max_size_mb": 400, "cpu_only": True},
     lambda r: M(r) and cat(r, "classification") and takes(r, "image") and small(r, 400) and r["cpu_ok"]),
    ("speech to text I can self-host instead of an API", {},
     lambda r: M(r) and cat(r, "transcription") and r["availability"] != "api"),
    ("audio embedding under 2 GB", {"max_size_mb": 2000},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "audio") and small(r, 2000)),
    ("video embedding model under 2 GB", {"max_size_mb": 2000},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "video") and small(r, 2000)),
    ("tiny embedding model under 100 MB", {"max_size_mb": 100},
     lambda r: M(r) and cat(r, "embedding") and small(r, 100)),
    ("reranker under 3 GB that runs on CPU", {"max_size_mb": 3000, "cpu_only": True},
     lambda r: M(r) and cat(r, "reranking") and small(r, 3000) and r["cpu_ok"]),
    ("small segmentation model under 200 MB for video frames", {"max_size_mb": 200},
     lambda r: M(r) and cat(r, "segmentation") and small(r, 200)),
    ("image embedder under 600 MB", {"max_size_mb": 600},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and small(r, 600)),
    ("embedding model that runs on CPU for text and images", {"cpu_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and takes(r, "text") and r["cpu_ok"]),
    ("document page embedder under 5 GB", {"max_size_mb": 5000},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "document") and small(r, 5000)),
]

LICENCE = [  # (question, inputs, predicate)
    ("commercially usable image embedding model", {"commercial_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and r["commercial_use"]),
    ("text embedder I can use in a commercial product", {"commercial_only": True},
     lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"] and r["commercial_use"]),
    ("object detector with a license that allows commercial use", {"commercial_only": True},
     lambda r: M(r) and cat(r, "detection") and r["commercial_use"]),
    ("face recognition model I can use commercially", {"commercial_only": True},
     lambda r: M(r) and cat(r, "face") and r["commercial_use"]),
    ("segmentation model with a commercial-friendly license", {"commercial_only": True},
     lambda r: M(r) and cat(r, "segmentation") and r["commercial_use"]),
    ("commercial use image classifier", {"commercial_only": True},
     lambda r: M(r) and cat(r, "classification") and takes(r, "image") and r["commercial_use"]),
    ("Apache-2.0 licensed object detector", {},
     lambda r: M(r) and cat(r, "detection") and r["license"].startswith("Apache")),
    ("Apache 2.0 image embedding model", {},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and r["license"].startswith("Apache")),
    ("MIT licensed embedding model", {},
     lambda r: M(r) and cat(r, "embedding") and r["license"] == "MIT"),
    ("MIT license text embedder", {},
     lambda r: M(r) and cat(r, "embedding") and r["modalities_in"] == ["text"] and r["license"] == "MIT"),
    ("AGPL detectors I should avoid in closed source", {},
     lambda r: r["kind"] == "model" and cat(r, "detection") and r["license"].startswith("AGPL")),
    ("which face models are non-commercial research only", {},
     lambda r: r["kind"] == "model" and cat(r, "face") and not r["commercial_use"]),
    ("open weights video embedding with a permissive license", {"commercial_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "video") and r["commercial_use"] and r["availability"] != "api"),
    ("speech to text model with a permissive license", {"commercial_only": True},
     lambda r: M(r) and cat(r, "transcription") and r["commercial_use"] and r["availability"] != "api"),
    ("commercial reranker", {"commercial_only": True},
     lambda r: M(r) and cat(r, "reranking") and r["commercial_use"]),
    ("Apache-2.0 segmentation model", {},
     lambda r: M(r) and cat(r, "segmentation") and r["license"].startswith("Apache")),
    ("LLM I can use commercially for enrichment", {"commercial_only": True},
     lambda r: M(r) and cat(r, "generation") and r["commercial_use"]),
    ("commercially licensed audio embedding", {"commercial_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "audio") and r["commercial_use"]),
    ("CC0 or public domain model", {},
     lambda r: r["kind"] == "model" and r["license"].startswith("CC0")),
    ("image text embedding usable in a commercial app", {"commercial_only": True},
     lambda r: M(r) and cat(r, "embedding") and takes(r, "image") and takes(r, "text") and r["commercial_use"]),
]

PAIRS = [  # (question, expect)
    ("what should I pair with multilingual E5 for exact keyword and id matches", ["stage:feature_search"]),
    ("E5 misses part numbers and ids, what do I add", ["stage:feature_search"]),
    ("CLAP finds sounds but not the words spoken; what do I use with it", ["model:whisper-large-v3-turbo", "model:whisper-1", "model:multilingual-e5-large-instruct"]),
    ("detector to crop logos before scoring them with SigLIP", ["model:grounding-dino-tiny"]),
    ("after grounding dino crops the logos, which embedder scores the crops", ["model:siglip-base-patch16-224", "model:clip-vit-large-patch14"]),
    ("which embedder turns whisper transcripts into searchable vectors", ["model:multilingual-e5-large-instruct", "model:gemini-embedding-2", "model:multimodalembedding"]),
    ("which transcription model works with the multimodal extractor's embeddings", ["model:whisper-large-v3-turbo", "model:whisper-1"]),
    ("what transcribes speech alongside gemini-embedding-2 video vectors", ["model:whisper-large-v3-turbo", "model:whisper-1"]),
    ("which LLM describes video segments next to the vertex multimodal embedding", ["model:gemini-3-5-flash-lite"]),
    ("which model runs the llm_filter and summarize stages", ["model:gemini-3-5-flash-lite"]),
    ("default model behind llm_enrich", ["model:gemini-3-5-flash-lite"]),
    ("which model does query_expand use to write query variations", ["model:gpt-4o-mini"]),
    ("what model does agentic_enrich run by default", ["model:claude-sonnet-4-5"]),
    ("which model gives yes/no relevance probabilities for rerank", ["model:typesafe-jev", "model:bge-reranker-v2-m3"]),
    ("what model does the rerank stage run", ["model:bge-reranker-v2-m3", "model:typesafe-jev"]),
    ("which stage scores colbert per-token vectors", ["stage:maxsim_rerank"]),
    ("I index pdf pages with colqwen; which stage ranks them", ["stage:maxsim_rerank"]),
    ("what late interaction models work with maxsim_rerank", ["model:colbertv2-0", "model:colqwen2-v1-0-merged"]),
    ("which model fills closed-set fields with text_extractor embeddings", ["model:typesafe-jev"]),
    ("what does the classify stage use for label probabilities", ["model:typesafe-jev"]),
    ("which stage does bge-reranker run in", ["stage:rerank"]),
    ("I use gemini-3.5-flash-lite; which stages call it", ["stage:llm_enrich", "stage:llm_filter", "stage:summarize"]),
]

STAGES = [  # (question, expect)
    ("drop results below a minimum score", ["stage:score_threshold"]),
    ("return at most one result per video or per product", ["stage:group_by"]),
    ("diversify results so they are not all near duplicates", ["stage:mmr", "stage:deduplicate"]),
    ("remove duplicate documents from results", ["stage:deduplicate"]),
    ("rerank the top candidates with a cross-encoder for precision", ["stage:rerank"]),
    ("filter results by a metadata field such as category or date", ["stage:attribute_filter"]),
    ("keyword BM25 search over a text field", ["stage:feature_search"]),
    ("vector similarity search over embeddings", ["stage:feature_search"]),
    ("join search results with rows from my postgres database", ["stage:sql_lookup"]),
    ("reshape each result into a smaller json record", ["stage:json_transform"]),
    ("keep only the top 10 results", ["stage:limit"]),
    ("sort results by price or date", ["stage:sort_attribute"]),
    ("merge matching video segments into moments", ["stage:moment_group"]),
    ("count results by category", ["stage:aggregate"]),
    ("trend of results per week", ["stage:temporal"]),
    ("generate query variations to raise recall", ["stage:query_expand"]),
    ("use an LLM to discard irrelevant results", ["stage:llm_filter"]),
    ("add an LLM-written field to each result", ["stage:llm_enrich"]),
    ("summarize the retrieved documents into an answer", ["stage:summarize", "stage:rag_prepare"]),
    ("prepare retrieved text for an LLM context window", ["stage:rag_prepare"]),
    ("tag results with taxonomy labels", ["stage:taxonomy_enrich"]),
    ("look up related documents from another collection", ["stage:document_enrich", "stage:traverse_edge"]),
    ("follow edges from an ad to its raw footage", ["stage:traverse_edge"]),
    ("call an external http API for each result", ["stage:api_call"]),
    ("cluster results by topic", ["stage:cluster"]),
    ("expand an array field into one document per element", ["stage:unwind"]),
    ("normalize scores to a common range before fusing", ["stage:score_normalize"]),
    ("random sample of results for an A/B test", ["stage:sample"]),
    ("compare each result against a reference set of protected assets", ["stage:cross_compare", "stage:subscribed_listing"]),
    ("let an agent search iteratively with tools", ["stage:agent_search"]),
]


def build() -> list[dict]:
    c = cards()
    rows = list(c.values())
    out = []
    for q, f in TASK:
        out.append({"q": q, "family": "task_modality", "expect": sorted(r["key"] for r in rows if f(r))})
    for q, inp, f in SIZE:
        out.append({"q": q, "family": "size_cpu", "inputs": inp, "expect": sorted(r["key"] for r in rows if f(r))})
    for q, inp, f in LICENCE:
        out.append({"q": q, "family": "licence", "inputs": inp, "expect": sorted(r["key"] for r in rows if f(r))})
    for q, e in PAIRS:
        out.append({"q": q, "family": "pairs_with", "expect": e})
    for q, e in STAGES:
        out.append({"q": q, "family": "stage_choice", "expect": e, "inputs": {"kind": "stage"}})
    bad = [x["q"] for x in out if not x["expect"] or any(k not in c for k in x["expect"])]
    if bad:
        raise SystemExit(f"questions with no answer or an unknown key: {bad}")
    return out


def main() -> int:
    old = json.loads(EVALS.read_text())
    keep = [dict(x, family=x.get("family") or "agent_turn") for x in old["questions"] if x.get("family", "agent_turn") == "agent_turn"]
    new = build()
    seen = {x["q"] for x in keep}
    qs = keep + [x for x in new if x["q"] not in seen]
    old["questions"] = qs
    old["about"] = (old.get("about") or "") if "families" in (old.get("about") or "") else (
        (old.get("about") or "") + " Families: agent_turn (the first 60), task_modality, size_cpu, licence, pairs_with, "
        "stage_choice (registry/marketplace/make_evals.py; truth computed from cards.jsonl or written from the catalog's "
        "own statements). inputs are the structured arguments an agent's tool call would pass.")
    EVALS.write_text(json.dumps(old, indent=1) + "\n")
    from collections import Counter

    print(len(qs), Counter(x["family"] for x in qs))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
