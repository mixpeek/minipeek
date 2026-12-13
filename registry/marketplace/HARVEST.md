# The model registry's Hugging Face harvest

The registry minipeek's explore consults (the marketplace listing `mixpeek-models`, retriever `model_registry_search`)
held only Mixpeek's curated catalog. The harvest adds Hugging Face models to it, built from Mixpeek's own primitives in
the registry's namespace, with no new route and no new primitive. The resources are declared in `harvest.manifest.yaml`:

| step | resource | what it does |
|---|---|---|
| scrape | an http_api storage connection (`hf-hub`, made by an org admin) and 8 bucket syncs | the Hub's top 30 models per task (sentence-similarity, feature-extraction, text-ranking, image-feature-extraction, zero-shot image and text classification, object-detection, speech recognition), ONNX exports only, daily; `lastModified` gives the delta, the repo id upserts |
| store | bucket `hf_models`, collection `model_registry_hf` (passthrough) | one document per model |
| judge | retriever `model_registry_hf_judge`, run as the collection's retriever enrichment once per new or changed model | the Hub record and pooling config (api_call), the README (web_scrape), facts read from the files by json_transform (ONNX and tokenizer present, file sizes, pooling), an LLM (gemini-2.5-flash) for what needs judgement (listed, category, summary, licence, prefixes, max tokens, search words), and the registry card written back |
| serve | `model_registry_search` | a second BM25 search over the judged models (`listed: true`), fused with the curated cards by RRF; its projection keeps every field and adds `source` and `runtime` (`registry_search_patch.py`, stages in `registry_search.stages.json`) |

The listing runs no model: BM25, attribute filters, a limit and json_transform. It needs no Ray Serve. The model work
happens once per model at ingest, in the judge.

minipeek reads a harvested card's `runtime` (`minipeek/registry.py` `runtime_from_card`): the ONNX export, tokenizer,
pooling, max tokens and prefixes run locally (`embed.register`), and the model is declared as a `source.huggingface`
extractor at the same commit, which Mixpeek imports.

## Checks, 2026-12-12

- **Cloud.** 240 models synced; on the first fill 127 of the first 180 judged were listed and 34 runnable text
  embedders. Spot checks against the model cards: intfloat/e5-base-v2 reads `query: ` / `passage: `, 512 tokens, mean
  pooling, 435.8 MB, MIT; BAAI/bge-small-en-v1.5 reads CLS pooling (from its config) and 133.1 MB.
- **Contract.** `contract_check.py`, ten fixed lookups on the live listing before and after: every result carries the
  contract's fields; 7 of 50 results are now harvested; no curated card is lost except where a harvested model outranks
  it in the top 5. "text embedding for semantic search" answered image models before and text embedders after; one
  lookup lost two curated embedders (multilingual-e5-large-instruct, qwen3-embedding) to harvested ones, and an
  off-topic harvested text model appears under "zero shot image classification".
- **Explore (SciFact, NDCG@10, registry on).** The lookup returned three harvested candidates (sentence-transformers/LaBSE,
  ibm-granite/granite-embedding-97m-multilingual-r2, BAAI/bge-base-en) and one curated (bge-small-en-v1-5); all ran.
  The best single model on the tuning queries was the curated bge-small (0.876 against e5's 0.806), and that gain did
  not hold on the held-out queries, where the winner stayed e5 at 0.763. None of the harvested candidates beat
  bge-small on tuning. The matrix row does not record each variant's score, so their exact numbers are not in this run.

## Found on the way

In Mixpeek (reported to Mixpeek's team): web_scrape returns empty text for a plain-text page; api_call renders
`{{DOC.field}}` empty inside a retriever enrichment (fixed and verified in production 12-13; the judge's `{{INPUT.x}}`
form keeps working); `on_error: skip` leaves no trace of why (fixed 12-13: each skipped document, URL and error is
named in the stage statistics and the enrichment record, and minipeek does the same); the http_api sync does not
expose its id field as `http_api_<id>` (fixed 12-13, in minipeek too); a passthrough field whose values mix a boolean
and strings (the Hub's `gated`) fails its batch (Mixpeek fix dated 12-17).

In minipeek (fixed): manifests apply storage_connections and bucket_syncs; a namespace's batches no longer drop each
other's documents; api_call renders template values unencoded and parses JSON only, as Mixpeek's does; retriever
enrichments run after a batch; http_api syncs run; a text blob is never taken for a file name.

## Next

- Rank: harvested models can push curated ones out of the top 5. A source weight in the fusion, or a separate slot for
  harvested models, keeps the curated catalog first when the two tie.
- Runnable beyond text: rerankers, image embedders and detectors are judged and listed but marked not runnable,
  because minipeek runs Hub text embedders only by this path.
- Per-variant scores in the matrix record, so an eval says how each harvested model scored.
