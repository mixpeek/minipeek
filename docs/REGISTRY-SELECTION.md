# Registry-driven model selection (Ethan, 12-08 14:30 and 14:37)

Ask: explore picks its models per tier from the model registry (the free mixpeek-models listing), the client gets
everything it needs per model from the catalog, "the catalog needs to be properly discoverable", no inference on the
registry path, and one recorded run per data type proves the whole lifecycle.

Gap at the start (main 12-08): the lookup ran only with MINIPEEK_REGISTRY=on or a key (explore.py:1116), its results
were recorded and never used, and layers_for hardcoded e5/MiniLM, SigLIP and bge-reranker.

## Steps (state kept here; the board is off for this worker)

| # | step | state |
|---|---|---|
| 1 | Catalog: bge-small-en-v1-5 ONNX files, tokenizer, encoding (CLS, normalize, 384, 512) | done, mixpeek 8e7244c33f7 |
| 2 | Catalog cards: `fits` (tiers and inputs), local runtime summary, link to the full record, and a page url | done, mixpeek 8e7244c33f7; the listing returns url live |
| 3 | Catalog: measured load_s, peak_ram_gb, throughput per local model (minipeek measures) | todo |
| 4 | minipeek: lookup on by default, keyless; MINIPEEK_REGISTRY=off opts out | done |
| 5 | minipeek: tier candidates from registry results (fit, runnable locally, pushable), ranked by listing then wins; measured throughput feeds the budget guard; the four current models stay as the offline fallback | done for text tiers |
| 6 | minipeek: a manifest `extractors:` entry with source.huggingface (bge_small_hf) runs locally and exports | done; push to Mixpeek is step 7 |
| 7 | One recorded run per data type: lookup, a model outside the four tried, winner, .mvs export, Parquet + SQL read, push + confirm-on, signals .mvs, import-signals, round 2 >= round 1 | todo |
