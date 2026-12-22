# Where minipeek made a modelling choice, and what was done with it

The rule ([README, What minipeek is](../README.md#what-minipeek-is)): minipeek gives a coding agent tools and makes
the output conform to Mixpeek. The model decides everything else. This audit lists every place minipeek's code chose a
model, prompt, move, heuristic or fallback for the caller, and what happened to it.

Each row has one of these outcomes:

- **Deleted.** The choice is gone. Where nothing else fits, minipeek now refuses and says what to pass.
- **Caller's choice.** The caller now passes it as an argument.
- **Optional tool.** It stays, inside a tool the agent may call and need not: `explore`, `explore_zero`, `evaluate.tune`,
  `looks`, `train`'s student recipe and `language`'s LLM fill. Nothing else in minipeek calls these on the agent's behalf.
- **Kept: conformance.** It copies Mixpeek's own behaviour or a measurement rule, which is minipeek's job.
- **Overridable default.** It only makes a tool runnable, and a caller replaces it with an argument, an environment
  variable or a data file.
- **Follow-up.** Still decided inside an optional tool, with no argument for it yet. Listed so it is not forgotten.

Audit of minipeek main at 69c281a, 2026-12-22.

## Changed in this commit

| file: function | what it decided for the agent | what was done |
|---|---|---|
| mcp.py: `INSTRUCTIONS`, the `explore` tool | told every agent to "call explore once... it does the whole loop" and "START HERE" | Deleted. The instructions list the tools, say the agent decides the approach, and name `explore` as one optional strategy |
| llm.py: `generate` | swapped a model named for another provider for this provider's default, silently | Deleted. It refuses and names `MINIPEEK_LLM` / `MINIPEEK_LLM_MODEL`. A provider's default runs only when no model is named (overridable default) |
| embed.py: `_embedder` | an unknown output, or a model that failed to load, fell back to the hashing embedder with a warning | Deleted. It raises and names the fix. The hashing embedder runs only under `MINIPEEK_EMBEDDINGS=hash`, which the caller sets |
| stages_all.py: `rerank` | with no cross-encoder installed, ranked by word overlap | Deleted. A cross-encoder that will not load raises. Word overlap runs only under `MINIPEEK_EMBEDDINGS=hash`, and the result says so |
| explore.py: `_explore` | examples with no answers and no judge: dropped them and ranked by the samples' own words instead | Deleted. It refuses and says what to pass |
| explore.py: `neighbors` | the fixed set of moves (text model, text split, captions, OCR, video cuts, frames, speech, audio cut, hybrid, rerank, fusion) | Caller's choice: `moves` limits which parts of a decomposition explore may change. The full set stays the default of the optional tool |
| explore.py: `TEXT_MODELS`, registry candidates | which text models a run tries | Caller's choice: `text_models` |
| explore.py: lookahead | when a round gained too little, tried pairs of changes and moves the near misses opened | Caller's choice: `lookahead: false` turns it off |
| explore.py: `parse_criteria` `audit_labels` | screened the caller's labels with two models and dropped some, on by default | Optional tool: off by default, on with `audit_labels: true` |
| language.py: `_shape` | when several plugin records fit a shape (store, ask, cutter, frames), took the first | Deleted. It refuses and lists them; the spec's `use:` names the one |
| language.py: `MUTUAL` | declared, never used | Deleted |
| judge.py: `write_queries`, `relevant_many`, `grade_many` | prompts written in code | Overridable default: moved to contract/prompts.json (`judge.*`) |
| defaults.py: `prompt` | every prompt was fixed package data | Overridable default: `MINIPEEK_PROMPTS=file.json` replaces any entry |
| author.py (new) | the coding agent writes the extractor; minipeek only runs, scores and seals | The agent commands it knows by name are data (contract/local.json, `agents`); any other command can be given whole |

## Kept: conformance

| file: function | what it decides | why it stays |
|---|---|---|
| explore.py: final re-pick on the judge's labels; held-out check at 9 or more questions | which variant is scored and when held-out is read | measurement rules |
| embed.py: `_table` | `vertex_multimodal_embedding` and `gemini-embedding-2` run locally as a stand-in | marked `cloud_compatible: false`, and `push` refuses them, so nothing silently differs on Cloud |
| stages_all.py: `rerank` default model | Mixpeek's default cross-encoder when the stage names none | Mixpeek's stage default |
| stages_all.py: `summarize`, `llm_enrich`, `cluster` parameters | temperatures, `hdbscan`, `n_clusters` | Mixpeek's stage defaults (contract/stage_catalog.json) |
| extract.py: `_segments`, `split_text` | split interval, scene threshold, chunk size | Mixpeek's extractor parameter defaults |
| audio.py: `DEFAULT_MODEL`; faces.py: `_app` | Cloud's default audio and face models | Cloud's defaults, recorded in docs/PARITY.md |
| registry.py: `candidates` | only models with a local ONNX export and a Mixpeek selector count | the model has to run here and on Cloud |
| planner.py: `decide` | the cheapest eligible path | a port of Mixpeek's routing |
| fit.py: `target_of`, `_task` | what a key's labels mean as a training target | the answer key's rules |
| manifest_check.py: `generate` | the manifest generator's prompt and its limit of four extractors | mirrors Cloud's generate endpoint |

## Overridable default

| file: function | default | how the caller replaces it |
|---|---|---|
| explore.py: `parse_criteria` | metric `f2`, k, `min_gain`, `max_rounds` | criteria |
| explore.py: sampling over 600 objects | a sample of the corpus | `MINIPEEK_EXPLORE_SAMPLE` |
| explore.py: `manifest` shape | `top_k` 50, rerank candidates, group by source | the manifest it writes can be edited and re-applied |
| explore_zero.py: `filter_for`, `max_rounds` | inputs mapped to filters by name; at least 8 rounds | `criteria.filters`; criteria |
| language.py: judge record, `_manifest` fusion and `top_k`, optional lists | the `--llm` record; `zscore`, 200; not joined | `--judge`; the manifest; `--optional-lists` |
| judge.py: `GRADES`, `max_calls`, temperature, batch size | a 0 to 3 scale, 300 calls, 0.4 | `max_calls`, `MINIPEEK_JUDGE_WORKERS`; the prompt through `MINIPEEK_PROMPTS` |
| llm.py: `provider` | the first provider whose key is present | `MINIPEEK_LLM` |
| extract.py: `_describe`; embed.py: `DEFAULT_INSTRUCTION`; stage prompts | "Describe this.", the reranker instruction, the stage wordings | the stage's or extractor's own parameter |
| media.py: transcription model | whisper `base` | `MINIPEEK_WHISPER_MODEL` |
| train.py, flag.py, teachers.py | student base model, epochs, rates; flag and teacher gates; the teacher rubric and model | keyword arguments; `provider:model` |
| fit.py: `fit` | learner, epochs, rates, hidden size, LoRA | command flags |
| tune_extractor.py: `tune` | 20 trials, Optuna when installed | `--trials`; the space is always the caller's |
| registry.py: `find` | sorted by wins minus losses | the counts are in each result |

## Optional tool, with a follow-up

These are decided inside a tool the agent may call and need not. Each is a follow-up: expose it as an argument, or
leave it to the agent entirely.

| file: function | what it still decides inside the tool |
|---|---|
| explore.py: `SPLITS`, `VIDEO_CUTS`, `AUDIO_CUTS`, `TEXT_SPLITS`, `FRAMES` | the menu of cuts it can move between (`moves` can only narrow it) |
| explore.py: `baseline_config` | round 0's decomposition (`start` adds one to score beside it) |
| explore.py: `layers_for` | SigLIP for images; the multimodal stand-in for video tiers |
| explore.py: `cost` | cheapest-first order within a round |
| explore.py: `RERANK_FINALISTS`, `try_all` | only 2 reranked candidates per round; skips the reranker under a 300 ms budget |
| explore.py: `better` | the tie-break order after the metric |
| explore.py: `parse_criteria` words | free text read as a metric by keyword (a dict is taken as is) |
| explore.py: judge criteria and query writing | criteria written for the caller when none are given; 12 searches written by the judge |
| explore.py: label-audit revert | returns to round 0 when 10% of labels were flagged (only with `audit_labels: true`) |
| explore.py, registry.py: registry lookup | adds the registry's candidates to the run (`MINIPEEK_REGISTRY=off` stops it) |
| evaluate.py: `tune`, `candidates`, `objective` | the retriever variants it searches and `f2 - 0.5*se` |
| explore_zero.py: `baseline`, `field_roles`, `neighbors`, `short_fields`, `better`, shared-facet filter | the whole no-model strategy's moves and ranking |
| language.py: `_indexers`, `_by_evidence`, `_index` | one indexer per kind by rank score; the best evidence wins; every level indexed |
| language.py: `_place` | the first function that reads a piece's own extent (the same refusal as `_shape` is the follow-up) |
| language.py: `_pick`, `_adds`, `_place`, `_leaf` with `--llm` | an LLM picks functions, fills values and cuts unmet places, only when the caller passes `--llm` or `--judge` |
| looks.py: `local_queries` | a fixed concept list to write searches with no model key |
| train.py: `with_students`, `fit_flag` | adds a student reranker and a fitted threshold |
| plugins.py: `register_record` | a record with no code runs through a path chosen by input order |
