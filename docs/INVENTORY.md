# What minipeek covers, and where

Each line names the code and the tests that show it. "Offline" means the test passes with the network off
(`pytest -p offline`, from `tests/offline.py`), on a clean Linux machine as well as a laptop.

## The lifecycle

| Need | Code | Command | Tests |
|---|---|---|---|
| Find papers, models and datasets | `research.py` | `minipeek research papers\|models\|datasets QUERY` | `test_research.py` (live calls skip offline) |
| Bring a dataset in, with its licence | `datasets.py`, `contract/licences.json` | `minipeek dataset` | `test_datasets.py` |
| Label by hand | `annotate.py`, `ui/annotate.*` | `minipeek annotate TASK.yaml`, `--export KEY.yaml` | `test_annotate.py`, `test_annotation_lifecycle.py` |
| Freeze a key and score against it (value accuracy, span F1 and F2, presence F2) | `measure.py` | `minipeek measure` (`--freeze`, `--baseline`, `--check`) | `test_measure.py` |
| Keep every trial | `trials.py` | `minipeek board` | `test_trials.py` |
| Tune an extractor on the tuning split | `tune_extractor.py` | `minipeek tune-extractor` (`--candidates`, `--minutes`, `--patience`) | `test_tune_extractor.py` |
| A coding agent writes an extractor; minipeek runs, scores and seals | `author.py` | `minipeek author init\|trial\|run\|choose\|status`, MCP `author_*` | `test_author.py` |
| Choose a candidate by a declared margin, held-out once | `choose.py` | `minipeek choose` | `test_choose.py` |
| Train or fine-tune, weights kept in MVS | `fit.py`, `train.py` | `minipeek fit`, `minipeek predict` | `test_fit.py`, `scripts/fit_demo.py` |
| Layered extractors (tiers, trees) | `explore.py`, `compose.py` | `minipeek explore` | `test_tree.py`, `test_e2e.py` |
| Retriever pipelines from Mixpeek's stages | `stages_all.py`, `stages.py` | `minipeek serve`, the API | `test_stages.py` and the stage table below |
| All state readable in MVS | `state.py`, `mvs.py`, `store.py` | `minipeek inspect` | `test_state.py`, `test_mvs.py` |
| Agents | `mcp.py` | `minipeek mcp` | `test_e2e.py`, `test_research.py`, `test_author.py` |
| No modelling choice made for the agent | every module | [AUDIT-MODELLING-CHOICES.md](AUDIT-MODELLING-CHOICES.md) | `test_audit_choices.py` |
| Publish to Mixpeek's registry | `publish.py` | `minipeek publish [--public]` | `test_publish.py` (stand-in API), `test_publish_live.py` (real API) |
| Export a manifest and run it on Mixpeek | `manifest.py`, `push.py`, `cloud.py` | `minipeek push` | `test_cloud_push.py`, `test_manifest_*.py` |

## The offline demonstration

`scripts/fit_demo.py` labels 60 short texts by hand into three topics (39 tuning, 21 held out), trains a linear model,
and checks:

- a genuine weight update: the loss falls from 1.07 to 0.004 and the weights move (L2 2.31);
- a clean restart: a new process with nothing in memory reads the weights from MVS and predicts the held-out set;
- a held-out score on person labels: 0.95 accuracy against a 0.33 majority baseline, both from one `measure` call.

A key labelled by a model trains but cannot make a score report.

## Publishing: three separate claims

1. Public publication needs an admin key and `score.yaml`.
2. A private extractor is stored for the key's organization and is not in the public catalog.
3. Mixpeek Cloud runs that extractor from an exported manifest.

`test_publish.py` checks what minipeek sends and refuses, against a stand-in API on the same machine. That says
nothing about Cloud. `test_publish_live.py` checks all three against the real API with a non-admin key
(`MINIPEEK_LIVE_KEY`). Claims 2 and 3 are strict expected failures today: the upload route does not yet confirm the
visibility it was asked for, and minipeek sends no files until it does. Claim 3's Cloud run is not written yet.

## Retriever stages

Mixpeek's stage registry lists 38 stages (`contract/stage_catalog.json`). minipeek implements all 38. In the offline
suite, 27 finished at least once (counted with `pytest -p stagecount`):

aggregate, attribute_filter, cluster, code_execution, cross_compare, deduplicate, document_enrich, feature_search,
group_by, json_transform, limit, llm_enrich, maxsim_rerank, mmr, moment_group, rag_prepare, rerank, sample,
score_normalize, score_threshold, sort_attribute, sort_relevance, sql_lookup, taxonomy_enrich, temporal,
traverse_edge, unwind.

The other 11 call a language model, the web or an outside API, so offline tests do not run them to the end:
agent_search, agentic_enrich, api_call, classify, external_reverse_image, external_web_search, llm_filter,
query_expand, subscribed_listing, summarize, web_scrape.

## Open

- The 11 stages above need offline tests with a local model or a recorded answer.
- Claim 3 above, once the upload route confirms visibility.
- State tables have no compaction: opening one replays every commit.
