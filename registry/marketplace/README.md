# The model registry as a free marketplace retriever

Mixpeek's direction, 12-07: iterate locally on the model registry against model-discovery use cases until the decomposition and
retriever are right, then push that to Mixpeek Cloud as a free marketplace retriever that needs no Ray Serve.

Live: [mixpeek.com/marketplace/mixpeek-models](https://mixpeek.com/marketplace/mixpeek-models) (short link
`mxp.co/r/mixpeek-models`). No key needed:

```bash
curl -s https://api.mixpeek.com/v1/marketplace/catalog/mixpeek-models/execute \
  -H 'Content-Type: application/json' \
  -d '{"inputs": {"query": "small text embedder for CPU", "max_size_mb": 200}}'
```

Inputs: `query`, and optionally `kind` (model, extractor or stage), `max_size_mb`, `commercial_only` and `local`.

or `minipeek registry find "small text embedder for CPU" --max-size-mb 200`.

## What it is

- **Cards.** One per Mixpeek model (97) and retriever stage (38), from the public discovery API, plus what minipeek
  measured (wins and losses over round 0, from the registry's evidence bucket). Each card holds facets (category,
  modalities, licence, size, CPU, availability, runnable) and text tiers (name, task, use, limits, pairs, evidence,
  stage parameters, and the whole card). `catalog.py`.
- **Retriever.** BM25 over the whole card plus a quarter-weight arm over the task words, a fixed `runnable = true`
  filter, optional `kind`, `max_size_mb` and `commercial_only` filters that run only when the caller passes them
  (`run_if`), the top 3, each as a short record. Passthrough extraction,
  lexical search only: no model runs at ingest or at query time. It lives in Mixpeek's operations namespace
  (`mixpeek-operations`), as bucket and collection `model_registry_cards` and retriever `model_registry_search`.
- **Listing.** Free tier, 60 calls a minute and 5,000 a day for a subscriber; callers without a key get 10 a minute
  per address. The listing only searches. Evidence is written with the org key (`minipeek.registry.record`, `sync.py`).

## The eval set

`../evals.json`: 240 questions, a third held out by a hash of the question (87). 60 agent-turn questions written
before, and five families from `make_evals.py`: task and modality (30), size and CPU limits (42), licence (29), what
pairs with what (30) and stage choice (49). The 12-08 additions (57 questions) were written before any score was read,
so no family's held-out score rests on fewer than nine questions (size and CPU had six, pairs five). Truth for the first three is computed from the cards' facets. Pairings are the ones
the catalog states (a card names its partner) or models of different categories wired into one extractor. Stage
answers are written from each stage's description. Beside them, 17 real-use questions (family `use`, from the
lookups explore made in matrix runs: `use_evals.py`, and the 12-08 section below), 257 in all.

## How it was found

`explore` with `criteria={"models": "none"}` (`minipeek/explore_zero.py`). The climb may change the BM25 arms
(whole card, field tiers, weights, fusion), evidence as its own collection, filters on the inputs, fixed filters on
yes/no facets, the cutoff and the response shape. Every variant's manifest goes through `models_used()` first, and
one that would run a model is refused. It ranks on the tuning two-thirds (hit@3, then F2@5, then fewer tokens) and
stops when a round gains less than 0.005. `climb.py` runs it; `iterations.json` is the log of every variant and round.

Climb, in order: runnable only, the size filter, the kind filter, top 3, a quarter-weight task arm, short records.
Then the pick between finalists was made on Mixpeek's own tuning scores (`finalists.py`): Mixpeek's BM25 orders
near-ties a little differently from minipeek's, and the second arm made that worse. The whole-card arm alone won there
(tuning hit@3 0.869 vs 0.861) and is what runs.

Two rounds of card changes came from reading tuning misses only: words a card lacked (moderation and safety for a
classifier, self-hosted for open weights, formats), and stage parameter docs. Held-out hit@3 moved 0.869 to 0.902 on
the climb that followed, so the words carried to questions the change never saw.

## Scores, held-out third (61 questions, the 12-07 set of 183; the 12-08 numbers are below)

| | hit@3 | MRR | F2@5 | tokens a turn | model per query |
|---|---|---|---|---|---|
| find_v2 before (E5 dense + BM25, the old listing) | 0.836 | 0.746 | 0.500 | 1,851 | E5 on Ray Serve |
| BM25 over the whole card, nothing else (round 0) | 0.820 | 0.734 | 0.503 | 4,080 | none |
| winner, local | 0.902 | 0.812 | 0.571 | about 300 | none |
| winner, on Mixpeek | 0.885 | 0.795 | 0.569 | 527 | none |

On Mixpeek, by family (hit@3): agent turn 0.94, task and modality 0.93, pairs 1.00, licence 0.89, stage choice 0.80,
size and CPU 0.67. Size and CPU is the weak family: the limit works when the caller passes `max_size_mb`, and words
alone ("runs on CPU") match many cards.

Mixpeek returns 527 tokens where minipeek returns 300 for the same three records: it re-attaches document fields to a
json_transform's output (reported to Mixpeek's team).

## 12-08: more questions, plain words for stages

With six held-out size and CPU questions, one miss moved that family by 0.17. The set grew to 240 questions, and the
climb ran again. Two card changes came from tuning misses only: every stage card now carries a line of the words a
caller uses for its job (`STAGE_WORDS` in `catalog.py`: "one hit per product", "per day", "second pass"), and every
licence reads "licensed" beside "license". Dropping the limits text from the card was tried and lost on tuning (hit@3
0.844 against 0.885), so it stays.

Picked on Mixpeek's tuning scores: the whole card plus a quarter-weight task arm (tuning hit@3 0.922 against 0.902 for
the card alone), with a `commercial_only` filter. On Mixpeek, held-out third (87 questions): hit@3 0.920, MRR 0.816,
F2@5 0.603, 530 tokens a turn, no model. By family: agent turn 1.00, stage choice 0.95, task and modality 0.93, pairs
0.89, size and CPU 0.86, licence 0.85. Same top result locally and on Mixpeek on 94% of the 240 questions.

## 12-08, later: graded on real use

The 240 questions above are synthetic, and the truth for three families (task and modality, size and CPU, licence)
is computed from the same card facets the retriever searches. So those scores are partly circular: a card that
states its licence answers a licence question about itself. They show the retriever reads the cards well, but not
that it helps the agent that uses it.

**Real-use questions.** Every explore run looks the registry up once, and since 12-08 it logs the lookup, the models
its winning decomposition ran, and whether that beat round 0 (`registry.picked`). `use_evals.py` turns the 42
matrix runs on record into questions. The 23 that won give 17 questions (family `use`): 11 model lookups and 6
stage lookups. The right answers are the models and stages each winning run used. Everything is in
`use_lookups.jsonl`, won or lost.

**What the lookups showed.** Explore used to send its goal alone ("find the page of a report that answers a
question (images)"). Those words read like a job for a stage or an LLM, and the listing answered with cross_compare,
classify and Gemini on 6 of 11 lookups. Explore now asks for what it needs, in two calls:
`embedding model to search images: <goal>` with `kind=model`, and the goal with `kind=stage`. Cards now say "texts"
and "audios" as well as "text" and "audio", since those are the kind names explore sends.

**Climb.** Both sets are climbed together (`apart_families: ["use"]`). A move must gain 0.005 on one set without
losing hit@3 on the other, and the climb stops when no move does that on either set. The pick between finalists on
Mixpeek follows the same rule. With pooled scores, the task-arm finalist would have won by trading 2 real-use misses
for 3 synthetic hits. Every filter the listing promises stays in the retriever, including `commercial_only`, which
scored the same with or without.

**On Mixpeek** (`confirm.json`):

| | hit@3 | MRR | F2@5 | tokens a turn |
|---|---|---|---|---|
| synthetic, held-out (87) | 0.920 | 0.829 | 0.555 | 869 |
| real use, all 17 | 0.529 | 0.440 | 0.382 | 908 |
| real use, held-out (4) | 0.50 | | | |

Read the real-use row as in-sample. Only 4 of the 17 questions fall in the held-out third, and the query wording
and card words came from reading misses on the other 13. Model lookups are the strong part (8 of 11 in the top
three locally). The 6 stage questions ask whether rerank comes back for a goal, and rerank won on some runs of a
goal and not on others, so that truth is weak.

Compared with this morning's version, synthetic hit@3 is unchanged and MRR is up (0.816 to 0.829). F2@5 is down
(0.603 to 0.555) and tokens are up (530 to 869), because the winner returns five results instead of three. The
three-result cut tied on hit@3 and lost F2@5 on real use. Explore reads up to eight models from a lookup, so the
fuller answer is the one kept. No model runs at ingest or at query time.

Freshness is in `FRESHNESS.md`. Since 12-08 the cards are derived in Mixpeek's catalog build
(`server/shared/inference/catalog/cards.py`; `_cards.py` here is a copy), served flat by the discovery API, and
carried into the listing by two `http_api` bucket syncs. `no_inference.py` checks that nothing on that path runs a
model, live included.

## 12-08: SQL on the same cards

Mixpeek's direction, 12-08: compare a SQL connector on the same collections against the listing. `sql_compare.py` runs
every arm over the same 135 cards with the listing's filters (runnable always; kind, max_size_mb and
commercial_only when a question passes them), takes the top 5 as the listing's short record, and scores them with
minipeek's scorer. No model runs in any arm. Results in `sql_compare.json`.

- **LIKE**: a card scores one point for each of the query's words it contains (`card ILIKE '%word%'`, stopwords
  dropped).
- **SQL BM25**: BM25 written in plain SQL (tokenize, tf, df, idf), so it needs no extension.
- **fts**: DuckDB's full-text extension (`match_bm25`, Porter stemming, English stopwords).

Mixpeek's SQL over collections (`POST /v1/namespaces/mixpeek-operations/sql`) runs the LIKE and SQL BM25
statements on the live collection `model_registry_cards`. It gave the same scores as DuckDB on this machine for both.
It refuses extension loading, so fts runs locally only. Latency on Mixpeek includes the round trip from this machine.

| arm | set | hit@3 | MRR | F1@5 | F2@5 | p50 ms | tokens |
|---|---|---|---|---|---|---|---|
| BM25 listing, on Mixpeek | synthetic held-out (87) | 0.919 | 0.829 | 0.405 | 0.555 | 1,953 | 869 |
| | synthetic all (240) | 0.908 | 0.804 | 0.395 | 0.543 | | 873 |
| | real use (17) | 0.529 | 0.440 | 0.287 | 0.382 | | 908 |
| BM25 listing, local | synthetic held-out | 0.919 | 0.833 | 0.408 | 0.558 | 3.8 | 478 |
| | synthetic all | 0.904 | 0.808 | 0.398 | 0.548 | | 484 |
| | real use | 0.471 | 0.397 | 0.219 | 0.282 | | 515 |
| SQL LIKE, on Mixpeek | synthetic held-out | 0.816 | 0.741 | 0.373 | 0.502 | 523 | 479 |
| | synthetic all | 0.854 | 0.787 | 0.385 | 0.520 | | 485 |
| | real use | 0.529 | 0.378 | 0.189 | 0.270 | | 479 |
| SQL BM25, on Mixpeek | synthetic held-out | 0.908 | 0.812 | 0.400 | 0.546 | 576 | 483 |
| | synthetic all | 0.904 | 0.818 | 0.412 | 0.564 | | 490 |
| | real use | 0.412 | 0.240 | 0.233 | 0.303 | | 462 |
| DuckDB fts, local | synthetic held-out | 0.954 | 0.844 | 0.441 | 0.593 | 11.3 | 477 |
| | synthetic all | 0.942 | 0.851 | 0.435 | 0.588 | | 483 |
| | real use | 0.353 | 0.349 | 0.268 | 0.379 | | 499 |

Local DuckDB LIKE and SQL BM25 match their Mixpeek rows (p50 4.8 and 9.5 ms here). The listing on Mixpeek
returns about 870 tokens for the same five records because it re-attaches document fields to the
json_transform's output; SQL returns only the columns the statement selects.

What the table says:

- On real use, the BM25 listing on Mixpeek is best or tied on every column. LIKE ties its hit@3 (0.529) and is
  lower on MRR, F1 and F2. The two BM25 variants written in SQL are lower again, and fts is the lowest (0.353).
- On the synthetic set, fts is ahead (held-out hit@3 0.954 against 0.919). Its stemming matches "embedders" to
  "embedder". Those synthetic questions share the cards' own words (see "graded on real use" above), and fts was
  not climbed against them, so the gain may not carry to agents. Stemming the card text is worth a climb round.
- SQL on Mixpeek answers in about a quarter of the listing's time (523 ms against 1,953 ms p50) with about half
  the tokens.

**Recommendation.** Agents looking for a model or stage by goal should keep using the listing
(`mixpeek-models`, `minipeek registry find`). It scores best on the lookups agents actually made, and it needs no
key. SQL fits an agent that already holds an org key for the namespace and asks a question with an exact answer:
every Apache-licensed model under 500 MB, or how many stages are in each category. There, `WHERE` and
`GROUP BY` are exact and ranking doesn't matter. SQL can't replace the listing for keyless callers: the SQL
endpoint takes organization and user keys only and refuses end-user tokens.

## 12-15: extractors, how to use each result, one card per family

The listing now also answers which feature extractor fits a job, and each result says how to use it. Cards come from
Mixpeek's catalog (`cards.py`, copied here as `minipeek/_cards.py`): 99 models, 38 stages and 15 extractors, each
with `use` (the smallest manifest or retriever snippet, as a JSON object), `local` (how minipeek runs it: yes,
stand_in, needs_key or no), `task`, `family` and `variants`. They land in `model_registry_cards_v2` (`cards_v2.json`)
through three http_api syncs (`native_sync.json`).

The retriever (`registry_search.stages.json`, applied by `registry_search_patch.py`) keeps its two BM25 legs fused by
RRF, curated cards and listed harvested models, then adds an optional `local` filter and keeps one result per model
family, naming the others in `variants`. A single leg over both collections with a `listed` filter was tried on the
live listing and dropped: curated cards fell out of the top 5 on whole lookups, and some lookups came back with three
results. Every field a short record had before is still returned, under the same name and type.

Scored with Mixpeek's `registry_eval.json` (40 questions, 14 of them about extractors) on the live listing, no key:

| | recall@1 | recall@3 | recall@5 | extractor recall@5 | search_ms p50 |
|---|---|---|---|---|---|
| before (12-15 morning) | 0.575 | 0.625 | 0.637 | 0.107 | 3,225 |
| one leg, tried and dropped | 0.875 | 1.000 | 0.988 | 1.000 | 2,816 |
| two legs, live | 0.825 | 0.975 | 0.988 | 1.000 | 3,104 |

The same pass wrote these questions and the extractor words in the cards, so read the scores as in-sample. `contract_check.py`
passes against a snapshot taken before the change; it now counts a curated card folded into its family's returned
card (named in `variants`) as still found. `no_inference.py` passes live.

On minipeek's own question set (`../evals.json`), run the same day against the configuration before and after (both
through Mixpeek's ad hoc retriever execute, minipeek's scorer), the change costs a little:

| | synthetic held-out hit@3 | MRR | F2@5 | real use hit@3 (17) | tokens a turn |
|---|---|---|---|---|---|
| before | 0.908 | 0.807 | 0.542 | 0.471 | 864 |
| after | 0.862 | 0.768 | 0.496 | 0.471 | 1,109 |

Of the 240 synthetic questions, 8 lost a hit in the top 3 and 4 gained one. Half the losses are questions sent with no
`kind` that now get an extractor card above the model or stage the question names ("search audio clips by a text
description of the sound" finds `audio_fingerprint_extractor` before `clap-htsat-tiny`). Explore sends `kind` on both
of its lookups, so it does not meet this; a caller that wants models only should pass `kind: model`. Tokens grew with
the `use` snippet on every record.

Known gaps: BM25 here does not stem, so "reranks" does not find the rerank stage (the card says "rerank"); harvested
models carry no `local`, so `local: yes` leaves them out although minipeek runs their ONNX runtime.

## 12-15, later: second iteration, measured and held back

Mixpeek's catalog changed the cards (`_cards.py` and `cards.jsonl` here follow it): an extractor card's searched text
is its name, job words, inputs and where it runs, so the names of the models it wraps no longer pull it into model
lookups; API models have their own family; task words carry their word forms, so "reranks" finds the rerank stage.
A candidate retriever went with it: the harvest leg at weight 0.98, `local: yes` that also keeps harvested models
whose ONNX runtime minipeek runs, and a short record that leaves out `task`, `use`, `local` and `variants` when empty.

Measured on Mixpeek, minipeek's 257 questions split into a tuning half and a test half (seed 20261215), synthetic
questions, minipeek's scorer:

| | tuning hit@3 | test hit@3 | test MRR | real use hit@3 (17) | tokens a turn |
|---|---|---|---|---|---|
| before 12-15 (live then) | 0.892 | 0.892 | | 0.471 | |
| first iteration (live) | 0.867 | 0.883 | 0.739 | 0.471 | 1,113 |
| candidate | 0.875 | 0.900 | 0.776 | 0.471 | 1,089 |

On the 40-question guard the candidate scored recall@5 0.988 and extractor recall@5 1.0. It stayed live for a few
minutes and was rolled back: `contract_check.py` failed on one lookup. For "transcribe speech audio",
`whisper-large-v3-turbo`, now its own family apart from the API `whisper-1`, took the fifth place of
`qwen3-embedding-0-6b`, a text embedder. The answer is better, and the check counts it as a loss because it only
excuses a curated card outranked by a harvested one. Whether to widen that rule is left to the owner. The listing
still runs the first iteration's configuration (`registry_search.stages.json`).

## Confirmed on Mixpeek

`confirm.json`: every question run on minipeek and on Mixpeek with the same inputs. Same top result on 94% (225 of
240), same top three on 82%; the differences are near-ties BM25 orders differently. `models_used` of the manifest
Mixpeek was given: none. `publish.py` pushes (with `minipeek.push.push_manifest`) and confirms; `sync.py` keeps the
cards current from the discovery API and the evidence bucket.

## Rerun

```bash
MIXPEEK_REGISTRY_KEY=... python3 registry/marketplace/writeback.py --mixpeek ~/Dev/mixpeek   # runs -> the catalog
python3 registry/marketplace/catalog.py              # cards (discovery's view=card once deployed; else derived here)
python3 registry/marketplace/make_evals.py           # the eval set
python3 registry/marketplace/use_evals.py MATRIX.json ...   # real-use questions from explore's logged lookups
python3 registry/marketplace/climb.py                # explore, models: none -> iterations.json, manifest.yaml
MIXPEEK_API_KEY=... python3 registry/marketplace/finalists.py --apply   # pick on Mixpeek's tuning scores
MIXPEEK_API_KEY=... python3 registry/marketplace/publish.py --no-seed   # push the configuration, confirm
MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py         # the http_api syncs that keep cards current
MIXPEEK_API_KEY=... python3 registry/marketplace/no_inference.py        # nothing on the path runs a model
python3 registry/marketplace/check.py                # the six steps
```
