# minipeek and Mixpeek Cloud

## What minipeek is for (12-21, replaces the 12-08 parity goal)

minipeek is where a person or an agent finds the best, most accurate or cheapest extractor for a task: try, measure,
compare, confirm on held-out files, then publish to Mixpeek's registry, private or public. Matching Mixpeek's API is
no longer a goal, and minipeek may have routes, commands and pages Mixpeek has not. What it must keep:

1. minipeek exports a manifest whose extractors are named by their registry entry, and that manifest applies and runs
   as a namespace on Mixpeek Cloud unchanged.
2. Every collection and index is in the .mvs format.
3. The shared file and scoring cases pass on both sides.

A capability minipeek runs that Cloud lacks is a Cloud gap: file it with Mixpeek's team as a dated requirement, and
keep the capability in the manifest. The rest of this page records the parity work up to 12-21. Its measurements still
say where the two sides differ, and its goal and its rule against new routes no longer apply.

## The earlier goal (12-08)

minipeek is Mixpeek core: minimal, the staging tier for CI/CD, and open source. It runs the full lifecycle (decomposition,
clustering, promotion of clusters to taxonomies, multi-stage retrieval, training a student from a teacher as in
Mixpeek's training spec, generalised), on miniature versions of Mixpeek's infrastructure: miniray, a mini MVS shard and a mini
control plane (Mongo, Redis, Celery stand-ins). It keeps full parity with the API contracts Mixpeek Cloud and minipeek
share, and exported data moves between the two with an integrity guarantee.

Measured on `docs/scoreboard.json`, read by `scripts/parity_goal.py`, until each shows diminishing returns:

| axis | measured as |
|---|---|
| parity (API contract) | in-scope routes served; Mixpeek's e2e scripts passing against minipeek |
| capability (lifecycle) | lifecycle stages passing in one recorded run: ingest, decompose (explore), cluster, promote to taxonomy, multi-stage retrieve, train (teacher to student, gated), export .mvs and Parquet, import into Mixpeek Cloud, verify |
| integrity | .mvs and Parquet round trips (minipeek to Cloud, Cloud to minipeek): every document, field and vector checksum equal |
| speed of iteration | seconds per explore variant; cold start; import time |
| speed of creation | seconds from a new registry model to it being tried in a climb |
| performance | indexing texts/s; query p50/p95; model load times |
| decomposition | held-out score of the winner on fixed sets |
| resource use | idle and peak RSS; dependency count |
| complexity | minipeek-only lines of code (falls as Mixpeek's core replaces it); core dependencies |

## Where it sits (12-08)

minipeek is the staging tier: every change is built and tested there first, locally and fast. Mixpeek cloud is the
canary, then production. Mixpeek's CI owners own the CI wiring and the rollout gates (asked 12-08); minipeek's side
(its gaps and its speed) stays here. No Ray, no services, nothing that is not needed to answer the same as Mixpeek.

## What parity means here

A Mixpeek client, test or agent pointed at minipeek gets the same product behaviour: the same routes, bodies,
resources, stages, manifests and stored data (MVS). Left out on purpose, because they are infrastructure rather than
product: Ray and Ray Serve scaling, GPUs, billing and usage metering, organizations, users, keys, secrets, audit,
support, notifications, onboarding, data-subject requests and namespace migrations. Models run locally (ONNX) in place
of Ray Serve; a model with no local export is named in the gap list, never faked silently.

## How it is measured (`scripts/parity_check.py`)

1. **Routes.** Every operation in Mixpeek's `server/openapi.json`, by tag, scoped below. A route counts when
   minipeek serves the same method and path.
2. **Mixpeek's own end-to-end tests, run against minipeek.** Mixpeek's product e2e scripts (`server/scripts/e2e/`)
   take a base URL. Pointed at a minipeek server they test Mixpeek's claims with Mixpeek's code, so a pass is parity
   by Mixpeek's own definition, and a failure is either a minipeek gap or a Mixpeek bug found in seconds.
3. **Speed.** Wall time of the whole conformance run, which is the number that makes it usable in CI.

The checker prints one JSON line: `{"routes": "a/b", "e2e": "c/d", "seconds": s}`.

## Scope by tag

In scope (product): Buckets, Bucket Objects, Bucket Batches, Bucket Uploads, Bucket Syncs (local file and http_api
providers), Batches, Collections, Collection Documents, Collection Schema, Collection Taxonomies, Collection
Lifecycle, Documents, BYO Documents, Document Lineage, Features, Feature Search, Feature Extractors, Extractors,
Namespace Extractors, Namespaces, Namespace Snapshots, Namespace Clone, Manifest, Retrievers, Retriever Stages, Adhoc
Retrievers, Retriever Evaluations, Retriever Benchmarks, Retriever Interactions, Annotations, Taxonomies, Taxonomy
Analytics, Clusters, Cluster Executions, Cluster Triggers, Triggers, Alerts, Webhooks, Events, Discovery, Models,
Custom Models, Inference, Templates, Public Templates API, Marketplace, Published Retrievers, Public Retriever API,
Agent Sessions, Tasks, Resource Search, Source Adapter, Analytics (over the namespace's own mxp_ collections).

Out of scope (infrastructure or account): Organization *, Account, Authentication, Signup, Onboarding, Quickstart,
Pricing, Support, Notifications, Public Notifications API, Data Subject Access Requests, Namespace Migrations,
Extractor Publishing, Public Extractor Marketplace, Apps, Public Apps API, Scaffold Templates, Health (one route is
served), Retriever API Keys.

## State

| date | routes in scope | Mixpeek e2e passing | conformance run | note |
|---|---|---|---|---|
| 12-08 | 58/418 | dev_e2e_test: 0 steps | - | starting point |
| 12-08 night | 66/418 | dev_e2e_test: PASS, every leg (upload, batch, documents, retriever, replay, clustering, measurement contract) | 70 s at 100 objects, real MiniLM | added /v1/events, ad hoc execute, GET /v1/clusters/{id} |
| 12-08 late | 62/418 | dev_e2e_test passes namespace, bucket, upload, collection, batch + task polling, documents, retriever create and execute (5 results); fails at replay (`/v1/events` resource.executed) | about 1 min (20 objects, hash embeddings) | gaps fixed: /healthz, /v1/tasks, REST stage `config`, legacy query `text` |

## Direction (12-08): Mixpeek's own code plus miniray

Build a mini version of Ray, tested against the methods Mixpeek uses, into minipeek, so the full minipeek code is at
parity with Mixpeek Cloud and the only difference is miniray. Mixpeek uses a narrow Ray
slice (measured 12-08): core `remote/get/put/wait`, named actors, `kill/cancel`, resource and context queries (about
15 functions); Serve `deployment/run/get_app_handle/batch/status`; Data `from_items/from_pandas/read_parquet`, custom
datasources and datasinks, `map/map_batches` (with `ActorPoolStrategy`), `filter/materialize/take_all`. Plan:

1. miniray: the same import surface, in process (threads), with one contract test suite of exactly those calls that
   runs against real Ray in Mixpeek's CI and against miniray here.
2. Spike: run Mixpeek's real text_extractor and one retriever stage under miniray inside minipeek; list everything
   else they import (Mongo, Redis, object storage, settings). That list decides how much of the hand-written
   minipeek is replaced by Mixpeek's code.

## Goal closed (12-09)

Delivered: minipeek serves only Mixpeek's core API (86 routes, none invented, enforced); Mixpeek's staging CI runs
its four e2e scripts against minipeek, green 4/4 (required after 7 passing days); lifecycle proofs text
10/10, image 10/10, document 10/10, audio 9/10, video 9/10 (the misses are the registry offering no outside model);
.mvs and Parquet integrity verified both ways through Cloud; clusters -> taxonomies -> drift -> re-cluster as one
tested chain; miniray, the local VectorStoreProvider (34 of 47 methods) and Mixpeek's own stages run opt-in;
Mixpeek's training spec built and reproduced. Continuing under their owners: the speed axes' verdict from the
nightly scoreboard (scripts/overnight_scoreboard.sh); a customer's training run on Cloud; publishing the core
(Mixpeek's decision: not yet).

## Known divergences (minipeek vs Mixpeek Cloud), each closed by the shared core or named here until it is

| found | what | minipeek | Cloud | closes when |
|---|---|---|---|---|
| 12-15 | MiniLM text layers (`embedding_model: all_minilm_l6_v2_v1`) | extracts and queries with MiniLM | accepted by validate and apply, then the seed batch fails (the batch path embeds text with E5 only) and a text query answers degraded with no results (MiniLM is not served in real time); discovery lists the model as served | Mixpeek embeds with the collection's model in batch and serves it at query time, or refuses it at validate. Until then `minipeek push` names both before sending (contract/embeddings.json `cloud_batch_extract`, `cloud_realtime_query`), and `--documents` carries the vectors |
| 12-08, corrected 12-09 | taxonomy matching | runs the taxonomy's whole retriever | WITHDRAWN: Cloud runs it too, since 2026-10-01 (ff1c41b2502, run_retriever_config); measured 12-09 on Cloud, a flat taxonomy whose retriever is feature_search then rerank stores the reranker's order. Both store a match's `score`; a rerank stage writes its score to `score_field` (default scores.rerank, the same on both), so set score_field: score to store the reranker's score (Cloud measured: 0.618/0.247/0.00002 stored, equal to the retriever run directly) | none (the apply-time warning claiming otherwise was removed) |
| 12-08 | stages, manifest, extractors | minipeek's own implementations | Mixpeek's | the shared core replaces them (DESIGN.md steps 4-6) |
| 12-08 | training (teacher to student) | minipeek.train | weight training only (fusion, rerank blend) | the training kinds move into the core and Mixpeek's auto-evaluation dispatch |
| 12-08 | rerankers | any local ONNX cross-encoder by inference_name | served rerankers only; relevance_criteria read by decision models only | a model is served on Cloud |
| 12-08 | vector index names in .mvs | named after the model output (`multilingual_e5_large_instruct_v1`) | named after the extractor (`text_extractor_v1_embedding`) | the shared extractors name them alike; `load_mvs` maps a single index meanwhile |
| 12-08 | collection export names | export writes the namespace manifest beside the data | the export named its folder by collection id only | fixed in Mixpeek (exists.json carries collection_name), landing 12-08 |
| 12-08 | cluster triggers: cron and interval | due triggers fire at the next batch completion (no scheduler process) | a scheduler fires them on time | minipeek gets a scheduler, or stays: staging runs are driven by batches |
| 12-10 | trigger actions | cluster, taxonomy_enrichment, retriever_execution | also batch_rerun, collection_trigger, alert_evaluation | refused by name in minipeek; add when a lifecycle needs one |
| 12-10, closed 12-11 | inline-label taxonomy | expanded at parse into the same `<taxonomy>-labels` bucket and collection, `<taxonomy>-lookup` retriever and seed (minipeek/taxonomy_labels.py, a port of Mixpeek's) | the same | closed; minipeek reads which features embed text from its own extractors instead of Mixpeek's registry |
| 12-10 | trigger export | a taxonomy_enrichment trigger exports `collection: <name>` | Cloud exports `collection_id: col_...` (a Mixpeek bug, filed with Mixpeek's team) | Cloud's exporter converts it to a name |
| 12-08, closed 12-10 | taxonomy drift (js_divergence) | evaluated: the label distribution of the last 168 h of assignments (recorded by apply_taxonomy) against the baseline, re-enriching through /v1/triggers (minipeek/triggers.py) | the same, from ClickHouse taxonomy_events | closed (025da72); volume() and js_divergence() are tested equal to Mixpeek's own functions |
| 12-09 | taxonomy names in a manifest | resolved to ids at creation (a bad name fails at apply) | the manifest path keeps names, and the engine then enriches zero documents | Cloud resolves names on apply (filed with Mixpeek's team) |
| 12-09 | seed order across taxonomies | seed batches index synchronously, in manifest order | a later seed's taxonomy can run before an earlier seed's collection is searchable, and nothing re-runs it | Cloud orders or re-runs; meanwhile seed the searched collections first |
| 12-09 | shared core in one process | minipeek's mvs-format `mvs` and Mixpeek's server `mvs` are both top-level packages; with the shared core on, Mixpeek's shadows minipeek's | one `mvs` | minipeek loads the mvs-format package under the name `mvs_format` (minipeek/fmt.py, 12-22), so the two coexist in one process; the shared core still runs in its own process under Mixpeek's venv. Closes fully when mvs-format ships `mvs_format` as its import name (asked of its owner 12-22) |
| 12-09 | manifest extractors[].source.huggingface: task, max_tokens, prompt (f8d5c2e, 12-09) | accepted: a Hub cross-encoder declared with task: score runs as a rerank model | Mixpeek's HuggingFaceSourceSpec has repo, revision, framework, token_secret and extra=forbid, so apply refuses these fields | Mixpeek's any-model-kind spec lands the fields on Mixpeek; minipeek renames to them then. Until then a manifest using them does not push |
| 12-21 | manifest revisions | each apply stores the next revision of every namespace it declares and answers `revisions`; diff takes `against_revision` | the same; the body is Mixpeek's parsed model, so its defaults are written out | closed; a diff here lists only fields the manifests write |
| 12-21 | publishing an extractor (`minipeek publish`) | sends `visibility` with the submission and uploads only when the answer repeats it | the field is not read yet | Mixpeek reads it |
| 12-21 | measures of an extractor's output (`minipeek measure`) | a command and a module, on no route | POST /v1/evaluations/score takes sets of strings with precision, recall, f1, f2 | Mixpeek takes the same measure names; until then a route here refuses them |
| 12-22 | a collection source's `join` (keys from a sibling collection cut from the same parent) and `gather` (a pieces collection folded back onto its file: `{by: root_object_id \| source_document_id, as, fields, order_by}`) | run, and kept by export | a collection reads one source row; neither field exists, so a manifest using them does not apply | Cloud's collection source takes the same fields (filed with backend 12-22) |
| 12-21 | a dataset's own held-out ids (`metadata.heldout_ids`) | tune and eval use them in place of the hash's third; ids the dataset lacks are refused | metadata is stored and not read | Mixpeek's builder reads the same key |

## Work state

Done, 12-08 (minipeek commits on main; Mixpeek commits landed on Mixpeek's main):

- scoreboard + goal checker (`scripts/scoreboard.py`, `scripts/parity_goal.py`)
- miniray + contract suite (8/8 on miniray and real Ray 2.49.2)
- design doc and spike in Mixpeek's repo
- Mixpeek: lazy torch/transformers on the E5 path (text path import 7.1 -> 3.9 s); collection .mvs export names its
  collection; cluster_label read on the on-demand and enrichment taxonomy paths
- local signals (interactions, annotations, simulated user, imports) as Mixpeek stores them
- training, local: judge grading, flag, distilled reranker, gate on human labels, runs in mxp_training_runs
- parity bar per the 12-08 rule: the listed Mixpeek e2e scripts pass (dev_e2e, edge_lineage, object_edges_traverse,
  counts_truth) and no invented route; route share reported only
- training to Mixpeek's training spec (docs/TRAINING.md): gated teachers, consensus, CV logistic flag deployed as
  json_transform plus score_threshold, read path on existing stages; acceptance within 1.5 points
- drift and re-clustering on Mixpeek's Cluster Triggers routes (event, conditional drift and volume, cosine_drift
  against the last run's centroids), fired in process after each batch
- shared core, design step 3 (storage port): minipeek/mvs_provider.py, a VectorStoreProvider over the .mvs store
  (namespaces, upsert, get_by_id/get_many as Points, update_payload, delete, delete_by_filter, count, search_dense,
  search_bm25, hybrid_search, scroll, facet). Mixpeek's own FeatureSearchStage through Mixpeek's MVSRetrieverAdapter
  runs on it with payload hydration (tests/test_mvs_provider.py, scripts/shared_core/). Filters accept the shard's
  field-keyed conditions; the adapter's scroll and get_points paths run on it too.
- shared core, design step 4 (stages), opt-in: minipeek/shared_core.py runs a stage through Mixpeek's own class
  (its registry, a SearchFlowState of minipeek's documents, the adapter over the local provider as clients).
  MINIPEEK_MIXPEEK_REPO=<checkout> MINIPEEK_SHARED_STAGES=<ids|all> routes those stages in retriever execute.
  scripts/shared_core/stage_parity.py runs each transform stage both ways: 10/10 equal after two fixes it found
  (deduplicate ignored Mixpeek's singular `field` alias; sort_attribute took `sort_field`/`sort_direction`, aliases
  Mixpeek does not have). Publishing the core so the open-source minipeek ships it: not yet (Mixpeek's decision, 12-09). The
  shared stages stay opt-in (MINIPEEK_MIXPEEK_REPO): staging CI uses Mixpeek's code, open-source minipeek its own.
- CI (12-09): Mixpeek's minipeek-staging job (schedules.yml, every 3 h, report-only until dev_e2e passes 7 days
  running) is green 4/4 from run 48265059928 (minipeek 6011577): dev_e2e 36 s, edge_lineage 8 s,
  object_edges_traverse 11 s, counts_truth 83 s. Getting there: the parity extra (bare installs had no ONNX models),
  models warmed before the timed scripts, a 75 s keep-alive (uvicorn's 5 s reset pooled clients on a slow host),
  and a 360 s batch timeout for one-thread CI.
- storage port (12-09): 34 of the protocol's 47 methods, each matched to Mixpeek's Python shard or Cloud's provider
  where one exists. The 13 left, by why:
  - Rust-only semantics, no Python reference to match (left rather than guessed): interval_join.
  - Cloud operations with no local meaning or a local equivalent already: promote_namespace, swap_aliases
    (blue-green aliases), archive (snapshot to object storage), get_namespace_config, get_catalog_entry.
  - Cloud stubs: get_field_schema (Cloud's provider returns []).
  - Stored-but-not-enforced here (a policy nothing local would apply): set/get_retention_policy.
  - Live feeds and standing queries (a server push loop): create/delete_standing_query, watch_changes.
  - join_search (cross-namespace join): next, if a product path reaches it.
  Product code that reaches the provider (checked 12-09): FeatureSearchStage through the adapter (search_dense,
  get_many, scroll, get_points), the MaxSim sort (search_multi by point id), both run on this provider unchanged.
- integrity: digests, .mvs/Parquet round trips, minipeek -> Cloud -> minipeek verified (docs/integrity-roundtrip-2026-12-08.json)
- lifecycle: clusters -> taxonomies (Mixpeek's output collection + flat taxonomy over centroids); flat taxonomy
  materialisation; text lifecycle proof 8/8 (docs/lifecycle-proof-text-2026-12-08.json)
- Mixpeek dev e2e against minipeek through retriever execute (fails at /v1/events replay)

Queue, in order:

1. Local `VectorStoreProvider` (Mixpeek's `mvs.protocol`, core methods) over minipeek's store, so Mixpeek's stages run
   in minipeek (design step 3); then stages behind a flag (step 4), proven by Mixpeek's e2e.
2. Done 12-08: dev_e2e_test passes against minipeek end to end (100 objects, MiniLM, replay and clustering, 70 s).
   Next: add Mixpeek's next product e2e scripts to `parity_check.E2E` one by one.
3. Lifecycle proofs for image, video, audio and document sets (scripts/lifecycle_proof.py, with integrity stages),
   smaller sets so a Cloud push takes minutes.
4. Drift: new samples against a cluster run's centroids, re-cluster when they drift, taxonomy version bump.
5. Speed/resources iteration from the scoreboard: server import (FastAPI 1.9 s), model loads are disk-bound (2.2 GB E5
   cold; ORT optimisation level is not the lever, measured 12-08), explore seconds per variant (20 s).
6. Training kinds into Mixpeek's auto-evaluation dispatch (after the core moves); a served Qwen3 reranker and taxonomy
   matching through the retriever await Mixpeek's decision (asked 12-08).
7. CI: Mixpeek's CI owners wire parity_check (asked 12-08).

## Training lifecycle (12-09; the training spec's lifecycle contract R1-R9)

Done: R4 + R5, miniray ray.train and ray.tune, one contract for miniray and Ray (79ecbbe). Inputs for what is next:
- R1/R3 (Mixpeek 513a17e): freeze with POST /v1/retrievers/evaluations/datasets {dataset_name, from_annotations:
  {as_of, retriever_id, relevant_labels, source_field, reviewed_only, sources, min_sources, or_reviewed}}; cite
  dataset_id (immutable). Eval truth = {reviewed_only: true}; train set = {source_field: "metadata.provenance.author",
  sources: [model ids], or_reviewed: true}. train.teach() must write per Mixpeek's annotation label rules:
  metadata.provenance.author = model id, never metadata.reviewed, label not_relevant (not "irrelevant"), retriever_id
  set, and one annotation per query with label no_answer for "none fit". Read the human set by dataset_id, and gate
  through POST /v1/retrievers/{id}/evaluations with candidates, not train.contract().
- Test data (local only): a customer's labels as annotations in that shape, frozen as a human dataset and a
  teacher dataset.
  Teachers are Opus and Fable only.
- R6: score with pass_rate_at_1 and evaluation_config.unjudged "false" (exclude reads 95.5% where the truth is 91.0%).
  G10 closes with existing options: end the result list with document_enrich strategy "replace", fields_to_merge
  [document_id, <key field>, title]; check that Cloud's replace keeps document_id.

## API coverage for an app's whole backend (12-10)

The goal: an app runs entirely on minipeek and moves to cloud by swapping only the host and API key, with
any manifest and any models. On 12-10
minipeek serves 115 of Mixpeek's 564 operations, every one of them present in cloud. Every route below is in
Mixpeek's openapi.json; minipeek invents none. Committed dates:

- 12-12, done 12-10: matrix/results.md rebuilt around API coverage, generated by scripts/api_coverage.py.
- 12-13: the Library. Lineage, objects/{o}/decomposition-tree, the documents group, document bulk edit, PATCH
  collections, aggregate, distinct, schema/validate. Also the call recorder.
- 12-15: Intake. The batches set and objects list and delete, async the cloud way (a task, finished later).
- 12-16: manifest validate/diff/export/generate/lint; taxonomies; retriever executions, execute/batch,
  execute/explain, typeahead; namespaces PUT, clone, snapshots.
- 12-17: bucket syncs, jobs, metrics, source-adapter/status. Replay on cloud with field-by-field comparison.
- 12-18: record and replay in CI on an app's manifest.
- From 12-19: tier 2 (models, extractors, agents).
- 12-19: a video_compose plugin (join ordered pieces as a playlist, a copy or a re-encode) and llm_enrich's
  scope: all on the plugin path, from Mixpeek's query-time creation design (12-10).

## A demo's methods, run from its manifest (12-10; models are free in minipeek)

| capability | manifest form | minipeek | Cloud |
|---|---|---|---|
| Hub image embedders (CLIP, SigLIP, SigLIP2), with text-tower queries | `extractors: - {name, version, source: {huggingface: {repo, task: image-embedding}}}`, then the collection's `feature_extractor_name` | yes (transformers, get_image_features / get_text_features; SigLIP text padded to 64) | Cloud has it in its own form: `{framework: transformers, revision: <sha>}` runs under image_extractor (extends_for_source), and minipeek accepts that form too |
| face_identity_extractor (SCRFD + ArcFace r100, 512-d per face) | the collection's `feature_extractor_name: face_identity_extractor`, parameters as Cloud's (detection_threshold, min_face_size, max_faces_per_image, output_mode) | yes (insightface antelopev2, det_size 640; documents as Cloud's) | Cloud has it; divergence: minipeek runs scrfd_10g for every `detection_model` value (Cloud defaults to scrfd_2.5g) |
| a video as its visually distinct frames | `image_extractor` with a video at its `image` input | yes (one sample a second, dHash distinct within 5 bits, at most 1000 frames from the first hour; each document has chunk_index, start_time, end_time and a thumbnail) | Cloud has it |
| image tiles, as Cloud's `tile_grid` | `image_extractor` with `parameters: {tile_grid: {cols, rows, include_full_frame}}` | yes (Cloud's geometry: non-overlapping crops, JPEG q85 at 448 px, tile 0 the full frame at 640 px; tile_index and frame_key) | Cloud has it |
| overlapping regions for small objects (logos): a 3x3 grid of half-size crops at quarter steps plus the whole image | `image_extractor` (or a declared Hub image extractor) with `parameters: {regions: {grid: 3, size: 0.5, quality: 90, include_whole: true}}` | yes (one document per crop, with region and region_box) | gap: Cloud's tile_grid crops do not overlap and are 1/cols of the side |
| an LLM verify step over candidates, on a local model | `llm_filter` with `provider: mlx`, `model_name`, `criteria` (the system prompt) and `batch: true`, `candidate_template`, `user_template`, `id_field`, `max_tokens` | yes (mlx-lm; one call per query, the ids it names kept) | gap: Cloud's llm_filter judges each document with hosted providers; no local MLX model and no batch mode |
| audio_fingerprint_extractor (CLAP per segment) | the collection's `feature_extractor_name: audio_fingerprint_extractor`, Cloud's parameters (segment_duration_sec, segment_hop_sec, sample_rate, max_audio_length_sec), plus `model`, `chromaprint: true`, `chroma_cens: true` | yes (documents as Cloud's; the index is named from the model, Cloud's default laion__clap_htsat_tiny) | Cloud has it with CLAP htsat-tiny only; gap: choosing the CLAP model, and the chromaprint and CENS track features |
| matching a clip against recordings (reuse and cover detection) | an `audio_match` stage: `{query, method: clap, chromaprint or chroma, model, segment_duration_sec, segment_hop_sec, top_k}` | yes (one document per recording, best first) | gap: no stage scores a clip against a recording's segments or fingerprint |
| invisible watermarks (Adobe TrustMark, variant Q, BCH_SUPER) | decode: `image_extractor` with `parameters: {watermark: {model_type: Q, encoding: BCH_SUPER}}` writes `watermark {present, payload}` on each document; embed: `minipeek watermark embed IMAGE --payload BITS --out FILE` (no route) | yes (trustmark; a 32-bit payload comes back exactly, a clean image reads absent; BCH_SUPER pads the payload to 40 data bits) | gap: Cloud has no watermark decode or embed |

## Behaviour changes to match Cloud (12-10, found while serving a customer app's route families)

- **Taxonomy execute writes nothing.** `POST /v1/taxonomies/{t}/execute` (and Cloud's older
  `/v1/taxonomies/execute/{t}`) tests a taxonomy on 1 to 5 sample documents (`source_documents`, or the first five of
  `source_collection_id`) and answers `{stats, results, matches}`, as Cloud does. minipeek used to write the labels into
  `target_collection_id`. To label a collection, call `POST /v1/collections/{c}/apply-taxonomy {taxonomy_id}`.
- **Batch submit answers the batch as submitted**, not whatever its background run has made of it.
- **A new object is PENDING** until a batch processes it, then COMPLETED or FAILED.
- **Answers carry Cloud's keys**: each success answer is filled from Cloud's response model (`minipeek/fill.py`).
- **Explain estimates from minipeek's own facts.** `POST /v1/retrievers/{r}/execute/explain` answers Cloud's plan shape
  with inputs counted from the retriever's collections, outputs from each stage's top_k or limit, durations from its
  recent executions, and credits 0. Cloud estimates from its cost model, so these numbers differ by design.

## video_compose and llm_enrich's plugin path (Mixpeek's query-time creation design, 12-10)

| capability | manifest form | minipeek | Cloud |
|---|---|---|---|
| video_compose v1: join ordered pieces (clip files or time ranges) at playlist, copy or reencode, one bill of materials | a collection's `feature_extractor_name: video_compose` with `input_mappings: {pieces: <field>}` and `parameters: {level, width, height, fps}` | yes (compose.py from Mixpeek's prototype; video only, as the prototype) | planned in Mixpeek's engine |
| llm_enrich calling a plugin per candidate | `llm_enrich` with `feature_uri` | yes (built-in video_compose, or a declared Python plugin) | Cloud has it |
| llm_enrich `scope: all` (one call over the ordered working set) and `persist: <collection>` | `llm_enrich {feature_uri, scope: all, persist}` | yes | planned with the stages owner; ahead of Cloud until it lands |
- **Taxonomy step analytics rebuild events from documents.** Cloud logs each label assignment; minipeek keeps the
  latest assignment on each document, so a document relabelled in place keeps only its last step, and without a
  step_analytics timestamp field the document's own created or updated time stands in for the assignment time
  (`minipeek/taxonomy_analytics.py`).

## Lifecycle round trip on Cloud, 2026-12-11 (docs/lifecycle-roundtrip-2026-12-11.json)

`scripts/parity.py --manifest examples/lifecycle.manifest.yaml` against api.mixpeek.com (prefix mp-lifecycle-1210d2,
internal traffic, no Google keys). The 12-10 morning run's seed had been refused by the internal daily line; after
the 00:00 UTC reset it ran.

| leg | apply | queries (8, top 5, e5) | resources |
|---|---|---|---|
| manifest (minipeek's manifest applied on Cloud, seed extracted there) | 16 created, 0 failed, no seed resubmitted | 8 of 8 in the same order, max score diff 6e-7 | 3 of 13 differ (below) |
| documents (minipeek's documents pushed with their vectors) | 15 created | 8 of 8 same order, max diff 4e-7 | |
| mvs (the .mvs export imported) | 15 created, 7 commits, 88 KB | 8 of 8 same order, max diff 4e-7 | |
| back (Cloud's own export applied to minipeek) | 14 created | 8 of 8 same order, max diff 0 | the same 3 differ |

Triggers (cluster drift and growth, taxonomy drift, a nightly cron) round-trip in both directions with no
difference. The suspected Cloud bug, export leaving a taxonomy trigger's collection as an id, did not show.

**The 3 resource differences are Cloud's inline-label expansion.** Cloud turns a flat taxonomy with inline `labels`
into a `<taxonomy>-labels` bucket and collection, a `<taxonomy>-lookup` retriever and a seed of the labels, at
parse time (`shared/manifest/taxonomy_labels.py`). minipeek keeps the labels on the taxonomy and matches against
their vectors. Classification agrees, the resource lists don't. Closed 12-11: minipeek's apply, validate and diff now
expand the labels the same way (minipeek/taxonomy_labels.py), so the same manifest makes the same 14 resources on
both hosts.

The documents and mvs legs drop `root_object_id` and `source_object_id` from the pushed payloads (lineage fields
Cloud sets itself), as on 12-10.

Two minipeek bugs the run found and fixed before it could get this far: an exported seed carried object record
fields (status, last_batch_id, updated_at) that Cloud refuses (a064fad), and a re-applied manifest left triggers
on a recreated cluster's old id (2ea47b9). parity.py's back leg also missed Cloud's `namespace_name` export
parameter and compared nothing; fixed in this commit.
