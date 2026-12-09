# minipeek as Mixpeek's parity twin

Ethan, 12-08 18:23: "test every exhaustive functionality that we claim in mixpeek entirely via minipeek and iterate
continue iterating until its fast af and btw minipeek should also be parity of mixpeek (minus the infra stuff/ray) so
we should use it for cicd and tweaking fast/improving/finding bugs". And 18:20: "minipeek should just be a minimal
mixpeek for fast iteration".

## The goal, formal (Ethan, 12-08 ~19:50)

minipeek is Mixpeek core: minimal, the staging tier for CI/CD, and open source. It runs the full lifecycle (decomposition,
clustering, promotion of clusters to taxonomies, multi-stage retrieval, training a student from a teacher as in the
mxp-presales case, generalised), on miniature versions of Mixpeek's infrastructure: miniray, a mini MVS shard and a mini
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

## Where it sits (Ethan, 12-08 18:49)

minipeek is the staging tier: every change is built and tested there first, locally and fast. Mixpeek cloud is the
canary, then production. mixpeek-cicd owns the CI wiring and the rollout gates (asked 12-08 18:50); minipeek's side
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
| 12-08 late | 62/418 | dev_e2e_test passes namespace, bucket, upload, collection, batch + task polling, documents, retriever create and execute (5 results); fails at replay (`/v1/events` resource.executed) | about 1 min (20 objects, hash embeddings) | gaps fixed: /healthz, /v1/tasks, REST stage `config`, legacy query `text` |

## Direction (Ethan, 12-08 19:02-19:05): Mixpeek's own code plus miniray

"Create a mini version of ray that is tested against the methods we use and bake that into minipeek ... the full
minipeek code is parity with mixpeek cloud and the only difference is really miniray". Mixpeek uses a narrow Ray
slice (measured 12-08): core `remote/get/put/wait`, named actors, `kill/cancel`, resource and context queries (about
15 functions); Serve `deployment/run/get_app_handle/batch/status`; Data `from_items/from_pandas/read_parquet`, custom
datasources and datasinks, `map/map_batches` (with `ActorPoolStrategy`), `filter/materialize/take_all`. Plan:

1. miniray: the same import surface, in process (threads), with one contract test suite of exactly those calls that
   runs against real Ray in Mixpeek's CI and against miniray here.
2. Spike: run Mixpeek's real text_extractor and one retriever stage under miniray inside minipeek; list everything
   else they import (Mongo, Redis, object storage, settings). That list decides how much of the hand-written
   minipeek is replaced by Mixpeek's code.

## Known divergences (minipeek vs Mixpeek Cloud), each closed by the shared core or named here until it is

| found | what | minipeek | Cloud | closes when |
|---|---|---|---|---|
| 12-08 | taxonomy matching | runs the taxonomy's whole retriever (stages, fusion, rerank) | one vector search on one index (engine/taxonomies/services.py) | Ethan decides whether Cloud runs the retriever (asked via mxp-presales, Primis flag); minipeek warns on apply meanwhile |
| 12-08 | stages, manifest, extractors | minipeek's own implementations | Mixpeek's | the shared core replaces them (DESIGN.md steps 4-6) |
| 12-08 | training (teacher to student) | minipeek.train | weight training only (fusion, rerank blend) | the training kinds move into the core and Mixpeek's auto-evaluation dispatch |
| 12-08 | rerankers | any local ONNX cross-encoder by inference_name | served rerankers only; relevance_criteria read by decision models only | a model is served on Cloud (backend) |
| 12-08 | vector index names in .mvs | named after the model output (`multilingual_e5_large_instruct_v1`) | named after the extractor (`text_extractor_v1_embedding`) | the shared extractors name them alike; `load_mvs` maps a single index meanwhile |
| 12-08 | collection export names | export writes the namespace manifest beside the data | the export named its folder by collection id only | fixed in Mixpeek (exists.json carries collection_name), landing 12-08 |

