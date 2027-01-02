# API coverage: minipeek against Mixpeek's whole API

Computed by `scripts/api_coverage.py` from Mixpeek's `server/openapi.json` and minipeek's `minipeek/contract/contract.json`; rerun it whenever either changes. The goal (12-10): an app's whole backend runs on minipeek and moves to Mixpeek Cloud by changing only the host and the API key, with any manifest and any models. Routes are counted, not behavior; same-behavior proof per route is the record-and-replay comparison (docs/PARITY.md).

minipeek serves **222 of Mixpeek's 591 operations**. Routes minipeek serves that Mixpeek lacks: **0**.

| tier | served / Mixpeek | what it is |
|---|---|---|
| core | 200 / 275 | what an app's whole backend needs; minipeek builds all of it |
| models | 8 / 47 | models, extractors and agents, after the core |
| cloud | 14 / 269 | account, billing and hosted features: cloud only, refused by name |

## By group

| group | tier | served / Mixpeek |
|---|---|---|
| Namespace Experiments | core | 0 / 9 |
| Namespace Manifest Lifecycle | core | 0 / 9 |
| Bucket Batches | core | 15 / 22 |
| Cluster Executions | core | 0 / 7 |
| Collections | core | 8 / 14 |
| Discovery | core | 0 / 6 |
| Alert Templates | core | 0 / 3 |
| BYO Documents | core | 2 / 5 |
| Collection Documents | core | 16 / 19 |
| Health | core | 1 / 4 |
| Retriever Evaluations | core | 7 / 10 |
| Batches | core | 2 / 4 |
| Bucket Uploads | core | 5 / 7 |
| Buckets | core | 5 / 7 |
| Clusters | core | 7 / 9 |
| Collection Lifecycle | core | 0 / 2 |
| Namespaces | core | 9 / 11 |
| Adhoc Retrievers | core | 2 / 3 |
| Collection Schema | core | 0 / 1 |
| Feature Search | core | 0 / 1 |
| Resource Search | core | 0 / 1 |
| Annotations | core | 9 / 9 |
| Bucket Objects | core | 10 / 10 |
| Bucket Syncs | core | 15 / 15 |
| Cluster Triggers | core | 8 / 8 |
| Collection Taxonomies | core | 1 / 1 |
| Document Lineage | core | 3 / 3 |
| Documents | core | 6 / 6 |
| Events | core | 1 / 1 |
| Inference | core | 1 / 1 |
| Manifest | core | 7 / 7 |
| Namespace Clone | core | 1 / 1 |
| Namespace Snapshots | core | 6 / 6 |
| Retriever Benchmarks | core | 4 / 4 |
| Retriever Interactions | core | 5 / 5 |
| Retriever Stages | core | 1 / 1 |
| Retrievers | core | 15 / 15 |
| Source Adapter | core | 2 / 2 |
| Tasks | core | 3 / 3 |
| Taxonomies | core | 13 / 13 |
| Triggers | core | 10 / 10 |
| Agent Sessions | models | 0 / 11 |
| Extractors | models | 0 / 7 |
| Models | models | 0 / 6 |
| Extractor Publishing | models | 0 / 5 |
| Public Extractor Marketplace | models | 0 / 5 |
| Feature Extractors | models | 0 / 2 |
| Namespace Extractors | models | 0 / 2 |
| Features | models | 0 / 1 |
| Custom Models | models | 8 / 8 |
| Analytics | cloud | 0 / 41 |
| Apps | cloud | 0 / 34 |
| Templates | cloud | 0 / 23 |
| Organization Billing | cloud | 0 / 22 |
| Alerts | cloud | 0 / 16 |
| Marketplace | cloud | 0 / 16 |
| Support | cloud | 0 / 14 |
| Notifications | cloud | 0 / 12 |
| Public Templates API | cloud | 0 / 8 |
| Published Retrievers | cloud | 0 / 8 |
| Public Retriever API | cloud | 0 / 7 |
| Organization API Keys | cloud | 0 / 5 |
| Organization Audit | cloud | 0 / 5 |
| Organization Users | cloud | 0 / 5 |
| Public Apps API | cloud | 0 / 5 |
| Webhooks | cloud | 0 / 5 |
| Organization Secrets | cloud | 0 / 4 |
| Data Subject Access Requests | cloud | 0 / 3 |
| Organization Usage | cloud | 0 / 3 |
| Organizations | cloud | 0 / 3 |
| Retriever API Keys | cloud | 0 / 3 |
| Scaffold Templates | cloud | 0 / 3 |
| Onboarding | cloud | 0 / 2 |
| Account | cloud | 0 / 1 |
| Authentication | cloud | 0 / 1 |
| Organization Infrastructure | cloud | 0 / 1 |
| Organization Targets | cloud | 0 / 1 |
| Pricing | cloud | 0 / 1 |
| Public Notifications API | cloud | 0 / 1 |
| Quickstart | cloud | 0 / 1 |
| Signup | cloud | 0 / 1 |
| Organization Connections | cloud | 8 / 8 |
| Taxonomy Analytics | cloud | 6 / 6 |

## Core routes not served yet

- **Namespace Experiments**: `GET /v1/namespaces/experiments/options`, `GET /v1/namespaces/{namespace_identifier}/experiments`, `GET /v1/namespaces/{namespace_identifier}/experiments/{experiment_id}`, `GET /v1/namespaces/{namespace_identifier}/experiments/{experiment_id}/labels`, `GET /v1/namespaces/{namespace_identifier}/extractor-updates`, `POST /v1/namespaces/{namespace_identifier}/experiments`, `POST /v1/namespaces/{namespace_identifier}/experiments/{experiment_id}/labels`, `POST /v1/namespaces/{namespace_identifier}/experiments/{experiment_id}/promote`, `POST /v1/namespaces/{namespace_identifier}/extractor-updates/retest`
- **Namespace Manifest Lifecycle**: `GET /v1/namespaces/{namespace_identifier}/manifest/approval`, `GET /v1/namespaces/{namespace_identifier}/manifest/proposals`, `GET /v1/namespaces/{namespace_identifier}/manifest/proposals/{proposal_id}`, `GET /v1/namespaces/{namespace_identifier}/manifest/revisions`, `POST /v1/namespaces/{namespace_identifier}/manifest/proposals`, `POST /v1/namespaces/{namespace_identifier}/manifest/proposals/{proposal_id}/approve`, `POST /v1/namespaces/{namespace_identifier}/manifest/proposals/{proposal_id}/reject`, `POST /v1/namespaces/{namespace_identifier}/manifest/rollback`, `PUT /v1/namespaces/{namespace_identifier}/manifest/approval`
- **Bucket Batches**: `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/audit`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/diagnose`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/logs`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/cancel`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/heal`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/jobs/{ray_job_id}/cancel`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/retry`
- **Cluster Executions**: `GET /v1/clusters/{cluster_id}/executions`, `GET /v1/clusters/{cluster_id}/executions/{run_id}`, `GET /v1/clusters/{cluster_id}/executions/{run_id}/export`, `PATCH /v1/clusters/{cluster_id}/executions/{run_id}/labels`, `PATCH /v1/clusters/{cluster_id}/executions/{run_id}/name`, `POST /v1/clusters/{cluster_id}/executions/list`, `POST /v1/clusters/{cluster_id}/executions/{run_id}/cancel`
- **Collections**: `GET /v1/collections/{collection_identifier}/features`, `GET /v1/collections/{collection_identifier}/reconciliation`, `POST /v1/collections/import/infer`, `POST /v1/collections/import/validate-mapping`, `POST /v1/collections/{collection_identifier}/export`, `POST /v1/collections/{collection_identifier}/import`
- **Discovery**: `GET /v1/discovery`, `GET /v1/discovery/extractors`, `GET /v1/discovery/models`, `GET /v1/discovery/models/{model_id}`, `GET /v1/discovery/schema`, `GET /v1/discovery/stages`
- **Alert Templates**: `GET /v1/templates/alerts`, `GET /v1/templates/alerts/{template_id}`, `POST /v1/templates/alerts/{template_id}/instantiate`
- **BYO Documents**: `GET /v1/namespaces/{namespace_id}/documents/{document_id}`, `POST /v1/namespaces/{namespace_id}/promote`, `POST /v1/namespaces/{namespace_id}/promote/validate`
- **Collection Documents**: `GET /v1/collections/{collection_identifier}/documents/{document_id}/diagnostics`, `GET /v1/collections/{collection_identifier}/documents/{document_id}/download`, `PATCH /v1/collections/{collection_identifier}/documents/{document_id}/acl`
- **Health**: `GET /v1/health/beat`, `GET /v1/health/deep`, `GET /v1/health/liveness`
- **Retriever Evaluations**: `DELETE /v1/retrievers/evaluations/datasets/{dataset_identifier}`, `GET /v1/evaluations`, `POST /v1/evaluations/score`
- **Batches**: `GET /v1/batches/queue`, `POST /v1/batches/{batch_id}/cancel`
- **Bucket Uploads**: `DELETE /v1/buckets/{bucket_identifier}/uploads/{upload_id}`, `POST /v1/buckets/{bucket_identifier}/uploads/list`
- **Buckets**: `PATCH /v1/buckets/{bucket_identifier}`, `PUT /v1/buckets/{bucket_identifier}`
- **Clusters**: `DELETE /v1/clusters/{cluster_id}`, `GET /v1/clusters/{cluster_id}/visualization`
- **Collection Lifecycle**: `GET /v1/collections/{collection_identifier}/lifecycle`, `PATCH /v1/collections/{collection_identifier}/lifecycle`
- **Namespaces**: `POST /v1/namespaces/{namespace_identifier}/ensure-indexes`, `POST /v1/namespaces/{namespace_identifier}/sql`
- **Adhoc Retrievers**: `GET /v1/retrievers/executions/{execution_id}`
- **Collection Schema**: `POST /v1/collections/{collection_id}/sync-schema`
- **Feature Search**: `POST /v1/features/search`
- **Resource Search**: `POST /v1/resources/search`

Source: Mixpeek openapi.json, 591 operations.
