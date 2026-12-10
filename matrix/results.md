# API coverage: minipeek against Mixpeek's whole API

Computed by `scripts/api_coverage.py` from Mixpeek's `server/openapi.json` and minipeek's `minipeek/contract/contract.json`; rerun it whenever either changes. The goal (Ethan, 12-10): an app's whole backend runs on minipeek and moves to Mixpeek Cloud by changing only the host and the API key, with any manifest and any models. Routes are counted, not behavior; same-behavior proof per route is the record-and-replay comparison (docs/PARITY.md).

minipeek serves **123 of Mixpeek's 564 operations**. Routes minipeek serves that Mixpeek lacks: **0**.

| tier | served / Mixpeek | what it is |
|---|---|---|
| core | 115 / 253 | what an app's whole backend needs; minipeek builds all of it |
| models | 8 / 42 | models, extractors and agents, after the core |
| cloud | 0 / 269 | account, billing and hosted features: cloud only, refused by name |

## By group

| group | tier | served / Mixpeek |
|---|---|---|
| Bucket Batches | core | 5 / 22 |
| Bucket Syncs | core | 0 / 15 |
| Collection Documents | core | 7 / 19 |
| Collections | core | 5 / 14 |
| Taxonomies | core | 5 / 13 |
| Cluster Executions | core | 0 / 7 |
| Retrievers | core | 8 / 15 |
| Discovery | core | 0 / 6 |
| Namespace Snapshots | core | 0 / 6 |
| Bucket Objects | core | 5 / 10 |
| Documents | core | 1 / 6 |
| Manifest | core | 2 / 7 |
| Bucket Uploads | core | 3 / 7 |
| BYO Documents | core | 2 / 5 |
| Batches | core | 1 / 4 |
| Document Lineage | core | 0 / 3 |
| Health | core | 1 / 4 |
| Namespaces | core | 8 / 11 |
| Adhoc Retrievers | core | 1 / 3 |
| Buckets | core | 5 / 7 |
| Clusters | core | 7 / 9 |
| Collection Lifecycle | core | 0 / 2 |
| Retriever Evaluations | core | 7 / 9 |
| Source Adapter | core | 0 / 2 |
| Collection Schema | core | 0 / 1 |
| Collection Taxonomies | core | 0 / 1 |
| Feature Search | core | 0 / 1 |
| Namespace Clone | core | 0 / 1 |
| Resource Search | core | 0 / 1 |
| Annotations | core | 9 / 9 |
| Cluster Triggers | core | 8 / 8 |
| Events | core | 1 / 1 |
| Inference | core | 1 / 1 |
| Retriever Benchmarks | core | 4 / 4 |
| Retriever Interactions | core | 5 / 5 |
| Retriever Stages | core | 1 / 1 |
| Tasks | core | 3 / 3 |
| Triggers | core | 10 / 10 |
| Agent Sessions | models | 0 / 11 |
| Models | models | 0 / 6 |
| Extractor Publishing | models | 0 / 5 |
| Extractors | models | 0 / 5 |
| Feature Extractors | models | 0 / 2 |
| Namespace Extractors | models | 0 / 2 |
| Public Extractor Marketplace | models | 0 / 2 |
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
| Organization Connections | cloud | 0 / 8 |
| Public Templates API | cloud | 0 / 8 |
| Published Retrievers | cloud | 0 / 8 |
| Public Retriever API | cloud | 0 / 7 |
| Taxonomy Analytics | cloud | 0 / 6 |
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

## Core routes not served yet

- **Bucket Batches**: `DELETE /v1/buckets/{bucket_identifier}/batches/{batch_id}`, `DELETE /v1/buckets/{bucket_identifier}/batches/{batch_id}/documents`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/audit`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/diagnose`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/failed-documents`, `GET /v1/buckets/{bucket_identifier}/batches/{batch_id}/logs`, `PATCH /v1/buckets/{bucket_identifier}/batches/{batch_id}`, `POST /v1/buckets/{bucket_identifier}/batches/bulk-submit`, `POST /v1/buckets/{bucket_identifier}/batches/submit-all`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/cancel`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/objects`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/resubmit`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/retry`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/cancel`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/heal`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/jobs/{ray_job_id}/cancel`, `POST /v1/buckets/{bucket_identifier}/batches/{batch_id}/tiers/{tier_num}/retry`
- **Bucket Syncs**: `DELETE /v1/buckets/{bucket_id}/syncs/{sync_config_id}`, `GET /v1/buckets/{bucket_id}/syncs/{sync_config_id}`, `GET /v1/buckets/{bucket_id}/syncs/{sync_config_id}/jobs/{sync_job_id}`, `GET /v1/buckets/{bucket_id}/syncs/{sync_config_id}/metrics`, `PATCH /v1/buckets/{bucket_id}/syncs/{sync_config_id}`, `POST /v1/buckets/{bucket_id}/syncs`, `POST /v1/buckets/{bucket_id}/syncs/list`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/dlq`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/dlq/bulk-mark-failed`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/dlq/requeue`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/jobs`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/pause`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/resume`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/trigger`, `POST /v1/buckets/{bucket_id}/syncs/{sync_config_id}/unlock`
- **Collection Documents**: `DELETE /v1/collections/{collection_identifier}/documents/batch`, `GET /v1/collections/{collection_identifier}/documents/{document_id}/ancestors`, `GET /v1/collections/{collection_identifier}/documents/{document_id}/descendants`, `GET /v1/collections/{collection_identifier}/documents/{document_id}/diagnostics`, `GET /v1/collections/{collection_identifier}/documents/{document_id}/download`, `PATCH /v1/collections/{collection_identifier}/documents/bulk`, `PATCH /v1/collections/{collection_identifier}/documents/{document_id}/acl`, `POST /v1/collections/{collection_identifier}/documents/aggregate`, `POST /v1/collections/{collection_identifier}/documents/batch`, `POST /v1/collections/{collection_identifier}/documents/distinct`, `POST /v1/collections/{collection_identifier}/documents/schema/validate`, `PUT /v1/collections/{collection_identifier}/documents/{document_id}`
- **Collections**: `GET /v1/collections/{collection_identifier}/features`, `GET /v1/collections/{collection_identifier}/reconciliation`, `PATCH /v1/collections/{collection_identifier}`, `POST /v1/collections/import/infer`, `POST /v1/collections/import/validate-mapping`, `POST /v1/collections/{collection_identifier}/clone`, `POST /v1/collections/{collection_identifier}/export`, `POST /v1/collections/{collection_identifier}/import`, `POST /v1/collections/{collection_identifier}/trigger`
- **Taxonomies**: `DELETE /v1/taxonomies/{taxonomy_identifier}`, `GET /v1/taxonomies/{taxonomy_id}/versions`, `PATCH /v1/taxonomies/{taxonomy_identifier}`, `POST /v1/taxonomies/execute/{taxonomy_identifier}`, `POST /v1/taxonomies/from-documents`, `POST /v1/taxonomies/{taxonomy_identifier}/clone`, `POST /v1/taxonomies/{taxonomy_identifier}/nodes/from-documents`, `POST /v1/taxonomies/{taxonomy_id}/versions`
- **Cluster Executions**: `GET /v1/clusters/{cluster_id}/executions`, `GET /v1/clusters/{cluster_id}/executions/{run_id}`, `GET /v1/clusters/{cluster_id}/executions/{run_id}/export`, `PATCH /v1/clusters/{cluster_id}/executions/{run_id}/labels`, `PATCH /v1/clusters/{cluster_id}/executions/{run_id}/name`, `POST /v1/clusters/{cluster_id}/executions/list`, `POST /v1/clusters/{cluster_id}/executions/{run_id}/cancel`
- **Retrievers**: `GET /v1/retrievers/typeahead`, `GET /v1/retrievers/{retriever_id}/executions/{execution_id}`, `GET /v1/retrievers/{retriever_id}/executions/{execution_id}/profile`, `GET /v1/retrievers/{retriever_id}/executions/{execution_id}/status`, `POST /v1/retrievers/{retriever_id}/clone`, `POST /v1/retrievers/{retriever_id}/execute/batch`, `POST /v1/retrievers/{retriever_id}/execute/explain`
- **Discovery**: `GET /v1/discovery`, `GET /v1/discovery/extractors`, `GET /v1/discovery/models`, `GET /v1/discovery/models/{model_id}`, `GET /v1/discovery/schema`, `GET /v1/discovery/stages`
- **Namespace Snapshots**: `DELETE /v1/namespaces/{namespace_identifier}/snapshots/{snapshot_id}`, `GET /v1/namespaces/{namespace_identifier}/snapshots/{snapshot_id}`, `GET /v1/namespaces/{namespace_identifier}/snapshots/{snapshot_id}/verify`, `POST /v1/namespaces/{namespace_identifier}/snapshots`, `POST /v1/namespaces/{namespace_identifier}/snapshots/list`, `POST /v1/namespaces/{namespace_identifier}/snapshots/{snapshot_id}/restore`
- **Bucket Objects**: `DELETE /v1/buckets/{bucket_identifier}/objects/{object_identifier}`, `GET /v1/buckets/{bucket_identifier}/objects`, `POST /v1/buckets/{bucket_identifier}/objects/aggregate`, `POST /v1/buckets/{bucket_identifier}/objects/bulk-soft-delete`, `PUT /v1/buckets/{bucket_identifier}/objects/{object_identifier}`
- **Documents**: `GET /v1/documents/{document_id}`, `PATCH /v1/documents/{document_id}`, `POST /v1/documents/list`, `POST /v1/documents/list/batch`, `PUT /v1/documents/{document_id}`
- **Manifest**: `POST /v1/manifest/diff`, `POST /v1/manifest/export`, `POST /v1/manifest/generate`, `POST /v1/manifest/lint`, `POST /v1/manifest/validate`
- **Bucket Uploads**: `DELETE /v1/buckets/{bucket_identifier}/uploads/{upload_id}`, `POST /v1/buckets/{bucket_identifier}/uploads/batch`, `POST /v1/buckets/{bucket_identifier}/uploads/confirm/batch`, `POST /v1/buckets/{bucket_identifier}/uploads/list`
- **BYO Documents**: `GET /v1/namespaces/{namespace_id}/documents/{document_id}`, `POST /v1/namespaces/{namespace_id}/promote`, `POST /v1/namespaces/{namespace_id}/promote/validate`
- **Batches**: `GET /v1/batches/queue`, `GET /v1/batches/{batch_id}`, `POST /v1/batches/{batch_id}/cancel`
- **Document Lineage**: `GET /v1/collections/{collection_id}/documents/{document_id}/lineage`, `GET /v1/objects/{object_id}/decomposition-tree`, `GET /v1/objects/{object_id}/documents`
- **Health**: `GET /v1/health/beat`, `GET /v1/health/deep`, `GET /v1/health/liveness`
- **Namespaces**: `POST /v1/namespaces/{namespace_identifier}/ensure-indexes`, `POST /v1/namespaces/{namespace_identifier}/sql`, `PUT /v1/namespaces/{namespace_identifier}`
- **Adhoc Retrievers**: `GET /v1/retrievers/executions/{execution_id}`, `POST /v1/retrievers/executions/list`
- **Buckets**: `PATCH /v1/buckets/{bucket_identifier}`, `PUT /v1/buckets/{bucket_identifier}`
- **Clusters**: `DELETE /v1/clusters/{cluster_id}`, `GET /v1/clusters/{cluster_id}/visualization`
- **Collection Lifecycle**: `GET /v1/collections/{collection_identifier}/lifecycle`, `PATCH /v1/collections/{collection_identifier}/lifecycle`
- **Retriever Evaluations**: `GET /v1/evaluations`, `POST /v1/evaluations/score`
- **Source Adapter**: `GET /v1/buckets/{bucket_id}/source-adapter/status`, `POST /v1/buckets/{bucket_id}/source-adapter/refresh`
- **Collection Schema**: `POST /v1/collections/{collection_id}/sync-schema`
- **Collection Taxonomies**: `POST /v1/collections/{collection_identifier}/apply-taxonomy`
- **Feature Search**: `POST /v1/features/search`
- **Namespace Clone**: `POST /v1/namespaces/{namespace_identifier}/clone`
- **Resource Search**: `POST /v1/resources/search`

Source: Mixpeek openapi.json, 564 operations.
