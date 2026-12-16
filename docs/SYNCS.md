# Bucket syncs in minipeek

minipeek serves Mixpeek's bucket sync API with Mixpeek's own request and response models, so an app that syncs a
bucket on minipeek moves to Mixpeek Cloud by changing only the host and the API key. Nothing here is a minipeek
invention: every route below is in Mixpeek's `server/openapi.json`, and a contract test checks each body against
Mixpeek's models.

Served since 12-10 (docs/PARITY.md, "API coverage for a customer app's whole backend"); tests/test_syncs.py runs it against a real S3-compatible store.

## Routes

| Route | What it does here |
|---|---|
| `POST /v1/buckets/{bucket_id}/syncs` | create a sync config for the bucket |
| `POST /v1/buckets/{bucket_id}/syncs/list` | list the bucket's sync configs |
| `GET`, `PATCH`, `DELETE /v1/buckets/{bucket_id}/syncs/{sync_config_id}` | read, change, delete one |
| `POST .../syncs/{sync_config_id}/trigger` | start a run now; answers with a task, as Cloud does |
| `POST .../syncs/{sync_config_id}/jobs`, `GET .../jobs/{sync_job_id}` | the runs and one run's progress |
| `GET .../syncs/{sync_config_id}/metrics` | objects seen, created, updated, skipped and failed |
| `POST .../pause`, `.../resume`, `.../unlock` | the run state, with Cloud's rules |
| `POST .../dlq`, `.../dlq/requeue`, `.../dlq/bulk-mark-failed` | objects a run could not take, and their retry |
| `/v1/organizations/connections` (create, list, get, patch, delete, test, folders, files) | the storage connection a sync reads |

## Semantics

- **Sources.** minipeek reads the S3-compatible providers of Mixpeek's StorageProvider list (s3, tigris,
  backblaze) through a storage connection (`/v1/organizations/connections`, S3Config with access keys, region,
  endpoint_url and bucket_name). For files on disk, point a local S3-compatible server such as MinIO at the folder
  and name its endpoint_url: Cloud has no folder provider, and minipeek does not invent one. A connection of
  another provider is stored as sent, and testing or syncing it is refused by name: it runs on Cloud.
- **Roles.** S3Config's role credentials (`type: iam_role`, `role_arn`, `external_id`) are assumed with this machine's
  own AWS identity and renewed before they expire, so a customer can grant read access to one bucket without a key.
- **Events and polls.** Point an S3 event rule (EventBridge, an API destination) at the sync's `trigger`, as on Cloud. A
  trigger during a run answers `queued_follow_up`, and one more run follows it. `minipeek up` and `minipeek serve` also
  run every continuous sync each `polling_interval_seconds`, which finds a file whose event never came.
- **Deletes.** With `reconcile.on_delete`, an object whose file left the source goes, with its documents.
- **Reachable servers.** Set `MINIPEEK_API_KEY` and every route but the health checks needs that bearer key.
- **Mapping.** schema_mapping sources file, constant, filename_regex, folder_path, metadata and tag are read here;
  with no mapping, the file goes to the bucket's first blob property.
- **Async, as on Cloud.** `trigger` returns a task at once; the run lists the source, creates or updates one object
  per file (by the bucket's unique key), and submits the batch. Its task and job finish later, even when minipeek
  could have answered at once, so an app's polling code works the same on both hosts.
- **Idempotent runs.** A file already synced with the same content is skipped; a changed file updates its object.
  The dead-letter queue holds the files a run could not take, with the reason.
- **Lifecycle.** The states and transitions are Cloud's. When Mixpeek's connector lifecycle changes, its models
  change, and minipeek follows them through the contract test rather than a second definition.
