# Bucket syncs in minipeek

minipeek serves Mixpeek's bucket sync API with Mixpeek's own request and response models, so an app that syncs a
bucket on minipeek moves to Mixpeek Cloud by changing only the host and the API key. Nothing here is a minipeek
invention: every route below is in Mixpeek's `server/openapi.json`, and a contract test checks each body against
Mixpeek's models.

Planned for 12-17 (docs/PARITY.md, "API coverage for a customer app's whole backend").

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
| `GET /v1/buckets/{bucket_id}/source-adapter/status`, `POST .../refresh` | the source's reachability and listing |

## Semantics

- **Sources.** minipeek runs two sources locally: a folder on disk, and an object-storage prefix the machine can
  read. Any other connector named in a sync config is refused by name, with the message saying it runs on Cloud.
- **Async, as on Cloud.** `trigger` returns a task at once; the run lists the source, creates or updates one object
  per file (by the bucket's unique key), and submits the batch. Its task and job finish later, even when minipeek
  could have answered at once, so an app's polling code works the same on both hosts.
- **Idempotent runs.** A file already synced with the same content is skipped; a changed file updates its object.
  The dead-letter queue holds the files a run could not take, with the reason.
- **Lifecycle.** The states and transitions are Cloud's. When Mixpeek's connector lifecycle changes, its models
  change, and minipeek follows them through the contract test rather than a second definition.
