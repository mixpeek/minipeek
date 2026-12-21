# Contributing

Issues and pull requests are welcome.

## minipeek is local

minipeek runs on your machine, on files you give it. It sends your work to one place, and only when you ask:
`minipeek push` takes the manifest and its .mvs export to Mixpeek Cloud.
`minipeek trial --register NAME@VERSION` submits one named YAML extension to your private Mixpeek registry
after the local quality checks pass. Ordinary trials stay local.

The features that already read from outside when you configure them stay: bucket and web API syncs, the web and API
stages, your own model provider's key, model downloads, the registry search, and reading labels and evaluations from
Mixpeek. Please don't add new ones. Connecting to a customer's cloud account, and running as a hosted service, are
Mixpeek's job.

## Making a change

- Run the tests with `pip install -e '.[dev]'` then `MINIPEEK_EMBEDDINGS=hash pytest -q`. They need `ffmpeg` on the path.
- minipeek follows Mixpeek's API, so a change to a route, a stage or a manifest section should match what Mixpeek does.
  `minipeek/contract/` records what minipeek serves; run `python scripts/refresh_contract.py` after changing routes or
  example manifests. Mixpeek's CI checks that contract against its own API, stage registry and manifest model.
- A stage or extractor minipeek can't run locally should refuse with a message that says why, never return an empty
  result.
- Keep it small: no new required dependency without a reason that holds for every user.
