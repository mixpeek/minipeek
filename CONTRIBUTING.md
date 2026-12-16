# Contributing

Issues and pull requests are welcome.

## minipeek is local

minipeek does one external thing: `minipeek push` sends a manifest and its .mvs export to Mixpeek Cloud. Everything else
runs on your machine, on files you give it.

A change that connects minipeek to a cloud bucket, a hosted API or any other outside service will not be merged. Those
integrations run on Mixpeek. Some code written before this rule still makes outside calls; it is due for review, and
is not a precedent.

## Making a change

- Run the tests with `pip install -e '.[dev]'` then `MINIPEEK_EMBEDDINGS=hash pytest -q`. They need `ffmpeg` on the path.
- minipeek follows Mixpeek's API, so a change to a route, a stage or a manifest section should match what Mixpeek does.
  `minipeek/contract/` records what minipeek serves; run `python scripts/refresh_contract.py` after changing routes or
  example manifests. Mixpeek's CI checks that contract against its own API, stage registry and manifest model.
- A stage or extractor minipeek can't run locally should refuse with a message that says why, never return an empty
  result.
- Keep it small: no new required dependency without a reason that holds for every user.
