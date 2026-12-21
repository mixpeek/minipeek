# Compare extractor versions in Minipeek

Start with the output contract. A version can combine code, several models and postprocessing. A candidate is a namespace built from one manifest. Use the same source snapshot and named retriever for every candidate. Change one extraction step at a time and keep stable result identifiers.

## Try a complete example

From a checkout with Minipeek installed, run the following commands.

```sh
python scripts/extractor_trial.py --out ./code-trial
minipeek --home ./code-trial/store serve
```

Open [Experiments](http://127.0.0.1:8088/ui/#/explore). The example uses nine synthetic product rows, the existing `passthrough_extractor@v1` and a named retriever that builds a second collection. The baseline trims spaces. The alternative also uppercases the product code. Both answer the same 12 lookups, including three absent products. Eight queries tune the choice. The held-out four measure F2@1, with 0.750 for the baseline and 1.000 for the alternative. The score measures lookup correctness on this fixture. It cannot establish a general accuracy claim.

Select an iteration to inspect its change, latency, manifest fingerprint and scores. Switch between **Tuning** and **Held out**, show **Misses only**, or open the namespace in Designer. Expected and returned columns count distinct result identifiers. The lifecycle log records the time of each transition. Pending phases have no check mark. A local run ends after confirmation.

## Compare your own namespaces

```sh
minipeek registry find "speech" --kind extractor
minipeek trial find_segments labels.json speech_base speech_next \
  --change "Baseline" --change "Refine boundary detection" \
  --goal "Find the spoken segment" --metric f2 -k 5 --minimum 0.90 --out ./speech-run
```

The first command reads public extractor cards, including plugins. Set `MINIPEEK_REGISTRY_CATALOG` to a local catalog with a `plugins` list for an offline lookup. A listing describes a record. It does not establish which accounts may execute it.

The second command uses existing local namespaces in the current Minipeek home. List the baseline first. The evaluation dataset needs a `dataset_name`, a stable `relevance_field` and queries with unique `query_id`, `query_input` and `relevant_documents`. Use source facts or independent labels. Keep all variants of the same question in one split. Set `metadata.heldout_ids` to freeze a specific set of query IDs before any run. Without that list, Minipeek selects the held-out third by hashing dataset name and query ID. Scoring and replay use the same split. A comparable source snapshot and independent examples remain the caller's responsibility.

Minipeek scores every iteration on tuning queries. A tie keeps the earlier candidate. Only a tuning winner that beats the baseline is evaluated on the held-out set alongside the baseline. The winner must improve the held-out score, meet the minimum and avoid a regression on any held-out case. A tie on tuning leaves the holdout untouched. Inspect `accepted` in the result before promoting. These are retrieval metrics. An extractor with a separate timing, geometry or classification contract also needs a direct measure of that output.

The new output directory contains the dataset, exported manifests with seeds, and `trial.json`. Keep them private. The UI reads a summary in the existing `experiments/` directory. The full dataset and Cloud push receipts remain outside that summary. Local query IDs and change descriptions are visible to local UI users.

## Register a passing version privately

Load your declarative plugin files from `MINIPEEK_PLUGINS` and build the baseline and candidate namespaces
from the same inputs. Rebuild the namespace after changing a plugin. Minipeek fingerprints the loaded file
when scoring. It cannot identify the original file behind documents you indexed in a previous process.

With `MIXPEEK_API_KEY` set or a saved Cloud key, use the name and version in your candidate collection.

```sh
minipeek trial find_text labels.json compact multilingual \
  --metric recall -k 1 --minimum 0.85 --out ./search-run \
  --register multilingual_passage@v1
```

The flag opts in to sending the entire named YAML file, including comments, and its identifying metadata.
Keep private data and credentials out of the file. The archive contains only `plugin.yaml`. Labels, scores,
seed objects, Python files and sibling files stay local during registration. Cloud validation can incur charges.

A failed quality check exits with code 2 before registration. A winning collection must use the requested
declarative extension. Minipeek reads the organization's submission history and submits a new version only
when the name and version are absent. An incomplete history, a conflict, a rejection, pending review or
a timeout stops the operation. Use a new version for changed content.

The registry API owns approval. Minipeek reads the submission by ID, verifies the archive and plugin
SHA-256 values, and checks the output dimensions when specified. The result contains a dated receipt and
registry resource path. A later run checks the live record again. The private approval covers the submitted
extractor. Public marketplace listing, uploading measured scores and deploying seed data are separate operations.

Use `minipeek push` with the winning namespace to deploy the manifest. For a Python workflow, call
`minipeek.registration.register(trial, "multilingual_passage@v1")` after a successful
`trial.confirm(deploy=True)` and before `cloud.push`. See the replay example below.

## Follow a batch of experiments

A worker can call `minipeek.experiments.save_progress(home, run_id, goal, items)` after each journal update. Each item has an `id`, a display `name` and a `status` such as `queued`, `running`, `blocked` or `verified`. An optional `blocker` explains a delay. An `experiment` ID links to a full trial. The `history` list accepts display fields `at`, `kind`, `change`, `metric`, `before`, `after`, `basis` and `run`. Supply the whole current snapshot with sanitized text. Keep the append-only source journal separately. The group is searchable and filterable in Experiments.

## Confirm a deployment

The example runs locally unless explicitly given a Cloud option. With `MIXPEEK_API_KEY` set, choose one of these commands. Each needs a fresh directory.

```sh
python scripts/extractor_trial.py --out ./plan --plan
python scripts/extractor_trial.py --out ./live --push --max-usd 0.05
```

A push creates a fresh namespace and leaves it available for inspection. The cap covers the indexing estimate only. Queries and ongoing storage can have separate charges. The script sends the winning manifest and synthetic seeds, waits for indexing, checks its digest and revision, then replays all held-out inputs. It compares ranked IDs and the original scores, including no-answer cases. Missing IDs, a failed seed, a degraded response or a score mismatch stop the check. The script uses a registered extractor. It does not submit a new executable, approve a container or publish a marketplace listing.
