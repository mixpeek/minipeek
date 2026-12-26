# minipeek reference

Every command and format behind the rubric in the [README](../README.md).

Removed on 2026-12-23, because no stage of the rubric needs them: the `watermark`, `sql`, `simulate` and
`import-signals` commands (and the PostgreSQL launcher). Where a section below still shows one, read it as history.
The library calls behind signals and Parquet export remain (`minipeek.signals`, `minipeek.simulate`, `minipeek.sql`).

Judged the same day and kept, each for the rubric stage it serves:

| Command | Why it stays |
|---|---|
| `eval`, `tune`, `trial` | They score and compare what people find with an extractor through Mixpeek's retriever stages, which is how search quality becomes one of the measures in the tune and decision stages |
| the flow editor and the rest of the UI | Where a run's progress and results are read, and where a person labels (`annotate`) for the key stage |
| `language` | A workload's run scripts build their manifest with it |
| `import-mvs`, `serve`, `push`, `explore` | A workload's rounds call them, and `push` is the publish stage's route to a Cloud namespace |
| `board`, `tree`, `inspect`, `mcp` | Reading the trials and the store is how a stage's evidence is checked; `mcp` is how an agent calls every command |

## What minipeek is

minipeek does two jobs, and leaves the rest to the model.

1. **Tools a coding agent calls.** Research (arXiv, Hugging Face), datasets and answer keys, `measure`, the trials
   board, `tune-extractor`, `choose`, `fit`, a pinned environment per record, MVS storage, the registry, `publish`,
   `push` and manifest export.
2. **Making the output conform.** The record's shape (`plugin.yaml` and `run.py`), the frozen key and the held-out
   rules, the publish gate, and Mixpeek's manifest and plugin contracts.

The model decides everything else: which models, code, libraries, prompts, decomposition and steps to use. Where
minipeek used to decide one of those for you, it now either refuses and asks, takes your choice as an argument, or
offers its old choice as an optional tool you may call. [docs/AUDIT-MODELLING-CHOICES.md](AUDIT-MODELLING-CHOICES.md)
lists every such place and what was done with it.

## From research to promotion, command by command

Every step below is a `minipeek` command, runs on your machine with no outside service (research and publishing go
out to the web or Mixpeek when you ask them to), and keeps what it does in the MVS format under `~/.minipeek`, where
`minipeek inspect` reads it back.

The author is a coding agent you bring (Claude Code, Codex, Gemini CLI or your own). minipeek is its harness.

```
research ─► dataset / facts / annotate ─► measure --freeze ─► author init
                                                                  │
            ┌──── the agent writes record/run.py (any code) ◄─────┤
            │                                                     │
            └──► author trial: tuning objects only, scored, kept ─┘
                                                                  │
                     author choose (held-out, read once) ─► publish ─► push ─► Mixpeek Cloud
```

**1. Research: what has been tried.**

| command | what it does |
|---|---|
| `minipeek research papers QUERY` | arXiv papers on a task |
| `minipeek research models QUERY [--task T]` | Hugging Face models to try |
| `minipeek research datasets QUERY` | Hugging Face datasets, with whether their licence allows publishing |
| `minipeek registry` | extractors, models and stages already in Mixpeek's registry |

**2. Data and answers: what right looks like.** The answer key is the contract every later step is scored on.

| command | what it does |
|---|---|
| `minipeek dataset SOURCE --key K --dataset D --truth T --id ID` | any dataset into an answer key, its licence recorded. A non-commercial or unknown licence needs `--explore-only`, and an explore-only key can never score a publication |
| `minipeek facts FILES --key K --dataset D` | a key of each file's running time and frame, read by decoding it (`truth: source`) |
| `minipeek annotate TASK.yaml` | label spans, values and text by hand on a local page; `--export KEY.yaml` gives a `truth: person` key |
| `minipeek import-signals`, `minipeek simulate` | clicks and annotations from Mixpeek, or a simulated user, as examples |

**3. Freeze.** `minipeek measure --freeze KEY.yaml` fixes the key and its held-out split before the first trial.
A key changed after that is refused. Held-out objects are never run while you build or tune.

**4. The agent writes the extractor.** One extractor can be a whole pipeline: models, programs, LLM calls and plain
code chained in one `run.py`. The agent writes it; the harness runs and scores it.

| command | what it does |
|---|---|
| `minipeek author init WS --goal G --key K [--record R] [--baseline B]` | a workspace: the record to edit, the tuning objects' media and answers, and GOAL.md. Held-out objects, their answers and scores stay out |
| `minipeek author trial WS` | run the record on the tuning objects in its own pinned environment (its `requirements.lock` or `requires`), score it, keep the trial, and write LAST.md: the score, what each object missed, what raised, and each declared step's output where it missed |
| `minipeek author run WS --agent NAME` | rounds of: the agent edits the record, then a trial. Stops on `--rounds`, `--minutes` or `--patience`; an agent that fails without changing the record stops it at once |
| `minipeek author choose WS --margin M` | the agent's best trial against the baseline record through `choose`: held-out read once, kept only on a held-out win, and a win is copied to `WS/chosen` for `publish` |

A record may declare its steps in `plugin.yaml` (each step's name, the forms it reads and writes, and its methods).
`trace(name, value)` and `method(params, name)` from `minipeek_steps` then show which step lost an answer, and a
candidate can swap one step's method. It is still one plugin to Mixpeek. Over MCP the same harness is `author_init`,
`author_trial`, `author_status` and `author_choose`, so an agent's whole session runs from a goal and a key.
[docs/AUTHOR-PROOF.md](AUTHOR-PROOF.md): Claude Code and Codex each wrote a shot-cut extractor from an empty
`run.py` and beat the registry's current one on held-out (cut F1 0.961 and 0.956 against 0.660).

**Other ways to build candidates.**

| command | what it does |
|---|---|
| `minipeek explore GOAL SAMPLES` | optional: one built-in search strategy over decompositions (layers, models, cuts). You can limit its moves and models (`moves`, `text_models`, `start` in its criteria) |
| `minipeek trial` | compare extraction pipelines side by side in local namespaces |
| `minipeek apply MANIFEST` | build a namespace from a Mixpeek manifest: buckets, collections, layered extractors, retrievers |
| `minipeek tree NS`, `minipeek ls`, `minipeek search NS RETRIEVER QUERY` | see the layers, the resources, and search with any of Mixpeek's 38 retriever stages |
| `minipeek language`, `minipeek watermark` | a typed class tree as one manifest; invisible image watermarks |

**5. Improve on the tuning split.**

| command | what it does |
|---|---|
| `minipeek tune-extractor RECORD --key K --space S` | search an extractor's parameters (Optuna when installed), within `--minutes` and `--patience`; `--candidates` takes an explicit list |
| `minipeek fit KEY --target T --name N --version V` | train a model (linear, sklearn, a torch MLP) or fine-tune one (LoRA). The weights go to MVS, a version is never overwritten, and `--export-record` turns it into an extractor. `--folds by-source` scores tuning out of fold: each source is predicted by a model trained on the others, so the board never keeps an in-sample score |
| `minipeek predict --model N@V --key K --split heldout` | load a model from MVS in a fresh process and predict |
| `MINIPEEK_PROGRESS=run/progress.jsonl` | every trial (choose, tune-extractor, fit, measure, judge), fit fold and object appends one JSON line (time, step, extractor, split, score so far); `tail -f` it to see where a long loop is. Unset, trials go to `<home>/progress.jsonl` |
| `minipeek judge SPEC.yaml [--no-heldout] [--ledger DIR]` | prediction files ANY code made (its hash, command and Python packages recorded) scored on tuning, the finalist named, then one held-out read against every baseline and measure's verdict; writes a choice.json publish reads |
| `minipeek predict --record DIR --key K --split heldout` | run a record folder over a split in its own environment; run it twice for `measure --rerun` |
| `minipeek train` | teacher to student; a student may learn from a model's labels, but only a person's labels or the source's facts score it |
| `minipeek tune` | search variants of a retriever and confirm on held-out |

**6. Measure and choose.**

| command | what it does |
|---|---|
| `minipeek measure KEY PRED.json [--split heldout] [--baseline B]` | value accuracy, span F1 and F2, presence F2, against baselines. Every run is a trial |
| `minipeek eval` | a retriever against labels: F1, F2, NDCG@10 |
| `minipeek board` | every trial kept: the best, and the cheapest and fastest that tie with it |
| `minipeek choose RECORD --key K --candidates C.yaml --baseline B --margin M` | the promotion decision: keep a candidate only if it beats the baseline by the declared margin on held-out. Held-out is read once per extractor and key version, across runs; a read where every object raised may be retried |

The promotion rule is in the package. A frozen tuning finalist is not a held-out win. The chooser's record carries both
results, keeps a candidate only on a held-out win, and counts a tie as a loss. A key marked `use: proxy` or `fixture`,
a model-labelled key or an explore-only key gives at most "win on proxy", and `publish` refuses it.

**7. Promote.**

| command | what it does |
|---|---|
| `minipeek export NS` | the namespace as a Mixpeek manifest, with its seed data |
| `minipeek publish RECORD` | send the extractor to Mixpeek's registry, private to your key's organization |
| `minipeek measure --score-report SCORE.yaml` | write the held-out scores, rerun and looked-at record a public extractor needs |
| `minipeek publish RECORD --public` | public: needs an admin key and `score.yaml` with the held-out scores |
| `minipeek share FILE --bucket B --namespace NS` | upload a local file to a Mixpeek bucket and print a signed link to it, for a model that takes a link |
| `minipeek hosted list\|run SPEC [--go]` | every vendor's hosted model as a rival on the same cases; one prediction file per vendor for `judge` |
| `minipeek preflight RECORD\|--key KEY [--public]` | every reason the registry's validator would refuse it, before anything is sent |
| `minipeek push NS` | move a namespace to Mixpeek: check, key, quote, apply, documents, verify; rerun to resume |
| `minipeek import-mvs DIR` | import a .mvs namespace into Mixpeek |

**Throughout.** `minipeek up` starts the API, the UI and prints the MCP command; `minipeek serve` the API alone;
`minipeek mcp` gives an agent the same steps (research, datasets, measure, board, the author harness, apply, export,
push, retrievers, SQL, and explore as an optional strategy). `minipeek inspect` lists every state table and namespace, and `minipeek sql` queries one with DuckDB
or PostgreSQL. [docs/INVENTORY.md](INVENTORY.md) maps each step to its code and tests.

A worked example of steps 2 to 6, offline: `python scripts/fit_demo.py` labels 60 texts, trains, restarts from MVS
and scores the held-out third against a majority baseline.

### Find the best extractor

**1. Write the answers first.** One entry per file, for as many files as you can label by hand. The key names what a
winner is picked on, and `truth` says where the answers came from.

```yaml
# cuts.key.yaml
dataset: scene-cuts
version: 1
truth: person              # person, source (a fact read from the file) or model (a stand-in, and shown as one)
primary: cut_f1            # what a winner is picked on, named before the first trial
heldout_ids: [v7, v8]      # optional; without it a hash holds out a third
objects:
  v1: {length: 31.2, spans: [{start: 0, end: 4.1, label: intro}, {start: 4.1, end: 31.2, label: body}]}
```

It scores spans, cuts, labels, extracted values, transcripts, and whether something is there. Every measure is defined
in `python -m pydoc minipeek.measure`.

#### Label it yourself

No key yet? Write a task file and label the files on a local page.

```yaml
# scenes.task.yaml
dataset: scene-cuts
by: your-name                      # who is labelling; the key's labelled_by
key: cuts.key.yaml
labels: [intro, body, outro]       # span labels
values: {beats: number, mood: [calm, tense], notes: text}
transcribe: false                  # true adds a box for what is said
media: [clips/v1.mp4, clips/v2.mp4]   # or {id: path}; or sidecar: X.sources.json; or source: {namespace, bucket}
```

```bash
minipeek annotate scenes.task.yaml                    # opens /ui/annotate on these files
minipeek annotate scenes.task.yaml --export cuts.key.yaml
```

Play a file, press `[` at a start and `]` at an end to add a span with the chosen label (keys 1 to 9 pick it), fill in
the values, and press Enter to save and move on. The keys are listed on the page. Each file's labels are one annotation
in the namespace, saved with `POST /v1/annotations` and edited with `PATCH`, so every change keeps a version. Export
writes `truth: person` with your name, refuses spans that cannot be scored (it names them), holds out a stable third
unless the task names `heldout_ids`, and never overwrites a key. A bucket or collection you already have works too:
open `/ui/annotate?ns=NS&bucket=B&labels=intro,outro`.

**Any method is fair game.** To improve a function you may train or fine-tune a model, tune one, implement a method
from a paper, pull any model or dataset from Hugging Face, or combine them. Reach for a prompt to an LLM last. Whatever
you try, each trial is recorded with its score. Three things stay fixed:

- The truth is a person's labels or a fact read from the source. A model may learn from a teacher's labels, and it is
  scored only on a person's.
- What you publish must be usable commercially without paying. The record names the licence of every weight and
  dataset it depends on, and anything trained on research-only data stays private until it is cleared.
- The publishing check stands: `minipeek publish` sends nothing that fails it.

**Research.** minipeek searches arXiv and the Hugging Face Hub for you. The same searches are MCP tools
(`research_papers`, `research_models`, `research_datasets`), next to `dataset_import`, `measure` and `board`.

```bash
minipeek research papers "shot boundary detection" -n 5
minipeek research models "scene classification" --task image-classification
minipeek research datasets "video cuts" --json   # commercial: true means `minipeek dataset` takes it as is
```

**2. Try things.** Each `measure` run is a trial. It keeps the hypothesis, the score on every file, what it cost and how
long it took.

```bash
minipeek measure --freeze cuts.key.yaml    # the answers are final; a change after this needs a new version
minipeek apply trial.yaml                  # each apply is a numbered revision of the namespace
minipeek measure cuts.key.yaml --namespace trial --collection scenes --match video_id --split tuning \
    --name content-27 --note "a lower threshold for dissolves" --cost 0.0002 --seconds 1.4
minipeek measure cuts.key.yaml mine.json --split tuning --namespace trial --retriever search \
    --searches labels.json                 # the same trial, also judged by what people find: every retriever stage runs
minipeek board scene-cuts                  # every trial, and the picks (--by any measure, or search_ndcg10)
```

**3. Pick on what you care about.** The board names the best trial, then the cheapest and the fastest that tie with it.
Two trials tie when the difference between them is small enough that it could come from which files happened to be in
the set. Cost and time are what you measured; a trial without them is never called cheapest or fastest. The
**Extractors** page shows the same board as trials come in, with each file's score, worst first.

<p align="center"><img src="extractors-dark.png" alt="The Extractors page: the best trial, the cheapest and fastest that tie with it, the score by trial, and every trial with its baselines, cost and time" width="100%"></p>

(Example data.)

**Let a search run the trials.** When most changes are one parameter at a time, declare the space and let
`tune-extractor` run them unattended. It runs your function only on the tuning objects, puts every trial on the board,
and stops starting new ones after `--minutes`. It uses Optuna when installed (`pip install minipeek[tune]`) and a
seeded random search when not.

```yaml
# space.yaml
threshold: {type: float, low: 0.05, high: 0.6}
min_shot_s: {type: float, low: 0.2, high: 3, log: true}
method: {type: categorical, choices: [histogram, edges]}
fixed: {fps: 4}
```

```bash
minipeek tune-extractor my_extractor/v1 --key cuts.key.yaml --space space.yaml --trials 40 --minutes 30 --out best.json
```

The folder's `run.py` has `run(item, params)`, where `item["path"]` is the object's media from the key's
`.sources.json`. `--callable module:function` takes a function that is not a record yet. Tune prints the best params
and the `minipeek measure ... --split heldout` command to run once, after tuning. A key may also name `span_f2` or
`presence_f2` (recall weighed over precision) as its primary.

`--candidates C.yaml` takes an explicit list instead of a space, tried in order. Each entry is a mapping of params or
`{name, params}`; a top-level `fixed` holds what they share. `--patience N` stops after N trials in a row that gain
`--min-gain` or less.

#### Choose a candidate

`choose` runs a list of candidates against a baseline and decides, by a rule stated before the first trial, whether
one replaces it.

```bash
minipeek choose my_extractor/v1 --key cuts.key.yaml --candidates candidates.yaml --baseline today \
    --margin 0.02 --metric span_f1 --minutes 30 --patience 4
```

`--baseline` is a candidate's name or a file of params. The run records the code's hash, the key's version and hash,
the metric and the margin before it scores anything. It scores the baseline and each candidate on the tuning split.
Every trial goes on the board. It stops at the end of the list, after `--minutes` or after `--patience` trials that
do not beat the best by the margin. Then it runs the best candidate and the baseline on the held-out objects, once.

The promotion rule:

- The best candidate on tuning is the tuning finalist. It is a tuning result only and promotes nothing by itself.
- `kept` is true only when the finalist beats the baseline on held-out by at least the margin. A tie is a loss.
- On a key marked `use: proxy`, `fixture` or `explore`, or with `truth: model`, a win is at most `win_on_proxy`. It is
  never promotable.
- A key marked `use: built_test` holds inputs built so their answers are known (a clip cut at a set second, lists
  written to test a rule). Its `score.yaml` names the basis `built_test` ("a test built so its answers are known, not
  real data"), the word Mixpeek's publishing check reads, and never calls it a fact from the source.
- A key marked `use: synthetic` holds made-up data built to be representative of inputs that cannot be read yet, and
  says how in `made_up: {how, by, made_at, generator, represents}`. Its `score.yaml` names the basis `synthetic_data`
  with that note; a win is `win_on_synthetic_data`, published privately only. When a real key's score is written over
  it, the made-up score moves to `history:` in the same file.
- A key a model labelled may declare it with `labelling:` (the model, its family, the prompt version, two or more
  independent passes and their agreement per label list). A win on it is `win_on_model_labels`. Its `score.yaml`
  names the basis `model_labels` ("labelled by a model, not checked by a person") with the labelling beside it, the
  facts file's `families:` names each candidate's model family and `models:` every model id it runs (`[]` stated for
  a rule), and a candidate of the labeller's family, or running the labeller's model, is marked not independent. `publish --public` takes it only with that labelling, a winner by measure's own verdict that is not of
  the labeller's family, the rerun, the cost and a person's look.
- The record holds both results, the finalist's on tuning and the one on held-out. It goes to the folder as
  `choice.json`, and `minipeek publish` refuses the folder unless that verdict is a promotable held-out win.

A run keeps its state in the store, so a stopped run started again picks up where it was and does not repeat
finished trials. A second start while one is running is refused. A trial whose inputs (code, params, key, split) were
scored before returns the recorded result. A second held-out read for the same run is refused and names the first.

**4. Confirm once, on files no trial saw,** against what it has to beat:

```bash
minipeek measure cuts.key.yaml mine.json --baseline today=today.json --baseline paper=paper.json --split heldout \
    --rerun mine-again.json --facts facts.yaml --score-report score.yaml -o result.json
minipeek measure --check result.json       # computes every score again from the inputs the result kept
```

An output that can't be scored (a span past the end, two that overlap) is refused by name and scores 0 for its file.

**5. Publish it.** The folder holds the extractor's `plugin.yaml`, its code and `score.yaml`:

```bash
minipeek publish my_extractor/v1 --dry-run     # what would be sent
minipeek publish my_extractor/v1               # private: into the organization your API key belongs to
minipeek publish my_extractor/v1 --public --wait 1800    # for everyone: needs a Mixpeek admin key
```

A public extractor has to beat every baseline on held-out files, with answers from a person or the source itself.
Mixpeek works that out again from `score.yaml` before it accepts one. `publish` runs the same check first and sends
nothing it would refuse; `minipeek preflight` runs it alone:

```bash
minipeek preflight --key key.yaml --public           # at the start: could a score on this key list at all?
minipeek preflight my_extractor/v1 --public          # before sending: every reason the registry would refuse it
```

With a Mixpeek checkout reachable (`MINIPEEK_MIXPEEK_REPO`), preflight runs the registry's own validator on
`score.yaml`, and its record loader and code hash when Mixpeek's server environment imports. Without one it checks
minipeek's copy of the validator's rules, at the commit `minipeek/preflight.py` names, and says which ran. A basis the
registry does not list (today `model_labels` and `synthetic_data`) is reported and kept as measured: such a score
publishes privately until the registry lists it. Mixpeek does not take extractors from this command
yet: until it does, `publish` stops before sending any file and says so.

**6. Run it on everything.** `minipeek export trial -o trial.manifest.yaml` writes a manifest that names each extractor
by its registry entry, and Mixpeek runs that manifest unchanged as a namespace. Mixpeek's shared cloud runs public extractors, and private
ones that only declare how to read and write. A private extractor that brings code, a model, weights, tools, resources
or a price is stored and listed for your organization, and a manifest that uses it is refused there by name. minipeek
runs both.

### Train or fine-tune

`minipeek fit` trains a model on the tuning split of an answer key. Held-out objects are never read. The weights go into
their own MVS namespace in your store, `model-<name>-<version>`, with a card that records the learner, its settings, the
seed, the features, the key and every training id. A version is written once and never overwritten. Each fit is a
trial on the board.

```bash
minipeek fit topics.key.yaml --target topic --embed text --name topics --version 1
minipeek predict --model topics@1 --key topics.key.yaml --split heldout -o preds.json
minipeek measure topics.key.yaml preds.json --split heldout --baseline majority=majority.json
minipeek fit --model topics@1 --export-record topics/v1     # a record tune-extractor, measure and publish can use
```

`--target` is a value name in the key, or `labels`. Features come from `--embed text|image` (minipeek's embedder over
each object's media) or `--features` (a record folder or `module:function` that returns numbers). `--learner` is
`linear` (numpy, no extra dependency), `sklearn-logistic`, `mlp` (torch) or `finetune`, which fine-tunes the model you
name with `--base MODEL` (transformers, with LoRA when peft is installed). The last three need `pip install
minipeek[train]`. A key labelled by a model may train, and the card says so. It scores a publication only when it declares its labelling (see
`minipeek choose` above).
`python scripts/fit_demo.py` runs the whole loop offline: a real weight update, a clean restart that reads the model
from MVS alone, and a held-out score on labels a person made, against the majority class.

### Tell an agent what you want, get the best decomposition

Point an agent at a folder of samples and say what you want to find. minipeek's `explore` tool does the rest in
one call:
1. It reads the samples: text, images, videos, or CSV and JSON rows, with each file's same-name `.json` or `.txt` as
   its description.
2. It builds decompositions and scores each one on your example searches.
3. It keeps changing one thing at a time (the model, the layers, how videos are cut, how layers are fused) until F1
   and F2 stop improving.
4. It tunes the winner, checks it on held-out examples, and saves it.

The Experiments page shows every step as it runs.

```bash
claude mcp add minipeek -- minipeek mcp
claude "Use minipeek to make the furniture photos in ./samples searchable by description."
```

Any coding agent that speaks MCP works the same way: Claude Code, Gemini CLI (`mcpServers.minipeek` in
`.gemini/settings.json`) and Codex (`[mcp_servers.minipeek]` in `~/.codex/config.toml`, with a `tool_timeout_sec`
long enough for a run). `scripts/agent_trial.py --agent claude|gemini|codex` runs the same prompt through each and
records whether `explore` was the first call and finished. On 12-08 all three did, on both prompts tried (notes
with no examples, and a CSV catalog pointing at images): [`docs/agent-trials-2026-12-08.json`](agent-trials-2026-12-08.json).
Grok Build is untested: xAI was dropped on 12-06. `--agent grok` exists in the script.

**What it reports besides the winner.**
- *Evidence*: on the held-out third, how many questions the winner is better, worse and the same on against round
  0, with a sign test. Few questions (a set of 15 files, say) usually read "weak", and the result says to add
  labels or keep the simpler round 0.
- *A label audit*: before the climb, an e5 screen and the cross-encoder read each labelled search beside its answer
  and 30 other samples, passage by passage. A search both rank low is set aside as likely mislabelled and named
  (`criteria {"audit_labels": false}` keeps every label).
- *A sample*: past 600 samples (`MINIPEEK_EXPLORE_SAMPLE`) the climb runs on a sample that keeps every labelled
  answer; the winner and round 0 are then built on everything, and the held-out check runs there.

**No words, no examples, no model key.** For video and pictures with nothing written about them, explore writes
its own searches on this machine: what a frame shows (SigLIP against a list of everyday things and colours), what
is written on it (Tesseract) and what is said (Whisper). With a model key it asks the model instead.

**Confirm on Mixpeek.** `minipeek explore GOAL ./samples --confirm-on https://api.mixpeek.com` (or `mixpeek_api`
over MCP) sends the winner, the runner-up and round 0 to Mixpeek as namespaces with the documents and vectors
minipeek built, runs the same searches there, picks the winner on Mixpeek's scores, and leaves its namespace.

What it tries: another text model, each media file's own words as a second layer, how videos are cut (whole, 2 s,
5 s, 10 s, scenes, or two of them together), how layers are fused, BM25 keyword search beside the vectors (Mixpeek's
`lexical` search), and a cross-encoder reranker (`bge-reranker-v2-m3`, Mixpeek's default, on ONNX). It tries the
cheapest changes first: a retriever change reuses the layers already built, and only a new layer is extracted.

**Criteria** say what best means: `--criteria "favor recall, top 10, under 200 ms"`, or as JSON
`{"metric": "ndcg10", "k": 10, "max_query_ms": 200}`. The metric is one of f2, f1, ndcg10, recall, precision or mrr.
A decomposition over the latency budget isn't eligible. Plain words about what counts as relevant ("a note counts
only if it gives advice someone could act on") turn on an LLM judge when there are no examples. It writes the
searches from your goal and samples, judges what each decomposition returns, and every decomposition is scored on
the same judgments (`GEMINI_API_KEY` or `OPENAI_API_KEY`; calls and cost are in the result).

**Signals from Mixpeek** make the next round's examples. Export the namespace's collections from Mixpeek as .mvs
(`POST /v1/collections/{id}/export` with `"export_format": "mvs"`, one tar per collection), unpack them into one
folder, and pass it: `minipeek explore GOAL ./samples --examples ./export`, or `minipeek import-signals ./export
--out examples.json` to see them first. Clicks, purchases and feedback in `mxp_retriever_interactions`, and labels in
`mxp_document_annotations`, become searches and the files they should find, by the same rules Mixpeek's evaluations
use. `--examples mixpeek://NAMESPACE` reads them from a live namespace instead (`MIXPEEK_API_KEY`, and `MIXPEEK_API_URL`
when it isn't api.mixpeek.com).

Measured on a live Mixpeek, 12-08 ([`docs/signals-roundtrip-2026-12-08.json`](signals-roundtrip-2026-12-08.json),
`scripts/signals_roundtrip.py`): SciFact, 60 claims over 1,500 abstracts. Round 1 with no examples, the winner pushed to a
fresh namespace, 39 claims searched there and the right results clicked (40 interactions), every collection exported
as .mvs, 35 examples read back, round 2 on them. Held-out NDCG@10 (21 claims neither round saw): 0.718 and 0.718. The
signals confirmed round 1's decomposition; the one change they suggested (keep only the top result) raised F2 and
lowered NDCG@10, so explore refused it.

An `examples.json` in the folder (a search and the files it should find) is picked up on its own. Without one,
each sample is checked against its own words and the result says so. On five kinds of samples, each agent run
was one `explore` call and a finished answer
([`docs/agent-trials-2026-12-03.json`](agent-trials-2026-12-03.json)):

| samples | what won | F2: baseline → winner | agent |
|---|---|---|---|
| 53 product photos with listings | photos (SigLIP) plus their listing text, dbsf fusion | 0.550 → 0.632 (held-out 0.527 → 0.644) | Sonnet 33 s, $0.05; Haiku 27 s, $0.003 |
| 8 videos | 2 s segments instead of whole videos | 0.696 → 0.857 | Sonnet 20 s, $0.06 |
| a CSV catalog pointing at images | images plus each row's text | 0.389 → 0.598 | Sonnet 43 s, $0.06 |
| 12 text notes | MiniLM over e5 | 0.497 → 0.530 | Sonnet 14 s, $0.05 |

<p align="center"><img src="explore-dark.png" alt="The Experiments page: the best decomposition, F2 by round, and every decomposition tried with its scores, latency, documents and size" width="100%"></p>

### Watch an agent build one

A Claude agent, given 12 notes and 14 labelled questions and minipeek's MCP tools, builds a namespace step by step:
a bucket, an e5 collection with the notes seeded, a retriever, an evaluation, a second model's collection to compare,
a topic filter, then a tuning run. The designer follows it live. Each resource appears as it is made, and each
candidate the tuner scores shows in purple with its F2. The run took 3 minutes and plays here at 6× speed
([MP4](agent-flow.mp4)). It ran with the hash embedder, so the agent rightly reported that its two models tied.

<p align="center"><img src="agent-flow.gif" alt="An agent builds and tunes a namespace over MCP while the minipeek designer follows it live, at 6x speed" width="100%"></p>

### The flow editor

<p align="center"><img src="designer-dark.png" alt="The designer: the manifest on the left, the namespace drawn on the right, a tuning run's candidates in purple, and the activity feed" width="100%"></p>

### From a template link to your own files, all on this machine

Open `http://127.0.0.1:8088/?manifest=<template link or path>`. minipeek asks first, since a manifest can run
code on your machine, then applies it (the same link Mixpeek Studio's apply page takes) and opens Upload. Drop files on it: each one is uploaded locally through Mixpeek's upload
calls (`POST /v1/buckets/{b}/uploads`, then the file, then `.../confirm` with `auto_submit_batch`), becomes an object in
the bucket and is processed into every collection the bucket feeds. **Search them** opens the run page on the
namespace's retrievers. Required id fields the file did not bring (a bucket's unique key) take the file name.

```bash
minipeek up
open "http://127.0.0.1:8088/?manifest=https://mixpeek.com/templates/creative-dna.namespace.yaml"
```

### The run page

<p align="center"><img src="run-light.png" alt="The run page: a retriever's stages with counts and timings, and its results as cards" width="100%"></p>

## Why

Deciding how to decompose your data is an experiment. Do you search whole videos, 3-second segments, scenes, or
windows inside scenes? Which embedding? Does a filter on a field help, or a hop from the segment to its parent?
Answering means trying many variants and scoring each one, which is slow and costly when every variant is a
platform build.

minipeek runs that loop on your machine in seconds, on a sample. When the winner is clear, scale it with Mixpeek:
export it as a namespace manifest and apply it there to build the full corpus, or push the documents you already
built. minipeek is the place to find the right manifest. Mixpeek is where it runs on everything, for every user.

## The loop

```bash
minipeek apply examples/notes.manifest.yaml                           # buckets, collections, retrievers, seed, extraction
minipeek search notes-demo search "a sleepy dog"                      # run a retriever
minipeek eval notes-demo search examples/notes.labels.json            # precision, recall, F1, F2, NDCG@10, per family
minipeek tune notes-demo search examples/notes.labels.json --save-as search_tuned
minipeek export notes-demo -o tuned.manifest.yaml                     # a manifest Mixpeek applies unchanged
minipeek push notes-demo                                              # check, quote, apply on Mixpeek, verify (MIXPEEK_API_KEY)
minipeek push notes-demo --documents                                  # or ship the documents, vectors included
minipeek export notes-demo --mvs ./share                              # or the .mvs files and the manifest
minipeek import-mvs ./share --api https://api.mixpeek.com             # into Mixpeek, from the files alone
```

### Compare extractor pipelines

Open **Experiments** to follow each iteration, filter misses and check held-out scores. The
[extractor trial](extractor-trials.md) runs locally on nine synthetic rows. An optional Cloud run
deploys the same manifest and compares every held-out result. Use `minipeek trial` to compare your own
namespaces against a frozen set of labels. Add `--register NAME@VERSION` to submit a passing declarative
extractor to your private Mixpeek registry and verify the returned version and hashes.

### Move it to Mixpeek in one command

`minipeek push NAMESPACE` takes a namespace that works here to Mixpeek and checks that it answers there. An agent can
run it with no prompts and rerun it until it finishes:

1. **Check.** Before anything is sent, it names each part of the manifest Mixpeek refuses or runs differently, with
   what to change. A MiniLM collection, for example, is accepted by Mixpeek and then never filled, because Mixpeek's
   batch path embeds text with E5; push says so and offers `--documents` or E5.
2. **Key.** `MIXPEEK_API_KEY`, or the key saved by an earlier signup. With neither, `--email EMAIL --accept-terms`
   signs up for one for that person and saves it in `~/.minipeek/cloud.json` (readable by you only). The key is
   never printed.
3. **Quote.** What indexing costs on Mixpeek, from this namespace's object counts. `--max-usd` refuses a push that
   costs more.
4. **Activate.** A new key works once its person does two things: saves a card (nothing is charged) and confirms the
   email Mixpeek sent. push prints both, with the link, and exits 3. Rerun the same command when they are done, or
   pass `--wait 3600` to keep polling.
5. **Apply** the manifest (only what is missing is created), then the documents with `--documents`.
6. **Verify.** The same query on a retriever here and on Mixpeek, top results compared by the bucket's unique key.
7. **Report.** The namespace on Mixpeek and how to reach it: the execute call, MCP and Studio.

```bash
minipeek push notes-demo --email you@example.com --accept-terms --json   # exit 3: the person's two steps
minipeek push notes-demo --json                                           # after them: pushed, verified
```

Exit codes: 0 done, 1 error, 2 refused before anything was written, 3 waiting on the person, 4 no key. `--dry-run`
stops after the plan. Over MCP the same command is the `push_to_mixpeek` tool.

`tune` searches variants of a retriever built from what the namespace has: each layer's vectors alone, every layer
fused, k and score cutoffs, one result per source object, and a hop to a parent layer. It ranks them by F2 minus half
its standard error on two thirds of your queries, then confirms the winner on the held-out third. The winner is saved
only if it beats the baseline on held-out queries and no family of queries gets worse.

Labels are a Mixpeek evaluation dataset, so the same file posts to `POST /v1/retrievers/evaluations/datasets`:

```json
{"dataset_name": "notes-v1", "relevance_field": "note_id",
 "queries": [{"query_id": "q01", "query_input": {"query": "a lazy dog"}, "relevant_documents": ["n01"], "family": "pets"}]}
```

### Held-out stays unseen: groups, development keys and the ledger

**Groups.** Objects cut from one file, or from one job, campaign, translation or paraphrase set, are not independent. An
answer key's object may say `source` (the file) and `family` (the wider group). minipeek splits, folds
(`fit --folds by-source`) and bootstraps by the family, else the source. A `heldout_ids` that puts any group on both
sides is refused when the key loads, before anything is fitted or scored, and the hash split holds out whole groups. A
key with no sources or families splits as it always did. A retrieval dataset's queries do the same with `group`.

**A coordinator's frozen split.** A key may declare each object's `fold`, mark exposed objects `retired: true`, link
families that are one independent group (`links: [[family-05, family-06]]`, say for a shared template), and say
`test: null` when no blind test exists. `minipeek key split KEY --manifest split.json [--link a,b] --out key2.yaml`
writes a split manifest (`folds` or `development_folds`, each with `families` and `objects` or `ads`; `retired`; `test`;
`links`) into a key and refuses any disagreement: an object in two folds or none, a fold whose families are not its
objects' families, an unknown id. Loading the key then refuses a group that spans folds, even under different object
ids. `fit --folds by-source` uses the declared folds, and refuses before training any row of the fold being scored, of
its group, retired or held out; `minipeek key check KEY --fold F --train ids.txt` runs the same check on rows any code
chose. A retired object is scored only with `--split diagnostic`. On a `test: null` key, tuning and
`judge --no-heldout` work, and every final score (a held-out split, judge, choose, the ledger, preflight) is refused.
The independent group (linked families joined with `+`) is the unit sources are counted and resampled by.

**Development keys.** `minipeek key dev KEY --out dev.yaml` writes the key a candidate box gets: the tuning objects
only, with a validation split of their own (whole groups), and no held-out object or answer. `judge --no-heldout` runs
on it. A held-out read on a development key is refused.

**One read per test set, across homes.** A home records its held-out read in its own store, so it refuses a second read
in that home and knows nothing about any other home: a fresh home can read the same test set again. For coordinated runs,
the coordinator keeps one ledger directory and every home that may read held-out points at it
(`MINIPEEK_HELDOUT_LEDGER` or `judge --ledger`):

```bash
minipeek ledger register key.yaml --task scene-cuts-1    # the coordinator opens the task
minipeek judge spec.yaml                                 # spec names task: scene-cuts-1
minipeek ledger status key.yaml
```

The test set is the digest of its held-out objects and answers, so a renamed dataset, key version or extractor is the
same test set. The reservation is an exclusive file create made before scoring: of two concurrent submissions one
scores and the other is refused. The same frozen submission sent again (a retry, a box lost mid-read) resumes, and once
scored it gets the stored result back. The ledger needs a filesystem with POSIX exclusive create (a local disk, or NFS
v3 or later) shared by the homes that read held-out; in practice that is the coordinator's machine, since candidate
boxes need only development keys.

### Hosted models as rivals, across every vendor

A specialty extractor is only the best when it has been measured against the strongest hosted models, from every
vendor that has one. `minipeek hosted` runs each on the same cases as your candidates:

```bash
minipeek hosted list --live        # each vendor's model and how it is reached, and what each released since the table's date
minipeek hosted run spec.yaml      # the plan: vendors, models, calls. Nothing is sent
minipeek hosted run spec.yaml --go # send; writes out/<vendor>.tuning.json and out/rivals.yaml
```

```yaml
key: sections.key.yaml
items: items.json            # {object id: {text, images: [paths], video: path}}: what a model is shown
prompt: prompt.txt           # the instruction, the same for every vendor
schema: prediction.schema.json   # the JSON to answer with, in the form `minipeek measure` reads
out: out/hosted
max_calls: 500
```

The vendor table is data (`minipeek/contract/local.json`, `llm.hosted`): ten vendors, the model each runs with, and
the date those were read. A vendor is reached with its own key when that key is set, else through one aggregator
key that reaches all of them. A vendor with neither is written into `rivals.yaml` under `absent` with the key it
needs, so a comparison states which vendors it lacks. `models: {vendor: id}` pins a model; `--live` reads the public
catalog and lists what each vendor released after the table's date, which is when to rerun.

`rivals.yaml` holds a `baselines:` list to paste into a `minipeek judge` spec: the finalist must then beat every
hosted model by the declared margin. A model sees an object's items and the prompt, never the key's answers. Only
tuning objects are sent unless `--heldout`. Every call may bill and shows the items to that vendor, so check the
data's terms first. Answers are cached per vendor, model, prompt and item. Hosted calls are the one part of the
loop that needs a network; everything else still runs offline.

A large video does not fit inside a request, and an aggregator has no upload service of its own. `minipeek share`
puts a local file in a Mixpeek bucket and returns a signed link that reads it for an hour:

```bash
minipeek share clip.mp4 --bucket shared-files --namespace my-namespace     # {"url": ..., "upload_id": ...}
```

With `share: {bucket: B, namespace: NS}` in a hosted spec, each item's `video` goes to a chat-protocol vendor as that
link. A file is uploaded once per home; later runs ask only for a fresh link. Whoever holds the link can read the
file until it expires, so send it only where the file itself may go. It needs `MIXPEEK_API_KEY`.

### Judge, freeze, evaluate

`minipeek serve` and open `/ui/judge`. Enter your name, pick a retriever and a queue, and label one query at a time:
relevant, partly or not relevant (or a label set of your own), star the best result, or mark nothing fits once the
retriever has answered (a failed run offers Run again). Keys 1 to N label the highlighted result, B stars it, N marks
nothing fits, Enter saves and moves on, Up and Down move between results, Left and Right between queries. Each label is
a Mixpeek annotation written through `POST /v1/annotations/bulk` in the shape Mixpeek's Studio Judge writes:
`payload.query_input` set to the inputs that ran, your name in `metadata.provenance.author` and `metadata.reviewer`,
and `metadata.reviewed: true`. Opening a query you judged before loads your labels, and saving again updates those
annotations in place.

There are three queues. Pasted takes one query per line (a JSON object line is the whole inputs). Recent searches reads
the retriever's executions (`POST /v1/retrievers/{retriever_id}/executions/list`) and runs each again with the inputs
it recorded. Sources disagree lists queries where two authors' latest labels differ on some result, and shows every
result anyone labelled for the query beside the current results. Blind mode, on by default there, hides other authors'
labels until you save the query. The agreement panel counts each author's labels and gives Cohen's kappa for each pair
on the results both labelled. You can also import labels from a JSONL file; imported rows keep their author in
`metadata.provenance.author` and are never marked reviewed.

Freeze dataset calls `POST /v1/retrievers/evaluations/datasets` with `from_annotations`, which reads the annotations
as they stood at that moment, with authors named by `metadata.provenance.author`. People only sets `reviewed_only`, so
a model's labels never become evaluation truth; Sources keeps only the authors you pick. The page then reports the
queries with a right answer, those marked nothing fits, the unresolved ones (no relevant label and no mark, left out of
scores), the labels skipped or filtered out, and warns when fewer than 60 queries have a right answer, since one query
then moves a mean by about 100/N points. A query with no relevant result becomes a no-answer query in the dataset's metadata.
Only those a judge marked "Nothing fits" (label `no_answer`) are scored as no-answer; one where every result shown was
just not relevant is kept but not scored, since its right answer may never have been shown. Evaluate
calls `POST /v1/retrievers/{retriever_id}/evaluations`, runs in the request, and reports Mixpeek's metrics
(`ndcg_at_10`, `recall_at_10`, `hit_at_10`, `map`, `mrr` and so on). When the dataset has no-answer queries,
`overall_metrics` also has `no_answer_queries`, `abstained`, `answered_wrongly` and `abstention_rate`, and with the
`hit` metric `pass_rate_at_<k>`: the share of all queries that got a hit or a correct no-match. `performance.metric_interval` gives each mean metric a 95% bootstrap interval over queries (seeded,
as Mixpeek computes it), which shows how much a small dataset's scores depend on which queries it holds. Labels can be corrected
later with `PATCH /v1/annotations/{annotation_id}`; every change mints a version you can read back. With `MINIPEEK_JUDGE_TASKS=<tasks.json>` the page judges a fixed task file instead.

### Route, release, backtest

A retriever's `planner` block runs as on Mixpeek. With `adaptation: on`, each execute call is served by the cheapest
of the retriever's pipelines that meets `accuracy_target` for the query's family, unless a pin or the call's
`objective.path` names one, and the response's `routing` says which path served and why the others didn't. A
`release` moves one candidate through shadow (the choice is recorded, the default serves), interleave, share and full.
Change the planner, or its `evolution` hold, with `PATCH /v1/retrievers/{retriever_id}`. `POST /v1/retrievers/benchmarks` replays
recorded sessions (executions with interactions) through a baseline and candidate retrievers and reports NDCG and
recall deltas, the paired p-value and latency.

## Decompose in layers

A collection's source is a bucket or another collection, so layers chain. This one cuts each ad at its scene
changes, then cuts every scene into 1-second windows that keep the ad's clock and their lineage to it:

```yaml
collections:
  - name: ad_scenes
    source: {type: bucket, bucket: ads}
    feature_extractor:
      feature_extractor_name: multimodal_extractor
      version: v1
      input_mappings: {video: video}
      parameters: {split_method: scene, scene_detection_threshold: 0.3, run_multimodal_embedding: true}
  - name: scene_windows
    source: {type: collection, collection: ad_scenes}
    feature_extractor:
      feature_extractor_name: multimodal_extractor
      version: v1
      parameters: {split_method: time, time_split_interval: 1, run_multimodal_embedding: true}
retrievers:
  - name: windows_to_ads
    collections: [scene_windows]
    stages:
      - {stage_name: find, stage_id: feature_search, parameters: {searches: [{feature_uri: "mixpeek://multimodal_extractor@v1/vertex_multimodal_embedding", query: {input_mode: text, value: "{{INPUT.query}}"}, top_k: 50}]}}
      - {stage_name: late_only, stage_id: attribute_filter, parameters: {field: start_time, operator: gte, value: 3}}
      - {stage_name: one_per_ad, stage_id: group_by, parameters: {group_by_field: root_object_id, max_per_group: 1}}
      - {stage_name: to_ad, stage_id: traverse_edge, parameters: {follow: lineage, target_collection_id: ad_whole, include_evidence: true}}
```

Split methods are `time`, `scene`, `whole` and `windows`, as in Mixpeek. Descriptions and structured fields
(`description_prompt`, `response_shape`) go to your own model provider. Mixpeek's other tier parameters run locally
too: `run_ocr` reads the text in each segment's frame or each image (Tesseract) into `ocr_text`; `run_transcription`
and `run_transcription_embedding` transcribe speech (Whisper, once per file) into `transcription` and its E5 vector,
for video and audio alike; text_extractor's `split_by` (`sentences`, `paragraphs`, `pages`, `words`, `characters`)
with `chunk_size` and `chunk_overlap` cuts text into passages. A PDF sample is read as text with its pages kept.

`read_exif: true` on a still image writes `taken_at` (ISO 8601, with the camera's UTC offset when it recorded one),
`latitude` and `longitude` (signed decimal degrees), `camera` (make and model), and `width` and `height` (the
picture's pixel size). A field the picture does not carry is null, so a photo with no EXIF still has every key. It
needs Pillow; Mixpeek's hosted extractor does not take this parameter yet.

explore searches these trees itself. Each round it tries every decomposition one change away: a tier added under one
that is there (frames under scenes, the text read from those frames, passages under a document), a tier removed, a
different cut, or a change to the search. When no single change gains, it tries two at once before it stops. The
experiment records the tree it picked (`tree_text`, `depth`), and Open in Designer draws it.

## A language as a manifest

`minipeek language` takes a description of what your things are and how each is taken apart, and writes the manifest
that builds it. The spec is a typed tree of classes. It names no model and no function.

```bash
minipeek language film.spec.yaml --llm <record> --plan        # print the plan and stop
minipeek language film.spec.yaml -o film.manifest.yaml        # write the manifest and film.manifest.plan.json
minipeek language film.spec.yaml ./films --llm <record>       # the same, then applied to the folder's files
```

```yaml
start: {class: film, has: {film/file: video}}
tree:
  class: film
  name: Film
  breakdowns:
    - key: film/timed
      required: true
      slots:
        - key: film/line
          required: true
          holds:                       # parts of this thing: a collection under its parent
            class: part/line
            many: true
            breakdowns:
              - key: part/span
                required: true
                slots:
                  - {key: span/start, required: true, type: seconds}      # a value
                  - {key: span/end, required: true, type: seconds}
              - key: line/said
                required: true
                slots:
                  - {key: line/words, required: true, type: text}
                  - {key: line/mood, required: true, list: moods}         # a label from a closed list
                  - {key: line/by, points: {class: person}}               # a thing of its own
lists:
  moods:
    name: Mood
    values:
      - {id: mood/calm, label: Calm, says: Unhurried.}
      - {id: mood/tense, label: Tense, says: On edge.}
```

How each part of the manifest is decided:

- **Layers.** Every slot that `holds` parts or `points` at a thing becomes a collection whose source is its parent's
  collection, to the tree's full depth. Each run prints the depth of every branch.
- **Plugins.** Every extractor a manifest names is a plugin record from the registry, named by its own name:
  `extractors: [{name: <name>, version: v1, source: {marketplace: <name>}}]`, the spelling Mixpeek's manifest takes.
  A record with code (the keys it reads, the keys it writes, whether it makes pieces, pinned requirements) is fetched,
  given an environment of its own and run. A record with no code that names a model and writes a vector embeds with
  that model. A record with neither stores the fields it is given. No built-in extractor is named, and the namespace
  lists the plugins it uses. `MINIPEEK_REGISTRY_CATALOG` points at a local registry file (`models` and `plugins`).
  The older `source: {catalog: <record id>}` is still read.
- **Choosing.** A function must fit a place by type. Among functions of one kind, the measured evidence in their
  records chooses (the same metric on the same dataset). A judge record (`--judge`, default `--llm`) then says whether
  the function's pieces are the parts the spec describes; its answers are cached, so a second run asks nothing.
- **The LLM record.** A required place no function makes is filled by the record `--llm` names, asked in the spec's
  own words. The plan lists every such place. A required place nothing can fill is reported unmet with the reason.
- **Taxonomies.** A closed list becomes a label collection, a lookup retriever and a taxonomy that joins each piece to
  its nearest row by retrieval, in the run. Required lists are joined; `--optional-lists` joins the rest.
- **Indexes.** Every layer gets one index per kind of thing its pieces hold (words, a picture, a sound, a face), each
  a plugin record that writes a vector, chosen by the rank of the model it names. A layer that holds only a video
  gets its pictures from a plugin record that turns a video into its distinct frames.
- **Search.** `pieces_by_text`, `pieces_by_image` and `pieces_by_audio` search every layer at once and return pieces
  with their layer, span, parent and root. `roots_by_*` return the roots ranked.

`--given FILE.yaml` hands a place's function its parameters (labels to look for, say). The plan file records, for
every place, what filled it, what chose it and why.

## The entry-point matrix

`matrix/scenarios.yaml` lists the ways a person might start: products, mixed-modality rows (a mission's text,
photos and videos), video stories, meeting audio, page images, whole PDFs, abstracts, and synthetic sets; with
labelled examples, the questions alone (an LLM judge decides), nothing, a noisy copy, or five files; scored by F2,
F1, NDCG, MRR, a latency budget or the judge. `python scripts/matrix.py` runs each row in a process of its own and
scores the winner against the naive decomposition on the truth explore never tuned on, recording rounds to diminishing
returns, the tree, wall time, peak memory, cost and whether it was one shot. CI runs the synthetic rows
(`--ci`) and fails when one that was one shot no longer is. The latest full run is in `matrix/decomposition-results-2026-12-07.md`; `matrix/results.md` is API coverage (`scripts/api_coverage.py`).

## What wins here runs on Mixpeek, measured

`scripts/parity.py` applies one manifest to minipeek and to a Mixpeek API, runs the same queries on both, and
compares the rankings. On Mixpeek's standalone image, with the e5 model both sides run:

| leg | what moves | queries with the same top 5, in order | largest score difference |
|---|---|---|---|
| manifest | minipeek's exported manifest, applied to Mixpeek, which extracts the seed itself | 8 of 8 | 1.8e-7 |
| documents | minipeek's documents, vectors and lineage, written with Mixpeek's BYO upsert | 8 of 8 | 1.8e-7 |
| mvs | the .mvs files minipeek wrote, imported into Mixpeek from the files alone (`minipeek import-mvs`) | 8 of 8 | 1.8e-7 |
| back | Mixpeek's own export of the manifest leg's namespace, applied to minipeek | 8 of 8 | 0 |

The score differences are float32 rounding. The run's record is [`docs/parity-2026-12-03.json`](parity-2026-12-03.json).

Stage parameters have one source: Mixpeek's own parameter models.
[`minipeek/contract/stage_catalog.json`](../minipeek/contract/stage_catalog.json) is generated from them in Mixpeek's
repo, with every parameter's default, whether it is required, and the values an enum allows. minipeek fills each
stage's parameters from that file before the stage runs, and refuses what Mixpeek refuses (a missing required
parameter, a value outside an enum), so a default changed in Mixpeek changes here when the file is regenerated.
`tests/test_catalog.py` fails if a stage's code names a default other than Mixpeek's. Mixpeek's CI checks the same
file against its models, minipeek's routes against its OpenAPI spec, and minipeek's example manifests against its
manifest model ([`minipeek/contract/`](../minipeek/contract)).

## Fast and small

### On real data, with real models, end to end

`scripts/lifecycle.py` runs the whole loop on [`examples/products`](../examples/products): 38 products, 53 product
images and 6 regions cut from room shots, from Amazon Berkeley Objects (CC BY 4.0), with 53 labelled queries. It
ran on a MacBook (Apple Silicon, native) with the models Mixpeek runs, via ONNX:

| step | what | result |
|---|---|---|
| inputs | three tiers (product text, images, regions) and the queries graded by product, a third held out | 35 tuning, 18 held-out |
| baseline | product name, e5, one tier | tuning F2 0.512 |
| iterate | the whole listing as text; MiniLM instead of e5; images (SigLIP) as a second tier; regions as a third; max fusion | best: listing + images, F2 0.559 |
| select | `tune` on the winner, then held-out against the baseline | F2 0.544 → 0.610, F1 0.385 → 0.446: pass |
| scale | the winner exported as .mvs + manifest, imported into Mixpeek from the files, held-out queries run there | 18 of 18 queries with the same top 5 |

The whole run took 71 s: 27 s for every minipeek step on the laptop, and 41 s for the import and the 18 queries on Mixpeek. Repeating a variant is
nearly free: every text and image is embedded once per process and cached by content, so a second variant's apply
takes 0.2 to 0.9 s and a tune of about 30 candidates takes 3 s. Peak memory was 3.3 GB, nearly all of it the four
models' weights (e5-large alone is 1.7 GB). The run's record is
[`docs/lifecycle-2026-12-03.json`](lifecycle-2026-12-03.json).

### Fast iteration, measured

Every explore round records its wall time per phase, CPU time, peak memory, and model work: embeddings computed
and served from cache, rerank pairs, LLM calls and their cost. The Experiments page shows them. Embeddings are cached
on disk by content, so a corpus is embedded once across runs, and a second explore in the same store waits for the
first.

`scripts/bench_fixed.py` runs one fixed set end to end (300 notes, 30 images, 4 videos, 30 searches, hash embedder)
and CI holds every change to it. Time to first result, time per iteration and peak memory can't get more than 50%
worse than [`docs/bench-baseline.json`](bench-baseline.json). On this repo's last two versions, on a laptop:

| fixed set | before (1adf7f2) | now |
|---|---|---|
| decompositions tried | 23 | 28 |
| total | 28.36 s | 10.33 s |
| time per iteration | 1.233 s | 0.237 s |
| time to first result | not measured | 0.806 s |
| CPU | 19.06 s | 8.36 s |
| peak memory | 69.2 MB | 69.9 MB |

What made the difference:
- **Layer reuse.** One working namespace per run: a retriever change builds nothing, and a new layer extracts only
  itself.
- **Bulk seeding.** Objects are written in one commit, with the unique key indexed once instead of scanned per object.
- **Embeddings.** Texts are batched by length, models are warmed before latency is timed, and results are cached on
  disk.

### The loop itself

`scripts/profile_lifecycle.py` times one pass on 4 generated videos decomposed into 5 layers (76 documents, one layer
cut from another), then 120 queries, an eval, a tune, an export and a re-apply, with the hash embedder:

| phase | wall | processes started |
|---|---|---|
| decompose, 5 layers | 1.0 s | 28 ffmpeg |
| query | 0.22 ms each | 0 |
| eval | 2 ms | 0 |
| tune (two rounds of variants) | 24 ms | 0 |
| export | 6 ms | 0 |
| re-apply into a new namespace | 0.8 s | 20 ffmpeg |

Peak memory was 55 MB. Each video's frames are read in one ffmpeg pass for every segment of every layer, a child
layer reads its parent's span from the source video with nothing re-encoded, and a clip is cut only when a model
needs to watch it. 50,000 documents with 256-dimension vectors write in 1.0 s and reopen in 0.8 s.

## Every Mixpeek stage

All 38 stages run by their Mixpeek `stage_id` and parameter names:

| kind | stages | runs |
|---|---|---|
| filter | `feature_search` (rrf, dbsf, weighted, max fusion), `attribute_filter` (with `natural_language`), `llm_filter`, `query_expand`, `agent_search` | in process; model calls go to your provider |
| sort | `sort_attribute` (with `score_boosts`), `sort_relevance`, `score_normalize`, `mmr`, `rerank`, `maxsim_rerank` | in process; `rerank` uses a local cross-encoder when installed |
| reduce | `limit`, `score_threshold`, `group_by`, `deduplicate`, `sample`, `aggregate`, `temporal`, `moment_group`, `cluster`, `summarize` | in process (`cluster` beyond kmeans needs scikit-learn) |
| apply | `traverse_edge` (edges, lineage, time overlap), `unwind`, `json_transform`, `rag_prepare`, `cross_compare`, `document_enrich`, `llm_enrich`, `agentic_enrich`, `classify`, `taxonomy_enrich`, `code_execution` | in process; `code_execution` runs your code in a local subprocess with a timeout and memory limit |
| outside services | `api_call`, `web_scrape`, `external_web_search` (Exa), `external_reverse_image` (SerpAPI), `sql_lookup` (a local DuckDB or SQLite file) | call the service they name, with your key |
| marketplace | `subscribed_listing` | refused with a reason: a listing runs on Mixpeek |

A stage that can't run says why. It never answers with a quietly empty list.

## Any model, workflow or code as an extractor

Drop a file in `~/.minipeek/plugins` (or `MINIPEEK_PLUGINS`). A Mixpeek declarative plugin works unchanged:

```yaml
name: product_copy_embedder
version: v1
extends: text_extractor/v1
input: {field: content}
output: {vector_index: {model: all_minilm_l6_v2_v1}}
```

Or register any Python function:

```python
from minipeek import extractor

@extractor("caption_stats", "v1", vectors={"len_vec": 2})
def run(row, params, ctx):
    text = row.get("caption") or ""
    return [{"words": len(text.split()), "_vectors": {"len_vec": [len(text), len(text.split())]}}]
```

Its vectors are searchable as `mixpeek://caption_stats@v1/len_vec`, and a manifest names it like any extractor. To search them by text or
image, and to use them for a taxonomy's labels, pass `query=fn(value, kind, output)`, which embeds a query in the same space.

Or name a plugin record from the registry. A record carries its contract and, where it has code, its pinned
requirements and code; a manifest declares it once, by the record's own name:

```yaml
extractors:
  - {name: <plugin name>, version: v1, source: {marketplace: <plugin name>}}
```

A code record's answer depends on the libraries under it. An OCR record shared about 89% of its texts between its
image's libraries and a Mac's newer ones on the same 20 ads. So where you can pull the record's image, minipeek runs the
record in it, the way Mixpeek does: no network, its files read-only, a writable `/tmp`. Elsewhere it runs on this
machine's tools and says that its answer can differ from Mixpeek's. When model records name the record's plugin in
`mixpeek_wiring.extractors`, minipeek fetches the files they list at their pinned commit, checks each sha256 and hands the function that folder as `weights_dir`.

| Setting | What it does |
|---|---|
| `MINIPEEK_FUNCTION_IMAGES` | A JSON file of `{record id: image@sha256:...}`. Registry records do not name their image yet. |
| `MINIPEEK_FUNCTION_RUNTIME` | `auto` (the default: the image when it can run here, else this machine), `image` (the image or an error), `host`. |
| `MINIPEEK_DOCKER_CONTEXT` | The docker context to run images in. Media and `MINIPEEK_HOME` must sit in a folder it shares with its VM. |

On Apple silicon a `linux/amd64` image runs under emulation. minipeek says so when it picks the image, and reports how
long the first item took.

## Models

| feature URI output | local model | dimensions | `push --documents` |
|---|---|---|---|
| `multilingual_e5_large_instruct_v1` | `intfloat/multilingual-e5-large-instruct`, with Mixpeek's `query:` and `passage:` prefixes | 1024 | yes |
| `all_minilm_l6_v2_v1` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | yes |
| `google_siglip_base_v1` | `google/siglip-base-patch16-224` | 768 | yes |
| `vertex_multimodal_embedding` | a stand-in: SigLIP base (Vertex is hosted, so its scores differ) | 768 here, 1408 in Mixpeek | no |

`push --documents` sends your vectors as they are, so it takes only those made by the model Mixpeek runs for the
same output. It refuses, before writing anything, vectors from the stand-in above (every `multimodal_extractor@v1`
image and video layer), from the hashing embedder, or with a dimension the Mixpeek index does not have. Push those
namespaces without `--documents` and Mixpeek extracts them with its own models. MiniLM goes the other way: Mixpeek takes its vectors with `--documents`, but does not embed
with it in batch or at query time today, so push names that gap before it sends anything. The table is
[`minipeek/contract/embeddings.json`](../minipeek/contract/embeddings.json), which Mixpeek's CI checks against its
extractors.

Install them with the `models` extra (`pip install "minipeek[models] @ git+https://github.com/mixpeek/minipeek"`):
onnxruntime, tokenizers and Pillow, with no torch: about 110 MB of libraries, against about 1 GB for a torch install. The models' own ONNX exports are fetched
once from Hugging Face. They match the PyTorch models to within 3e-7, so vectors made here line up with Mixpeek's.
On Apple Silicon, use a native (arm64) Python: under Rosetta everything runs several times slower. With
`MINIPEEK_EMBEDDINGS=hash`, or without the model libraries, minipeek uses a deterministic hashing embedder: fast and
dependency free, good for wiring and tests, and no guide to quality. Every document records which embedder made its
vectors.

Descriptions, `llm_enrich` and the other model stages call your own provider: set `GEMINI_API_KEY`,
`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, or pass a stage's own `provider` and `api_key`.

## The files are .mvs

Every namespace is stored in [.mvs](https://github.com/mixpeek/mvs-format), the format of
[Mixpeek's vector store](https://docs.mixpeek.com/vector-store/storage-format), version 2: the same objects Mixpeek
keeps in your bucket, written byte for byte to its spec. Each write is one commit object, created once and never
changed:

```
~/.minipeek/mvs/ns/<namespace_id>/
  exists.json                     {"format": 1, "created_by": "minipeek 0.1.0"}
  wal/<desc(n)>.wal               commit n: MVS2WAL1 header, the ops, an xxh3-64 footer
~/.minipeek/state/ns/<table>/     minipeek's own state, also MVS (below)
```

minipeek writes and reads through the format's own library, [mvs-format](https://pypi.org/project/mvs-format/), a
pinned dependency imported as `mvs_format`, a name Mixpeek's server package (`mvs`) cannot shadow. Every vector kind the format defines is stored as that kind: dense, sparse (`{indices, values}`)
and multi-vector (a list of token or patch vectors, searched by exact MaxSim). A search on a sparse or multi-vector
field takes its query as vectors (`input_mode: vector`). `tests/test_format_structures.py` writes, reads back with the
format's reader, and searches each kind the pinned release defines, so a release that adds one fails CI by name until
minipeek handles it.

A document is one point, as on Mixpeek: its id is the `document_id`, its vectors are named by vector index, and its
payload is the document (`document_id`, `collection_id`, your fields at your paths, `metadata`, `_internal`). A
bucket's objects are points of its system collection, `mvs_bucket_<bucket_id>`. A write commits only what changed,
and a second process (an MCP agent, the CLI) reads the commits it hasn't seen, so everything sees one namespace.

Every push, minipeek's CI writes namespaces and checks each one twice with the open format's own tools from
[mvs-format](https://github.com/mixpeek/mvs-format). Its Rust validator (`mvs v2-fsck --strict`) must find nothing
wrong, and its Python reader must hold the same documents minipeek holds. That same Python reader puts any `.mvs`
namespace in DuckDB, Polars, pandas, DataFusion or Ray (`pip install mvs-format`; `mvs.duckdb("./plane")`).
Mixpeek's MVS shard compacts minipeek's namespaces with its own compactor into a chain entry, a generation and
its blobs. The shard's fsck is clean on the result, and mvs-format's validator finds nothing wrong
([`conformance/compacted`](https://github.com/mixpeek/mvs-format/tree/main/conformance/compacted)). So what minipeek
writes becomes the data Mixpeek serves, with nothing translated.
minipeek's commits are also checked against Mixpeek's own code: `tests/fixtures/mvs-shard/` holds commit objects the MVS
shard's encoder wrote, and the tests require minipeek to decode each one to the same ops and to encode the same ops
to the same bytes.

### What minipeek keeps, and where

Everything minipeek keeps for itself is MVS too. Each state table is an MVS namespace in a second plane,
`~/.minipeek/state`, so it never shows up as a data namespace. A row is a point: its id is the row's key and its
payload is the row. One write is one commit, so a resource and the batch written with it land together.

| table | rows |
|---|---|
| `store` | `namespace:<id>`: each namespace's record |
| `ns-<namespace_id>` | `resource:<kind>:<id>`, `batch:<id>`, `upload:<id>`, `adapter:<bucket_id>`, `taxonomy_run:<id>` |
| `trials` | `trial:<dataset>:<n>`: every `minipeek measure` run |
| `keys` | `key:<dataset>@<version>`: when an answer key was frozen and first tried |
| `revisions` | `revision:<namespace>:<n>`: every applied manifest |
| `experiments` | `experiment:<id>`: explore runs and extractor trials |

`minipeek inspect` lists every table and namespace with its rows and head. `minipeek inspect trials` prints one's rows
as JSON lines (vectors as their lengths; add `--vectors` for the values). mvs-format's reader reads the state plane
like any other. A store an older minipeek wrote as JSON files is imported the first time it opens, and each file it
read is renamed to `<name>.imported`.

A restart reads each namespace's checkpoint and the commits written after it, not every commit since the namespace
began. Checkpoints sit in `<plane>/.checkpoints/<namespace_id>/` beside the namespaces, so the planes stay plain MVS
v2 for any other reader, and one is rewritten after 200 commits (`MINIPEEK_CHECKPOINT_EVERY`) have been read past it.
Deleting them costs one full read. minipeek writes no generation, so the write log itself keeps every commit: when
you import a library, upload many objects per call (`POST /v1/buckets/{bucket}/objects/batch`), since each
single-object upload is one commit file.

These stay files, and why:

- **Uploaded media** (`namespaces/<name>/uploads/<id>/<file>`) and uploaded model archives (`models/<namespace_id>/`):
  they are the bytes themselves.
- **Files you name on the command line**: answer keys and their `.sources.json`, `--out` and `--score-report`
  reports, records you add evidence to, exports (`export --mvs`, integrity manifests), a trial's work directory, a
  `--record` call log, a trained model's folder.
- **The winner's manifest of an explore run** (`experiments/<id>.manifest.yaml`): an exported manifest, made to be
  read and applied.
- **Snapshots** (`snapshots/<namespace_id>/<id>/`): a copy of a namespace whose record names the sha256 of each
  file beside it. They are restored and cloned from as a set.
- **Credentials** (`cloud.json`, `connections.json`): API keys and secrets, kept in files only you can read (mode
  0600). A log anyone can inspect is the wrong place for them.
- **Caches** that can be thrown away and made again: downloaded media, clips and transcripts, model weights and
  registry listings, function environments and their results, kept LLM and judge answers (`llm-answers.json`,
  `language-judgements.json`).
- **The activity feed** (`events.jsonl`): the UI follows it as it grows, and it is trimmed to its newest half past
  20 MB. Nothing reads it back as the truth about the store.

### SQL engines

`.mvs` is read by SQL engines in place, with no export and no second copy. The
[mvs-format](https://github.com/mixpeek/mvs-format) repo defines how each collection reads as a SQL table
([`spec/sql-tables.md`](https://github.com/mixpeek/mvs-format/blob/main/spec/sql-tables.md)). The table is named
after the collection, and its columns are `document_id`, `collection_id`, your fields at their own paths,
`metadata`, `_internal` and the vectors. A field the API exposes at `x.y` is the column `x.y`.

minipeek follows that mapping. `minipeek sql` hands each collection to DuckDB as that table, straight from the
`.mvs` files. `minipeek sql --postgres` starts a PostgreSQL that reads every namespace in place; Trino, ClickHouse,
DuckDB and postgres_fdw (so RDS, Cloud SQL, Supabase and Neon) connect the same way, through the mvs-postgres image
([mvs-format `docs/sql/`](https://github.com/mixpeek/mvs-format/tree/main/docs/sql)). Each of those engines matched
the Python reader on a live `~/.minipeek` plane and on a `minipeek export --mvs` share. mvs-format's validator also
checks minipeek's namespaces: `mvs v2-fsck` finds no failures.

```bash
minipeek sql notes-demo "select topic, count(*) from notes_e5 group by 1"   # each collection is a table
minipeek sql --postgres                                            # a read-only PostgreSQL over every namespace
minipeek export notes-demo --mvs ./share                           # the .mvs files, plus the namespace manifest
minipeek import-mvs ./share --api https://api.mixpeek.com           # into Mixpeek, from the files alone
```

## The UI, the API, MCP

- **UI** at `/`. The Extractors page is the trial board: every attempt at an extractor with its score, baselines, cost,
  time and search quality, and where the answers it was scored against came from. The designer draws the namespace from its manifest as you type. With Live on, it follows the
  namespace while anything changes it: an agent over MCP, the CLI or a tuning run. Each candidate a tuner scores
  appears beside the retrievers with its F2, and the activity feed lists every decision. The run page executes a
  retriever with a form built from its input schema, and shows each stage's counts and timing, the results with video
  clips at their time range, scores and evidence. Light and dark.
- **Walkthrough**: a small YAML or JSON file that shows a namespace in a few steps. Each step has a title, a sentence
  or two (`says`) and a view: `browse` (a collection's documents, with an optional `filter`), `run` (a retriever on
  given `inputs`, and `also_run` for a second retriever beside it, such as the first stage alone), `taxonomy` (its
  list, its lookup retriever, where it is applied and the field it writes) or `graph`. Start the server with
  `MINIPEEK_WALKTHROUGH=<file>` and a Walkthrough link appears; `#/walkthrough/2` opens step 2. A step that names
  something the namespace lacks says so on the page. Try it:
  `minipeek apply examples/talks.manifest.yaml`, then
  `MINIPEEK_WALKTHROUGH=examples/talks.walkthrough.yaml minipeek serve`
  ([the file](../examples/talks.walkthrough.yaml)). `#/run/<retriever>` and `#/browse/<collection>` open those pages on
  one retriever or collection.
- **API** under `/v1`. Where Mixpeek has the same call, minipeek uses its path, body and `X-Namespace` header. Point a Mixpeek client at
  `http://127.0.0.1:8088`. The OpenAPI spec is at `/openapi.json`. `/healthz` answers as soon as the server is up;
  `/readyz` answers 200 once every namespace has been read at start (503 with the progress until then), so a client
  that waits for it never meets a slow first read.
- **A page of documents with only the fields you show**: pass `select`, as on Mixpeek. A photo grid needs a fraction
  of each document:

  ```bash
  curl -s -X POST http://127.0.0.1:8088/v1/collections/<collection>/documents/list -H 'X-Namespace: photos' \
    -H 'Content-Type: application/json' \
    -d '{"limit": 200, "select": ["document_id", "image_url", "taken_at"], "return_presigned_urls": true}'
  ```

- **Media links**: with `return_presigned_urls: true` a document's local file comes back as a link to this server,
  `/minipeek/media/<namespace_id>?ref=<file>`, as Mixpeek returns a signed URL, and the stored path stays beside it as
  `<field>_ref` (for example `image_url_ref`), the value `/ui/media?ref=` takes. Links start with the address the
  request came to, or with `MINIPEEK_PUBLIC_URL` when it is set, for a minipeek behind a proxy. Add `w=<pixels>` to
  either media route for a still no wider than that (16 to 4096), made once and kept in the cache: a grid of 200 px
  tiles asks for `w=200` instead of loading each 1,024 px preview.
- **MCP**: `claude mcp add minipeek -- minipeek mcp`. Tools: `apply_manifest`, `describe_namespace`,
  `execute_retriever`, `evaluate_retriever`, `tune_retriever`, `export_manifest`, `push_to_mixpeek`, `list_documents`, `run_cluster`,
  `sql`, `explore`, `import_signals`, `experiments`. Give an agent your data and your questions, and watch it
  iterate in the designer.
- minipeek runs on one machine. It isn't a server for production traffic, and it has no auth: it binds to
  127.0.0.1.
- Search is exact (a matrix product), which is right up to a few hundred thousand vectors per collection.
- Transcription needs the `whisper` command and OCR the `tesseract` command; explore tries those tiers only where they
  are installed, and a collection that asks for one without it fails its batch with the reason.
- The alert, trigger and webhook sections of a manifest are kept for Mixpeek and not run here; apply reports them as
  skipped. A retriever's `planner` does run (routing, pins and release stages, see `minipeek/planner.py`), but an
  unmeasured path's cost is its stage count, since minipeek has no explain cost model.

