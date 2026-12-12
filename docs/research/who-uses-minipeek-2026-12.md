# Who would use minipeek for a purely local experiment? (December 2026)

This note asks which data scientists and ML or AI researchers would pick minipeek for a project that runs entirely on
their own machine, what each of them does day to day, and what minipeek lacks for that work. It judges minipeek as a
local tool only. Hosted Mixpeek is out of scope, so manifest portability counts for little here.

Every claim about minipeek below was checked against the code at commit `742d928` (file paths given). Claims about
how researchers work cite the sources listed at the end.

## What minipeek actually offers a local researcher

Checked in the code, with the corrections that matter:

- **Decomposition into tiers with lineage.** Video splits by `time`, `scene`, `whole` or `windows`, and a collection
  can take another collection as its source, so scenes can be cut into windows that keep their parent and clock
  (`minipeek/extract.py`). Images split into a `tile_grid` or overlapping `regions`. Both are fixed geometric crops.
  There is no general object detector in the extractor path: Grounding DINO appears only as a model card
  (`minipeek/_cards.py`). Face detection and identity run locally through insightface's SCRFD and antelopev2
  (`minipeek/faces.py`). Audio gets Whisper transcription (the `whisper` command must be installed), CLAP segment
  fingerprints and Chromaprint. Text gets `split_by` chunking. PDFs keep their pages and blocks.
- **38 retriever stages** run in process, including hybrid fusion (rrf, dbsf, weighted, max), BM25, cross-encoder
  rerank, `mmr`, `group_by`, `deduplicate`, `traverse_edge` over lineage, `temporal`, `moment_group`, `cluster` and
  `code_execution` (`minipeek/stages_all.py`). `maxsim_rerank` exists, but no extractor writes per-token document
  vectors, and the query side embeds each word separately with a single-vector model. Late interaction is a scoring
  stage only, with no ColBERT or ColPali encoder behind it.
- **Evaluation.** Labelled query sets in a BEIR-like JSON, with F1, F2, NDCG@10, MRR, recall and precision, per-family
  breakdowns, and 95% bootstrap intervals over queries (`minipeek/evaluations.py`). `explore` reports a one-sided sign
  test on the held-out third (`minipeek/explore.py`). The session benchmark route has a paired t-test
  (`minipeek/benchmarks.py`). A paired comparison of two evaluations (`baseline_evaluation_id`) is refused as not
  implemented.
- **Judging.** `/ui/judge` labels query-result relevance, with blind mode, Cohen's kappa between authors, versioned
  annotations and frozen datasets. It labels whole results. It has no box, polygon or time-span annotation.
- **explore and tune.** A greedy, one-change-at-a-time search over decompositions (model, tiers, cuts, fusion, BM25,
  reranker) scored on labels, confirmed on a held-out third, with a label audit that sets aside likely mislabelled
  queries. Candidate models come from a registry lookup that is on by default and sends the goal's words over the
  network unless `MINIPEEK_REGISTRY=off` (`minipeek/registry.py`).
- **Models.** ONNX embedders (e5, MiniLM, BGE small, SigLIP) and rerankers run on onnxruntime's
  `CPUExecutionProvider` only (`minipeek/embed.py`). Hub image embedders (CLIP, SigLIP, SigLIP2) and Hub
  cross-encoders run through transformers when declared in a manifest (`docs/PARITY.md`). Local LLM steps run through
  MLX on Apple silicon.
- **Training.** `minipeek train` distils a MiniLM cross-encoder from LLM teacher grades and fits a logistic no-match
  flag (`minipeek/train.py`, `docs/TRAINING.md`). `docs/TRAINING.md` says plainly: "No embedder fine-tune yet." The
  miniray torch helper picks CUDA or CPU and never MPS (`minipeek/miniray/ray/train/torch.py`). The `train.py`
  docstring points at a `minipeek[train]` extra that `pyproject.toml` does not define (the extra is called `torch`).
- **Storage and export.** One `.mvs` directory per namespace. `minipeek sql` queries collections in DuckDB, `minipeek
  sql --parquet DIR` writes each collection to Parquet, and the `mvs-format` reader loads a namespace into pandas,
  Polars or DuckDB.
- **Scale.** Search is exact, a matrix product followed by `argsort` (`minipeek/mvs_provider.py`). The README puts the
  ceiling at "a few hundred thousand vectors per collection". There is no ANN index.
- **Python.** `minipeek.local()` returns the in-process `Service`, whose methods take Mixpeek request bodies as dicts
  (`minipeek/__init__.py`, `minipeek/service.py`). It is undocumented and the repo has no notebook examples.
- **Benchmarks.** The matrix builds small sets (SciFact through `mteb/scifact` on the Hub, 60 queries over 1,500
  abstracts; product photos; newsreels; meeting audio; document pages; synthetic notes) in `matrix/build.py`. There is
  no general BEIR, MTEB or ir_datasets loader.
- **Licence.** MIT with the Commons Clause since 0.1.1. Researchers can use and modify it freely; it does not meet
  the OSI definition of open source, which some labs and funders check. Releases 0.1.0 and 0.1.1 remain Apache-2.0.

## The personas

Picture one lab with seven people in it. For each: what they do, which tools they use today, what minipeek already
covers and what it lacks.

### 1. The multimodal and video retrieval researcher

Works on text-to-video retrieval, moment retrieval and video question answering over long footage. The open problem
in this area is granularity: which frames or segments to sample and embed. Uniform sampling of 32 frames from a
30-minute video leaves about 50 seconds between frames, and several 2025 papers propose adaptive or query-aware
sampling for that reason [V3, V4, V5]. Keyframe sampling now has its own benchmark [V6]. MSR-VTT, the standard
benchmark, has false negatives and is close to saturated [V7].

Tools today: PySceneDetect for shots [V1], decord or now TorchCodec for decoding [V2], open_clip or SigLIP for
frame embeddings [R3], FiftyOne for browsing video datasets [D1], CVAT or Label Studio for time-span labels [V8, V9],
and ad hoc scripts for R@k.

A typical local experiment:
1. Detect shots in a few hundred videos.
2. Sample frames per shot or per fixed window, at several rates.
3. Embed frames with CLIP or SigLIP and pool them per clip; transcribe speech; OCR on-screen text.
4. Score text-to-clip retrieval at several granularities and fusions.
5. Inspect failures, relabel some segments, and rerun.

What minipeek does well here. This is the closest match to what minipeek was built for. Steps 1 to 4 are a manifest:
scene and window tiers that chain from each other, SigLIP frames, Whisper transcripts and Tesseract OCR as sibling
fields, `traverse_edge` to roll a window hit up to its scene or video, `group_by root_object_id` for one hit per
video, and `temporal` and `moment_group` stages. `explore` searches the granularity question directly (whole, 2 s,
5 s, 10 s, scenes, or two together) and keeps a change only when held-out labels improve. Frames for every tier come
from one ffmpeg pass per video (README, "The loop itself"). The `.mvs` files and Parquet export keep every segment's
lineage for later analysis.

What is missing or awkward:
- No standard video benchmark loaders (MSR-VTT, Charades-STA, ActivityNet Captions, QVHighlights), and no
  temporal-IoU relevance, so a moment-retrieval result is judged by document id only.
- Frame sampling is limited to the split methods; no per-shot keyframe count, uniform N per clip, or
  query-aware sampling as a tier parameter.
- Embedding is CPU-only on ONNX. Embedding every frame of hundreds of hours on CPU is slow, and the transformers path
  for Hub image models does not choose MPS or CUDA explicitly.
- No pooling options across frames inside a segment (mean, max, attention) as a declared parameter.
- No way to label a time span, a box or a frame in the judge UI.
- No video-language model as an extractor beyond the LLM description step through a provider.

### 2. The information retrieval and RAG pipeline researcher

Studies chunking, hybrid retrieval, rerankers, query expansion and, more recently, automatic search over RAG
configurations. AutoRAG framed RAG configuration as AutoML-style greedy module search [I10], and 2026 follow-ups
extend it to declarative and agentic tuners [I11, I12].

Tools today: ir_datasets for corpora and qrels [I2], Pyserini or bm25s for BM25 [I1, I5], FAISS for dense
indexes [I8], ColBERT, PyLate or RAGatouille for late interaction [I6, I7], ir_measures, trec_eval or ranx for
metrics [I3, I4], and Ragas or ARES for answer quality [I9]. Pyserini needs Java 21 and FAISS has no GPU build on
macOS [I13], which are real local frictions.

A typical local experiment:
1. Load a BEIR or TREC collection with qrels through ir_datasets.
2. Build a BM25 run and one or more dense runs.
3. Write TREC run files and score them with ranx or ir_measures.
4. Fuse runs, add a reranker, and test each change against the baseline with a paired test.
5. Report a table with significance markers.

What minipeek does well here. The retriever is a declarative pipeline, so fusion method, BM25, rerank, `mmr`,
dedupe and score thresholds are parameters in YAML. `tune` and `explore` are a working implementation of the
greedy configuration search AutoRAG describes, extended to multimodal tiers, which those papers do not cover. Held-out
confirmation, bootstrap intervals, the sign test and the label audit are more statistical care than most local RAG
tooling gives. Document pages and PDFs decompose with lineage, so "chunk versus page versus document" is one more
variant.

What is missing or awkward:
- No loader for BEIR, MTEB retrieval tasks or ir_datasets beyond the SciFact sample in the matrix.
- No TREC run or qrels export, so results cannot go straight into ranx, ir_measures or trec_eval, and runs from other
  systems cannot be scored by minipeek.
- No paired significance test between two configurations with multiple-comparison correction. ranx offers paired
  t-test, Fisher randomization and Tukey HSD in one call [I4]. minipeek has a sign test inside explore and refuses
  `baseline_evaluation_id`.
- Exact search caps the corpus at a few hundred thousand passages. MS MARCO (8.8M passages) or the larger BEIR sets
  are out of reach.
- No local late-interaction encoder, so ColBERT-style baselines need another tool.
- Answer-level RAG evaluation (faithfulness, answer correctness) is outside minipeek; the LLM judge scores retrieval
  relevance.

### 3. The test-collection and benchmark builder

Builds labelled evaluation sets: judges query-result pairs, measures agreement, freezes versions, and publishes. This
persona overlaps with the first two but has its own daily work. LLM judges are inconsistent across repeated runs and
agree with each other at moderate kappa [I14, I15], so human judgments and agreement statistics still matter.

Tools today: Label Studio or Argilla-style tools for labels [D7], spreadsheets, trec_eval for scoring, and
hand-rolled kappa.

A typical local experiment:
1. Pool candidates from several systems for each query.
2. Have two or three people judge them, blind to each other.
3. Measure agreement, adjudicate disagreements, freeze a version.
4. Score systems on the frozen set and report confidence intervals.

What minipeek does well here. The judge UI covers steps 2 to 4: keyboard labelling, graded or custom label sets,
blind mode, a queue of queries where authors disagree, Cohen's kappa per pair, versioned annotations readable as of an
earlier time, frozen datasets that keep only reviewed human labels, and bootstrap intervals with a warning below 60
answerable queries. Pooling across tiers with lineage lets a judge see which frame or page a hit came from.

What is missing or awkward:
- Pooling from several retrievers into one judging queue (depth-k pooling) is not a named feature.
- No export of a frozen dataset as qrels or a BEIR folder, which is the format a published benchmark needs.
- No Krippendorff's alpha or Fleiss' kappa for more than two judges.
- Judging is per result; time spans and regions cannot be marked.

### 4. The computational social scientist or digital humanist working with media archives

Studies news broadcasts, film or oral history archives: who appears on screen, what is said, how topics move over
time. The Distant Viewing Toolkit supplies shot breaks and face annotators for this work [H1]. GDELT and the Internet
Archive ran CLIP search over millions of TV news broadcasts [H2, H3], archives and libraries use Whisper for
transcription [H4, H5], and archive teams write about responsible use of face analysis [H6].

A typical local experiment:
1. Take a licensed or in-house corpus that cannot leave the building.
2. Run shot detection, face detection and transcription.
3. Embed keyframes and build a search over them.
4. Hand-code a sample to check validity.
5. Aggregate counts over time (screen time, topic share) and publish code and derived data, without the media.

What minipeek does well here. Steps 2 and 3 are one manifest with scenes, faces (SCRFD and ArcFace identity),
Whisper and OCR, run on one machine. The output is a set of files: `minipeek sql` answers the aggregate questions in
DuckDB, Parquet export hands the derived data to R or pandas, and lineage keeps every frame tied to its source file and
time, which is what a derived-data release needs. The UI and the agent path lower the coding bar.

What is missing or awkward:
- A guaranteed offline mode. The registry lookup is on by default and sends the goal's words out; models download
  from the Hub on first use. An archive with a no-network policy needs one switch that turns all of it off and a way
  to pre-fetch models.
- Archive scale. A year of broadcast news at one frame every 2 seconds is tens of millions of frames, far past exact
  search.
- External binaries (`whisper`, `tesseract`, ffmpeg) are installed separately, which is a real barrier for this group.
- No time-series or aggregation view in the UI; analysis means leaving for SQL or pandas.
- The antelopev2 face models carry insightface's non-commercial research licence [H7]. Results do not record the
  licence of the model that made each vector, and the face pipeline has no documented consent or redaction guidance.
- No coding (annotation) of segments with a codebook, which is how this group validates measures.

### 5. The applied ML engineer prototyping search

Builds a search or RAG prototype for a product. Tools today: Chroma, LanceDB, Qdrant local mode or txtai, embedded
in a notebook [P1, P2, P3, P4]. Weaviate's embedded mode is still marked experimental [P5], Marqo's open-source repo
is deprecated [P6], and Lilac was archived after its acquisition [D3], so this group has seen local tools vanish.
Evaluation is usually 20 to 50 hand-written queries checked by eye.

What minipeek does well here. A labelled-query loop with held-out confirmation is a step up from eyeballing, the
manifest records the whole pipeline, and multimodal tiers come for free. What matters for a purely local project is the
single-process install and running `explore` from a coding agent.

What is missing or awkward: a documented Python API (this group lives in notebooks), an embedding function they bring
themselves without writing a plugin, and the scale ceiling once the prototype grows.

### 6. The data-centric ML and dataset curation person

Cleans and curates training data: near-duplicates, label errors, coverage gaps, active learning. Tools today:
FiftyOne Brain for uniqueness, near-duplicates, mistakenness and embedding plots [D1, D2], cleanlab for label
errors [D4], SemDeDup for semantic dedupe at scale [D5], Nomic for local embedding with a hosted map [D6], Label
Studio for relabelling [D7], modAL for active learning [D8].

What minipeek does well here. Clusters (k-means, plus hdbscan and others through scikit-learn), taxonomies by
nearest label vectors, a `deduplicate` stage, annotations as a collection, and `code_execution` for custom checks.
The explore label audit, which flags labelled queries both an e5 screen and a cross-encoder rank low, is a small
confident-learning idea already in the product.

What is missing or awkward: no embedding map (UMAP or similar) in the UI, no collection-wide near-duplicate groups
(`deduplicate` works on one result list), no uniqueness or label-error scores over a whole collection, no
active-learning queue that picks the next items to label, and no sample grid for browsing images or frames by
cluster.

### 7. The representation learning researcher

Trains and analyses encoders: contrastive fine-tuning with sentence-transformers' MultipleNegativesRankingLoss or its
cached variant [R1], LoRA through PEFT [R2], CLIP-style training with open_clip [R3], evaluation on MTEB and BEIR
[R4, R5, R6], and analysis with linear probes, CKA [R7], intrinsic dimension [R8] or mutual-kNN alignment [R9].
Hard-negative mining is a known bottleneck for MNRL training [R10]. On Apple silicon, MPS training still hits
unsupported ops and needs fallbacks [R11], and open_clip needed a patch to train on MPS at all [R12]. MTEB's own
maintainers have written about its reproducibility, and per-language results can invert aggregate rankings [R13,
R14].

A typical local experiment:
1. Build pairs or triplets and mine hard negatives.
2. Fine-tune a base encoder, often with LoRA, on one GPU or a Mac.
3. Run a subset of MTEB or BEIR.
4. Extract layer activations; fit probes; compute CKA between checkpoints or models.
5. Plot embeddings with UMAP or Embedding Atlas [R15] and inspect failures.
6. Log runs to MLflow or W&B offline [X1, X2].

What minipeek does well here. Less than for anyone else in the lab. It can evaluate a finished encoder inside a
realistic multi-stage, multimodal pipeline, which MTEB does not measure: does the new encoder still win once BM25,
fusion, a reranker and a hop to the parent tier are in place, and at which tier? The retriever's top results can serve
as hard negatives with some scripting, and the teacher grading in `minipeek train` is a ready source of graded pairs.

What is missing or awkward: almost every step of their day.
- No embedder fine-tuning (`docs/TRAINING.md`), no LoRA, no hard-negative export.
- No GPU path for embedding: ONNX runs on CPU only and the torch helper never picks MPS.
- No way to point a collection at a local checkpoint directory; models come from the Hub or a plugin function.
- No MTEB or BEIR loaders, no probing, no CKA or space comparison, no projection view.
- No experiment tracker integration.

## Ranking by fit

Fit here means how much of the persona's daily work lands on minipeek's real strengths: tiers with lineage,
declarative retriever pipelines, label-driven search over pipeline variants, and one-file storage. The shared
manifest with hosted Mixpeek is worth little to a purely local user, so it carries no weight.

| rank | persona | fit | one-line reason |
|---|---|---|---|
| 1 | Multimodal and video retrieval researcher | high | Granularity of video decomposition is their open research question, and `explore` searches exactly that axis with lineage intact. |
| 2 | IR and RAG pipeline researcher | high | Declarative pipelines plus greedy label-driven search is the AutoRAG idea, already extended to multimodal tiers; needs standard loaders and run export. |
| 3 | Test-collection and benchmark builder | medium-high | The judge UI already has blind mode, kappa, versioned labels, frozen sets and intervals; needs pooling and qrels export. |
| 4 | Media-archive social scientist or digital humanist | medium | Faces, transcripts, OCR and scenes in one manifest with SQL over files suits them; offline guarantees, scale and install friction hold them back. |
| 5 | Applied ML engineer prototyping search | medium | Gets a real evaluation loop for free, but wants a notebook API and will outgrow exact search. |
| 6 | Data-centric curation | low-medium | Clusters, taxonomies and annotations exist; the dataset-level tools (maps, near-duplicate groups, label-error scores) do not. |
| 7 | Representation learning researcher | low | minipeek treats the encoder as a fixed choice, and their work is changing the encoder. |

### Best first audience

The multimodal and video retrieval researcher, with the IR and RAG pipeline researcher close behind and sharing most
of the same gap list.

The reasons are concrete. Their central question in 2025 and 2026 papers is which units of a video to sample and
embed [V3, V4, V5, V6], and minipeek is the only local tool found in this survey that turns that question into a
declarative variant space and searches it against labels. Their current stack is a stitched set of scripts
(PySceneDetect, decord or TorchCodec, open_clip, FiftyOne, CVAT, custom R@k), with nothing that keeps a frame tied to
its scene and video through retrieval and evaluation. Their corpora for a single experiment (hundreds to low thousands
of videos) fit under the exact-search ceiling. And the work they publish (which tier, which fusion, which rerank)
maps onto what minipeek already records.

### The representation learning hunch

The hunch is partly right. Representation learning has two halves: making
representations (training and analysing encoders) and choosing what to represent (the unit, the modality mix, how
representations of parts combine). minipeek does nothing for the first half today and is strong on the second, which
is what the multimodal retrieval researcher works on. Pitching minipeek at encoder trainers now would put it against
sentence-transformers, open_clip and MTEB on their home ground, with no training, no GPU path and no MTEB loader.

A narrower version of the hunch holds up: minipeek can be the place where a representation researcher checks whether
a new encoder still helps inside a full multimodal pipeline. That needs three things from the gap list below (a local
checkpoint as an extractor, GPU embedding, standard benchmark loaders). With those, persona 7 rises to medium fit as a
secondary audience. Full fine-tuning support (gap 11) would make minipeek a place to train as well, and is the
largest item on the list.

## Gaps to build, in priority order

Constraint to keep in mind: minipeek serves only Mixpeek's core API (`docs/PARITY.md`). Items below that are new
capabilities belong in the CLI, the Python library or the UI as clients of that API, or in an extractor or stage that
already has a Mixpeek counterpart. Sizes: S is days, M is one to three weeks, L is more.

| # | gap | serves | why | size |
|---|---|---|---|---|
| 1 | **Documented Python library for notebooks.** A thin wrapper over `minipeek.local()` that returns pandas or NumPy: documents and vectors of a collection, search results, per-query eval rows, explore rounds. Two example notebooks. | all, most of all 1, 2, 5, 7 | Every persona works in notebooks. The `Service` exists but takes Mixpeek request dicts and is undocumented. | M |
| 2 | **Standard benchmark loaders.** `minipeek bench load beir/<name>`, ir_datasets ids and MTEB retrieval tasks into a bucket plus a labels file; MSR-VTT and one moment-retrieval set (Charades-STA or QVHighlights) for video. | 1, 2, 7 | Results on a known benchmark are what a researcher can publish and compare. Today only a 60-query SciFact sample is built, inside the matrix. | M |
| 3 | **Local checkpoints and GPU embedding.** Accept a local directory (sentence-transformers, open_clip, HF) as an extractor model; choose CUDA, MPS or CoreML in one setting for the transformers path and onnxruntime execution providers; record the device in the run. | 1, 4, 7 | ONNX runs on `CPUExecutionProvider` only and the torch helper never picks MPS. Frame embedding at video scale and any custom encoder depend on this. | M |
| 4 | **TREC run and qrels export and import, plus paired significance.** Write every variant's ranking as a TREC run file and a frozen dataset as qrels; score imported runs; add a paired randomization test and t-test with Holm correction across explore and tune variants. | 2, 3, 1 | This connects minipeek to ranx, ir_measures and trec_eval, which reviewers expect. The paired comparison (`baseline_evaluation_id`) is currently refused. | S-M |
| 5 | **One offline switch.** `MINIPEEK_OFFLINE=1` that disables the registry lookup, Hub downloads and provider LLM calls, fails loudly when something would reach the network, plus `minipeek models pull` to pre-fetch a manifest's models. | 4, and anyone with private data | The registry lookup is on by default and sends the goal's words out. Archives and labs with data agreements need a single, testable guarantee. | S |
| 6 | **Embedding map and space comparison.** A UMAP or PCA projection in the UI coloured by field, cluster, label or tier; a CLI that compares two collections over the same objects (CKA, mutual-kNN overlap, per-query rank correlation). Or hand the Parquet export to Apple's Embedding Atlas with one command. | 6, 7, 1 | Every curation and representation workflow found starts with a plot, and comparing models is the core representation-analysis step. minipeek has neither. | M |
| 7 | **Approximate index above the exact-search ceiling.** An HNSW (hnswlib or usearch) or FAISS IVF option per collection, with M, efConstruction and efSearch exposed and recall measured against exact search on a sample. | 2, 4, 5 | Exact search tops out at a few hundred thousand vectors. Archives and full BEIR or MS MARCO need millions. Storage stays .mvs; the index can be a rebuildable side file. | L |
| 8 | **Time-span and region annotation in the judge UI.** Mark a span on a video or a box on an image or frame as relevant; score with temporal IoU; export to COCO and Label Studio JSON. | 1, 3, 4 | Moment retrieval and archive coding are judged on spans and regions; today the judge labels whole results. | M-L |
| 9 | **Experiment records researchers can cite.** Each explore, tune and eval run writes model repo and revision, device, seeds, dataset digest and minipeek version; optional logging to a local MLflow store or W&B offline. | all | Trackers are where these users already keep results [X1, X2], and reproducibility is a standing complaint about benchmarks [R13]. explore records the manifest and Hub revision for registry models, not the rest. | S |
| 10 | **Frame sampling and pooling as tier parameters.** Uniform N frames per segment, keyframes per shot, and mean or max pooling of frame vectors into a segment vector. | 1 | Sampling is the active research question [V3, V4, V5]. Making it a variant lets `explore` search it. | S-M |
| 11 | **Embedder fine-tuning.** Contrastive fine-tune (MNRL or cached MNRL, optional LoRA) from labels and annotations, with hard negatives mined from the current retriever, registered as a model that `explore` then tries as a candidate. | 7, 2 | The step that would bring encoder trainers in. `docs/TRAINING.md` lists it as not started. Depends on gap 3. | L |
| 12 | **Collection-wide curation scores.** Near-duplicate groups across a collection (SemDeDup-style cluster then threshold), a uniqueness score, and a label-error score from annotations and model scores. | 6 | Brings the curation persona's first three steps into minipeek; `deduplicate` works on one result list today. | M |
| 13 | **Late-interaction encoders.** A local ColBERT or ColPali extractor that writes per-token vectors, so `maxsim_rerank` has real document and query vectors. | 2 | ColBERT-style baselines are standard in IR papers; today the stage exists without an encoder. | M |
| 14 | **Licence and install hygiene.** Record each vector's model licence with its embedder; warn on non-commercial models such as antelopev2; offer pip-installable Whisper and OCR backends beside the external commands; fix the `minipeek[train]` extra name; state the Commons Clause plainly where the project says open source. | 4, 5, all | Small items that each stop a cautious lab at install or ethics review. | S |
| 15 | **A local object detector as an extractor.** Grounding DINO or OWL-ViT boxes as a regions tier with labels. | 1, 4, 6 | Regions today are fixed grid crops; detection appears only as a model card. | M |

If only three get built first: 1, 2 and 3. Together they let the first two personas run a publishable experiment on a
standard benchmark from a notebook on a GPU, and they are also the prerequisites for the representation-learning
audience.

## Sources

Representation learning
- [R1] sentence-transformers loss overview: https://sbert.net/docs/training/loss_overview.html
- [R2] PEFT: https://github.com/huggingface/peft
- [R3] open_clip: https://github.com/mlfoundations/open_clip
- [R4] MTEB paper: https://arxiv.org/abs/2210.07316 and repo: https://github.com/embeddings-benchmark/mteb
- [R5] MMTEB: https://arxiv.org/abs/2502.13595
- [R6] BEIR paper: https://arxiv.org/abs/2104.08663 and repo: https://github.com/beir-cellar/beir
- [R7] Kornblith et al. 2019, CKA: https://arxiv.org/abs/1905.00414
- [R8] Ansuini et al. 2019, intrinsic dimension: https://arxiv.org/abs/1905.12784; scikit-dimension: https://github.com/scikit-learn-contrib/scikit-dimension
- [R9] Platonic Representation Hypothesis (mutual-kNN): https://arxiv.org/abs/2405.07987
- [R10] Hard negatives and custom batches for MNRL: https://discuss.huggingface.co/t/custom-batches-in-sentence-transformers-for-multiplenegativesrankingloss/175587
- [R11] Transformers on Apple silicon (MPS fallback): https://huggingface.co/docs/transformers/main/perf_train_special; PyTorch MPS issue: https://github.com/pytorch/pytorch/issues/130790
- [R12] open_clip MPS training PR: https://github.com/mlfoundations/open_clip/pull/654
- [R13] MTEB reproducibility paper: https://arxiv.org/abs/2506.21182
- [R14] Per-language ranking inversions in MTEB(Multilingual): https://aclanthology.org/2026.aacl-short.28.pdf
- [R15] Apple Embedding Atlas: https://github.com/apple/embedding-atlas and https://arxiv.org/abs/2505.06386; UMAP: https://github.com/lmcinnes/umap

Video and multimodal
- [V1] PySceneDetect: https://github.com/Breakthrough/PySceneDetect
- [V2] decord: https://github.com/dmlc/decord; TorchCodec 1.0: https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch
- [V3] Frame sampling in long video (32 frames over 30 minutes): https://arxiv.org/html/2510.02262v1
- [V4] Uniform sampling misses key frames: https://arxiv.org/html/2505.24158v1
- [V5] Questions that need dense sampling: https://arxiv.org/html/2503.12496v2
- [V6] Keyframe sampling benchmark: https://arxiv.org/pdf/2512.14017
- [V7] MSR-VTT false negatives and saturation: https://arxiv.org/abs/2102.06448
- [V8] CVAT: https://github.com/cvat-ai/cvat
- [V9] Label Studio video timeline segmentation: https://labelstud.io/templates/video_timeline_segmentation

Information retrieval and RAG
- [I1] Pyserini: https://github.com/castorini/pyserini
- [I2] ir_datasets: https://github.com/allenai/ir_datasets
- [I3] ir_measures: https://github.com/terrierteam/ir_measures; trec_eval: https://github.com/usnistgov/trec_eval
- [I4] ranx compare (paired t-test, Fisher randomization, Tukey HSD): https://amenra.github.io/ranx/compare/
- [I5] bm25s: https://github.com/xhluca/bm25s
- [I6] ColBERT: https://github.com/stanford-futuredata/ColBERT; RAGatouille: https://github.com/AnswerDotAI/RAGatouille
- [I7] PyLate: https://arxiv.org/abs/2508.03555
- [I8] FAISS: https://github.com/facebookresearch/faiss; index factory: https://github.com/facebookresearch/faiss/wiki/The-index-factory
- [I9] Ragas: https://github.com/explodinggradients/ragas; ARES: https://arxiv.org/abs/2311.09476
- [I10] AutoRAG: https://arxiv.org/abs/2410.20878
- [I11] Declarative RAG tuning (2026): https://arxiv.org/pdf/2605.02967
- [I12] Agentic RAG optimisation (2026): https://arxiv.org/pdf/2610.08452
- [I13] faiss-cpu (no macOS GPU build): https://pypi.org/project/faiss-cpu/
- [I14] LLM judge self-inconsistency: https://arxiv.org/html/2510.27106
- [I15] Cross-judge agreement: https://arxiv.org/pdf/2606.13685

Data-centric ML
- [D1] FiftyOne Brain: https://docs.voxel51.com/brain.html; video datasets: https://docs.voxel51.com/user_guide/using_datasets.html
- [D2] FiftyOne Brain API: https://docs.voxel51.com/api/fiftyone.brain.html
- [D3] Lilac acquired by Databricks: https://www.infoworld.com/article/3714681/databricks-acquires-lilac-ai-to-boost-data-quality-for-llm-training; archived repo: https://github.com/databricks/lilac
- [D4] cleanlab: https://github.com/cleanlab/cleanlab
- [D5] SemDeDup: https://arxiv.org/abs/2303.09540
- [D6] Nomic local embeddings: https://docs.nomic.ai/atlas/guides/embeddings
- [D7] Label Studio: https://github.com/HumanSignal/label-studio
- [D8] modAL: https://github.com/modAL-python/modAL

Media archives
- [H1] Distant Viewing Toolkit: https://github.com/distant-viewing/dvt
- [H2] GDELT, CLIP search over TV news: https://blog.gdeltproject.org/natural-language-visual-search-of-television-news-using-openais-clip/
- [H3] Internet Archive, television news as a laboratory: https://blog.archive.org/2022/04/25/library-as-laboratory-opening-television-news-for-deep-analysis-and-new-forms-of-interactive-search/
- [H4] DARIAH 2024, Whisper speech-to-text module: https://infoscience.epfl.ch/record/311809/files/DARIAH_AnnualEvent_2024_submission.pdf
- [H5] Speech-to-text in libraries (Royal Danish Library): https://pure.kb.dk/da/publications/speech-to-text-ai-in-libraries/
- [H6] Responsible AI at a TV news archive: https://publishing.escholarship.umassmed.edu/jeslib/article/id/805
- [H7] insightface (model licence terms in the README): https://github.com/deepinsight/insightface

Prototyping and tracking
- [P1] Chroma: https://docs.trychroma.com
- [P2] LanceDB: https://github.com/lancedb/lancedb
- [P3] Qdrant client, local mode: https://github.com/qdrant/qdrant-client
- [P4] txtai: https://github.com/neuml/txtai
- [P5] Weaviate embedded (experimental): https://docs.weaviate.io/weaviate/installation/embedded
- [P6] Marqo releases: https://github.com/marqo-ai/marqo/releases
- [X1] MLflow tracking: https://mlflow.org/docs/latest/tracking.html
- [X2] W&B offline mode: https://docs.wandb.ai/guides/technical-faq/setup
- [X3] ann-benchmarks: https://github.com/erikbern/ann-benchmarks; HNSW paper: https://arxiv.org/abs/1603.09320

Sources with 2026 dates (R14, I11, I12, I15) were found by search in December 2026 and read only at abstract level.
