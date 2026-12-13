# minipeek train: the training spec

Source: Mixpeek's training spec, 12-08: build minipeek's training to a customer's requirements. The reference
implementation has five parts to port: a teacher, a teacher check, a learned flag, a parity check and a reranker
distillation. A trained matcher is left out: a trained ranker loses at this data size. Everything runs through
Mixpeek's existing APIs and stores its record in MVS.

## Steps

1. **Teachers.** Opus 5.5 and Gemini 4 Neon. Each sees a query and its top 20 candidates (their text fields) and
   answers best, relevant[] or none.
   - Gate per teacher on the human-gold queries: best is gold-relevant on at least 18 of 20, and "none" on at most 1.
   - Consensus for unlabelled queries: no match when both say none. Otherwise relevant is the union of both
     teachers' relevant and best picks. Match-or-none disagreements keep the union and are listed in the run record.
   - With grade_many's 0 to 3 scale, relevant means grade >= 2.
2. **Features, all written at ingest from primitives.**
   - Ranking: MiniLM over the candidates' main text fields, one index.
   - Flat taxonomies, top_k 20, one index each: one per signal, each an embedding of one candidate field (text
     embedders such as MiniLM and e5, and an image embedder such as SigLIP queried with text), plus one over the
     concatenated fields. Score shape per signal: top, top1-top2, top1-top5, top1-mean10, std10.
   - Agreement: per signal, whether its top pick equals the ranking's top (flags and their count), and the top
     candidate's score minus that signal's max.
   - Category match: tier-1 and tier-2 match between the query's category labels and the top candidate's.
   - Reranker: max over the top 20 and the top candidate's score, from a pluggable reranker (Qwen3-Reranker-0.6B or
     the distilled student). No entities.
3. **Flag.** Logistic regression, C=0.1, on standardised features. The cutoff is picked on training folds only, and
   reranker features are out of fold.
   - Gate: 50 folds (2-fold x 25, stratified by match and no match). Report three truths: consensus on every
     query (the decision number), the human-gold subset, and a given reference truth.
   - Acceptance tests on consensus truth, tolerance 1.5 points:
     | configuration | pass rate |
     |---|---|
     | MiniLM, raw threshold | 78.3% |
     | Cloud-parity flag, no reranker | 77.0% (without the image and concatenated signals) to 79.6% (with them) |
     | MiniLM plus the full flag with Qwen features | 86.2% |
4. **Deploy.** A json_transform computes p_match = sigmoid(b + sum w_k (x_k - mean_k) / sd_k) from the stored fields,
   then score_threshold(score_field=p_match, min_score=cutoff). all_below_threshold is the "fewer than N" flag. The
   flag is per query, so every candidate carries the query's p_match. Trimming the result list's tail stays a plain
   score_threshold on the candidate score.
5. **Reranker distillation**, now: a MiniLM-L6 cross-encoder on the teacher targets 1, 0.5 and 0 (BCE, or MSE on
   grade/3). No embedder fine-tune yet.

## Status

- Done (minipeek.flag, train.flag_run): two gated teachers and the consensus rule; features from taxonomy assignments; the logistic flag, cross-validated over queries with three truths; deployment as json_transform (features computed in the template from the stored assignments, checked equal to the model under Jinja's sandbox) plus score_threshold. Acceptance on the spec's reference features: every configuration within 1.5 points (docs/flag-acceptance-2026-12-08.json).
- Fixed after a review of fccf6b0: agreement compares a shared key (each taxonomy's ranked key list from
  enrichment_fields with merge_mode append; `keys`), because assignment ids are each collection's own document ids;
  the category match compares the query's label with the top candidate's (the rank taxonomy's replace enrichment;
  `matches`); the CV cutoff spread is recorded beside the in-sample deploy cutoff.
- Read path, existing stages only, tested in tests/test_flag_lifecycle.py: attribute_filter fetches the query
  document, json_transform writes p_match, score_threshold drops a no-match query, unwind expands its ranked keys,
  document_enrich (strategy join) brings each candidate's live fields from the candidates' collection. Not yet run on
  Cloud.
- Teachers (minipeek/teachers.py): the rubric with criteria as a parameter, claude-cli / gemini / anthropic
  providers, the candidate's full text, a resumable cache in a teacher.jsonl format ({"id", "best", "relevant"} per
  line).
- Out-of-fold student scores (train.oof_student): per split, the training fold is scored by inner 2-fold students and
  the held-out fold by a student trained on the whole training fold; targets 1 / 0.5 / 0 by teacher votes; a torch
  MiniLM-L6 cross-encoder with BCE by default. flag_run(student=...) reports cv_student.
- CLI: `minipeek train NS COLLECTION --flag --rank P --signals ... --keys '{prefix}_keys' --teacher NAME=FILE
  --gold gold.json`.
- Open: running the read path on Cloud, and a recorded student run on a customer's data.

## Gaps in minipeek train (160e0e5) against this spec, as reported

- fit_flag fits one cutoff on the top score. Needs the multi-feature logistic flag over the taxonomy features.
- The gate scores one fit on the human labels. Needs CV over queries and the three truth sets.
- One teacher per run. Needs two teachers, the per-teacher gate and the consensus rule.
- with_students puts rerank in the read-time retriever. In the spec the rerank runs at ingest inside the taxonomy
  (Cloud gap #1); the read path is json_transform plus score_threshold only.
- The flag must fit on out-of-fold student reranker scores.
- The judge's candidate text needs the candidate's full text, beyond the source field.

## Data

A customer's data, local only, never sent outside.

## One command (R9)

The whole run, from frozen labels to a gated promotion, is one `minipeek train` with a spec file. The keys are the
command's own options, plus `promote`; a flag given on the command line wins over the file.

```yaml
# train.yaml
flag: true
rank: <rank taxonomy prefix>
signals: [<signal taxonomy prefix>, ...]
rerankers: [<reranker taxonomy prefix>]
keys: {<prefix>: <field holding its ranked keys>, ...}
id_field: <query id field>         # the query's field in query_input
key_field: <key field>             # the labelled document's field the ranked lists carry
gold_dataset: <frozen human dataset id>
teacher_dataset: <frozen teacher dataset id>
train_on: both                     # human labels score; teacher labels only train
score_on: human
eval_retriever: <retriever with match_flag and no_match_cutoff>
eval_dataset: <frozen human dataset id>
promote: {retriever: <retriever>, bar: 0.85, stage: shadow}
```

```
minipeek train <namespace> <query collection> --spec train.yaml
```

It reads the frozen datasets (here, or from another host with `--dataset-api`), trains, scores every fold through
`POST /v1/retrievers/{id}/evaluations` (pass_rate_at_1, unjudged false), records the run with its datasets and the
namespace digest, and promotes it in shadow when it clears the bar and the deployed run.
