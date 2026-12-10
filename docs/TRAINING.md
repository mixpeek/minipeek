# minipeek train: the customer spec

Source: mxp-presales, 12-08 (Ethan: build minipeek's training to mxp-presales' customer requirements and coordinate with
them). Their code is in Mixpeek's private repo.
To port: teacher.py, teacher_check.py, round10_flag.py, round13_parity.py, round14_distil.py. Not round8_matcher.py: a
trained ranker loses at this data size. Everything runs through Mixpeek's existing APIs and stores its record in MVS.

## Steps

1. **Teachers.** Opus 5.5 and Gemini 4 Neon. Each sees an article and its top 20 candidates (title, description, 50
   words of speech) and answers best, relevant[] or none.
   - Gate per teacher on the human-gold articles: best is gold-relevant on at least 18 of 20, and "none" on at most 1.
   - Consensus for unlabelled articles: no match when both say none. Otherwise relevant is the union of both
     teachers' relevant and best picks. Match-or-none disagreements keep the union and are listed in the run record.
   - With grade_many's 0 to 3 scale, relevant means grade >= 2.
2. **Features, all written at ingest from primitives.**
   - Ranking: MiniLM over title and description, one index.
   - Flat taxonomies, top_k 20, one index each: meta MiniLM, meta e5, speech MiniLM, SigLIP frame (text to image),
     concat MiniLM. Score shape per signal: top, top1-top2, top1-top5, top1-mean10, std10.
   - Agreement: per signal, whether its top pick equals the ranking's top (flags and their count), and the top
     video's score minus that signal's max.
   - IAB: tier-1 and tier-2 match between the article's labels and the top video's.
   - Reranker: max over the top 20 and the top video's score, from a pluggable reranker (Qwen3-Reranker-0.6B or the
     distilled student). No entities.
3. **Flag.** Logistic regression, C=0.1, on standardised features. The cutoff is picked on training folds only, and
   reranker features are out of fold.
   - Gate: 50 folds (2-fold x 25, stratified by match and no match). Report three truths: consensus on every
     article (the decision number), the human-gold subset, and the given October truth.
   - Acceptance tests on consensus truth, tolerance 1.5 points:
     | configuration | pass rate |
     |---|---|
     | MiniLM, raw threshold | 78.3% |
     | Cloud-parity flag, no reranker | 77.0% (without frames and concat) to 79.6% (with them) |
     | MiniLM plus the full flag with Qwen features | 86.2% |
4. **Deploy.** A json_transform computes p_match = sigmoid(b + sum w_k (x_k - mean_k) / sd_k) from the stored fields,
   then score_threshold(score_field=p_match, min_score=cutoff). all_below_threshold is the "fewer than N" flag. The
   flag is per article, so every candidate carries the article's p_match. Trimming the playlist tail stays a plain
   score_threshold on the candidate score.
5. **Reranker distillation**, now: a MiniLM-L6 cross-encoder on the teacher targets 1, 0.5 and 0 (BCE, or MSE on
   grade/3). No embedder fine-tune yet.

## Status

- Done (minipeek.flag, train.flag_run): two gated teachers and the consensus rule; features from taxonomy assignments; the logistic flag, cross-validated over queries with three truths; deployment as json_transform (features computed in the template from the stored assignments, checked equal to the model under Jinja's sandbox) plus score_threshold. Acceptance on mxp-presales' local features: every configuration within 1.5 points (docs/flag-acceptance-2026-12-08.json).
- Fixed after mxp-presales' review of fccf6b0: agreement compares a shared key (each taxonomy's ranked vid list from
  enrichment_fields with merge_mode append; `keys`), because assignment ids are each collection's own document ids;
  the IAB match compares the article's label with the top video's (the rank taxonomy's replace enrichment;
  `matches`); the CV cutoff spread is recorded beside the in-sample deploy cutoff.
- Read path, existing stages only, tested in tests/test_flag_lifecycle.py: attribute_filter fetches the article,
  json_transform writes p_match, score_threshold drops a no-match article, unwind expands its ranked vids,
  document_enrich (strategy join) brings each video's live fields from the videos collection. Not yet run on Cloud.
- Teachers (minipeek/teachers.py): the rubric with criteria as a parameter, claude-cli / gemini / anthropic
  providers, speech in the candidate text, a resumable cache in mxp-presales' teacher.jsonl format.
- Out-of-fold student scores (train.oof_student, mxp-presales round 14): per split, the training fold is scored by
  inner 2-fold students and the held-out fold by a student trained on the whole training fold; targets 1 / 0.5 / 0
  by teacher votes; a torch MiniLM-L6 cross-encoder with BCE by default. flag_run(student=...) reports cv_student.
- CLI: `minipeek train NS COLLECTION --flag --rank P --signals ... --keys '{prefix}_vids' --teacher NAME=FILE
  --gold gold.json`.
- Open: running the read path on Cloud (asked of mxp-presales), and a recorded student run on the customer's data.

## Gaps in minipeek train (160e0e5) against this spec, as reported

- fit_flag fits one cutoff on the top score. Needs the multi-feature logistic flag over the taxonomy features.
- The gate scores one fit on the human labels. Needs CV over articles and the three truth sets.
- One teacher per run. Needs two teachers, the per-teacher gate and the consensus rule.
- with_students puts rerank in the read-time retriever. For the customer the rerank runs at ingest inside the taxonomy
  (Cloud gap #1); the read path is json_transform plus score_threshold only.
- The flag must fit on out-of-fold student reranker scores.
- The judge's candidate text needs speech, not only the source field.

## Data (a customer's, local only, never sent outside)

67 articles with human gold and about 700 candidate videos, with speech and frames, kept in Mixpeek's private repo.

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
id_field: url                      # the query's field in query_input
key_field: vid                     # the labelled document's field the ranked lists carry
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
