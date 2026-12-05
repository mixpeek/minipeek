# Entry-point matrix: results, 2026-12-04 to 12-05

Each row is a dataset, what the user gives explore (labelled examples, questions without answers, a tiny or noisy label set, or nothing), and a metric. explore ran on a Mac with local ONNX models (e5, MiniLM, SigLIP, a cross-encoder), whisper, tesseract and pdftotext, capped at 4 threads, 75 minutes per row. "truth" scores the winner and the naive baseline on the held-out third of the labels when a row has 9 or more labelled questions, otherwise on every question. One shot means the winner is at least as good as naive on the truth, with no human help.

Rows from pass 1 (12-04 evening) kept their result. The rows that failed it, and the page-image ties, were run again on the fixed code (12-04 night and 12-05 05:00). The 12-04 reruns kept no rounds or peak memory, so those show `-`.

35 of 36
| row | data | sees | metric | rounds | tree (winner) | depth | truth: winner vs naive | wall s | peak MB | USD | one shot | run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| products-f2 | products | labelled | f2@5 | 2/3 | texts > text_e5; images > image_siglip; images > image_words (captions+dbsf) | 1 | 0.511 vs 0.389 | 319.3 | 2279.9 | 0.000 | yes | pass 1 |
| products-ndcg | products | labelled | ndcg10@10 | 2/3 | texts > text_e5; images > image_siglip; images > image_words (captions+dbsf+rerank) | 1 | 0.768 vs 0.687 | 387.2 | 2297.5 | 0.000 | yes | pass 1 |
| products-judge | products | questions | f2@5 | 2/3 | texts > text_minilm; images > image_siglip (minilm+dbsf) | 1 | 0.546 vs 0.475 | 542.0 | 2566.8 | 0.134 | yes | pass 1 |
| products-none | products | none | f2@5 | 1/2 | texts > text_e5; images > image_siglip; images > image_words (captions) | 1 | 0.525 vs 0.475 | 151.3 | 3965.3 | 0.000 | yes | pass 1 |
| products-tiny | products | tiny | f2@5 | 1/2 | texts > text_e5; images > image_siglip (max) | 1 | 0.642 vs 0.507 | 113.9 | 2457.7 | 0.000 | yes | pass 1 |
| products-noisy | products | noisy | f2@5 | 2/3 | texts > text_e5; images > image_siglip; images > image_ocr > image_ocr_text (ocr+bm25+rerank) | 2 | 0.531 vs 0.553 | 898.3 | 5521.2 | 0.000 | no: winner 0.5307 < naive 0.5528 f2 on the truth | pass 1 |
| space-f2 | space | labelled | f2@1 | - | baseline (reverted) | 1 | 0.794 vs 0.794 | 122.8 | - | 0.000 | yes | rerun |
| space-mrr | space | labelled | mrr@3 | - | baseline (reverted) | 1 | 0.809 vs 0.809 | 125.7 | - | 0.000 | yes | rerun |
| space-judge | space | questions | f2@1 | 1/2 | texts > text_e5; images > image_siglip; videos > video_whole (speech+dbsf) | 1 | 0.608 vs 0.608 | 359.2 | 3655.1 | 0.017 | yes | pass 1 |
| space-none | space | none | f2@1 | 0/1 | texts > text_e5; images > image_siglip; videos > video_whole (baseline) | 1 | 0.608 vs 0.608 | 68.6 | 4047.1 | 0.000 | yes | pass 1 |
| news-f2 | newsreel_stories | labelled | f2@3 | 1/2 | videos > video_2s (video-2s) | 1 | 0.667 vs 0.628 | 87.9 | 2838.7 | 0.000 | yes | pass 1 |
| news-latency | newsreel_stories | labelled | f2@3 | 1/2 | videos > video_2s (video-2s) | 1 | 0.833 vs 0.595 | 13.7 | 1761.0 | 0.000 | yes | pass 1 |
| news-none | newsreel_stories | none | f2@3 | - | videos > video_whole; videos > video_2s > video_2s_frames (video-whole+2s+frames+max) | 2 | 0.629 vs 0.498 | 470.1 | - | - | yes | rerun |
| news-tiny | newsreel_stories | tiny | f2@5 | 3/4 | videos > video_2s > video_2s_frames; videos > video_5s (video-2s+5s+frames+max) | 2 | 0.776 vs 0.609 | 46.2 | 1220.4 | 0.000 | yes | pass 1 |
| topics-f2 | audio_topics | labelled | f2@3 | 1/2 | audios > audio_30s (rerank) | 1 | 0.399 vs 0.334 | 1155.9 | 6314.5 | 0.000 | yes | pass 1 |
| topics-ndcg | audio_topics | labelled | ndcg10@10 | 2/3 | audios > audio_60s (audio-60s+bm25+rerank) | 1 | 0.515 vs 0.497 | 1275.4 | 3479.2 | 0.000 | yes | rerun |
| topics-none | audio_topics | none | f2@3 | 1/2 | audios > audio_60s (audio-60s) | 1 | 0.509 vs 0.485 | 378.1 | 4359.3 | 0.000 | yes | pass 1 |
| meetings-mrr | audio_meetings | labelled | mrr@2 | 1/2 | audios > audio_30s (rerank) | 1 | 1.000 vs 0.857 | 1373.1 | 5405.8 | 0.000 | yes | pass 1 |
| pages-f2 | doc_pages | labelled | f2@3 | - | images > image_siglip; images > image_ocr > image_ocr_text (ocr+rerank) | 2 | 0.545 vs 0.269 | 666.9 | - | 0.000 | yes | rerun |
| pages-ndcg | doc_pages | labelled | ndcg10@10 | - | images > image_siglip; images > image_ocr > image_ocr_text (ocr+dbsf) | 2 | 0.388 vs 0.233 | 326.2 | - | 0.000 | yes | rerun |
| pages-judge | doc_pages | questions | f2@3 | 2/3 | images > image_siglip; images > image_ocr > image_ocr_text (ocr+dbsf+rerank) | 2 | 0.398 vs 0.298 | 1097.8 | 5537.8 | 0.085 | yes | pass 1 |
| pages-none | doc_pages | none | f2@3 | - | images > image_siglip; images > image_ocr > image_ocr_text (ocr+max) | 2 | 0.360 vs 0.299 | 478.4 | - | 0.000 | yes | rerun |
| pdfs-mrr | doc_pdfs | labelled | mrr@1 | 1/2 | texts > text_e5; texts > text_e5_paragraphs (paragraphs+bm25) | 1 | 0.714 vs 0.571 | 1074.2 | 7819.4 | 0.000 | yes | pass 1 |
| scifact-ndcg | scifact | labelled | ndcg10@10 | 5/- | texts > text_e5 (baseline, reverted after 5 rounds and 35 decompositions) | 1 | 0.763 vs 0.763 | 4080.0 | - | 0.000 | yes | rerun |
| scifact-latency | scifact | labelled | ndcg10@10 | 1/2 | texts > text_minilm (minilm) | 1 | 0.650 vs 0.646 | 187.1 | 3466.7 | 0.000 | yes | pass 1 |
| notes-f2 | synth_notes | labelled | f2@5 | 0/1 | texts > text_e5 (baseline) | 1 | 1.000 vs 1.000 | 49.5 | 3624.5 | 0.000 | yes | pass 1 |
| notes-none | synth_notes | none | f2@5 | 0/1 | texts > text_e5 (baseline) | 1 | 1.000 vs 1.000 | 119.1 | 3415.3 | 0.000 | yes | pass 1 |
| notes-latency | synth_notes | labelled | f1@5 | 0/1 | texts > text_e5 (baseline) | 1 | 1.000 vs 1.000 | 1.2 | 626.8 | 0.000 | yes | pass 1 |
| reports-f2 | synth_long | labelled | f2@1 | 2/3 | texts > text_e5; texts > text_e5_words200 (words200+bm25) | 1 | 0.750 vs 0.250 | 145.3 | 2730.4 | 0.000 | yes | pass 1 |
| reports-mrr | synth_long | labelled | mrr@3 | 2/3 | texts > text_e5; texts > text_e5_sentences3 (sentences3+rerank) | 1 | 1.000 vs 0.833 | 294.8 | 3760.0 | 0.000 | yes | pass 1 |
| clips-f2 | synth_videos | labelled | f2@5 | 1/2 | videos > video_2s (video-2s) | 1 | 0.954 vs 0.569 | 5.3 | 544.6 | 0.000 | yes | pass 1 |
| clips-tiny | synth_videos | tiny | f2@5 | 0/1 | videos > video_whole (baseline) | 1 | 0.717 vs 0.717 | 2.6 | 544.8 | 0.000 | yes | pass 1 |
| clips-noisy | synth_videos | noisy | f2@5 | 1/2 | videos > video_2s (video-2s) | 1 | 0.890 vs 0.475 | 6.1 | 958.4 | 0.000 | yes | pass 1 |
| cards-f1 | synth_images | labelled | f1@5 | 0/1 | images > image_siglip (baseline) | 1 | 1.000 vs 0.750 | 22.4 | 4249.6 | 0.000 | yes | pass 1 |
| cards-none | synth_images | none | f2@5 | 0/1 | images > image_siglip (baseline) | 1 | 0.882 vs 0.882 | 30.2 | 3631.2 | 0.000 | yes | pass 1 |
| cards-questions | synth_images | questions | f2@5 | 0/1 | images > image_siglip (baseline) | 1 | 1.000 vs 0.882 | 254.4 | 2000.7 | 0.029 | yes | pass 1 |

## Fixes the matrix drove

- Overfitting on small or noisy label sets (space-f2, space-mrr, topics-ndcg): the climb kept a winner that lost to round 0 on held-out. explore now checks the winner against round 0 on held-out and keeps round 0 when it loses (`reverted` in the record). minipeek 45b00b7.
- Page images tied the baseline: OCR alone lost a little, and the steps it opens (BM25 and a reranker over the OCR text) were never tried. The lookahead now also tries what the two best near misses open, one tier deeper. Page rows went from ties to 0.545 vs 0.269 (F2), 0.388 vs 0.233 (NDCG) and 0.360 vs 0.299 (no labels). 45b00b7.
- Video with no examples and no words refused to run. With no examples and no words, a model writes searches from the pictures and audio and judges the results. news-none: 0.629 vs 0.498. 45b00b7.
- SciFact with every text split ran past the 90-minute kill. `criteria.max_minutes` is a time budget; past it no new decomposition starts and the best measured is kept. 45b00b7.
- tune on F2 lowered NDCG (topics-ndcg). tune now refuses a change that lowers a non-F1/F2 metric on held-out. 749e278.
- Questions without answers and no judge fall back to self-check; no retriever tuning on self-check. Earlier in the series.

## Agent trials over MCP (Sonnet, minipeek MCP only, 1 USD cap each)

Strict one shot means the agent's first move is `explore` with the user's paths, and explore builds and scores a winner.

| trial | first move explore | built a winner | seconds | USD | note |
|---|---|---|---|---|---|
| products-none | yes | yes | 348 | 0.057 | |
| space-labelled | no | yes | 274 | 0.069 | read the folder with Bash first; refused, then called explore as given |
| news-none | yes | no | 8 | 0.048 | the trial environment had no model key; explore said what to give (examples or a key). The matrix row with a key one-shots |
| topics-labelled | yes | yes | 1023 | 0.057 | |
| pages-questions | - | - | 1800 | - | hit the trial's 30-minute timeout; OCR plus the judge over the page images ran longer |
| pdfs-latency | yes | yes | 75 | 0.069 | met the 50 ms budget |

3 of 6 strict, up from 2 of 6 before the MCP text and path fixes (749e278).

## Remaining failure modes

1. Noisy labels mislead the climb. products-noisy picks OCR+BM25+rerank, which wins on its noisy held-out third and loses on the truth (0.531 vs 0.553). The held-out revert cannot catch it because the held-out labels carry the same noise. A fix needs a label-noise estimate (agreement between the judge and the labels, say) before trusting held-out.
2. Hollow ties on small sets. On small sets (space has 15 files; the synthetic notes and cards are smaller) rows tie the baseline or pick a winner on one or two questions. The record should say how many questions separate the winner from round 0.
3. SciFact costs 68 minutes of CPU for a tie. Long text benchmarks move to a GKE Job; they no longer run on the Mac.
4. Agents still look before they call. One of six read the folder first. The MCP text now says explore reads paths itself.
5. The page-image trial needs more than 30 minutes with a judge. The runner's trial timeout or the judge budget for pages has to change before that row can be scored.

## Spend

Judge rows about 0.27 USD, agent trials about 0.30 USD, all on the nonprod OpenAI key. No Vertex.
