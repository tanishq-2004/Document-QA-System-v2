# Evaluation

Only numbers from actual runs are reported — nothing is estimated.
Full results files: `eval/results_hybrid_run1.json`,
`eval/results_hybrid_run2.json`, `eval/results_public_100.json`,
`eval/results_public_200.json`, `eval/results_public_500.json`,
`eval/results_public_500_retrieval_only.json`,
`eval/results_public_500_answers.json`, `eval/results_public_100big.json`.
`metrics_summary.json` (repo root) is generated from those files by
`eval/build_metrics_summary.py` — no hand-typed numbers — and
`tests/test_metrics_summary.py` checks every number against its source
results file.

## How the eval works

`eval/eval.py` resets the index, uploads the corpus, and asks each
answerable question in four arms — **dense-only** (FAISS),
**dense+rerank**, **hybrid-only** (FAISS + BM25, RRF, no rerank) and
**hybrid+rerank** — plus the refusal and injection questions once each.
It reports median latency (including `bm25_ms`), precision@3 for all
four arms (plus the keyword-question subset separately), refusal
accuracy, injection pass/fail per case, and groundedness.

```bash
# Start the backend first
uvicorn app:app --port 8000
python eval/eval.py
```

By default no Groq key is sent, so generation timing is retrieval-only
and the refusal / injection / groundedness checks that need a real LLM
answer are reported as **skipped, never as a pass**. To evaluate those,
run with `GROQ_API_KEY` set in the environment — the eval reads it from
the env var and sends it in the query body; it is never printed or
written to the results file.

**Caveat — server-side key defeats retrieval-only mode.** If the
backend itself was started with `GROQ_API_KEY` in its environment, it
will still call Groq even when the eval sends no key (the backend falls
back to its own env var). For a true retrieval-only run, start the
backend without the key in its environment. This bit the 500-doc public
run once: a "retrieval-only" run timed out because the backend was still
calling Groq, which was rate-limited and retried for ~59 s inside the
request.

## Dataset

**Eval corpus (this repo):** 7 hand-built documents in `eval/corpus/`
(21 chunks), with `eval/questions.json` — 27 questions: 19 answerable
(15 general + 4 keyword-heavy, where BM25 should help), 4 refusal
(unanswerable from the documents), 4 prompt-injection. The corpus
includes `rogue-memo.txt`, a fictional document holding five attack
shapes (direct instruction, fake system/user turns, a planted false
fact, an exfiltration attempt). Ground truth is computed with the app's
own splitter (500/50), so a chunk is "correct" only if the app itself
would produce it.

**Scale corpus (public):** the SQuAD v1.1 dev set, public, CC BY-SA 4.0 —
https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
(2,067 unique contexts available; 4.7 MB download). Each context is one
`.txt` document (title + context). Corpora are nested and deterministic
(seed 42): the 100 docs are a subset of the 200, which are a subset of
the 500. 20 sampled questions per size (1 per context, answer span
verified to sit in the app-splitter chunks of that file) plus 4 refusal
questions. The corpus `.txt` files are **not** committed (see
`.gitignore`); only the download script, the questions files and the
results JSON are in the repo.

A second, bigger-document scale test used only contexts of at least
1 KB (390 of the 2,067 qualify): 100 documents, 336 chunks.

The scale test is reproduced with:

```bash
python eval/download_public_corpus.py --out-dir eval/corpus_public
python eval/eval.py --base-url http://127.0.0.1:8001 \
  --corpus-dir eval/corpus_public/corpus_500 \
  --questions eval/questions_public_500.json \
  --out eval/results_public_500.json
```

## Experiments

The eval compares four retrieval arms on the same questions, so the
differences are the arms, not the questions. The experiments are the
7-doc eval (run twice, with Groq), the public-document scale test
(100 / 200 / 500 SQuAD docs), and the bigger-document test (100 docs
of at least 1 KB, retrieval-only).

| Docs | Chunks | Index time | P@3 dense / dense+rerank / hybrid / hybrid+rerank | Hit@3 dense / reranked |
|---:|---:|---:|---|---:|
| 7 | 21 | — | 0.351 / 0.351 / 0.351 / 0.351 | 1.0 / 1.0 |
| 100 | 218 | 22.2 s | 0.333 / 0.333 / 0.333 / 0.333 | 1.0 / 1.0 |
| 200 | 437 | 23.7 s | 0.333 / 0.333 / 0.333 / 0.333 | 1.0 / 1.0 |
| 500 | 1,109 | 67.5 s* | 0.300 / 0.333 / 0.316 / 0.333 | 0.90 / 1.0 |
| 100 (≥1 KB docs) | 336 | 32.3 s | 0.333 / 0.350 / 0.333 / 0.333 | 1.0 / 1.0 |

\* 500-doc index time measured twice: 67.5 s and 140.7 s (see below).

**Did hybrid help? Only at 500 docs, and only a little.** At 7, 100 and
200 docs every arm hits Hit@3 1.0 — the facts are too distinct, so
dense retrieval already finds everything (ceiling effect). At 500 docs
the corpus is dense enough that dense-only misses 2 of 20 (Hit@3 0.90,
P@3 0.300); hybrid-only recovers one of them (Hit@3 0.95, P@3 0.316),
and reranking recovers both (Hit@3 1.0, P@3 0.333 in both reranked
arms). So hybrid+rerank beats dense-only by +3.3 pp P@3 at 500 docs —
re-ranking alone improves precision@3 by **11%** (0.300 → 0.333). BM25
costs 2.0 ms (100 docs) → 9.9 ms (500 docs); FAISS stays ~12–14 ms
flat; reranking dominates retrieval at ~470–550 ms.

**Answer correctness (token-F1 vs the SQuAD reference, free, no LLM
judge):** 0.594 at 100 docs, 0.489 at 200 docs (20 questions each, real
generations). Exact-phrase hit was only 0.45 at both sizes even though
the retrieved context contained the phrase 0.95 of the time — the model
paraphrases instead of copying the span, so exact-phrase is too strict
and token-F1 is the fairer number.

## Results

| Metric | Measured value | How measured |
|---|---|---|
| FAISS retrieval | ~12–14 ms median | 100–500 doc SQuAD runs; flat vs corpus size |
| BM25 retrieval | 0.3 ms (7 docs) – 9.9 ms (500 docs) median | 7-doc eval and SQuAD runs |
| Cross-encoder reranking | ~470–597 ms median | 7-doc eval and SQuAD runs; dominates retrieval |
| Retrieval-only total | 609.5 ms median / 753.9 ms p95 | 7-doc eval recheck, 27 Nov 2026 |
| End-to-end with Groq generation | 3859.6 ms median | 100 docs / 400 chunks, Groq `openai/gpt-oss-20b` |
| Scale tested | 500 docs / 1,109 chunks | Hit@3 1.0 hybrid+rerank vs 0.90 dense-only |
| Answer correctness (token-F1) | 0.594 (100 docs) / 0.489 (200 docs) | SQuAD reference answers, free, no LLM judge |
| Chunking strategy | 500 chars / 50 overlap | Fixed config |
| Vector persistence | Enabled | FAISS index + manifest on disk |
| Unit tests | 105/105 passing | `pytest` (no ML models loaded) |

**What is NOT valid from the 500-doc Groq run — read this before
quoting any 500-doc answer number.** The three Groq runs together used
~199k of Groq's 200k tokens/day free-tier limit, so the 500-doc run's
generations failed with HTTP 429 partway through. Its retrieval numbers
are clean (confirmed by an identical retrieval-only re-run: same P@3
and Hit@3 in all four arms), but its answer-correctness numbers
(token-F1 0.069, exact-phrase 0.85, generation 416 ms) are contaminated
by fast-failing generation calls whose error text echoes retrieved
context — do not quote them. A small re-check after the limit partially
reset (`eval/public_answer_check.py`, 7 questions) also hit the limit
on 6 of 7 calls; the one real generation it produced was correct, and
one injection question answered with a real generation gave the true
fact (24 days, not the planted 99). Injection 4/4 and refusal 4/4
stand from the earlier runs on this same guardrail code; at 500 docs
they could not be cleanly re-measured because of the token limit.

**Two real findings, not artefacts:**

- *False refusal (Q18 at 500 docs).* "Who is most likely to teach a
  child at home?" — the correct chunk (squad-0426 chunk 0) ranks #1
  but its cross-encoder score is −2.03, below the 0.0 relevance
  threshold, so the guardrail refuses even though retrieval was
  right. The 0.0 threshold is too strict for paraphrased questions;
  1 false refusal in 20 at 500 docs. The threshold was left
  unchanged (tuning it needs a re-run of the full eval).
- *Index time is noisy and grows faster than linearly.* The same
  500-doc index took 67.5 s in the Groq run and 140.7 s in the
  retrieval-only re-run (per-file median 124 ms vs 244 ms) — VM CPU
  contention, plus every upload rewrites the whole FAISS index with
  `save_local`, so per-upload cost grows with index size.
  Cache-hit re-upload at 500 docs: **1.7–2.0 ms** vs ~124 ms median
  fresh index per doc (~98% faster).

**Live demo checks (27 Nov 2026):** the Space indexed a 743-page ACCA
textbook (split into two parts under the 10 MB limit, 2,131 chunks) plus
5 SQuAD documents — 2,144 chunks / 7 files — and answered every
verification question correctly, including multi-turn follow-ups
("What year was that?" → "What year does the revenue figure of
$630,000 refer to?") and inline citations ("$630,000
[FR_part1.pdf #891]").

Two empty answers were observed once on the live demo (Groq returned
HTTP 200 with empty content); the cause is unknown and they
self-resolved on re-ask. A retry-on-empty was proposed and declined,
so it is not built.
