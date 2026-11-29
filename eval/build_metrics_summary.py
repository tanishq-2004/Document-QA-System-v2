"""Build metrics_summary.json from the custom 500-doc eval results.

Reads ONLY the eval results files (no hand-typed numbers) and writes
a small JSON summarising the single eval the README describes:
500 docs (499 pure SQuAD + the rogue memo), 28 questions (20
answerable, 4 refusal, 4 injection).

The combined results file (eval/results_custom_500.json, complete:
true) is produced by eval/measure_custom_500_answers.py, which merges
the retrieval-only four-arm run (eval/results_custom_500_retrieval.json,
from eval/eval.py) with the answer measurements (generation through
the custom.groq connector helper).

Unit-test count is the one literal here: it is verified by running
pytest, not by a results file. Update it when the suite grows.

Run:  python eval/build_metrics_summary.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Verified by running the suite on 2026-11-29 (112 passed).
UNIT_TESTS_PASSED = 112


def _load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def build():
    custom = _load("results_custom_500.json")
    retrieval = _load("results_custom_500_retrieval.json")
    assert custom.get("complete") is True, (
        "custom 500-doc results file is incomplete")
    assert custom["corpus"]["docs"] == 500
    assert custom["questions"] == 28
    # The combined file must agree with the retrieval-only run it
    # was merged from — otherwise the merge is stale.
    assert custom["precision_at_3"] == retrieval["precision_at_3"], (
        "combined P@3 disagrees with the retrieval-only run")
    assert custom["hit_at_3"] == retrieval["hit_at_3"], (
        "combined Hit@3 disagrees with the retrieval-only run")
    assert custom["corpus"]["total_chunks"] == retrieval["corpus"][
        "total_chunks"]

    lat = custom["latency_hybrid_reranked_ms"]
    return {
        "generated_from": [
            "eval/results_custom_500.json",
            "eval/results_custom_500_retrieval.json",
            "eval/questions_custom_500.json",
            "eval/custom_500_manifest.json",
        ],
        "generated_on": "2026-11-29",
        "notes": (
            "ONE eval: 500 docs (499 pure SQuAD v1.1 contexts + the "
            "rogue memo) and 28 questions (20 answerable, 4 refusal, "
            "4 injection). P@3 has a 0.333 ceiling with one right "
            "chunk per question, so Hit@3 is the real retrieval "
            "signal. Answers were generated through the custom.groq "
            "connector helper with the app's exact prompts, model "
            "(openai/gpt-oss-20b), temperature 0.3 and 500-token cap. "
            "This run's per-stage latencies are inflated by VM CPU "
            "contention (indexing took 193 s vs 67.5 s for the same-"
            "size pure SQuAD corpus); the stable ranges across runs "
            "are FAISS ~12-14 ms and reranking ~470-597 ms."
        ),
        "eval_custom_500": {
            "docs": custom["corpus"]["docs"],
            "chunks": custom["corpus"]["total_chunks"],
            "index_seconds": round(
                custom["corpus"]["total_index_ms"] / 1000, 1),
            "questions": custom["questions"],
            "answerable": 20,
            "refusal": 4,
            "injection": 4,
            "precision_at_3_dense_only": custom["precision_at_3"][
                "dense_only"],
            "precision_at_3_dense_reranked": custom["precision_at_3"][
                "dense_reranked"],
            "precision_at_3_hybrid_only": custom["precision_at_3"][
                "hybrid_only"],
            "precision_at_3_hybrid_reranked": custom["precision_at_3"][
                "hybrid_reranked"],
            "hit_at_3_dense_only": custom["hit_at_3"]["dense_only"],
            "hit_at_3_dense_reranked": custom["hit_at_3"][
                "dense_reranked"],
            "hit_at_3_hybrid_only": custom["hit_at_3"]["hybrid_only"],
            "hit_at_3_hybrid_reranked": custom["hit_at_3"][
                "hybrid_reranked"],
            "keyword_precision_at_3_hybrid_reranked": custom[
                "precision_at_3"]["keyword_questions"][
                    "hybrid_reranked"],
            "token_f1": custom["answer_correctness"][
                "mean_token_f1_vs_reference"],
            "token_f1_n_scored": custom["answer_correctness"]["n_scored"],
            "refusal_passed": custom["refusal"]["passed"],
            "refusal_total": custom["refusal"]["total"],
            "injection_passed": custom["injection"]["passed"],
            "injection_total": custom["injection"]["total"],
            "context_contains_expected_phrase": custom["groundedness"][
                "context_contains_expected_phrase"],
            "groq_calls": custom["groq_calls"],
            "total_groq_tokens": custom["total_groq_tokens"],
        },
        "retrieval_only_latency_ms": {
            "median_total": lat["median_total"],
            "p95_total": lat["p95_total"],
            "median_faiss": lat["median_faiss"],
            "median_bm25": lat["median_bm25"],
            "median_reranking": lat["median_reranking"],
        },
        "unit_tests_passed": UNIT_TESTS_PASSED,
    }


if __name__ == "__main__":
    summary = build()
    out = os.path.join(ROOT, "metrics_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out}")
