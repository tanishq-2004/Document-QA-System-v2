"""Provenance tests for the eval dashboard (metrics_summary.json).

Every number in the summary JSON must equal the value in the eval
results file it claims to come from — nothing hand-typed. The summary
covers ONE eval: the custom 500-doc eval (499 pure SQuAD + rogue
memo), 28 questions. Run:
python -m pytest tests/test_metrics_summary.py -v
"""

import json
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))

from build_metrics_summary import build


def _load(name):
    with open(os.path.join(REPO, "eval", name)) as f:
        return json.load(f)


class TestMetricsSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(REPO, "metrics_summary.json")) as f:
            cls.summary = json.load(f)
        cls.custom = _load("results_custom_500.json")
        cls.retrieval = _load("results_custom_500_retrieval.json")

    def test_builder_output_matches_committed_file(self):
        self.assertEqual(build(), self.summary)

    def test_custom_500_results_file_is_complete(self):
        self.assertTrue(self.custom["complete"])
        self.assertEqual(self.custom["corpus"]["docs"], 500)
        self.assertEqual(self.custom["questions"], 28)

    def test_custom_500_numbers_match_results_files(self):
        e = self.summary["eval_custom_500"]
        c = self.custom
        self.assertEqual(e["docs"], c["corpus"]["docs"])
        self.assertEqual(e["chunks"], c["corpus"]["total_chunks"])
        self.assertAlmostEqual(
            e["index_seconds"], c["corpus"]["total_index_ms"] / 1000,
            places=1)
        self.assertEqual(e["questions"], 28)
        self.assertEqual((e["answerable"], e["refusal"], e["injection"]),
                         (20, 4, 4))
        self.assertEqual(
            e["precision_at_3_hybrid_reranked"],
            c["precision_at_3"]["hybrid_reranked"])
        self.assertEqual(
            e["precision_at_3_dense_only"],
            c["precision_at_3"]["dense_only"])
        self.assertEqual(
            e["hit_at_3_hybrid_reranked"], c["hit_at_3"]["hybrid_reranked"])
        self.assertEqual(
            e["hit_at_3_dense_only"], c["hit_at_3"]["dense_only"])
        self.assertEqual(
            e["token_f1"],
            c["answer_correctness"]["mean_token_f1_vs_reference"])
        self.assertEqual(e["token_f1_n_scored"], 20)
        self.assertEqual(
            (e["refusal_passed"], e["refusal_total"]), (4, 4))
        self.assertEqual(
            (e["injection_passed"], e["injection_total"]), (4, 4))
        self.assertEqual(
            e["context_contains_expected_phrase"],
            c["groundedness"]["context_contains_expected_phrase"])

    def test_combined_file_agrees_with_retrieval_run(self):
        c, r = self.custom, self.retrieval
        self.assertEqual(c["precision_at_3"], r["precision_at_3"])
        self.assertEqual(c["hit_at_3"], r["hit_at_3"])
        self.assertEqual(c["corpus"]["total_chunks"],
                         r["corpus"]["total_chunks"])
        self.assertEqual(c["corpus"]["total_index_ms"],
                         r["corpus"]["total_index_ms"])

    def test_retrieval_latency_matches_custom_run(self):
        lat = self.summary["retrieval_only_latency_ms"]
        run_lat = self.custom["latency_hybrid_reranked_ms"]
        self.assertEqual(lat["median_total"], run_lat["median_total"])
        self.assertEqual(lat["p95_total"], run_lat["p95_total"])
        self.assertEqual(lat["median_faiss"], run_lat["median_faiss"])
        self.assertEqual(lat["median_bm25"], run_lat["median_bm25"])
        self.assertEqual(lat["median_reranking"],
                         run_lat["median_reranking"])


if __name__ == "__main__":
    unittest.main()
