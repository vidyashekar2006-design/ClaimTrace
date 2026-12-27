
"""
Unit tests for research evaluation logic in src/evaluate.py.
Verifies classification metrics, FEVER scoring, evidence recall,
confusion matrix structure, and subset limiting.
"""

import os
import unittest

from src.evaluate import (
    compute_classification_metrics,
    evaluate_dataset,
    fever_score,
    evidence_recall_at_k,
    _extract_gold_evidence_sets,
)
from src.pipeline import ClaimTracePipeline
from src.verification import (
    LABEL_SUPPORTED,
    LABEL_REFUTED,
    LABEL_NEI,
)


class TestEvaluation(unittest.TestCase):

    def test_compute_classification_metrics_perfect(self):
        y_true = [LABEL_SUPPORTED, LABEL_REFUTED, LABEL_NEI]
        y_pred = [LABEL_SUPPORTED, LABEL_REFUTED, LABEL_NEI]

        res = compute_classification_metrics(y_true, y_pred)

        self.assertEqual(res["accuracy"], 1.0)
        self.assertEqual(res["macro_f1"], 1.0)
        self.assertEqual(res["macro_precision"], 1.0)
        self.assertEqual(res["macro_recall"], 1.0)
        self.assertIn("confusion_matrix", res)

    def test_compute_classification_metrics_empty(self):
        res = compute_classification_metrics([], [])

        self.assertEqual(res["accuracy"], 0.0)
        self.assertEqual(res["macro_f1"], 0.0)

    def test_extract_gold_evidence_sets(self):
        example = {
            "evidence": [
                [
                    [0, 100, "Page_A", 1],
                    [0, 100, "Page_B", 2],
                ],
                [
                    [1, 200, "Page_C", 3],
                ],
            ]
        }

        result = _extract_gold_evidence_sets(example)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            result[0],
            {"Page_A|1", "Page_B|2"},
        )
        self.assertEqual(
            result[1],
            {"Page_C|3"},
        )

    def test_fever_score_accepts_any_complete_alternative_evidence_set(self):
        results = [
            {
                "gold_label": LABEL_SUPPORTED,
                "predicted_label": LABEL_SUPPORTED,
                "gold_evidence_sets": [
                    {"Page_A|1", "Page_B|2"},
                    {"Page_C|3"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_C", "line_num": 3},
                ],
            }
        ]

        self.assertEqual(fever_score(results), 1.0)

    def test_fever_score_rejects_incomplete_evidence_set(self):
        results = [
            {
                "gold_label": LABEL_SUPPORTED,
                "predicted_label": LABEL_SUPPORTED,
                "gold_evidence_sets": [
                    {"Page_A|1", "Page_B|2"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            }
        ]

        self.assertEqual(fever_score(results), 0.0)

    def test_fever_score_rejects_incorrect_classification(self):
        results = [
            {
                "gold_label": LABEL_SUPPORTED,
                "predicted_label": LABEL_REFUTED,
                "gold_evidence_sets": [
                    {"Page_A|1"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            }
        ]

        self.assertEqual(fever_score(results), 0.0)

    def test_fever_score_gives_nei_credit_without_evidence(self):
        results = [
            {
                "gold_label": LABEL_NEI,
                "predicted_label": LABEL_NEI,
                "gold_evidence_sets": [],
                "retrieved_evidence": [],
            }
        ]

        self.assertEqual(fever_score(results), 1.0)

    def test_fever_score_averages_claim_scores(self):
        results = [
            {
                "gold_label": LABEL_NEI,
                "predicted_label": LABEL_NEI,
                "gold_evidence_sets": [],
                "retrieved_evidence": [],
            },
            {
                "gold_label": LABEL_SUPPORTED,
                "predicted_label": LABEL_SUPPORTED,
                "gold_evidence_sets": [{"Page_A|1"}],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            },
            {
                "gold_label": LABEL_REFUTED,
                "predicted_label": LABEL_REFUTED,
                "gold_evidence_sets": [{"Page_B|2"}],
                "retrieved_evidence": [],
            },
        ]

        self.assertAlmostEqual(fever_score(results), 2 / 3)

    def test_evidence_recall_at_k_requires_complete_evidence_set(self):
        results = [
            {
                "gold_evidence_sets": [
                    {"Page_A|1", "Page_B|2"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                    {"doc_id": "Page_B", "line_num": 2},
                ],
            }
        ]

        self.assertEqual(evidence_recall_at_k(results, k=2), 1.0)

    def test_evidence_recall_at_k_rejects_partial_evidence(self):
        results = [
            {
                "gold_evidence_sets": [
                    {"Page_A|1", "Page_B|2"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            }
        ]

        self.assertEqual(evidence_recall_at_k(results, k=5), 0.0)

    def test_evidence_recall_at_k_respects_cutoff(self):
        results = [
            {
                "gold_evidence_sets": [
                    {"Page_A|1"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Other_Page", "line_num": 1},
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            }
        ]

        self.assertEqual(evidence_recall_at_k(results, k=1), 0.0)
        self.assertEqual(evidence_recall_at_k(results, k=2), 1.0)

    def test_evidence_recall_at_k_excludes_nei_claims(self):
        results = [
            {
                "gold_evidence_sets": [],
                "retrieved_evidence": [],
            },
            {
                "gold_evidence_sets": [
                    {"Page_A|1"},
                ],
                "retrieved_evidence": [
                    {"doc_id": "Page_A", "line_num": 1},
                ],
            },
        ]

        self.assertEqual(evidence_recall_at_k(results, k=5), 1.0)

    def test_evidence_recall_at_k_handles_no_verifiable_claims(self):
        results = [
            {
                "gold_evidence_sets": [],
                "retrieved_evidence": [],
            }
        ]

        self.assertEqual(evidence_recall_at_k(results, k=5), 0.0)

    def test_evaluate_dataset_subset_limiting(self):
        root_dir = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        dev_path = os.path.join(
            root_dir, "data", "fever_sample_dev.jsonl"
        )
        corpus_path = os.path.join(
            root_dir, "data", "fever_sample_corpus.jsonl"
        )

        pipeline = ClaimTracePipeline(corpus_path=corpus_path)

        res_full = evaluate_dataset(
            pipeline,
            dev_path,
            retrieval_method="bm25",
            top_k=3,
        )

        res_subset = evaluate_dataset(
            pipeline,
            dev_path,
            retrieval_method="bm25",
            top_k=3,
            max_samples=3,
        )

        self.assertGreater(res_full["dataset_size"], 3)
        self.assertEqual(res_subset["dataset_size"], 3)
        self.assertEqual(len(res_subset["per_claim_results"]), 3)
        self.assertIn("model_name", res_subset)
        self.assertIn("evaluation_timestamp", res_subset)


if __name__ == "__main__":
    unittest.main()
