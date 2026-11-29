"""Small fixed-answer checks that guard the evaluation, not the application."""
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ir_measures
from run import extract_answer
from score import official_answer_scorer


class ScoringChecks(unittest.TestCase):
    def test_partial_evidence_is_not_full_recall(self):
        values = ir_measures.calc_aggregate([ir_measures.Success@5, ir_measures.R@10],
            {"q": {"a": 1, "b": 1}}, {"q": {"a": 2.0, "wrong": 1.0}})
        self.assertEqual(values[ir_measures.Success@5], 1)
        self.assertEqual(values[ir_measures.R@10], 0.5)

    def test_missing_request_stays_in_denominator(self):
        values = ir_measures.calc_aggregate([ir_measures.Success@5],
            {"q1": {"a": 1}, "q2": {"b": 1}}, {"q1": {"a": 1.0}})
        self.assertEqual(values[ir_measures.Success@5], 0.5)

    def test_official_answer_rules(self):
        exact, f1 = official_answer_scorer()
        self.assertTrue(exact("The Home Rule League.", "Home Rule League"))
        self.assertFalse(exact("yes", "no"))
        self.assertEqual(f1("yes", "no")[0], 0)
        self.assertAlmostEqual(f1("New York", "New York City")[0], 0.8)

    def test_short_answer_is_extracted_without_explanation(self):
        answer, ok = extract_answer("It opened in 1998.[1]\nFINAL_ANSWER: 1998")
        self.assertEqual(answer, "1998")
        self.assertTrue(ok)
        answer, ok = extract_answer("No final answer marker here")
        self.assertFalse(ok)
        self.assertEqual(answer, "No final answer marker here")


if __name__ == "__main__":
    unittest.main(verbosity=2)
