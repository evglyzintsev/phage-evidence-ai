import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import compare_scores
import run_evidence_pipeline


class Issue76ConfidenceInitializationTests(unittest.TestCase):
    leaf = "X_AMR_VIRULENCE"

    def route(self, ledger):
        return compare_scores.score_leaf_route("X", self.leaf, [], [], ledger, [])

    def test_empty_traces_use_canonical_provisional_confidence(self):
        route = self.route({"provisional_confidence": 0.3, "provisional_verdict": "unresolved"})
        self.assertEqual(route["confidence"], 0.3)
        self.assertEqual(route["confidence_source"], "canonical_leaf_route_provisional_confidence")
        self.assertEqual(route["terminal_state"], "pending_replan")

    def test_explicit_zero_is_not_replaced_by_fallback(self):
        route = self.route({"confidence": 0.0, "provisional_verdict": "unresolved"})
        self.assertEqual(route["confidence"], 0.0)
        self.assertEqual(route["confidence_source"], "canonical_leaf_route_confidence")

    def test_final_iteration_trace_has_priority(self):
        route = self.route({
            "confidence": 0.3,
            "queries_attempted": [{
                "leaf_claim_id": self.leaf,
                "executed": True,
                "query_iteration": 1,
                "confidence_after": 0.64,
                "logical_query_id": "q1",
            }],
        })
        self.assertEqual(route["confidence"], 0.64)
        self.assertEqual(route["confidence_source"], "final_iteration_trace")

    def test_empty_traces_use_unresolved_policy_when_no_source_exists(self):
        route = self.route({"provisional_verdict": "unresolved"})
        self.assertEqual(route["confidence"], 0.3)
        self.assertEqual(route["confidence_source"], "central_unresolved_confidence_policy")

    def test_last_valid_snapshot_is_read_and_copy_only(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            valid = {
                "report_validated_by_strict_verifier": True,
                "publication_state": "customer_ready",
            }
            (outputs / "ranking_validation_report.json").write_text(json.dumps(valid), encoding="utf-8")
            (outputs / "ranking_validation_report.md").write_text("valid", encoding="utf-8")
            snapshot = run_evidence_pipeline.snapshot_last_valid_report(outputs)
            self.assertIsNotNone(snapshot)
            self.assertEqual(json.loads((outputs / "ranking_validation_report.json").read_text()), valid)
            self.assertEqual((outputs / "ranking_validation_report.md").read_text(), "valid")


if __name__ == "__main__":
    unittest.main()
