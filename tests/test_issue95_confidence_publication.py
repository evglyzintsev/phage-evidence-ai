import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue95ConfidencePublicationTests(unittest.TestCase):
    @staticmethod
    def comprehensive_silent_leaf():
        return {
            "confidence": 0.95,
            "terminal_state": "comprehensive_search_supports_insufficient_verdict",
            "leaf_audits_terminal": True,
            "logical_queries_executed": 2,
            "comprehensive_literature_search_completed": True,
            "literature_source_failures": [],
            "iteration_traces": [
                {"query_diff_reason": f"strategy-{index}"}
                for index in range(8)
            ],
            "evidence_claim_links": [],
            "external_validation_achieved": False,
        }

    def test_search_coverage_is_never_external_validation_confidence(self):
        leaf_routes = {
            leaf_id: self.comprehensive_silent_leaf()
            for leaf_id in (
                "T7_AMR_VIRULENCE",
                "T7_LYSOGENY_MARKERS",
                "T7_TRANSDUCTION_SAFETY",
            )
        }

        verdict = compare_scores.score_vs_literature_verdict("T7", leaf_routes, 0.90)

        self.assertEqual(verdict["verdict"], "literature_insufficient")
        self.assertEqual(verdict["score_consistency_verdict"], "not_enough_external_evidence")
        self.assertEqual(verdict["search_coverage_confidence"], 0.90)
        self.assertEqual(verdict["external_validation_confidence"], 0.0)
        self.assertEqual(verdict["verdict_confidence"], 0.0)
        self.assertFalse(verdict["classification_target_achieved"])
        self.assertFalse(verdict["external_validation_achieved"])

    def test_gate_rejects_high_coverage_with_zero_resolving_evidence(self):
        verdict = {
            "verdict": "literature_insufficient",
            "score_consistency_verdict": "not_enough_external_evidence",
            "verdict_confidence": 0.0,
            "external_validation_confidence": 0.0,
            "search_coverage_confidence": 0.90,
            "classification_target": 0.90,
            "classification_target_achieved": False,
            "external_validation_achieved": False,
            "evidence_validation_inputs_satisfied": False,
            "material_score_claims_addressed": [],
            "consumed_resolving_evidence_link_ids": [],
            "fulltext_reviewed_evidence_ids": [],
            "llm_judgment_consumed_evidence_ids": [],
            "externally_resolved_leaf_claim_ids": [],
        }
        gate = compare_scores.build_score_leaf_publication_gate([{
            "phage_id": "T7",
            "external_evidence_route": {
                "score_vs_literature_verdict": verdict,
                "leaf_routes": {
                    "T7_AMR_VIRULENCE": {
                        "leaf_audits_terminal": True,
                        "terminal_state": "comprehensive_search_supports_insufficient_verdict",
                    },
                },
            },
        }])

        self.assertFalse(gate["audit_complete"])
        self.assertFalse(gate["external_validation_achieved"])
        self.assertFalse(gate["target_confidence_achieved"])
        self.assertFalse(gate["client_publishable"])
        self.assertFalse(gate["evidence_validation_invariants_satisfied"])
        self.assertTrue(any(
            blocker["reason"] == "candidate_external_validation_evidence_missing"
            for blocker in gate["publication_blockers"]
        ))

    def test_semantic_verifier_rejects_the_historical_false_success_shape(self):
        report = {
            "audit_complete": True,
            "external_validation_achieved": True,
            "target_confidence_achieved": True,
            "client_publishable": True,
            "report_audience": "client",
            "ranked_phages": [{"phage_id": "T7"}],
            "score_leaf_publication_gate": {
                "audit_complete": True,
                "external_validation_achieved": True,
                "target_confidence_achieved": True,
                "client_publishable": True,
                "evidence_validation_invariants_satisfied": True,
                "publication_blockers": [],
                "candidate_score_vs_literature_rows": [{
                    "candidate_id": "T7",
                    "verdict": "literature_insufficient",
                    "score_consistency_verdict": "not_externally_verified",
                    "verdict_confidence": 0.90,
                    "external_validation_confidence": 0.90,
                    "search_coverage_confidence": 0.90,
                    "classification_target": 0.90,
                    "classification_target_achieved": True,
                    "evidence_validation_inputs_satisfied": False,
                    "material_claims_addressed": [],
                    "consumed_resolving_evidence_link_ids": [],
                    "fulltext_reviewed_evidence_ids": [],
                    "llm_judgment_consumed_evidence_ids": [],
                    "externally_resolved_leaf_claim_ids": [],
                }],
            },
        }
        errors = []

        verify_audit_integrity.verify_score_leaf_publication_gate(report, errors)

        self.assertTrue(any("literature_insufficient cannot claim" in error for error in errors))
        self.assertTrue(any("zero resolving evidence links" in error for error in errors))
        self.assertTrue(any("zero externally resolved leaves" in error for error in errors))

    def test_completion_fails_closed_when_evidence_invariants_are_absent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "ranking_validation_report.json").write_text(json.dumps({
                "audit_complete": True,
                "external_validation_achieved": True,
                "target_confidence_achieved": True,
                "client_publishable": True,
                "ranked_phages": [],
                "score_leaf_publication_gate": {
                    "evidence_validation_invariants_satisfied": False,
                    "publication_blockers": [],
                },
            }), encoding="utf-8")

            completion = run_evidence_pipeline.build_run_completion(
                output_dir, "issue-95", runtime_seconds=1, integrity_valid=True,
            )

        self.assertFalse(completion["audit_complete"])
        self.assertFalse(completion["external_validation_achieved"])
        self.assertFalse(completion["client_publishable"])
        self.assertEqual(completion["exit_status"], 2)
        self.assertIn({
            "leaf_claim_id": "score_validation",
            "reason": "external_validation_evidence_missing",
        }, completion["blocked_leaves"])


if __name__ == "__main__":
    unittest.main()
