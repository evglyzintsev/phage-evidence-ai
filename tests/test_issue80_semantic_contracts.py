import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import compare_scores


class Issue80SemanticContractTests(unittest.TestCase):
    def test_cross_leaf_evidence_link_is_not_consumed(self):
        row = {
            "evidence_id": "t7-membrane",
            "leaf_claim_id": "T7_THERAPEUTIC_READINESS",
            "claim_id": "T7 therapeutic readiness",
            "claim_type": "therapeutic_interpretation",
            "evidence_domain": "therapeutic_efficacy",
            "identity_precision": "exact_candidate",
            "candidate_identity_tier": "exact_candidate",
            "claim_relevance": "direct",
            "verdict": "directly_supported",
            "snippet_or_finding": "T7-enhanced CS-PVA membranes were evaluated.",
            "pmid": "12345",
        }
        links = compare_scores.score_evidence_claim_links(
            "T3", "T3_AMR_VIRULENCE", [row], "target_reached"
        )
        self.assertEqual(links, [])

    def test_claim_priority_registry_has_one_score_leaf_set_and_parent(self):
        contract = compare_scores.semantic_claim_priority_contract()
        self.assertEqual(
            contract["required_score_leaf_claim_types"],
            ["amr_virulence", "temperate_lifestyle_risk", "transduction_safety"],
        )
        self.assertTrue(contract["required_score_leaf_claim_types_equal_ranking_critical_blockers"])
        self.assertFalse(contract["hard_safety"]["independent_external_route"])

    def test_optional_host_and_therapy_evidence_cannot_validate_score(self):
        phage = {
            "phage_id": "T3",
            "literature_evidence_items": [{
                "claim_id": "T3 host evidence",
                "claim_type": "host_evidence",
                "claim_relevance": "direct",
                "identity_precision": "exact_candidate",
                "evidence_domain": "host_range",
                "verdict": "directly_supported",
            }],
            "external_validation": {
                "status": "externally_supported",
                "confidence": 0.99,
            },
        }
        reliability = compare_scores.score_reliability_external(phage)
        self.assertNotEqual(reliability["final_score_reliability"], "externally_supported")
        self.assertFalse(reliability["manual_review_required"])

    def test_confidence_fields_are_separate_and_do_not_fallback(self):
        phage = {
            "phage_id": "T3",
            "external_literature_validation": {
                "status": "externally_supported",
            },
            "score_reliability_external": {
                "final_score_reliability": "externally_supported",
                "final_score_reliability_confidence": 0.91,
                "confidence_in_external_verdict": 0.91,
                "confidence_in_external_score_verdict": None,
                "confidence_in_product_maturity_classification": None,
            },
        }
        maturity = compare_scores.maturity_for_score_reliability(phage)
        self.assertEqual(maturity["confidence_in_external_score_verdict"], 0.0)
        self.assertNotEqual(maturity["confidence_in_maturity_decision"], 0.91)
        self.assertIn("confidence_in_customer_grade_decision", maturity["confidence_sources"])

    def test_provenance_gap_gets_true_operation_skip_reason(self):
        row = compare_scores.operation_execution_row(
            "score_external_validation",
            requested=True,
            planned=False,
            actuals={"provenance_gap_reason": "missing_structured_score_provenance"},
        )
        self.assertEqual(row["skipped_reason"], "missing_structured_score_provenance")


if __name__ == "__main__":
    unittest.main()
