import sys
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue132AggregationPublicationTests(unittest.TestCase):
    @staticmethod
    def leaf(leaf_id, direction=None, confidence=0.92, *, pending=False,
             decisive=False, technical_diagnostic=False):
        route = {
            "candidate_id": "T7",
            "parent_claim_id": "T7 score reliability",
            "material_to_score_parent": True,
            "reported_score_effect": "raises_or_lowers_reported_score",
            "claim_scope": (
                "technical_input_derived_score"
                if technical_diagnostic else "biological_score_component"
            ),
            "technical_comparison_applicable": False if technical_diagnostic else None,
            "leaf_audits_terminal": not pending,
            "more_fetching_can_help": pending,
            "terminal_state": "pending_replan" if pending else "externally_resolved",
            "logical_queries_executed": 2,
            "comprehensive_literature_search_completed": not pending,
            "iteration_traces": [
                {"query_diff_reason": "exact identity"},
                {"query_diff_reason": "domain synonym"},
            ],
            "evidence_claim_links": [],
        }
        if direction:
            route["evidence_claim_links"] = [{
                "evidence_link_id": f"{leaf_id}-{direction}",
                "evidence_id": f"paper-{leaf_id}-{direction}",
                "candidate_id": "T7",
                "claim_id": leaf_id,
                "parent_claim_id": "T7 score reliability" if decisive else None,
                "material_to_score_parent": decisive,
                "reported_score_effect": "invalidates_score" if decisive else None,
                "claim_scope": route["claim_scope"],
                "technical_comparison_applicable": False if technical_diagnostic else None,
                "source_type": "exact_candidate_literature",
                "evidence_link_verdict": direction,
                "consumed": True,
                "evidence_effect_applied": True,
                "passage_ids": [f"passage-{leaf_id}"],
                "judgment_method": "deterministic",
                "judgment_event_id": f"judgment-{leaf_id}",
                "verdict_confidence": confidence,
                "fulltext_checked": True,
                "candidate_identity_exact": True,
                "exact_claim_domain_match": True,
                "source_target_leaf_identity_exact": True,
                "compatibility_result": "compatible",
            }]
        return route

    @staticmethod
    def phage(routes):
        verdict = compare_scores.score_vs_literature_verdict("T7", routes, 0.90)
        return {
            "phage_id": "T7",
            "external_evidence_route": {
                "leaf_routes": routes,
                "score_vs_literature_verdict": verdict,
            },
        }

    def test_saved_regression_shape_is_partial_not_whole_score_validation(self):
        routes = {
            "T7_LIFESTYLE": self.leaf("T7_LIFESTYLE", "supports", 0.94),
            "T7_GENOME": self.leaf("T7_GENOME", "supports", 0.93),
            "T7_ANNOTATION": self.leaf("T7_ANNOTATION", "weakens", 0.92),
            "T7_AMR": self.leaf("T7_AMR", pending=True),
        }
        phage = self.phage(routes)
        verdict = phage["external_evidence_route"]["score_vs_literature_verdict"]
        gate = compare_scores.build_score_leaf_publication_gate([phage])

        self.assertEqual(verdict["material_claim_coverage"], {
            "addressed": 3, "total": 4, "fraction": 0.75,
        })
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.0)
        self.assertGreaterEqual(verdict["partial_external_assessment_confidence"], 0.92)
        self.assertTrue(verdict["partial_external_assessment"])
        self.assertFalse(verdict["positive_external_validation_achieved"])
        self.assertFalse(verdict["score_invalidation_achieved"])
        self.assertFalse(verdict["scientific_validation_complete"])
        self.assertFalse(gate["audit_complete"])
        self.assertFalse(gate["external_validation_achieved"])
        self.assertFalse(gate["client_publishable"])
        self.assertEqual(gate["required_leaf_counts"]["pending_automated_action"], 1)
        self.assertTrue(gate["required_leaf_counts"]["reconciles"])

    def test_weakening_only_cannot_validate_the_whole_score(self):
        phage = self.phage({
            "T7_A": self.leaf("T7_A", "weakens", 0.97),
            "T7_B": self.leaf("T7_B", "weakens", 0.95),
        })
        verdict = phage["external_evidence_route"]["score_vs_literature_verdict"]
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.0)
        self.assertEqual(verdict["partial_external_assessment_confidence"], 0.97)
        self.assertFalse(verdict["positive_external_validation_achieved"])
        self.assertTrue(verdict["external_assessment_complete"])
        self.assertTrue(verdict["scientific_validation_complete"])
        self.assertEqual(verdict["directional_assessment_confidence"], 0.95)

    def test_decisive_material_contradiction_can_invalidate_with_other_leaf_pending(self):
        phage = self.phage({
            "T7_A": self.leaf("T7_A", "contradicts", 0.96, decisive=True),
            "T7_B": self.leaf("T7_B", pending=True),
        })
        verdict = phage["external_evidence_route"]["score_vs_literature_verdict"]
        gate = compare_scores.build_score_leaf_publication_gate([phage])

        self.assertFalse(verdict["positive_external_validation_achieved"])
        self.assertTrue(verdict["score_invalidation_achieved"])
        self.assertEqual(verdict["score_invalidation_confidence"], 0.96)
        self.assertTrue(verdict["scientific_validation_complete"])
        self.assertTrue(gate["audit_complete"])
        self.assertFalse(gate["external_validation_achieved"])
        self.assertTrue(gate["score_invalidation_achieved"])
        self.assertTrue(gate["client_publishable"])

    def test_nondecisive_contradiction_does_not_bypass_incomplete_coverage(self):
        contradiction = self.leaf("T7_A", "contradicts", 0.99, decisive=False)
        contradiction["parent_claim_id"] = None
        contradiction["material_to_score_parent"] = False
        contradiction["reported_score_effect"] = None
        phage = self.phage({
            "T7_A": contradiction,
            "T7_B": self.leaf("T7_B", pending=True),
        })
        verdict = phage["external_evidence_route"]["score_vs_literature_verdict"]
        self.assertFalse(verdict["score_invalidation_achieved"])
        self.assertFalse(verdict["scientific_validation_complete"])

    def test_technical_diagnostic_link_cannot_affect_score_confidence(self):
        phage = self.phage({
            "T7_TECHNICAL": self.leaf(
                "T7_TECHNICAL", "supports", 0.99, technical_diagnostic=True,
            ),
        })
        verdict = phage["external_evidence_route"]["score_vs_literature_verdict"]
        self.assertEqual(verdict["consumed_resolving_evidence_link_ids"], [])
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.0)
        self.assertFalse(verdict["scientific_validation_complete"])

    def test_explicitly_applicable_technical_comparison_may_be_consumed(self):
        route = self.leaf(
            "T7_TECHNICAL", "supports", 0.94, technical_diagnostic=True,
        )
        route["technical_comparison_applicable"] = True
        route["evidence_claim_links"][0]["technical_comparison_applicable"] = True
        verdict = compare_scores.score_vs_literature_verdict(
            "T7", {"T7_TECHNICAL": route}, 0.90,
        )
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.94)
        self.assertTrue(verdict["positive_external_validation_achieved"])

    def test_verifier_reconstructs_and_rejects_forged_max_link_success(self):
        routes = {
            "T7_A": self.leaf("T7_A", "supports", 0.95),
            "T7_B": self.leaf("T7_B", pending=True),
        }
        phage = self.phage(routes)
        gate = compare_scores.build_score_leaf_publication_gate([phage])
        gate["candidate_score_vs_literature_rows"][0].update({
            "whole_score_validation_confidence": 0.95,
            "external_validation_confidence": 0.95,
            "classification_target_achieved": True,
            "positive_external_validation_achieved": True,
            "scientific_validation_complete": True,
        })
        gate.update({
            "audit_complete": True,
            "scientific_validation_complete": True,
            "external_validation_achieved": True,
            "target_confidence_achieved": True,
            "client_publishable": True,
            "evidence_validation_invariants_satisfied": True,
            "publication_blockers": [],
        })
        report = {
            "ranked_phages": [phage],
            "score_leaf_publication_gate": gate,
            "audit_complete": True,
            "external_validation_achieved": True,
            "target_confidence_achieved": True,
            "client_publishable": True,
            "report_audience": "client",
        }
        errors = []
        verify_audit_integrity.verify_score_leaf_publication_gate(report, errors)
        self.assertTrue(any("does not reconstruct" in error or "not independently aggregated" in error for error in errors))

    def test_verifier_rejects_report_level_customer_grade_blocker(self):
        routes = {"T7_A": self.leaf("T7_A", "supports", 0.95)}
        phage = self.phage(routes)
        gate = compare_scores.build_score_leaf_publication_gate([phage])
        report = {
            "ranked_phages": [phage],
            "score_leaf_publication_gate": gate,
            "audit_complete": gate["audit_complete"],
            "external_validation_achieved": gate["external_validation_achieved"],
            "score_invalidation_achieved": gate["score_invalidation_achieved"],
            "target_confidence_achieved": gate["target_confidence_achieved"],
            "client_publishable": True,
            "report_audience": "client",
            "why_not_customer_grade": {
                "status": "not_customer_grade",
                "reasons": [{"reason_code": "exact_order_not_validated"}],
            },
        }
        errors = []
        verify_audit_integrity.verify_score_leaf_publication_gate(report, errors)
        self.assertTrue(any("report-level customer-grade blockers" in error for error in errors))

    def test_candidate_contradiction_does_not_contradict_unresolved_pairwise_ranking(self):
        phages = [{
            "phage_id": "T7",
            "literature_consistency": "conflicts_with_external_evidence",
            "safety_tier": "unknown",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
        }]
        result = compare_scores.overall_ranking_reliability(phages, [{
            "ranking_relation_validation": {"status": "not_validated"},
            "ranking_reliability": {"ranking_status": "weak"},
        }])
        self.assertNotEqual(result["ranking_status"], "contradicted")

    def test_only_explicit_consumed_pairwise_impact_can_contradict_relation(self):
        base = {
            "genomic_safety_score": 0.8,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "ranking_reason": {},
            "literature_evidence_items": [],
        }
        higher = {
            **base,
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "pairwise_relation_impacts": [{
                "reported_relation": "T7_above_T3",
                "status": "contradicted",
                "score_impact_explicit": True,
                "evidence_link_ids": ["pairwise-link-1"],
                "confidence": 0.94,
            }],
        }
        lower = {**base, "phage_id": "T3"}
        comparison = compare_scores.compare_pair(higher, lower)
        self.assertEqual(comparison["ranking_relation_validation"]["status"], "contradicted")
        self.assertTrue(comparison["ranking_relation_validation"]["pairwise_relation_impact_proven"])


if __name__ == "__main__":
    unittest.main()
