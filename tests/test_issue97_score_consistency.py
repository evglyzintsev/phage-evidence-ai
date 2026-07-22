import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue97ScoreConsistencyTests(unittest.TestCase):
    LEAVES = (
        "T7_AMR_VIRULENCE",
        "T7_LYSOGENY_MARKERS",
        "T7_TRANSDUCTION_SAFETY",
    )

    @staticmethod
    def leaf(leaf_id, verdict, *, confidence=0.95):
        link = {
            "evidence_link_id": f"{leaf_id}-link",
            "evidence_id": f"{leaf_id}-paper",
            "canonical_evidence_id": f"{leaf_id}-paper",
            "candidate_id": "T7",
            "claim_id": leaf_id,
            "source_type": "exact_candidate_literature",
            "evidence_link_verdict": verdict,
            "consumed": True,
            "evidence_effect_applied": True,
            "passage_ids": [f"{leaf_id}-passage"],
            "judgment_method": "deterministic",
            "judgment_event_id": f"{leaf_id}-judgment",
            "reason": "explicit exact-phage passage",
            "verdict_confidence": confidence,
            "fulltext_checked": True,
        }
        route = {
            "confidence": confidence,
            "external_validation_achieved": True,
            "evidence_claim_links": [link],
            "logical_queries_executed": 2,
            "iteration_traces": [{"query_diff_reason": "exact identity"}],
            "terminal_state": "externally_resolved",
            "leaf_audits_terminal": True,
            "more_fetching_can_help": False,
        }
        if verdict == "contradicts":
            route.update({
                "parent_claim_id": "T7 score reliability",
                "material_to_score_parent": True,
                "reported_score_effect": "invalidates_score",
                "claim_scope": "biological_score_component",
            })
            link.update({
                "parent_claim_id": "T7 score reliability",
                "material_to_score_parent": True,
                "reported_score_effect": "invalidates_score",
                "claim_scope": "biological_score_component",
                "candidate_identity_exact": True,
                "exact_claim_domain_match": True,
                "source_target_leaf_identity_exact": True,
                "compatibility_result": "compatible",
            })
        return route

    def test_all_material_score_claims_supported_yields_one_consistent_verdict(self):
        verdict = compare_scores.score_vs_literature_verdict(
            "T7",
            {leaf_id: self.leaf(leaf_id, "supports") for leaf_id in self.LEAVES},
            0.90,
        )

        self.assertEqual(
            verdict["score_consistency_verdict"],
            "consistent_with_external_evidence",
        )
        self.assertTrue(verdict["material_claim_coverage_sufficient"])
        self.assertEqual(verdict["external_validation_confidence"], 0.95)
        self.assertEqual(len(verdict["supporting_evidence_ids"]), 3)
        self.assertEqual(verdict["unresolved_claim_ids"], [])

    def test_partial_material_coverage_is_not_externally_verified_as_a_candidate_score(self):
        routes = {
            self.LEAVES[0]: self.leaf(self.LEAVES[0], "supports"),
            self.LEAVES[1]: {"confidence": 0.95, "evidence_claim_links": []},
            self.LEAVES[2]: {"confidence": 0.95, "evidence_claim_links": []},
        }

        verdict = compare_scores.score_vs_literature_verdict("T7", routes, 0.90)

        self.assertEqual(
            verdict["score_consistency_verdict"],
            "partially_consistent_with_external_evidence",
        )
        self.assertFalse(verdict["material_claim_coverage_sufficient"])
        self.assertEqual(verdict["external_validation_confidence"], 0.0)
        self.assertEqual(
            verdict["unresolved_claim_ids"],
            [self.LEAVES[1], self.LEAVES[2]],
        )

    def test_direct_material_contradiction_is_a_candidate_level_conflict(self):
        routes = {
            self.LEAVES[0]: self.leaf(self.LEAVES[0], "contradicts"),
            self.LEAVES[1]: self.leaf(self.LEAVES[1], "supports"),
            self.LEAVES[2]: self.leaf(self.LEAVES[2], "supports"),
        }

        verdict = compare_scores.score_vs_literature_verdict("T7", routes, 0.90)

        self.assertEqual(
            verdict["score_consistency_verdict"],
            "conflicts_with_external_evidence",
        )
        self.assertEqual(verdict["contradicted_claim_ids"], [self.LEAVES[0]])
        self.assertEqual(verdict["score_impact"], "direct_material_contradiction_invalidates_reported_score")
        self.assertTrue(verdict["score_invalidation_achieved"])
        self.assertFalse(verdict["external_validation_achieved"])

    def test_projection_includes_reported_score_and_consumed_evidence_counts(self):
        verdict = {
            "reported_delfi_score": 1.0,
            "score_consistency_verdict": "not_enough_external_evidence",
            "material_json_score_claims": [{"claim_id": "T7_AMR_VIRULENCE"}],
            "material_score_claim_ids": ["T7_AMR_VIRULENCE"],
            "material_score_claims_addressed": [],
            "unresolved_claim_ids": ["T7_AMR_VIRULENCE"],
            "supporting_evidence_ids": [],
            "weakening_evidence_ids": [],
            "contradicting_evidence_ids": [],
            "consumed_resolving_evidence_link_ids": [],
            "external_validation_confidence": 0.0,
            "search_coverage_confidence": 0.90,
            "score_impact": "not_assessable_without_consumed_resolving_evidence",
            "calculation_trace": ["no consumed evidence"],
        }
        rows = compare_scores.build_candidate_score_consistency(
            [{
                "phage_id": "T7",
                "external_evidence_route": {
                    "terminal_reason": "no_materially_new_strategy",
                    "score_vs_literature_verdict": verdict,
                },
            }],
            [{"candidate_id": "T7", "fulltexts_obtained": 0, "deterministic_judgments": 0,
              "llm_judgments_consumed": 0}],
        )

        self.assertEqual(rows[0]["reported_delfi_score"], 1.0)
        self.assertEqual(rows[0]["material_claims_total"], 1)
        self.assertEqual(rows[0]["final_stop_reason"], "no_materially_new_strategy")
        self.assertEqual(rows[0]["search_coverage_confidence"], 0.90)

    def test_verifier_rejects_confidence_without_consumed_resolving_evidence(self):
        row = {
            "candidate_id": "T7",
            "reported_delfi_score": 1.0,
            "score_consistency_verdict": "not_externally_verified",
            "material_json_score_claims": [],
            "material_claims_addressed": [],
            "material_claims_total": 3,
            "supporting_evidence_ids": [],
            "weakening_evidence_ids": [],
            "contradicting_evidence_ids": [],
            "consumed_resolving_evidence_link_ids": [],
            "fulltexts_obtained": 0,
            "judgments_consumed": 0,
            "llm_judgments_consumed": 0,
            "score_impact": "not_assessable_without_consumed_resolving_evidence",
            "external_validation_confidence": 0.90,
            "search_coverage_confidence": 0.90,
            "calculation_trace": [],
            "final_stop_reason": "no_materially_new_strategy",
        }
        report = {
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {
                    "score_vs_literature_verdict": {
                        "score_consistency_verdict": "not_enough_external_evidence",
                        "external_validation_confidence": 0.90,
                    },
                },
            }],
            "candidate_score_consistency": [row],
            "client_publishable": False,
        }
        errors = []

        verify_audit_integrity.verify_candidate_score_consistency(report, errors)

        self.assertTrue(any("rises without consumed resolving evidence" in error for error in errors))
        self.assertTrue(any("insufficient-evidence verdict must retain zero" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
