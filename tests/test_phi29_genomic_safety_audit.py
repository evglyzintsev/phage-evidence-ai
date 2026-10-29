import io
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402


PARENT_ID = "Phi29_GENOMIC_SAFETY_SCORE"
CHILD_IDS = [
    "Phi29_AMR_VIRULENCE",
    "Phi29_GENOMIC_LYSOGENY_MARKERS",
    "Phi29_LIFECYCLE_BEHAVIOUR",
]


class Phi29GenomicSafetyAuditSemanticRegression(unittest.TestCase):
    def test_proof_projection_requires_one_consumed_evidence_claim_pair(self):
        phages = [{
            "external_evidence_route": {
                "evidence_claim_links": [{
                    "evidence_link_id": "lifecycle-link",
                    "evidence_id": "lifecycle-record",
                    "target_leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                    "evidence_link_verdict": "supports",
                    "judgment_method": "deterministic",
                    "judgment_event_id": "lifecycle-judgment",
                    "passage_ids": ["lifecycle-passage"],
                    "verdict_confidence": 0.9,
                    "consumed": True,
                    "scientific_work_completed": True,
                    "durable_consumer": {
                        "consumer_type": "material_leaf",
                        "consumer_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                    },
                }, {
                    "evidence_link_id": "marker-link",
                    "evidence_id": "marker-screen",
                    "target_leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
                }],
            },
        }]
        proof_rows = [{
            "canonical_evidence_id": "lifecycle-record",
            "claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
        }, {
            "canonical_evidence_id": "lifecycle-record",
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
        }]

        attached, _ = compare_scores.proof_rows_attached_to_canonical_links(
            phages,
            proof_rows,
        )

        self.assertEqual(attached, [proof_rows[0]])

    def test_parent_projection_ignores_unrelated_score_parent_leaves(self):
        resolved_child = {
            "status": "externally_supported",
            "confidence": 0.90,
            "route_state": "attempted",
            "leaf_objects_materialized": True,
            "leaf_audits_terminal": True,
            "leaf_verdicts_resolved": True,
            "execution_completed": True,
            "evidence_claim_links": [],
        }
        aggregate_route = {
            "leaf_routes": {
                **{
                    child_id: {
                        **resolved_child,
                        "leaf_claim_id": child_id,
                    }
                    for child_id in CHILD_IDS
                },
                "Phi29_GENOME_QUALITY": {
                    "status": "unresolved",
                    "leaf_audits_terminal": False,
                    "leaf_verdicts_resolved": False,
                },
                "Phi29_ANNOTATION_CONFIDENCE": {
                    "status": "unresolved",
                    "leaf_audits_terminal": False,
                    "leaf_verdicts_resolved": False,
                },
            }
        }
        parent = compare_scores.score_parent_route_from_schema_children(
            {
                "claim_id": PARENT_ID,
                "claim_type": "hard_safety",
                "required_leaf_claim_ids": CHILD_IDS,
            },
            aggregate_route,
        )

        self.assertEqual(parent["status"], "externally_supported")
        self.assertTrue(parent["leaf_audits_terminal"])
        self.assertTrue(parent["leaf_verdicts_resolved"])
        self.assertEqual(parent["required_leaf_claim_ids"], CHILD_IDS)

    def test_partial_parent_uses_only_schema_children_and_reports_limitations(self):
        lifecycle_link = {
            "evidence_link_id": "phi29-lifecycle-link",
            "evidence_id": "phi29-lifecycle-evidence",
            "candidate_id": "Phi29",
            "target_leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
            "source_query_leaf_id": "Phi29_LIFECYCLE_BEHAVIOUR",
            "parent_claim_id": PARENT_ID,
            "source_type": "exact_phage_experimental_characterization",
            "evidence_link_verdict": "supports",
            "judgment_method": "deterministic",
            "judgment_event_id": "phi29-lifecycle-judgment",
            "judgment_contract_version": compare_scores.EVIDENCE_JUDGMENT_CONTRACT_VERSION,
            "passage_ids": ["phi29-lifecycle-passage"],
            "verdict_confidence": 0.90,
            "consumed": True,
            "evidence_effect_applied": True,
            "scientific_work_completed": True,
            "resolving_source_contract_satisfied": True,
            "compatibility_evidence": {
                "passage_or_finding": (
                    "Phage phi29 is a virulent phage of Bacillus subtilis "
                    "with no known lysogenic cycle."
                ),
            },
            "durable_consumer": {
                "consumer_type": "material_leaf",
                "consumer_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                "parent_claim_id": PARENT_ID,
            },
        }
        routes = {
            "Phi29_AMR_VIRULENCE": {
                "candidate_id": "Phi29",
                "terminal_state": "blocked_missing_sequence_screen_capability",
                "execution_blocked_reason": "blocked_missing_sequence_screen_capability",
                "leaf_audits_terminal": True,
                "more_fetching_can_help": False,
                "evidence_claim_links": [],
            },
            "Phi29_GENOMIC_LYSOGENY_MARKERS": {
                "candidate_id": "Phi29",
                "terminal_state": "pending_replan",
                "leaf_audits_terminal": False,
                "more_fetching_can_help": True,
                "next_action": "run_bounded_query_replanner",
                "evidence_claim_links": [],
            },
            "Phi29_LIFECYCLE_BEHAVIOUR": {
                "candidate_id": "Phi29",
                "terminal_state": "target_reached",
                "leaf_audits_terminal": True,
                "more_fetching_can_help": False,
                "evidence_claim_links": [lifecycle_link],
            },
        }
        parent = compare_scores.score_vs_literature_verdict(
            "Phi29", routes, 0.90
        )
        parent.update({
            "score_parent_id": PARENT_ID,
            "reported_score_value": 1.0,
            "direct_leaf_claim_ids": CHILD_IDS,
            "expanded_leaf_claim_ids": CHILD_IDS,
        })
        leaf_ledger = compare_scores.reconcile_material_leaf_ledger(
            "Phi29", routes, 0.90
        )["rows"]
        states = {row["leaf_claim_id"]: row["state"] for row in leaf_ledger}

        self.assertEqual(states["Phi29_LIFECYCLE_BEHAVIOUR"], "resolved_support")
        self.assertEqual(states["Phi29_AMR_VIRULENCE"], "technical_blocker")
        self.assertEqual(states["Phi29_GENOMIC_LYSOGENY_MARKERS"], "pending_automated_action")
        self.assertEqual(parent["score_consistency_verdict"], "partially_consistent_with_external_evidence")
        self.assertEqual(parent["supported_claim_ids"], ["Phi29_LIFECYCLE_BEHAVIOUR"])

        final = {
            "ranked_phages": [{
                "phage_id": "Phi29",
                "score_vs_literature_verdict": {
                    "score_parent_verdicts": {PARENT_ID: parent},
                },
            }],
            "score_leaf_publication_gate": {
                "canonical_material_leaf_ledger": leaf_ledger,
            },
            "evidence_claim_links": [lifecycle_link],
            "canonical_evidence_record_map": {
                "phi29-lifecycle-evidence": {
                    "source_title": "Saved exact-Phi29 lifecycle fixture",
                    "pmid": "16193065",
                    "passage_or_finding": (
                        "FULL TEXT METADATA " * 50
                    ),
                },
            },
        }
        output = io.StringIO()
        compare_scores.write_genomic_safety_parent_audit(output, final)
        markdown = output.getvalue()

        self.assertIn(
            "`Phi29_GENOMIC_SAFETY_SCORE` partially matches independent evidence",
            markdown,
        )
        for child_id in CHILD_IDS:
            self.assertIn(child_id, markdown)
        self.assertIn("blocked_missing_sequence_screen_capability", markdown)
        self.assertIn("with no known lysogenic cycle", markdown)
        self.assertNotIn("FULL TEXT METADATA", markdown)
        self.assertNotIn("Phi29_GENOME_QUALITY", markdown)
        self.assertNotIn("Phi29_ANNOTATION_CONFIDENCE", markdown)


if __name__ == "__main__":
    unittest.main()
