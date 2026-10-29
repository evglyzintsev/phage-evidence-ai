import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402


def loaded_query(**overrides):
    row = {
        "executed": True,
        "reuse_status": "loaded_from_prior_fetch_attempt_manifest",
        "claim_id": "T7_AMR_VIRULENCE",
        "leaf_claim_id": "T7_AMR_VIRULENCE",
        "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
        "candidate_id": "T7",
        "query_iteration": 1,
        "slot_id": "T7_AMR_VIRULENCE::iteration-1::position-1",
        "logical_query_id": "logical-t7-amr-1",
        "backend_request_id": "backend-t7-amr-1",
        "normalized_query_hash": "hash-t7-amr-1",
        "query": '"T7" genome amr virulence',
        "source": "Europe PMC",
        "records_found": 2,
        "action_type": "keyword_literature_search",
        "proposal_source": "deterministic",
        "action_result_trace": [{
            "action_type": "keyword_literature_search",
            "executor": "literature_query_backend",
            "result_status": "reused",
            "result_record_ids": [],
        }],
    }
    row.update(overrides)
    return row


def exact_genome_proof(**overrides):
    row = {
        "claim_id": "T7_AMR_VIRULENCE",
        "candidate_name": "T7",
        "candidate": "T7",
        "claim_type": "amr_virulence",
        "evidence_domain": "amr_virulence",
        "identity_precision": "exact_candidate",
        "identity_basis": "exact_candidate_accession",
        "source": "RefSeq",
        "source_title": "T7 authoritative genome annotation",
        "database": "RefSeq",
        "accession": "NC_001604.1",
        "verdict": "supported",
        "claim_relevance": "direct",
        "strict_evidence_validated": True,
        "confidence_in_literature_verdict": 0.95,
        "snippet_or_finding": "The T7 phage genome has no identified AMR determinant.",
        "paper_json_route": "supports_score_claim",
    }
    row.update(overrides)
    return row


class Issue77ReusedLineageTests(unittest.TestCase):
    def test_cached_records_without_reconstructable_lineage_are_not_audited(self):
        typed = compare_scores.typed_score_query_lineage(
            "T7",
            {"claim_id": "T7 score reliability"},
            [loaded_query(slot_id=None, logical_query_id=None, backend_request_id=None)],
        )
        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", [], [], {}, loaded_query_lineage=typed
        )
        self.assertEqual(route["route_state"], "reused_history_unreconstructable")
        self.assertEqual(route["all_records_considered"], 0)
        self.assertEqual(route["reused_records_considered_for_verdict"], 0)
        self.assertEqual(route["reused_records_loaded"], 2)
        self.assertFalse(route["verdict_consumed"])

    def test_loaded_filtered_and_considered_records_reconcile(self):
        typed = compare_scores.typed_score_query_lineage(
            "T7", {"claim_id": "T7 score reliability"}, [loaded_query()]
        )
        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", [], [], {}, loaded_query_lineage=typed
        )
        reconciliation = route["reused_record_fate_reconciliation"]
        self.assertEqual(reconciliation["loaded"], 2)
        self.assertEqual(
            reconciliation["loaded"],
            reconciliation["identity_domain_directness_rejected"]
            + reconciliation["considered_for_verdict"],
        )
        self.assertTrue(reconciliation["reconciles"])

    def test_fecal_bacteria_text_cannot_validate_t7_phage_amr_claim(self):
        route = compare_scores.score_leaf_route(
            "T7",
            "T7_AMR_VIRULENCE",
            [exact_genome_proof(
                identity_basis="exact_candidate_name_only",
                source_title="Fecal bacteria associated with diarrhea",
                snippet_or_finding="Fecal bacteria and diarrhea isolate susceptibility results.",
            )],
            [],
            {},
        )
        self.assertEqual(route["evidence_claim_links"], [])

    def test_duplicate_content_produces_one_canonical_evidence_record(self):
        proofs = [
            exact_genome_proof(pmid="123", accession=None),
            exact_genome_proof(pmid="123", accession=None),
        ]
        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", proofs, [], {}
        )
        self.assertEqual(len(route["evidence_claim_links"]), 1)
        self.assertEqual(route["records_consumed"], 1)

    def test_evidence_fate_is_separate_from_pending_claim_route(self):
        link = compare_scores.score_evidence_claim_links(
            "T7", "T7_AMR_VIRULENCE", [exact_genome_proof()], "pending_replan"
        )[0]
        self.assertEqual(link["evidence_link_verdict"], "supports")
        self.assertEqual(link["terminal_state"], "evidence_classified")
        self.assertEqual(link["terminal_fate"], "linked")
        self.assertEqual(link["claim_route_state"], "pending_replan")
        self.assertTrue(link["evidence_link_classified"])
        self.assertTrue(link["evidence_effect_applied"])
        self.assertFalse(link["leaf_final_verdict_consumed"])

    def test_pending_required_leaf_blocks_client_publication(self):
        phage = {
            "phage_id": "T7",
            "external_evidence_route": {
                "leaf_routes": {
                    "T7_AMR_VIRULENCE": {
                        "terminal_state": "pending_replan",
                        "leaf_audits_terminal": False,
                    }
                }
            },
        }
        gate = compare_scores.build_score_leaf_publication_gate([phage])
        self.assertFalse(gate["audit_complete"])
        self.assertFalse(gate["client_publishable"])
        self.assertTrue(any(
            blocker["reason"] == "required_leaf_pending_automated_action"
            for blocker in gate["publication_blockers"]
        ))


if __name__ == "__main__":
    unittest.main()
