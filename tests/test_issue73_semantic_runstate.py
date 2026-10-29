import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402


class Issue73SemanticRunStateTests(unittest.TestCase):
    def test_score_claim_schema_uses_declared_material_leaves_and_dynamic_parent(self):
        phage = {
            "phage_id": "T7",
            "raw_marker_fields": {
                "integrase": False,
                "lysogeny": False,
                "amr": False,
                "virulence": False,
            },
        }
        claims = compare_scores.reported_score_claims_from_phage(phage)
        self.assertEqual(
            set(compare_scores.canonical_score_leaf_ids("T7", claims)),
            {
                claim["leaf_claim_id"] for claim in claims
                if compare_scores.score_leaf_claim_type(claim["leaf_claim_id"])
                in set(compare_scores.canonical_score_leaf_types())
            },
        )
        parent = next(
            claim for claim in claims
            if claim.get("aggregation_role") == "compound_parent"
            and claim.get("score_parent_family") == "genomic_safety"
        )
        self.assertEqual(parent["claim_id"], "T7_GENOMIC_SAFETY_SCORE")
        self.assertEqual(parent["required_leaf_claim_ids"], sorted(compare_scores.canonical_score_leaf_ids("T7", claims)))

    def test_pending_score_parent_is_provisional_and_legacy_field_is_absent(self):
        phage = {"phage_id": "T7", "raw_marker_fields": {"amr": False, "virulence": False}}
        route = compare_scores.build_external_score_validation_route(
            phage,
            {"claim_id": "T7 score reliability", "target_confidence": 0.90, "queries_attempted": []},
            [],
        )["external_evidence_route"]
        self.assertTrue(route["leaf_objects_materialized"])
        self.assertFalse(route["leaf_audits_terminal"])
        self.assertFalse(route["leaf_verdicts_resolved"])
        self.assertFalse(route["verdict_consumed"])
        self.assertEqual(route["aggregation_state"], "provisional_pending_leaf_audits")
        self.assertNotIn("leaf_verdicts_complete", route)
        for leaf in route["leaf_routes"].values():
            self.assertEqual(
                (leaf["leaf_objects_materialized"], leaf["leaf_audits_terminal"], leaf["leaf_verdicts_resolved"]),
                (True, False, False),
            )
            self.assertFalse(leaf["verdict_consumed"])

    def test_evidence_links_are_canonical_and_counted_once(self):
        proof = {
            "claim_id": "T7_AMR_VIRULENCE",
            "candidate_name": "T7",
            "claim_type": "amr_virulence",
            "claim": "T7 AMR virulence marker claim",
            "evidence_domain": "amr_virulence",
            "identity_precision": "exact_candidate",
            "identity_basis": "exact_candidate_accession",
            "source": "T7 genome paper",
            "source_title": "T7 genome paper",
            "pmid": "12345",
            "verdict": "supported",
            "claim_relevance": "direct",
            "snippet_or_finding": "T7 exact AMR finding",
        }
        route = compare_scores.build_external_score_validation_route(
            {"phage_id": "T7", "raw_marker_fields": {"amr": False, "virulence": False}},
            {"claim_id": "T7 score reliability", "target_confidence": 0.90, "queries_attempted": []},
            [proof],
        )["external_evidence_route"]
        links = route["leaf_routes"]["T7_AMR_VIRULENCE"]["evidence_claim_links"]
        self.assertEqual(len(links), 1)
        self.assertEqual(route["leaf_routes"]["T7_AMR_VIRULENCE"]["evidence_link_count"], 1)
        self.assertEqual(route["leaf_routes"]["T7_AMR_VIRULENCE"]["records_consumed"], 1)
        self.assertEqual(
            set(links[0]),
            set(compare_scores.score_evidence_claim_links("T7", "T7_AMR_VIRULENCE", [proof], "pending_replan")[0]),
        )
        self.assertEqual(links[0]["target_leaf_claim_id"], "T7_AMR_VIRULENCE")

    def test_receptor_crystallization_does_not_match_genome_quality(self):
        item = {
            "claim_type": "genome_quality",
            "evidence_domain": "genome_quality",
            "source_title": "Receptor crystallization structure of a phage protein",
            "snippet": "Receptor crystallization and crystal structure",
        }
        self.assertFalse(
            compare_scores.evidence_domain_matches_claim_type(
                "genome_quality", "genome_quality", compare_scores.evidence_text_blob(item)
            )
        )

    def test_unattempted_pairwise_status_is_not_evaluated(self):
        plan = compare_scores.pair_specific_evidence_plan({
            "pair": ["T7", "T3"],
            "external_separator_status": "not_found",
            "pairwise_search_attempted": False,
            "validated_relation": compare_scores.OPERATIONAL_SOFT_TIE,
            "confidence_in_exact_order": 0.25,
        })
        self.assertEqual(plan["separator_search_status"], "not_evaluated_in_dedicated_search")


if __name__ == "__main__":
    unittest.main()
