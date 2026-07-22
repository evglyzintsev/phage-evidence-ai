import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import claim_spec
import compare_scores


class Issue131ScientificRootFixTests(unittest.TestCase):
    def setUp(self):
        self.payload = {
            "sample": "Unseen-Phage",
            "phage_quality_score": {"value": 0.81},
            "genomic_safety_score": {"value": 0.91},
            "genome_quality_score": {"value": 0.84},
            "annotation_confidence_score": {"value": 0.79},
            "raw_fields": {
                "amr": False,
                "virulence": False,
                "integrase": False,
                "lysogeny": False,
                "genome_length": 10000,
                "cds_count": 10,
            },
        }

    @staticmethod
    def leaf(contract, suffix):
        return next(
            row for row in contract["material_claim_specs"]
            if row["claim_id"].endswith(suffix)
        )

    @staticmethod
    def annotation_query(*, cds_count, exact_input=False):
        return [{
            "claim_type": "annotation_completeness",
            "exact_delfi_input_identity_proven": exact_input,
            "action_result_trace": [{
                "source_type": "authoritative_genome_annotation_database",
                "accession": "NC_TEST_1",
                "exact_delfi_input_identity_proven": exact_input,
                "annotation_summary": {"cds_count": cds_count},
            }],
        }]

    def test_score_parent_map_reconstructs_declared_components(self):
        contract = claim_spec.extract_material_claim_specs(self.payload)
        parents = contract["score_parent_map"]
        self.assertEqual(
            set(parents),
            {
                "Unseen-Phage_GENOMIC_SAFETY_SCORE",
                "Unseen-Phage_GENOME_QUALITY_SCORE",
                "Unseen-Phage_ANNOTATION_CONFIDENCE_SCORE",
                "Unseen-Phage_PHAGE_QUALITY_SCORE",
            },
        )
        self.assertEqual(
            parents["Unseen-Phage_GENOME_QUALITY_SCORE"]["required_leaf_claim_ids"],
            ["Unseen-Phage_GENOME_QUALITY"],
        )
        self.assertEqual(
            parents["Unseen-Phage_ANNOTATION_CONFIDENCE_SCORE"]["required_leaf_claim_ids"],
            ["Unseen-Phage_ANNOTATION_CONFIDENCE"],
        )
        self.assertEqual(
            parents["Unseen-Phage_PHAGE_QUALITY_SCORE"]["child_score_parent_ids"],
            [
                "Unseen-Phage_ANNOTATION_CONFIDENCE_SCORE",
                "Unseen-Phage_GENOME_QUALITY_SCORE",
                "Unseen-Phage_GENOMIC_SAFETY_SCORE",
            ],
        )
        self.assertTrue(contract["claim_set_reconciles"])
        self.assertTrue(all(
            leaf["completion_blocking"]
            for leaf in compare_scores.reported_score_claims_from_phage(self.payload)
            if leaf.get("aggregation_role") == "independent_material_claim"
        ))

    def test_hard_safety_parent_excludes_technical_quality_children(self):
        contract = claim_spec.extract_material_claim_specs(self.payload)
        hard_safety = contract["hard_safety_parent_claim_spec"]["required_leaf_claim_ids"]
        self.assertEqual(
            hard_safety,
            [
                "Unseen-Phage_AMR_VIRULENCE",
                "Unseen-Phage_GENOMIC_LYSOGENY_MARKERS",
                "Unseen-Phage_LIFECYCLE_BEHAVIOUR",
            ],
        )
        self.assertFalse(any("GENOME_QUALITY" in leaf or "ANNOTATION" in leaf for leaf in hard_safety))

    def test_canonical_reference_technical_differences_are_diagnostic(self):
        contract = claim_spec.extract_material_claim_specs(self.payload)
        spec = self.leaf(contract, "ANNOTATION_CONFIDENCE")
        rows = compare_scores.authoritative_annotation_evidence_rows(
            "Unseen-Phage",
            spec["claim_id"],
            self.annotation_query(cds_count=12, exact_input=False),
            claim_spec_row=spec,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verdict"], "context_only")
        self.assertEqual(rows[0]["effect_direction"], "neutral")
        self.assertEqual(rows[0]["paper_json_route"], "diagnostic_reference_comparison")
        self.assertTrue(rows[0]["diagnostic_only"])
        self.assertFalse(rows[0]["technical_comparison_applicable"])
        self.assertEqual(
            compare_scores.score_evidence_claim_links(
                "Unseen-Phage", spec["claim_id"], rows, "pending_replan", claim_spec_row=spec,
            ),
            [],
        )

    def test_explicit_material_identity_tolerance_policy_enables_score_effect(self):
        payload = {
            **self.payload,
            "field_metadata": {
                "cds_count": {
                    "score_materiality": "material",
                    "score_parent": "annotation_confidence",
                    "comparison_policy": "absolute_difference",
                    "identity_scope_required": "exact_delfi_input",
                    "comparison_tolerance": 0,
                },
            },
        }
        contract = claim_spec.extract_material_claim_specs(payload)
        spec = self.leaf(contract, "ANNOTATION_CONFIDENCE")
        rows = compare_scores.authoritative_annotation_evidence_rows(
            "Unseen-Phage",
            spec["claim_id"],
            self.annotation_query(cds_count=12, exact_input=True),
            claim_spec_row=spec,
        )
        self.assertEqual(rows[0]["verdict"], "weakened")
        self.assertTrue(rows[0]["technical_comparison_applicable"])
        links = compare_scores.score_evidence_claim_links(
            "Unseen-Phage", spec["claim_id"], rows, "pending_replan", claim_spec_row=spec,
        )
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["evidence_link_verdict"], "weakens")
        self.assertTrue(links[0]["consumed"])

    def test_lifecycle_literature_cannot_validate_genomic_marker_screen(self):
        contract = claim_spec.extract_material_claim_specs(self.payload)
        marker = self.leaf(contract, "GENOMIC_LYSOGENY_MARKERS")
        lifecycle = self.leaf(contract, "LIFECYCLE_BEHAVIOUR")
        evidence = {
            "evidence_id": "exact-lifecycle-paper",
            "candidate_id": "Unseen-Phage",
            "candidate_name": "Unseen-Phage",
            "claim_type": "temperate_lifestyle_risk_absence",
            "evidence_domain": "lysogeny_lifestyle",
            "evidence_source_type": "exact_natural_lifecycle_literature",
            "identity_match": "exact_candidate",
            "identity_precision": "exact_candidate",
            "source": "peer-reviewed full text",
            "source_title": "Natural lifecycle of Unseen-Phage",
            "pmid": "13100001",
            "claim_relevance": "direct",
            "snippet_or_finding": "Experiments characterize Unseen-Phage as strictly lytic.",
            "snippet_source_type": "full_text",
            "source_quality_tier": "primary_exact_paper_with_pmid_or_doi",
            "paper_json_route": "supports_score_claim",
            "strict_evidence_validated": True,
        }
        marker_evidence = {**evidence, "leaf_claim_id": marker["claim_id"], "claim_id": marker["claim_id"]}
        lifecycle_evidence = {
            **evidence,
            "leaf_claim_id": lifecycle["claim_id"],
            "claim_id": lifecycle["claim_id"],
        }
        self.assertEqual(
            compare_scores.score_evidence_claim_links(
                "Unseen-Phage", marker["claim_id"], [marker_evidence], "pending_replan", claim_spec_row=marker,
            ),
            [],
        )
        lifecycle_links = compare_scores.score_evidence_claim_links(
            "Unseen-Phage", lifecycle["claim_id"], [lifecycle_evidence], "pending_replan", claim_spec_row=lifecycle,
        )
        self.assertEqual(len(lifecycle_links), 1)
        self.assertEqual(lifecycle_links[0]["evidence_link_verdict"], "supports")

    def test_transduction_is_opt_in_material_and_unknown_roles_fail_closed(self):
        default = claim_spec.extract_material_claim_specs({
            "sample": "Future-A", "raw_fields": {"transduction": False},
        })
        declared = claim_spec.extract_material_claim_specs({
            "sample": "Future-B",
            "raw_fields": {"transduction": False},
            "material_fields": ["transduction"],
        })
        unknown_material = claim_spec.extract_material_claim_specs({
            "sample": "Future-C",
            "raw_fields": {"novel_risk": True},
            "material_fields": ["novel_risk"],
        })
        unknown_nonmaterial = claim_spec.extract_material_claim_specs({
            "sample": "Future-D",
            "raw_fields": {"lab_batch": "Z9"},
            "nonmaterial_fields": ["lab_batch"],
        })
        self.assertEqual(default["material_claim_specs"], [])
        self.assertEqual(
            [row["claim_id"] for row in declared["material_claim_specs"]],
            ["Future-B_TRANSDUCTION_SAFETY"],
        )
        self.assertTrue(unknown_material["completion_blocked"])
        self.assertTrue(unknown_material["claim_set_reconciles"])
        self.assertFalse(unknown_nonmaterial["completion_blocked"])
        self.assertIn("lab_batch", unknown_nonmaterial["ignored_nonmaterial_fields"])

    def test_future_declared_component_uses_declared_parent_without_candidate_logic(self):
        payload = {
            "sample": "Future-E",
            "raw_fields": {"capsid_stability": 0.73},
            "material_fields": ["capsid_stability"],
            "field_metadata": {
                "capsid_stability": {
                    "score_materiality": "material",
                    "score_parent": "phage_quality",
                    "identity_scope_required": "canonical_reference_entity",
                },
            },
        }
        contract = claim_spec.extract_material_claim_specs(payload)
        leaf = contract["material_claim_specs"][0]
        self.assertEqual(leaf["parent_claim_id"], "Future-E_PHAGE_QUALITY_SCORE")
        self.assertEqual(leaf["score_component_key"], "capsid_stability")
        self.assertFalse(contract["completion_blocked"])
        self.assertTrue(contract["claim_set_reconciles"])


if __name__ == "__main__":
    unittest.main()
