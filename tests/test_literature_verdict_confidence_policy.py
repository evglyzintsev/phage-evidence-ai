import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class LiteratureVerdictConfidencePolicyTests(unittest.TestCase):
    def test_direct_exact_support_gets_customer_grade_literature_confidence(self):
        phage = {
            "phage_id": "T7",
            "literature_evidence_items": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_type": "host_evidence",
                "verdict": "directly_supported",
                "paper_json_route": "supports_score_claim",
                "claim_support_quality": "direct_support",
                "evidence_scope": "sample_specific",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
                "source_quality": 0.9,
                "precision_score": 0.9,
                "accession": "NC_001604",
                "pmid": "1",
                "snippet": "T7 exact host range evidence.",
            }],
        }

        validation = compare_scores.external_validation_for_phage(phage)

        self.assertEqual(validation["status"], "externally_supported")
        self.assertGreaterEqual(validation["confidence_in_literature_verdict"], 0.90)

    def test_claim_level_separates_literature_and_reported_claim_confidence(self):
        phage = {
            "phage_id": "T7",
            "delfi_database_traceability": {
                "status": "weakly_traceable",
                "confidence": 0.7,
                "missing_provenance": ["database_names"],
            },
            "literature_evidence_items": [{
                "claim_id": "T7_TEMPERATE_LIFESTYLE_RISK",
                "claim_type": "temperate_lifestyle_risk",
                "verdict": "directly_supported",
                "paper_json_route": "supports_score_claim",
                "claim_support_quality": "direct_support",
                "evidence_scope": "sample_specific",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
                "source_quality": 0.9,
                "precision_score": 0.9,
                "accession": "NC_001604",
                "pmid": "1",
                "snippet": "T7 exact temperate lifestyle evidence.",
            }],
            "reported_score_claims": [{
                "claim_id": "T7_TEMPERATE_LIFESTYLE_RISK",
                "claim_type": "temperate_lifestyle_risk",
                "reported_value": "temperate lifestyle risk is present",
            }],
        }

        row = compare_scores.claim_level_score_validation_for_phage(phage)[0]

        self.assertEqual(row["external_verdict"], "externally_supported")
        self.assertGreaterEqual(row["confidence_in_literature_verdict"], 0.90)
        self.assertLess(row["confidence_in_reported_claim"], row["confidence_in_literature_verdict"])

    def test_partial_support_stays_partial_in_artifact_verdict(self):
        proof = compare_scores.proof_row_from_evidence_item("T7", {
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_checked": "T7 host evidence",
            "claim_type": "host_evidence",
            "verdict": "partially_supported",
            "paper_json_route": "partially_supports_score_claim",
            "evidence_scope": "sample_specific",
            "identity_precision": "exact_candidate",
            "claim_relevance": "partial",
            "source_quality": 0.8,
            "precision_score": 0.48,
        })

        self.assertEqual(proof["verdict"], "weakly_supported")
        self.assertLess(proof["confidence_in_literature_verdict"], 0.70)

    def test_strict_verifier_rejects_supported_below_customer_grade_confidence(self):
        def mutate(artifacts):
            artifacts["evidence_links"][0]["confidence_in_literature_verdict"] = 0.89
            artifacts["evidence_links"][0]["customer_grade_claim"] = True

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("confidence_in_literature_verdict" in error for error in errors))

    def test_strict_verifier_rejects_supported_domain_mismatch(self):
        def mutate(artifacts):
            artifacts["evidence_links"][0]["evidence_domain"] = "genome_quality"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("does not match claim domain" in error for error in errors))

    def test_strict_verifier_rejects_supported_context_or_family_evidence(self):
        def mutate(artifacts):
            link = artifacts["evidence_links"][0]
            link["sample_specific"] = False
            link["identity_tier"] = "family_background"
            link["claim_relevance"] = "context_only"
            link["reason_code"] = "supports_context_only"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("cannot use context-only" in error for error in errors))
        self.assertTrue(any("requires direct claim relevance" in error for error in errors))

    def test_markdown_supported_cannot_overclaim_json_partial(self):
        def mutate_report(report):
            proof = {
                "claim_id": "T7_HOST_EVIDENCE",
                "claim": "T7 host evidence",
                "verdict": "partially_supported",
            }
            report["literature_database_proof_rows"] = [proof]

        def mutate_markdown(markdown):
            return markdown + (
                "\n| Claim | Verdict | Source |\n"
                "|---|---|---|\n"
                "| T7 host evidence | supported | example |\n"
            )

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                markdown_mutator=mutate_markdown,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("Markdown says supported" in error for error in errors))

    def test_phi29_prna_nanoparticle_paper_is_not_therapeutic_support(self):
        item = compare_scores.build_literature_evidence_item({
            "claim_id": "Phi29_THERAPEUTIC_READINESS",
            "claim": "Phi29 is a therapeutically validated antibacterial phage candidate.",
            "claim_type": "therapeutic_interpretation",
        }, {
            "verdict": "directly_supported",
            "paper_json_route": "supports_score_claim",
            "claim_support_quality": "direct_support",
            "evidence_scope": "sample_specific",
            "source_title": "Bottom-up assembly of RNA nanoparticles containing phi29 motor pRNA to silence asthma STAT5b",
            "snippet": "phi29 motor pRNA RNA nanoparticles silence STAT5b in asthma.",
        }, sample="Phi29")
        proof = compare_scores.proof_row_from_evidence_item("Phi29", item)

        self.assertEqual(proof["verdict"], "not_validated")
        self.assertEqual(compare_scores.identity_tier_from_proof(proof), "tool_component_only")
        self.assertEqual(proof["evidence_domain"], "tool_component")
        self.assertEqual(proof["confidence_effect"], 0.0)
        self.assertTrue(proof["evidence_rejection_reasons"])

    def test_weakening_rationale_is_not_partially_supported(self):
        item = compare_scores.build_literature_evidence_item({
            "claim_id": "T3_AMR_VIRULENCE_ABSENCE",
            "claim": "T3 lacks AMR or virulence markers.",
            "claim_type": "amr_virulence_absence",
        }, {
            "paper_json_route": "weakens_score_claim",
            "claim_support_quality": "direct_support",
            "evidence_scope": "sample_specific",
            "source_title": "T3 marker review",
            "snippet": (
                "The complete T3 genome contains an antimicrobial resistance "
                "determinant, contrary to the reported marker absence."
            ),
        }, sample="T3")
        proof = compare_scores.proof_row_from_evidence_item("T3", item)

        self.assertEqual(proof["verdict"], "weakened")
        self.assertEqual(proof["confidence_delta"], 0.0)
        self.assertEqual(proof["effect_direction"], "weakens")
        self.assertEqual(proof["status_effect"], "none")
        self.assertFalse(proof["manual_review_triggered"])
        self.assertTrue(proof["automated_adjudication_required"])

    def test_t3_style_unconsumed_manual_review_source_is_not_counted(self):
        item = compare_scores.build_literature_evidence_item({
            "claim_id": "T3_AMR_VIRULENCE_ABSENCE",
            "claim": "T3 lacks AMR or virulence markers.",
            "claim_type": "amr_virulence_absence",
        }, {
            "paper_json_route": "weakens_score_claim",
            "claim_support_quality": "direct_support",
            "evidence_scope": "sample_specific",
            "source_title": "T3 SAMase marker review",
            "pmid": "123",
            "snippet": (
                "The complete T3 genome contains an antimicrobial resistance "
                "determinant, contrary to the reported marker absence."
            ),
        }, sample="T3")
        proof = compare_scores.proof_row_from_evidence_item("T3", item)

        summary = compare_scores.candidate_literature_summary([{"phage_id": "T3"}], [proof])[0]

        self.assertEqual(summary["direct_exact_candidate_supporting_sources"], 0)
        self.assertEqual(summary["direct_exact_candidate_weakening_sources"], 0)
        self.assertEqual(summary["direct_exact_candidate_manual_review_sources"], 0)
        self.assertEqual(summary["literature_proof_quality"], "insufficient")
        self.assertEqual(summary["source_of_truth"], "canonical_EvidenceClaimLinks")

    def test_unresolved_name_only_candidate_is_demoted_to_manual_review(self):
        item = compare_scores.build_literature_evidence_item({
            "claim_id": "P22_HOST_EVIDENCE",
            "claim": "P22 host evidence.",
            "claim_type": "host_evidence",
        }, {
            "paper_json_route": "supports_score_claim",
            "claim_support_quality": "direct_support",
            "evidence_scope": "sample_specific",
            "source_title": "P22 host range paper",
            "pmid": "456",
            "snippet": "P22 infects the host in direct host-range experiments.",
        }, sample="P22")
        proof = compare_scores.proof_row_from_evidence_item("P22", item)

        self.assertEqual(proof["identity_basis"], "exact_candidate_name_only")
        self.assertNotEqual(proof["verdict"], "supported")
        self.assertFalse(proof["manual_review_triggered"])
        self.assertTrue(proof["automated_adjudication_required"])
        self.assertEqual(proof["proof_strength"], "moderate")
        self.assertEqual(proof["final_route"], "reject")

    def test_strict_verifier_rejects_title_metadata_only_strong_proof(self):
        def mutate_report(report):
            proof = report["literature_database_proof_rows"][0]
            proof["snippet_source_type"] = "title"
            proof["proof_strength"] = "strong"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("strong proof cannot be title/metadata-only" in error for error in errors))

    def test_strict_verifier_catches_coverage_matrix_count_mismatch(self):
        def mutate_report(report):
            report["literature_evidence_coverage_matrix"][0]["direct_exact_candidate_supporting_sources"] = 99

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("coverage matrix direct_exact_candidate_supporting_sources contradicts proof rows" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
