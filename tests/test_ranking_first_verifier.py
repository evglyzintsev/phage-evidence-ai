import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class RankingFirstVerifierTests(unittest.TestCase):
    def test_pairwise_confidence_must_be_reconstructable(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(
                Path(tmp),
                artifact_mutator=lambda artifacts: artifacts["pairwise_relation_audit"].update({
                    "relations": [{
                        "claim_id": "T7_vs_T3_relation",
                        "pair": ["T7", "T3"],
                        "relation_status": "weakly_supported_order",
                        "confidence": 0.75,
                        "confidence_trace_ref": "T7_vs_T3_ranking_relation_confidence",
                        "score_basis": {
                            "hard_safety_comparison": "T7 higher tier",
                            "genomic_safety_comparison": "1.0 vs 0.45",
                        },
                        "evidence_basis": {"direct_separator_found": True},
                    }]
                }),
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("pairwise ranking confidence is not reconstructable" in error for error in errors))

    def test_same_tier_same_score_requires_soft_tie_or_direct_separator(self):
        def mutate(artifacts):
            artifacts["confidence_trace"]["confidence_values"].append({
                "claim_id": "T7_vs_Phi29_ranking_relation_confidence",
                "inputs_used": {"evidence_contributions": [{"confidence_delta": 0.75}]},
                "caps_applied": {"max_confidence": 1.0},
                "before_value": 0.0,
                "after_value": 0.75,
            })
            artifacts["pairwise_relation_audit"]["relations"] = [{
                "claim_id": "T7_vs_Phi29_relation",
                "pair": ["T7", "Phi29"],
                "relation_status": "weakly_supported_order",
                "confidence": 0.75,
                "confidence_trace_ref": "T7_vs_Phi29_ranking_relation_confidence",
                "score_basis": {
                    "hard_safety_comparison": "equal",
                    "genomic_safety_comparison": "equal",
                },
                "evidence_basis": {"direct_separator_found": False},
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("same-tier/same-score candidates ordered without direct separator" in error for error in errors))

    def test_non_ranking_critical_claim_cannot_trigger_fetch(self):
        def mutate(artifacts):
            artifacts["ranking_evidence_plan"]["tasks"] = [{
                "claim_id": "T7_general_biology",
                "ranking_critical": False,
                "should_fetch": True,
                "fetch_policy": "ranking_critical_only",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("non-ranking-critical claim triggers broad evidence fetching" in error for error in errors))

    def test_markdown_cannot_overstate_exact_order(self):
        def mutate_report(report):
            report["ranking_validation"] = {"exact_reported_ranking_validated": False}

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                markdown_mutator=lambda markdown: markdown + "\nExact row order validated.\n",
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("Markdown reports a stronger exact ranking" in error for error in errors))

    def test_near_zero_runtime_with_live_queries_fails(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"]["total_runtime_seconds"] = 0.09
            report["evidence_improvement_run_summary"]["evidence_improvement_runtime_seconds"] = 0.0
            report["evidence_improvement_run_summary"]["queries_attempted"] = 1
            report["evidence_improvement_run_summary"]["cache_hits"] = 0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("near-zero total_runtime_seconds" in error for error in errors))

    def test_pairwise_separator_found_cannot_be_absence_not_found(self):
        def mutate_report(report):
            report["pairwise_ranking_matrix"] = [{
                "pair": ["Phi29", "T3"],
                "direct_separator_found": True,
                "external_separator_status": "not_found",
                "reasoning_mode": "absence_of_separator",
                "validated_relation": "soft_tie",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("direct_separator_found true" in error for error in errors))
        self.assertTrue(any("absence_of_separator" in error for error in errors))

    def test_phi29_prna_tool_evidence_cannot_support_ranking_critical_claim(self):
        def mutate(artifacts):
            link = artifacts["evidence_links"][0]
            link.update({
                "claim_id": "Phi29_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "candidate": "Phi29",
                "identity_tier": "tool_component_only",
                "claim_relevance": "direct",
                "evidence_domain": "therapeutic_efficacy",
                "verdict": "supports",
                "exact_evidence_text": "Bottom-up assembly of RNA nanoparticles containing phi29 motor pRNA to silence asthma STAT5b.",
            })

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), artifact_mutator=mutate)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("phi29 pRNA/nanoparticle" in error for error in errors))

    def test_user_summary_cannot_overstate_literature_strength(self):
        def mutate_report(report):
            report["user_test_summary"]["candidate_literature_summary"] = [{
                "candidate": "T7",
                "external_validation_status": "partially_supported",
                "literature_verdict_confidence": 0.72,
                "visible_label": "Strong literature support",
                "reason": "partial context",
                "direct_exact_candidate_sources_used": 1,
                "context_only_sources": 0,
                "rejected_or_wrong_domain_sources": 0,
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts_dir = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts_dir)

        self.assertTrue(any("strong literature support below" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
