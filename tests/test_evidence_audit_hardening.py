import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402


def chunk(source, text, scope="sample_specific"):
    return {
        "source": source,
        "source_path": f"/tmp/{source}",
        "source_type": "abstract_or_metadata_text",
        "evidence_scope": scope,
        "citation": source,
        "chunk_id": 0,
        "text": text,
    }


class EvidenceAuditHardeningTests(unittest.TestCase):
    def tearDown(self):
        evidence_audit.LLM_JUDGE_ENABLED = False
        evidence_audit.LLM_JUDGE_MODEL = "llama3.1:8b"

    def test_direct_amr_virulence_screening_supports_absence_claim(self):
        screening = chunk(
            "Genome_analysis_of_bacteriophage_T7_safety.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Genome analysis of bacteriophage T7 found no antibiotic resistance genes or virulence factors

Abstract:
Genome analysis of bacteriophage T7 found no antibiotic resistance genes, virulence factors, or toxin genes.
""",
        )
        claim = {
            "claim_id": "T7_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "sample": "T7",
            "claim": "T7 has no detected antimicrobial resistance genes or virulence factor genes.",
            "report_values": {"amr": False, "virulence": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [screening],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "supports")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "direct_support")
        self.assertEqual(ev["paper_json_route"], "supports_score_claim")

    def test_llm_hallucinated_pipeline_fact_is_downgraded(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": """{
                        "claim_support_quality": "direct_support",
                        "paper_json_route": "supports_score_claim",
                        "manual_review_required": false,
                        "confidence": "high",
                        "route_reason": "The paper provides CheckV completeness for the genome.",
                        "paper_fact_used": "CheckV completeness",
                        "score_json_fact_used": "completeness=100",
                        "quoted_trigger": "bacteriophage T7"
                    }"""
                }

        item = {
            "source": "T7_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "sample_specific",
            "text": "Title: Imaging the Infection Cycle of T7\nAbstract:\nBacteriophage T7 infection was imaged.",
            "evidence_quality": "direct_sample",
            "metadata_warnings": [],
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "route_reason": "Deterministic context only.",
        }

        with patch.object(evidence_audit.requests, "post", return_value=FakeResponse()):
            merged = evidence_audit.apply_optional_llm_judge(
                item,
                "T7",
                "genome_quality",
                {"completeness": 100.0, "contamination": 0.0},
                model="test-model",
                enabled=True,
            )

        self.assertTrue(merged["llm_judge_used"])
        self.assertIn("llm_attributed_pipeline_fact_to_paper", merged["metadata_warnings"])
        self.assertNotEqual(merged["claim_support_quality"], "direct_support")
        self.assertEqual(merged["paper_json_route"], "partially_supports_score_claim")

    def test_literature_confidence_cap_for_context_only_or_rejected_evidence(self):
        paper_refs = [
            {
                "source": "a",
                "citation": "a",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "direct_sample",
                "claim_type": "lifestyle_safety",
                "claim_support_quality": "technical_context",
                "paper_json_route": "does_not_address_score_claim",
            },
            {
                "source": "b",
                "citation": "b",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "weak_context",
                "claim_type": "amr_virulence",
                "claim_support_quality": "does_not_support_claim",
                "paper_json_route": "rejected_for_this_claim",
            },
            {
                "source": "c",
                "citation": "c",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "general_context",
                "claim_type": "therapeutic_interpretation",
                "claim_support_quality": "general_context",
                "paper_json_route": "supports_therapeutic_context_only",
            },
        ]
        score = evidence_audit.literature_score_from_quality(
            paper_refs,
            {"abstract_text_count": 3, "total_full_text_source_count": 0},
        )

        self.assertLessEqual(score, 0.45)

    def test_t7_t3_soft_tie_and_p22_hard_penalty(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "literature_consistency": "partially_supported",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
        }
        t7 = {**base, "phage_id": "T7", "genomic_safety_score": 1.0, "red_flag_count": 0}
        t3 = {**base, "phage_id": "T3", "genomic_safety_score": 1.0, "red_flag_count": 0}
        p22 = {
            **base,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_confidence_score": 0.85,
            "therapeutic_readiness_status": "contradicted_or_manual_review",
        }
        for phage in (t7, t3, p22):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        soft = compare_scores.compare_pair(t7, t3)
        self.assertEqual(soft["ranking_reliability"]["ranking_status"], "soft_tie")

        ranked = compare_scores.sort_phages([p22, t3, t7])
        self.assertNotEqual(ranked[0]["phage_id"], "P22")
        self.assertEqual(compare_scores.safety_tier(p22), 0)


if __name__ == "__main__":
    unittest.main()
