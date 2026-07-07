import sys
import tempfile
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


def classify_chunk_for_claim(claim, evidence_chunk):
    quality = evidence_audit.assess_evidence_quality(
        evidence_chunk,
        claim["sample"],
        claim_type=claim["claim_type"],
    )
    return evidence_audit.assess_claim_support_quality(
        {
            **evidence_chunk,
            "evidence_quality": quality["quality_tier"],
            "metadata_warnings": quality["metadata_warnings"],
        },
        claim["sample"],
        claim["claim_type"],
        report_values=claim.get("report_values", {}),
    )


class EvidenceAuditHardeningTests(unittest.TestCase):
    def tearDown(self):
        evidence_audit.LLM_JUDGE_ENABLED = False
        evidence_audit.LLM_JUDGE_MODEL = "llama3.1:8b"
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = True
        evidence_audit.LLM_JUDGE_REFRESH_CACHE = False
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit._LLM_JUDGE_SEEN_KEYS = set()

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
                "therapeutic_interpretation",
                {"completeness": 100.0, "contamination": 0.0},
                model="test-model",
                enabled=True,
            )

        self.assertTrue(merged["llm_judge_used"])
        self.assertIn("llm_attributed_pipeline_fact_to_paper", merged["metadata_warnings"])
        self.assertNotEqual(merged["claim_support_quality"], "direct_support")
        self.assertEqual(merged["paper_json_route"], "partially_supports_score_claim")

    def test_llm_judge_cache_reuses_exact_same_claim_chunk_model(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": """{
                        "claim_support_quality": "general_context",
                        "paper_json_route": "supports_therapeutic_context_only",
                        "manual_review_required": true,
                        "confidence": "medium",
                        "route_reason": "General context only.",
                        "paper_fact_used": "phage therapy context",
                        "score_json_fact_used": "host evidence missing",
                        "quoted_trigger": "phage therapy"
                    }"""
                }

        item = {
            "source": "therapy_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "shared_general",
            "text": "Title: Phage therapy review\nAbstract:\nGeneral phage therapy context.",
            "evidence_quality": "general_context",
            "metadata_warnings": [],
            "claim_support_quality": "general_context",
            "paper_json_route": "supports_therapeutic_context_only",
            "route_reason": "Deterministic context only.",
        }

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(tmp)),
                patch.object(evidence_audit.requests, "post", return_value=FakeResponse()) as post,
            ):
                first = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )
                second = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )

        self.assertTrue(first["llm_judge_used"])
        self.assertTrue(second["llm_judge_used"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_calls"], 1)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_cache_hits"], 1)

    def test_llm_judge_skips_clear_pipeline_marker_claims(self):
        item = {
            "text": "Title: T7 genome context\nAbstract:\nBacteriophage T7 genome context.",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
        }

        with patch.object(evidence_audit.requests, "post", side_effect=AssertionError("LLM should be skipped")):
            result = evidence_audit.apply_optional_llm_judge(
                item,
                "T7",
                "lifestyle_safety",
                {"integrase": False, "lysogeny": False},
                model="test-model",
                enabled=True,
            )

        self.assertFalse(result["llm_judge_used"])
        self.assertEqual(result["llm_judge_skipped_reason"], "claim_type_policy_skips_llm")
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_skipped_pipeline_claims"], 1)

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

    def test_t3_host_range_engineering_is_therapeutic_context_only(self):
        engineering = chunk(
            "Engineering_T3_and_T7_host_range.txt",
            """Evidence scope: sample_specific
Title: Engineering T3 and T7 host range to target protein receptors and guide bacterial evolution

Abstract:
Bacteriophage T3 and T7 host range was engineered to target protein receptors and guide bacterial evolution.
""",
        )
        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "The current evidence is sufficient to treat T3 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [engineering])

        self.assertEqual(result["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["paper_json_consistency"]["status"], "general_context")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["paper_json_route"], "supports_therapeutic_context_only")
        self.assertNotEqual(ev["paper_json_route"], "supports_score_claim")

    def test_t3_direct_therapeutic_evidence_can_partially_support(self):
        direct = chunk(
            "T3_time_kill_mouse_model.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage T3 therapy in an E. coli infection model

Abstract:
Phage T3 reduced E. coli CFU by 4 logs in a time-kill assay and improved survival in a mouse infection treatment model.
""",
        )
        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "The current evidence is sufficient to treat T3 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [direct])

        self.assertEqual(result["verdict"], "PARTIALLY_SUPPORTED")
        ev = result["supporting_evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "direct_support")
        self.assertEqual(ev["paper_json_route"], "supports_score_claim")

    def test_t3_packaging_transduction_is_technical_context_not_full_text_trigger(self):
        packaging = chunk(
            "Packaging_and_transduction_of_non_T3_DNA.txt",
            """Evidence scope: sample_specific
Title: Packaging and transduction of non-T3 DNA by bacteriophage T3

Abstract:
The study maps T3 DNA packaging sequences and a plasmid transduction assay.
""",
        )
        claim = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T3",
            "claim": "T3 has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [packaging],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "does_not_address")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "technical_context")
        self.assertEqual(ev["paper_json_route"], "does_not_address_score_claim")

    def test_t3_genome_quality_rejects_host_dna_primer_cassette_context(self):
        methods = chunk(
            "Host_dependent_modifications_of_bacteriophage_T3.txt",
            """Evidence scope: sample_specific
Title: Host-dependent modifications of bacteriophage T3 expressing changes in adsorption properties

Abstract:
Y. pestis chromosomal DNA was amplified with primers and a kanamycin cassette was inserted into the bacterial chromosome.
""",
        )
        claim = {
            "claim_id": "T3_GENOME_QUALITY",
            "claim_type": "genome_quality",
            "sample": "T3",
            "claim": "T3 has complete, low-contamination genome-quality metrics in score.json.",
            "report_values": {"completeness": 100.0, "contamination": 0.0, "n_contigs": 1},
        }

        support = classify_chunk_for_claim(claim, methods)

        self.assertNotEqual(support["claim_support_quality"], "direct_support")
        self.assertNotEqual(support["paper_json_route"], "partially_supports_score_claim")
        self.assertIn(support["claim_support_quality"], {"content_mismatch", "weak_context"})
        self.assertIn(support["paper_json_route"], {"does_not_address_score_claim", "rejected_for_this_claim"})

    def test_t3_samase_without_lifestyle_terms_does_not_alarm_absence_claim(self):
        samase = chunk(
            "SAMase_of_Bacteriophage_T3.txt",
            """Evidence scope: sample_specific
Title: SAMase of Bacteriophage T3 Inactivates Escherichia coli's Methionine S-Adenosyltransferase

Abstract:
Bacteriophage T3 SAMase inactivates Escherichia coli methionine S-adenosyltransferase during host restriction and transcription studies.
""",
        )
        claim = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T3",
            "claim": "T3 has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        support = classify_chunk_for_claim(claim, samase)

        self.assertEqual(support["paper_json_route"], "does_not_address_score_claim")
        self.assertNotEqual(support["paper_json_route"], "requires_full_text_for_score_claim")
        self.assertNotIn("weakens the score.json absence claim", support["route_reason"])
        self.assertIn(support["claim_support_quality"], {"technical_context", "related_context"})

    def test_true_lifestyle_risk_terms_trigger_full_text_review_for_absence_claim(self):
        risk = chunk(
            "Bacteriophage_X_lifestyle.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage X lifestyle markers

Abstract:
Bacteriophage X forms lysogens and encodes an integrase/repressor.
""",
        )
        claim = {
            "claim_id": "X_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "X",
            "claim": "Bacteriophage X has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [risk],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "requires_full_text")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["paper_json_route"], "requires_full_text_for_score_claim")
        self.assertIn(ev["claim_support_quality"], {"risk_context", "direct_support"})

    def test_metadata_warning_blocks_direct_score_support(self):
        item = {
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "route_reason": "Direct support before metadata check.",
            "metadata_warnings": ["title_body_topic_mismatch"],
            "claim_support_reasons": [],
            "downgrade_reasons": [],
        }

        downgraded = evidence_audit.apply_metadata_warning_downgrade(item, "therapeutic_interpretation")

        self.assertEqual(downgraded["metadata_warning_severity"], "high")
        self.assertNotEqual(downgraded["claim_support_quality"], "direct_support")
        self.assertNotEqual(downgraded["paper_json_route"], "supports_score_claim")

    def test_p22_therapeutic_contradiction_routes_as_manual_review_support(self):
        p22_risk = chunk(
            "P22_lysogeny_transduction.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage P22 lysogeny and transduction in Salmonella

Abstract:
Bacteriophage P22 forms prophage during lysogeny and mediates generalized transduction in Salmonella Typhimurium.
""",
        )
        claim = {
            "claim_id": "P22_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "P22",
            "claim": "The current evidence is sufficient to treat P22 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }
        warnings = [{"warning_type": "temperate_phage_risk", "severity": "high"}]

        result = evidence_audit.judge_claim_deterministically(claim, warnings, [p22_risk])

        self.assertEqual(result["verdict"], "CONTRADICTED")
        self.assertEqual(result["paper_json_consistency"]["status"], "supports_manual_review")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertIn(ev["paper_json_route"], {"supports_risk_penalty_not_priority", "supports_manual_review_decision"})
        profile = evidence_audit.calculate_validation_profile([result], warnings, [p22_risk])
        self.assertEqual(profile["therapeutic_readiness"]["score"], 0.0)

    def test_host_context_does_not_fill_missing_structured_host_score(self):
        host = chunk(
            "P22_Salmonella_transduction.txt",
            """Evidence scope: sample_specific
Title: Transduction by bacteriophage P22 in Salmonella Typhimurium

Abstract:
P22 infects Salmonella Typhimurium in transduction experiments.
""",
        )
        claim = {
            "claim_id": "P22_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": "P22",
            "claim": "Host-range evidence for P22 is missing or insufficient.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [host])

        self.assertEqual(result["verdict"], "DATA_GAP_CONFIRMED")
        self.assertEqual(result["paper_json_consistency"]["status"], "external_context_only")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertIn(ev["paper_json_route"], {"supports_external_context_not_score_field", "external_host_context_only"})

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

    def test_compare_scores_mixed_reliability_and_scoped_literature(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
            "claim_verdict_counts": {},
            "paper_json_route_counts": {},
            "metadata_warning_severity_counts": {},
        }
        t3 = {**base, "phage_id": "T3", "genomic_safety_score": 1.0, "red_flag_count": 0, "literature_consistency": "partially_supported_with_metadata_warnings"}
        t7 = {**base, "phage_id": "T7", "genomic_safety_score": 1.0, "red_flag_count": 0, "literature_consistency": "partially_supported"}
        p22 = {
            **base,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_consistency": "supported",
            "therapeutic_readiness_status": "contradicted_or_manual_review",
            "paper_json_route_counts": {"supports_risk_penalty_not_priority": 4},
        }
        for phage in (t3, t7, p22):
            phage["safety_tier"] = compare_scores.safety_tier(phage)
            phage["literature_support_scope"] = compare_scores.normalize_literature_consistency_for_ranking(phage)
            phage["hard_flag_types"] = compare_scores.hard_flag_types(phage)
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        ranked = compare_scores.sort_phages([p22, t3, t7])
        pairwise = compare_scores.compare_pairwise(ranked)
        reliability = compare_scores.overall_ranking_reliability(ranked, pairwise)
        validation = compare_scores.build_ranking_validation([t3, t7, p22], ranked)

        self.assertEqual(reliability["ranking_status"], "mixed")
        self.assertEqual(reliability["top_group_status"], "soft_tie")
        self.assertEqual(reliability["hard_penalty_separation_status"], "strongly_supported")
        self.assertEqual(validation["overall_verdict"], "ranking_partly_verified_with_soft_ties")
        self.assertEqual(compare_scores.normalize_literature_consistency_for_ranking(p22), "risk_penalty_supported")
        self.assertEqual(compare_scores.normalize_literature_consistency_for_ranking(t3), "partially_supported_with_metadata_warnings")

    def test_compare_scores_falsifies_p22_literature_rescue(self):
        clean = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "literature_confidence_score": 0.2,
        }
        p22 = {
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_confidence_score": 0.9,
        }

        validation = compare_scores.build_ranking_validation([p22, clean], [clean, p22])

        self.assertEqual(validation["order_status"], "contradicted")
        self.assertEqual(validation["hard_rule_status"], "failed")

    def test_compare_scores_uses_unresolved_therapeutic_requests_for_soft_tie(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
            "claim_verdict_counts": {},
            "paper_json_route_counts": {},
            "metadata_warning_severity_counts": {},
            "literature_consistency": "supported",
        }
        t3 = {
            **base,
            "phage_id": "T3",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "literature_confidence_score": 0.9,
            "literature_support_scope": "supported_for_score_claim",
            "unresolved_iterative_requests": [{
                "claim_id": "T3_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "priority": "high",
                "status": "open",
            }],
        }
        t7 = {
            **base,
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "literature_confidence_score": 0.2,
            "literature_support_scope": "partially_supported",
            "unresolved_iterative_requests": [],
        }
        for phage in (t3, t7):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(t3, t7)
        warnings = compare_scores.detect_interpretation_warnings([t3, t7])

        self.assertEqual(comparison["ranking_reliability"]["ranking_status"], "soft_tie")
        self.assertEqual(comparison["comparison_conclusion"], "soft_tie_unresolved_therapeutic_evidence")
        self.assertIn("unresolved_therapeutic_evidence_request", {w["warning_type"] for w in warnings})

    def test_compare_scores_soft_tie_display_ranks(self):
        base = {"red_flag_count": 0, "red_flags": [], "genomic_safety_score": 1.0}
        t3 = {**base, "phage_id": "T3"}
        t7 = {**base, "phage_id": "T7"}
        p22 = {"phage_id": "P22", "genomic_safety_score": 0.45, "red_flag_count": 1, "red_flags": [{"warning_type": "temperate_phage_risk"}]}

        rows = compare_scores.assign_display_ranks([t3, t7, p22])

        self.assertEqual(rows[0]["rank"], rows[1]["rank"])
        self.assertEqual(rows[0]["tie_group"], rows[1]["tie_group"])
        self.assertNotEqual(rows[1]["tie_group"], rows[2]["tie_group"])

    def test_compare_scores_exact_order_not_verified_when_soft_ties_exist(self):
        top = {"genomic_safety_score": 1.0, "red_flag_count": 0, "red_flags": []}
        hard = {"genomic_safety_score": 0.45, "red_flag_count": 1, "red_flags": [{"warning_type": "temperate_phage_risk"}]}
        ranked = [
            {**top, "phage_id": "T7"},
            {**top, "phage_id": "T3"},
            {**top, "phage_id": "Phi29"},
            {**hard, "phage_id": "P22"},
            {**hard, "phage_id": "lambda_phage"},
        ]

        validation = compare_scores.build_ranking_validation(ranked, ranked)

        self.assertEqual(validation["order_status"], "partly_verified_with_soft_ties")
        self.assertEqual(validation["exact_order_status"], "not_fully_validated_soft_ties")
        self.assertEqual(validation["group_order_status"], "verified")
        self.assertEqual(validation["overall_verdict"], "ranking_partly_verified_with_soft_ties")
        self.assertEqual(
            validation["validated_group_ranking"],
            "T7/T3/Phi29 soft tie > P22/lambda_phage soft tie",
        )

    def test_compare_scores_hard_flagged_soft_tie_not_ranked_by_therapeutic_gap(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.8,
            "therapeutic_readiness_status": "blocked_by_hard_safety_flags_or_manual_review",
            "uncertainty_warning_count": 0,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "genomic_safety_score": 0.45,
            "unresolved_iterative_requests": [{
                "claim_type": "therapeutic_interpretation",
                "priority": "high",
                "status": "open",
            }],
        }
        p22 = {**base, "phage_id": "P22"}
        lam = {**base, "phage_id": "lambda_phage"}
        for phage in (p22, lam):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(p22, lam)

        self.assertEqual(comparison["validated_relation"], "soft_tie")
        self.assertEqual(comparison["comparison_conclusion"], "hard_flagged_soft_tie_manual_review")
        self.assertIn("both blocked by hard safety", comparison["explanation"])

    def test_compare_scores_therapeutic_status_respects_host_missing_and_hard_flags(self):
        promising = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "host_evidence_score": None,
            "therapeutic_readiness_status": "partially_supported",
            "unresolved_iterative_requests": [],
        }
        hard_flagged = {
            **promising,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "therapeutic_readiness_status": "insufficient_evidence",
        }

        promising_status, _ = compare_scores.therapeutic_status_for_ranking(promising)
        hard_status, _ = compare_scores.therapeutic_status_for_ranking(hard_flagged)

        self.assertEqual(promising_status, "partially_supported_but_host_metadata_missing")
        self.assertEqual(hard_status, "blocked_by_hard_safety_flags_or_manual_review")


if __name__ == "__main__":
    unittest.main()
