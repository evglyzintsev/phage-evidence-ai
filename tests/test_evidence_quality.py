import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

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


class EvidenceQualityTests(unittest.TestCase):
    def setUp(self):
        # Fake judge responses must never land in the real project cache.
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        patcher = patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(cache.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        evidence_audit.LLM_JUDGE_ENABLED = False
        evidence_audit.LLM_JUDGE_MODEL = "llama3.1:8b"
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = True
        evidence_audit.LLM_JUDGE_REFRESH_CACHE = False
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit._LLM_JUDGE_SEEN_KEYS = set()

    def test_missing_evidence_request_generation_for_therapeutic_gap(self):
        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "missing_evidence": ["phenotypic killing assays"],
            "supporting_evidence": [],
            "paper_evidence_used": [],
        }

        payload = evidence_audit.generate_missing_evidence_requests("T3", Path("reports/T3_score.json"), [claim])

        self.assertEqual(len(payload["requests"]), 1)
        request = payload["requests"][0]
        self.assertEqual(request["priority"], "high")
        self.assertIn("time_kill", request["needed_evidence_types"])
        self.assertIn('"bacteriophage T3" time-kill', request["suggested_queries"])

    def test_no_missing_evidence_request_for_clean_direct_support(self):
        claim = {
            "claim_id": "P22_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "verdict": "PARTIALLY_SUPPORTED",
            "missing_evidence": ["manual confirmation"],
            "supporting_evidence": [{
                "claim_support_quality": "direct_support",
                "paper_json_route": "supports_score_claim",
                "metadata_warnings": [],
            }],
            "paper_evidence_used": [],
        }

        payload = evidence_audit.generate_missing_evidence_requests("P22", Path("reports/P22_score.json"), [claim])

        self.assertEqual(payload["requests"], [])

    def test_short_description_does_not_turn_high_score_into_literature_support(self):
        score_json = {
            "raw_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
        }
        score_audit = {
            "score_audit": {
                "reported_genomic_safety_score": 1.0,
                "arithmetic_status": "consistent",
                "score_interpretation": "High genomic score is a reported pipeline value, not literature validation.",
            }
        }

        description = evidence_audit.generate_short_description(
            sample="T7",
            score_json=score_json,
            validation_profile={},
            classification={"genomic_safety_label": "high_genomic_safety", "validated_priority_class": "promising"},
            warnings=[],
            refs=[],
            score_audit=score_audit,
        )

        self.assertIn("0 strict direct exact support source", description)
        self.assertNotIn("paper/abstract", description.lower())
        self.assertNotIn("clean direct", description.lower())

    def test_short_description_does_not_use_context_paper_count_as_support(self):
        refs = [
            {
                "source": "paper",
                "citation": "T7 Phage as an Emerging Nanobiomaterial",
                "claim_type": "host_evidence",
                "claim_support_quality": "technical_context",
                "paper_json_route": "supports_external_context_not_score_field",
            },
            {
                "source": "paper",
                "citation": "T7 phage display library detects classifiers",
                "claim_type": "therapeutic_interpretation",
                "claim_support_quality": "direct_support",
                "paper_json_route": "supports_score_claim",
            },
        ]

        signature = evidence_audit.build_candidate_evidence_signature("T7", refs, {"score_audit": {}})

        self.assertEqual(signature["direct_exact_support_count"], 0)
        self.assertGreaterEqual(signature["rejected_wrong_domain_count"], 1)
        self.assertFalse(signature["paper_count_used_for_support"])

    def test_p22_query_pollution_is_rejected(self):
        polluted = chunk(
            "004_The_African_swine_fever_virus_p22_inhibits_JAK_STAT.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: The African swine fever virus p22 inhibits the JAK-STAT signaling pathway
Query label: P22 fielded: P22 integrase
Query: TITLE:"P22 integrase" OR ABSTRACT:"P22 integrase"

Abstract:
African swine fever virus p22 is a viral protein. This record is not about a bacteriophage.
""",
        )

        quality = evidence_audit.assess_evidence_quality(
            polluted,
            sample="P22",
            claim_type="lifestyle_safety",
        )
        self.assertEqual(quality["quality_tier"], "not_relevant")

        matches = evidence_audit.find_keyword_matches(
            [polluted],
            include_any=["integrase"],
            include_all=[evidence_audit.sample_terms_for_matching("P22")],
            sample="P22",
            claim_type="lifestyle_safety",
            limit=10,
        )
        filtered = evidence_audit.filter_sample_scoped_matches(matches, "P22")
        self.assertEqual(filtered, [])

    def test_genuine_p22_lifestyle_evidence_is_direct(self):
        genuine = chunk(
            "049_Replication_and_lysogeny_with_phage_P22_in_Salmonella_typhimurium.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Replication and lysogeny with phage P22 in Salmonella typhimurium
Query label: P22 fielded: P22 lysogeny
Query: TITLE:"P22 lysogeny" OR ABSTRACT:"P22 lysogeny"

Abstract:
Bacteriophage P22 forms lysogens in Salmonella typhimurium and has prophage/repressor biology.
""",
        )

        quality = evidence_audit.assess_evidence_quality(
            genuine,
            sample="P22",
            claim_type="lifestyle_safety",
        )
        self.assertEqual(quality["quality_tier"], "direct_sample")

        matches = evidence_audit.find_keyword_matches(
            [genuine],
            include_any=["lysogeny", "prophage", "repressor"],
            include_all=[evidence_audit.sample_terms_for_matching("P22")],
            sample="P22",
            claim_type="lifestyle_safety",
            limit=10,
        )
        filtered = evidence_audit.filter_sample_scoped_matches(matches, "P22")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["evidence_quality"], "direct_sample")

    def test_p22_transduction_is_not_amr_absence_support(self):
        transduction = chunk(
            "055_Generalized_transduction_by_phage_P22_in_Salmonella.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Generalized transduction by phage P22 in Salmonella typhimurium
Query label: P22 fielded: resistance genes
Query: TITLE:"P22 resistance genes" OR ABSTRACT:"P22 resistance genes"

Abstract:
Bacteriophage P22 packages transducing DNA and mediates generalized transduction in Salmonella,
including transfer of antibiotic resistance genes between bacterial strains.
""",
        )
        claim = {
            "claim_id": "P22_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "sample": "P22",
            "claim": "P22 has no detected antimicrobial resistance genes or virulence factor genes.",
            "report_values": {"amr": False, "virulence": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [transduction],
        )

        self.assertEqual(result["verdict"], "NEEDS_MANUAL_REVIEW")
        self.assertEqual(result["paper_json_consistency"]["status"], "does_not_address")
        self.assertTrue(result["paper_json_consistency"]["evidence"])
        self.assertEqual(
            result["paper_json_consistency"]["evidence"][0]["claim_support_quality"],
            "risk_context",
        )
        self.assertEqual(
            result["paper_json_consistency"]["evidence"][0]["paper_json_route"],
            "supports_context_only",
        )
        self.assertTrue(any("transduction/gene-transfer" in c.lower() for c in result["cautions"]))

    def test_p22_lysogeny_supports_risk_penalty_not_therapy(self):
        lysogeny = chunk(
            "049_Replication_and_lysogeny_with_phage_P22_in_Salmonella_typhimurium.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Replication and lysogeny with phage P22 in Salmonella typhimurium
Query label: P22 fielded: P22 lysogeny
Query: TITLE:"P22 lysogeny" OR ABSTRACT:"P22 lysogeny"

Abstract:
Bacteriophage P22 establishes lysogeny in Salmonella typhimurium through prophage and repressor biology.
""",
        )
        warnings = [{"warning_type": "temperate_phage_risk"}]
        claim = {
            "claim_id": "P22_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "P22",
            "claim": "P22 is therapeutically validated.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, warnings, [lysogeny])

        self.assertEqual(result["verdict"], "CONTRADICTED")
        self.assertEqual(result["paper_json_consistency"]["status"], "supports_manual_review")
        self.assertEqual(
            result["paper_json_consistency"]["evidence"][0]["claim_support_quality"],
            "risk_context",
        )
        self.assertEqual(
            result["paper_json_consistency"]["evidence"][0]["paper_json_route"],
            "supports_risk_penalty_not_priority",
        )

    def test_t3_thyroid_false_positive_is_non_target_for_therapy(self):
        thyroid = chunk(
            "020_GPER1_contributes_to_T3-induced_osteogenesis_by_mediating_glycolysis.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: GPER1 contributes to T3-induced osteogenesis by mediating glycolysis in osteoblast precursors
Query label: T3 fielded: T3 therapeutic
Query: TITLE:"T3 therapeutic" OR ABSTRACT:"T3 therapeutic"

Abstract:
Triiodothyronine thyroid hormone T3 induces osteogenesis and glycolysis in osteoblast precursors.
This study is unrelated to bacteriophage T3.
""",
        )
        quality = evidence_audit.assess_evidence_quality(
            thyroid,
            sample="T3",
            claim_type="therapeutic_interpretation",
        )
        self.assertEqual(quality["quality_tier"], "not_relevant")
        self.assertIn("non_phage_T3_context", quality["metadata_warnings"])

        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "T3 is therapeutically validated.",
            "report_values": {"host_evidence_score": None},
        }
        result = evidence_audit.judge_claim_deterministically(claim, [], [thyroid])
        self.assertEqual(result["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertNotEqual(result["paper_json_consistency"]["status"], "partially_supports")

    def test_t3_restriction_protection_is_not_therapeutic_support(self):
        restriction = chunk(
            "012_Active_protection_by_bacteriophages_T3_and_T7_against_E_coli_restriction.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Active protection by bacteriophages T3 and T7 against E. coli B- and K-specific restriction of their DNA
Query label: T3 fielded: T3 genome
Query: TITLE:"T3 genome" OR ABSTRACT:"T3 genome"

Abstract:
Bacteriophages T3 and T7 encode functions that protect their DNA from host restriction systems
in vivo during infection of laboratory E. coli strains. This is molecular phage biology about
restriction-modification and DNA protection.
""",
        )

        matches = evidence_audit.detect_therapeutic_evidence([restriction], sample="T3")
        self.assertTrue(matches)
        self.assertNotEqual(matches[0]["claim_support_quality"], "direct_support")

        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "T3 is therapeutically validated.",
            "report_values": {"host_evidence_score": None},
        }
        result = evidence_audit.judge_claim_deterministically(claim, [], [restriction])
        self.assertEqual(result["verdict"], "INSUFFICIENT_EVIDENCE")

    def test_title_body_mismatch_is_downgraded(self):
        mismatched = chunk(
            "011_High_murine_blood_persistence_of_phage_T3.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: High murine blood persistence of phage T3 and suggested strategy for phage therapy
Query label: T3 fielded: phage T3 therapy
Query: TITLE:"phage T3 therapy" OR ABSTRACT:"phage T3 therapy"

Abstract:
The Challenge of Efflux-Mediated Antibiotic Resistance in Gram-Negative Bacteria.
Citation Li X-Z, Plesiat P, Nikaido H. Journal of Antimicrobial Chemotherapy.
References DOI: 10.1128/CMR.00117-14 PubMed et al. This reference-list text does not
discuss the target phage or murine blood persistence.
""",
        )

        quality = evidence_audit.assess_evidence_quality(
            mismatched,
            sample="T3",
            claim_type="therapeutic_interpretation",
        )
        self.assertIn("reference_list_or_citation_contamination", quality["metadata_warnings"])
        self.assertNotEqual(quality["quality_tier"], "direct_sample")

        support = evidence_audit.assess_claim_support_quality(
            {
                "text": mismatched["text"],
                "source": mismatched["source"],
                "evidence_quality": quality["quality_tier"],
                "metadata_warnings": quality["metadata_warnings"],
            },
            sample="T3",
            claim_type="therapeutic_interpretation",
        )
        self.assertEqual(support["claim_support_quality"], "content_mismatch")

    def test_t7_lysogeny_broth_is_not_lifestyle_support(self):
        lb_methods = chunk(
            "025_Imaging_the_Infection_Cycle_of_T7_at_the_Single_Virion_Level.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Imaging the Infection Cycle of T7 at the Single Virion Level
Query label: T7 fielded: T7 lysogeny
Query: TITLE:"T7 lysogeny" OR ABSTRACT:"T7 lysogeny"

Abstract:
Bacteriophage T7 particles were prepared in Lysogeny broth (LB) medium with poly-L-lysine
coated coverslips, Sigma-Aldrich reagents, Sytox Orange, and microscope settings.
""",
        )
        claim = {
            "claim_id": "T7_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T7",
            "claim": "T7 lacks detected integrase, lysogeny, recombinase, and transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [lb_methods],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "does_not_address")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertIn(ev["claim_support_quality"], {"does_not_support_claim", "weak_context"})
        self.assertEqual(ev["paper_json_route"], "rejected_for_this_claim")
        self.assertIn("Lysogeny broth", ev["route_reason"])

    def test_t7_packaging_transduction_assay_is_technical_context(self):
        packaging = chunk(
            "051_Bacteriophage_T7_DNA_packaging_II_plasmid_transduction_assay.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Bacteriophage T7 DNA packaging. II. Analysis of DNA sequences required for packaging using a plasmid transduction assay
Query label: T7 fielded: T7 transduction
Query: TITLE:"T7 transduction" OR ABSTRACT:"T7 transduction"

Abstract:
Bacteriophage T7 DNA packaging sequences were analyzed using a plasmid transduction assay
and packaging non-phage DNA in an engineering context.
""",
        )
        claim = {
            "claim_id": "T7_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T7",
            "claim": "T7 lacks detected integrase, lysogeny, recombinase, and transposase markers.",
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

    def test_t7_etec_background_is_not_amr_absence_support(self):
        etec = chunk(
            "042_Recent_trends_in_T7_phage_application.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Recent trends in T7 phage application in diagnosis and treatment of various diseases
Query label: T7 fielded: antimicrobial resistance
Query: TITLE:"T7 antimicrobial resistance" OR ABSTRACT:"T7 antimicrobial resistance"

Abstract:
ETEC and EPEC cause gut infections and pathogen virulence is an important clinical problem.
Antimicrobial resistance is discussed as background for bacterial disease.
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
            [etec],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "does_not_address")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "does_not_support_claim")
        self.assertEqual(ev["paper_json_route"], "does_not_address_score_claim")

    def test_host_paper_context_does_not_fill_missing_score_json_host_value(self):
        host = chunk(
            "036_Engineering_T3_and_T7_host_range.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Engineering T3 and T7 host range to target protein receptors and guide bacterial evolution
Query label: T7 fielded: host range
Query: TITLE:"T7 host range" OR ABSTRACT:"T7 host range"

Abstract:
Bacteriophage T7 host range and receptor specificity were engineered and clinical isolates tested
for susceptibility by plaque assay results.
""",
        )
        claim = {
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": "T7",
            "claim": "Host-range evidence for T7 is missing or insufficient.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [host],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "external_context_only")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "related_context")
        self.assertEqual(ev["paper_json_route"], "supports_external_context_not_score_field")

    def test_paper_json_route_counts_are_aggregated(self):
        evidence = [
            {
                "source": "a",
                "paper_json_route": "supports_context_only",
                "claim_support_quality": "technical_context",
            },
            {
                "source": "b",
                "paper_json_route": "does_not_address_score_claim",
                "claim_support_quality": "does_not_support_claim",
            },
        ]
        result = evidence_audit.add_paper_json_consistency(
            {"manual_review_required": False},
            "does_not_address",
            "No direct validation.",
            evidence,
        )

        routes = result["paper_json_consistency"]["routes"]
        self.assertEqual(routes["supports_context_only"], 1)
        self.assertEqual(routes["does_not_address_score_claim"], 1)
        self.assertIn("supports_context_only=1", result["paper_json_consistency"]["route_summary"])

    def test_llm_disabled_keeps_deterministic_route(self):
        lb_methods = chunk(
            "025_Imaging_the_Infection_Cycle_of_T7.txt",
            """Evidence scope: sample_specific
Title: Imaging the Infection Cycle of T7
Abstract:
Bacteriophage T7 was prepared in Lysogeny broth (LB) medium with poly-L-lysine and reagents.
""",
        )
        matches = evidence_audit.find_keyword_matches(
            [lb_methods],
            include_any=["lysogeny"],
            include_all=[evidence_audit.sample_terms_for_matching("T7")],
            sample="T7",
            claim_type="lifestyle_safety",
            limit=10,
        )
        annotated = evidence_audit.annotate_claim_support(
            matches,
            "T7",
            "lifestyle_safety",
            {"integrase": False, "lysogeny": False},
            use_llm_judge=False,
        )

        self.assertEqual(annotated[0]["paper_json_route"], "rejected_for_this_claim")
        self.assertFalse(annotated[0]["llm_judge_used"])
        self.assertEqual(annotated[0]["deterministic_paper_json_route"], "rejected_for_this_claim")

    def test_llm_invalid_json_falls_back_to_deterministic(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"response": "not json"}

        lb_methods = chunk(
            "025_Imaging_the_Infection_Cycle_of_T7.txt",
            """Evidence scope: sample_specific
Title: Imaging the Infection Cycle of T7
Abstract:
Bacteriophage T7 was prepared in Lysogeny broth (LB) medium with poly-L-lysine and reagents.
""",
        )
        matches = evidence_audit.find_keyword_matches(
            [lb_methods],
            include_any=["lysogeny"],
            include_all=[evidence_audit.sample_terms_for_matching("T7")],
            sample="T7",
            claim_type="lifestyle_safety",
            limit=10,
        )

        with patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()):
            annotated = evidence_audit.annotate_claim_support(
                matches,
                "T7",
                "lifestyle_safety",
                {"integrase": False, "lysogeny": False},
                use_llm_judge=True,
                llm_model="test-model",
            )

        self.assertEqual(annotated[0]["paper_json_route"], "rejected_for_this_claim")
        self.assertFalse(annotated[0]["llm_judge_used"])
        self.assertEqual(annotated[0]["llm_judge_skipped_reason"], "deterministic_clear_rejection")

    def test_llm_non_material_downgrade_is_recorded_but_not_consumed(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": """{
                        "claim_support_quality": "does_not_support_claim",
                        "paper_json_route": "does_not_address_score_claim",
                        "manual_review_required": true,
                        "confidence": "high",
                        "route_reason": "LLM judged this as methods context only.",
                        "quoted_trigger": "LB medium"
                    }"""
                }

        p22 = chunk(
            "049_Replication_and_lysogeny_with_phage_P22.txt",
            """Evidence scope: sample_specific
Title: Replication and lysogeny with phage P22 in Salmonella typhimurium
Abstract:
Bacteriophage P22 establishes lysogeny in Salmonella typhimurium through prophage biology.
""",
        )
        matches = evidence_audit.find_keyword_matches(
            [p22],
            include_any=["lysogeny"],
            include_all=[evidence_audit.sample_terms_for_matching("P22")],
            sample="P22",
            claim_type="lifestyle_safety",
            limit=10,
        )

        with patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()):
            annotated = evidence_audit.annotate_claim_support(
                matches,
                "P22",
                "lifestyle_safety",
                {"integrase": True, "lysogeny": True},
                use_llm_judge=True,
                llm_model="test-model",
            )

        self.assertEqual(annotated[0]["deterministic_paper_json_route"], "supports_risk_penalty")
        self.assertTrue(annotated[0]["llm_judge_used"])
        self.assertEqual(annotated[0]["paper_json_route"], "supports_risk_penalty")
        self.assertEqual(annotated[0]["claim_support_quality"], "direct_support")
        self.assertEqual(annotated[0]["llm_paper_json_route"], "does_not_address_score_claim")
        self.assertFalse(annotated[0]["llm_verdict_consumed"])
        self.assertEqual(annotated[0]["llm_consumption_status"], "unconsumed_non_material_verdict")

    def test_llm_cannot_upgrade_metadata_contaminated_evidence_to_direct(self):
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
                        "route_reason": "LLM attempted an unsafe upgrade.",
                        "quoted_trigger": "query"
                    }"""
                }

        polluted = chunk(
            "004_The_African_swine_fever_virus_p22_inhibits_JAK_STAT.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: The African swine fever virus p22 inhibits the JAK-STAT signaling pathway
Query label: P22 fielded: P22 integrase
Query: TITLE:"P22 integrase" OR ABSTRACT:"P22 integrase"

Abstract:
African swine fever virus p22 is a viral protein. This record is not about a bacteriophage.
""",
        )
        quality = evidence_audit.assess_evidence_quality(
            polluted,
            sample="P22",
            claim_type="lifestyle_safety",
        )
        item = {
            "source": polluted["source"],
            "source_type": polluted["source_type"],
            "text": polluted["text"],
            "evidence_quality": quality["quality_tier"],
            "metadata_warnings": quality["metadata_warnings"],
            "paper_json_route": "rejected_for_this_claim",
            "claim_support_quality": "non_target",
            "route_reason": "deterministic rejection",
        }

        with patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()):
            merged = evidence_audit.apply_optional_llm_judge(
                item,
                "P22",
                "lifestyle_safety",
                {"integrase": True},
                model="test-model",
                enabled=True,
            )

        self.assertFalse(merged["llm_judge_used"])
        self.assertEqual(merged["llm_judge_skipped_reason"], "deterministic_clear_rejection")
        self.assertEqual(merged["paper_json_route"], "rejected_for_this_claim")
        self.assertEqual(merged["claim_support_quality"], "non_target")


if __name__ == "__main__":
    unittest.main()
