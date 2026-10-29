import sys
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import fetch_papers  # noqa: E402
import genome_database  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue120ScientificAggregationTests(unittest.TestCase):
    @staticmethod
    def leaf(leaf_id, verdict, evidence_id, strength=0.91):
        return {
            "confidence": strength,
            "external_validation_achieved": True,
            "evidence_claim_links": [{
                "evidence_link_id": f"{evidence_id}-link",
                "evidence_id": evidence_id,
                "canonical_evidence_id": evidence_id,
                "candidate_id": "T7",
                "claim_id": leaf_id,
                "source_type": "exact_candidate_literature",
                "evidence_link_verdict": verdict,
                "consumed": True,
                "evidence_effect_applied": True,
                "passage_ids": [f"{evidence_id}-passage"],
                "judgment_method": "deterministic",
                "judgment_event_id": f"{evidence_id}-judgment",
                "reason": "explicit exact-phage passage",
                "verdict_confidence": strength,
                "fulltext_checked": True,
            }],
            "logical_queries_executed": 2,
            "iteration_traces": [
                {"query_diff_reason": "exact identity"},
                {"query_diff_reason": "domain synonym"},
            ],
            "terminal_state": "externally_resolved",
            "leaf_audits_terminal": True,
            "more_fetching_can_help": False,
            "comprehensive_literature_search_completed": True,
        }

    def test_directions_are_disjoint_and_weakening_is_not_consistency(self):
        routes = {
            "T7_A": self.leaf("T7_A", "supports", "support-paper"),
            "T7_B": self.leaf("T7_B", "weakens", "weakening-paper", 0.93),
            "T7_C": {"evidence_claim_links": []},
        }
        verdict = compare_scores.score_vs_literature_verdict("T7", routes, 0.90)
        self.assertEqual(verdict["score_consistency_verdict"], "potentially_inconsistent_with_external_evidence")
        self.assertEqual(verdict["supporting_evidence_ids"], ["support-paper"])
        self.assertEqual(verdict["weakening_evidence_ids"], ["weakening-paper"])
        self.assertEqual(verdict["contradicting_evidence_ids"], [])
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.0)
        self.assertEqual(verdict["partial_external_assessment_confidence"], 0.93)
        self.assertFalse(verdict["external_validation_achieved"])

    def test_material_contradiction_controls_candidate_verdict(self):
        routes = {
            "T7_A": self.leaf("T7_A", "contradicts", "contradiction-paper", 0.94),
            "T7_B": {"evidence_claim_links": []},
        }
        verdict = compare_scores.score_vs_literature_verdict("T7", routes, 0.90)
        self.assertEqual(verdict["score_consistency_verdict"], "conflicts_with_external_evidence")
        self.assertEqual(verdict["contradicting_evidence_ids"], ["contradiction-paper"])
        self.assertFalse(verdict["external_validation_achieved"])
        self.assertFalse(verdict["score_invalidation_achieved"])

    def test_no_resolving_evidence_is_not_externally_verified(self):
        verdict = compare_scores.score_vs_literature_verdict(
            "T7", {"T7_A": {"evidence_claim_links": []}}, 0.90,
        )
        self.assertEqual(verdict["score_consistency_verdict"], "not_externally_verified")
        self.assertEqual(verdict["whole_score_validation_confidence"], 0.0)

    def test_confidence_fields_have_separate_non_probability_semantics(self):
        verdict = compare_scores.score_vs_literature_verdict(
            "T7", {"T7_A": self.leaf("T7_A", "supports", "support-paper", 0.80)}, 0.90,
        )
        self.assertEqual(verdict["evidence_link_strength"], {"support-paper-link": 0.8})
        self.assertEqual(verdict["leaf_direction_confidence"]["T7_A"]["supports"], 0.8)
        self.assertEqual(verdict["material_claim_coverage"]["fraction"], 1.0)
        self.assertIn("not an empirical probability", verdict["confidence_semantics"]["evidence_link_strength"])

    def test_verifier_rejects_direction_id_overlap(self):
        row = {
            "candidate_id": "T7",
            "reported_delfi_score": 1.0,
            "score_consistency_verdict": "potentially_inconsistent_with_external_evidence",
            "material_json_score_claims": [],
            "material_claims_addressed": ["T7_A"],
            "material_claims_total": 1,
            "supporting_evidence_ids": ["same-paper"],
            "weakening_evidence_ids": ["same-paper"],
            "contradicting_evidence_ids": [],
            "consumed_resolving_evidence_link_ids": ["link"],
            "fulltexts_obtained": 1,
            "judgments_consumed": 1,
            "llm_judgments_consumed": 0,
            "score_impact": "weakening",
            "external_validation_confidence": 0.9,
            "search_coverage_confidence": 0.0,
            "calculation_trace": [],
            "final_stop_reason": "target_confidence_reached",
            "validation_mode": "external_scientific_consistency",
            "candidate_identity_confidence": 0.9,
            "canonical_reference_accessions": [],
            "exact_delfi_input_identity_proven": False,
            "exact_delfi_input_hash": None,
        }
        report = {
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {"score_vs_literature_verdict": {
                    "score_consistency_verdict": row["score_consistency_verdict"],
                    "external_validation_confidence": 0.9,
                }},
            }],
            "candidate_score_consistency": [row],
            "client_publishable": False,
        }
        errors = []
        verify_audit_integrity.verify_candidate_score_consistency(report, errors)
        self.assertTrue(any("support and weakening evidence-ID collections overlap" in error for error in errors))

    def test_material_score_parent_is_never_demoted_to_optional_separator(self):
        tasks = compare_scores.build_product_evidence_acquisition_plan([{
            "claim_or_relation": "T7 score reliability",
            "claim_type": "score_reliability",
            "evidence_maturity": "research_needed",
            "ranking_critical": False,
            "original_ranking_used_this_criterion": False,
            "achieved_confidence": 0.0,
            "target_confidence": 0.90,
            "next_evidence_needed": [{
                "evidence_type": "external_lifestyle_evidence",
                "priority": "high",
                "would_change_decision": True,
            }],
        }])
        self.assertEqual(len(tasks), 1)
        self.assertTrue(tasks[0]["should_attempt_improvement"])
        self.assertFalse(tasks[0]["optional_separator"])
        self.assertIsNone(tasks[0]["hard_terminal_reason"])

    def test_pubmed_primary_pmcid_cannot_be_overwritten_by_reference(self):
        xml = b"""<PubmedArticleSet><PubmedArticle>
          <MedlineCitation><PMID>16193065</PMID><Article>
            <ArticleTitle>Exact phi29 paper</ArticleTitle><Journal><Title>Journal</Title></Journal>
          </Article></MedlineCitation>
          <PubmedData><ArticleIdList>
            <ArticleId IdType="pubmed">16193065</ArticleId>
            <ArticleId IdType="pmc">PMC1276709</ArticleId>
          </ArticleIdList><ReferenceList><Reference><ArticleIdList>
            <ArticleId IdType="pmc">PMC205905</ArticleId>
          </ArticleIdList></Reference></ReferenceList></PubmedData>
        </PubmedArticle></PubmedArticleSet>"""

        class Response:
            content = xml

        from unittest.mock import patch
        with patch.object(fetch_papers, "ncbi_get", return_value=Response()):
            records = fetch_papers.fetch_pubmed_records(["16193065"])
        self.assertEqual(records[0]["pmcid"], "PMC1276709")

    def test_structured_body_requires_its_declared_article_title(self):
        match, reason = fetch_papers.structured_fulltext_matches_record(
            "The requested title only appears much later in a cited reference. " * 100,
            {"title": "Molecular basis for virulent phage phi29"},
            declared_article_title="Spo0A controls sporulation-specific transcription",
        )
        self.assertFalse(match)
        self.assertIn("declared article-title mismatch", reason)

    def test_hyphenated_phage_variant_is_not_exact_candidate(self):
        screened = fetch_papers.pre_pdf_screen_record({
            "title": "Characterization of bacteriophage T7-Ah",
            "abstract": "T7-Ah has a lytic lifestyle and lacks resistance genes.",
            "evidence_scope": "sample_specific",
            "claim_roles": ["amr_or_virulence_context"],
            "triggered_by_claim_type": "amr_virulence_absence",
            "expected_confidence_gain": 0.05,
        }, "T7")
        self.assertFalse(screened["metadata_identity_pass"])
        self.assertEqual(screened["candidate_identity_tier"], "related_phage")
        self.assertEqual(screened["skip_reason"], "wrong_identity")

    def test_title_about_other_phage_is_not_ambiguous_exact_candidate(self):
        screened = fetch_papers.pre_pdf_screen_record({
            "title": "Analysis of early promoters of the Bacillus bacteriophage GA-1",
            "abstract": "The GA-1 promoters were compared with phage phi29.",
            "evidence_scope": "sample_specific",
            "claim_roles": ["genome_or_annotation_context"],
            "triggered_by_claim_type": "annotation_completeness",
            "expected_confidence_gain": 0.05,
        }, "Phi29")
        self.assertFalse(screened["metadata_identity_pass"])
        self.assertEqual(screened["candidate_identity_tier"], "related_phage")
        self.assertEqual(screened["skip_reason"], "wrong_identity")

    def test_title_named_t1_is_not_retained_for_t3_from_abstract_mention(self):
        screened = fetch_papers.pre_pdf_screen_record({
            "title": "Synthesis of messenger RNA after bacteriophage T1 infection",
            "abstract": "Methyl-deficient T1 DNA was made in cells infected with phage T3.",
            "evidence_scope": "sample_specific",
            "claim_roles": ["amr_or_virulence_context"],
            "triggered_by_claim_type": "amr_virulence_absence",
            "expected_confidence_gain": 0.05,
        }, "T3")
        self.assertFalse(screened["metadata_identity_pass"])
        self.assertTrue(screened["source_names_other_phage"])

    def test_designated_t7_isolate_is_not_canonical_t7_evidence(self):
        screened = fetch_papers.pre_pdf_screen_record({
            "title": "Phenotypic and genomic analyses of bacteriophages targeting ETEC",
            "abstract": "An enterobacteria phage T7, designated as IMM-002, targeted ETEC.",
            "evidence_scope": "sample_specific",
            "claim_roles": ["amr_or_virulence_context"],
            "triggered_by_claim_type": "amr_virulence_absence",
            "expected_confidence_gain": 0.05,
        }, "T7")
        self.assertFalse(screened["metadata_identity_pass"])
        self.assertTrue(screened["source_is_distinct_named_variant"])

    def test_exact_primary_abstract_direct_passage_has_point_nine_link_strength(self):
        strength = compare_scores.evidence_direction_confidence({
            "identity_confidence": 0.95,
            "identity_basis": "canonical_reference_accession",
            "evidence_scope": "canonical_reference_entity",
            "canonical_reference_accession": "NC_011048.1",
            "claim_relevance": "direct",
            "snippet_source_type": "abstract",
            "source_quality_tier": "primary_exact_paper_with_pmid_or_doi",
        }, judgment_method="deterministic", passage="Phage phi29 has no known lysogenic cycle.")
        self.assertEqual(strength, 0.90)

    def test_review_self_description_cannot_receive_primary_source_tier(self):
        tier = compare_scores.source_quality_tier_for_evidence_item({
            "source_title": "Recent trends in T7 phage application in therapy",
            "summary": "In this review, we discuss bacteriophage T7 applications.",
            "pmid": "35978521",
            "identity_basis": "canonical_reference_accession",
            "evidence_domain": "lysogeny_lifestyle",
        })
        self.assertEqual(tier, "secondary_review")

    def test_metadata_manual_review_phrase_does_not_downgrade_primary_paper(self):
        tier = compare_scores.source_quality_tier_for_evidence_item({
            "source_title": "SAMase of Bacteriophage T3 Inactivates Methionine S-Adenosyltransferase",
            "summary": "T3 shifts to a transient lysogenic infection under glucose starvation.",
            "evidence_text": "Evidence need: manual review of borderline hits. Abstract: Using cryo-EM, we demonstrate the mechanism.",
            "pmid": "34340545",
            "identity_basis": "canonical_reference_accession",
            "evidence_domain": "lysogeny_lifestyle",
        })
        self.assertEqual(tier, "primary_exact_paper_with_pmid_or_doi")

    def test_identical_query_text_keeps_independent_material_leaf_owners(self):
        plan = {
            "sample": "T7",
            "requests": [
                {"claim_id": "T7_GENOME_QUALITY", "leaf_claim_id": "T7_GENOME_QUALITY", "priority": "high", "suggested_queries": ["bacteriophage T7 genome"]},
                {"claim_id": "T7_ANNOTATION_CONFIDENCE", "leaf_claim_id": "T7_ANNOTATION_CONFIDENCE", "priority": "high", "suggested_queries": ["bacteriophage T7 genome"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            pairs = fetch_papers.load_query_plan(path, priorities={"high"})
        self.assertEqual({pair["leaf_claim_id"] for pair in pairs}, {
            "T7_GENOME_QUALITY", "T7_ANNOTATION_CONFIDENCE",
        })

    def test_score_parent_consumes_dynamic_material_leaves_only(self):
        parent = "T7 score reliability"
        for attempt in (
            {
                "candidate_id": "T7",
                "claim_id": "T7_GENOME_QUALITY",
                "leaf_claim_id": "T7_GENOME_QUALITY",
                "claim_type": "genome_quality",
                "evidence_domain": "genome_quality",
            },
            {
                "candidate_id": "T7",
                "claim_id": "T7_ANNOTATION_CONFIDENCE",
                "leaf_claim_id": "T7_ANNOTATION_CONFIDENCE",
                "claim_type": "annotation_completeness",
                "evidence_domain": "annotation",
            },
            {
                "candidate_id": "T7",
                "claim_id": "T7_FUTURE_SCHEMA_TRAIT",
                "leaf_claim_id": "T7_FUTURE_SCHEMA_TRAIT",
                "claim_type": "material_score_component",
                "score_materiality": "material",
                "evidence_domain": "score_provenance",
            },
        ):
            self.assertTrue(compare_scores.attempt_matches_claim(attempt, parent), attempt)

        self.assertFalse(compare_scores.attempt_matches_claim({
            "candidate_id": "T7",
            "claim_id": "T7_HOST_EVIDENCE",
            "leaf_claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "evidence_domain": "host_range",
        }, parent))
        self.assertFalse(compare_scores.attempt_matches_claim({
            "candidate_id": "T3",
            "claim_id": "T3_GENOME_QUALITY",
            "leaf_claim_id": "T3_GENOME_QUALITY",
            "claim_type": "genome_quality",
            "evidence_domain": "genome_quality",
        }, parent))

    def test_genbank_parser_exposes_external_genome_and_annotation_metrics(self):
        parsed = genome_database.parse_genbank_annotations("""LOCUS       NC_TEST             39937 bp    DNA     linear   PHG 01-JAN-2020
DEFINITION  Escherichia phage T7, complete genome.
FEATURES             Location/Qualifiers
     source          1..39937
     CDS             1..100
                     /product="capsid protein"
     CDS             101..200
                     /product="terminase"
ORIGIN
//
""")
        self.assertEqual(parsed["genome_length"], 39937)
        self.assertEqual(parsed["cds_count"], 2)
        self.assertTrue(parsed["complete_genome_declared"])

    def test_authoritative_metric_match_without_input_policy_is_diagnostic(self):
        rows = compare_scores.authoritative_annotation_evidence_rows(
            "T7",
            "T7_GENOME_QUALITY",
            [{"claim_type": "genome_quality", "action_result_trace": [{
                "source_type": "authoritative_genome_annotation_database",
                "accession": "NC_001604.1",
                "annotation_summary": {"genome_length": 39937, "complete_genome_declared": True},
            }]}],
            claim_spec_row={
                "semantic_domain": "genome_quality",
                "reported_value": {"reported_inputs": {"genome_length": 39937}},
            },
        )
        self.assertEqual(rows[0]["paper_json_route"], "diagnostic_reference_comparison")
        self.assertEqual(rows[0]["claim_relevance"], "context_only")
        self.assertEqual(rows[0]["source_quality_tier"], "primary_exact_database_accession")
        self.assertFalse(rows[0]["technical_comparison_applicable"])
        self.assertTrue(rows[0]["diagnostic_only"])
        self.assertIn("diagnostic canonical-reference comparison", rows[0]["evidence_text"])

    def test_lifestyle_query_targets_direct_primary_characterization(self):
        queries = evidence_audit.schema_claim_queries("T7", {
            "claim_type": "temperate_lifestyle_risk_absence",
            "semantic_domain": "lysogeny_lifestyle",
            "claim_direction": "absence",
            "synonyms": ["lysogeny", "temperate"],
        })
        self.assertIn('"lytic cycle"[Title/Abstract]', queries[0]["pubmed_query"])
        self.assertIn("virulent[Title/Abstract]", queries[1]["pubmed_query"])

    def test_semantic_duplicate_slot_is_suppressed_not_pending(self):
        slot_id = "T7_A::external_literature_route::iteration-2::position-2::duplicate"
        leaf = self.leaf("T7_A", "supports", "support-paper")
        phage = {
            "phage_id": "T7",
            "external_evidence_route": {"leaf_routes": {"T7_A": leaf}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "targeted_fetch_metadata").mkdir()
            (out / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {"query_slot_records": [{
                    "slot_id": slot_id,
                    "candidate_id": "T7",
                    "leaf_claim_id": "T7_A",
                    "state": "generated",
                }]},
            }), encoding="utf-8")
            (out / "targeted_fetch_metadata" / "T7_iter2.json").write_text(json.dumps({
                "query_deduplication": {"semantic_duplicate_rejections": [{
                    "slot_id": slot_id,
                    "reason": "semantic_duplicate_requires_material_strategy_difference",
                }]},
            }), encoding="utf-8")
            compare_scores.reconcile_route_query_scope_from_plan(
                [phage],
                {"current_run_id": "run-test", "current_generated_slot_ids": [slot_id]},
                outputs_dir=out,
            )

        leaf = phage["external_evidence_route"]["leaf_routes"]["T7_A"]
        self.assertEqual(leaf["suppressed_slot_ids"], [slot_id])
        verdict = compare_scores.score_vs_literature_verdict(
            "T7", {"T7_A": leaf}, 0.90,
        )
        phage["external_evidence_route"]["score_vs_literature_verdict"] = verdict
        gate = compare_scores.build_score_leaf_publication_gate([phage])
        self.assertFalse(any(
            blocker.get("reason") == "current_run_external_slots_pending"
            for blocker in gate["publication_blockers"]
        ))

    def test_candidate_and_claim_acceptance_matrix_is_schema_driven(self):
        scenarios = [
            ["Phi29"],
            ["Phi29", "T3", "T7"],
            [f"MixedCandidate{i}" for i in range(10)],
            ["PreviouslyUnseenPhage"],
        ]
        for candidates in scenarios:
            results = []
            for candidate_index, candidate in enumerate(candidates):
                leaf_count = 2 + (candidate_index % 4)
                routes = {}
                for leaf_index in range(leaf_count):
                    suffix = "FUTURE_SCHEMA_TRAIT" if leaf_index == leaf_count - 1 else f"CLAIM_{leaf_index}"
                    leaf_id = f"{candidate}_{suffix}"
                    direction = "weakens" if leaf_index == 1 else "supports"
                    evidence_id = f"{candidate}-evidence-{leaf_index}"
                    leaf = self.leaf(leaf_id, direction, evidence_id, 0.92)
                    leaf["evidence_claim_links"][0]["candidate_id"] = candidate
                    routes[leaf_id] = leaf
                verdict = compare_scores.score_vs_literature_verdict(candidate, routes, 0.90)
                results.append(verdict)
                self.assertEqual(verdict["material_claim_coverage"]["total"], leaf_count)
                self.assertTrue(any("FUTURE_SCHEMA_TRAIT" in claim for claim in verdict["material_score_claim_ids"]))
                self.assertEqual(verdict["score_consistency_verdict"], "potentially_inconsistent_with_external_evidence")
                self.assertFalse(verdict["classification_target_achieved"])
                self.assertFalse(verdict["partial_external_assessment"])
                self.assertTrue(verdict["external_assessment_complete"])
                self.assertTrue(verdict["scientific_validation_complete"])
                self.assertFalse(
                    verdict["positive_external_validation_achieved"]
                )
                self.assertGreater(
                    verdict["directional_assessment_confidence"], 0.0
                )
            self.assertEqual(len(results), len(candidates))


if __name__ == "__main__":
    unittest.main()
