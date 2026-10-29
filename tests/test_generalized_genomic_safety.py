import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import claim_spec  # noqa: E402
import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import genome_database  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import screening_capabilities  # noqa: E402
import scientific_run_context  # noqa: E402


FIXTURE_ROOT = ROOT / "tests" / "fixtures" / "generalized_genomic_safety"


def score_payload(sample, raw_fields, **identity):
    return {
        "sample": sample,
        "raw_fields": raw_fields,
        "genomic_safety_score": {"value": 1.0, "reasons": []},
        **identity,
    }


class GeneralizedGenomicSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.semantic_cases = json.loads(
            (FIXTURE_ROOT / "semantic_cases.json").read_text(encoding="utf-8")
        )["cases"]

    def test_run_context_candidates_come_only_from_score_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root / "reports"
            traces = root / "run" / "traces"
            reports.mkdir()
            traces.mkdir(parents=True)
            payloads = [
                score_payload("Phi29", {"amr": False}),
                score_payload("T3", {"integrase": False}),
                score_payload("T7", {"lysogeny": False}),
                score_payload(
                    "UnseenPhage",
                    {"amr": False, "integrase": False},
                    reported_accession="NC_UNSEEN.1",
                    aliases=["Unseen phage isolate U"],
                ),
            ]
            score_files = []
            for payload in payloads:
                path = reports / f"{payload['sample']}_score.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                score_files.append(path)
            # A paper mention is deliberately outside the candidate registry.
            (root / "paper.txt").write_text(
                "Context mentions PaperOnlyPhage.",
                encoding="utf-8",
            )

            context = scientific_run_context.build_scientific_run_context(
                run_id="run-generalized",
                reports_dir=reports,
                output_root=root,
                run_directory=root / "run",
                cache_root=root / "cache",
                traces_dir=traces,
                score_files=score_files,
                bounded_candidate_workers=2,
            ).to_dict()

        self.assertEqual(
            context["candidate_ids"],
            ["Phi29", "T3", "T7", "UnseenPhage"],
        )
        self.assertNotIn("PaperOnlyPhage", context["candidate_ids"])
        self.assertEqual(context["candidate_count"], 4)
        unseen = scientific_run_context.registry_entry(context, "UnseenPhage")
        self.assertEqual(
            unseen["canonical_reference_accession"],
            "NC_UNSEEN.1",
        )
        self.assertFalse(unseen["exact_delfi_input_identity_proven"])

    def test_ambiguous_candidate_identity_is_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            score_file = Path(tmp) / "Ambiguous_score.json"
            score_file.write_text(
                json.dumps(score_payload(
                    "Ambiguous",
                    {"amr": False},
                    accessions=["NC_A.1", "NC_B.1"],
                )),
                encoding="utf-8",
            )
            entry = scientific_run_context.candidate_registry_entry(score_file)

        self.assertEqual(entry["status"], "ambiguous_identity")
        self.assertTrue(entry["ambiguity_retained"])
        self.assertIsNone(entry["canonical_reference_accession"])

    def test_score_parent_child_sets_are_schema_derived_per_candidate(self):
        amr_only = claim_spec.extract_material_claim_specs(
            score_payload("AMROnly", {"amr": False})
        )
        marker_only = claim_spec.extract_material_claim_specs(
            score_payload("MarkerOnly", {"integrase": False})
        )
        self.assertEqual(
            amr_only["score_parent_claim_specs"][0]["required_leaf_claim_ids"],
            ["AMROnly_AMR_VIRULENCE"],
        )
        self.assertEqual(
            marker_only["score_parent_claim_specs"][0]["required_leaf_claim_ids"],
            ["MarkerOnly_GENOMIC_LYSOGENY_MARKERS"],
        )
        self.assertEqual(
            claim_spec.score_parent_required_leaf_ids(
                score_payload("AMROnly", {"amr": False}),
                "genomic_safety",
            ),
            self.semantic_cases["different_score_parent_child_sets"]["amr_only"],
        )

    def test_semantic_fixture_inventory_is_complete(self):
        self.assertEqual(
            set(self.semantic_cases),
            {
                "supported_candidate",
                "weakening_lifecycle_evidence",
                "detected_amr_virulence_marker",
                "detected_genomic_lysogeny_marker",
                "missing_screening_capability",
                "backend_failure",
                "ambiguous_candidate_identity",
                "unseen_candidate",
                "blocked_and_resolved_candidates",
                "different_score_parent_child_sets",
                "unknown_material_schema_component",
            },
        )

    def test_supported_and_transient_lifecycle_passages_are_claim_scoped(self):
        supported = self.semantic_cases["supported_candidate"]
        supported_result = evidence_audit.classify_lifecycle_applicability(
            supported["passage"],
            supported["candidate_id"],
            supported["claim_id"],
        )
        self.assertEqual(
            supported_result["lifecycle_phenomenon"],
            supported["expected_lifecycle_phenomenon"],
        )
        self.assertEqual(
            supported_result["score_effect_scope"],
            "observed_lifecycle_behavior_claim",
        )

        transient = self.semantic_cases["weakening_lifecycle_evidence"]
        transient_result = evidence_audit.classify_lifecycle_applicability(
            transient["passage"],
            transient["candidate_id"],
            transient["claim_id"],
        )
        self.assertEqual(
            transient_result["lifecycle_phenomenon"],
            transient["expected_lifecycle_phenomenon"],
        )
        self.assertFalse(transient_result["stable_lysogeny_supported"])
        self.assertFalse(transient_result["genomic_marker_implication"])
        lifecycle_route = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": transient["claim_id"],
                "evidence_quality": "direct_sample",
                "text": transient["passage"],
            },
            "T3",
            "lifestyle_safety",
            report_values={"integrase": False, "lysogeny": False},
        )
        self.assertEqual(lifecycle_route["paper_json_route"], "weakens_score_claim")
        marker_route = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": "T3_GENOMIC_LYSOGENY_MARKERS",
                "evidence_quality": "direct_sample",
                "text": transient["passage"],
            },
            "T3",
            "lifestyle_safety",
            report_values={"integrase": False, "lysogeny": False},
        )
        self.assertEqual(
            marker_route["paper_json_route"],
            "does_not_address_score_claim",
        )

    def test_explicit_wild_type_lifecycle_survives_engineering_paper_context(self):
        result = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "evidence_quality": "direct_sample",
                "text": (
                    "This genetic engineering study uses cloning vectors. "
                    "In this study, we split the genomes of virulent PhiX174 "
                    "and T7 phages into smaller fragments."
                ),
            },
            "T7",
            "lifestyle_safety",
            report_values={"integrase": False, "lysogeny": False},
        )
        self.assertEqual(
            result["paper_json_route"],
            "partially_supports_score_claim",
        )
        self.assertEqual(result["claim_support_quality"], "partial_support")
        self.assertEqual(
            result["evidence_assertion_scope"],
            "virulent_lifecycle_behavior_only",
        )
        self.assertIn("does not establish absence", result["route_reason"])
        self.assertEqual(
            result["candidate_system"],
            "natural_wild_type",
        )

    def test_collapsed_fulltext_header_keeps_scalar_pmcid(self):
        collapsed = (
            "Evidence scope: sample_specific Full text source: NCBI "
            "Database: PubMed Title: T7 lifecycle report "
            "DOI: 10.1000/t7 PMID: 12345 PMCID: PMC999 "
            "ABSTRACT The wild-type T7 phage is virulent."
        )
        metadata = evidence_audit.parse_evidence_header(collapsed)
        self.assertEqual(metadata["doi"], "10.1000/t7")
        self.assertEqual(metadata["pmid"], "12345")
        self.assertEqual(metadata["pmcid"], "PMC999")
        self.assertEqual(
            evidence_audit.evidence_body_text(collapsed),
            "The wild-type T7 phage is virulent.",
        )

    def test_virulent_paper_title_and_named_wild_type_subject_are_applicable(self):
        text = (
            "Evidence scope: sample_specific Database: PubMed "
            "Title: Programming virulent bacteriophages by engineering. "
            "PMID: 40407328 PMCID: PMC12153263 "
            "ABSTRACT We deleted loci in the genome of the wild-type T7 "
            "Escherichia coli phage to construct a chassis phage."
        )
        result = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "evidence_quality": "direct_sample",
                "text": text,
            },
            "T7",
            "lifestyle_safety",
            report_values={"lysogeny": False},
        )
        self.assertEqual(
            result["paper_json_route"],
            "partially_supports_score_claim",
        )
        self.assertEqual(result["claim_support_quality"], "partial_support")
        self.assertEqual(
            result["evidence_assertion_scope"],
            "virulent_lifecycle_behavior_only",
        )
        self.assertIn("does not establish absence", result["route_reason"])
        self.assertEqual(
            result["score_effect_scope"],
            "observed_lifecycle_behavior_claim",
        )
        passage = evidence_audit.claim_addressing_passage(
            (
                "We developed a method for engineering virulent phages. "
                "We deleted loci in the genome of the wild-type T7 "
                "Escherichia coli phage to construct a chassis."
            ),
            "lifestyle_safety",
            "T7",
        )
        self.assertIn("virulent phages", passage)
        self.assertIn("wild-type T7", passage)

    def test_flattened_fulltext_without_abstract_starts_after_identifiers(self):
        text = (
            "Evidence scope: sample_specific Full text source: NCBI "
            "Database: PubMed Title: Phi29 lifecycle DOI: 10.1000/phi29 "
            "PMID: 101 PMCID: PMC101 "
            "Phage phi29 is a virulent phage with no known lysogenic cycle."
        )
        self.assertEqual(
            evidence_audit.evidence_body_text(text),
            "Phage phi29 is a virulent phage with no known lysogenic cycle.",
        )
        self.assertIn(
            "virulent phage",
            evidence_audit.claim_addressing_passage(
                text.replace("phi29", "φ29"),
                "lifestyle_safety",
                "Phi29",
            ),
        )

    def test_lifecycle_proof_classifier_does_not_conflate_virulent_phage(self):
        item = {
            "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "claim_type": "lifestyle_safety",
            "candidate_system": "natural_wild_type",
            "applicability_judgment_status": "resolved",
            "score_effect_scope": "observed_lifecycle_behavior_claim",
            "judgment_passage": (
                "We developed a method for virulent phages. "
                "The wild-type T7 phage was the candidate."
            ),
            "snippet": (
                "We developed a method for virulent phages. "
                "The wild-type T7 phage was the candidate."
            ),
            "paper_json_route": "supports_score_claim",
            "claim_support_quality": "direct_support",
        }
        self.assertEqual(
            compare_scores.evidence_identity_precision(item, "T7"),
            "exact_candidate",
        )
        self.assertEqual(
            compare_scores.evidence_domain_for_item(item),
            "lysogeny_lifestyle",
        )

    def test_canonical_paper_id_ignores_null_like_optional_identifier(self):
        base = {
            "source_title": "A lifecycle paper",
            "doi": "10.1000/example",
            "pmid": "12345",
        }
        with_null = {**base, "pmcid": None}
        with_string_none = {**base, "pmcid": "None"}
        with_real_pmcid = {**base, "pmcid": "PMC999"}
        expected = compare_scores.canonical_evidence_id_for_row(with_null)
        self.assertEqual(
            compare_scores.canonical_evidence_id_for_row(with_string_none),
            expected,
        )
        self.assertEqual(
            compare_scores.canonical_evidence_id_for_row(with_real_pmcid),
            expected,
        )

    def test_finalization_scrubs_truncated_transient_subprocess_path(self):
        staging = Path(
            "/project/outputs/runs/run-current/temporary"
        )
        reusable = Path(
            "/project/outputs/runs/run-current/evidence/execution_workspace"
        )
        stderr = (
            "utputs/runs/run-current/temporary/targeted_metadata/input.fasta "
            "was processed"
        )
        rebased = run_evidence_pipeline.rebase_workspace_path_value(
            stderr,
            staging,
            reusable,
        )
        self.assertNotIn("/temporary/", rebased)
        self.assertIn("[transient-execution-path-redacted]", rebased)

    def test_detected_screen_fixtures_are_not_negative_results(self):
        amr = screening_capabilities.parse_amrfinder_tsv(
            (
                ROOT
                / "tests"
                / "fixtures"
                / "external_screening"
                / "amrfinder_marker_detected.tsv"
            ).read_text(encoding="utf-8")
        )
        lysogeny = screening_capabilities.parse_pharokka_gff(
            (
                ROOT
                / "tests"
                / "fixtures"
                / "external_screening"
                / "pharokka_marker_detected.gff"
            ).read_text(encoding="utf-8")
        )
        self.assertTrue(amr["marker_detected"])
        self.assertGreater(amr["amr_hit_count"] + amr["virulence_hit_count"], 0)
        self.assertTrue(lysogeny["marker_detected"])
        self.assertGreater(lysogeny["marker_count"], 0)

    def test_backend_failure_is_distinct_from_successful_zero_result(self):
        self.assertEqual(
            genome_database.backend_terminal_detail(
                [{"operation": "nuccore_esearch", "result_status": "http_failure"}],
                "nuccore_esearch",
            ),
            "authoritative_backend_http_failure",
        )
        self.assertEqual(
            genome_database.backend_terminal_detail(
                [{
                    "operation": "nuccore_esearch",
                    "result_status": "successful_zero_result",
                }],
                "nuccore_esearch",
            ),
            "authoritative_backend_successful_zero_result",
        )

    def test_unseen_reported_accession_resolves_without_registry_branch(self):
        unseen = self.semantic_cases["unseen_candidate"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "PhiX174_score.json"
            path.write_text(
                json.dumps(score_payload(
                    unseen["candidate_id"],
                    {"amr": False},
                    reported_accession=unseen["reported_accession"],
                )),
                encoding="utf-8",
            )
            identity = scientific_run_context.candidate_registry_entry(path)
        self.assertEqual(identity["status"], unseen["expected_status"])
        self.assertEqual(
            identity["canonical_reference_accession"],
            unseen["reported_accession"],
        )
        self.assertIn(
            unseen["identity_source"],
            identity["identity_source"],
        )

    def test_unseen_lifecycle_serialization_preserves_reference_scope(self):
        passage = self.semantic_cases["unseen_candidate"]
        annotated = evidence_audit.annotate_claim_support(
            [{
                "source": "saved-unseen-lifecycle.txt",
                "source_type": "abstract_or_metadata_text",
                "evidence_scope": "sample_specific",
                "evidence_quality": "direct_sample",
                "text": (
                    "Title: Unseen candidate lifecycle\nAbstract: "
                    "PhiX174 is a virulent phage with a lytic infection cycle."
                ),
            }],
            passage["candidate_id"],
            "lifestyle_safety",
            report_values={
                "_scientific_candidate_identity": {
                    "status": "resolved_canonical_reference_entity",
                    "canonical_reference_accession": (
                        passage["reported_accession"]
                    ),
                },
            },
            claim_id="PhiX174_LIFECYCLE_BEHAVIOUR",
        )
        serialized = evidence_audit.matches_to_paper_evidence(annotated)[0]
        self.assertEqual(
            serialized["canonical_reference_accession"],
            passage["reported_accession"],
        )
        self.assertEqual(
            serialized["evidence_scope"],
            "canonical_reference_entity",
        )
        self.assertFalse(serialized["exact_delfi_input_identity_proven"])

    def test_consumed_direction_terminalizes_obsolete_review_projection(self):
        evidence_id = "canonical-evidence-transient-t3"
        route = {
            "candidate_id": "T3",
            "terminal_state": "weakened",
            "leaf_audits_terminal": True,
            "more_fetching_can_help": False,
            "planned_slot_ids": ["slot-1"],
            "terminal_slot_ids": ["slot-1"],
            "pending_material_review_items": [{
                "evidence_id": evidence_id,
                "manual_review_required": True,
            }, {
                "evidence_id": "context-only-duplicate",
                "manual_review_required": True,
                "provisional_direction": "context_only",
            }],
            "evidence_claim_links": [{
                "evidence_link_id": "evidence-link-transient-t3",
                "evidence_id": evidence_id,
                "target_leaf_claim_id": "T3_LIFECYCLE_BEHAVIOUR",
                "evidence_link_verdict": "weakens",
                "consumed": True,
                "scientific_work_completed": True,
                "durable_consumer": {
                    "consumer_type": "material_leaf",
                    "consumer_id": "T3_LIFECYCLE_BEHAVIOUR",
                },
                "judgment_method": "deterministic",
                "judgment_event_id": "judgment-transient-t3",
                "passage_ids": ["passage-transient-t3"],
                "verdict_confidence": 0.9,
                "applicability_judgment_status": "resolved",
                "judgment_pending": False,
                "ambiguous_material_applicability": False,
                "full_text_review_required": False,
            }],
        }
        state = compare_scores.canonical_material_leaf_state(
            "T3_LIFECYCLE_BEHAVIOUR",
            route,
            0.9,
        )
        self.assertEqual(state["state"], "resolved_weakening")
        self.assertEqual(state["pending_material_review_count"], 0)
        self.assertIsNone(state["next_action"])

    def test_rejected_proof_row_cannot_create_consumed_judgment(self):
        judgment = compare_scores.evidence_judgment_from_row(
            {
                "candidate_id": "T7",
                "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "paper_json_route": "supports_score_claim",
                "judgment_passage": "The wild-type T7 phage is virulent.",
                "strict_evidence_validated": True,
                "final_route": "reject",
                "exact_rejection_reason": "proof_quality_not_sufficient",
                "proof_strength": "weak",
                "confidence_effect": 0.0,
                "applicability_judgment_status": "resolved",
            },
            "canonical-evidence-t7-rejected",
        )
        self.assertFalse(judgment["consumed"])
        self.assertEqual(judgment["verdict"], "does_not_address")
        self.assertIn(
            "exact_rejection_reason:proof_quality_not_sufficient",
            judgment["acceptance_blockers"],
        )

    def test_context_only_row_cannot_resolve_leaf(self):
        judgment = compare_scores.evidence_judgment_from_row(
            {
                "candidate_id": "ContextPhage",
                "claim_id": "ContextPhage_LIFECYCLE_BEHAVIOUR",
                "paper_json_route": "supports_score_claim",
                "judgment_passage": "General phage lifecycle context.",
                "final_route": "context",
                "exact_rejection_reason": (
                    "context_only_does_not_directly_answer_claim"
                ),
            },
            "canonical-evidence-context",
        )
        self.assertFalse(judgment["consumed"])
        state = compare_scores.canonical_material_leaf_state(
            "ContextPhage_LIFECYCLE_BEHAVIOUR",
            {
                "candidate_id": "ContextPhage",
                "terminal_state": "no_materially_new_strategy",
                "leaf_audits_terminal": True,
                "more_fetching_can_help": False,
                "evidence_claim_links": [],
            },
            0.9,
        )
        self.assertEqual(state["state"], "terminal_evidence_insufficient")
        self.assertFalse(
            state["terminal_evidence_trace"][
                "further_automated_action_available"
            ]
        )

    def test_report_and_jsonl_use_same_canonical_link_rows(self):
        canonical_link = {
            "evidence_link_id": "evidence-link-canonical",
            "evidence_id": "evidence-canonical",
            "canonical_evidence_id": "evidence-canonical",
            "candidate_id": "Fixture",
            "target_leaf_claim_id": "Fixture_AMR_VIRULENCE",
            "evidence_link_verdict": "supports",
            "consumed": True,
            "evidence_effect_applied": True,
            "judgment_method": "deterministic",
            "judgment_event_id": "judgment-canonical",
            "passage_ids": ["passage-canonical"],
            "verdict_confidence": 0.95,
            "durable_consumer": {
                "consumer_type": "material_leaf",
                "consumer_id": "Fixture_AMR_VIRULENCE",
            },
        }
        final = {"evidence_claim_links": [canonical_link]}
        artifact_rows = (
            compare_scores.canonical_evidence_link_rows_for_artifact(final)
        )
        self.assertEqual(artifact_rows, final["evidence_claim_links"])

    def test_t7_rejected_lifecycle_source_leaves_leaf_unresolved(self):
        rejected = {
            "candidate_id": "T7",
            "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "paper_json_route": "supports_score_claim",
            "judgment_passage": "The wild-type T7 phage is virulent.",
            "final_route": "reject",
            "exact_rejection_reason": "proof_quality_not_sufficient",
            "strict_evidence_validated": True,
            "applicability_judgment_status": "resolved",
        }
        judgment = compare_scores.evidence_judgment_from_row(
            rejected, "canonical-evidence-t7-rejected"
        )
        route = {
            "candidate_id": "T7",
            "terminal_state": "no_materially_new_strategy",
            "leaf_audits_terminal": True,
            "more_fetching_can_help": False,
            "evidence_claim_links": [{
                "evidence_link_id": "evidence-link-t7-rejected",
                "evidence_id": "canonical-evidence-t7-rejected",
                "target_leaf_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "durable_consumer": {
                    "consumer_id": "T7_LIFECYCLE_BEHAVIOUR",
                },
                "evidence_link_verdict": judgment["verdict"],
                "consumed": judgment["consumed"],
                "evidence_effect_applied": judgment["consumed"],
                "final_route": rejected["final_route"],
                "exact_rejection_reason": rejected[
                    "exact_rejection_reason"
                ],
            }],
        }
        state = compare_scores.canonical_material_leaf_state(
            "T7_LIFECYCLE_BEHAVIOUR", route, 0.9
        )
        self.assertEqual(state["state"], "terminal_evidence_insufficient")

    def test_bounded_lifecycle_mode_terminalizes_only_completed_live_routes(self):
        leaf_id = "T7_LIFECYCLE_BEHAVIOUR"
        lineage = []
        for position, strategy in enumerate((
            "exact_candidate_lifecycle_terminology",
            "exact_candidate_lifecycle_direction",
        ), start=1):
            lineage.append({
                "leaf_claim_id": leaf_id,
                "scope": "current_run",
                "state": "executed",
                "executed": True,
                "strategy_class": strategy,
                "action_type": "keyword_literature_search",
                "query_slot_id": f"slot-{position}",
                "logical_query_id": f"logical-{position}",
                "backend_requests": [
                    {"backend": "Europe PMC"},
                    {"backend": "PubMed"},
                ],
                "action_result_trace": [{
                    "source_type": "exact_candidate_literature",
                    "result_status": "successful_zero_result",
                }],
            })
        claim_spec_row = {
            "claim_id": leaf_id,
            "leaf_claim_id": leaf_id,
            "claim_type": "lifestyle_safety",
            "semantic_domain": "lysogeny_lifestyle",
            "required_evidence_source_types": [
                "exact_natural_lifecycle_literature",
            ],
            "resolving_evidence_source_types": [
                "exact_natural_lifecycle_literature",
            ],
        }

        bounded = compare_scores.score_leaf_route(
            "T7",
            leaf_id,
            [],
            lineage,
            {},
            claim_spec_row=claim_spec_row,
            lifecycle_bounded_search=True,
        )
        normal = compare_scores.score_leaf_route(
            "T7",
            leaf_id,
            [],
            lineage,
            {},
            claim_spec_row=claim_spec_row,
        )

        self.assertTrue(
            bounded["bounded_lifecycle_literature_search_completed"]
        )
        self.assertEqual(
            bounded["terminal_state"],
            "bounded_lifecycle_routes_exhausted_without_accepted_resolving_evidence",
        )
        self.assertFalse(bounded["more_fetching_can_help"])
        self.assertTrue(bounded["leaf_audits_terminal"])
        self.assertFalse(bounded["leaf_verdicts_resolved"])
        self.assertEqual(
            bounded["databases_queried"], ["Europe PMC", "PubMed"]
        )
        self.assertEqual(normal["terminal_state"], "pending_replan")

    def test_bounded_lifecycle_mode_requires_both_live_backends(self):
        leaf_id = "T3_LIFECYCLE_BEHAVIOUR"
        lineage = [{
            "leaf_claim_id": leaf_id,
            "scope": "current_run",
            "state": "executed",
            "executed": True,
            "strategy_class": strategy,
            "action_type": "keyword_literature_search",
            "query_slot_id": f"slot-{position}",
            "logical_query_id": f"logical-{position}",
            "backend_requests": [{"backend": "PubMed"}],
            "action_result_trace": [{
                "source_type": "exact_candidate_literature",
            }],
        } for position, strategy in enumerate((
            "exact_candidate_lifecycle_terminology",
            "exact_candidate_lifecycle_direction",
        ), start=1)]
        route = compare_scores.score_leaf_route(
            "T3",
            leaf_id,
            [],
            lineage,
            {},
            lifecycle_bounded_search=True,
        )
        self.assertFalse(
            route["bounded_lifecycle_literature_search_completed"]
        )
        self.assertEqual(route["terminal_state"], "pending_replan")

    def test_spore_trapping_passage_is_not_non_lysogenic_support(self):
        passage = (
            "Thus, the lytic cycle of phi29 is suppressed when cells are "
            "infected during the early stages of sporulation and the "
            "infecting genome becomes trapped into the spore."
        )
        applicability = evidence_audit.classify_lifecycle_applicability(
            passage,
            "Phi29",
            "Phi29_LIFECYCLE_BEHAVIOUR",
        )
        self.assertEqual(
            applicability["lifecycle_phenomenon"],
            "transient_physiological_persistence",
        )
        result = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                "evidence_quality": "direct_sample",
                "text": passage,
            },
            "Phi29",
            "lifestyle_safety",
            report_values={"lysogeny": False},
        )
        self.assertNotEqual(
            result["paper_json_route"],
            "supports_score_claim",
        )

    def test_genomic_safety_scope_uses_three_child_parent_and_no_ranking(self):
        leaf_rows = [
            {
                "candidate_id": "T3",
                "leaf_claim_id": "T3_AMR_VIRULENCE",
                "state": "resolved_support",
            },
            {
                "candidate_id": "T3",
                "leaf_claim_id": "T3_GENOMIC_LYSOGENY_MARKERS",
                "state": "resolved_support",
            },
            {
                "candidate_id": "T3",
                "leaf_claim_id": "T3_LIFECYCLE_BEHAVIOUR",
                "state": "resolved_weakening",
            },
        ]
        parent = {
            "reported_score_value": 1.0,
            "verdict": "potentially_inconsistent_with_literature",
            "score_consistency_verdict": (
                "potentially_inconsistent_with_external_evidence"
            ),
            "direct_leaf_claim_ids": [
                row["leaf_claim_id"] for row in leaf_rows
            ],
            "canonical_material_leaf_ledger": leaf_rows,
            "material_claim_coverage": {"addressed": 3, "total": 3},
            "positive_external_validation_achieved": False,
            "external_assessment_complete": True,
            "directional_assessment_confidence": 0.9,
            "scientific_validation_complete": True,
            "execution_complete": True,
            "supported_claim_ids": [
                "T3_AMR_VIRULENCE",
                "T3_GENOMIC_LYSOGENY_MARKERS",
            ],
            "weakened_claim_ids": ["T3_LIFECYCLE_BEHAVIOUR"],
        }
        phage = {
            "phage_id": "T3",
            "genomic_safety_score": 1.0,
            "score_vs_literature_verdict": {
                "score_parent_verdicts": {
                    "T3_GENOMIC_SAFETY_SCORE": parent,
                },
            },
        }
        projection = compare_scores.build_genomic_safety_scope_projection(
            [phage]
        )
        row = projection["candidate_assessments"][0]
        self.assertEqual(row["material_claims_addressed"], 3)
        self.assertEqual(row["material_claims_total"], 3)
        self.assertTrue(row["external_assessment_complete"])
        self.assertFalse(row["positive_external_validation_achieved"])
        self.assertEqual(row["directional_assessment_confidence"], 0.9)

        final = {
            "audit_scope": "genomic_safety_schema_parent_only",
            "include_overall_phage_quality_view": False,
            "primary_score_parent_assessment": projection,
            "ranked_phages": [phage],
            "pairwise_comparisons": [],
            "interpretation_warnings": [],
            "ranking_reliability": (
                compare_scores.ranking_not_assessed_contract(["T3"])
            ),
            "ranking_validation": (
                compare_scores.ranking_not_assessed_contract(["T3"])
            ),
            "ranking_scope": {},
            "score_leaf_publication_gate": {
                "canonical_material_leaf_ledger": leaf_rows,
            },
            "canonical_evidence_record_map": {},
            "evidence_claim_links": [],
            "llm_triage_trace": {
                "summary": {
                    "triage_wording": (
                        "LLM triage was not enabled; borderline records were "
                        "routed deterministically."
                    ),
                    "final_judge_wording": (
                        "LLM final judging was skipped because no genuine "
                        "ambiguity required it."
                    ),
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.md"
            compare_scores.write_markdown_report(
                report_path, final, report_detail="summary"
            )
            markdown = report_path.read_text(encoding="utf-8")
        self.assertIn("# Genomic-Safety Score Consistency Audit", markdown)
        self.assertIn("3/3", markdown)
        self.assertIn("ranking_status = not_assessed", markdown)
        self.assertNotIn("# Ranking Validation Report", markdown)
        self.assertNotIn("soft tie", markdown.lower())
        self.assertIn("## Acquisition and Judgment", markdown)
        self.assertIn(
            "borderline records were routed deterministically", markdown
        )
        self.assertIn("## Not Audited in This Run", markdown)

    def test_genomic_scope_markdown_semantics_match_run_level_json(self):
        snapshot = compare_scores.report_semantic_snapshot({
            "audit_scope": "genomic_safety_schema_parent_only",
            "execution_complete": False,
            "scientific_validation_complete": False,
            "external_validation_achieved": False,
            "primary_score_parent_assessment": {
                "candidate_assessments": [{
                    "execution_complete": True,
                    "scientific_validation_complete": True,
                    "positive_external_validation_achieved": True,
                }],
                "required_leaf_counts": {
                    "pending_automated_action": 0,
                    "terminal_evidence_insufficient": 2,
                    "technical_blocker": 0,
                },
            },
        })
        self.assertFalse(snapshot["execution_complete"])
        self.assertFalse(snapshot["scientific_validation_complete"])
        self.assertFalse(snapshot["external_validation_achieved"])
        self.assertEqual(snapshot["unresolved_required_claim_count"], 2)

    def test_client_projection_removes_local_paths_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "outputs" / "run"
            output.mkdir(parents=True)
            payload = {
                "requested_report_audience": "client",
                "outputs_dir": str(output),
                "nested": {
                    "configured_executable": (
                        "/Users/example/project/.runtime/bin/amrfinder"
                    ),
                    "stderr": (
                        "failed at /private/tmp/session/work/output.tsv"
                    ),
                    "source_file": str(ROOT / "reports" / "T3_score.json"),
                    "legacy_instruction": (
                        "Customer review and manual download should trigger "
                        "manual review."
                    ),
                },
            }
            sanitized = compare_scores.sanitize_client_report_paths(
                payload, output
            )
            rendered = json.dumps(sanitized)
        for forbidden in (
            "/Users/", "/private/tmp/", "/tmp/", str(ROOT),
        ):
            self.assertNotIn(forbidden, rendered)
        self.assertIn("artifact://run/", rendered)
        self.assertIn("tool-provenance://amrfinder", rendered)
        self.assertIn("input://project/reports/T3_score.json", rendered)
        self.assertNotIn("manual review", rendered.lower())
        self.assertNotIn("manual download", rendered.lower())
        self.assertNotIn("customer review", rendered.lower())
        self.assertIn("automated adjudication", rendered.lower())

    def test_report_generation_success_is_independent_of_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = compare_scores.build_operation_execution_ledger({
                "outputs_dir": tmp,
                "ranked_phages": [],
                "query_budget_accounting": {},
                "claim_execution_states": {"claims": []},
                "ranking_validation": {
                    "exact_reported_ranking_validated": False,
                },
                "ranking_assessment_executed": False,
                "client_publishable": False,
                "scientific_validation_complete": False,
                "report_validated_by_strict_verifier": False,
            })
        report_generation = next(
            row for row in ledger["operations"]
            if row["operation_id"] == "report_generation"
        )
        self.assertTrue(report_generation["executed"])
        self.assertTrue(report_generation["succeeded"])
        self.assertTrue(report_generation["achieved_target"])
        self.assertTrue(report_generation["intended_artifact_produced"])
        self.assertFalse(report_generation["scientific_target_achieved"])
        self.assertFalse(report_generation["client_publication_achieved"])
        status = compare_scores.honesty_operation_status(ledger)
        self.assertNotIn(
            "report_generation", status["targets_not_achieved"]
        )

    def test_generated_output_layout_is_contained_in_isolated_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            isolated = Path(tmp)
            source = isolated / "source"
            source.mkdir()
            output_root = isolated / "generated"
            cache_root = isolated / "external-cache"
            before = {
                path.relative_to(isolated)
                for path in isolated.rglob("*")
            }
            layout = run_evidence_pipeline.build_output_layout(
                output_root,
                "run-containment",
                cache_root=cache_root,
            )
            args = SimpleNamespace(
                reports_dir=str(source / "reports"),
                screening_cache_dir=None,
            )
            run_evidence_pipeline.configure_runtime_storage(args, layout)
            after = {
                path.relative_to(isolated)
                for path in isolated.rglob("*")
            }
            created = after - before
        self.assertTrue(args.output_containment["contained"])
        self.assertTrue(created)
        for relative in created:
            self.assertTrue(
                relative.parts[0] in {"generated", "external-cache"},
                relative,
            )
        self.assertFalse(any(
            relative.parts[0] == "source" and len(relative.parts) > 1
            for relative in created
        ))

    def test_unknown_material_component_fails_closed_in_declared_parent(self):
        case = self.semantic_cases["unknown_material_schema_component"]
        payload = score_payload(
            case["candidate_id"],
            {case["field"]: False},
            material_fields=[case["field"]],
        )
        contract = claim_spec.extract_material_claim_specs(payload)
        unknown = [
            row for row in contract["material_claim_specs"]
            if row["semantic_domain"] == case["expected_domain"]
        ]
        field_unknown = next(
            row for row in unknown
            if row["score_component_key"] == case["field"]
        )
        self.assertTrue(contract["completion_blocked"])
        self.assertIn(
            field_unknown["claim_id"],
            [row["claim_id"] for row in contract["unmapped_material_claims"]],
        )

    def test_one_database_failure_does_not_stop_other_candidate(self):
        def request(candidate):
            base = run_evidence_pipeline.annotate_request_fetchability(
                candidate,
                {
                    "claim_id": f"{candidate}_AMR_VIRULENCE",
                    "leaf_claim_id": f"{candidate}_AMR_VIRULENCE",
                    "claim_type": "amr_virulence",
                    "priority": "high",
                    "candidate_id": candidate,
                    "candidate_identity_terms": [candidate],
                },
            )
            return run_evidence_pipeline.database_request_for_execution(
                base, 1, run_id="run-generalized"
            )

        blocked = request("BlockedFixture")
        resolved = request("ResolvedFixture")
        slots = [
            {
                "slot_id": row["suggested_queries"][0]["slot_id"],
                "state": "generated",
            }
            for row in (blocked, resolved)
        ]
        plan = {
            "samples": [
                {"sample": "BlockedFixture", "database_requests": [blocked]},
                {"sample": "ResolvedFixture", "database_requests": [resolved]},
            ],
            "query_deduplication": {"query_slot_records": slots},
        }
        successful_result = {
            "artifact_path": "/tmp/resolved-screen.json",
            "backend_requests": [],
            "action_result_trace": [],
            "records_found": 1,
            "terminal_reason": "independent_sequence_screen_completed",
        }

        def execute(row, *_args, **_kwargs):
            if row["candidate_id"] == "BlockedFixture":
                raise RuntimeError("candidate-local capability failure")
            return successful_result

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                skip_fetch=False,
                outputs_dir=tmp,
                current_run_id="run-generalized",
                continue_on_audit_error=True,
            )
            with mock.patch.object(
                run_evidence_pipeline.genome_database,
                "execute_database_request",
                side_effect=execute,
            ):
                phase = run_evidence_pipeline.run_targeted_fetch_phase(
                    args, plan, {}, iteration=1
                )
        self.assertEqual(phase["database_failed_count"], 1)
        self.assertEqual(phase["database_completed_count"], 1)
        self.assertEqual(
            phase["database_completed"][0]["sample"],
            "ResolvedFixture",
        )

    def test_materialized_cache_hit_preserves_screen_evidence_lineage(self):
        cached_result = {
            "status": "completed",
            "executed": False,
            "cache_hit": True,
            "cache_artifact_materialized": True,
            "output_sha256": "a" * 64,
            "input_fasta_sha256": "b" * 64,
            "summary": {
                "amr_hit_count": 0,
                "virulence_hit_count": 0,
            },
            "tool": "NCBI AMRFinderPlus",
            "database": "fixture-db",
            "returncode": 0,
            "input_accession": "NC_FIXTURE.1",
        }
        lineage = [{
            "action_result_trace": [{
                "source_type": "independent_sequence_screen",
                "accession": "NC_FIXTURE.1",
                "finding": "completed cached screen with no marker hits",
                "artifact_path": "artifact://run/screen.tsv",
                "screening_result": cached_result,
            }],
        }]
        rows = compare_scores.independent_sequence_screen_evidence_rows(
            "FixturePhage",
            "FixturePhage_AMR_VIRULENCE",
            lineage,
        )
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["independent_sequence_screen_completed"])
        cached_result["cache_artifact_materialized"] = False
        self.assertEqual(
            compare_scores.independent_sequence_screen_evidence_rows(
                "FixturePhage",
                "FixturePhage_AMR_VIRULENCE",
                lineage,
            ),
            [],
        )

    def test_completed_direct_screen_cancels_same_leaf_literature_before_worker(self):
        base = run_evidence_pipeline.annotate_request_fetchability(
            "ScreenedPhage",
            {
                "claim_id": "ScreenedPhage_GENOMIC_LYSOGENY_MARKERS",
                "leaf_claim_id": "ScreenedPhage_GENOMIC_LYSOGENY_MARKERS",
                "candidate_id": "ScreenedPhage",
                "claim_type": "lifestyle_safety",
                "semantic_domain": "lysogeny_lifestyle",
                "leaf_registry_key": "lysogeny_lifestyle",
                "priority": "high",
                "required_evidence_source_types": [
                    "peer_reviewed_literature",
                    "authoritative_genome_annotation_database",
                ],
                "suggested_queries": ["ScreenedPhage lysogeny"],
            },
        )
        literature = run_evidence_pipeline.canonicalize_request_query_slots(
            {**base, "required_evidence_route": "external_literature_route"},
            1,
            run_id="run-direct-cancel",
        )
        database = run_evidence_pipeline.database_request_for_execution(
            {
                **base,
                "required_evidence_route": "external_database_route",
                "executor_available": True,
            },
            1,
            run_id="run-direct-cancel",
        )
        literature_slot = literature["suggested_queries"][0]["slot_id"]
        database_slot = database["suggested_queries"][0]["slot_id"]
        plan = {
            "samples": [{
                "sample": "ScreenedPhage",
                "score_file": "/unused/score.json",
                "targeted_query_plan": "/unused/plan.json",
                "requests": [literature],
                "database_requests": [database],
            }],
            "query_deduplication": {"query_slot_records": [
                {"slot_id": literature_slot, "state": "generated", "candidate_id": "ScreenedPhage", "leaf_claim_id": base["leaf_claim_id"]},
                {"slot_id": database_slot, "state": "generated", "candidate_id": "ScreenedPhage", "leaf_claim_id": base["leaf_claim_id"], "route": "external_database_route"},
            ]},
        }
        result = {
            "artifact_path": "/tmp/direct-screen.json",
            "artifact": {"independent_sequence_screen": {
                "status": "completed",
                "result_status": "success",
                "returncode": 0,
                "summary": {"marker_detected": False, "marker_count": 0},
                "cache_hit": True,
                "subprocess_executed": False,
                "output_sha256": "a" * 64,
                "cache_key": "screen-cache-key",
            }},
            "backend_requests": [],
            "action_result_trace": [],
            "records_found": 1,
            "terminal_reason": "independent_genomic_marker_screen_completed",
        }
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                skip_fetch=False,
                outputs_dir=tmp,
                current_run_id="run-direct-cancel",
                continue_on_audit_error=False,
            )
            with mock.patch.object(
                run_evidence_pipeline.genome_database,
                "execute_database_request",
                return_value=result,
            ), mock.patch.object(
                run_evidence_pipeline,
                "_targeted_fetch_worker",
            ) as worker:
                phase = run_evidence_pipeline.run_targeted_fetch_phase(
                    args, plan, {}, iteration=1,
                )

        worker.assert_not_called()
        self.assertEqual(phase["direct_route_cancellation_count"], 1)
        self.assertEqual(plan["samples"][0]["requests"], [])
        slot = next(
            row for row in plan["query_deduplication"]["query_slot_records"]
            if row["slot_id"] == literature_slot
        )
        self.assertEqual(slot["state"], "skipped")
        self.assertEqual(
            slot["stop_reason"],
            "superseded_by_completed_unambiguous_direct_screen",
        )

    def test_suspicious_direct_screen_preserves_literature_eligibility(self):
        request = {
            "candidate_id": "ScreenedPhage",
            "claim_id": "ScreenedPhage_GENOMIC_LYSOGENY_MARKERS",
            "leaf_claim_id": "ScreenedPhage_GENOMIC_LYSOGENY_MARKERS",
            "leaf_registry_key": "lysogeny_lifestyle",
        }
        result = {
            "terminal_reason": "independent_genomic_marker_screen_completed",
            "artifact": {"independent_sequence_screen": {
                "status": "completed",
                "result_status": "success",
                "returncode": 0,
                "summary": {"marker_detected": True, "marker_count": 1},
            }},
        }
        self.assertIsNone(
            run_evidence_pipeline.direct_route_cancellation_for_result(
                "ScreenedPhage", request, result, iteration=1,
            )
        )

    def test_structured_llm_adjudication_rejects_malformed_output(self):
        malformed = {
            "candidate_identity_applicability": "exact_candidate",
            "target_claim_applicability": "direct",
            "evidence_direction": "supports",
            "passage_sufficiency": "sufficient",
            "experimental_system_relevance": "natural_candidate",
            "confidence_strength": "high",
            "reason": "direct passage",
            "another_automated_action_could_help": False,
            # A terminal judgment cannot retain a pending action.
            "recommended_automated_action": "query_refinement",
            "final_fate": "accepted_resolving_evidence",
        }
        with self.assertRaisesRegex(
            ValueError, "terminal judgment cannot retain"
        ):
            run_evidence_pipeline.validate_llm_triage_result(malformed)

    def test_failed_llm_retry_policy_is_a_technical_terminal_fate(self):
        record = {
            "candidate_id": "T7",
            "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "triggered_by_claim_type": "lifestyle_safety",
            "title": "Ambiguous exact-candidate lifecycle record",
            "abstract": "The passage remains genuinely ambiguous.",
        }
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                outputs_dir=tmp,
                use_qwen8_judge=False,
                llm_judge_model="test-model",
                no_llm_judge_cache=True,
                refresh_llm_judge_cache=False,
                llm_timeout=1.0,
            )
            with mock.patch.object(
                evidence_audit,
                "run_scoped_llm_json_call",
                return_value={
                    "status": "parse_error",
                    "error": "malformed structured response after retries",
                    "live_call_attempted": True,
                    "attempt_ids": ["attempt-1", "attempt-2"],
                    "attempt_statuses": ["parse_error", "parse_error"],
                },
            ):
                result = run_evidence_pipeline.call_llm_borderline_triage(
                    args, record
                )
        self.assertEqual(
            result["final_fate"],
            "terminal_automated_adjudication_failure",
        )
        self.assertFalse(result["another_automated_action_could_help"])
        self.assertEqual(result["recommended_automated_action"], "none")
        self.assertNotIn("manual", result["reason"].lower())

    def test_unavailable_fulltext_gets_one_automated_terminal_fate(self):
        record = {
            "candidate_id": "T7",
            "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "triggered_by_claim_type": "lifestyle_safety",
            "title": "Exact T7 lifecycle report requiring full text",
            "pmid": "123456",
            "pdf_required": True,
            "full_text_available": False,
            "pre_pdf_screen": {
                "metadata_identity_pass": True,
                "domain_pass": True,
                "directness_pass": True,
                "selected_for_expensive_fulltext": True,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            (metadata_dir / "T7_iter1.json").write_text(
                json.dumps({"run_id": "run-test", "records": [record]}),
                encoding="utf-8",
            )
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs),
                "run_id": "run-test",
                "ranked_phages": [{"phage_id": "T7"}],
                "literature_database_proof_rows": [],
                "evidence_claim_links": [],
            })
        self.assertEqual(len(trace["records"]), 1)
        self.assertEqual(
            trace["records"][0]["terminal_fate"],
            "terminal_unavailable_fulltext",
        )
        self.assertEqual(trace["records"][0]["terminal_fate_count"], 1)
        self.assertTrue(
            trace["records"][0]["automated_actions_complete"]
        )
        self.assertFalse(
            trace["records"][0]["automated_action_pending"]
        )
        self.assertFalse(
            trace["records"][0]["automated_adjudication"][
                "fulltext_retrieval"
            ]["available"]
        )

    def test_resolving_fate_requires_target_claim_durable_consumer(self):
        record = {
            "candidate_id": "T3",
            "triggered_by_claim_id": "T3_LIFECYCLE_BEHAVIOUR",
            "triggered_by_claim_type": "lifestyle_safety",
            "title": "T3 lifecycle evidence",
            "pmid": "654321",
            "abstract": "This exact T3 passage directly addresses lifecycle.",
            "pre_pdf_screen": {
                "metadata_identity_pass": True,
                "domain_pass": True,
                "directness_pass": True,
            },
        }
        proof = {
            "claim_id": "T3_LIFECYCLE_BEHAVIOUR",
            "claim_type": "lifestyle_safety",
            "source_title": record["title"],
            "pmid": record["pmid"],
            "identity_precision": "exact_candidate",
            "accession": "NC_003298.1",
            "claim_relevance": "direct",
            "evidence_domain": "lysogeny_lifestyle",
            "verdict": "supported",
            "proof_strength": "strong",
        }
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            (metadata_dir / "T3_iter1.json").write_text(
                json.dumps({"run_id": "run-test", "records": [record]}),
                encoding="utf-8",
            )
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs),
                "run_id": "run-test",
                "ranked_phages": [{"phage_id": "T3"}],
                "literature_database_proof_rows": [proof],
                # Presence of the canonical ledger makes it authoritative:
                # no accepted fate is allowed without its consumed link.
                "evidence_claim_links": [],
            })
        self.assertEqual(len(trace["records"]), 1)
        self.assertNotEqual(
            trace["records"][0]["terminal_fate"],
            "accepted_resolving_evidence",
        )
        self.assertEqual(
            trace["records"][0]["consumed_evidence_link_ids"], []
        )

    def test_prefilter_rejections_receive_canonical_automated_fates(self):
        records = [
            {
                "candidate_id": "T7",
                "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "title": "T7 expression-vector component",
                "pmid": "1001",
                "slot_id": "slot-identity",
                "logical_query_id": "logical-identity",
                "backend_request_id": "backend-identity",
                "query_iteration": 1,
                "pre_pdf_screen": {
                    "metadata_identity_pass": False,
                    "domain_pass": True,
                    "directness_pass": True,
                    "source_is_tool_component": True,
                    "skip_reason": "tool_component",
                },
            },
            {
                "candidate_id": "T7",
                "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "title": "Exact T7 record in an unrelated domain",
                "pmid": "1002",
                "slot_id": "slot-domain",
                "logical_query_id": "logical-domain",
                "backend_request_id": "backend-domain",
                "query_iteration": 1,
                "pre_pdf_screen": {
                    "metadata_identity_pass": True,
                    "domain_pass": False,
                    "directness_pass": False,
                    "skip_reason": "wrong_domain",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            (metadata_dir / "T7_iter1.json").write_text(
                json.dumps({
                    "run_id": "run-test",
                    "record_occurrence_ledger": records,
                }),
                encoding="utf-8",
            )
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs),
                "run_id": "run-test",
                "ranked_phages": [{"phage_id": "T7"}],
                "literature_database_proof_rows": [],
                "evidence_claim_links": [],
            })
        self.assertEqual(trace["summary"]["raw_occurrences_checked"], 2)
        self.assertEqual(trace["summary"]["retrieved_records_checked"], 2)
        self.assertEqual(trace["summary"]["canonical_records"], 2)
        self.assertEqual(
            trace["summary"]["fresh_terminal_fates"],
            {
                "rejected_wrong_identity": 1,
                "rejected_wrong_domain": 1,
            },
        )
        self.assertTrue(
            trace["summary"]["one_terminal_fate_per_canonical_record"]
        )
        self.assertEqual(
            {row["terminal_fate"] for row in trace["records"]},
            {"rejected_wrong_identity", "rejected_wrong_domain"},
        )

    def test_duplicate_backend_occurrences_share_one_candidate_claim_fate(self):
        records = [
            {
                "candidate_id": "T7",
                "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "title": "T7 expression-vector component",
                "pmcid": "PMC10134795",
                "slot_id": f"slot-{index}",
                "logical_query_id": f"logical-{index}",
                "backend_request_id": f"backend-{index}",
                "query_iteration": index,
                "pre_pdf_screen": {
                    "metadata_identity_pass": False,
                    "domain_pass": True,
                    "directness_pass": True,
                    "source_is_tool_component": True,
                    "skip_reason": "tool_component",
                },
            }
            for index in (1, 2)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            (metadata_dir / "T7_iter.json").write_text(
                json.dumps({
                    "run_id": "run-test",
                    "record_occurrence_ledger": records,
                }),
                encoding="utf-8",
            )
            trace = (
                compare_scores
                .build_post_fulltext_candidate_trace_artifact({
                    "outputs_dir": str(outputs),
                    "run_id": "run-test",
                    "ranked_phages": [{"phage_id": "T7"}],
                    "literature_database_proof_rows": [],
                    "evidence_claim_links": [],
                })
            )
        self.assertEqual(len(trace["retrieval_occurrences"]), 2)
        projection_sets = [
            tuple(row["candidate_claim_projection_ids"])
            for row in trace["retrieval_occurrences"]
        ]
        self.assertTrue(all(projection_sets))
        self.assertEqual(projection_sets[0], projection_sets[1])
        self.assertEqual(
            trace["summary"]["canonical_records"],
            1,
        )

    def test_direct_canonical_reference_fulltext_is_strong_entity_evidence(self):
        claim = {
            "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "claim_type": "lifestyle_safety",
            "claim_text": (
                "T7 has a reported lytic/non-lysogenic lifecycle "
                "interpretation."
            ),
        }
        evidence = {
            "source_title": "Wild-type T7 lifecycle characterization",
            "source_type": "retrieved_full_text",
            "pmid": "40407328",
            "evidence_scope": "canonical_reference_entity",
            "canonical_reference_accession": "NC_001604.1",
            "exact_delfi_input_identity_proven": False,
            "judgment_passage": (
                "The wild-type T7 Escherichia coli phage is virulent "
                "and follows a lytic lifecycle."
            ),
            "fulltext_checked": True,
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
        }
        item = compare_scores.build_literature_evidence_item(
            claim,
            evidence,
            sample="T7",
        )
        proof = compare_scores.proof_row_from_evidence_item(
            "T7",
            item,
        )
        self.assertEqual(item["precision_score"], 0.9)
        self.assertEqual(proof["proof_strength"], "strong")
        self.assertEqual(proof["final_route"], "finalist")
        self.assertFalse(item["exact_delfi_input_identity_proven"])

    def test_unambiguous_canonical_primary_abstract_is_strong_without_fulltext(self):
        item = {
            "claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
            "claim_type": "lifestyle_safety",
            "verdict": "directly_supported",
            "paper_json_route": "supports_score_claim",
            "claim_relevance": "direct",
            "identity_precision": "exact_candidate",
            "evidence_scope": "canonical_reference_entity",
            "canonical_reference_accession": "NC_011048.1",
            "source_type": "abstract_or_metadata_text",
            "source_title": "Natural Phi29 lifecycle",
            "pmid": "16193065",
            "snippet": "Phi29 is virulent with no known lysogenic cycle.",
            "judgment_passage": (
                "Phi29 is virulent with no known lysogenic cycle."
            ),
            "evidence_domain": "lysogeny_lifestyle",
            "claim_support_quality": "direct_support",
            "strict_evidence_validated": True,
            "applicability_judgment_status": "resolved",
            "abstract_sufficient_for_applicability": True,
            "judgment_pending": False,
            "ambiguous_material_applicability": False,
            "fulltext_checked": False,
        }
        self.assertEqual(compare_scores.source_quality_score(item), 0.9)
        normalized = {**item, "precision_score": 0.9}
        proof = compare_scores.proof_row_from_evidence_item(
            "Phi29", normalized,
        )
        self.assertEqual(normalized["precision_score"], 0.9)
        self.assertEqual(proof["proof_strength"], "strong")
        self.assertEqual(proof["final_route"], "finalist")


if __name__ == "__main__":
    unittest.main()
