import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import fetch_papers  # noqa: E402
import genome_database  # noqa: E402
import query_utils  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue133ApplicabilityRuntimeTests(unittest.TestCase):
    def test_wrong_identity_is_rejected_without_llm_call(self):
        item = {
            "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "canonical_record_id": "pmid-wrong-phage",
            "evidence_quality": "related_context",
            "claim_support_quality": "non_target",
            "paper_json_route": "rejected_for_this_claim",
            "text": "A different phage forms stable lysogens.",
        }
        with mock.patch.object(
            evidence_audit, "apply_optional_llm_judge",
            side_effect=AssertionError("wrong identity must not reach LLM"),
        ):
            result = evidence_audit.apply_llm_judge_if_eligible(
                item, "T7", "lifestyle_safety", {}, enabled=True,
            )
        self.assertFalse(result["llm_judge_used"])
        self.assertFalse(result["llm_judge_eligibility"]["eligible"])

    def test_unambiguous_direct_passage_is_deterministic(self):
        item = {
            "claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
            "canonical_record_id": "pmid-phi29-direct",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "applicability_judgment_status": "resolved",
            "text": "Phage phi29 is virulent with no known lysogenic cycle.",
        }
        with mock.patch.object(
            evidence_audit, "apply_optional_llm_judge",
            side_effect=AssertionError("unambiguous passage must stay deterministic"),
        ):
            result = evidence_audit.apply_llm_judge_if_eligible(
                item, "Phi29", "lifestyle_safety", {}, enabled=True,
            )
        self.assertEqual(
            result["llm_judge_skipped_reason"],
            "deterministically_resolved_material_passage",
        )

    def test_ambiguous_lifecycle_passage_reaches_llm(self):
        item = {
            "claim_id": "T3_LIFECYCLE_BEHAVIOUR",
            "canonical_record_id": "pmid-t3-ambiguous",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "partial_support",
            "paper_json_route": "requires_full_text_for_score_claim",
            "applicability_judgment_status": "pending",
            "ambiguous_material_applicability": True,
            "judgment_pending": True,
            "text": "T3 exhibited a lysogenic response in the tested culture.",
        }
        with mock.patch.object(
            evidence_audit,
            "apply_optional_llm_judge",
            side_effect=lambda row, *_a, **_k: {**row, "llm_judge_used": True},
        ) as judge:
            result = evidence_audit.apply_llm_judge_if_eligible(
                item, "T3", "lifestyle_safety", {}, enabled=True,
            )
        judge.assert_called_once()
        self.assertTrue(result["llm_judge_eligibility"]["eligible"])

    def test_conflicting_accepted_evidence_requires_structured_synthesis(self):
        evidence = [
            {
                "evidence_id": "supporting-study",
                "accepted_evidence": True,
                "paper_json_route": "supports_score_claim",
                "claim_support_quality": "direct_support",
                "text": "T7 is strictly lytic under standard growth conditions.",
            },
            {
                "evidence_id": "weakening-study",
                "accepted_evidence": True,
                "paper_json_route": "weakens_score_claim",
                "claim_support_quality": "partial_support",
                "text": "T7 shows a carrier state under nutrient limitation.",
            },
        ]
        disabled = evidence_audit.synthesize_conflicting_evidence(
            evidence, "T7", "T7_LIFECYCLE_BEHAVIOUR", "lifestyle_safety", {},
            enabled=False,
        )
        self.assertTrue(disabled["required"])
        self.assertFalse(disabled["executed"])
        structured = {
            "compatibility": "conditionally_compatible",
            "conclusion": "weakens",
            "reason": "The outcomes coexist under different nutrient conditions.",
            "scope_conditions": ["nutrient limitation"],
            "considered_evidence_ids": ["supporting-study", "weakening-study"],
        }
        with mock.patch.object(
            evidence_audit,
            "run_scoped_llm_json_call",
            return_value={"status": "ok", "result": structured},
        ) as call:
            result = evidence_audit.synthesize_conflicting_evidence(
                evidence, "T7", "T7_LIFECYCLE_BEHAVIOUR", "lifestyle_safety", {},
                enabled=True,
            )
        call.assert_called_once()
        self.assertTrue(result["executed"])
        self.assertEqual(result["result"]["conclusion"], "weakens")

    def test_strict_verifier_rejects_disabled_llm_for_eligible_passage(self):
        eligibility = {
            "eligible": True,
            "candidate_identity_exact": True,
            "scientific_domain_correct": True,
            "passage_present": True,
            "material_to_selected_leaf": True,
            "could_change_leaf_or_parent": True,
            "stable_judgment_eligibility_key": "eligibility-key",
        }
        plan = {
            "summary": {
                "llm_live_calls_planned": 0,
                "llm_live_calls_attempted": 0,
            },
            "plan_items": [{
                "plan_item_id": "plan-eligible",
                "evidence_id": "evidence-eligible",
                "claim_id": "T3_LIFECYCLE_BEHAVIOUR",
                "target_type": "automated_ambiguity",
                "allowed_by_judge_finalists_only": True,
                "identity_tier": "direct_sample",
                "evidence_domain": "lysogeny_lifestyle",
                "claim_domain": "lifestyle_safety",
                "directness": "material_ambiguity",
                "rejection_status": "accepted_ambiguity_candidate",
                "should_judge": True,
                "skip_reason": None,
                "canonical_record_id": "pmid-eligible",
                "passage_sha256": "a" * 64,
                "judgment_schema_version": "0.9.1",
                "eligibility_schema_version": "eligibility-v1",
                "eligibility": eligibility,
            }],
            "live_call_records": [],
        }
        errors = []
        verify_audit_integrity.verify_llm_judge_plan(
            plan,
            {
                "llm_judge_enabled": False,
                "llm_final_judge_live_calls_planned": 0,
                "llm_final_judge_live_calls_attempted": 0,
            },
            errors,
        )
        self.assertTrue(any("disabled" in error for error in errors))

    def test_t3_transient_state_is_not_stable_lysogeny_or_marker_proof(self):
        result = evidence_audit.classify_lifecycle_applicability(
            "T3 shifts from lytic infection to a transient lysogenic infection under glucose starvation.",
            "T3",
            "T3_LIFESTYLE",
        )
        self.assertEqual(result["candidate_system"], "natural_wild_type")
        self.assertEqual(result["lifecycle_phenomenon"], "transient_physiological_persistence")
        self.assertEqual(result["score_effect_scope"], "broader_lifestyle_safety_interpretation")
        self.assertFalse(result["stable_lysogeny_supported"])
        self.assertFalse(result["genomic_marker_implication"])
        self.assertEqual(result["applicability_judgment_status"], "resolved")
        self.assertTrue(result["abstract_sufficient_for_applicability"])

    def test_t3_pseudolysogeny_is_distinct_from_stable_lysogeny(self):
        result = evidence_audit.classify_lifecycle_applicability(
            "T3-coded SAMase is responsible for the pseudolysogenic state of phage T3.",
            "T3",
            "T3_LIFESTYLE",
        )
        self.assertEqual(result["lifecycle_phenomenon"], "pseudolysogeny_or_carrier_state")
        self.assertFalse(result["stable_lysogeny_supported"])
        self.assertFalse(result["genomic_marker_implication"])

    def test_explicit_encoded_integrase_is_marker_evidence(self):
        result = evidence_audit.classify_lifecycle_applicability(
            "Bacteriophage X forms lysogens and encodes an integrase/repressor.",
            "X",
            "X_GENOMIC_LYSOGENY_MARKERS",
        )
        self.assertEqual(result["lifecycle_phenomenon"], "genomic_marker_implication")
        self.assertEqual(result["score_effect_scope"], "genomic_lifestyle_marker_claim")
        self.assertTrue(result["genomic_marker_implication"])

    def test_t7_virulent_passage_gets_target_scoped_lifecycle_applicability(self):
        claim_id = "T7_LIFECYCLE_BEHAVIOUR"
        result = evidence_audit.assess_claim_support_quality(
            {
                "claim_id": claim_id,
                "evidence_quality": "direct_sample",
                "text": (
                    "The T7 phage is a virulent phage hosted by Escherichia coli. "
                    "Recombinant T7 phages and T7 phage display systems are also reviewed."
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
        self.assertEqual(
            result["lifecycle_phenomenon"],
            "strictly_lytic_or_virulent",
        )
        self.assertEqual(
            result["score_effect_scope"],
            "observed_lifecycle_behavior_claim",
        )
        self.assertEqual(result["applicability_target_claim_id"], claim_id)
        self.assertEqual(result["applicability_judgment_status"], "resolved")
        self.assertFalse(result["genomic_marker_implication"])
        self.assertIn(
            "does not establish absence",
            result["route_reason"],
        )

    def test_engineered_t7_lytic_sentence_does_not_generalize(self):
        result = evidence_audit.classify_lifecycle_applicability(
            "An engineered T7 phage display vector is a virulent phage.",
            "T7",
            "T7_LIFECYCLE_BEHAVIOUR",
        )
        self.assertEqual(result["candidate_system"], "engineered_or_mutant")
        self.assertEqual(result["applicability_judgment_status"], "does_not_apply")
        self.assertEqual(result["score_effect_scope"], "none")

    def test_engineered_t3_derivative_does_not_generalize(self):
        result = evidence_audit.classify_lifecycle_applicability(
            "An engineered T3 display vector showed lysogenic behavior.",
            "T3",
            "T3_LIFESTYLE",
        )
        self.assertEqual(result["candidate_system"], "engineered_or_mutant")
        self.assertEqual(result["applicability_judgment_status"], "does_not_apply")
        self.assertEqual(result["score_effect_scope"], "none")

    def test_lifecycle_finding_cannot_validate_therapeutic_readiness(self):
        finding = "FuturePhage is virulent and has no known lysogenic cycle."
        therapeutic = compare_scores.proof_row_from_evidence_item(
            "FuturePhage",
            {
                "claim_id": "FuturePhage_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "claim_checked": "FuturePhage therapeutic readiness",
                "evidence_domain": "therapeutic_efficacy",
                "identity_precision": "exact_candidate",
                "evidence_quality": "direct_sample",
                "claim_relevance": "direct",
                "paper_json_route": "supports_score_claim",
                "source_title": "Lifecycle of FuturePhage",
                "snippet": finding,
                "judgment_passage": finding,
            },
        )
        self.assertFalse(therapeutic["exact_claim_domain_match"])
        self.assertIn(
            "claim_domain_incompatible",
            therapeutic["evidence_rejection_reasons"],
        )
        self.assertFalse(
            compare_scores.proof_row_counts_as_direct_attachment(therapeutic)
        )
        self.assertTrue(compare_scores.evidence_domain_matches_claim_type(
            "lifestyle_safety",
            "lysogeny_lifestyle",
            finding,
        ))

    def test_promoter_vector_use_is_not_candidate_identity(self):
        record = {
            "title": "Hyperexpression of a bacterial toxin gene.",
            "abstract": (
                "The bacterial toxin gene was hyperexpressed using the phage "
                "FuturePhage promoter vector system."
            ),
            "evidence_scope": "sample_specific",
        }
        screen = fetch_papers.pre_pdf_screen_record(record, "FuturePhage")
        self.assertTrue(screen["source_is_tool_component"])
        self.assertFalse(screen["metadata_identity_pass"])
        self.assertEqual(screen["skip_reason"], "tool_component")

    def test_stale_tool_screen_is_terminally_rejected_not_manual_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            leaf = "FuturePhage_AMR_VIRULENCE"
            (metadata_dir / "FuturePhage_iter1.json").write_text(json.dumps({
                "records": [{
                    "title": "Hyperexpression of a bacterial toxin gene.",
                    "abstract": (
                        "The bacterial toxin gene was hyperexpressed using the "
                        "phage FuturePhage promoter vector system."
                    ),
                    "candidate_id": "FuturePhage",
                    "triggered_by_claim_id": leaf,
                    "leaf_claim_id": leaf,
                    "primary_leaf_claim_id": leaf,
                    "slot_id": "slot-1",
                    "query_iteration": 1,
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "domain_pass": True,
                        "directness_pass": True,
                        "selected_for_expensive_fulltext": True,
                    },
                    "pdf_required": True,
                    "full_text_available": False,
                }],
            }))
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs),
                "literature_database_proof_rows": [],
            })
        record = trace["records"][0]
        self.assertEqual(record["terminal_fate"], "rejected_wrong_identity")
        self.assertEqual(record["evidence_terminal_fate"], "rejected_wrong_identity")
        self.assertNotIn("manual_review_required", record)
        self.assertEqual(
            record["final_rejection_reason"],
            "tool_or_component_source_does_not_describe_candidate",
        )

    def test_one_t3_passage_has_separate_claim_judgments_and_no_annotation_leak(self):
        item = {
            "evidence_quality": "direct_sample",
            "text": "T3-coded SAMase is responsible for the pseudolysogenic state of phage T3.",
        }
        lifestyle = evidence_audit.assess_claim_support_quality(
            {**item, "claim_id": "T3_LIFECYCLE_BEHAVIOUR"}, "T3", "lifestyle_safety",
            report_values={"integrase": False, "lysogeny": False},
        )
        marker = evidence_audit.assess_claim_support_quality(
            {**item, "claim_id": "T3_GENOMIC_LYSOGENY_MARKERS"}, "T3", "lifestyle_safety",
            report_values={"integrase": False, "lysogeny": False},
        )
        annotation = evidence_audit.assess_claim_support_quality(
            {**item, "claim_id": "T3_ANNOTATION"}, "T3", "annotation_completeness",
            report_values={},
        )
        self.assertEqual(lifestyle["paper_json_route"], "weakens_score_claim")
        self.assertEqual(marker["paper_json_route"], "does_not_address_score_claim")
        self.assertEqual(annotation["paper_json_route"], "does_not_address_score_claim")
        self.assertNotEqual(
            lifestyle["applicability_judgment_id"],
            annotation["applicability_judgment_id"],
        )

    def test_ambiguous_applicability_cannot_be_consumed(self):
        applicability = evidence_audit.classify_lifecycle_applicability(
            "T3 exhibited a lysogenic response in the tested culture.",
            "T3",
            "T3_LIFESTYLE",
        )
        self.assertEqual(applicability["applicability_judgment_status"], "pending")
        judgment = compare_scores.evidence_judgment_from_row({
            **applicability,
            "paper_json_route": "weakens_score_claim",
            "judgment_passage": "T3 exhibited a lysogenic response in the tested culture.",
            "strict_evidence_validated": True,
        }, "paper-t3")
        self.assertFalse(judgment["consumed"])
        self.assertEqual(judgment["verdict"], "does_not_address")

    def test_required_fulltext_must_be_attempted_or_terminal(self):
        row = {
            "paper_json_route": "supports_score_claim",
            "judgment_passage": "T3 forms stable lysogens.",
            "strict_evidence_validated": True,
            "full_text_review_required": True,
        }
        self.assertFalse(compare_scores.evidence_judgment_from_row(row, "paper")["consumed"])
        row["fulltext_terminal_fate"] = "terminal_fulltext_unavailable"
        self.assertTrue(compare_scores.evidence_judgment_from_row(row, "paper")["consumed"])

    def test_irrelevant_ambiguous_passage_is_not_pending_material_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T3_evidence_audit_backend.json").write_text(json.dumps({
                "claim_audits": [{
                    "claim_id": "T3_GENOMIC_LYSOGENY_MARKERS",
                    "claim_type": "lifestyle_safety",
                    "paper_evidence_used": [{
                        "paper_json_route": "does_not_address_score_claim",
                        "applicability_judgment_status": "pending",
                        "ambiguous_material_applicability": True,
                        "judgment_pending": True,
                        "full_text_review_required": True,
                    }],
                }],
            }))
            self.assertEqual(
                run_evidence_pipeline.audit_backend_pending_work(outputs, "T3"),
                [],
            )

    @staticmethod
    def query(slot, leaf, domain="lysogeny_lifestyle"):
        return {
            "slot_id": slot,
            "candidate_id": "T3",
            "leaf_claim_id": leaf,
            "primary_leaf_claim_id": leaf,
            "triggered_by_claim_id": leaf,
            "required_domain": domain,
            "evidence_purpose": "external_scientific_consistency",
            "strategy_lineage": "exact_phage_lifecycle",
            "strategy_class": "exact_phage_lifecycle",
            "europe_pmc_query": '"bacteriophage T3" lysogeny',
            "pubmed_query": '"bacteriophage T3" lysogeny',
        }

    def test_compatible_claim_queries_dedupe_before_backend(self):
        kept, metrics = query_utils.deduplicate_query_pairs([
            self.query("slot-a", "T3_LIFESTYLE"),
            self.query("slot-b", "T3_TEMPERATE_RISK"),
        ], 8)
        self.assertEqual(len(kept), 1)
        self.assertEqual(metrics["deduplicated_query_pairs"], 1)
        rejection = metrics["duplicate_query_rejections"][0]
        self.assertEqual(rejection["primary_slot_id"], "slot-a")
        self.assertEqual(rejection["leaf_claim_id"], "T3_TEMPERATE_RISK")

    def test_same_query_in_different_domain_is_not_reused(self):
        kept, _ = query_utils.deduplicate_query_pairs([
            self.query("slot-a", "T3_LIFESTYLE"),
            self.query("slot-b", "T3_ANNOTATION", domain="annotation"),
        ], 8)
        self.assertEqual(len(kept), 2)

    def test_rewrite_preserves_primary_and_reused_target_leaves(self):
        kept, metrics = query_utils.deduplicate_query_pairs([
            self.query("slot-a", "T3_LIFESTYLE"),
            self.query("slot-b", "T3_TEMPERATE_RISK"),
        ], 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps({
                "iteration": 1,
                "requests": [{
                    "claim_id": "T3_LIFESTYLE",
                    "suggested_queries": [self.query("slot-a", "T3_LIFESTYLE")],
                }],
            }))
            samples = [{"targeted_query_plan": str(path), "requests": []}]
            run_evidence_pipeline.rewrite_targeted_plans_after_dedup(
                samples, kept, metrics["duplicate_query_rejections"], [],
            )
            query = json.loads(path.read_text())["requests"][0]["suggested_queries"][0]
            self.assertEqual(query["target_leaf_claim_ids"], [
                "T3_LIFESTYLE", "T3_TEMPERATE_RISK",
            ])

    def test_explicitly_judged_compatible_evidence_projects_with_retrieval_lineage(self):
        source_leaf = "FuturePhage_GENOMIC_LYSOGENY_MARKERS"
        target_leaf = "FuturePhage_LIFECYCLE_BEHAVIOUR"
        rows = compare_scores.score_leaf_evidence_rows(
            "FuturePhage",
            target_leaf,
            [{
                "candidate_id": "FuturePhage",
                "candidate_name": "FuturePhage",
                "source_candidate_name": "FuturePhage",
                "claim_id": source_leaf,
                "leaf_claim_id": source_leaf,
                "primary_leaf_claim_id": source_leaf,
                "target_leaf_claim_ids": [source_leaf, target_leaf],
                "claim_type": "temperate_lifestyle_risk_absence",
                "evidence_domain": "lysogeny_lifestyle",
                "identity_basis": "exact_natural_candidate",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
                "paper_json_route": "supports_score_claim",
                "judgment_passage": "FuturePhage is obligately lytic.",
                "applicability_judgment_id": "applicability-future-lifecycle",
                "applicability_target_claim_id": target_leaf,
                "applicability_judgment_method": "deterministic",
                "applicability_judgment_status": "resolved",
                "score_effect_scope": "broader_lifestyle_safety_interpretation",
            }],
            claim_spec_row={
                "claim_id": target_leaf,
                "claim_type": "temperate_lifestyle_risk_absence",
                "semantic_domain": "lysogeny_lifestyle",
                "claim_scope": "observed_lifecycle_behavior",
            },
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source_query_leaf_id"], source_leaf)
        self.assertEqual(rows[0]["projected_target_leaf_claim_id"], target_leaf)
        self.assertEqual(
            rows[0]["projection_applicability_judgment_id"],
            "applicability-future-lifecycle",
        )
        self.assertEqual(
            rows[0]["projection_applicability_target_claim_id"],
            target_leaf,
        )

    def test_cross_leaf_projection_fails_closed_without_explicit_applicability(self):
        rows = compare_scores.score_leaf_evidence_rows(
            "FuturePhage",
            "FuturePhage_LIFECYCLE_BEHAVIOUR",
            [{
                "candidate_id": "FuturePhage",
                "candidate_name": "FuturePhage",
                "source_candidate_name": "FuturePhage",
                "claim_id": "FuturePhage_GENOMIC_LYSOGENY_MARKERS",
                "leaf_claim_id": "FuturePhage_GENOMIC_LYSOGENY_MARKERS",
                "target_leaf_claim_ids": [
                    "FuturePhage_GENOMIC_LYSOGENY_MARKERS",
                    "FuturePhage_LIFECYCLE_BEHAVIOUR",
                ],
                "claim_type": "temperate_lifestyle_risk_absence",
                "evidence_domain": "lysogeny_lifestyle",
                "identity_basis": "exact_natural_candidate",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
            }],
            claim_spec_row={
                "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                "semantic_domain": "lysogeny_lifestyle",
                "claim_scope": "observed_lifecycle_behavior",
            },
        )
        self.assertEqual(rows, [])

    def test_cross_leaf_projection_rejects_judgment_for_another_target(self):
        source_leaf = "FuturePhage_GENOMIC_LYSOGENY_MARKERS"
        target_leaf = "FuturePhage_LIFECYCLE_BEHAVIOUR"
        rows = compare_scores.score_leaf_evidence_rows(
            "FuturePhage",
            target_leaf,
            [{
                "candidate_id": "FuturePhage",
                "candidate_name": "FuturePhage",
                "source_candidate_name": "FuturePhage",
                "claim_id": source_leaf,
                "leaf_claim_id": source_leaf,
                "claim_type": "temperate_lifestyle_risk_absence",
                "evidence_domain": "lysogeny_lifestyle",
                "identity_basis": "exact_natural_candidate",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
                "applicability_judgment_id": "applicability-wrong-target",
                "applicability_target_claim_id": "FuturePhage_OTHER_CLAIM",
                "applicability_judgment_method": "deterministic",
                "applicability_judgment_status": "resolved",
                "score_effect_scope": "broader_lifestyle_safety_interpretation",
            }],
            claim_spec_row={
                "claim_id": target_leaf,
                "semantic_domain": "lysogeny_lifestyle",
                "claim_scope": "observed_lifecycle_behavior",
            },
        )
        self.assertEqual(rows, [])

    def test_proof_row_keeps_claim_type_and_renderable_review_passage(self):
        proof = compare_scores.proof_row_from_evidence_item(
            "FuturePhage",
            {
                "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                "claim_type": "lifestyle_safety",
                "claim_checked": "FuturePhage has a lytic lifecycle.",
                "verdict": "partially_supported",
                "paper_json_route": "supports_score_claim",
                "claim_support_quality": "direct_support",
                "claim_relevance": "direct",
                "identity_precision": "exact_candidate",
                "evidence_scope": "sample_specific",
                "source_title": "FuturePhage lifecycle study",
                "snippet": "FuturePhage is a virulent phage.",
                "full_text_review_required": True,
            },
        )
        trigger = compare_scores.manual_review_trigger_from_evidence_item(proof)
        self.assertEqual(proof["claim_type"], "lifestyle_safety")
        self.assertEqual(
            trigger["exact_snippet_or_concise_finding"],
            "FuturePhage is a virulent phage.",
        )
        self.assertTrue(compare_scores.manual_review_trigger_is_renderable(trigger))

    def test_score_parent_topology_keeps_unrelated_parents_separate(self):
        candidate = "FuturePhage"
        genomic_parent = f"{candidate}_GENOMIC_SAFETY_SCORE"
        quality_parent = f"{candidate}_GENOME_QUALITY_SCORE"
        overall_parent = f"{candidate}_PHAGE_QUALITY_SCORE"
        topology = compare_scores.score_parent_topology([
            {
                "claim_id": f"{candidate}_LIFECYCLE_BEHAVIOUR",
                "leaf_claim_id": f"{candidate}_LIFECYCLE_BEHAVIOUR",
                "parent_claim_id": genomic_parent,
                "score_parent_family": "genomic_safety",
                "aggregation_role": "independent_material_claim",
            },
            {
                "claim_id": f"{candidate}_GENOME_QUALITY",
                "leaf_claim_id": f"{candidate}_GENOME_QUALITY",
                "parent_claim_id": quality_parent,
                "score_parent_family": "genome_quality",
                "aggregation_role": "independent_material_claim",
            },
            {
                "claim_id": genomic_parent,
                "aggregation_role": "compound_parent",
                "score_parent_family": "genomic_safety",
                "child_score_parent_ids": [],
            },
            {
                "claim_id": quality_parent,
                "aggregation_role": "compound_parent",
                "score_parent_family": "genome_quality",
                "child_score_parent_ids": [],
            },
            {
                "claim_id": overall_parent,
                "aggregation_role": "compound_parent",
                "score_parent_family": "phage_quality",
                "child_score_parent_ids": [genomic_parent, quality_parent],
            },
        ])
        self.assertEqual(
            topology["parents"][genomic_parent]["expanded_leaf_claim_ids"],
            [f"{candidate}_LIFECYCLE_BEHAVIOUR"],
        )
        self.assertEqual(
            topology["parents"][quality_parent]["expanded_leaf_claim_ids"],
            [f"{candidate}_GENOME_QUALITY"],
        )
        self.assertEqual(
            topology["parents"][overall_parent]["expanded_leaf_claim_ids"],
            [
                f"{candidate}_GENOME_QUALITY",
                f"{candidate}_LIFECYCLE_BEHAVIOUR",
            ],
        )
        self.assertEqual(topology["root_score_parent_ids"], [overall_parent])

    def test_reported_score_parents_preserve_adapter_declared_membership(self):
        candidate = "FuturePhage"
        safety_leaf = f"{candidate}_LIFECYCLE_BEHAVIOUR"
        quality_leaf = f"{candidate}_GENOME_QUALITY"
        safety_parent = f"{candidate}_GENOMIC_SAFETY_SCORE"
        quality_parent = f"{candidate}_GENOME_QUALITY_SCORE"
        contract = {
            "schema_adapter_version": "test",
            "material_claim_specs": [
                {
                    "claim_id": safety_leaf,
                    "parent_claim_id": safety_parent,
                    "semantic_domain": "lysogeny_lifestyle",
                    "claim_direction": "presence",
                    "reported_score_effect": "supports_reported_score",
                    "material_to_score_parent": True,
                    "required_for_positive_validation": True,
                },
                {
                    "claim_id": quality_leaf,
                    "parent_claim_id": quality_parent,
                    "semantic_domain": "genome_quality",
                    "claim_direction": "presence",
                    "reported_score_effect": "supports_reported_score",
                    "material_to_score_parent": True,
                    "required_for_positive_validation": True,
                },
            ],
            "score_parent_claim_specs": [
                {
                    "claim_id": safety_parent,
                    "required_leaf_claim_ids": [safety_leaf],
                },
                {
                    "claim_id": quality_parent,
                    "required_leaf_claim_ids": [quality_leaf],
                },
            ],
            "hard_safety_parent_claim_spec": {
                "required_leaf_claim_ids": [safety_leaf],
            },
        }
        with (
            mock.patch.object(
                compare_scores,
                "claim_spec_contract_from_phage",
                return_value=contract,
            ),
            mock.patch.object(compare_scores, "ranking_separators", return_value=[]),
        ):
            claims = compare_scores.reported_score_claims_from_phage({
                "phage_id": candidate,
            })
        parents = {
            row["claim_id"]: row["required_leaf_claim_ids"]
            for row in claims
            if row.get("aggregation_role") == "compound_parent"
        }
        self.assertEqual(parents[safety_parent], [safety_leaf])
        self.assertEqual(parents[quality_parent], [quality_leaf])

    def test_post_fulltext_manual_review_uses_all_schema_material_leaves(self):
        candidate = "FuturePhage"
        genome_leaf = f"{candidate}_GENOME_QUALITY"
        optional_leaf = f"{candidate}_THERAPEUTIC_READINESS"
        phage = {
            "phage_id": candidate,
            "claim_spec_contract": {
                "schema_adapter_version": "test",
                "material_claim_specs": [{
                    "claim_id": genome_leaf,
                    "semantic_domain": "genome_quality",
                }],
            },
        }
        records = [
            {
                "claim_id": genome_leaf,
                "primary_leaf_claim_id": genome_leaf,
                "terminal_fate": "manual_review",
            },
            {
                "claim_id": optional_leaf,
                "primary_leaf_claim_id": optional_leaf,
                "terminal_fate": "manual_review",
            },
        ]
        self.assertEqual(
            compare_scores.score_critical_post_fulltext_records(records, phage),
            [records[0]],
        )

    def test_candidate_manual_review_state_comes_only_from_canonical_terminal_records(self):
        candidate = "FuturePhage"
        genome_leaf = f"{candidate}_GENOME_QUALITY"
        canonical_id = "canonical-post-fulltext-record"
        canonical_trigger = {
            "evidence_id": canonical_id,
            "candidate": candidate,
            "target_claim": genome_leaf,
            "exact_passage_or_finding": "The complete genome was independently assembled.",
            "identity_applicability_reason": "Exact candidate identity; full text remains unchecked.",
            "required_next_action": "retrieve_or_inspect_full_text",
            "current_status": "manual_review",
        }
        phage = {
            "phage_id": candidate,
            "pipeline_confidence_score": 0.5,
            "claim_spec_contract": {
                "schema_adapter_version": "test",
                "material_claim_specs": [{
                    "claim_id": genome_leaf,
                    "semantic_domain": "genome_quality",
                }],
            },
            "_post_fulltext_records": [{
                "claim_id": genome_leaf,
                "primary_leaf_claim_id": genome_leaf,
                "terminal_fate": "manual_review",
                "evidence_id": canonical_id,
                "manual_review_triggers": [canonical_trigger],
            }],
        }
        external = {
            "status": "weakened",
            "confidence": 0.75,
            "pending_material_review_items": [{
                "evidence_id": "legacy-warning",
                "trigger": {"evidence_id": "legacy-warning"},
            }],
        }
        with (
            mock.patch.object(
                compare_scores,
                "external_score_leaf_validation_for_phage",
                return_value=external,
            ),
            mock.patch.object(
                compare_scores,
                "delfi_database_traceability_from_phage",
                return_value={"status": "partially_traceable", "confidence": 0.5},
            ),
            mock.patch.object(
                compare_scores,
                "confidence_cap_reasons_for_phage",
                return_value=[],
            ),
        ):
            reliability = compare_scores.score_reliability_external(phage)
        self.assertTrue(reliability["manual_review_required"])
        self.assertEqual(reliability["manual_review_evidence_ids"], [canonical_id])
        self.assertEqual(reliability["manual_review_triggers"], [canonical_trigger])
        self.assertEqual(
            reliability["pending_material_review_items"][0]["evidence_id"],
            "legacy-warning",
        )

    def test_manual_review_decision_trace_ignores_legacy_trigger_as_state_owner(self):
        candidate = "FuturePhage"
        leaf = f"{candidate}_GENOME_QUALITY"
        canonical_id = "canonical-post-fulltext-record"
        trace = compare_scores.build_manual_review_decision_trace_artifact({
            "ranked_phages": [{
                "phage_id": candidate,
                "claim_spec_contract": {
                    "material_claim_specs": [{"claim_id": leaf}],
                },
                "score_reliability_external": {
                    "manual_review_required": True,
                },
            }],
            "post_fulltext_candidate_trace": {
                "records": [{
                    "claim_id": leaf,
                    "primary_leaf_claim_id": leaf,
                    "terminal_fate": "manual_review",
                    "evidence_id": canonical_id,
                    "manual_review_triggers": [{
                        "evidence_id": canonical_id,
                        "target_claim": leaf,
                    }],
                }],
            },
            "literature_database_proof_rows": [{
                "candidate_name": candidate,
                "claim_id": leaf,
                "canonical_evidence_id": "legacy-trigger",
                "manual_review_triggered": True,
            }],
        })
        row = trace["candidates"][0]
        self.assertTrue(row["manual_review_required"])
        self.assertEqual(
            [record["evidence_id"] for record in row["canonical_manual_review_records"]],
            [canonical_id],
        )
        self.assertEqual(row["proof_row_triggers"], [])

    @staticmethod
    def database_request(leaf, claim_type="lifestyle_safety", screen=None):
        return {
            "candidate_id": "T3",
            "leaf_claim_id": leaf,
            "claim_id": leaf,
            "claim_type": claim_type,
            "semantic_domain": "lysogeny_lifestyle" if claim_type == "lifestyle_safety" else "amr_virulence",
            "candidate_identity_terms": ["bacteriophage T3", "T3"],
            "independent_sequence_screen": screen or {},
        }

    def test_database_reference_is_fetched_once_and_reused_per_claim(self):
        cache = {}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database, "resolve_accession",
            return_value={"status": "resolved", "accession": "NC_003298.1"},
        ) as resolve, mock.patch.object(
            genome_database, "_ncbi_text", return_value="LOCUS T3\nFEATURES\nORIGIN\n//",
        ) as fetch:
            first = genome_database.execute_database_request(
                self.database_request("T3_LIFESTYLE"), Path(tmp), cache,
            )
            second = genome_database.execute_database_request(
                self.database_request("T3_TEMPERATE_RISK"), Path(tmp), cache,
            )
        self.assertEqual(resolve.call_count, 1)
        self.assertEqual(fetch.call_count, 1)
        self.assertFalse(first["database_cache_reused"])
        self.assertTrue(second["database_cache_reused"])
        self.assertEqual(first["reference_artifact_id"], second["reference_artifact_id"])
        self.assertEqual(second["backend_requests"], [])

    def test_specialized_screen_executes_separately_while_fasta_is_reused(self):
        cache = {}
        screen = {
            "capability_snapshot": {
                "capabilities": {
                    "amr_virulence_screen": {
                        "available": True,
                        "executable": "/mock/amrfinder",
                        "tool_version": "4.2.7",
                        "database": {
                            "path": "/mock/database",
                            "version": "fixture-db",
                            "release_date": "2026-01-01",
                        },
                    },
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database, "resolve_accession",
            return_value={"status": "resolved", "accession": "NC_003298.1"},
        ), mock.patch.object(
            genome_database, "_ncbi_text",
            side_effect=["LOCUS T3\nFEATURES\nORIGIN\n//", ">NC_003298.1\nACGT"],
        ) as fetch, mock.patch.object(
            genome_database, "execute_independent_sequence_screen",
            return_value={"executed": True, "status": "completed", "summary": {}},
        ) as execute_screen:
            genome_database.execute_database_request(
                self.database_request("T3_AMR", "amr_virulence", screen), Path(tmp), cache,
            )
            genome_database.execute_database_request(
                self.database_request("T3_AMR_ABSENCE", "amr_virulence", screen), Path(tmp), cache,
            )
        self.assertEqual(fetch.call_count, 2)  # one GenBank plus one FASTA
        self.assertEqual(execute_screen.call_count, 2)  # claim judgments stay separate

    def test_zero_judgment_allocation_is_repaired_only_when_allowed(self):
        args = SimpleNamespace(
            use_llm_judge=True, use_qwen8_judge=False, disable_llm_judge=False,
            max_live_llm_calls_total=6, max_llm_calls_per_claim=0,
            max_llm_judgments_per_claim=0,
        )
        result = run_evidence_pipeline.ensure_judgment_capacity_for_pending_ambiguity(
            args, [{"state": "unjudged_material_applicability"}],
        )
        self.assertTrue(result["soft_allocation_repaired"])
        self.assertEqual(args.max_llm_calls_per_claim, 1)

        disabled = SimpleNamespace(
            use_llm_judge=False, use_qwen8_judge=False, disable_llm_judge=True,
            max_live_llm_calls_total=0, max_llm_calls_per_claim=0,
            max_llm_judgments_per_claim=0,
        )
        result = run_evidence_pipeline.ensure_judgment_capacity_for_pending_ambiguity(
            disabled, [{"state": "unjudged_material_applicability"}],
        )
        self.assertFalse(result["soft_allocation_repaired"])
        self.assertEqual(disabled.max_llm_calls_per_claim, 0)

    def test_replanner_timeout_disables_later_triage_through_one_service(self):
        self.addCleanup(evidence_audit.reset_llm_run_resource_state)
        self.addCleanup(
            evidence_audit.configure_llm_judge_runtime_limits,
            max_live_calls_total=None,
            max_timeouts=3,
            disable_after_timeout_rate=0.75,
        )
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=10,
            max_timeouts=1,
            disable_after_timeout_rate=1.0,
        )
        evidence_audit.reset_llm_run_resource_state("run-shared-service")
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                outputs_dir=tmp,
                use_qwen8_judge=True,
                llm_judge_model="qwen3:8b",
                refresh_llm_judge_cache=False,
                no_llm_judge_cache=True,
                llm_timeout=1.0,
            )
            request = {
                "claim_id": "FuturePhage_LIFESTYLE",
                "claim_type": "lifestyle_safety",
                "suggested_queries": ["FuturePhage lifecycle"],
            }
            record = {
                "candidate_id": "FuturePhage",
                "triggered_by_claim_id": "FuturePhage_LIFESTYLE",
                "triggered_by_claim_type": "lifestyle_safety",
                "title": "FuturePhage lifecycle",
                "abstract": "Borderline lifecycle context.",
            }
            with mock.patch.object(
                evidence_audit,
                "llm_judge_http_post",
                side_effect=evidence_audit.requests.Timeout("slow model"),
            ) as post:
                replanner = run_evidence_pipeline.call_llm_query_replanner(
                    args,
                    request,
                    "FuturePhage",
                    {"records_found": 0},
                    ["FuturePhage lifecycle study"],
                    1,
                )
                triage = run_evidence_pipeline.call_llm_borderline_triage(args, record)

        self.assertEqual(replanner["status"], "timeout_exhausted")
        self.assertEqual(triage["status"], "skipped_runtime_budget")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(
            evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_live_disabled_reason"],
            "llm_timeout_hard_stop_reached",
        )
        self.assertEqual(
            [event["stage"] for event in evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS],
            ["query_replanner"],
        )

    def test_saved_run_llm_counts_reconstruct_into_one_legacy_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "run_id": "run-5536257cd60b465b898abfda05cf4680",
                "phases": {},
            }))
            (outputs / "pipeline_timing_report.json").write_text(json.dumps({
                "rows": [
                    {"stage": "existing_evidence_audit", "sample": "T7", "llm_judge_calls": 8, "llm_judge_timeouts": 2, "llm_judge_errors": 2},
                    {"stage": "backlog_judgment_audit", "sample": "T7", "llm_judge_calls": 8, "llm_judge_timeouts": 2, "llm_judge_errors": 2},
                    {"stage": "final_validation_audit", "sample": "Phi29", "llm_judge_calls": 8, "llm_judge_timeouts": 1, "llm_judge_errors": 5},
                    {"stage": "final_validation_audit", "sample": "T3", "llm_judge_calls": 3, "llm_judge_timeouts": 3, "llm_judge_errors": 0},
                ],
            }))
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {},
                "llm_screening_events": [],
                "llm_triage_trace": {"summary": {}},
            }
            ledger = compare_scores.build_llm_event_ledger(final)
            final["llm_event_ledger"] = ledger
            final["llm_usage"] = compare_scores.build_llm_usage(final)
            summary = compare_scores.reconcile_llm_usage_with_triage(final)

        self.assertEqual(ledger["source_of_truth"], "legacy_phase_counter_reconstruction")
        self.assertTrue(ledger["legacy_attempt_identity_reconstructed"])
        self.assertEqual(ledger["totals"]["live_attempted"], 27)
        self.assertEqual(ledger["totals"]["timeout"], 8)
        self.assertEqual(ledger["totals"]["failed"], 17)
        self.assertEqual(summary["llm_live_calls_attempted"], 27)
        self.assertEqual(summary["llm_timeout_count"], 8)
        self.assertEqual(summary["llm_error_count"], 9)

    def test_actual_run_attempt_ledger_is_canonical_over_phase_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            events = [
                {
                    "call_id": "run-current:llm-call-000001",
                    "stage": "query_replanner",
                    "claim_id": "FuturePhage_LIFESTYLE",
                    "candidate_id": "FuturePhage",
                    "status": "completed",
                    "response_parsed": True,
                    "technical_failure": False,
                    "timeout": False,
                },
                {
                    "call_id": "run-current:llm-call-000002",
                    "stage": "final_judge",
                    "claim_id": "FuturePhage_LIFESTYLE",
                    "candidate_id": "FuturePhage",
                    "status": "timeout_exhausted",
                    "response_parsed": False,
                    "technical_failure": True,
                    "timeout": True,
                },
            ]
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "run_id": "run-current",
                "phases": {},
                "llm_attempt_ledger": {"events": events},
            }))
            (outputs / "pipeline_timing_report.json").write_text(json.dumps({
                "rows": [{
                    "stage": "legacy",
                    "llm_judge_calls": 99,
                    "llm_judge_timeouts": 99,
                    "llm_judge_errors": 0,
                }],
            }))
            ledger = compare_scores.build_llm_event_ledger({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {},
                "llm_screening_events": [],
            })

        self.assertEqual(ledger["source_of_truth"], "run_scoped_llm_attempt_ledger")
        self.assertFalse(ledger["legacy_attempt_identity_reconstructed"])
        self.assertEqual(ledger["totals"]["live_attempted"], 2)
        self.assertEqual(ledger["totals"]["timeout"], 1)

    def test_domain_registry_resolves_when_optional_resolving_field_is_absent(self):
        candidate = "FuturePhage"
        leaf = f"{candidate}_LIFECYCLE_BEHAVIOUR"
        proof = compare_scores.proof_row_from_evidence_item(candidate, {
            "claim_id": leaf,
            "leaf_claim_id": leaf,
            "claim_type": "lifestyle_safety",
            "claim_checked": f"{candidate} has no known lysogenic cycle.",
            "verdict": "directly_supported",
            "paper_json_route": "supports_score_claim",
            "claim_support_quality": "direct_support",
            "claim_relevance": "direct",
            "identity_precision": "exact_candidate",
            "evidence_scope": "sample_specific",
            "evidence_domain": "lysogeny_lifestyle",
            "source_title": f"{candidate} lifecycle study",
            "snippet_source_type": "abstract",
            "snippet": f"{candidate} is a virulent phage with no known lysogenic cycle.",
            "judgment_passage": f"{candidate} is a virulent phage with no known lysogenic cycle.",
            "strict_evidence_validated": True,
            "applicability_judgment_id": "applicability-future",
            "applicability_target_claim_id": leaf,
            "applicability_judgment_method": "deterministic",
            "applicability_judgment_status": "resolved",
            "score_effect_scope": "observed_lifecycle_behavior_claim",
        })
        route = compare_scores.score_leaf_route(
            candidate,
            leaf,
            [proof],
            [],
            {"target_confidence": 0.9},
            claim_spec_row={
                "claim_id": leaf,
                "claim_type": "temperate_lifestyle_risk_absence",
                "semantic_domain": "lysogeny_lifestyle",
                "claim_scope": "observed_lifecycle_behavior",
                "parent_claim_id": f"{candidate}_GENOMIC_SAFETY_SCORE",
                "score_parent_family": "genomic_safety",
                "material_to_score_parent": True,
                "reported_score_effect": "supports_reported_score",
                "required_evidence_source_types": [
                    "peer_reviewed_literature",
                    "authoritative_genome_annotation_database",
                ],
            },
        )
        self.assertTrue(route["resolving_source_obtained"])
        self.assertIn(
            "exact_natural_lifecycle_literature",
            route["source_types_attempted"],
        )

    def test_exact_reference_lifecycle_finding_satisfies_characterization_contract(self):
        row = {
            "identity_basis": "canonical_reference_accession",
            "evidence_scope": "canonical_reference_entity",
            "canonical_reference_accession": "NC_999999.1",
            "claim_relevance": "direct",
        }

        self.assertTrue(compare_scores.source_type_satisfies_contract(
            "exact_natural_lifecycle_literature",
            row,
            {"exact_phage_experimental_characterization"},
        ))
        self.assertFalse(compare_scores.source_type_satisfies_contract(
            "exact_natural_lifecycle_literature",
            {**row, "identity_basis": "close_relative", "evidence_scope": "related_phage", "canonical_reference_accession": None},
            {"exact_phage_experimental_characterization"},
        ))

    def test_rejected_weak_reference_support_does_not_own_leaf_resolution(self):
        candidate = "FuturePhage"
        leaf = f"{candidate}_LIFECYCLE_BEHAVIOUR"
        proof = compare_scores.proof_row_from_evidence_item(candidate, {
            "claim_id": leaf,
            "leaf_claim_id": leaf,
            "claim_type": "lifestyle_safety",
            "claim_checked": f"{candidate} has no known lysogenic cycle.",
            "verdict": "directly_supported",
            "paper_json_route": "supports_score_claim",
            "claim_support_quality": "direct_support",
            "claim_relevance": "direct",
            "identity_precision": "exact_candidate",
            "identity_basis": "canonical_reference_accession",
            "evidence_scope": "canonical_reference_entity",
            "canonical_reference_accession": "NC_999999.1",
            "evidence_domain": "lysogeny_lifestyle",
            "source_quality_tier": "primary_exact_paper_with_pmid_or_doi",
            "source_title": f"{candidate} lifecycle study",
            "pmid": "99999999",
            "snippet_source_type": "abstract",
            "confidence_in_literature_verdict": 0.95,
            "snippet": f"{candidate} is a virulent phage with no known lysogenic cycle.",
            "judgment_passage": f"{candidate} is a virulent phage with no known lysogenic cycle.",
            "strict_evidence_validated": True,
            "applicability_judgment_id": "applicability-future",
            "applicability_target_claim_id": leaf,
            "applicability_judgment_method": "deterministic",
            "applicability_judgment_status": "resolved",
            "score_effect_scope": "observed_lifecycle_behavior_claim",
        })
        route = compare_scores.score_leaf_route(
            candidate,
            leaf,
            [proof],
            [],
            {"target_confidence": 0.9},
            claim_spec_row={
                "claim_id": leaf,
                "claim_type": "temperate_lifestyle_risk_absence",
                "semantic_domain": "lysogeny_lifestyle",
                "claim_scope": "observed_lifecycle_behavior",
                "parent_claim_id": f"{candidate}_GENOMIC_SAFETY_SCORE",
                "score_parent_family": "genomic_safety",
                "material_to_score_parent": True,
                "reported_score_effect": "supports_reported_score",
                "required_evidence_source_types": ["peer_reviewed_literature"],
                "resolving_evidence_source_types": [
                    "exact_phage_experimental_characterization",
                ],
            },
        )
        canonical = compare_scores.canonical_material_leaf_state(leaf, route, 0.9)

        self.assertEqual(route["status"], "partially_supported")
        self.assertEqual(route["terminal_state"], "pending_replan")
        self.assertEqual(canonical["state"], "pending_automated_action")

    def test_unfinished_review_action_cannot_be_terminal_unresolved(self):
        leaf = "FuturePhage_LIFECYCLE_BEHAVIOUR"
        state = compare_scores.canonical_material_leaf_state(leaf, {
            "candidate_id": "FuturePhage",
            "terminal_state": "weakened",
            "leaf_audits_terminal": True,
            "more_fetching_can_help": False,
            "pending_material_review_items": [{
                "evidence_id": "future-lifecycle-paper",
                "full_text_review_required": True,
            }],
            "evidence_claim_links": [],
        }, 0.9)

        self.assertEqual(state["state"], "pending_automated_action")
        self.assertFalse(state["execution_terminal"])
        self.assertEqual(state["next_action"], "fulltext_retrieval")
        self.assertEqual(state["next_action_state"], "executable_next_action")

    def test_required_database_source_owns_pending_leaf_next_action(self):
        leaf = "FuturePhage_AMR_VIRULENCE"
        state = compare_scores.canonical_material_leaf_state(leaf, {
            "candidate_id": "FuturePhage",
            "terminal_state": "pending_replan",
            "leaf_audits_terminal": False,
            "more_fetching_can_help": True,
            "next_action": "run_bounded_query_replanner",
            "next_required_source_type": "authoritative_genome_annotation_database",
            "required_evidence_source_types": [
                "authoritative_genome_annotation_database",
            ],
            "source_types_attempted": [],
            "evidence_claim_links": [],
        }, 0.9)

        self.assertEqual(state["state"], "pending_automated_action")
        self.assertEqual(state["next_action"], "authoritative_database_lookup")
        self.assertEqual(state["next_action_state"], "executable_next_action")

    def test_deep_profile_enables_bounded_judgment_and_triage_by_default(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--speed-profile", "deep",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        self.assertTrue(args.use_qwen8_judge)
        self.assertTrue(args.llm_triage_enabled)
        self.assertTrue(args.llm_query_replanner_enabled)
        self.assertGreater(args.max_llm_judgments_per_claim, 0)

    def test_explicit_deterministic_deep_profile_keeps_all_llm_work_disabled(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--speed-profile", "deep",
            "--disable-llm-judge",
            "--disable-llm-borderline-triage",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        self.assertFalse(args.use_llm_judge)
        self.assertFalse(args.use_qwen8_judge)
        self.assertFalse(args.llm_triage_enabled)
        self.assertFalse(args.llm_query_replanner_enabled)
        self.assertEqual(args.max_live_llm_calls_total, 0)
        self.assertEqual(args.max_llm_judgments_per_claim, 0)
        self.assertEqual(
            args.resolved_resource_policy["global_hard_guards"]["live_llm_calls"],
            0,
        )

    def test_literature_90_profile_enables_judgment_without_deep_speed(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--precision-profile", "literature-90",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        self.assertTrue(args.use_qwen8_judge)
        self.assertTrue(args.llm_triage_enabled)
        self.assertFalse(args.include_optional_separator_evidence)
        optional = run_evidence_pipeline.apply_runtime_fetch_policy(
            args,
            {
                "claim_id": "FuturePhage_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "optional_separator": True,
            },
        )
        self.assertFalse(optional["explicit_user_requested"])
        self.assertFalse(optional["fetch_allowed"])
        self.assertEqual(
            optional["fetch_exclusion_reason"],
            "optional_separator_gap_requires_include_optional_separator_evidence",
        )

    def test_optional_separator_work_requires_its_explicit_flag(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--precision-profile", "literature-90",
            "--include-optional-separator-evidence",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        optional = run_evidence_pipeline.apply_runtime_fetch_policy(
            args,
            {
                "claim_id": "FuturePhage_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "optional_separator": True,
            },
        )
        self.assertTrue(args.include_optional_separator_evidence)
        self.assertTrue(optional["explicit_user_requested"])

    def test_optional_llm_categories_have_zero_capacity_without_opt_in(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--fetch-missing-ranking-critical",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.llm_judge_max_candidates_host, 0)
        self.assertEqual(args.llm_judge_max_candidates_therapy, 0)
        self.assertEqual(args.llm_judge_max_candidates_ranking, 0)

        explicit = run_evidence_pipeline.build_parser().parse_args([
            "--llm-judge-max-candidates-host", "2",
        ])
        run_evidence_pipeline.apply_pipeline_mode(explicit)
        self.assertEqual(explicit.llm_judge_max_candidates_host, 2)
        self.assertEqual(explicit.llm_judge_max_candidates_therapy, 0)

    def test_force_fetch_and_broad_profile_do_not_imply_optional_separators(self):
        for argv in (
            ["--force-literature-fetch"],
            ["--run-profile", "full-phage-literature-profile"],
        ):
            with self.subTest(argv=argv):
                args = run_evidence_pipeline.build_parser().parse_args(argv)
                run_evidence_pipeline.apply_pipeline_mode(args)
                self.assertFalse(args.include_optional_separator_evidence)

    def test_technical_material_claims_route_only_to_authoritative_database(self):
        request = {
            "claim_id": "FuturePhage_GENOME_QUALITY",
            "leaf_claim_id": "FuturePhage_GENOME_QUALITY",
            "claim_type": "genome_quality",
            "semantic_domain": "genome_quality",
            "request_type": "fetchable_literature_gap",
            "required_leaf_execution": True,
            "database_evidence_required": True,
            "priority": "high",
            "suggested_queries": [{"query": "FuturePhage genome quality"}],
        }
        self.assertEqual(
            run_evidence_pipeline.required_route_for_request(request),
            "external_database_route",
        )
        annotated = run_evidence_pipeline.annotate_request_fetchability(
            "FuturePhage",
            request,
        )
        self.assertEqual(
            annotated["required_evidence_route"],
            "external_database_route",
        )
        self.assertFalse(annotated["fetch_allowed"])

    def test_unresolved_technical_route_names_still_required_resolving_source(self):
        leaf = "FuturePhage_GENOME_QUALITY"
        route = compare_scores.score_leaf_route(
            "FuturePhage",
            leaf,
            [],
            [{
                "leaf_claim_id": leaf,
                "scope": "current_run",
                "state": "executed",
                "executed": True,
                "action_type": "authoritative_database_lookup",
                "action_result_trace": [{
                    "source_type": "authoritative_genome_annotation_database",
                    "result_status": "no_records",
                }],
                "query_iteration": 1,
            }],
            {},
            claim_spec_row={
                "claim_id": leaf,
                "claim_type": "genome_quality",
                "semantic_domain": "genome_quality",
                "required_evidence_source_types": [
                    "authoritative_external_database_record",
                    "published_genome_annotation",
                ],
                "resolving_evidence_source_types": [
                    "authoritative_external_database_record",
                    "published_genome_annotation",
                ],
            },
        )
        self.assertFalse(route["resolving_source_obtained"])
        self.assertFalse(route["target_reachable_under_current_plan"])
        self.assertEqual(
            route["next_required_source_type"],
            "authoritative_external_database_record",
        )

    def test_skipped_optional_route_has_visible_zero_capacity_budget_entry(self):
        leaf = "FuturePhage_THERAPEUTIC_READINESS"
        entries = compare_scores.build_canonical_budget_ledger(
            [],
            [{
                "slot_id": "optional-slot",
                "claim_id": leaf,
                "leaf_claim_id": leaf,
                "candidate_id": "FuturePhage",
                "state": "skipped",
                "skip_reason": "optional_separator_not_requested",
            }],
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["claim_or_leaf_id"], leaf)
        self.assertEqual(entries[0]["base_slots_granted"], 0)
        self.assertEqual(entries[0]["logical_queries_executed"], 0)
        self.assertEqual(entries[0]["backend_requests_executed"], 0)
        self.assertTrue(entries[0]["within_budget"])


if __name__ == "__main__":
    unittest.main()
