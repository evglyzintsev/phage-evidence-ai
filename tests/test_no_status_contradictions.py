import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
import compare_scores  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class NoStatusContradictionsTests(unittest.TestCase):
    def test_operation_success_without_execution_is_rejected(self):
        operation = {
            "operation_id": "llm_finalist_judge",
            "requested": True,
            "planned": True,
            "executed": False,
            "succeeded": True,
            "achieved_target": False,
            "skipped_reason": "no_valid_finalists",
            "failure_reason": None,
            "actuals": {},
        }
        errors = []

        verify_audit_integrity.verify_operation_execution_ledger(
            {"operations": [operation]},
            {"operation_execution_ledger": {"operations": [operation]}},
            "## Honesty-First Status\n",
            errors,
        )

        self.assertTrue(any("success is inferred without execution" in error for error in errors))

    def test_stale_markdown_operation_status_is_rejected(self):
        def mutate_markdown(markdown):
            return markdown.replace(
                "- **Requested targets not achieved:** structured_provenance_audit, report_generation.",
                "- **Requested targets not achieved:** strict_verification.",
            )

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                markdown_mutator=mutate_markdown,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any(
            "Markdown Requested targets not achieved contradicts operation execution ledger" in error
            for error in errors
        ))

    def test_unresolved_tie_cannot_populate_validated_group_ranking(self):
        report = {
            "ranking_validation": {
                "exact_reported_ranking_validated": False,
                "soft_tie_groups": [["T3", "T7"]],
                "validated_group_ranking": "T3 / T7",
            },
        }
        errors = []

        verify_audit_integrity.verify_markdown_ranking_strength(
            report,
            "No justified exact ordering was established",
            {"relations": []},
            errors,
        )

        self.assertTrue(any("validated group ranking for unresolved-order groups" in error for error in errors))

    def test_failed_search_is_not_reported_as_exhausted(self):
        final = {
            "unsupported_claim_routes": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "search_attempted": True,
                "audit_attempted": True,
                "failure_reason": "backend timeout",
            }],
            "evidence_improvement_ledger": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "confidence_after_improvement": 0.2,
                "target_confidence": 0.9,
                "queries_attempted": [{"status": "error"}],
            }],
            "product_evidence_acquisition_plan": [],
        }

        state = compare_scores.build_claim_execution_states(final)["claims"][0]

        self.assertEqual(state["claim_execution_state"], "failed")
        self.assertEqual(state["claim_route_state"]["literature_state"], "failed")
        self.assertEqual(final["evidence_improvement_ledger"][0]["improvement_status"], "attempted_failed")

    def test_matching_host_domain_cannot_be_rejected_as_domain_mismatch(self):
        row = {
            "claim_id": "T3_ANNOTATION_COMPLETENESS",
            "claim_type": "genome_quality",
            "evidence_domain": "host_range",
            "claim_relevance": "context_only",
            "verdict": "not_validated",
            "evidence_rejection_reasons": ["domain_mismatch:host_range"],
            "identity_precision": "exact_candidate",
        }

        reasons = compare_scores.section_rejection_reasons(row, "T3 host evidence")

        self.assertNotIn("wrong_claim_domain", reasons)
        self.assertNotIn("domain_mismatch:host_range", reasons)
        self.assertIn("wrong_claim_type", reasons)

    def test_strict_verifier_rejects_matching_domain_mismatch_label(self):
        def mutate_report(report):
            report["section_rejected_context_evidence_rows"] = [{
                "claim_id": "T3_HOST_EVIDENCE",
                "attempted_section": "T3 host evidence",
                "actual_evidence_domain": "host_range",
                "required_section_domain": "host_range",
                "rejection_reason": "wrong_claim_domain; domain_mismatch:host_range",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("matching evidence/section domain" in error for error in errors))

    def test_accession_free_canonical_reference_keeps_name_only_score_scope(self):
        phages = [{
            "phage_id": "T3",
            "input_files": {"score_file": "reports/T3_score.json"},
        }]

        contract = compare_scores.build_candidate_identity_contract_artifact(phages)
        row = contract["candidates"][0]

        self.assertEqual(row["canonical_name"], "Enterobacteria phage T3")
        self.assertEqual(row["candidate_identity_confidence"], 0.95)
        self.assertEqual(row["canonical_reference_accessions"], ["NC_003298.1"])
        self.assertFalse(row["exact_delfi_input_identity_proven"])
        self.assertIsNone(row["exact_delfi_input_hash"])
        self.assertFalse(row["accession_required_for_every_paper"])
        self.assertEqual(
            row["exact_canonical_name_route"],
            "canonical_reference_database_retrieval_with_isolate_scope_limit",
        )
        self.assertLessEqual(row["exact_canonical_name_confidence_cap"], 0.75)
        self.assertEqual(row["input_identity_precision"], "exact_canonical_name")
        self.assertEqual(row["input_identity_tier"], "validated_alias")
        self.assertIsNone(row["accession"])
        self.assertEqual(row["reference_accession_for_database_retrieval"], "NC_003298.1")
        self.assertIn(
            "does not prove",
            row["reference_identity_resolution"]["scope_limitation"],
        )
        self.assertEqual(
            contract["identity_tiers"],
            [
                "exact_natural_candidate", "exact_engineered_derivative", "validated_alias",
                "related_phage", "host_bacterium", "tool_or_component", "unresolved_identity",
            ],
        )

    def test_claim_route_states_separate_provenance_literature_and_pairwise_work(self):
        summary = {}
        final = {
            "evidence_improvement_run_summary": summary,
            "product_evidence_acquisition_plan": [],
            "product_validation_summary": [],
            "evidence_improvement_ledger": [
                {
                    "claim_id": "T7 score reliability",
                    "confidence_after_improvement": 0.63,
                    "target_confidence": 0.9,
                    "improvement_status": "skipped_requires_structured_provenance",
                },
                {
                    "claim_id": "T7 / T3 exact order",
                    "confidence_after_improvement": 0.25,
                    "target_confidence": 0.9,
                    "improvement_status": "skipped_soft_tie_exact_order_not_targeted",
                },
            ],
            "unsupported_claim_routes": [
                {
                    "claim_id": "T7 score reliability",
                    "missing_evidence_route": "structured_provenance_search",
                    "audit_attempted": True,
                    "search_attempted": False,
                    "final_state": "structured_provenance_missing_after_artifact_search",
                    "stopping_reason": "structured_provenance_missing_after_artifact_search",
                },
                {
                    "claim_id": "T7 / T3 exact order",
                    "missing_evidence_route": "assay_required_external",
                    "audit_attempted": True,
                    "search_attempted": False,
                    "final_state": "external_assay_required",
                    "stopping_reason": "external_assay_required",
                },
            ],
        }

        artifact = compare_scores.build_claim_execution_states(final)
        rows = {row["claim_id"]: row for row in artifact["claims"]}

        self.assertEqual(
            rows["T7 score reliability"]["claim_route_state"],
            {"literature_state": "skipped", "provenance_state": "exhausted", "pairwise_state": "not_planned"},
        )
        self.assertEqual(
            rows["T7 / T3 exact order"]["claim_route_state"],
            {"literature_state": "skipped", "provenance_state": "not_planned", "pairwise_state": "exhausted"},
        )
        self.assertEqual(summary["claims_targeted"], 1)
        self.assertEqual(summary["attempted_claim_ids"], ["T7 score reliability"])
        self.assertEqual(summary["pairwise_claims_targeted"], 1)
        self.assertEqual(final["evidence_improvement_ledger"][1]["improvement_status"], "attempted_exhausted")
        provenance = rows["T7 score reliability"]["routes"]["provenance"]
        self.assertEqual(
            set(provenance),
            {"route_name", "requested", "planned", "executed", "succeeded", "target_achieved", "terminal_state", "stop_reason", "evidence_ids"},
        )
        self.assertTrue(provenance["executed"])
        self.assertTrue(provenance["succeeded"])
        self.assertFalse(provenance["target_achieved"])

    def test_score_and_optional_routes_have_separate_acquisition_plans(self):
        rows = [
            {
                "claim_or_relation": "T7 score reliability",
                "evidence_maturity": "research_needed",
                "ranking_critical": True,
                "customer_grade": False,
                "next_evidence_needed": [
                    {"evidence_type": "database_provenance", "would_change_decision": True},
                    {"evidence_type": "host_range_or_EOP", "would_change_decision": True},
                ],
            },
            {
                "claim_or_relation": "T7 host evidence",
                "evidence_maturity": "research_needed",
                "ranking_critical": False,
                "customer_grade": False,
                "next_evidence_needed": [{"evidence_type": "host_range_or_EOP", "would_change_decision": True}],
            },
        ]

        plan = compare_scores.build_product_evidence_acquisition_plan(rows)

        self.assertEqual([(row["claim_id"], row["route_name"]) for row in plan], [
            ("T7 score reliability", "provenance"),
            ("T7 host evidence", "literature"),
        ])
        self.assertTrue(plan[1]["optional_separator"])
        self.assertFalse(plan[1]["should_attempt_improvement"])

    def test_query_accounting_counts_two_backends_as_one_logical_strategy(self):
        final = {
            "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
            "evidence_improvement_ledger": [{
                "claim_id": "T7 host evidence",
                "queries_attempted": [
                    {"query": "T7 host range", "query_hash": "same", "query_id": "epmc", "source": "Europe PMC"},
                    {"query": "T7 host range", "query_hash": "same", "query_id": "pubmed", "source": "PubMed"},
                ],
            }],
        }

        accounting = compare_scores.build_query_budget_accounting(final)

        self.assertEqual(accounting["total_logical_queries"], 1)
        self.assertEqual(accounting["total_backend_calls"], 2)
        self.assertEqual(accounting["iterations"][0]["logical_query_count"], 1)
        self.assertEqual(accounting["iterations"][0]["backend_call_count"], 2)

        accounting["iterations"][0]["backend_requests"][0]["logical_query_id"] = "missing-logical-id"
        errors = []
        verify_audit_integrity.verify_query_budget_accounting(
            accounting,
            {"evidence_improvement_run_summary": {
                "query_iterations": 1,
                "total_logical_queries": 1,
                "total_backend_calls": 2,
            }, "query_budget_accounting": accounting},
            errors,
        )
        self.assertTrue(any("not linked to a logical query" in error for error in errors))

    def test_early_query_exhaustion_without_terminal_rule_fails(self):
        iterative_trace = {
            "enabled": True,
            "bounds": {
                "max_fetch_iterations_per_claim": 2,
                "max_queries_per_iteration": 2,
                "max_records_per_iteration": 5,
                "max_fulltexts_per_claim": 1,
                "max_live_llm_per_claim": 1,
            },
            "iterations": [{
                "claim_id": "T7 host evidence",
                "query_id": "q1",
                "iteration_number": 1,
                "query": "T7 host range",
                "query_reason": "exact_candidate_domain_query",
                "refinement_trigger": "initial_query",
                "query_diff_reason": "initial exact-candidate/domain strategy",
                "records_found": 1,
                "records_after_identity_filter": 1,
                "records_after_domain_filter": 1,
                "records_after_directness_filter": 0,
                "rejection_reason_counts": {},
                "refined_next_query": False,
                "confidence_before": 0.2,
                "confidence_after": 0.2,
                "stop_reason": "query_budget_exhausted",
            }],
        }
        report = {"evidence_improvement_ledger": [{
            "claim_id": "T7 host evidence",
            "literature_target_attempted": True,
            "improvement_status": "attempted_exhausted",
            "confidence_after_improvement": 0.2,
            "target_confidence": 0.9,
        }]}
        errors = []

        verify_audit_integrity.verify_iterative_fetch_trace(
            iterative_trace,
            {"precision_profile": "literature-90", "literature_target_attempted": True},
            report,
            errors,
        )

        self.assertTrue(any("before configured iterations" in error for error in errors))

    def test_direct_triage_candidate_only_becomes_finalist_after_reaudit(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"llm_borderline_triage": {
                    "iteration": 1,
                    "llm_triage_enabled": True,
                    "llm_triage_candidates": 1,
                    "llm_triage_calls_planned": 1,
                    "llm_triage_calls_attempted": 1,
                    "llm_triage_to_finalist": 0,
                    "llm_triage_to_automated_terminal": 0,
                    "llm_triage_to_rejected": 0,
                    "llm_triage_skip_reason": None,
                    "items": [{
                        "claim_id": "T7_HOST_EVIDENCE",
                        "evidence_id": "triage-1",
                        "title": "T7 host range",
                        "source": "PubMed",
                        "deterministic_prefilter_reason": "passed cheap gates",
                        "ambiguity_type": "exact_canonical_name_ambiguity",
                        "excerpt_used": "host range assay",
                        "llm_triage_decision": "accepted_resolving_evidence",
                        "llm_triage_reason": "possibly direct",
                        "route_after_triage": "candidate_for_reaudit",
                        "terminal_result": None,
                        "final_route": "candidate_for_reaudit",
                        "requires_deterministic_reaudit": True,
                        "confidence_delta_allowed": False,
                        "llm_status": "ok",
                        "live_call_attempted": True,
                    }],
                }},
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"llm_live_calls_attempted": 0},
                "post_fulltext_candidate_trace": {"records": [{
                    "claim_id": "T7_HOST_EVIDENCE",
                    "evidence_id": "reaudit-1",
                    "title": "T7 host range",
                    "final_route": "resolving_evidence",
                    "exact_rejection_reason": None,
                    "final_rejection_reason": None,
                }]},
            }
            trace = compare_scores.build_llm_triage_trace_artifact(final)

        item = trace["items"][0]
        self.assertEqual(item["route_after_triage"], "candidate_for_reaudit")
        self.assertEqual(item["terminal_result"], "accepted_resolving_evidence")
        self.assertEqual(item["final_route"], "accepted_resolving_evidence")
        self.assertEqual(trace["summary"]["llm_triage_to_finalist"], 1)
        self.assertEqual(trace["summary"]["llm_total_live_calls_attempted"], 1)

    def test_literature_search_does_not_imply_a_structured_or_pairwise_audit(self):
        final = {
            "evidence_improvement_ledger": [{
                "claim_id": "T7 host evidence",
                "improvement_status": "attempted_exhausted",
                "confidence_after_improvement": 0.2,
                "target_confidence": 0.9,
                "queries_attempted": [{"query": "T7 host range", "status": "exhausted"}],
            }],
            "unsupported_claim_routes": [{
                "claim_id": "T7 host evidence",
                "search_attempted": True,
                "audit_attempted": True,
                "final_state": "bounded_literature_exhausted",
                "stopping_reason": "query_budget_exhausted",
            }],
            "product_evidence_acquisition_plan": [],
        }

        state = compare_scores.build_claim_execution_states(final)["claims"][0]

        self.assertTrue(state["search_attempted"])
        self.assertFalse(state["structured_provenance_audit_attempted"])
        self.assertFalse(state["pairwise_audit_attempted"])
        self.assertFalse(state["audit_attempted"])
        self.assertEqual(final["evidence_improvement_ledger"][0]["audit_attempted"], False)
        self.assertEqual(final["unsupported_claim_routes"][0]["audit_attempted"], False)

    def test_nonterminal_triage_candidate_and_no_candidate_skip_reason_fail_verification(self):
        def mutate_artifacts(artifacts):
            trace = artifacts["llm_triage_trace"]
            trace["summary"].update({
                "llm_triage_enabled": True,
                "llm_triage_candidates": 1,
                "llm_triage_calls_planned": 1,
                "llm_triage_calls_attempted": 1,
                "llm_triage_live_calls_attempted": 1,
                "llm_final_judge_live_calls_attempted": 0,
                "llm_total_live_calls_attempted": 0,
                "llm_triage_to_finalist": 1,
                "llm_triage_skip_reason": "no_borderline_directness_candidates",
            })
            trace["items"] = [{
                "claim_id": "T7_HOST_EVIDENCE",
                "evidence_id": "triage-1",
                "title": "T7 host range",
                "source": "PubMed",
                "deterministic_prefilter_reason": "passed cheap gates",
                "ambiguity_type": "exact_canonical_name_ambiguity",
                "excerpt_used": "host range assay",
                "llm_triage_decision": "direct_candidate",
                "llm_triage_reason": "possibly direct",
                "route_after_triage": "candidate_for_reaudit",
                "terminal_result": None,
                "terminal_reason": None,
                "final_route": "candidate_for_reaudit",
                "deterministic_reaudit_evidence_id": None,
                "requires_deterministic_reaudit": True,
                "confidence_delta_allowed": False,
                "confidence_delta": 0.0,
                "llm_status": "ok",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("lacks a terminal re-audit result" in error for error in errors))
        self.assertTrue(any("calls occurred while skip_reason says no triage candidates" in error for error in errors))
        self.assertTrue(any("conflicts with terminal finalist count" in error for error in errors))
        self.assertTrue(any("LLM total live-call count does not reconcile" in error for error in errors))

    def test_identity_tier_blocks_engineered_t7_host_validation_and_bounds_t3_blood_persistence(self):
        engineered = {
            "candidate_name": "T7",
            "claim_id": "T7_HOST_EVIDENCE",
            "identity_basis": "engineered_or_recombinant_derivative",
            "identity_precision": "engineered_derivative",
        }
        self.assertEqual(compare_scores.canonical_identity_tier(
            engineered["identity_basis"], engineered["identity_precision"]
        ), "exact_engineered_derivative")
        blood = compare_scores.proof_row_from_evidence_item("T3", {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "source_title": "High murine blood persistence of phage T3",
            "identity_precision": "exact_candidate",
            "claim_relevance": "context_only",
            "verdict": "context_only",
        })
        self.assertEqual(blood["evidence_domain"], "therapeutic_pharmacokinetics")
        self.assertEqual(blood["therapeutic_dimension"], "blood_persistence_pharmacokinetics")

    def test_exact_order_cannot_be_skipped_and_pairwise_attempted(self):
        artifact = {
            "claims": [{
                "claim_id": "T7 / T3 exact order",
                "claim_execution_state": "exhausted",
                "claim_route_state": {"literature_state": "skipped", "provenance_state": "not_planned", "pairwise_state": "exhausted"},
                "execution_attempted": True,
                "skipped": False,
            }],
            "unique_attempted_claim_ids": [],
        }
        report = {
            "evidence_improvement_run_summary": {"claims_targeted": 0, "attempted_claim_ids": []},
            "evidence_improvement_ledger": [{
                "claim_id": "T7 / T3 exact order",
                "claim_execution_state": "exhausted",
                "claim_route_state": artifact["claims"][0]["claim_route_state"],
                "improvement_status": "skipped_soft_tie_exact_order_not_targeted",
            }],
            "unsupported_claim_routes": [],
            "claim_execution_states": artifact,
        }
        errors = []

        verify_audit_integrity.verify_claim_execution_states(
            artifact,
            report,
            "Execution state Literature state Provenance state Pairwise state",
            errors,
        )

        self.assertTrue(any("exact-order pairwise route is both" in error for error in errors))

    def test_poor_recall_warning_threshold_is_fail_closed(self):
        logical_ids = [f"logical-{index}" for index in range(10)]
        backend_ids = [f"backend-{index}" for index in range(20)]
        accounting = {
            "max_logical_queries_per_claim_per_iteration": 10,
            "max_backend_calls_per_logical_query": 2,
            "iterations": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "iteration_number": 1,
                "logical_query_ids": logical_ids,
                "logical_queries": [f"query {index}" for index in range(10)],
                "logical_query_count": 10,
                "backend_call_ids": backend_ids,
                "backend_call_count": 20,
                "within_budget": True,
            }],
            "total_iterations": 1,
            "total_logical_queries": 10,
            "total_backend_calls": 20,
            "logical_queries_generated": 10,
            "backend_requests_executed": 20,
            "unique_query_variants": 10,
            "duplicate_query_variants": 0,
            "budget_violation_count": 0,
            "poor_recall_warning": {"triggered": False, "unique_records": 5, "identity_survivors": 0},
        }
        report = {
            "evidence_improvement_run_summary": {"query_iterations": 1, "total_logical_queries": 10, "total_backend_calls": 20},
            "query_budget_accounting": accounting,
        }
        errors = []

        verify_audit_integrity.verify_query_budget_accounting(accounting, report, errors)

        self.assertTrue(any("poor-recall warning" in error for error in errors))

    def test_canonical_query_records_aggregate_all_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {
                    "logical_queries_generated": 12,
                    "unique_query_variants": 12,
                    "duplicate_query_variants": 0,
                }
            }), encoding="utf-8")
            claims = []
            for claim_index in range(6):
                queries = []
                for iteration in range(1, 3):
                    for query_index in range(2):
                        logical_id = f"logical-{claim_index}-{iteration}-{query_index}"
                        query_text = f"candidate {claim_index} iteration {iteration} query {query_index}"
                        for backend in ("Europe PMC", "PubMed"):
                            queries.append({
                                "query_id": f"backend-{logical_id}-{backend}",
                                "logical_query_id": logical_id,
                                "logical_query_text": query_text,
                                "query_hash": f"{logical_id}-{backend}",
                                "query": query_text,
                                "query_iteration": iteration,
                                "source": backend,
                                "planned": True,
                                "executed": True,
                                "query_diff_reason": "broadened exact-candidate terminology" if iteration == 2 else None,
                                "refinement_trigger": "no direct candidate after prior iteration" if iteration == 2 else None,
                            })
                claims.append({"claim_id": f"CLAIM_{claim_index}", "queries_attempted": queries})
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
                "evidence_improvement_ledger": claims,
            }

            accounting = compare_scores.build_query_budget_accounting(final)
            errors = []
            verify_audit_integrity.verify_query_budget_accounting(
                accounting,
                {
                    "evidence_improvement_run_summary": {
                        "query_iterations": accounting["total_iterations"],
                        "total_logical_queries": accounting["total_logical_queries"],
                        "total_backend_calls": accounting["total_backend_calls"],
                    },
                    "query_budget_accounting": accounting,
                },
                errors,
            )

        self.assertEqual(accounting["logical_queries_generated"], 24)
        self.assertEqual(accounting["logical_queries_executed"], 24)
        self.assertEqual(accounting["total_logical_queries"], 24)
        self.assertEqual(accounting["unique_query_variants"], 24)
        self.assertEqual(accounting["duplicate_query_variants"], 0)
        self.assertEqual(accounting["backend_requests_executed"], 48)
        self.assertEqual(len(accounting["logical_query_records"]), 24)
        self.assertEqual(errors, [])

    def test_routing_integrity_failure_caps_soft_tie_at_point_six(self):
        final = {
            "ranked_phages": [{"phage_id": "T3"}, {"phage_id": "T7"}],
            "pairwise_ranking_matrix": [{"pair": ["T3", "T7"], "confidence_in_soft_tie": 0.85}],
            "section_rejected_context_evidence_rows": [{
                "claim_id": "T3_HOST_EVIDENCE",
                "attempted_section": "T3 host evidence",
                "actual_evidence_domain": "host_range",
                "required_section_domain": "host_range",
                "rejection_reason": "wrong_claim_domain; domain_mismatch:host_range",
            }],
            "candidate_identity_contract": {
                "candidates": [{"candidate": "T3"}, {"candidate": "T7"}],
            },
            "post_fulltext_candidate_trace": {"records": []},
            "evidence_improvement_run_summary": {"records_selected_for_pdf": 0},
        }

        integrity = compare_scores.apply_routing_integrity_fail_closed(final)

        self.assertFalse(integrity["passed"])
        self.assertEqual(final["pairwise_ranking_matrix"][0]["confidence_in_soft_tie"], 0.60)

    def test_attempted_exhausted_cannot_claim_not_attempted_reason(self):
        def mutate(report):
            row = report["evidence_improvement_ledger"][0]
            row["improvement_status"] = "attempted_optional_separator_exhausted"
            row["confidence_before_improvement"] = 0.4
            row["confidence_after_improvement"] = 0.4
            row["why_target_not_reached"] = ["not_attempted because no query was run"]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("contradicts not_attempted reason" in error for error in errors))

    def test_claim_execution_state_cannot_be_attempted_and_skipped(self):
        def mutate_artifacts(artifacts):
            state = artifacts["claim_execution_states"]["claims"][0]
            state["execution_attempted"] = True
            state["skipped"] = True

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp), artifact_mutator=mutate_artifacts
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("both attempted and skipped" in error for error in errors))

    def test_claims_targeted_must_equal_unique_attempted_claim_ids(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"]["claims_targeted"] = 2

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp), report_mutator=mutate_report
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("claims_targeted does not equal" in error for error in errors))

    def test_query_budget_overflow_fails_integrity(self):
        def mutate_artifacts(artifacts):
            accounting = artifacts["query_budget_accounting"]
            row = accounting["iterations"][0]
            row["logical_query_ids"] = ["logical-q1", "logical-q2", "logical-q3"]
            row["logical_queries"] = ["q1", "q2", "q3"]
            row["logical_query_count"] = 3

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp), artifact_mutator=mutate_artifacts
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("exceeds max_queries_per_iteration" in error for error in errors))

    def test_confidence_component_trace_must_cover_every_report_value(self):
        def mutate_artifacts(artifacts):
            artifacts["confidence_component_trace"]["confidence_values"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp), artifact_mutator=mutate_artifacts
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("numeric confidence value lacks component calculation trace" in error for error in errors))

    def test_literature_attempt_requires_effective_precision_and_source(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["literature_target_attempted"] = True
            summary["effective_precision_profile"] = "standard"
            summary["attempt_literature_90_for_targetable_claims"] = False
            summary.pop("literature_attempt_source", None)
            summary.pop("literature_90_attempt_source", None)

        def mutate_artifacts(artifacts):
            trace = artifacts["literature_target_trace"]
            trace["literature_target_attempted"] = True
            claim = trace["claims"][0]
            claim.update({
                "literature_target_attempted": True,
                "literature_target_achieved": False,
                "why_90_not_reached": ["bounded_search_exhausted"],
                "records_found": 1,
                "after_identity_filter": 0,
                "after_domain_filter": 0,
                "after_directness_filter": 0,
                "finalist_records": 0,
            })

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("effective_precision_profile is plain standard" in error for error in errors))
        self.assertTrue(any("without literature_attempt_source" in error for error in errors))

    def test_mixed_fresh_run_cannot_use_reused_only_summary_wording(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["run_evidence_mode"] = "mixed"
            summary["fresh_query_count"] = 1
            report["user_test_summary"]["red_flags"].append({
                "flag": "reused_cached_evidence_only",
                "message": "This report uses reused/cached evidence artifacts only.",
            })

        def mutate_markdown(markdown):
            return markdown.replace(
                "## User/Test Summary\n",
                "## User/Test Summary\n\nThis report uses reused/cached evidence artifacts only.\n",
            )

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                markdown_mutator=mutate_markdown,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("reused-only wording" in error for error in errors))
        self.assertTrue(any("omits mixed fresh + reused" in error for error in errors))

    def test_fresh_records_require_complete_fate_accounting(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"]["fresh_record_count"] = 4

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("fresh record fate fields are missing" in error for error in errors))

    def test_pdf_download_with_zero_directness_candidates_fails(self):
        runtime = {
            "total_runtime_seconds": 20.0,
            "wall_clock_runtime_seconds": 20.0,
            "pipeline_runtime_seconds": 20.0,
            "evidence_improvement_runtime_seconds": 10.0,
            "llm_success_runtime_seconds": 0.0,
            "llm_failed_runtime_seconds": 0.0,
            "llm_timeout_runtime_seconds": 0.0,
            "average_llm_call_seconds": 0.0,
            "timeout_stop_triggered": False,
            "counters": {
                "records_after_directness_prefilter": 0,
                "pdfs_downloaded": 1,
                "fulltexts_downloaded": 1,
            },
        }
        summary = {"total_runtime_seconds": 20.0}
        errors = []

        verify_audit_integrity.verify_runtime_profile(runtime, summary, errors)

        self.assertTrue(any("zero directness candidates" in error for error in errors))

    def test_fake_even_per_claim_runtime_fails_strict_profile(self):
        runtime = {
            "total_runtime_seconds": 70.0,
            "wall_clock_runtime_seconds": 70.0,
            "pipeline_runtime_seconds": 70.0,
            "evidence_improvement_runtime_seconds": 60.0,
            "llm_success_runtime_seconds": 0.0,
            "llm_failed_runtime_seconds": 0.0,
            "llm_timeout_runtime_seconds": 0.0,
            "average_llm_call_seconds": 0.0,
            "timeout_stop_triggered": False,
            "per_claim_runtime": {
                "T7 host evidence": {
                    "runtime_seconds": 10.0,
                    "runtime_allocation_basis": "fresh_query_runtime_evenly_allocated_to_attempted_claims",
                }
            },
            "counters": {},
        }
        summary = {"total_runtime_seconds": 70.0, "claims_targeted": 1}
        errors = []

        verify_audit_integrity.verify_runtime_profile(runtime, summary, errors)

        self.assertTrue(any("fake coarse/evenly allocated" in error for error in errors))

    def test_omitted_per_claim_runtime_with_explicit_reason_is_allowed(self):
        runtime = {
            "total_runtime_seconds": 70.0,
            "wall_clock_runtime_seconds": 70.0,
            "pipeline_runtime_seconds": 70.0,
            "evidence_improvement_runtime_seconds": 60.0,
            "llm_success_runtime_seconds": 0.0,
            "llm_failed_runtime_seconds": 0.0,
            "llm_timeout_runtime_seconds": 0.0,
            "average_llm_call_seconds": 0.0,
            "timeout_stop_triggered": False,
            "per_claim_runtime": {},
            "per_claim_runtime_omitted_reason": "omitted_no_real_per_claim_timer",
            "counters": {},
        }
        summary = {"total_runtime_seconds": 70.0, "claims_targeted": 1}
        errors = []

        verify_audit_integrity.verify_runtime_profile(runtime, summary, errors)

        self.assertFalse(any("per-claim runtime" in error for error in errors))

    def test_optional_separator_profile_step_must_be_explicit(self):
        runtime = {
            "total_runtime_seconds": 2.0,
            "wall_clock_runtime_seconds": 2.0,
            "pipeline_runtime_seconds": 2.0,
            "evidence_improvement_runtime_seconds": 1.0,
            "llm_success_runtime_seconds": 0.0,
            "llm_failed_runtime_seconds": 0.0,
            "llm_timeout_runtime_seconds": 0.0,
            "average_llm_call_seconds": 0.0,
            "timeout_stop_triggered": False,
            "counters": {},
            "profile_steps": ["fetch missing ranking-critical evidence only"],
        }
        summary = {
            "total_runtime_seconds": 2.0,
            "include_optional_separator_evidence": True,
        }
        errors = []

        verify_audit_integrity.verify_runtime_profile(runtime, summary, errors)

        self.assertTrue(any("omits opted-in optional separator" in error for error in errors))
        self.assertTrue(any("incorrectly says ranking-critical evidence only" in error for error in errors))

    def test_missing_evidence_markdown_derives_from_active_route(self):
        route = {
            "claim_id": "T7_HOST_EVIDENCE",
            "missing_evidence_route": "literature_iterative_fetch",
            "claim_route_state": {
                "literature_state": "planned",
                "provenance_state": "not_planned",
                "pairwise_state": "not_planned",
            },
            "why_not_supported": "direct host-range evidence is still needed",
            "next_search_action": "collect direct EOP evidence",
        }
        stream = io.StringIO()

        compare_scores.write_missing_evidence_requests_section(
            stream,
            {"unsupported_claim_routes": [route]},
        )
        rendered = stream.getvalue()

        self.assertIn("| Active route | Route state |", rendered)
        self.assertIn("collect direct EOP evidence", rendered)
        self.assertEqual(rendered.count("T7_HOST_EVIDENCE"), 1)

    def test_query_attempt_rows_are_bounded_to_current_pipeline_run(self):
        manifest = {
            "attempts": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "normalized_query": "old query",
                    "source": "PubMed",
                    "timestamp": "2026-07-10T10:00:00+00:00",
                    "records_found": 49,
                },
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "normalized_query": "current query",
                    "source": "PubMed",
                    "timestamp": "2026-07-10T12:00:01+00:00",
                    "records_found": 0,
                },
            ]
        }

        rows = compare_scores.query_attempt_rows_for_claim(
            manifest,
            "T7 host evidence",
            not_before="2026-07-10T12:00:00+00:00",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["query"], "current query")
        self.assertEqual(rows[0]["records_found"], 0)

    def test_short_description_splits_provenance_and_literature_blockers(self):
        phage = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "genomic_safety_label": "high_genomic_safety",
            "validated_priority_class": "promising_but_under_validated",
            "delfi_database_traceability": {
                "missing_provenance": ["database_names", "hit_ids", "thresholds"],
            },
        }
        matrix_counts = {
            "T7": {
                "direct": 0,
                "weakening": 0,
                "contradiction": 0,
                "manual_review": 0,
                "context_only": 3,
                "rejected": 3,
                "direct_domains": [],
                "missing_domains": ["AMR/virulence", "host evidence"],
            }
        }

        final = {
            "unsupported_claim_routes": [{
                "claim_id": "T7 score reliability",
                "missing_evidence_route": "structured_provenance_search",
                "searched_locations": ["reports/T7_score.json"],
                "missing_items": ["database_names", "hit_ids_accessions", "thresholds"],
                "next_search_action": "provide raw DELFI marker tables and database versions/thresholds/hit IDs",
            }]
        }
        description = compare_scores.build_final_short_description(
            final,
            phage,
            matrix_counts,
            similar_final_audit_state=True,
        )

        self.assertIn("Evidence signature: 0 strict direct exact support", description)
        self.assertIn("Structured provenance blocker: missing database_names, hit_ids, thresholds", description)
        self.assertIn("Literature separator blocker:", description)
        self.assertIn("next evidence action: provide raw DELFI marker tables", description)
        self.assertNotIn("Similar wording reflects same final audit state, not copied support", description)
        self.assertNotIn("weakest or missing domain: AMR/virulence", description)

    def test_marker_absence_routes_to_structured_artifact_search_not_pubmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = root / "outputs"
            reports = root / "reports"
            outputs.mkdir()
            reports.mkdir()
            (reports / "T7_score.json").write_text(
                '{"score_breakdown": {"genomic_safety": 1.0}, "database_version": "v1"}',
                encoding="utf-8",
            )
            final = {
                "evidence_improvement_run_summary": {"enable_iterative_fetch": True},
                "ranked_phages": [{
                    "phage_id": "T7",
                    "delfi_database_traceability": {"missing_provenance": ["database_names", "hit_ids", "thresholds"]},
                }],
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "confidence_after_improvement": 0.63,
                    "target_confidence": 0.9,
                    "literature_targetable": False,
                    "queries_attempted": [],
                }],
                "product_validation_summary": [],
            }

            routes = compare_scores.build_unsupported_claim_routes(final, outputs)

        self.assertEqual(routes[0]["missing_evidence_route"], "structured_provenance_search")
        self.assertTrue(routes[0]["structured_provenance_search_attempted"])
        self.assertTrue(routes[0]["searched_locations"])
        self.assertEqual(
            routes[0]["next_search_action"],
            "provide raw DELFI marker tables and database versions/thresholds/hit IDs",
        )
        self.assertNotIn("queries_used", routes[0])
        self.assertFalse(any("pubmed" in path.lower() for path in routes[0]["searched_locations"]))

    def test_unsupported_literature_claim_routes_to_iterative_fetch_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            outputs.mkdir()
            final = {
                "evidence_improvement_run_summary": {"enable_iterative_fetch": True},
                "ranked_phages": [{"phage_id": "T7"}],
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 host evidence",
                    "confidence_after_improvement": 0.35,
                    "target_confidence": 0.9,
                    "literature_targetable": True,
                    "queries_attempted": [],
                }],
                "product_validation_summary": [],
            }

            routes = compare_scores.build_unsupported_claim_routes(final, outputs)

        self.assertEqual(routes[0]["missing_evidence_route"], "literature_iterative_fetch")
        self.assertTrue(routes[0]["can_confidence_be_improved_by_more_fetching"])
        self.assertTrue(routes[0]["more_fetching_can_help"])
        self.assertFalse(routes[0]["more_fetching_allowed_by_current_budget"])
        self.assertEqual(routes[0]["next_search_action"], "search exact accession/alias and add exact host metadata")

    def test_bounded_exhausted_claim_reports_queries_and_stop_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            outputs.mkdir()
            final = {
                "evidence_improvement_run_summary": {"enable_iterative_fetch": True},
                "ranked_phages": [{"phage_id": "T7"}],
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 host evidence",
                    "confidence_after_improvement": 0.35,
                    "target_confidence": 0.9,
                    "literature_targetable": True,
                    "queries_attempted": [{"query": '"bacteriophage T7" host range', "query_iteration": 1}],
                    "records_found": 0,
                    "stop_reason": "query_budget_exhausted",
                }],
                "product_validation_summary": [],
            }

            route = compare_scores.build_unsupported_claim_routes(final, outputs)[0]

        self.assertEqual(route["missing_evidence_route"], "search_budget_ended")
        self.assertEqual(route["queries_used"], ['"bacteriophage T7" host range'])
        self.assertEqual(route["stopping_reason"], "query_budget_exhausted")
        self.assertEqual(route["final_state"], "search_budget_ended_unresolved")
        self.assertIn(
            "Evidence was not found by this bounded search; the claim remains unresolved",
            route["why_not_supported"],
        )

    def test_soft_budget_terminal_is_explicit_and_requires_experiment_when_no_novel_strategy_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            outputs.mkdir()
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {
                    "iterative": {
                        "stop_reason": "no_materially_new_external_strategy",
                        "claim_traces": [{
                            "claim_id": "T7_THERAPEUTIC_READINESS",
                            "iteration_number": 3,
                            "query": "T7 biofilm eradication assay",
                            "query_diff_reason": "adaptive_extension_switch_to_in_vivo_and_biofilm_assay_strategy",
                        }],
                    }
                }
            }), encoding="utf-8")
            final = {
                "evidence_improvement_run_summary": {"enable_iterative_fetch": True},
                "ranked_phages": [{"phage_id": "T7"}],
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 therapeutic readiness",
                    "confidence_after_improvement": 0.45,
                    "target_confidence": 0.9,
                    "literature_targetable": True,
                    "queries_attempted": [{
                        "query": "T7 biofilm eradication assay",
                        "query_iteration": 3,
                        "executed": True,
                        "query_diff_reason": "adaptive_extension_switch_to_in_vivo_and_biofilm_assay_strategy",
                    }],
                }],
                "product_validation_summary": [],
            }

            route = compare_scores.build_unsupported_claim_routes(final, outputs)[0]

        self.assertEqual(route["missing_evidence_route"], "assay_required_external")
        self.assertEqual(route["final_state"], "external_assay_required")
        self.assertEqual(route["terminal_reason"], "direct_experimental_evidence_required")
        self.assertFalse(route["more_fetching_can_help"])
        self.assertFalse(route["more_fetching_allowed_by_current_budget"])
        self.assertTrue(route["experimental_evidence_required"])
        self.assertEqual(route["final_confidence"], 0.45)
        self.assertEqual(route["gap_remaining"], 0.45)
        self.assertTrue(route["strategies_attempted"])

    def test_strict_valid_report_rejects_stale_invalid_description_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = {
                "report_validated_by_strict_verifier": True,
                "literature_evidence_coverage_matrix": [{
                    "candidate": "T7",
                    "direct_exact_candidate_supporting_sources": 0,
                }],
                "final_short_descriptions": {
                    "T7": {
                        "publication_state": "invalid_draft",
                        "source_report_valid": False,
                        "path": str(Path(tmp) / "invalid_drafts" / "T7_short_description.txt"),
                    }
                },
            }
            errors = []

            verify_audit_integrity.verify_short_descriptions(report, Path(tmp), errors)

        self.assertTrue(any("non-customer-ready description" in error for error in errors))

    def test_cached_records_are_not_counted_as_current_search_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = root / "outputs"
            metadata_dir = root / "papers_auto" / "batch_runs" / "T7"
            outputs.mkdir()
            metadata_dir.mkdir(parents=True)
            (metadata_dir / "metadata.json").write_text(json.dumps({
                "records": [{
                    "pmid": "123",
                    "title": "T7 host range",
                    "triggered_by_claim_id": "T7 host evidence",
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "domain_pass": True,
                        "directness_pass": True,
                    },
                }],
            }), encoding="utf-8")
            final = {
                "evidence_improvement_run_summary": {"enable_iterative_fetch": False},
                "ranked_phages": [{"phage_id": "T7"}],
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 host evidence",
                    "confidence_after_improvement": 0.35,
                    "target_confidence": 0.9,
                    "literature_targetable": True,
                    "queries_attempted": [],
                    "proof_rows": [],
                }],
                "product_validation_summary": [],
            }

            route = compare_scores.build_unsupported_claim_routes(final, outputs)[0]

        self.assertFalse(route["search_attempted"])
        self.assertEqual(route["records_returned"], 0)
        self.assertEqual(route["unique_records"], 0)
        self.assertEqual(route["identity_survivors"], 0)
        self.assertEqual(route["loaded_records_audited"], 1)

    def test_passive_unsupported_claim_without_route_fails(self):
        report = {
            "evidence_improvement_ledger": [{
                "claim_id": "T7 host evidence",
                "confidence_after_improvement": 0.35,
                "target_confidence": 0.9,
            }],
            "unsupported_claim_routes": [],
        }
        errors = []

        verify_audit_integrity.verify_unsupported_claim_routes(report, "", errors)

        self.assertTrue(any("passive unsupported claim has no active evidence route" in error for error in errors))

    def test_literature_90_attempt_cannot_disable_iteration_without_explicit_reason(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["effective_precision_profile"] = "literature-90"
            summary["literature_target_attempted"] = True
            summary["iterative_fetch_enabled"] = False
            summary["iterative_fetch_disabled_reason"] = None

        def mutate_artifacts(artifacts):
            trace = artifacts["iterative_fetch_trace"]
            trace["enabled"] = False
            trace["precision_profile"] = "literature-90"
            trace["iterative_fetch_enabled"] = False
            trace["iterative_fetch_disabled_reason"] = None

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("require iterative_fetch_trace enabled" in error for error in errors))

    def test_exhausted_literature_claim_requires_iteration_trace(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["effective_precision_profile"] = "literature-90"
            summary["literature_target_attempted"] = True
            row = report["evidence_improvement_ledger"][0]
            row["literature_target_attempted"] = True
            row["improvement_status"] = "attempted_literature_90_exhausted"

        def mutate_artifacts(artifacts):
            trace = artifacts["iterative_fetch_trace"]
            trace["enabled"] = True
            trace["precision_profile"] = "literature-90"
            trace["iterative_fetch_enabled"] = True
            trace["bounds"].update({
                "max_fetch_iterations_per_claim": 2,
                "max_queries_per_iteration": 2,
                "max_records_per_iteration": 5,
            })
            trace["iterations"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("exhausted literature claim has no iteration trace" in error for error in errors))

    def test_zero_record_exhaustion_requires_refined_retry_trace(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["effective_precision_profile"] = "literature-90"
            summary["literature_target_attempted"] = True
            row = report["evidence_improvement_ledger"][0]
            row["literature_target_attempted"] = True
            row["improvement_status"] = "attempted_literature_90_exhausted"

        def mutate_artifacts(artifacts):
            trace = artifacts["iterative_fetch_trace"]
            trace["enabled"] = True
            trace["precision_profile"] = "literature-90"
            trace["iterative_fetch_enabled"] = True
            trace["bounds"].update({
                "max_fetch_iterations_per_claim": 2,
                "max_queries_per_iteration": 2,
                "max_records_per_iteration": 5,
            })
            trace["iterations"] = [{
                "claim_id": "T7_HOST_EVIDENCE",
                "iteration_number": 1,
                "query": "T7 host range",
                "query_reason": "exact_candidate_domain_query",
                "records_found": 0,
                "records_after_identity_filter": 0,
                "records_after_domain_filter": 0,
                "records_after_directness_filter": 0,
                "rejection_reason_counts": {},
                "refined_next_query": False,
                "confidence_before": 0.75,
                "confidence_after": 0.75,
                "stop_reason": "query_budget_exhausted",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("zero-record literature search was exhausted without a refined retry" in error for error in errors))

    def test_next_action_cannot_be_only_rejection_label(self):
        def mutate_report(report):
            route = report["unsupported_claim_routes"][0]
            route["next_search_action"] = "wrong_domain"
            report["evidence_improvement_ledger"][0]["next_search_action"] = "wrong_domain"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("not an action" in error for error in errors))

    def test_iterative_artifact_preserves_query_trace_and_final_confidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            pipeline_run = {
                "phases": {
                    "iterative": {
                        "stop_reason": "zero_records_after_retry",
                        "claim_traces": [{
                            "claim_id": "T7_HOST_EVIDENCE",
                            "iteration_number": 2,
                            "query": "T7 host range EOP assay",
                            "query_reason": "zero_records_broaden_exact_name_once",
                            "records_found": 0,
                            "records_after_identity_filter": 0,
                            "records_after_domain_filter": 0,
                            "records_after_directness_filter": 0,
                            "rejection_reason_counts": {},
                            "refined_next_query": False,
                            "confidence_before": None,
                            "confidence_after": None,
                            "stop_reason": "zero_records_after_retry",
                        }],
                    }
                }
            }
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps(pipeline_run), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {
                    "effective_precision_profile": "literature-90",
                    "iterative_fetch_enabled": True,
                    "max_fetch_iterations_per_claim": 2,
                    "max_queries_per_iteration": 2,
                    "max_records_per_iteration": 5,
                    "max_fulltexts_per_claim": 1,
                    "max_live_llm_per_claim": 1,
                },
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 host evidence",
                    "literature_targetable": True,
                    "literature_target_attempted": True,
                    "confidence_before_improvement": 0.35,
                    "confidence_after_improvement": 0.35,
                    "target_confidence": 0.9,
                    "queries_attempted": [{"query": "T7 host range EOP assay", "query_iteration": 2}],
                    "records_found": 0,
                    "improvement_status": "attempted_literature_90_exhausted",
                }],
            }

            artifact = compare_scores.build_iterative_fetch_trace_artifact(final)

        self.assertEqual(len(artifact["iterations"]), 1)
        trace = artifact["iterations"][0]
        self.assertEqual(trace["iteration_number"], 2)
        self.assertEqual(trace["query_reason"], "zero_records_broaden_exact_name_once")
        self.assertEqual(trace["confidence_before"], 0.35)
        self.assertEqual(trace["confidence_after"], 0.35)
        self.assertEqual(trace["stop_reason"], "zero_records_after_retry")

    def test_selected_directness_candidate_gets_post_fulltext_failure_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            archive = Path(tmp) / "archive" / "T7"
            outputs.mkdir()
            archive.mkdir(parents=True)
            metadata = {
                "records": [{
                    "triggered_by_claim_id": "T7_HOST_EVIDENCE",
                    "title": "T7 host range candidate",
                    "database": "PubMed",
                    "pmid": "123",
                    "pdf_required": False,
                    "full_text_downloaded": True,
                    "local_fulltext_path": str(archive / "candidate.txt"),
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "domain_pass": True,
                        "directness_pass": True,
                        "expected_confidence_gain_pass": True,
                        "selected_for_expensive_fulltext": True,
                    },
                }]
            }
            (archive / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"targeted_fetch": {"completed": [{"archive_dir": str(archive)}]}},
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "literature_database_proof_rows": [],
            }

            trace = compare_scores.build_post_fulltext_candidate_trace_artifact(final)

        self.assertEqual(trace["summary"]["directness_candidates_checked"], 1)
        self.assertEqual(trace["summary"]["finalist_records"], 0)
        row = trace["records"][0]
        self.assertTrue(row["pdf_or_fulltext_checked"])
        self.assertEqual(row["final_status"], "rejected_insufficient_claim_relevance")
        self.assertTrue(row["failed_proof_strength"])
        self.assertEqual(row["final_rejection_reason"], "insufficient_proof_strength_after_fulltext")
        self.assertEqual(row["identity_result"], "prefilter_identity_passed_no_final_claim_link")
        self.assertEqual(row["domain_result"], "passed")
        self.assertEqual(row["final_route"], "rejected")
        self.assertEqual(row["exact_rejection_reason"], row["final_rejection_reason"])

    def test_pairwise_search_attempt_requires_query_trace_ids(self):
        def mutate_report(report):
            relation = report["ranking_relation_evidence_ledger"][0]
            relation["pairwise_search_attempted"] = True
            relation["query_trace_ids"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("pairwise search attempted=true without actual query IDs" in error for error in errors))

    def test_directness_candidates_with_zero_finalists_require_trace_rows(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"]["records_selected_for_pdf"] = 1

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("require post-fulltext failure trace" in error for error in errors))

    def test_attempted_literature_90_cannot_keep_stale_standard_skip_counter(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["effective_precision_profile"] = "literature-90"
            summary["literature_90_attempted_claims"] = 1
            summary["literature_90_skipped_fast_mode_claims"] = 1

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("nonzero skipped_by_standard_policy" in error for error in errors))

    def test_wrong_domain_manual_review_downgrade_keeps_fulltext_secondary(self):
        final = {
            "ranked_phages": [{
                "phage_id": "T7",
                "score_reliability_external": {
                    "manual_review_required": False,
                    "manual_review_triggers": [],
                },
            }],
            "literature_database_proof_rows": [{
                "candidate_name": "T7",
                "claim_id": "T7 host evidence",
                "claim_type": "host_evidence",
                "evidence_domain": "amr_virulence",
                "claim_relevance": "context_only",
                "verdict": "context_only",
                "identity_precision": "exact_candidate",
                "full_text_review_required": True,
                "source_title": "Wrong-domain T7 paper",
                "evidence_rejection_reasons": ["wrong_claim_domain"],
            }],
        }

        trace = compare_scores.build_manual_review_decision_trace_artifact(final)

        removed = trace["candidates"][0]["removed_or_downgraded_triggers"][0]
        self.assertEqual(removed["primary_downgrade_reason"], "rejected_wrong_domain")
        self.assertIn("full_text_required", removed["secondary_notes"])

    def test_llm_borderline_triage_cannot_raise_confidence(self):
        def mutate_artifacts(artifacts):
            trace = artifacts["llm_triage_trace"]
            trace["summary"].update({
                "llm_triage_enabled": True,
                "llm_triage_candidates": 1,
                "llm_triage_calls_planned": 1,
                "llm_triage_calls_attempted": 1,
                "llm_triage_to_finalist": 1,
                "llm_triage_skip_reason": None,
                "triage_wording": "Borderline records were triaged for routing only; triage could not change confidence.",
            })
            trace["items"] = [{
                "claim_id": "T7_HOST_EVIDENCE",
                "evidence_id": "triage-1",
                "title": "T7 host range",
                "source": "PubMed",
                "deterministic_prefilter_reason": "passed cheap gates",
                "excerpt_used": "host range assay",
                "llm_triage_decision": "direct_candidate",
                "llm_triage_reason": "possibly direct",
                "final_route": "finalist_reaudit_candidate",
                "confidence_delta_allowed": True,
                "confidence_delta": 0.1,
                "llm_status": "ok",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("allows confidence delta" in error for error in errors))
        self.assertTrue(any("directly raises confidence" in error for error in errors))
        self.assertTrue(any("uses removed finalist_reaudit_candidate state" in error for error in errors))

    def test_borderline_candidates_require_enabled_triage_or_explicit_reason(self):
        def mutate_artifacts(artifacts):
            trace = artifacts["llm_triage_trace"]
            trace["summary"].update({
                "llm_triage_enabled": False,
                "llm_triage_candidates": 1,
                "llm_triage_skip_reason": None,
                "triage_wording": "LLM triage was not enabled; borderline records were routed deterministically.",
            })

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("disabled without explicit reason" in error for error in errors))

    def test_refined_search_action_cannot_say_more_fetching_will_not_help(self):
        def mutate_report(report):
            route = report["unsupported_claim_routes"][0]
            route["more_fetching_can_help"] = False
            route["can_confidence_be_improved_by_more_fetching"] = False
            ledger = report["evidence_improvement_ledger"][0]
            ledger["more_fetching_can_help"] = False
            ledger["can_confidence_be_improved_by_more_fetching"] = False

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("refined search next action contradicts" in error for error in errors))

    def test_selected_for_pdf_cannot_be_terminal_fate(self):
        summary = {
            "fresh_record_count": 1,
            "fresh_raw_records_found": 1,
            "fresh_records_after_dedup": 1,
            "fresh_records_after_filter": 0,
            "reused_records_loaded": 0,
            "total_records_evaluated": 1,
            "total_context_or_rejected_records": 0,
            "total_direct_records": 1,
            "fresh_records_rejected_metadata": 0,
            "fresh_records_context_only": 0,
            "fresh_records_wrong_domain": 0,
            "fresh_records_direct_candidates": 1,
            "fresh_records_finalists": 0,
            "reused_records_revalidated": 0,
            "fresh_records_wrong_identity": 0,
            "fresh_records_tool_component": 0,
            "fresh_records_family_background": 0,
            "fresh_records_duplicate": 0,
            "fresh_records_low_expected_gain": 0,
            "fresh_records_selected_for_pdf": 1,
            "fresh_record_fate_counts": {
                "direct_candidate": 0,
                "context_only": 0,
                "wrong_domain": 0,
                "wrong_identity": 0,
                "tool_component": 0,
                "family_background": 0,
                "duplicate": 0,
                "low_expected_gain": 0,
                "selected_for_pdf": 1,
                "finalist": 0,
            },
            "records_after_metadata_identity_filter": 1,
            "records_after_domain_filter": 1,
            "records_after_directness_prefilter": 1,
            "records_selected_for_pdf": 1,
            "pdfs_downloaded": 0,
            "fulltexts_downloaded": 0,
            "pdfs_skipped_no_directness": 0,
            "pdfs_skipped_wrong_domain": 0,
            "pdfs_skipped_identity_not_exact": 0,
        }
        errors = []

        verify_audit_integrity.verify_fresh_record_fate(
            {"evidence_improvement_run_summary": summary},
            errors,
        )

        self.assertTrue(any("cannot appear as a terminal" in error for error in errors))

    def test_research_grade_status_below_threshold_fails(self):
        def mutate(report):
            row = report["evidence_improvement_ledger"][0]
            row["improvement_status"] = "newly_reached_research_grade"
            row["confidence_before_improvement"] = 0.4
            row["confidence_after_improvement"] = 0.6
            row["confidence_gain"] = 0.2

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("below 0.7" in error for error in errors))

    def test_proof_row_with_confidence_delta_requires_status_fields(self):
        def mutate(report):
            proof = report["literature_database_proof_rows"][0]
            proof.pop("effect_direction", None)
            proof.pop("status_effect", None)
            proof.pop("manual_review_triggered", None)

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("missing effect_direction" in error for error in errors))
        self.assertTrue(any("missing status_effect" in error for error in errors))
        self.assertTrue(any("missing manual_review_triggered" in error for error in errors))

    def test_zero_finalists_with_live_llm_requires_non_finalist_category(self):
        def mutate_artifacts(artifacts):
            live = artifacts["llm_judge_accounting"]["live_call_counts"]
            live["llm_live_calls_attempted"] = 1
            live["llm_live_calls_succeeded"] = 1
            cache = artifacts["llm_judge_accounting"]["cache_counts"]
            cache["llm_judgments_created"] = 1
            cache["llm_judgments_total_used"] = 1
            finalists = artifacts["llm_judge_accounting"]["finalist_counts"]
            finalists["unique_finalist_evidence_count"] = 0
            finalists["finalist_evidence_items_with_judgment"] = 0
            finalists["claim_evidence_judgment_link_count"] = 1
            finalists["llm_judged_finalist_count"] = 0
            finalists["llm_judged_non_finalist_count"] = 0
            finalists["llm_judged_manual_review_count"] = 0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("zero finalist evidence" in error for error in errors))

    def test_live_llm_with_zero_evidence_runtime_fails(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["llm_live_calls_attempted"] = 1
            summary["llm_calls_attempted"] = 1
            summary["llm_calls"] = 1
            summary["llm_live_calls_succeeded"] = 1
            summary["llm_judgments_created"] = 1
            summary["llm_judgments_total_used"] = 1
            summary["evidence_improvement_runtime_seconds"] = 0.0

        def mutate_artifacts(artifacts):
            live = artifacts["llm_judge_accounting"]["live_call_counts"]
            live["llm_live_calls_attempted"] = 1
            live["llm_live_calls_succeeded"] = 1
            cache = artifacts["llm_judge_accounting"]["cache_counts"]
            cache["llm_judgments_created"] = 1
            cache["llm_judgments_total_used"] = 1
            artifacts["runtime_profile"]["live_llm_calls"] = 1
            artifacts["runtime_profile"]["live_llm_calls_runtime_seconds"] = 3.0
            artifacts["runtime_profile"]["evidence_improvement_runtime_seconds"] = 0.0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("evidence_improvement_runtime_seconds is 0" in error or "not included" in error for error in errors))

    def test_non_finalist_llm_judging_requires_debug_opt_in(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["llm_live_calls_attempted"] = 1
            summary["llm_calls_attempted"] = 1
            summary["llm_calls"] = 1
            summary["llm_live_calls_succeeded"] = 1
            summary["llm_judgments_created"] = 1
            summary["llm_judgments_total_used"] = 1
            summary["judge_finalists_only_requested"] = True
            summary["allow_non_finalist_llm_debug_judging"] = False

        def mutate_artifacts(artifacts):
            artifacts["llm_judge_accounting"]["policy"] = {
                "judge_finalists_only_requested": True,
                "allow_non_finalist_llm_debug_judging": False,
            }
            live = artifacts["llm_judge_accounting"]["live_call_counts"]
            live["llm_live_calls_attempted"] = 1
            live["llm_live_calls_succeeded"] = 1
            cache = artifacts["llm_judge_accounting"]["cache_counts"]
            cache["llm_judgments_created"] = 1
            cache["llm_judgments_total_used"] = 1
            finalists = artifacts["llm_judge_accounting"]["finalist_counts"]
            finalists["unique_finalist_evidence_count"] = 1
            finalists["claim_evidence_judgment_link_count"] = 1
            finalists["llm_judged_finalist_count"] = 0
            finalists["llm_judged_non_finalist_count"] = 1
            finalists["llm_judgment_target_type"] = "non_finalist_or_rejected_evidence"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("without --allow-non-finalist-llm-debug-judging" in error for error in errors))

    def test_live_llm_requires_plan_item(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["llm_judge_requested"] = True
            summary["llm_judge_enabled"] = True
            summary["llm_live_call_budget_total"] = 1
            summary["llm_live_calls_planned"] = 0
            summary["llm_live_calls_attempted"] = 1
            summary["llm_calls_attempted"] = 1
            summary["llm_calls"] = 1
            summary["llm_live_calls_succeeded"] = 1
            summary["llm_judgments_created"] = 1
            summary["llm_judgments_total_used"] = 1

        def mutate_artifacts(artifacts):
            artifacts["llm_judge_accounting"]["live_call_counts"]["llm_live_calls_attempted"] = 1
            artifacts["llm_judge_accounting"]["live_call_counts"]["llm_live_calls_succeeded"] = 1
            artifacts["llm_judge_accounting"]["cache_counts"]["llm_judgments_created"] = 1
            artifacts["llm_judge_accounting"]["cache_counts"]["llm_judgments_total_used"] = 1
            artifacts["llm_judge_plan"]["summary"]["llm_live_calls_attempted"] = 1
            artifacts["llm_judge_plan"]["summary"]["llm_live_calls_planned"] = 0
            artifacts["llm_judge_plan"]["plan_items"] = []
            artifacts["llm_judge_plan"]["live_call_records"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("exceeded llm_judge_plan should_judge items" in error for error in errors))
        self.assertTrue(any("lack matching llm_judge_plan live_call_records" in error for error in errors))

    def test_standard_mode_cannot_enable_iterative_fetch_without_flag(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"]["precision_profile"] = "standard"
            report["evidence_improvement_run_summary"]["enable_iterative_fetch"] = False

        def mutate_artifacts(artifacts):
            artifacts["iterative_fetch_trace"]["enabled"] = True
            artifacts["iterative_fetch_trace"]["precision_profile"] = "standard"
            artifacts["iterative_fetch_trace"]["enable_iterative_fetch"] = False

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("enabled in standard mode" in error for error in errors))

    def test_literature_target_attempt_without_reason_fails(self):
        def mutate_artifacts(artifacts):
            claim = artifacts["literature_target_trace"]["claims"][0]
            claim["literature_target_attempted"] = True
            claim["literature_target_achieved"] = False
            claim["why_90_not_reached"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("why_90_not_reached is empty" in error for error in errors))

    def test_literature_target_skip_reason_required_when_not_attempted(self):
        def mutate_report(report):
            report["evidence_improvement_run_summary"].pop("literature_target_skip_reason", None)

        def mutate_artifacts(artifacts):
            trace = artifacts["literature_target_trace"]
            trace.pop("reason", None)
            trace.pop("literature_target_skip_reason", None)

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("no_literature_targetable_ranking_critical_gap" in error for error in errors))

    def test_unused_llm_budget_is_not_counted_as_skipped_without_finalists(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["llm_live_call_budget_total"] = 18
            summary["llm_total_live_call_budget"] = 18
            summary["llm_live_call_budget_unused"] = 18
            summary["llm_live_calls_planned"] = 0
            summary["llm_live_calls_attempted"] = 0
            summary["llm_calls_skipped"] = 18
            summary["llm_live_calls_skipped"] = 18
            summary["finalist_evidence_count"] = 0
            summary["unique_finalist_evidence_count"] = 0
            summary["llm_no_live_call_reason"] = "no_finalist_evidence"

        def mutate_artifacts(artifacts):
            budget = artifacts["llm_judge_accounting"]["budget_state"]
            budget["llm_live_calls_budget_total"] = 18
            budget["llm_live_call_budget_unused"] = 18
            budget["llm_live_calls_planned"] = 0
            budget["llm_live_calls_skipped"] = 18
            budget["llm_no_live_call_reason"] = "no_finalist_evidence"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("unused LLM live-call budget" in error for error in errors))

    def test_missing_evidence_request_cannot_render_in_rejected_appendix(self):
        def mutate_markdown(markdown):
            return markdown.replace(
                "- No section-level rejected or context-only evidence rows were generated.",
                "| Source | PMID/DOI | Attempted claim / section | Actual evidence domain | Required section domain | Identity tier | Confidence effect | Rejection reason |\n"
                "|---|---|---|---|---|---|---:|---|\n"
                "| missing evidence request | NA | T7 score reliability | amr_virulence | score_provenance | irrelevant | 0.00 | context_only |",
            )

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), markdown_mutator=mutate_markdown)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("missing evidence request as a source row" in error for error in errors))

    def test_manual_review_trigger_cannot_disappear_without_source_trace(self):
        def mutate_artifacts(artifacts):
            artifacts["manual_review_decision_trace"]["candidates"] = [{
                "candidate": "T3",
                "manual_review_required": False,
                "reported_triggers": [],
                "proof_row_triggers": [],
                "downgrade_reasons": ["rejected_wrong_domain"],
                "decision": "no_manual_review_trigger",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("without source-level decision trace" in error for error in errors))

    def test_optional_host_gap_fetched_without_opt_in_fails(self):
        def mutate_artifacts(artifacts):
            planner = artifacts["planner_decision_trace"]
            planner["ranking_critical_fetch_requested"] = True
            planner["optional_separator_fetch_requested"] = False
            planner["gaps"] = [{
                "gap_id": "gap-001",
                "claim_id": "T7 host evidence",
                "claim_type": "host_evidence",
                "ranking_critical": True,
                "optional_separator_gap": True,
                "fetched": True,
                "why_fetched": "ranking_critical_direct_separator_or_explicit_optional_request",
                "explicit_user_requested": False,
                "targetable_by_literature": True,
                "targetable_by_structured_provenance": False,
                "targetable_by_llm_judge": False,
                "targeted": True,
                "required_next_action": "direct host evidence",
                "why_not_fetched": None,
                "why_not_judged": "no_finalist_after_filtering",
                "could_change_ranking": False,
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("without --include-optional-separator-evidence" in error for error in errors))

    def test_misleading_direct_evidence_count_wording_fails(self):
        def mutate_markdown(markdown):
            return markdown + "\n- 0 records found, 0 accepted, 0 claim-attached direct evidence.\n"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), markdown_mutator=mutate_markdown)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("misleading claim-attached direct evidence" in error for error in errors))

    def test_short_description_direct_count_must_match_matrix(self):
        def mutate_report(report):
            report["literature_evidence_coverage_matrix"][0]["direct_exact_candidate_supporting_sources"] = 0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)
            (Path(tmp) / "T7_short_description.txt").write_text(
                "T7 final coverage-matrix summary. Evidence signature: 1 strict direct exact support source(s). Strongest supported domain: host evidence.",
                encoding="utf-8",
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("short description direct support count" in error for error in errors))

    def test_uploaded_runtime_impossible_state_fails(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["judge_finalists_only_requested"] = True
            summary["llm_live_calls_attempted"] = 9
            summary["llm_calls_attempted"] = 9
            summary["llm_calls"] = 9
            summary["unique_finalist_evidence_count"] = 0
            summary["finalist_evidence_count"] = 0
            summary["evidence_improvement_runtime_seconds"] = 0.0

        def mutate_artifacts(artifacts):
            runtime = artifacts["runtime_profile"]
            runtime.update({
                "finalist_records": 0,
                "evidence_links_after_filter": 0,
                "claim_links_after_filter": 0,
                "logical_queries_generated": 0,
                "backend_queries_executed": 0,
                "fresh_records_loaded": 0,
                "llm_judgments_attempted": 9,
                "live_llm_calls": 9,
                "live_llm_calls_runtime_seconds": 116.624,
                "llm_timeout_runtime_seconds": 64.79,
                "evidence_improvement_runtime_seconds": 0.0,
                "judge_finalists_only_requested": True,
                "allow_non_finalist_llm_debug_judging": False,
            })
            runtime["counters"] = {
                **(runtime.get("counters") or {}),
                "finalist_records": 0,
                "evidence_links_after_filter": 0,
                "claim_links_after_filter": 0,
                "logical_queries_generated": 0,
                "backend_queries_executed": 0,
                "fresh_records_loaded": 0,
                "llm_judgments_attempted": 9,
                "live_llm_calls": 9,
            }

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("zero finalist records" in error or "zero filtered evidence/claim links" in error for error in errors))

    def test_missing_claim_measurement_contract_fails(self):
        def mutate_artifacts(artifacts):
            artifacts["claim_measurement_contract"]["claims"] = []

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("missing claim_measurement_contract entry" in error for error in errors))

    def test_positive_confidence_gain_requires_delta_evidence(self):
        def mutate_report(report):
            row = report["evidence_improvement_ledger"][0]
            row["confidence_before_improvement"] = 0.4
            row["confidence_after_improvement"] = 0.75
            row["confidence_gain"] = 0.35
            row["improvement_status"] = "newly_reached_research_grade"

        def mutate_artifacts(artifacts):
            trace = artifacts["confidence_delta_trace"]["claims"][0]
            trace["confidence_before"] = 0.4
            trace["confidence_after"] = 0.75
            trace["confidence_delta"] = 0.35
            trace["evidence_id"] = None

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("lacks attributable evidence_id" in error for error in errors))

    def test_high_self_assessment_with_zero_finalist_live_llm_fails(self):
        def mutate_report(report):
            summary = report["evidence_improvement_run_summary"]
            summary["judge_finalists_only_requested"] = True
            summary["llm_live_calls_attempted"] = 1
            summary["llm_calls_attempted"] = 1
            summary["llm_calls"] = 1
            summary["unique_finalist_evidence_count"] = 0
            summary["finalist_evidence_count"] = 0

        def mutate_artifacts(artifacts):
            artifacts["agent_self_assessment_trace"]["claims"][0]["confidence_in_my_own_process"] = "high"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                artifact_mutator=mutate_artifacts,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("high process confidence despite zero-finalist live LLM" in error for error in errors))

    def test_marker_absence_contract_cannot_use_literature_direct_route(self):
        def mutate_artifacts(artifacts):
            contract = artifacts["claim_measurement_contract"]["claims"][0]
            contract["claim_type"] = "amr_virulence_absence"
            contract["required_validation_route"] = "literature_direct"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("cannot require literature_direct" in error for error in errors))

    def test_full_text_required_alone_preserves_manual_review_required(self):
        def mutate_artifacts(artifacts):
            artifacts["manual_review_decision_trace"]["candidates"] = [{
                "candidate": "T3",
                "manual_review_required": False,
                "reported_triggers": [],
                "proof_row_triggers": [],
                "downgrade_reasons": ["full_text_required"],
                "removed_or_downgraded_triggers": [{
                    "previous_status": "manual_review_required",
                    "current_status": "rejected_context",
                    "reason_removed_or_downgraded": "full_text_required",
                    "rejected_wrong_domain": False,
                    "identity_not_exact": False,
                    "full_text_required": True,
                    "no_longer_loaded": False,
                }],
                "decision": "no_manual_review_trigger",
            }]

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("full_text_required" in error and "manual-review" in error for error in errors))

    def test_literature_target_attempt_requires_filter_funnel(self):
        def mutate_artifacts(artifacts):
            claim = artifacts["literature_target_trace"]["claims"][0]
            claim["literature_target_attempted"] = True
            claim["literature_target_achieved"] = False
            claim["why_90_not_reached"] = ["bounded_search_exhausted"]
            for field in ("after_identity_filter", "after_domain_filter", "after_directness_filter", "finalist_records"):
                claim.pop(field, None)

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate_artifacts)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("literature_target_trace attempted claim missing" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
