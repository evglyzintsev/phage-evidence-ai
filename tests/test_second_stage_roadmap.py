import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import benchmark_ranking_speed  # noqa: E402
import diff_ranking_reports  # noqa: E402
import evaluate_ranking_benchmarks  # noqa: E402
import verify_audit_integrity  # noqa: E402


class SecondStageRoadmapTests(unittest.TestCase):
    def test_evidence_improvement_summary_separates_reused_from_fresh(self):
        summary = compare_scores.build_evidence_improvement_run_summary(
            ledger=[{
                "improvement_status": "not_attempted",
                "queries_attempted": [],
                "queries_loaded_or_reused": [{"query": "T7 host range"}],
                "records_found": 0,
            }],
            relation_ledgers=[],
            timing_report={"rows": []},
            pipeline_run={"elapsed_seconds": 0.2},
            report_mode="validate",
            proof_rows=[{"claim_id": "T7_HOST_EVIDENCE", "source_title": "T7 host range"}],
            pipeline_context={
                "llm_budget_enabled": False,
                "llm_budget_max_calls": 0,
                "cached_report_only": True,
                "evidence_revalidation_mode": "deterministic_cached_revalidation",
                "cached_evidence_deterministically_revalidated": True,
            },
        )

        self.assertEqual(summary["run_evidence_mode"], "reused")
        self.assertEqual(summary["fresh_query_count"], 0)
        self.assertEqual(summary["reused_query_count"], 1)
        self.assertFalse(summary["new_evidence_improvement_attempted"])
        self.assertFalse(summary["llm_budget_enabled"])
        self.assertIn("cached_report_only", summary["llm_skip_reasons"])
        self.assertTrue(summary["cached_evidence_deterministically_revalidated"])

    def test_audit_integrity_artifacts_include_second_stage_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            report_json = outputs / "ranking_validation_report.json"
            markdown = outputs / "ranking_validation_report.md"
            report_json.write_text("{}", encoding="utf-8")
            markdown.write_text("# report\n", encoding="utf-8")
            final = {
                "report_mode": "validate",
                "run_profile": "ranking-reliability",
                "speed_profile": "standard",
                "report_audience": "client",
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {
                    "queries_attempted": 0,
                    "records_found": 0,
                    "records_accepted": 0,
                    "records_attached_to_claims": 0,
                    "llm_calls": 0,
                },
                "evidence_improvement_ledger": [],
                "literature_database_proof_rows": [],
                "pairwise_ranking_matrix": [{
                    "pair": ["Phi29", "T3"],
                    "validated_relation": "soft_tie",
                    "hard_safety_comparison": "equal",
                    "genomic_safety_comparison": "equal",
                    "direct_separator_found": False,
                    "confidence_in_soft_tie": 0.85,
                    "confidence_in_exact_order": 0.0,
                    "ranking_relation_confidence": 0.85,
                    "pair_specific_evidence_plan": {"separator_sources_checked": ["score_json"]},
                }],
                "ranking_scope": {"included_phages": ["Phi29", "T3"], "excluded_phages": []},
                "ranking_reliability": {"ranking_status": "soft_tie"},
                "ranked_phages": [],
                "ranking_relation_evidence_ledger": [],
            }

            artifacts = compare_scores.write_audit_integrity_artifacts(
                final,
                outputs,
                report_json,
                markdown,
                "2026-07-09T00:00:00+00:00",
                "2026-07-09T00:00:01+00:00",
            )

            for name in [
                "ranking_quality_metrics.json",
                "confidence_calibration.json",
                "identity_resolution.json",
                "soft_tie_confidence_trace.json",
                "pairwise_schedule.json",
                "llm_judge_accounting.json",
                "llm_judge_plan.json",
                "iterative_fetch_trace.json",
                "planner_decision_trace.json",
                "evidence_need_plan.json",
                "text_extraction_cache.json",
                "document_hash_index.json",
                "revalidated_evidence_links.jsonl",
            ]:
                self.assertTrue((artifacts / name).exists(), name)
            metrics = json.loads((outputs / "ranking_quality_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["soft_tie_count"], 1)
            trace = json.loads((artifacts / "soft_tie_confidence_trace.json").read_text(encoding="utf-8"))
            self.assertEqual(trace["traces"][0]["final_confidence_in_soft_tie"], 0.85)

    def test_benchmark_evaluator_reports_required_metrics(self):
        cases = evaluate_ranking_benchmarks.load_cases(ROOT / "tests" / "fixtures" / "ranking_benchmarks")
        results = [evaluate_ranking_benchmarks.evaluate_case(case) for case in cases]
        metrics = evaluate_ranking_benchmarks.aggregate(results, elapsed=0.01)

        self.assertGreaterEqual(metrics["case_count"], 6)
        self.assertIn("pairwise_accuracy", metrics)
        self.assertIn("soft_tie_precision", metrics)
        self.assertIn("false_exact_order_rate", metrics)
        self.assertIn("average_llm_calls_per_ranking", metrics)

    def test_speed_benchmark_reports_runtime_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "runtime_profile.json").write_text(
                json.dumps({
                    "speed_profile": "standard",
                    "total_runtime_seconds": 12.0,
                    "unaccounted_runtime_seconds": 1.0,
                    "unaccounted_runtime_fraction": 0.083,
                    "counters": {
                        "number_of_candidates": 3,
                        "number_of_pairs": 3,
                        "number_of_queries_executed": 2,
                        "records_after_dedup": 6,
                        "live_llm_calls": 1,
                        "llm_judge_cache_hits": 3,
                    },
                }),
                encoding="utf-8",
            )
            (outputs / "pipeline_timing_report.json").write_text(
                json.dumps({"rows": [{"stage": "targeted_fetch", "seconds": 5.5}]}),
                encoding="utf-8",
            )
            (outputs / "ranking_validation_report.json").write_text(
                json.dumps({"ranking_scope": {"included_phages": ["A", "B", "C"]}, "pairwise_ranking_matrix": [{}, {}, {}]}),
                encoding="utf-8",
            )
            (outputs / "evidence_need_plan.json").write_text(
                json.dumps({"targeted_fetch_required_count": 1}),
                encoding="utf-8",
            )

            payload = benchmark_ranking_speed.build_benchmark(outputs)

        self.assertEqual(payload["metrics"]["runtime_per_candidate_seconds"], 4.0)
        self.assertEqual(payload["metrics"]["llm_cache_hit_rate"], 0.75)
        self.assertIn("cached_report_under_seconds", payload["acceptance_targets"])

    def test_speed_debug_profile_fails_on_unaccounted_runtime(self):
        errors = []
        verify_audit_integrity.verify_runtime_profile(
            {
                "total_runtime_seconds": 100.0,
                "evidence_improvement_runtime_seconds": 1.0,
                "cached_evidence_loading_runtime_seconds": 1.0,
                "targeted_fetch_runtime_seconds": 1.0,
                "rag_runtime_seconds": 0.0,
                "llm_judge_runtime_seconds": 0.0,
                "report_generation_runtime_seconds": 1.0,
                "verifier_runtime_seconds": 1.0,
                "unaccounted_runtime_seconds": 6.0,
                "unaccounted_runtime_fraction": 0.06,
                "speed_debug_profile": True,
            },
            {"total_runtime_seconds": 100.0},
            errors,
        )

        self.assertTrue(any("speed-debug runtime profile" in error for error in errors))

    def test_why_not_customer_grade_summary_lists_named_blockers(self):
        final = {
            "ranking_validation": {
                "exact_reported_ranking_validated": False,
                "soft_tie_groups": [{"members": ["Phi29", "T3"]}],
            },
            "ranking_reliability": {"ranking_status": "soft_tie"},
            "pairwise_ranking_matrix": [{
                "pair": ["Phi29", "T3"],
                "validated_relation": "soft_tie",
                "confidence_in_exact_order": 0.25,
                "confidence_in_soft_tie": 0.85,
                "direct_separator_found": False,
            }],
            "ranked_phages": [{
                "phage_id": "Phi29",
                "genomic_safety_score": 1.0,
                "safety_tier": 3,
                "delfi_database_traceability": {
                    "missing_provenance": ["database_names", "hit_ids", "thresholds"],
                },
                "score_reliability_external": {},
                "external_validation": {"status": "context_only", "confidence": 0.5},
                "literature_evidence_counts": {"context_only_records": 1},
            }],
            "evidence_improvement_run_summary": {
                "run_evidence_mode": "reused",
                "new_evidence_improvement_attempted": False,
                "fresh_query_count": 0,
            },
            "literature_database_proof_rows": [],
            "interpretation_warnings": [],
        }

        final["user_test_summary"] = compare_scores.build_user_test_summary(final)
        summary = compare_scores.build_why_not_customer_grade(final)
        reasons = {row["reason_code"] for row in summary["reasons"]}

        self.assertEqual(summary["status"], "not_customer_grade")
        self.assertIn("exact_order_not_validated", reasons)
        self.assertIn("no_direct_separator_evidence", reasons)
        self.assertIn("score_provenance_incomplete", reasons)
        self.assertIn("raw_marker_tables_missing", reasons)
        self.assertIn("reused_evidence_mode", reasons)

    def test_report_diff_detects_pairwise_and_confidence_changes(self):
        old = {
            "pairwise_ranking_matrix": [{
                "pair": ["Phi29", "T3"],
                "validated_relation": "soft_tie",
                "confidence_in_exact_order": 0.0,
            }],
            "soft_tie_groups": [{"members": ["Phi29", "T3"]}],
            "evidence_improvement_run_summary": {"total_runtime_seconds": 1.0},
        }
        new = {
            "pairwise_ranking_matrix": [{
                "pair": ["Phi29", "T3"],
                "validated_relation": "validated_order",
                "confidence_in_exact_order": 0.92,
            }],
            "soft_tie_groups": [],
            "evidence_improvement_run_summary": {"total_runtime_seconds": 2.0},
        }

        diff = diff_ranking_reports.diff_reports(old, new)

        self.assertTrue(diff["changed_pairwise_relations"])
        self.assertTrue(diff["changed_exact_order_confidence"])
        self.assertIsNotNone(diff["changed_soft_tie_groups"])
        self.assertIsNotNone(diff["runtime_changes"])

    def test_non_ranking_critical_not_attempted_row_does_not_warn(self):
        warnings = compare_scores.product_consistency_warnings([{
            "claim_or_relation": "T7 host evidence",
            "achieved_confidence": 0.4,
            "evidence_improvement_status": "not_attempted",
            "ranking_critical": False,
            "skip_validated_by_policy": True,
        }], {"excluded_phages": []})

        self.assertFalse([
            row for row in warnings
            if row.get("warning_type") == "low_confidence_without_improvement_status"
        ])

    def test_active_fetch_mode_reused_report_gets_skip_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(
                json.dumps({"targeted_fetch_required_count": 0}),
                encoding="utf-8",
            )
            final = {
                "evidence_improvement_run_summary": {
                    "run_evidence_mode": "reused",
                    "llm_calls_attempted": 0,
                    "llm_skip_reasons": [],
                },
                "product_validation_summary": [{
                    "claim_or_relation": "Phi29 / T3 exact order",
                    "ranking_critical": True,
                    "achieved_confidence": 0.0,
                    "target_confidence": 0.9,
                }],
                "literature_database_proof_rows": [],
            }

            summary = compare_scores.augment_active_mode_summary(
                final,
                outputs,
                {
                    "fetch_missing_ranking_critical": True,
                    "llm_judge_requested": True,
                    "llm_judge_enabled": True,
                    "llm_budget_max_calls": 5,
                },
            )

        self.assertTrue(summary["fetch_missing_ranking_critical_requested"])
        self.assertEqual(summary["ranking_critical_gaps_detected"], 1)
        self.assertEqual(summary["ranking_critical_gaps_targeted"], 0)
        self.assertIn("evidence_need_plan found no policy-fetchable", summary["fresh_fetch_skipped_reason"])
        self.assertIn("no_finalist_evidence_generated_by_ranking_critical_plan", summary["llm_skip_reasons"])

    def test_wrong_domain_marker_rows_do_not_render_in_host_or_therapeutic_sections(self):
        rows = [{
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim": "T3 lacks detected integrase, lysogeny, recombinase, and transposase markers.",
            "verdict": "weakened",
            "claim_relevance": "weakens",
            "evidence_domain": "lysogeny_lifestyle",
            "evidence_rejection_reasons": ["support_verdict_conflicts_with_weakens"],
            "confidence_effect": 0.0,
            "identity_precision": "exact_candidate",
            "source_title": "T3 lifestyle marker paper",
        }]

        self.assertFalse(compare_scores.proof_rows_for_claim(rows, "T3 host evidence"))
        self.assertFalse(compare_scores.proof_rows_for_claim(rows, "T3 therapeutic readiness"))
        self.assertFalse(compare_scores.proof_rows_for_claim(rows, "T3 / T7 exact order"))
        self.assertTrue(compare_scores.proof_rows_for_claim(rows, "T3 score reliability"))
        rejected = compare_scores.rejected_context_proof_rows_for_claim(rows, "T3 host evidence")
        self.assertEqual(rejected, [], "incompatible score/lifestyle evidence must not be cross-product linked to host claims")

    def test_manual_review_summary_reports_no_direct_contradiction(self):
        final = {
            "ranking_validation": {
                "exact_reported_ranking_validated": False,
                "validated_group_ranking": "Phi29 / T3 / T7",
                "soft_tie_groups": [{"members": ["Phi29", "T3", "T7"]}],
            },
            "pairwise_ranking_matrix": [{
                "pair": ["Phi29", "T3"],
                "validated_relation": "soft_tie",
                "confidence_in_exact_order": 0.25,
                "confidence_in_soft_tie": 0.85,
                "direct_separator_found": False,
            }],
            "ranked_phages": [{
                "phage_id": "T3",
                "score_reliability_external": {
                    "manual_review_required": True,
                    "final_score_reliability": "manual_review_required",
                    "manual_review_triggers": [{
                        "claim_affected": "T3 score/lifestyle absence claim",
                    }],
                },
            }],
            "interpretation_warnings": [],
            "evidence_improvement_run_summary": {"new_evidence_improvement_attempted": False, "queries_attempted": 0},
            "literature_database_proof_rows": [],
            "ranking_reliability": {"ranking_status": "soft_tie"},
        }

        summary = compare_scores.build_user_test_summary(final)

        self.assertEqual(summary["exact_order_trust_level"], "not_trusted_exact_order")
        self.assertEqual(summary["corrected_interpretation_trust_level"], "research_grade_provisional_soft_tie")
        self.assertTrue(summary["manual_review_present"])
        self.assertFalse(summary["direct_contradiction_found"])
        self.assertEqual(summary["direct_contradiction_status"], "no_direct_contradiction_found")
        self.assertIn("T3", summary["manual_review_scope"])

    def test_llm_per_pair_budget_reports_total_allowance(self):
        summary = compare_scores.build_evidence_improvement_run_summary(
            ledger=[],
            relation_ledgers=[{"relation": "A vs B"}, {"relation": "B vs C"}, {"relation": "A vs C"}],
            timing_report={"rows": [{"llm_judge_calls": 6, "llm_judge_cache_hits": 0}]},
            pipeline_run={"elapsed_seconds": 1.0},
            report_mode="research",
            proof_rows=[],
            pipeline_context={
                "llm_budget_enabled": True,
                "llm_budget_max_calls": 5,
                "llm_budget_scope": "per_pair",
                "llm_judge_enabled": True,
            },
        )

        self.assertEqual(summary["llm_live_call_budget_total"], 15)
        self.assertEqual(summary["llm_live_calls"], 6)

    def test_cached_llm_judgments_are_not_live_calls(self):
        summary = compare_scores.build_evidence_improvement_run_summary(
            ledger=[],
            relation_ledgers=[{"relation": "A vs B"}],
            timing_report={"rows": [{"llm_judge_calls": 0, "llm_judge_cache_hits": 7}]},
            pipeline_run={"elapsed_seconds": 1.0},
            report_mode="research",
            proof_rows=[],
            pipeline_context={
                "llm_budget_enabled": True,
                "llm_budget_max_calls": 5,
                "llm_budget_scope": "per_pair",
                "llm_judge_requested": True,
                "llm_judge_enabled": True,
            },
        )

        self.assertEqual(summary["llm_calls_attempted"], 0)
        self.assertEqual(summary["llm_live_calls_attempted"], 0)
        self.assertEqual(summary["llm_judge_cache_hits"], 7)
        self.assertEqual(summary["llm_judgments_reused"], 7)
        self.assertEqual(summary["llm_judgments_total_used"], 7)
        final = {
            "evidence_improvement_run_summary": summary,
            "literature_database_proof_rows": [{"verdict": "supported", "claim_relevance": "direct"}],
            "product_validation_summary": [],
        }
        augmented = compare_scores.augment_active_mode_summary(
            final,
            ROOT / "missing-outputs",
            {
                "llm_judge_requested": True,
                "llm_judge_enabled": True,
                "judge_finalists_only": True,
            },
        )
        self.assertEqual(augmented["llm_skip_reason_counts"]["all_judgments_reused"], 1)
        self.assertEqual(augmented["finalist_evidence_not_judged_reason"], "all_judgments_reused")

    def test_reused_final_validation_timing_does_not_count_as_live_llm_work(self):
        summary = compare_scores.build_evidence_improvement_run_summary(
            ledger=[],
            relation_ledgers=[{"relation": "A vs B"}],
            timing_report={
                "rows": [
                    {
                        "stage": "post_fetch_audit",
                        "llm_judge_calls": 15,
                        "llm_judge_cache_hits": 0,
                        "llm_judge_timeouts": 3,
                        "llm_judge_errors": 0,
                        "llm_judge_seconds": 120.0,
                    },
                    {
                        "stage": "final_validation_audit",
                        "skipped": True,
                        "skipped_unchanged_sample": True,
                        "skip_reason": "reused_current_post_fetch_full_audit",
                        "llm_judge_calls": 6,
                        "llm_judge_cache_hits": 0,
                        "llm_judge_timeouts": 1,
                        "llm_judge_errors": 0,
                        "llm_judge_seconds": 40.0,
                    },
                ]
            },
            pipeline_run={"elapsed_seconds": 1.0},
            report_mode="research",
            proof_rows=[],
            pipeline_context={
                "llm_budget_enabled": True,
                "llm_budget_max_calls": 15,
                "llm_budget_scope": "total",
                "llm_judge_requested": True,
                "llm_judge_enabled": True,
            },
        )

        self.assertEqual(summary["llm_live_call_budget_total"], 15)
        self.assertEqual(summary["llm_live_calls_attempted"], 15)
        self.assertEqual(summary["llm_live_calls_failed"], 3)
        self.assertEqual(summary["llm_judge_cache_hits"], 0)
        self.assertEqual(summary["llm_calls_skipped"], 0)

    def test_specific_skip_status_replaces_not_attempted(self):
        row = compare_scores.product_summary_row(
            "T3 score reliability",
            {
                "achieved_confidence": 0.55,
                "validation_confidence": 0.55,
                "target_confidence": 0.9,
            },
            report_mode="research",
        )

        self.assertEqual(row["evidence_improvement_status"], "not_attempted")
        self.assertEqual(row["skip_reason"], "external_score_claim_validation_required")

    def test_planner_trace_has_per_gap_skip_reason(self):
        final = {
            "evidence_improvement_run_summary": {
                "fetch_missing_ranking_critical_requested": True,
                "cached_report_only_requested": False,
                "llm_judge_requested": True,
                "judge_finalists_only_requested": True,
                "ranking_critical_gaps_detected": 1,
                "ranking_critical_gaps_targeted": 0,
                "fresh_query_count": 0,
                "fresh_fetch_skipped_reason": "no_targetable_ranking_critical_gap",
                "finalist_evidence_count": 0,
                "llm_live_call_budget_total": 5,
                "llm_live_calls_used": 0,
                "reused_llm_judgments": 0,
                "llm_skip_reasons": ["no_finalist_after_filtering"],
                "run_evidence_mode": "reused",
                "new_evidence_improvement_attempted": False,
            },
            "product_validation_summary": [{
                "claim_or_relation": "T3 score reliability",
                "ranking_critical": True,
                "achieved_confidence": 0.55,
                "target_confidence": 0.9,
                "skip_reason": "skipped_requires_structured_provenance",
                "next_best_action": "provide raw marker tables",
            }],
        }

        trace = compare_scores.build_planner_decision_trace_artifact(final)

        gap = trace["non_targetable_gaps"][0]
        self.assertEqual(gap["skip_reason"], "external_score_claim_validation_required")
        self.assertTrue(gap["targetable_by_literature"])
        self.assertFalse(gap["targetable_by_structured_provenance"])
        self.assertIn("why_not_fetched", trace["non_targetable_gaps"][0])

    def test_score_reliability_measurement_contract_requires_external_validation(self):
        contract = compare_scores.claim_required_validation_route(
            "T3 score reliability",
            {"claim_or_relation": "T3 score reliability", "ranking_critical": True},
        )
        self.assertEqual(contract, "external_literature_database")

    def test_llm_usage_counts_replanner_failures_from_call_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "llm_query_replanner": {
                    "enabled": True,
                    "items": [
                        {"live_call_attempted": True, "cache_hit": False, "status": "error"},
                        {"live_call_attempted": False, "cache_hit": True, "status": "ok"},
                    ],
                },
            }), encoding="utf-8")
            usage = compare_scores.build_llm_usage({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {
                    "llm_judge_enabled": False,
                    "llm_judge_requested": False,
                    "llm_live_calls_planned": 0,
                    "llm_live_calls_attempted": 0,
                    "llm_live_calls_succeeded": 0,
                    "llm_live_calls_failed": 0,
                },
                "llm_triage_trace": {"summary": {}},
            })

        replanner = usage["stages"]["query_replanner"]
        self.assertEqual(replanner["executed"], 2)
        self.assertEqual(replanner["succeeded"], 1)
        self.assertEqual(replanner["failed_calls"], 1)
        self.assertEqual(usage["totals"]["executed"], 2)
        self.assertEqual(usage["totals"]["succeeded"], 1)
        self.assertEqual(usage["totals"]["failed_calls"], 1)

    def test_verifier_rejects_mixed_llm_accounting(self):
        errors = []
        verify_audit_integrity.verify_llm_judge_accounting(
            {
                "live_call_counts": {
                    "llm_live_calls_attempted": 0,
                    "llm_live_calls_succeeded": 0,
                    "llm_live_calls_failed": 0,
                },
                "cache_counts": {
                    "llm_judge_cache_hits": 3,
                    "llm_judgments_reused": 3,
                    "llm_judgments_created": 0,
                    "llm_judgments_total_used": 3,
                },
                "finalist_counts": {
                    "unique_finalist_evidence_count": 1,
                    "finalist_evidence_items_with_judgment": 1,
                    "claim_evidence_judgment_link_count": 3,
                },
                "budget_state": {
                    "llm_live_calls_budget_total": 5,
                    "llm_live_calls_budget_used": 0,
                },
            },
            {
                "llm_live_calls_attempted": 0,
                "llm_final_judge_live_calls_attempted": 3,
                "llm_judge_cache_hits": 3,
                "llm_calls_attempted": 3,
            },
            errors,
        )

        self.assertTrue(any("cached judge hits" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
