import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import compare_scores
import run_evidence_pipeline
import verify_audit_integrity


class Issue75SourceContractTests(unittest.TestCase):
    def test_literature_only_amr_absence_does_not_support_the_leaf(self):
        row = {
            "evidence_id": "literature-1",
            "claim_id": "X_AMR_VIRULENCE",
            "claim_type": "amr_virulence_absence",
            "claim_relevance": "direct",
            "evidence_domain": "amr_virulence",
            "identity_precision": "exact_candidate",
            "identity_match": "exact_candidate",
            "verdict": "supported",
            "strict_evidence_validated": True,
            "source_title": "exact candidate literature context",
            "snippet_or_finding": "The paper discusses the candidate but does not provide a genome screen.",
        }
        route = compare_scores.score_leaf_route("X", "X_AMR_VIRULENCE", [row], [], {})
        self.assertEqual(route["status"], "unresolved")
        self.assertFalse(route["resolving_source_obtained"])
        self.assertEqual(route["evidence_claim_links"], [])

    def test_exact_external_genomic_evidence_resolves_amr_absence(self):
        row = {
            "evidence_id": "db-1",
            "claim_id": "X_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "claim_relevance": "direct",
            "evidence_domain": "amr_virulence",
            "identity_precision": "exact_candidate",
            "identity_match": "exact_candidate",
            "verdict": "supported",
            "strict_evidence_validated": True,
            "source": "RefSeq",
            "source_title": "RefSeq authoritative genome annotation",
            "database": "RefSeq",
            "accession": "NC_000000.1",
            "candidate_accession": "NC_000000.1",
            "paper_json_route": "supports_score_claim",
            "snippet_or_finding": "No AMR determinant identified in the exact candidate genome.",
        }
        route = compare_scores.score_leaf_route("X", "X_AMR_VIRULENCE", [row], [], {})
        self.assertEqual(route["status"], "externally_supported")
        self.assertTrue(route["resolving_source_obtained"])
        self.assertEqual(route["source_types_attempted"], ["authoritative_genome_annotation_database"])
        self.assertEqual(route["evidence_claim_links"][0]["source_type"], "authoritative_genome_annotation_database")

    def test_target_ceiling_requires_the_missing_external_source_route(self):
        route = compare_scores.score_leaf_route("X", "X_AMR_VIRULENCE", [], [], {})
        self.assertFalse(route["target_reachable_under_current_plan"])
        self.assertEqual(route["confidence_ceiling_under_current_evidence"], 0.0)
        self.assertEqual(route["next_required_source_type"], "authoritative_genome_annotation_database")
        self.assertEqual(
            run_evidence_pipeline.required_route_for_request({"claim_type": "amr_virulence"}),
            "external_database_route",
        )

    def test_provenance_strategy_cannot_enter_external_query_slots(self):
        request = {"claim_id": "X_AMR_VIRULENCE", "claim_type": "amr_virulence"}
        for strategy in (
            "metadata_or_structured_provenance",
            "local_provenance_plus_exact_database_or_literature",
        ):
            metadata = run_evidence_pipeline.canonical_query_metadata(
                {"strategy_class": strategy, "europe_pmc_query": '"X"'}, request, '"X"'
            )
            self.assertNotIn("provenance", metadata["strategy_class"])

    def test_operation_completion_is_distinct_from_objective(self):
        row = compare_scores.operation_execution_row(
            "fetch", requested=True, planned=True, executed=True, succeeded=True,
            achieved_target=False, actuals={"usable_output_created": False},
        )
        self.assertTrue(row["execution_completed"])
        self.assertFalse(row["objective_achieved"])
        self.assertFalse(row["usable_output_created"])

    def test_invalid_report_is_isolated_and_last_valid_is_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            valid = {"report_validated_by_strict_verifier": True, "publication_state": "customer_ready"}
            (outputs / "ranking_validation_report.json").write_text(json.dumps(valid), encoding="utf-8")
            (outputs / "ranking_validation_report.md").write_text("valid", encoding="utf-8")
            snapshot = run_evidence_pipeline.snapshot_last_valid_report(outputs)
            invalid = {"report_validated_by_strict_verifier": False, "publication_state": "invalid_draft"}
            (outputs / "ranking_validation_report.json").write_text(json.dumps(invalid), encoding="utf-8")
            result = run_evidence_pipeline.isolate_invalid_report_and_restore_last_valid(
                outputs, snapshot, ["test failure"]
            )
            self.assertEqual(result["publication_state"], "last_valid_preserved")
            self.assertEqual(json.loads((outputs / "ranking_validation_report.json").read_text()), valid)
            self.assertTrue((outputs / "invalid_drafts" / "verification_errors.json").exists())

    def test_verification_gate_updates_all_operation_state_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            (outputs / "audit_integrity_artifacts").mkdir()
            (outputs / "ranking_validation_report.json").write_text(json.dumps({
                "operation_execution_ledger": {"operations": [
                    {
                        "operation_id": "strict_verification",
                        "requested": True, "planned": True, "executed": True,
                        "succeeded": True, "achieved_target": True,
                        "execution_completed": True, "execution_error": False,
                        "objective_achieved": True, "usable_output_created": True,
                    },
                    {
                        "operation_id": "report_generation",
                        "requested": True, "planned": True, "executed": True,
                        "succeeded": True, "achieved_target": True,
                        "execution_completed": True, "execution_error": False,
                        "objective_achieved": True, "usable_output_created": True,
                    },
                ]},
            }), encoding="utf-8")
            (outputs / "ranking_validation_report.md").write_text("report", encoding="utf-8")
            run_evidence_pipeline.write_report_verification_status(
                outputs, validated=False, errors=["invalid"], strict=True
            )
            report = json.loads((outputs / "ranking_validation_report.json").read_text())
            by_operation = {
                row["operation_id"]: row
                for row in report["operation_execution_ledger"]["operations"]
            }
            verification = by_operation["strict_verification"]
            self.assertFalse(verification["objective_achieved"])
            self.assertFalse(verification["usable_output_created"])
            self.assertTrue(verification["execution_completed"])
            self.assertTrue(verification["execution_error"])

            report_generation = by_operation["report_generation"]
            self.assertTrue(report_generation["objective_achieved"])
            self.assertTrue(report_generation["usable_output_created"])
            self.assertTrue(report_generation["execution_completed"])
            self.assertFalse(report_generation["execution_error"])

    def test_finalized_traceable_components_reject_null(self):
        errors = []
        verify_audit_integrity.verify_score_provenance_policy(
            {"score_provenance_claims": [{"claim_id": "X", "confidence": 0.2, "traceable_components": [None]}]},
            errors,
        )
        self.assertTrue(any("traceable_components" in error for error in errors))

    def test_fetch_attempt_metadata_preserves_external_action_contract(self):
        metadata = run_evidence_pipeline.canonical_query_metadata(
            {"europe_pmc_query": '"X" amr', "action_type": "keyword_literature_search"},
            {"claim_id": "X_AMR_VIRULENCE", "claim_type": "amr_virulence"},
            '"X" amr',
        )
        self.assertEqual(metadata["leaf_registry_key"], "amr_virulence")
        self.assertEqual(metadata["source_types_attempted"], ["exact_candidate_literature"])
        self.assertEqual(metadata["action_type"], "keyword_literature_search")
        self.assertTrue(metadata["action_result_trace"])
        self.assertEqual(metadata["action_result_trace"][0]["executor"], "literature_query_backend")
        self.assertEqual(
            metadata["proposal_source"], "deterministic_refinement"
        )

    def test_final_plan_reconciles_executed_manifest_slots_without_evidence_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = Path(directory)
            started = "2026-07-17T12:00:00+00:00"
            args = SimpleNamespace(
                outputs_dir=str(outputs),
                current_run_started_at_utc=started,
                base_max_targeted_iterations=1,
            )
            manifest = {
                "attempts": [
                    {
                        "timestamp": "2026-07-17T12:00:01+00:00",
                        "claim_id": "X_AMR_VIRULENCE",
                        "leaf_claim_id": "X_AMR_VIRULENCE",
                        "slot_id": "X_AMR_VIRULENCE::external_database_route::iteration-1::position-1::abc",
                        "logical_query_id": "logical-x",
                        "query": '"X" amr',
                        "normalized_query": '"x" amr',
                        "query_iteration": 1,
                        "source": "Europe PMC",
                        "executed": True,
                        "records_found": 0,
                        "action_type": "keyword_literature_search",
                    },
                    {
                        "timestamp": "2026-07-17T12:00:01+00:00",
                        "claim_id": "X_AMR_VIRULENCE",
                        "leaf_claim_id": "X_AMR_VIRULENCE",
                        "slot_id": "X_AMR_VIRULENCE::external_database_route::iteration-1::position-1::abc",
                        "logical_query_id": "logical-x",
                        "query": '"X" amr',
                        "normalized_query": '"x" amr',
                        "query_iteration": 1,
                        "source": "PubMed",
                        "executed": True,
                        "records_found": 0,
                        "action_type": "keyword_literature_search",
                    },
                ]
            }
            run_evidence_pipeline.write_fetch_attempt_manifest(outputs, manifest)
            plan = {
                "query_deduplication": {
                    "query_slot_records": [{
                        "slot_id": "X_AMR_VIRULENCE::literature::iteration-2::position-1::old",
                        "claim_id": "X_AMR_VIRULENCE",
                        "route": "literature",
                        "iteration": 2,
                        "position": 1,
                        "budget_source": "adaptive_extension",
                        "extension_reason": "old",
                        "state": "skipped",
                        "normalized_query": "old",
                        "backend_requests": [],
                        "stop_reason": "old",
                        "reason": "old",
                    }]
                },
                "llm_query_replanner": {
                    "items": [],
                    "execution_contract": {"materialized_variant_count": 0},
                },
            }
            result = run_evidence_pipeline.reconcile_evidence_need_plan_with_fetch_manifest(args, plan)
            counts = result["query_deduplication"]
            self.assertEqual(counts["planned_query_slots"], 2)
            self.assertEqual(counts["logical_queries_generated"], 1)
            self.assertEqual(counts["planned_backend_requests"], 4)
            self.assertEqual(len(counts["logical_query_ids"]), 1)
            executed = next(row for row in counts["query_slot_records"] if row["state"] == "executed")
            self.assertEqual(len(executed["backend_requests"]), 2)
            self.assertEqual(executed["source_types_attempted"], ["exact_candidate_literature"])
            self.assertFalse(result.get("confidence_effect_allowed", False))

    def test_llm_reconciliation_separates_query_and_triage_calls_from_final_judge(self):
        final = {
            "evidence_improvement_run_summary": {"llm_live_calls_attempted": 0},
            "llm_usage": {
                "totals": {"live_calls_attempted": 3, "planned": 3, "succeeded": 3},
                "stages": {
                    "query_replanner": {"live_calls_attempted": 2},
                    "live_llm_query_replanner": {"live_calls_attempted": 2},
                    "finalist_judge": {"live_calls_attempted": 0, "planned": 1, "succeeded": 0},
                },
            },
            "llm_triage_trace": {"summary": {"llm_triage_live_calls_attempted": 1}},
        }
        summary = compare_scores.reconcile_llm_usage_with_triage(final)
        self.assertEqual(summary["llm_calls"], 3)
        self.assertEqual(summary["llm_live_calls_attempted"], 0)
        self.assertEqual(summary["llm_final_judge_live_calls_attempted"], 0)
        self.assertEqual(summary["llm_query_replanner_live_calls_attempted"], 2)
        self.assertEqual(summary["llm_triage_live_calls_attempted"], 0)
        self.assertEqual(
            summary["llm_final_judge_no_live_call_reason"],
            "final_judge_skipped_no_finalist_after_triage",
        )


if __name__ == "__main__":
    unittest.main()
