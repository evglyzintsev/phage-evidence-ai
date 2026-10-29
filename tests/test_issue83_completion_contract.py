import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_evidence_pipeline  # noqa: E402
import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue83CompletionContractTests(unittest.TestCase):
    def write_report(self, outputs, *, audit_complete, client_publishable, terminal):
        leaf_routes = {
            f"T7_{suffix}": {"leaf_audits_terminal": terminal}
            for suffix in ("AMR_VIRULENCE", "LYSOGENY_MARKERS", "TRANSDUCTION_SAFETY")
        }
        states = [
            {
                "candidate_id": "T7",
                "leaf_claim_id": leaf_id,
                "state": "resolved_support" if terminal else "pending_automated_action",
            }
            for leaf_id in leaf_routes
        ]
        counts = {
            "total": 3,
            "resolved_support": 3 if terminal else 0,
            "resolved_weakening": 0,
            "resolved_contradiction": 0,
            "terminal_evidence_insufficient": 0,
            "pending_automated_action": 0 if terminal else 3,
            "technical_blocker": 0,
            "reconciles": True,
        }
        report = {
            "audit_complete": audit_complete,
            "client_publishable": client_publishable,
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {"leaf_routes": leaf_routes},
            }],
            "score_leaf_publication_gate": {
                "evidence_validation_invariants_satisfied": audit_complete,
                "scientific_validation_complete": audit_complete,
                "execution_complete": terminal,
                "external_validation_achieved": audit_complete,
                "score_invalidation_achieved": False,
                "canonical_material_leaf_ledger": states,
                "required_leaf_counts": counts,
                "publication_blockers": [] if audit_complete else [{
                    "leaf_claim_id": "T7_AMR_VIRULENCE",
                    "reason": "leaf_audits_not_terminal",
                }],
            },
            "llm_event_ledger": {
                "events": [
                    {"run_id": "run-83", "stage": "query_replanner", "attempted": True},
                    {"run_id": "run-83", "stage": "borderline_triage", "attempted": True},
                    {"run_id": "run-83", "stage": "final_judge", "attempted": True},
                    {"run_id": "older-run", "stage": "query_replanner", "attempted": True},
                ],
            },
        }
        (outputs / "ranking_validation_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    def test_verified_incomplete_draft_exits_two_and_persists_exact_block(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            self.write_report(outputs, audit_complete=False, client_publishable=False, terminal=False)

            completion = run_evidence_pipeline.build_run_completion(
                outputs, "run-83", runtime_seconds=12.3456, integrity_valid=True
            )
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                path = run_evidence_pipeline.write_run_completion(outputs, completion)

            self.assertEqual(completion["exit_status"], 2)
            self.assertEqual(completion["required_score_leaves"], {
                "terminal": 0, "scientifically_resolved": 0, "total": 3,
            })
            self.assertIn({
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "reason": "leaf_audits_not_terminal",
            }, completion["blocked_leaves"])
            self.assertEqual(completion["llm_calls"], {"replanner": 1, "triage": 1, "judge": 1})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), completion)
            lines = captured.getvalue().strip().splitlines()
            self.assertIn("=== SCORE VS LITERATURE VALIDATION ===", lines)
            self.assertIn("T7: NOT_CLASSIFIED (0.00); reported DELFI score=None; addressed=0; not_addressed=0; support_ids=0; contradiction_ids=0; strategies=0; iterations=0; queries=0; fulltexts=0; llm_judgments=0; stop=score_vs_literature_below_target", lines)
            self.assertIn("Candidates classified: 0/1", lines)
            self.assertIn("All candidate verdicts >= 0.90: NO", lines)
            self.assertIn("Exit status: 2", lines)

    def test_only_verified_complete_publishable_run_exits_zero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            self.write_report(outputs, audit_complete=True, client_publishable=True, terminal=True)

            completion = run_evidence_pipeline.build_run_completion(
                outputs, "run-83", runtime_seconds=1, integrity_valid=True
            )

            self.assertTrue(completion["audit_complete"])
            self.assertTrue(completion["client_publishable"])
            self.assertEqual(completion["required_score_leaves"], {
                "terminal": 3, "scientifically_resolved": 3, "total": 3,
            })
            self.assertEqual(completion["exit_status"], 0)

    def test_main_returns_completion_exit_status(self):
        with patch.object(run_evidence_pipeline, "run_pipeline", return_value={"exit_status": 2}):
            self.assertEqual(run_evidence_pipeline.main([]), 2)

    def test_cached_history_is_never_reintroduced_as_current_run_lineage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            (outputs / "pipeline_execution_context.json").write_text(
                json.dumps({"cached_report_only": True}), encoding="utf-8"
            )
            (outputs / "evidence_pipeline_run.json").write_text(
                json.dumps({"started_at_utc": "2026-07-17T12:00:00+00:00"}), encoding="utf-8"
            )
            (outputs / "fetch_attempt_manifest.json").write_text(json.dumps({"attempts": [{
                "claim_id": "T7_AMR_VIRULENCE",
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
                "candidate_id": "T7",
                "scope": "current_run",
                "run_id": "historical-run",
                "slot_id": "t7-amr-slot",
                "logical_query_id": "t7-amr-logical",
                "backend_request_id": "t7-amr-backend",
                "query": "T7 genome AMR",
                "source": "PubMed",
                "timestamp": "2026-07-16T12:00:00+00:00",
                "executed": True,
            }]}), encoding="utf-8")

            ledger, _proof_rows, _relation_ledgers = compare_scores.build_evidence_improvement_ledger(
                [{
                    "claim_or_relation": "T7 score reliability",
                    "achieved_confidence": 0.0,
                    "target_confidence": 0.9,
                    "confidence_before_improvement": 0.0,
                    "confidence_after_improvement": 0.0,
                }],
                [{"phage_id": "T7"}],
                [],
                [],
                outputs,
            )
            self.assertEqual(ledger[0]["queries_attempted"], [])
            self.assertEqual(ledger[0]["queries_loaded_or_reused"][0]["scope"], "reused_history")
            route = compare_scores.build_external_score_validation_route(
                {"phage_id": "T7", "raw_marker_fields": {"amr": False, "virulence": False}}, ledger[0], []
            )
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {"query_slot_records": [{
                    "candidate_id": "T7",
                    "leaf_claim_id": "T7_AMR_VIRULENCE",
                    "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
                    "slot_id": "t7-amr-slot",
                    "state": "skipped",
                }]},
            }), encoding="utf-8")
            phage = {
                "phage_id": "T7",
                "external_evidence_route": route["external_evidence_route"],
            }
            compare_scores.reconcile_route_query_scope_from_plan(
                [phage],
                {"current_run_id": "validate-run", "current_generated_slot_ids": [], "current_executed_slot_ids": []},
                outputs,
            )

        leaf = phage["external_evidence_route"]["leaf_routes"]["T7_AMR_VIRULENCE"]
        self.assertEqual(leaf["planned_slot_ids"], [])
        self.assertEqual(leaf["reused_slot_ids"], ["t7-amr-slot"])
        self.assertFalse(set(leaf["planned_slot_ids"]) & set(leaf["reused_slot_ids"]))

    def test_single_executed_score_leaf_supplies_parent_budget(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            slot_id = "T7_LYSOGENY_MARKERS::external_literature_route::iteration-1::position-1"
            logical_id = "logical-t7-lyso"
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {"query_slot_records": [{
                    "slot_id": slot_id,
                    "logical_query_id": logical_id,
                    "claim_id": "T7 score reliability",
                    "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                    "candidate_id": "T7",
                    "state": "executed",
                    "budget_source": "base",
                }]},
            }), encoding="utf-8")
            queries = [
                {
                    "logical_query_id": logical_id,
                    "logical_query_text": "T7 strictly lytic",
                    "query": "T7 strictly lytic",
                    "query_iteration": 1,
                    "source": backend,
                    "backend_call_id": f"backend-{backend}",
                    "slot_id": slot_id,
                    "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                    "candidate_id": "T7",
                    "planned": True,
                    "executed": True,
                }
                for backend in ("Europe PMC", "PubMed")
            ]
            accounting = compare_scores.build_query_budget_accounting({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "queries_attempted": queries,
                }],
            })
            errors = []
            verify_audit_integrity.verify_query_budget_accounting(
                accounting,
                {"evidence_improvement_run_summary": {
                    "query_iterations": accounting["total_iterations"],
                    "total_logical_queries": accounting["total_logical_queries"],
                    "total_backend_calls": accounting["total_backend_calls"],
                }, "query_budget_accounting": accounting},
                errors,
            )

        row = accounting["iterations"][0]
        self.assertEqual(row["max_logical_queries_per_claim_per_iteration"], 1)
        self.assertEqual(row["max_backend_calls_per_claim_per_iteration"], 2)
        self.assertTrue(row["within_budget"])
        self.assertEqual(errors, [])

    def test_context_only_fresh_record_remains_in_terminal_fate_conservation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            metadata_path = outputs / "fetch-metadata.json"
            metadata_path.write_text(json.dumps({
                "fetch_log": [{"result_count": 3}],
                "pre_pdf_counters": {
                    "fresh_records_after_dedup": 2,
                    "fresh_records_context_only": 1,
                    "fresh_records_wrong_domain": 1,
                    "fresh_records_rejected_metadata": 0,
                    "fresh_records_direct_candidates": 0,
                    "fresh_records_duplicate": 1,
                },
            }), encoding="utf-8")
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"targeted_fetch": {"completed": [{
                    "metadata_snapshot": str(metadata_path),
                }]}},
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"fresh_query_count": 1},
            }
            fate_summary = compare_scores.fresh_fetch_record_fate(final)
            errors = []
            verify_audit_integrity.verify_fresh_record_fate(
                {"evidence_improvement_run_summary": fate_summary}, errors
            )

        self.assertEqual(fate_summary["fresh_record_fate_counts"]["accepted_context_only"], 1)
        self.assertEqual(sum(fate_summary["fresh_record_fate_counts"].values()), 2)
        self.assertEqual(errors, [])

    def test_all_targeted_iterations_reconcile_metadata_fates_without_database_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            first = outputs / "iter1.json"
            second = outputs / "iter2.json"
            first.write_text(json.dumps({
                "fetch_log": [{"result_count": 2}],
                "pre_pdf_counters": {
                    "fresh_records_after_dedup": 1,
                    "fresh_records_wrong_identity": 1,
                    "fresh_records_rejected_metadata": 1,
                    "fresh_records_duplicate": 1,
                },
            }), encoding="utf-8")
            second.write_text(json.dumps({
                "fetch_log": [{"result_count": 3}],
                "pre_pdf_counters": {
                    "fresh_records_after_dedup": 3,
                    "fresh_records_metadata_conflict": 1,
                    "fresh_records_rejected_metadata": 1,
                    "fresh_records_wrong_domain": 1,
                    "fresh_records_context_only": 1,
                    "fresh_records_duplicate": 0,
                },
            }), encoding="utf-8")
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {
                    "targeted_fetch": {"completed": [{"metadata_snapshot": str(first)}]},
                    "targeted_fetch_iter2": {"completed": [{"metadata_snapshot": str(second)}]},
                },
            }), encoding="utf-8")
            fate_summary = compare_scores.fresh_fetch_record_fate({
                "outputs_dir": str(outputs),
                # Includes authoritative database rows; these must not alter
                # the literature fate ledger.
                "evidence_improvement_run_summary": {"fresh_query_count": 1, "fresh_record_count": 14},
            })
            errors = []
            verify_audit_integrity.verify_fresh_record_fate(
                {"evidence_improvement_run_summary": fate_summary}, errors
            )

        self.assertEqual(fate_summary["fresh_raw_records_found"], 5)
        self.assertEqual(fate_summary["fresh_records_after_dedup"], 4)
        self.assertEqual(fate_summary["fresh_record_fate_counts"]["rejected_wrong_identity"], 2)
        self.assertEqual(sum(fate_summary["fresh_record_fate_counts"].values()), 4)
        self.assertEqual(errors, [])

    def test_fulltext_selection_is_deduplicated_across_refinement_rounds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            metadata_paths = []
            for iteration in (1, 2):
                path = outputs / f"iter{iteration}.json"
                path.write_text(json.dumps({
                    "records": [{
                        "candidate_id": "T3",
                        "triggered_by_claim_id": "T3_TRANSDUCTION_SAFETY",
                        "pmid": "12345",
                        "title": "DNA packaging of bacteriophage T3",
                        "pre_pdf_screen": {"selected_for_expensive_fulltext": True},
                    }],
                    "pre_pdf_counters": {"fresh_records_selected_for_pdf": 1},
                }), encoding="utf-8")
                metadata_paths.append(path)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {
                    "targeted_fetch": {"completed": [{"metadata_snapshot": str(metadata_paths[0])}]},
                    "targeted_fetch_iter2": {"completed": [{"metadata_snapshot": str(metadata_paths[1])}]},
                },
            }), encoding="utf-8")
            fate_summary = compare_scores.fresh_fetch_record_fate({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"fresh_query_count": 1},
            })

        self.assertEqual(fate_summary["fresh_records_selected_for_pdf"], 1)
        self.assertEqual(fate_summary["records_selected_for_pdf"], 1)

    def test_standard_research_fetch_is_not_mislabeled_as_a_literature_90_attempt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = Path(temp_dir)
            (outputs / "pipeline_execution_context.json").write_text(json.dumps({
                "cached_report_only": False,
                "precision_profile": "standard",
                "effective_precision_profile": "standard",
                "attempt_literature_90_for_targetable_claims": False,
            }), encoding="utf-8")
            (outputs / "pipeline_timing_report.json").write_text(json.dumps({
                "rows": [{"stage": "targeted_fetch", "skipped": False}],
            }), encoding="utf-8")
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "started_at_utc": "2026-07-19T00:00:00+00:00",
                "run_id": "run-standard",
            }), encoding="utf-8")
            (outputs / "fetch_attempt_manifest.json").write_text(json.dumps({
                "attempts": [{
                    "claim_id": "T7 score reliability",
                    "candidate_id": "T7",
                    "query": "T7 genome annotation",
                    "executed": True,
                    "records_found": 1,
                    "timestamp": "2026-07-19T00:01:00+00:00",
                }],
            }), encoding="utf-8")
            ledger, _proof_rows, _relation_ledgers = compare_scores.build_evidence_improvement_ledger(
                [{
                    "claim_or_relation": "T7 score reliability",
                    "achieved_confidence": 0.0,
                    "target_confidence": 0.9,
                    "confidence_before_improvement": 0.0,
                    "confidence_after_improvement": 0.0,
                }],
                [{"phage_id": "T7"}], [], [], outputs,
            )

        self.assertEqual(len(ledger[0]["queries_attempted"]), 1)
        self.assertFalse(ledger[0]["literature_target_attempted"])
        self.assertIsNone(ledger[0]["literature_attempt_source"])


if __name__ == "__main__":
    unittest.main()
