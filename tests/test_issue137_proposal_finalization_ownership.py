import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import query_utils  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


FIXTURE = (
    ROOT / "tests" / "fixtures"
    / "run_bac8639_replanner_fallback.json"
)


class ProposalAndFinalizationOwnershipTests(unittest.TestCase):
    def test_exact_failed_calls_are_owned_by_deterministic_fallback(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(len(fixture["failed_calls"]), 10)
        self.assertEqual(len(fixture["fallback_query_rows"]), 10)
        failed_ids = {row["call_id"] for row in fixture["failed_calls"]}
        slots = []
        for row in fixture["fallback_query_rows"]:
            query = {
                **row,
                "proposal_source": (
                    "deterministic_fallback_after_llm_failure"
                ),
                "raw_proposal_text": row["query_text"],
                "compiled_identity_expanded_text": row["query_text"],
                "europe_pmc_query": row["query_text"],
                "pubmed_query": row["query_text"],
                "fallback_reason": fixture["fallback_reason"],
                "deterministic_strategy_version": fixture[
                    "strategy_version"
                ],
            }
            lineage = query_utils.proposal_lineage(
                query, slot_ids=[row["slot_id"]],
                execution_result={"state": "generated"},
            )
            slots.append({
                **query,
                "proposal_id": lineage["proposal_id"],
                "proposal_lineage": lineage,
                "state": "generated",
                "live_call_id": None,
            })
            self.assertTrue(
                set(row["triggering_failed_llm_call_ids"]) <= failed_ids
            )
            self.assertIsNone(lineage["proposal_event_id"])

        events = [{
            "event_id": row["call_id"],
            "run_id": fixture["run_id"],
            "stage": "query_replanner",
            "attempted": True,
            "structured_output_parsed": False,
            "status": row["status"],
            "proposed_queries": [],
            "proposals_accepted": 0,
            "durably_assigned_query_slots": 0,
            "query_slots_executed": 0,
        } for row in fixture["failed_calls"]]
        errors = []
        verify_audit_integrity.verify_live_query_proposal_lineage({
            "run_id": fixture["run_id"],
            "current_run_id": fixture["run_id"],
            "llm_event_ledger": {"events": events},
            "query_budget_accounting": {"query_slot_records": slots},
        }, errors)
        self.assertEqual(errors, [])

    def test_failed_replanner_returns_fallback_without_live_owner(self):
        execution = {
            "status": "parse_error_exhausted",
            "error": "No JSON object found in LLM response",
            "attempt_ids": ["llm-call-1", "llm-call-2"],
            "attempt_statuses": [
                "parse_error_retryable", "parse_error_exhausted"
            ],
            "live_call_attempted": True,
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            run_evidence_pipeline.evidence_audit,
            "run_scoped_llm_json_call",
            return_value=execution,
        ):
            result = run_evidence_pipeline.call_llm_query_replanner(
                SimpleNamespace(
                    outputs_dir=tmp,
                    use_qwen8_judge=False,
                    llm_judge_model="fixture-model",
                    no_llm_judge_cache=True,
                    refresh_llm_judge_cache=False,
                    llm_timeout=1,
                ),
                {"claim_id": "T3_LIFECYCLE_BEHAVIOUR"},
                "T3", {}, ["deterministic query"], 1,
            )
        self.assertFalse(result["parsed_success"])
        self.assertIsNone(result["live_call_id"])
        self.assertEqual(
            result["triggering_failed_llm_call_ids"],
            ["llm-call-1", "llm-call-2"],
        )
        self.assertEqual(
            result["refined_query_variants"], ["deterministic query"]
        )

    def test_no_failed_call_cannot_be_labeled_llm_failure_fallback(self):
        args = SimpleNamespace(
            llm_query_replanner_enabled=True,
            _llm_query_replanner_used_total=0,
            _llm_query_replanner_used_by_claim={},
            max_llm_query_replans_per_claim=3,
            max_llm_query_replans_total=18,
            _replanner_active_claim_is_core=True,
            _replanner_core_claims_pending=0,
        )
        no_call_result = {
            "refined_query_variants": ['"Phage T7" lytic'],
            "reason": "LLM budget unavailable",
            "parsed_success": False,
            "live_call_attempted": False,
            "live_call_id": None,
            "triggering_failed_llm_call_ids": [],
            "status": "budget_unavailable",
        }
        with mock.patch.object(
            run_evidence_pipeline,
            "call_llm_query_replanner",
            return_value=no_call_result,
        ):
            refined, _reason = run_evidence_pipeline.refined_queries_for_request(
                {
                    "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                    "leaf_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                    "claim_type": "lifestyle_safety",
                    "suggested_queries": [],
                },
                "T7",
                {},
                {
                    "records_found": 0,
                    "records_after_identity_filter": 0,
                    "records_after_directness_filter": 0,
                    "evidence_link_count": 0,
                    "more_fetching_can_help": True,
                },
                4,
                2,
                args,
            )
        self.assertTrue(refined)
        self.assertEqual(
            {row["proposal_source"] for row in refined},
            {"deterministic_refinement"},
        )
        trace = refined[0]["llm_query_replanner"]
        self.assertEqual(trace["proposal_source"], "deterministic_refinement")
        self.assertEqual(
            trace["replanner_type"], "deterministic_query_refinement"
        )
        self.assertEqual(trace["deterministic_fallback_proposals_generated"], 0)

    def test_successful_live_proposal_preserves_transformation_lineage(self):
        raw = '"Phage T7" AND (Lytic OR VIRULENT)'
        compiled = (
            '("Phage T7" AND (Lytic OR VIRULENT)) AND '
            '("NC_001604.1" OR "Enterobacteria phage T7")'
        )
        query = {
            "proposal_source": "live_llm",
            "proposal_event_id": "run-live:llm-call-1",
            "live_call_id": "run-live:llm-call-1",
            "raw_proposal_text": raw,
            "compiled_identity_expanded_text": compiled,
            "europe_pmc_query": compiled,
            "pubmed_query": compiled,
        }
        lineage = query_utils.proposal_lineage(
            query, slot_ids=["slot-live"],
            execution_result={"state": "executed"},
        )
        request = {
            "backend_request_id": "pubmed-1",
            "proposal_id": lineage["proposal_id"],
            "compiled_query_id": lineage["compiled_query_id"],
            "backend": "PubMed",
        }
        errors = []
        verify_audit_integrity.verify_live_query_proposal_lineage({
            "run_id": "run-live",
            "current_run_id": "run-live",
            "llm_event_ledger": {"events": [{
                "event_id": "run-live:llm-call-1",
                "run_id": "run-live",
                "stage": "query_replanner",
                "attempted": True,
                "structured_output_parsed": True,
                "proposed_queries": [raw],
                "proposals_accepted": 1,
                "durably_assigned_query_slots": 1,
                "query_slots_executed": 1,
            }]},
            "query_budget_accounting": {"query_slot_records": [{
                **query,
                "slot_id": "slot-live",
                "proposal_id": lineage["proposal_id"],
                "proposal_lineage": lineage,
                "accepted_query_or_action_id": "accepted-live-1",
                "backend_requests": [request],
                "state": "executed",
            }]},
        }, errors)
        self.assertEqual(errors, [])
        self.assertEqual(
            lineage["normalized_logical_query"],
            query_utils.normalize_query_text(compiled),
        )
        self.assertNotEqual(raw, compiled)

    def test_verification_sidecar_preserves_both_error_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "ranking_validation_report.json",
                "ranking_validation_report.md",
                "ranking_validation_report_full.md",
            ):
                (root / name).write_text("{}", encoding="utf-8")
            sidecar = run_evidence_pipeline.write_verification_sidecar(
                root,
                {
                    "passed": False,
                    "strict": True,
                    "strict_passed": False,
                    "errors": ["scientific error", "finalization error"],
                    "scientific_verifier_errors": ["scientific error"],
                    "finalization_verifier_errors": ["finalization error"],
                },
                report_generation_count=1,
                verifier_count=1,
            )
        self.assertEqual(sidecar["error_count"], len(sidecar["errors"]))
        self.assertEqual(
            sidecar["scientific_verifier_errors"], ["scientific error"]
        )
        self.assertEqual(
            sidecar["finalization_verifier_errors"],
            ["finalization error"],
        )

    def test_scoped_publication_has_one_final_owner_and_three_children(self):
        leaf_ids = [
            "T3_AMR_VIRULENCE",
            "T3_GENOMIC_LYSOGENY_MARKERS",
            "T3_LIFECYCLE_BEHAVIOUR",
        ]
        ledger = [{
            "leaf_claim_id": leaf_id,
            "state": "supported",
            "directional_confidence": {"supports": 0.95},
        } for leaf_id in leaf_ids]
        report = {
            "audit_scope": "genomic_safety_schema_parent_only",
            "primary_score_parent_assessment": {
                "canonical_material_leaf_ledger": ledger,
                "candidate_assessments": [{
                    "candidate_id": "T3",
                    "direct_leaf_claim_ids": leaf_ids,
                }],
                "all_execution_complete": True,
                "all_external_assessments_complete": True,
                "all_required_leaf_confidence_targets_achieved": True,
            },
            "score_leaf_publication_gate": {
                "canonical_material_leaf_ledger": ledger,
                "required_leaf_counts": {
                    "supported": 3,
                    "weakened": 0,
                    "contradicted": 0,
                    "terminal_evidence_insufficient": 0,
                    "pending_automated_action": 0,
                    "technical_blocker": 0,
                    "total": 3,
                    "reconciles": True,
                },
                "audit_complete": True,
                "execution_complete": True,
                "scientific_validation_complete": True,
                "target_confidence_achieved": True,
                "scientifically_eligible_for_client_report": True,
                "publication_eligible_pending_strict_verification": True,
            },
            "audit_complete": True,
            "execution_complete": True,
            "scientific_validation_complete": True,
            "target_confidence_achieved": True,
            "selected_scope_execution_complete": True,
            "selected_scope_assessment_complete": True,
            "selected_scope_positive_validation_achieved": True,
            "selected_scope_target_confidence_achieved": True,
            "client_report_valid": True,
            "whole_delfi_assessment_complete": False,
            "scientifically_eligible_for_client_report": True,
            "publication_eligible_pending_strict_verification": True,
            "strict_verification_passed": True,
            "report_valid": True,
            "client_publishable": True,
            "external_validation_achieved": True,
            "external_validation": {},
            "developer_only_whole_delfi_projection": {
                "scope": "whole_delfi_not_audited",
                "authoritative_for_selected_scope": False,
            },
        }
        errors = []
        verify_audit_integrity.verify_score_leaf_publication_gate(
            report, errors
        )
        self.assertEqual(errors, [])
        self.assertNotIn(
            "client_publishable", report["score_leaf_publication_gate"]
        )
        self.assertNotIn("claim_level_score_validation", report)

    def test_atomic_projection_replaces_files_in_existing_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            destination = root / "destination"
            (source / "nested").mkdir(parents=True)
            (destination / "nested").mkdir(parents=True)
            (source / "nested" / "shared.json").write_text(
                "new", encoding="utf-8"
            )
            (destination / "nested" / "shared.json").write_text(
                "old", encoding="utf-8"
            )
            (destination / "preserved.json").write_text(
                "preserved", encoding="utf-8"
            )
            strategies = run_evidence_pipeline._atomic_project_tree(
                source, destination
            )
            self.assertEqual(
                (destination / "nested" / "shared.json").read_text(
                    encoding="utf-8"
                ),
                "new",
            )
            self.assertEqual(
                (destination / "preserved.json").read_text(
                    encoding="utf-8"
                ),
                "preserved",
            )
            self.assertEqual(len(strategies), 1)
            self.assertEqual(list(destination.rglob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
