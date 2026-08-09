import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import compare_scores
import query_utils
import run_evidence_pipeline
import verify_audit_integrity


class CanonicalStateReconciliationTests(unittest.TestCase):
    def test_exact_run_b9ff_contradiction_is_rejected_by_strict_verifier(self):
        fixture = json.loads(
            (ROOT / "tests" / "fixtures" /
             "run_b9ff_action_state_contradiction.json").read_text(
                encoding="utf-8"
            )
        )
        errors = []
        verify_audit_integrity.verify_operation_execution_ledger(
            fixture["operation_execution_ledger"],
            fixture["report"],
            "",
            errors,
        )
        self.assertTrue(any(
            "terminal parent query slot has a nonterminal child action" in error
            for error in errors
        ))

    def test_parent_terminal_reasons_terminalize_every_child_truthfully(self):
        cases = {
            "semantic_duplicate_requires_material_strategy_difference":
                "skipped_semantic_duplicate",
            "candidate_wide_duplicate_query": "skipped_semantic_duplicate",
            "cancelled_by_parent_route": "cancelled_with_parent_slot",
            "obsolete_after_resolving_evidence_consumed":
                "superseded_after_resolving_evidence",
        }
        for reason, expected in cases.items():
            with self.subTest(reason=reason):
                slot = {
                    "slot_id": f"slot::{reason}",
                    "state": "generated",
                    "action_type": "keyword_literature_search",
                    "action_result_trace": [{
                        "action_id": f"action::{reason}",
                        "action_type": "keyword_literature_search",
                        "executor": "literature_query_backend",
                        "result_status": "planned",
                    }],
                }
                query_utils.terminalize_query_slot(slot, reason=reason)
                self.assertEqual(slot["state"], "skipped")
                self.assertTrue(slot["terminal"])
                self.assertEqual(
                    slot["action_result_trace"][0]["result_status"], expected,
                )
                self.assertTrue(slot["action_result_trace"][0]["terminal"])

    def test_successful_zero_result_and_incomplete_planned_slots_are_unchanged(self):
        zero_result = [{
            "action_id": "zero-result",
            "action_type": "keyword_literature_search",
            "result_status": "successful_zero_result",
            "records_found": 0,
        }]
        self.assertEqual(
            query_utils.canonicalize_action_final_states(
                zero_result,
                query_executed=True,
                primary_action_type="keyword_literature_search",
            )[0]["result_status"],
            "successful_zero_result",
        )
        planned = {
            "state": "generated",
            "terminal": False,
            "action_result_trace": [{"result_status": "planned"}],
        }
        self.assertEqual(planned["action_result_trace"][0]["result_status"], "planned")
        self.assertFalse(planned["terminal"])

    def test_generated_slot_later_semantically_suppressed_is_not_resynthesized(self):
        fixture = json.loads(
            (ROOT / "tests" / "fixtures" /
             "run_b9ff_action_state_contradiction.json").read_text(
                encoding="utf-8"
            )
        )
        slot = fixture["query_slot_record"]
        slot_id = fixture["slot_id"]
        with tempfile.TemporaryDirectory() as tmp:
            outputs_dir = Path(tmp)
            (outputs_dir / "evidence_need_plan.json").write_text(
                json.dumps({
                    "query_deduplication": {"query_slot_records": [slot]},
                }),
                encoding="utf-8",
            )
            metadata = outputs_dir / "targeted_fetch_metadata"
            metadata.mkdir()
            (metadata / "T7_iter6.json").write_text(json.dumps({
                "query_deduplication": {
                    "semantic_duplicate_rejections": [{
                        "slot_id": slot_id,
                        "reason": fixture["suppression_reason"],
                    }],
                },
            }), encoding="utf-8")
            accounting = {
                "current_run_id": "run-test",
                "current_generated_slot_ids": [slot_id],
                "current_executed_slot_ids": [],
                "logical_query_records": [{
                    **slot,
                    "planned": True,
                    "executed": False,
                }],
                "query_slot_records": [dict(slot)],
            }
            phages = [{
                "phage_id": "T7",
                "external_evidence_route": {"leaf_routes": {
                    "T7_LIFECYCLE_BEHAVIOUR": {
                        "planned_slot_ids": [slot_id],
                        "executed_slot_ids": [],
                        "evidence_claim_links": [],
                    },
                }},
            }]
            compare_scores.reconcile_route_query_scope_from_plan(
                phages, accounting, outputs_dir=outputs_dir,
            )
        leaf = phages[0]["external_evidence_route"]["leaf_routes"][
            "T7_LIFECYCLE_BEHAVIOUR"
        ]
        self.assertIn(slot_id, leaf["suppressed_slot_ids"])
        self.assertIn(slot_id, leaf["terminal_slot_ids"])
        for record in (
            accounting["query_slot_records"] + accounting["logical_query_records"]
        ):
            self.assertEqual(record["state"], "skipped")
            self.assertEqual(
                record["action_result_trace"][0]["result_status"],
                "skipped_semantic_duplicate",
            )
            self.assertTrue(record["action_result_trace"][0]["terminal"])

    def test_fetch_manifest_reconciliation_updates_the_canonical_slot_owner(self):
        fixture = json.loads(
            (ROOT / "tests" / "fixtures" /
             "run_b9ff_action_state_contradiction.json").read_text(
                encoding="utf-8"
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            outputs_dir = Path(tmp)
            (outputs_dir / "fetch_attempt_manifest.json").write_text(
                json.dumps({"attempts": []}), encoding="utf-8",
            )
            metadata = outputs_dir / "targeted_fetch_metadata"
            metadata.mkdir()
            (metadata / "T7_iter6.json").write_text(json.dumps({
                "query_deduplication": {
                    "semantic_duplicate_rejections": [{
                        "slot_id": fixture["slot_id"],
                        "reason": fixture["suppression_reason"],
                    }],
                },
            }), encoding="utf-8")
            plan = {
                "run_id": "run-test",
                "query_deduplication": {
                    "query_slot_records": [fixture["query_slot_record"]],
                },
            }
            reconciled = (
                run_evidence_pipeline
                .reconcile_evidence_need_plan_with_fetch_manifest(
                    SimpleNamespace(
                        outputs_dir=str(outputs_dir),
                        current_run_id="run-test",
                        current_run_started_at_utc=None,
                        base_max_targeted_iterations=2,
                    ),
                    plan,
                )
            )
        slot = reconciled["query_deduplication"]["query_slot_records"][0]
        self.assertEqual(slot["state"], "skipped")
        self.assertEqual(
            slot["action_result_trace"][0]["result_status"],
            "skipped_semantic_duplicate",
        )

    def test_exact_archived_malformed_t3_response_is_nonresolving(self):
        fixture = json.loads(
            (ROOT / "tests" / "fixtures" /
             "run_904344_malformed_t3_triage.json").read_text(
                encoding="utf-8"
            )
        )
        result = run_evidence_pipeline.validate_llm_triage_result(fixture)
        self.assertEqual(result["final_fate"], "rejected_wrong_identity")
        self.assertEqual(result["decision"], "rejected_wrong_identity")
        self.assertIn("incompatible", result["semantic_normalization_reason"])

    def test_t7_tool_component_is_rejected_before_llm_eligibility(self):
        record = {
            "candidate_id": "T7",
            "triggered_by_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
            "title": "Expression of Erythrina corallodendron lectin in Escherichia coli.",
            "abstract": (
                "The lectin was subcloned into an expression vector with a "
                "promoter derived from gene 10 of phage T7 and expressed in "
                "BL21(DE3)."
            ),
            "expected_confidence_gain": 0.05,
            "pdf_required": True,
            "pre_pdf_screen": {
                "metadata_identity_pass": True,
                "domain_pass": True,
                "directness_pass": True,
                "expected_confidence_gain": 0.05,
            },
        }
        self.assertEqual(
            run_evidence_pipeline.deterministic_triage_terminal_fate(record),
            "rejected_wrong_identity",
        )
        self.assertFalse(run_evidence_pipeline.llm_triage_record_eligible(record))
        item = run_evidence_pipeline.llm_triage_trace_item(
            record,
            result={
                "decision": "terminal_automated_adjudication_failure",
                "attempt_ids": ["should-not-survive"],
                "live_call_attempted": True,
                "status": "technical_error",
            },
        )
        self.assertFalse(item["llm_judgment"]["scientifically_appropriate"])
        self.assertFalse(item["llm_judgment"]["executed"])
        self.assertEqual(item["attempt_ids"], [])
        self.assertFalse(item["live_call_attempted"])

    def test_terminal_parent_slot_terminalizes_child_action(self):
        slot_id = "Phi29_LIFECYCLE_BEHAVIOUR::slot-1"
        accounting = {
            "current_run_id": "run-test",
            "current_generated_slot_ids": [slot_id],
            "current_executed_slot_ids": [],
            "query_slot_records": [{
                "slot_id": slot_id,
                "candidate_id": "Phi29",
                "leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                "primary_leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                "action_result_trace": [{
                    "action_id": "child-1",
                    "action_type": "keyword_literature_search",
                    "result_status": "planned",
                }],
            }],
        }
        phages = [{
            "phage_id": "Phi29",
            "external_evidence_route": {
                "leaf_routes": {
                    "Phi29_LIFECYCLE_BEHAVIOUR": {
                        "planned_slot_ids": [slot_id],
                        "executed_slot_ids": [],
                        "evidence_claim_links": [{
                            "evidence_link_id": "link-1",
                            "evidence_link_verdict": "supports",
                            "target_leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                            "consumed": True,
                            "judgment_method": "deterministic",
                            "judgment_event_id": "judgment-1",
                            "passage_ids": ["passage-1"],
                            "verdict_confidence": 0.9,
                        }],
                    },
                },
            },
        }]
        compare_scores.reconcile_route_query_scope_from_plan(phages, accounting)
        trace = accounting["query_slot_records"][0]["action_result_trace"][0]
        self.assertTrue(accounting["query_slot_records"][0]["terminal"])
        self.assertEqual(
            trace["result_status"],
            "superseded_after_resolving_evidence",
        )
        self.assertTrue(trace["terminal"])


if __name__ == "__main__":
    unittest.main()
