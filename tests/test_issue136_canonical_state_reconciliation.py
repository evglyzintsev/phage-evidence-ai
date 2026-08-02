import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import compare_scores
import run_evidence_pipeline


class CanonicalStateReconciliationTests(unittest.TestCase):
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
