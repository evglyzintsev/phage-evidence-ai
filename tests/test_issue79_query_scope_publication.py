import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import query_utils  # noqa: E402
import run_evidence_pipeline  # noqa: E402


def query(**overrides):
    row = {
        "run_id": "run-current",
        "scope": "current_run",
        "state": "executed",
        "executed": True,
        "planned": True,
        "claim_id": "T7_AMR_VIRULENCE",
        "leaf_claim_id": "T7_AMR_VIRULENCE",
        "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
        "candidate_id": "T7",
        "query_iteration": 1,
        "slot_id": "T7_AMR_VIRULENCE::iteration-1::position-1",
        "logical_query_id": "logical-current-1",
        "backend_request_id": "backend-current-1",
        "normalized_query_hash": "hash-current-1",
        "query": '"T7" genome amr',
        "source": "Europe PMC",
        "records_found": 0,
        "action_type": "keyword_literature_search",
        "proposal_source": "deterministic",
        "action_result_trace": [],
    }
    row.update(overrides)
    return row


class Issue79QueryScopePublicationTests(unittest.TestCase):
    def test_canonical_record_has_explicit_scope_and_state(self):
        record = query_utils.build_canonical_query_record({
            "run_id": "run-1",
            "scope": "reused_history",
            "state": "executed",
            "slot_id": "slot-1",
            "logical_query_id": "logical-1",
            "candidate_id": "T7",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "leaf_registry_key": "amr_virulence",
            "source_types_attempted": ["exact_candidate_literature"],
            "action_type": "keyword_literature_search",
            "proposal_source": "deterministic",
            "normalized_query": "T7 genome amr",
            "state": "executed",
            "backend_request_ids": ["backend-1"],
            "action_result_trace": [],
        })
        self.assertEqual(record["run_id"], "run-1")
        self.assertEqual(record["scope"], "reused_history")
        self.assertEqual(record["state"], "executed")
        self.assertTrue(record["canonical_schema_valid"])

    def test_route_splits_current_work_from_reused_history(self):
        current = compare_scores.typed_score_query_lineage(
            "T7", {"claim_id": "T7 score reliability"}, [query()], include_nonexecuted=True
        )
        skipped = compare_scores.typed_score_query_lineage(
            "T7", {"claim_id": "T7 score reliability"}, [query(
                slot_id="T7_AMR_VIRULENCE::iteration-1::position-2",
                logical_query_id="logical-skipped-2",
                backend_request_id=None,
                state="skipped",
                executed=False,
            )], include_nonexecuted=True
        )
        reused = compare_scores.typed_score_query_lineage(
            "T7", {"claim_id": "T7 score reliability"}, [query(
                run_id="run-old",
                scope="reused_history",
                reuse_status="loaded_from_prior_fetch_attempt_manifest",
                slot_id="T7_AMR_VIRULENCE::old::position-1",
                logical_query_id="logical-old-1",
                backend_request_id="backend-old-1",
            )]
        )
        route = compare_scores.score_leaf_route(
            "T7",
            "T7_AMR_VIRULENCE",
            [],
            current + skipped,
            {"claim_id": "T7_AMR_VIRULENCE"},
            loaded_query_lineage=reused,
        )
        self.assertEqual(route["executed_slot_ids"], [query()["slot_id"]])
        self.assertIn("T7_AMR_VIRULENCE::iteration-1::position-2", route["planned_slot_ids"])
        self.assertIn("T7_AMR_VIRULENCE::old::position-1", route["reused_slot_ids"])
        self.assertNotIn("T7_AMR_VIRULENCE::old::position-1", route["query_slot_ids"])
        self.assertEqual(route["logical_queries_executed"], 1)

    def test_accounting_does_not_charge_reused_history_to_current_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = {
                "query_deduplication": {
                    "planned_query_slots": 1,
                    "query_slot_records": [{
                        "slot_id": query()["slot_id"],
                        "claim_id": query()["claim_id"],
                        "leaf_claim_id": query()["leaf_claim_id"],
                        "state": "executed",
                        "logical_query_id": query()["logical_query_id"],
                        "query_text": query()["query"],
                    }],
                }
            }
            Path(tmp, "evidence_need_plan.json").write_text(json.dumps(plan), encoding="utf-8")
            final = {
                "run_id": "run-current",
                "outputs_dir": tmp,
                "evidence_improvement_run_summary": {"run_id": "run-current"},
                "evidence_improvement_ledger": [{
                    "claim_id": "T7_AMR_VIRULENCE",
                    "leaf_claim_id": "T7_AMR_VIRULENCE",
                    "queries_attempted": [query(), query(
                        run_id="run-old",
                        scope="reused_history",
                        reuse_status="loaded_from_prior_fetch_attempt_manifest",
                        slot_id="T7_AMR_VIRULENCE::old::position-1",
                        logical_query_id="logical-old-1",
                        backend_request_id="backend-old-1",
                    )],
                }],
            }
            accounting = compare_scores.build_query_budget_accounting(final)
            self.assertEqual(accounting["logical_queries_generated"], 1)
            self.assertEqual(accounting["logical_queries_executed"], 1)
            self.assertEqual(accounting["reused_historical_logical_query_count"], 1)
            self.assertNotIn("logical-old-1", accounting["executed_logical_query_ids"])
            self.assertNotIn("T7_AMR_VIRULENCE::old::position-1", accounting["executed_slot_ids"])
            slot = accounting["query_slot_records"][0]
            self.assertEqual(slot["run_id"], "run-current")
            self.assertEqual(slot["scope"], "current_run")

    def test_pending_current_slot_blocks_publication_even_if_leaf_verdict_is_terminal(self):
        gate = compare_scores.build_score_leaf_publication_gate([{
            "phage_id": "T7",
            "external_evidence_route": {
                "leaf_routes": {
                    "T7_AMR_VIRULENCE": {
                        "leaf_audits_terminal": True,
                        "terminal_state": "target_reached",
                        "planned_slot_ids": ["slot-pending"],
                        "generated_slot_ids": [],
                        "executed_slot_ids": [],
                    }
                }
            },
        }])
        self.assertFalse(gate["audit_complete"])
        self.assertFalse(gate["client_publishable"])
        self.assertTrue(any(
            blocker["reason"] == "current_run_external_slots_pending"
            for blocker in gate["publication_blockers"]
        ))

    def test_planner_projection_rematerializes_execution_contract(self):
        slot = run_evidence_pipeline.canonicalize_planner_query_slot({
            "slot_id": "T7_AMR_VIRULENCE::iteration-1::position-1",
            "claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "required_domain": "amr_virulence",
            "strategy_class": "deterministic_base_search",
            "query_text": '"T7" genome amr',
            "iteration": 1,
            "position": 1,
            "state": "generated",
            "scope": "current_run",
            "run_id": "run-current",
            "backend_requests": [],
        })
        self.assertTrue(slot["canonical_schema_valid"])
        self.assertEqual(
            slot["proposal_source"], "deterministic_refinement"
        )
        self.assertTrue(slot["action_result_trace"])
        skipped = run_evidence_pipeline.canonicalize_planner_query_slot({
            **slot,
            "slot_id": "T7_AMR_VIRULENCE::iteration-1::position-2",
            "logical_query_id": None,
            "query_text": None,
            "state": "skipped",
        }, run_id="run-current")
        self.assertEqual(skipped["state"], "skipped")
        self.assertTrue(skipped["action_result_trace"])


if __name__ == "__main__":
    unittest.main()
