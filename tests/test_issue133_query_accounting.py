import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402


class Issue133QueryAccountingTests(unittest.TestCase):
    def test_same_text_slots_remain_separate_by_leaf_owner(self):
        executed_slot = "FuturePhage_LYSOGENY::external_literature_route::iteration-1::position-1"
        skipped_slot = "FuturePhage_LIFECYCLE::external_literature_route::iteration-1::position-1"
        final = {
            "current_run_id": "run-test",
            "evidence_improvement_run_summary": {
                "run_id": "run-test",
                "max_queries_per_iteration": 2,
            },
            "evidence_improvement_ledger": [{
                "claim_id": "FuturePhage score reliability",
                "queries_attempted": [
                    {
                        "query": "same candidate query",
                        "logical_query_id": "logical-shared",
                        "leaf_claim_id": "FuturePhage_LYSOGENY",
                        "primary_leaf_claim_id": "FuturePhage_LYSOGENY",
                        "slot_id": executed_slot,
                        "query_iteration": 1,
                        "source": "Europe PMC",
                        "backend_request_id": "backend-epmc",
                        "planned": True,
                        "executed": True,
                    },
                    {
                        "query": "same candidate query",
                        "logical_query_id": "logical-shared",
                        "leaf_claim_id": "FuturePhage_LYSOGENY",
                        "primary_leaf_claim_id": "FuturePhage_LYSOGENY",
                        "slot_id": executed_slot,
                        "query_iteration": 1,
                        "source": "PubMed",
                        "backend_request_id": "backend-pubmed",
                        "planned": True,
                        "executed": True,
                    },
                    {
                        "query": "same candidate query",
                        "logical_query_id": "logical-shared",
                        "leaf_claim_id": "FuturePhage_LIFECYCLE",
                        "primary_leaf_claim_id": "FuturePhage_LIFECYCLE",
                        "slot_id": skipped_slot,
                        "query_iteration": 1,
                        "state": "skipped",
                        "planned": False,
                        "executed": False,
                    },
                ],
            }],
        }
        accounting = compare_scores.build_query_budget_accounting(final)
        self.assertEqual(accounting["backend_requests_executed"], 2)
        self.assertEqual(accounting["logical_queries_executed"], 1)
        self.assertEqual(accounting["executed_slot_ids"], [executed_slot])
        self.assertNotIn(skipped_slot, accounting["current_generated_slot_ids"])
        self.assertEqual(len(accounting["logical_query_records"]), 1)
        self.assertEqual(
            len({
                row["logical_query_id"]
                for row in accounting["logical_query_records"]
            }),
            len(accounting["logical_query_records"]),
        )

    def test_skipped_plan_slot_is_not_materialized_as_logical_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            skipped_slot = {
                "slot_id": "FuturePhage_LIFECYCLE::iteration-1::position-1",
                "logical_query_id": "logical-shared",
                "claim_id": "FuturePhage_LIFECYCLE",
                "leaf_claim_id": "FuturePhage_LIFECYCLE",
                "primary_leaf_claim_id": "FuturePhage_LYSOGENY",
                "candidate_id": "FuturePhage",
                "iteration": 1,
                "state": "skipped",
                "run_id": "run-test",
                "scope": "current_run",
                "route": "literature",
                "budget_source": "base",
                "normalized_query": "",
                "backend_requests": [],
                "stop_reason": "semantic_duplicate",
            }
            (output_dir / "evidence_need_plan.json").write_text(
                json.dumps({
                    "query_deduplication": {
                        "query_slot_records": [skipped_slot],
                        "planned_query_slots": 1,
                    },
                }),
                encoding="utf-8",
            )
            final = {
                "outputs_dir": str(output_dir),
                "current_run_id": "run-test",
                "evidence_improvement_run_summary": {
                    "run_id": "run-test",
                    "max_queries_per_iteration": 1,
                },
                "evidence_improvement_ledger": [],
            }
            accounting = compare_scores.build_query_budget_accounting(final)
        self.assertEqual(accounting["logical_query_records"], [])
        self.assertEqual(len(accounting["query_slot_records"]), 1)
        self.assertEqual(
            accounting["query_slot_records"][0]["slot_id"],
            skipped_slot["slot_id"],
        )
        self.assertEqual(accounting["query_slot_records"][0]["state"], "skipped")


if __name__ == "__main__":
    unittest.main()
