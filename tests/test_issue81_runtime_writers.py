import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import compare_scores
import fetch_papers
import query_utils
import run_evidence_pipeline


class Issue81RuntimeWriterTests(unittest.TestCase):
    def test_query_slot_has_immutable_identity_and_executor_trace_fields(self):
        slot = query_utils.create_query_slot(
            "run-81",
            "current_run",
            "T7",
            "T7_AMR_VIRULENCE",
            "external_literature_route",
            1,
            "deterministic",
            "keyword_literature_search",
            query_obj={"europe_pmc_query": "T7 resistance"},
            slot_id="slot-81",
            normalized_query="T7 resistance",
            leaf_registry_key="T7_AMR_VIRULENCE",
            source_types_attempted=["exact_candidate_literature"],
            action_result_trace=[{"backend": "pubmed", "status": "ok"}],
        )
        for field in (
            "run_id", "scope", "slot_id", "candidate_id", "primary_leaf_claim_id",
            "route_type", "iteration", "proposal_source", "action_type", "state",
            "normalized_query_hash",
        ):
            self.assertIn(field, slot)
        self.assertEqual(slot["state"], "planned")
        self.assertTrue(slot["canonical_schema_valid"])

    def test_skipped_slot_requires_reason_trace(self):
        slot = query_utils.create_query_slot(
            "run-81",
            "current_run",
            "T7",
            "T7_AMR_VIRULENCE",
            "external_database_route",
            1,
            "deterministic",
            "database_lookup",
            query_obj={"query": "T7 AMR"},
            slot_id="slot-db-81",
            normalized_query="T7 AMR",
            leaf_registry_key="T7_AMR_VIRULENCE",
            state="skipped",
            state_reason_trace=[{
                "state": "skipped",
                "reason": "blocked_missing_database_executor",
            }],
        )
        self.assertEqual(slot["state"], "skipped")
        self.assertEqual(slot["state_reason_trace"][0]["reason"], "blocked_missing_database_executor")

    def test_non_literature_routes_are_blocked_before_literature_fetch(self):
        base = {
            "claim_id": "T7 AMR",
            "request_type": "fetchable_literature_gap",
            "priority": "high",
            "suggested_queries": [{"europe_pmc_query": "T7 AMR"}],
        }
        database_request = run_evidence_pipeline.annotate_request_fetchability(
            "T7", {**base, "claim_type": "amr_virulence"}
        )
        experimental_request = run_evidence_pipeline.annotate_request_fetchability(
            "T7", {**base, "claim_type": "host_evidence"}
        )
        self.assertFalse(database_request["fetch_allowed"])
        self.assertEqual(database_request["required_evidence_route"], "external_database_route")
        self.assertEqual(database_request["fetch_exclusion_reason"], "authoritative_database_lookup_required")
        self.assertFalse(experimental_request["fetch_allowed"])
        self.assertEqual(experimental_request["required_evidence_route"], "external_experimental_route")
        self.assertEqual(experimental_request["fetch_exclusion_reason"], "experimental_evidence_required")
        self.assertEqual(
            run_evidence_pipeline.EVIDENCE_ACTION_EXECUTORS["experimental_assay_required"],
            "experimental_validation_required",
        )

    def test_record_occurrence_has_run_and_backend_identity(self):
        record = fetch_papers.annotate_record_origin(
            {"database": "pubmed", "pmid": "12345", "title": "Evidence"},
            run_id="run-81",
            backend_request_id="request-81",
        )
        for field in (
            "run_id", "origin", "logical_query_id", "backend_request_id", "canonical_record_id"
        ):
            self.assertIn(field, record)
            self.assertTrue(record[field])
        self.assertEqual(record["origin"], "current_fetch")
        self.assertEqual(record["backend_request_id"], "request-81")

    def test_llm_event_ledger_counts_each_replanner_call(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs_dir = Path(temp_dir)
            (outputs_dir / "evidence_pipeline_run.json").write_text(
                json.dumps({"run_id": "run-81", "phases": {}}), encoding="utf-8"
            )
            (outputs_dir / "evidence_need_plan.json").write_text(
                json.dumps({
                    "llm_query_replanner": {
                        "items": [
                            {
                                "claim_id": f"claim-{index}",
                                "replanner_requested": True,
                                "replanner_type": "live_llm_query_replanner",
                                "live_call_attempted": True,
                                "replanner_executed": True,
                                "status": "ok" if index < 7 else "error",
                            }
                            for index in range(8)
                        ]
                    }
                }), encoding="utf-8"
            )
            final = {
                "outputs_dir": str(outputs_dir),
                "evidence_improvement_run_summary": {},
            }
            ledger = compare_scores.build_llm_event_ledger(final)
            final["llm_event_ledger"] = ledger
            usage = compare_scores.build_llm_usage(final)
            replanner_events = [
                event for event in ledger["events"] if event["stage"] == "query_replanner"
            ]
            self.assertEqual(len(replanner_events), 8)
            self.assertEqual(usage["totals"]["live_calls_attempted"], 8)
            self.assertEqual(usage["stages"]["query_replanner"]["succeeded"], 7)
            self.assertEqual(usage["stages"]["query_replanner"]["failed_calls"], 1)


if __name__ == "__main__":
    unittest.main()
