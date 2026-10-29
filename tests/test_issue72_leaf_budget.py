import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


SCORE_LEAVES = (
    ("AMR_VIRULENCE", "amr_virulence"),
    ("LYSOGENY_MARKERS", "temperate_lifestyle_risk"),
    ("TRANSDUCTION_SAFETY", "transduction_safety"),
)


def score_queries(candidate="T7"):
    queries = []
    slots = []
    for leaf_suffix, claim_type in SCORE_LEAVES:
        leaf_id = f"{candidate}_{leaf_suffix}"
        for position in (1, 2):
            logical_id = f"logical-{leaf_suffix.lower()}-{position}"
            slot_id = f"slot-{leaf_suffix.lower()}-{position}"
            slots.append({
                "slot_id": slot_id,
                "claim_id": f"{candidate} score reliability",
                "leaf_claim_id": leaf_id,
                "primary_leaf_claim_id": leaf_id,
                "candidate_id": candidate,
                "budget_source": "base",
                "state": "executed",
                "logical_query_id": logical_id,
                "route": "literature",
                "iteration": 1,
                "position": position,
                "normalized_query": f"{candidate} {claim_type} query {position}",
                "backend_requests": [],
                "stop_reason": None,
            })
            for backend in ("Europe PMC", "PubMed"):
                queries.append({
                    "claim_id": f"{candidate} score reliability",
                    "leaf_claim_id": leaf_id,
                    "primary_leaf_claim_id": leaf_id,
                    "candidate_id": candidate,
                    "claim_type": claim_type,
                    "evidence_domain": "genomic_score",
                    "required_domain": "genomic_score",
                    "strategy_class": "deterministic_base_search",
                    "normalized_query_hash": f"hash-{leaf_suffix.lower()}-{position}",
                    "logical_query_id": logical_id,
                    "logical_query_text": f"{candidate} {claim_type} query {position}",
                    "query": f"{candidate} {claim_type} query {position}",
                    "query_iteration": 1,
                    "slot_id": slot_id,
                    "source": backend,
                    "backend_call_id": f"backend-{leaf_suffix.lower()}-{position}-{backend.lower().replace(' ', '-')}",
                    "query_id": f"query-{leaf_suffix.lower()}-{position}-{backend.lower().replace(' ', '-')}" ,
                    "planned": True,
                    "executed": True,
                    "records_found": 0,
                    "records_after_identity_filter": 0,
                    "records_after_domain_filter": 0,
                    "records_after_directness_filter": 0,
                })
    return queries, slots


class Issue72LeafBudgetTests(unittest.TestCase):
    def test_three_leaf_capacity_is_sum_of_leaf_slots(self):
        queries, slots = score_queries()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {
                    "planned_query_slots": len(slots),
                    "query_slot_records": slots,
                },
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "queries_attempted": queries,
                }],
            }
            accounting = compare_scores.build_query_budget_accounting(final)

        by_key = {
            (row["budget_scope"], row["claim_or_leaf_id"]): row
            for row in accounting["budget_ledger"]
        }
        self.assertEqual(len(by_key), 4)
        for suffix, _ in SCORE_LEAVES:
            row = by_key[("leaf_claim", f"T7_{suffix}")]
            self.assertEqual(row["logical_queries_executed"], 2)
            self.assertEqual(row["backend_requests_executed"], 4)
            self.assertEqual(row["max_logical_queries"], 2)
            self.assertEqual(row["maximum_backend_requests"], 4)
            self.assertTrue(row["within_budget"])
        aggregate = by_key[("candidate_aggregate", "T7 score reliability")]
        self.assertEqual(aggregate["logical_queries_executed"], 6)
        self.assertEqual(aggregate["backend_requests_executed"], 12)
        self.assertEqual(aggregate["max_logical_queries"], 6)
        self.assertEqual(aggregate["maximum_backend_requests"], 12)
        self.assertTrue(aggregate["within_budget"])
        self.assertEqual(accounting["query_budget_violation_count"], 0)

    def test_budget_verifier_rejects_stale_capacity_and_violation_alias(self):
        queries, slots = score_queries()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {
                    "planned_query_slots": len(slots),
                    "query_slot_records": slots,
                },
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "queries_attempted": queries,
                }],
            }
            accounting = compare_scores.build_query_budget_accounting(final)
        accounting["budget_ledger"][-1]["max_logical_queries"] = 2
        errors = []
        verify_audit_integrity.verify_query_budget_accounting(
            accounting,
            {"query_budget_accounting": accounting, "evidence_improvement_run_summary": {
                "query_iterations": accounting["total_iterations"],
                "total_logical_queries": accounting["total_logical_queries"],
                "total_backend_calls": accounting["total_backend_calls"],
            }},
            errors,
        )
        self.assertTrue(any("stale max_logical_queries" in error for error in errors))

    def test_typed_lineage_counts_logical_query_once_with_two_backends(self):
        queries, _ = score_queries()
        lineage = compare_scores.typed_score_query_lineage(
            "T7",
            {"claim_id": "T7 score reliability"},
            queries[:4],
        )
        self.assertEqual(len(lineage), 2)
        self.assertEqual(sum(row["backend_requests_executed"] for row in lineage), 4)
        self.assertTrue(all("queries_executed" not in row for row in lineage))

    def test_pending_leaf_keeps_score_aggregate_pending_and_separate(self):
        queries, _ = score_queries()
        phage = {
            "phage_id": "T7",
            "reported_score_claims": [
                {"claim_id": "T7_AMR_VIRULENCE", "claim_type": "amr_virulence", "leaf_claim_id": "T7_AMR_VIRULENCE"},
                {"claim_id": "T7_LYSOGENY_MARKERS", "claim_type": "temperate_lifestyle_risk", "leaf_claim_id": "T7_LYSOGENY_MARKERS"},
                {"claim_id": "T7_TRANSDUCTION_SAFETY", "claim_type": "transduction_safety", "leaf_claim_id": "T7_TRANSDUCTION_SAFETY"},
            ],
        }
        route = compare_scores.build_external_score_validation_route(
            phage,
            {"claim_id": "T7 score reliability", "target_confidence": 0.90, "queries_attempted": queries},
            [],
        )
        external = route["external_evidence_route"]
        self.assertEqual(set(external["leaf_routes"]), {f"T7_{suffix}" for suffix, _ in SCORE_LEAVES})
        self.assertEqual(external["logical_queries_executed"], 6)
        self.assertEqual(external["backend_requests_executed"], 12)
        self.assertEqual(external["terminal_state"], "pending_replan")
        self.assertTrue(all(row["terminal_state"] == "pending_replan" for row in external["leaf_routes"].values()))
        self.assertNotIn("T7_GENOME_QUALITY", external["leaf_routes"])

    def test_reused_queries_do_not_count_as_current_execution(self):
        queries, _ = score_queries()
        reused = [dict(query, reuse_status="loaded_from_prior_fetch_attempt_manifest") for query in queries]
        phage = {
            "phage_id": "T7",
            "reported_score_claims": [
                {"claim_id": "T7_AMR_VIRULENCE", "claim_type": "amr_virulence", "leaf_claim_id": "T7_AMR_VIRULENCE"},
                {"claim_id": "T7_LYSOGENY_MARKERS", "claim_type": "temperate_lifestyle_risk", "leaf_claim_id": "T7_LYSOGENY_MARKERS"},
                {"claim_id": "T7_TRANSDUCTION_SAFETY", "claim_type": "transduction_safety", "leaf_claim_id": "T7_TRANSDUCTION_SAFETY"},
            ],
        }
        route = compare_scores.build_external_score_validation_route(
            phage,
            {"claim_id": "T7 score reliability", "target_confidence": 0.90, "queries_attempted": [], "queries_loaded_or_reused": reused},
            [],
        )["external_evidence_route"]
        self.assertFalse(route["live_execution"])
        self.assertEqual(route["logical_queries_executed"], 0)
        self.assertEqual(route["backend_requests_executed"], 0)
        self.assertEqual(route["logical_queries_loaded_or_reused"], 6)
        self.assertEqual(route["backend_requests_loaded_or_reused"], 12)
        self.assertTrue(all(row["route_state"] == "audited_loaded_evidence" for row in route["leaf_routes"].values()))
        self.assertTrue(all(not row["logical_query_ids"] for row in route["leaf_routes"].values()))

    def test_iterative_artifact_groups_traces_by_leaf_and_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            traces = []
            for suffix, _ in SCORE_LEAVES:
                leaf_id = f"T7_{suffix}"
                traces.append({
                    "claim_id": "T7 score reliability",
                    "leaf_claim_id": leaf_id,
                    "query_id": f"q-{suffix}",
                    "logical_query_id": f"logical-{suffix}",
                    "backend_request_ids": [f"epmc-{suffix}", f"pubmed-{suffix}"],
                    "query_slot_ids": [f"slot-{suffix}"],
                    "iteration_number": 1,
                    "query": f"T7 {suffix}",
                    "query_reason": "exact_candidate_domain_query",
                    "records_found": 0,
                    "records_after_identity_filter": 0,
                    "records_after_domain_filter": 0,
                    "records_after_directness_filter": 0,
                    "rejection_reason_counts": {},
                    "refined_next_query": True,
                    "refinement_trigger": "zero_usable_evidence_links",
                    "query_diff_reason": "initial exact-candidate/domain strategy",
                    "confidence_before": 0.3,
                    "confidence_after": 0.3,
                    "stop_reason": "pending_bounded_query_replanner",
                    "records_returned": 0,
                    "identity_survivors": 0,
                    "domain_survivors": 0,
                    "directness_survivors": 0,
                    "next_action": "run_bounded_query_replanner",
                    "iteration_outcome": "pending_replan",
                })
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"iterative": {"claim_traces": traces}},
            }), encoding="utf-8")
            artifact = compare_scores.build_iterative_fetch_trace_artifact({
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
                "evidence_improvement_ledger": [],
            })
        self.assertEqual(len(artifact["leaf_iteration_traces"]), 3)
        self.assertEqual({row["leaf_claim_id"] for row in artifact["leaf_iteration_traces"]}, {f"T7_{suffix}" for suffix, _ in SCORE_LEAVES})
        self.assertTrue(all(row["iteration_outcome"] == "pending_replan" for row in artifact["leaf_iteration_traces"]))


if __name__ == "__main__":
    unittest.main()
