import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, "scripts")

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue55AccountingTests(unittest.TestCase):
    def test_planned_capacity_is_separate_from_23_generated_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            query_ids = []
            ledger = []
            for claim_index in range(6):
                queries = []
                for iteration in (1, 2):
                    for query_index in range(2):
                        if claim_index == 5 and iteration == 2 and query_index == 1:
                            continue
                        logical_id = f"logical-{claim_index}-{iteration}-{query_index}"
                        query_ids.append(logical_id)
                        for backend in ("Europe PMC", "PubMed"):
                            queries.append({
                                "logical_query_id": logical_id,
                                "logical_query_text": f"query {claim_index} {iteration} {query_index}",
                                "query": f"query {claim_index} {iteration} {query_index}",
                                "query_iteration": iteration,
                                "source": backend,
                                "query_id": f"{logical_id}-{backend}",
                                "planned": True,
                                "executed": True,
                                "query_diff_reason": "refined" if iteration == 2 else None,
                                "refinement_trigger": "retry" if iteration == 2 else None,
                            })
                ledger.append({"claim_id": f"CLAIM_{claim_index}", "queries_attempted": queries})
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {
                    "planned_query_slots": 24,
                    "logical_queries_generated": 23,
                    "planned_query_pairs": 23,
                    "unique_query_variants": 23,
                    "duplicate_query_variants": 0,
                    "backend_requests_planned": 46,
                    "ungenerated_query_slots": 1,
                    "ungenerated_slot_records": [{"reason": "one bounded slot had no generated query variant"}],
                    "logical_query_ids": query_ids,
                }
            }), encoding="utf-8")
            final = {
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"max_queries_per_iteration": 2},
                "evidence_improvement_ledger": ledger,
            }
            accounting = compare_scores.build_query_budget_accounting(final)
            errors = []
            verify_audit_integrity.verify_query_budget_accounting(
                accounting,
                {
                    "evidence_improvement_run_summary": {
                        "query_iterations": accounting["total_iterations"],
                        "total_logical_queries": accounting["total_logical_queries"],
                        "total_backend_calls": accounting["total_backend_calls"],
                    },
                    "query_budget_accounting": accounting,
                },
                errors,
            )

        self.assertEqual(accounting["planned_query_slots"], 24)
        self.assertEqual(accounting["logical_queries_generated"], 23)
        self.assertEqual(accounting["logical_queries_executed"], 23)
        self.assertEqual(accounting["unique_query_variants"], 23)
        self.assertEqual(accounting["backend_requests_executed"], 46)
        self.assertEqual(accounting["ungenerated_query_slots"], 1)
        self.assertEqual(errors, [])

    def test_direct_candidates_are_terminalized_separately(self):
        summary = {
            "fresh_record_count": 26,
            "fresh_raw_records_found": 26,
            "fresh_records_after_dedup": 17,
            "fresh_records_after_filter": 0,
            "reused_records_loaded": 0,
            "total_records_evaluated": 17,
            "total_context_or_rejected_records": 15,
            "total_direct_records": 2,
            "fresh_records_rejected_metadata": 14,
            "fresh_records_context_only": 0,
            "fresh_records_wrong_domain": 1,
            "fresh_records_direct_candidates": 2,
            "fresh_records_finalists": 0,
            "reused_records_revalidated": 0,
            "fresh_records_wrong_identity": 8,
            "fresh_records_tool_component": 4,
            "fresh_records_family_background": 2,
            "fresh_records_duplicate": 9,
            "fresh_records_low_expected_gain": 0,
            "fresh_records_selected_for_pdf": 0,
            "fresh_record_fate_counts": {
                "accepted_resolving_evidence": 0,
                "accepted_context_only": 0,
                "rejected_wrong_identity": 14,
                "rejected_wrong_domain": 1,
                "rejected_insufficient_claim_relevance": 2,
                "rejected_unreliable_or_low_quality": 0,
                "terminal_unavailable_fulltext": 0,
                "terminal_automated_adjudication_failure": 0,
            },
            "fresh_record_process_counters": {
                "direct_candidate": 2,
                "finalist": 0,
                "low_expected_gain": 0,
                "duplicate_occurrences_collapsed": 9,
            },
            "records_after_metadata_identity_filter": 17,
            "records_after_domain_filter": 16,
            "records_after_directness_prefilter": 2,
            "records_selected_for_pdf": 0,
            "pdfs_downloaded": 0,
            "fulltexts_downloaded": 0,
            "pdfs_skipped_no_directness": 0,
            "pdfs_skipped_wrong_domain": 0,
            "pdfs_skipped_identity_not_exact": 0,
        }
        errors = []
        verify_audit_integrity.verify_fresh_record_fate(
            {"evidence_improvement_run_summary": summary}, errors
        )
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
