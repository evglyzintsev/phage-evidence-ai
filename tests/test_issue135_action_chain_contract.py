import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import query_utils  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


class ActionChainContractTests(unittest.TestCase):
    def test_exact_twenty_archived_mismatch_rows_become_literature_actions(self):
        rows = json.loads(
            (
                ROOT / "tests" / "fixtures"
                / "run_a7c709_action_mismatch_rows.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(len(rows), 20)
        repaired = []
        for (
            claim_id, slot_id, logical_id, source, backend_id,
            records_found, original_action_id,
        ) in rows:
            metadata = compare_scores.canonical_attempt_metadata({
                "claim_id": claim_id,
                "leaf_claim_id": claim_id,
                "slot_id": slot_id,
                "logical_query_id": logical_id,
                "normalized_query": logical_id,
                "source": source,
                "backend_request_id": backend_id,
                "records_found": records_found,
                "executed": True,
                "action_type": "alias_accession_resolution",
                "action_executor": "identifier_resolution_backend",
                "action_result_trace": [{
                    "action_id": original_action_id,
                    "action_type": "alias_accession_resolution",
                    "executor": "identifier_resolution_backend",
                    "source_type": "authoritative_genome_annotation_database",
                    "result_status": "planned",
                }],
            }, claim_id=claim_id)
            action = metadata["action_result_trace"][0]
            repaired.append(action)
            self.assertEqual(
                metadata["action_type"], "keyword_literature_search"
            )
            self.assertEqual(action["executor"], "literature_query_backend")
            self.assertIn(
                action["result_status"],
                query_utils.CANONICAL_ACTION_FINAL_STATES,
            )
            self.assertNotEqual(action["result_status"], "planned")
            self.assertNotIn(
                "alias_accession_resolution",
                [item["action_type"] for item in metadata["action_result_trace"]],
            )
            self.assertTrue(
                metadata["query_construction_metadata"]
                ["alias_expansion_applied"]
            )
            self.assertIn(backend_id, action["backend_request_ids"])
        self.assertEqual(len(repaired), 20)

    def test_real_identifier_resolution_keeps_its_executor_and_final_result(self):
        metadata = compare_scores.canonical_attempt_metadata({
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "slot_id": "identifier-slot",
            "normalized_query": "NC_011048.1",
            "source": "NCBI identifier resolver",
            "executed": True,
            "action_type": "alias_accession_resolution",
            "action_result_trace": [{
                "action_type": "alias_accession_resolution",
                "executor": "identifier_resolution_backend",
                "result_status": "success",
                "result_record_ids": ["NC_011048.1"],
            }],
        })
        action = metadata["action_result_trace"][0]
        self.assertEqual(action["action_type"], "alias_accession_resolution")
        self.assertEqual(action["executor"], "identifier_resolution_backend")
        self.assertEqual(action["result_status"], "successful_with_results")

    def test_multi_action_backend_chain_supersedes_undispatched_secondary(self):
        trace = query_utils.finalize_backend_action_trace(
            [
                {"action_type": "exact_identifier_or_title_lookup"},
                {"action_type": "fulltext_retrieval"},
            ],
            declared_action_type="exact_identifier_or_title_lookup",
            slot_id="slot-multi",
            query_text='"Phi29"',
            backend="PubMed",
            backend_request_id="pubmed-request",
            executed=True,
            records_found=1,
            result_record_ids=["pmid:1"],
        )
        self.assertEqual(trace[0]["result_status"], "successful_with_results")
        self.assertEqual(trace[1]["result_status"], "superseded")
        self.assertFalse(trace[1]["executed"])

    def test_pubmed_and_epmc_fanout_merges_to_one_final_action(self):
        traces = []
        for backend, request_id, count in (
            ("Europe PMC", "epmc-1", 0),
            ("PubMed", "pubmed-1", 2),
        ):
            traces.extend(query_utils.finalize_backend_action_trace(
                [{"action_type": "keyword_literature_search"}],
                declared_action_type="keyword_literature_search",
                slot_id="slot-fanout",
                query_text='"T7" lifecycle',
                backend=backend,
                backend_request_id=request_id,
                executed=True,
                records_found=count,
            ))
        merged = query_utils.merge_action_result_traces(traces)
        self.assertEqual(len(merged), 1)
        self.assertEqual(
            merged[0]["result_status"], "successful_with_results"
        )
        self.assertEqual(
            set(merged[0]["backend_request_ids"]), {"epmc-1", "pubmed-1"}
        )

    def test_alias_query_construction_is_not_an_executable_alias_action(self):
        reason = "score_claim_switch_to_historical_name_and_genome_paper_strategy"
        action_type, sequence = run_evidence_pipeline.refinement_action_plan(
            reason, 1
        )
        construction = (
            run_evidence_pipeline.refinement_query_construction_metadata(
                reason, 1
            )
        )
        self.assertEqual(action_type, "keyword_literature_search")
        self.assertEqual(sequence, [{"action_type": action_type}])
        self.assertTrue(construction["alias_expansion_applied"])

    def test_verifier_detects_literature_backend_action_mismatch(self):
        query = {
            "source": "PubMed",
            "executed": True,
            "action_type": "alias_accession_resolution",
        }
        action = {
            "action_type": "alias_accession_resolution",
            "executed": True,
        }
        self.assertTrue(
            verify_audit_integrity.action_backend_contract_mismatch(
                query, action
            )
        )

    def test_controller_completion_terminalizes_t7_but_pending_does_not(self):
        leaf_id = "T7_LIFECYCLE_BEHAVIOUR"
        query = {
            "leaf_claim_id": leaf_id,
            "state": "executed",
            "executed": True,
            "query_iteration": 3,
            "logical_query_id": "logical-t7-final",
            "slot_id": "slot-t7-final",
            "backend_request_id": "pubmed-t7-final",
            "source": "PubMed",
            "records_found": 0,
            "records_after_identity_filter": 0,
            "records_after_domain_filter": 0,
            "records_after_directness_filter": 0,
            "query_diff_reason": "materially_distinct_final_strategy",
            "action_type": "keyword_literature_search",
            "action_result_trace": [{
                "action_type": "keyword_literature_search",
                "result_status": "successful_zero_result",
            }],
        }
        pending = compare_scores.score_leaf_route(
            "T7", leaf_id, [], [query], {"queries_attempted": [query]}
        )
        terminal = compare_scores.score_leaf_route(
            "T7", leaf_id, [], [query], {
                "queries_attempted": [query],
                "controller_stop_reason": "no_direct_candidates_after_retry",
            }
        )
        self.assertEqual(pending["terminal_state"], "pending_replan")
        self.assertTrue(pending["more_fetching_can_help"])
        self.assertEqual(
            terminal["terminal_state"], "terminal_evidence_insufficient"
        )
        self.assertFalse(terminal["more_fetching_can_help"])


if __name__ == "__main__":
    unittest.main()
