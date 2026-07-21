import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import fetch_papers
import query_utils
import run_evidence_pipeline


class Issue78CanonicalQueryLedgerTests(unittest.TestCase):
    def test_constructor_does_not_invent_unknown_provenance(self):
        record = query_utils.build_canonical_query_record({
            "slot_id": "slot-1",
            "candidate_id": "T7",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "normalized_query": "T7 amr",
            "iteration": 1,
            "state": "generated",
            "backend_request_ids": [],
            "action_result_trace": [],
        })
        self.assertFalse(record["canonical_schema_valid"])
        self.assertIn("leaf_registry_key", record["canonical_schema_errors"])
        self.assertIn("action_type", record["canonical_schema_errors"])
        self.assertIn("proposal_source", record["canonical_schema_errors"])

    def test_pipeline_constructor_emits_required_fields(self):
        request = {
            "claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "claim_type": "amr_virulence",
            "evidence_request_id": "request-1",
            "required_evidence_route": "literature",
        }
        record = run_evidence_pipeline.build_canonical_query_record(
            {"europe_pmc_query": '"T7" genome amr'}, request, position=1
        )
        for field in query_utils.CANONICAL_QUERY_RECORD_REQUIRED_FIELDS:
            self.assertIn(field, record)
        self.assertTrue(record["canonical_schema_valid"])

    def test_incompatible_literature_cache_is_invalidated(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_dir = fetch_papers.LITERATURE_CACHE_DIR
            original_stats = dict(fetch_papers.LITERATURE_CACHE_STATS)
            try:
                fetch_papers.LITERATURE_CACHE_DIR = Path(tmp)
                fetch_papers.LITERATURE_CACHE_STATS = {
                    "query_cache_hits": 0,
                    "query_cache_misses": 0,
                    "query_cache_writes": 0,
                    "query_cache_invalidated": 0,
                }
                path = fetch_papers.literature_cache_path("PubMed", "T7 genome", 8)
                path.write_text(json.dumps({
                    "database": "PubMed",
                    "normalized_query": "t7 genome",
                    "max_results": 8,
                    "query_plan_version": "old",
                    "fetch_script_version": "old",
                    "results": [{"pmid": "1"}],
                }))
                self.assertIsNone(fetch_papers.load_literature_cache("PubMed", "T7 genome", 8))
                self.assertEqual(fetch_papers.LITERATURE_CACHE_STATS["query_cache_invalidated"], 1)
            finally:
                fetch_papers.LITERATURE_CACHE_DIR = original_dir
                fetch_papers.LITERATURE_CACHE_STATS = original_stats

    def test_unregistered_query_cannot_execute(self):
        args = SimpleNamespace(skip_fetch=False)
        plan = {
            "samples": [{
                "sample": "T7",
                "score_file": "reports/T7_score.json",
                "external_fetch_required": True,
                "requests": [{
                    "claim_id": "T7_AMR_VIRULENCE",
                    "suggested_queries": [{"slot_id": "missing-slot", "query": "T7 amr"}],
                }],
            }],
            "query_deduplication": {"query_slot_records": []},
        }
        with self.assertRaisesRegex(RuntimeError, "canonical query registration failed"):
            run_evidence_pipeline.run_targeted_fetch_phase(args, plan, {}, iteration=1)


if __name__ == "__main__":
    unittest.main()
