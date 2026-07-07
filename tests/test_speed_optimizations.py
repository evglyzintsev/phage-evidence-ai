import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evidence_audit  # noqa: E402
import evidence_registry  # noqa: E402
import fetch_papers  # noqa: E402
import query_utils  # noqa: E402


class SpeedOptimizationTests(unittest.TestCase):
    def tearDown(self):
        evidence_audit.configure_llm_judge_candidate_limits(
            global_limit=4,
            safety=0,
            pipeline=0,
            host=2,
            therapy=3,
            ranking=2,
            contradiction=3,
        )

    def test_duplicate_planned_queries_are_counted_once_per_database(self):
        pairs = [
            {"europe_pmc_query": " T3   phage!! ", "pubmed_query": "T3 phage!!"},
            {"europe_pmc_query": "t3 phage!", "pubmed_query": " t3   phage! "},
            {"europe_pmc_query": "T7 phage", "pubmed_query": "T7 phage"},
        ]

        unique, stats = query_utils.deduplicate_query_pairs(pairs, max_results=8)

        self.assertEqual(len(unique), 2)
        self.assertEqual(stats["planned_queries"], 6)
        self.assertEqual(stats["unique_queries"], 4)
        self.assertEqual(stats["deduplicated_queries"], 2)

    def test_literature_cache_uses_normalized_query_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cache_dir = fetch_papers.LITERATURE_CACHE_DIR
            old_enabled = fetch_papers.LITERATURE_CACHE_ENABLED
            old_refresh = fetch_papers.LITERATURE_REFRESH_CACHE
            old_stats = dict(fetch_papers.LITERATURE_CACHE_STATS)
            fetch_papers.LITERATURE_CACHE_DIR = Path(tmp)
            fetch_papers.LITERATURE_CACHE_ENABLED = True
            fetch_papers.LITERATURE_REFRESH_CACHE = False
            fetch_papers.LITERATURE_CACHE_STATS = {
                "query_cache_hits": 0,
                "query_cache_misses": 0,
                "query_cache_writes": 0,
            }
            try:
                fetch_papers.save_literature_cache("PubMed", " T3   phage!! ", 8, [{"pmid": "1"}])
                cached = fetch_papers.load_literature_cache("PubMed", "t3 phage!", 8)
            finally:
                fetch_papers.LITERATURE_CACHE_DIR = old_cache_dir
                fetch_papers.LITERATURE_CACHE_ENABLED = old_enabled
                fetch_papers.LITERATURE_REFRESH_CACHE = old_refresh
                fetch_papers.LITERATURE_CACHE_STATS = old_stats

        self.assertEqual(cached, [{"pmid": "1"}])

    def test_evidence_registry_prefers_pmcid_over_pmid_over_doi(self):
        record = {
            "pmcid": "PMC123",
            "pmid": "999",
            "doi": "10.1/example",
            "title": "Example title",
        }

        with tempfile.TemporaryDirectory() as tmp:
            payload = evidence_registry.store_record(Path(tmp), record, abstract_text="Abstract text")
            loaded = evidence_registry.load_record(Path(tmp), payload["paper_id"])

        self.assertEqual(payload["paper_id"], "pmcid_pmc123")
        self.assertEqual(loaded["record"]["title"], "Example title")

    def test_llm_candidate_limits_default_to_zero_for_pipeline_and_safety(self):
        evidence_audit.configure_llm_judge_candidate_limits(global_limit=5)

        self.assertEqual(evidence_audit.llm_judge_candidate_limit("lifestyle_safety"), 0)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("amr_virulence"), 0)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("host_evidence"), 2)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("therapeutic_interpretation"), 3)

    def test_hard_safety_therapeutic_claim_does_not_trigger_targeted_fetch(self):
        claim = {
            "claim_id": "P22_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "verdict": "CONTRADICTED",
            "stop_early_reason": "blocked_by_hard_safety_flags_or_manual_review",
            "missing_evidence": ["killing assay"],
            "supporting_evidence": [],
            "paper_evidence_used": [],
        }

        payload = evidence_audit.generate_missing_evidence_requests("P22", Path("reports/P22_score.json"), [claim])

        self.assertEqual(payload["requests"], [])


if __name__ == "__main__":
    unittest.main()
