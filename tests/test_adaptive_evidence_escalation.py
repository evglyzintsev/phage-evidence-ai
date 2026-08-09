import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import adaptive_evidence_allocator as allocator  # noqa: E402
import compare_scores  # noqa: E402
import fetch_papers  # noqa: E402
import run_evidence_pipeline  # noqa: E402


class AdaptiveEvidenceEscalationTests(unittest.TestCase):
    CLAIM = "T7_LIFECYCLE_BEHAVIOUR"

    @staticmethod
    def args(**overrides):
        values = {
            "max_queries_per_claim": 2,
            "base_max_targeted_iterations": 3,
            "max_records_per_claim": 8,
            "max_fulltext_per_claim": 4,
            "max_fulltexts_per_claim": 4,
            "max_llm_query_replans_per_claim": 3,
            "max_llm_calls_per_claim": 4,
            "max_total_improvement_seconds": 900,
            "max_backend_queries_total": 100,
            "max_live_llm_calls_total": 20,
            "max_repeated_backend_failures": 3,
            "max_stagnant_strategy_rounds": 2,
        }
        values.update(overrides)
        return Namespace(**values)

    def ledger(self, **overrides):
        args = self.args(**overrides)
        ledger = allocator.new_ledger(args)
        allocator.ensure_claim(
            ledger, self.CLAIM, allocator.initial_soft_allocation(args), material=True
        )
        return ledger

    @staticmethod
    def unresolved(**extra):
        return {
            "records_found": 4,
            "records_after_identity_filter": 1,
            "records_after_directness_filter": 0,
            "evidence_link_count": 0,
            "more_fetching_can_help": True,
            **extra,
        }

    def test_soft_budget_exhausted_with_novel_route_is_not_terminal(self):
        ledger = self.ledger()
        decision = allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(), usage={}
        )
        self.assertTrue(decision["granted"])
        self.assertNotEqual(decision["extension_reason"], "global_hard_guard_reached")

    def test_automatic_extension_increases_only_the_leaf_allocation(self):
        ledger = self.ledger()
        before = dict(ledger["claims"][self.CLAIM]["current_soft_allocation"])
        decision = allocator.decide_extension(ledger, self.CLAIM, self.unresolved(), usage={})
        self.assertGreater(decision["new_allocation"]["logical_queries"], before["logical_queries"])
        self.assertEqual(set(ledger["claims"]), {self.CLAIM})

    def test_duplicate_strategy_is_refused(self):
        ledger = self.ledger()
        strategy = allocator.next_material_strategy(
            ledger["claims"][self.CLAIM], self.unresolved()
        )
        self.assertTrue(allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(), usage={}, proposed_strategy=strategy
        )["granted"])
        duplicate = allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(), usage={}, proposed_strategy=strategy
        )
        self.assertFalse(duplicate["granted"])
        self.assertIn("duplicate", duplicate["extension_reason"])
        self.assertEqual(len(ledger["extension_decisions"]), 2)
        self.assertEqual(
            len({row["extension_decision_id"] for row in ledger["extension_decisions"]}),
            2,
        )
        repeated = allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(), usage={}, proposed_strategy=strategy
        )
        self.assertEqual(repeated["extension_reason"], "duplicate_extension_decision")
        self.assertEqual(len(ledger["extension_decisions"]), 2)

    def test_evidence_gain_resets_stagnation_and_allows_another_strategy(self):
        ledger = self.ledger()
        claim = ledger["claims"][self.CLAIM]
        claim["consecutive_stagnant_rounds"] = 1
        gain = allocator.evidence_gain_from_round(
            self.CLAIM, 2, outcome=self.unresolved(new_identity_survivors=1)
        )
        allocator.record_evidence_gain(ledger, self.CLAIM, gain, "historical_alias_accession_search")
        self.assertEqual(claim["consecutive_stagnant_rounds"], 0)
        self.assertTrue(allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(), usage={}
        )["granted"])

    def test_consecutive_material_stagnation_rounds_terminalize_truthfully(self):
        ledger = self.ledger()
        no_gain = allocator.evidence_gain_from_round(self.CLAIM, 1, outcome=self.unresolved())
        allocator.record_evidence_gain(ledger, self.CLAIM, no_gain, "canonical_name_exact_alias_search")
        allocator.record_evidence_gain(ledger, self.CLAIM, {**no_gain, "round": 2}, "historical_alias_accession_search")
        decision = allocator.decide_extension(ledger, self.CLAIM, self.unresolved(), usage={})
        self.assertFalse(decision["granted"])
        self.assertEqual(decision["extension_reason"], "automated_routes_exhausted_after_stagnation")

    def test_global_hard_guard_is_distinct_from_scientific_exhaustion(self):
        ledger = self.ledger()
        decision = allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(),
            usage={"runtime_seconds": 900},
        )
        self.assertFalse(decision["granted"])
        self.assertEqual(decision["extension_reason"], "global_hard_guard_reached")
        self.assertEqual(decision["exhausted_hard_guards"], ["runtime_seconds"])

    def test_zero_llm_guard_does_not_block_deterministic_extension(self):
        ledger = self.ledger(max_live_llm_calls_total=0)
        claim = ledger["claims"][self.CLAIM]
        claim["executed_strategy_signatures"] = [
            allocator.strategy_signature("canonical_name_exact_alias_search"),
            allocator.strategy_signature("historical_alias_accession_search"),
            allocator.strategy_signature("host_plus_phage_lifecycle_search"),
            allocator.strategy_signature("explicit_lifecycle_terminology_search"),
        ]
        decision = allocator.decide_extension(
            ledger, self.CLAIM, self.unresolved(context_seed_count=1), usage={}
        )
        self.assertTrue(decision["granted"])
        self.assertEqual(
            decision["strategy_being_funded"]["strategy"],
            "citation_and_related_record_expansion",
        )
        self.assertEqual(decision["remaining_hard_guard_capacity"]["live_llm_calls"], 0)
        self.assertEqual(decision["exhausted_hard_guards"], [])

    def test_citation_expansion_retains_seed_lineage_and_returns_records(self):
        xml = b"""<eLinkResult><LinkSet><LinkSetDb><LinkName>pubmed_pubmed_citedin</LinkName><Link><Id>222</Id></Link></LinkSetDb></LinkSet></eLinkResult>"""

        class Response:
            content = xml

        with patch.object(fetch_papers, "ncbi_get", return_value=Response()), patch.object(
            fetch_papers, "fetch_pubmed_records",
            return_value=[{"pmid": "222", "title": "Exact T7 lifecycle"}],
        ):
            records, trace = fetch_papers.expand_pubmed_citations_and_related(["111"], 4)
        self.assertEqual(trace["status"], "successful_with_results")
        self.assertEqual(records[0]["expansion_seed_pmids"], ["111"])
        self.assertTrue(records[0]["context_seed_is_not_resolving_evidence"])

    def test_alternate_fulltext_route_succeeds_after_first_source_fails(self):
        record = {
            "pmid": "1", "title": "Exact lifecycle", "pdf_required": True,
            "fulltext_attempts": [{"source": "PMC", "ok": False, "message": "not available", "terminal_technical_fate": "not_available"}],
            "download_attempts": [{"url": "https://repo/paper.pdf", "route_type": "pdf", "ok": True, "message": "ok", "terminal_technical_fate": "obtained_pdf"}],
        }
        result = fetch_papers.finalize_fulltext_attempt_contract(record)
        attempts = result["canonical_fulltext_route_attempts"]
        self.assertTrue(attempts[0]["another_supported_route_remains"])
        self.assertEqual(attempts[1]["access_result"], "obtained")

    def test_all_fulltext_routes_fail_with_bounded_terminal_result(self):
        record = {
            "doi": "10.1/example", "title": "Exact lifecycle",
            "fulltext_attempts": [{"source": "PMC", "ok": False, "message": "not available"}],
            "download_attempts": [{"url": "https://repo/paper.pdf", "route_type": "pdf", "ok": False, "message": "403"}],
            "html_fulltext_attempts": [{"url": "https://repo/article", "route_type": "html", "ok": False, "message": "timeout"}],
        }
        result = fetch_papers.finalize_fulltext_attempt_contract(record)
        attempts = result["canonical_fulltext_route_attempts"]
        self.assertLessEqual(len(attempts), fetch_papers.MAX_FULLTEXT_ROUTES_PER_RECORD)
        self.assertFalse(attempts[-1]["another_supported_route_remains"])
        self.assertTrue(all(row["access_result"] != "obtained" for row in attempts))

    def test_iteration_gain_counts_newly_obtained_fulltext(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "archive"
            archive.mkdir()
            metadata = {
                "query_pairs": [{
                    "logical_query_id": "logical-1",
                    "leaf_claim_id": self.CLAIM,
                    "pubmed_query": "T7 lifecycle",
                }],
                "fetch_log": [{
                    "logical_query_id": "logical-1",
                    "triggered_by_claim_id": self.CLAIM,
                    "database": "PubMed",
                    "executed": True,
                    "result_count": 1,
                    "new_unique_records": 1,
                }],
                "records": [{
                    "pmid": "123",
                    "triggered_by_claim_id": self.CLAIM,
                    "logical_query_id": "logical-1",
                    "full_text_downloaded": True,
                    "paper_registry_status": "miss",
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "domain_pass": True,
                        "directness_pass": True,
                    },
                }],
            }
            (archive / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            traces, outcomes = run_evidence_pipeline.build_iteration_fetch_traces(
                {"completed": [{"archive_dir": str(archive)}]}, 1, 3
            )
        self.assertEqual(traces[0]["new_fulltexts_obtained"], 1)
        self.assertEqual(outcomes[self.CLAIM]["new_fulltexts_obtained"], 1)

    def test_fair_schedule_reserves_capacity_for_each_candidate(self):
        schedule = allocator.fair_unresolved_schedule([
            {"candidate_id": "T7", "claim_id": "T7_LIFECYCLE", "material": True, "resolved": False},
            {"candidate_id": "Phi29", "claim_id": "Phi29_LIFECYCLE", "material": True, "resolved": False},
            {"candidate_id": "T3", "claim_id": "T3_LIFECYCLE", "material": True, "resolved": False},
        ])
        self.assertEqual({row["candidate_id"] for row in schedule}, {"Phi29", "T3", "T7"})
        self.assertTrue(all(row["reserved_backend_capacity"] > 0 for row in schedule))

    def test_unresolved_high_safety_leaf_prevents_positive_parent_validation(self):
        parent = {
            "candidate_id": "T7",
            "positive_external_validation_achieved": False,
            "external_assessment_complete": True,
            "scientific_validation_complete": False,
            "execution_complete": True,
            "canonical_material_leaf_ledger": [
                {"leaf_claim_id": "T7_AMR_VIRULENCE", "state": "resolved_support"},
                {"leaf_claim_id": "T7_GENOMIC_LYSOGENY_MARKERS", "state": "resolved_support"},
                {"leaf_claim_id": self.CLAIM, "state": "terminal_evidence_insufficient"},
            ],
            "material_claim_coverage": {"addressed": 2, "total": 3},
        }
        phage = {"phage_id": "T7", "genomic_safety_score": 1.0, "score_vs_literature_verdict": {"score_parent_verdicts": {"T7_GENOMIC_SAFETY_SCORE": parent}}}
        row = compare_scores.build_genomic_safety_scope_projection([phage])["candidate_assessments"][0]
        self.assertFalse(row["positive_external_validation_achieved"])

    def test_completed_nonvalidation_is_a_valid_decisive_client_assessment(self):
        consequence = compare_scores.genomic_safety_validation_consequence({
            "positive_external_validation_achieved": False,
            "material_claims_addressed": 2,
            "unresolved_claim_ids": [self.CLAIM],
        })
        self.assertTrue(consequence.startswith("Not externally validated:"))
        self.assertIn("cannot be positively endorsed", consequence)
        self.assertNotIn("manual review", consequence.lower())
        self.assertNotIn("sorry", consequence.lower())

    def test_failed_llm_replan_fallback_has_deterministic_ownership(self):
        args = Namespace(
            llm_query_replanner_enabled=True,
            _llm_query_replanner_used_total=0,
            _llm_query_replanner_used_by_claim={},
            max_llm_query_replans_per_claim=3,
            max_llm_query_replans_total=12,
            _replanner_active_claim_is_core=True,
            _replanner_core_claims_pending=0,
            _adaptive_strategy_by_claim={},
        )
        request = {
            "claim_id": self.CLAIM,
            "claim_type": "lifestyle_safety",
            "ranking_critical": True,
            "score_critical": True,
            "suggested_queries": ["old query"],
        }
        failed = {
            "refined_query_variants": ["deterministic new query"],
            "reason": "parse failure",
            "parsed_success": False,
            "triggering_failed_llm_call_ids": ["llm-failed-1"],
            "fallback_reason": "invalid JSON",
            "status": "error",
            "live_call_attempted": True,
        }
        with patch.object(run_evidence_pipeline, "call_llm_query_replanner", return_value=failed):
            queries, _ = run_evidence_pipeline.refined_queries_for_request(
                request, "T7", {}, self.unresolved(), 6, 2, args=args
            )
        self.assertEqual(queries[0]["proposal_source"], "deterministic_fallback_after_llm_failure")
        self.assertEqual(queries[0]["triggering_failed_llm_call_ids"], ["llm-failed-1"])
        self.assertIsNone(queries[0]["live_call_id"])

    def test_accepted_run_saved_reconstruction_grants_citation_extension(self):
        fixture = json.loads((
            ROOT / "tests" / "fixtures" / "run_ddcf42_adaptive_reconstruction.json"
        ).read_text(encoding="utf-8"))
        args = self.args(
            max_total_improvement_seconds=fixture["hard_guards"]["runtime_seconds"],
            max_backend_queries_total=fixture["hard_guards"]["backend_requests"],
            max_live_llm_calls_total=fixture["hard_guards"]["live_llm_calls"],
        )
        ledger = allocator.new_ledger(args)
        ledger["hard_guards"] = fixture["hard_guards"]
        claim = allocator.ensure_claim(
            ledger, fixture["claim_id"], fixture["initial_soft_allocation"], material=True
        )
        claim["executed_strategy_signatures"] = [
            allocator.strategy_signature(item) for item in fixture["executed_strategies"]
        ]
        decision = allocator.decide_extension(
            ledger, fixture["claim_id"], fixture["outcome"],
            usage=fixture["usage_at_soft_stop"],
            evidence_gain=fixture["last_round_gain"],
        )
        self.assertTrue(decision["granted"])
        self.assertEqual(
            decision["strategy_being_funded"]["strategy"],
            fixture["expected_next_strategy"],
        )

    def test_exact_customer_profile_keeps_soft_base_separate_from_adaptive_ceiling(self):
        parser = run_evidence_pipeline.build_parser()
        args = parser.parse_args([
            "--mode", "deep-research",
            "--precision-profile", "literature-90",
            "--attempt-literature-90-for-targetable-claims",
            "--genomic-safety-only",
            "--iterative", "--enable-iterative-fetch",
            "--max-targeted-iterations", "6",
            "--max-iterations-per-leaf", "6",
            "--max-queries-per-iteration", "6",
            "--max-records-per-iteration", "20",
            "--max-fulltexts-per-leaf", "8",
            "--max-llm-replans-per-leaf", "3",
            "--max-evidence-runtime-seconds", "5400",
            "--max-backend-requests-total", "1200",
            "--max-live-llm-calls-total", "80",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        self.assertEqual(args.base_max_targeted_iterations, 6)
        self.assertGreater(args.adaptive_max_targeted_iterations, 6)
        policy = run_evidence_pipeline.resolved_research_resource_policy(args)
        self.assertEqual(policy["global_hard_guards"]["runtime_seconds"], 5400)
        self.assertEqual(policy["global_hard_guards"]["backend_requests"], 1200)


if __name__ == "__main__":
    unittest.main()
