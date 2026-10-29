import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evidence_audit
import run_evidence_pipeline


class FakeResponse:
    text = ""

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "response": json.dumps({
                "evidence_verdict": "weakens",
                "identity_scope": "exact_candidate",
                "required_domain": "lifestyle_and_transduction_risk",
                "claim_support_quality": "partial_support",
                "paper_json_route": "weakens_score_claim",
                "manual_review_required": False,
                "confidence": "high",
                "route_reason": "Exact-candidate passage weakens the claim.",
                "paper_fact_used": "The passage reports a lifecycle transition.",
                "score_json_fact_used": "The score reports no lifestyle penalty.",
                "quoted_trigger": "transient lysogenic infection",
                "exact_evidence_spans": ["T3 shifts to a transient lysogenic infection."],
                "more_fetching_needed": False,
                "suggested_next_query": "",
            })
        }


class Issue117P0ExecutionTests(unittest.TestCase):
    def setUp(self):
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = False
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit._LLM_JUDGE_READY_MODELS.clear()
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=60,
            max_timeouts=3,
            disable_after_timeout_rate=0.75,
        )
        evidence_audit.reset_llm_run_resource_state()
        evidence_audit.configure_llm_judge_candidate_limits(global_limit=4)

    def test_ambiguous_material_domains_reach_llm_after_deterministic_routing(self):
        domains = {
            "amr_virulence": (
                "T7 may carry an antibiotic resistance determinant, but its "
                "experimental relevance is unresolved."
            ),
            "lifestyle_safety": (
                "T7 exhibited a lysogenic response in the tested culture, but "
                "the lifecycle state was not resolved."
            ),
            "transduction_safety": (
                "T7 may transfer host DNA under unusual conditions, but the "
                "experimental applicability is unresolved."
            ),
        }
        with mock.patch.object(evidence_audit, "apply_optional_llm_judge", side_effect=lambda item, *_a, **_k: {**item, "llm_judge_used": True}) as judge:
            for domain, passage in domains.items():
                match = {
                    "source": "paper.txt",
                    "text": passage,
                    "evidence_quality": "direct_sample",
                    "claim_support_quality": "partial_support",
                    "paper_json_route": "requires_full_text_for_score_claim",
                    "scientific_ambiguity_requires_llm": True,
                    "ambiguous_material_applicability": True,
                    "judgment_pending": True,
                    "claim_id": f"T7_{domain}",
                }
                row = evidence_audit.apply_llm_judge_if_eligible(
                    match,
                    "T7",
                    domain,
                    {},
                    enabled=True,
                )
                self.assertTrue(row["llm_judge_used"])
        self.assertEqual(judge.call_count, 3)

    def test_global_candidate_limit_replaces_unprovided_categories(self):
        evidence_audit.LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE = {
            "safety": 0, "pipeline": 0, "contradiction": 0,
        }
        evidence_audit.configure_llm_judge_candidate_limits(global_limit=4)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("lifestyle_safety"), 4)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("amr_virulence"), 4)
        self.assertEqual(evidence_audit.llm_judge_candidate_limit("transduction_safety"), 4)

    def test_cold_call_uses_more_than_fifteen_seconds_and_timeout_gets_focused_retry(self):
        item = {"claim_id": "T3_LYSOGENY_MARKERS", "claim_text": "T3 is strictly lytic", "text": "T3 shifts to transient lysogeny."}
        with mock.patch.object(evidence_audit, "llm_judge_http_post", side_effect=[requests.Timeout("cold"), FakeResponse()]) as post:
            result = evidence_audit.llm_judge_paper_json_route(item, "T3", "lifestyle_safety", {})
        self.assertEqual([call.kwargs["timeout"] for call in post.call_args_list], [180.0, 240.0])
        self.assertEqual(result["judgment_status"], "completed_after_retry")
        self.assertEqual(result["attempt_statuses"], ["timeout_retryable", "completed_after_retry"])
        self.assertIsNone(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_live_disabled_reason"])
        self.assertEqual(len(evidence_audit.LLM_JUDGE_PLAN_EVENTS), 1)
        self.assertTrue(evidence_audit.LLM_JUDGE_PLAN_EVENTS[0]["planned_before_execution"])
        self.assertTrue(all(
            event["plan_event_id"] == evidence_audit.LLM_JUDGE_PLAN_EVENTS[0]["plan_event_id"]
            for event in evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS
        ))

    def test_exhausted_timeout_never_becomes_scientific_verdict(self):
        item = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_text": "T3 is strictly lytic",
            "text": "Ambiguous exact-candidate passage.",
            "claim_support_quality": "partial_support",
            "paper_json_route": "requires_full_text_for_score_claim",
        }
        with mock.patch.object(evidence_audit, "llm_judge_http_post", side_effect=[requests.Timeout("one"), requests.Timeout("two")]):
            result = evidence_audit.apply_optional_llm_judge(item, "T3", "lifestyle_safety", {}, enabled=True)
        self.assertEqual(result["judgment_status"], "timeout_exhausted")
        self.assertIsNone(result["llm_evidence_verdict"])
        self.assertEqual(result["claim_support_quality"], "partial_support")
        self.assertEqual(result["paper_json_route"], "requires_full_text_for_score_claim")

    def test_material_polarity_guard_prevents_false_support(self):
        item = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "claim_text": "T3 lacks a material temperate-lifestyle risk.",
            "text": "T3 shifts to a transient lysogenic infection under glucose starvation.",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "partial_support",
            "paper_json_route": "requires_full_text_for_score_claim",
        }
        llm_result = evidence_audit.validate_llm_judge_response({
            "evidence_verdict": "supports_reported_claim",
            "identity_scope": "exact_candidate",
            "required_domain": "lysogeny_lifestyle",
            "confidence": "medium",
            "route_reason": "The passage reports transient lysogeny.",
            "exact_evidence_spans": ["T3 shifts to a transient lysogenic infection."],
        })

        result = evidence_audit.merge_llm_judge_result(item, llm_result, "test-model")

        self.assertEqual(result["llm_raw_evidence_verdict"], "supports_reported_claim")
        self.assertEqual(result["llm_evidence_verdict"], "weakens_reported_claim")
        self.assertTrue(result["deterministic_material_conflict_guard_triggered"])

    def test_pairwise_limits_do_not_clamp_required_score_leaf_allocations(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--max-queries-per-pair", "1",
            "--max-records-per-pair", "1",
            "--max-llm-judgments-per-pair", "1",
            "--max-llm-calls-per-claim", "4",
        ])
        run_evidence_pipeline.apply_pipeline_mode(args)
        self.assertGreater(args.max_queries_per_claim, 1)
        self.assertGreater(args.max_records_per_claim, 1)
        self.assertEqual(args.max_llm_calls_per_claim, 4)
        self.assertFalse(args.resolved_resource_policy["pairwise_limits_clamp_required_score_leaves"])

    def test_backlog_is_processed_before_replan(self):
        args = argparse.Namespace(outputs_dir="/tmp/out")
        gate = {"pending": [{"sample": "T7", "state": "retryable_judgment_failure"}], "clear_for_replan": False}
        score = Path("/tmp/T7_score.json")
        with mock.patch.object(run_evidence_pipeline.fetch_papers, "process_pending_fulltext_actions", return_value={"attempted": 0, "obtained": 0, "remaining": 0}), mock.patch.object(
            run_evidence_pipeline, "sample_from_score", return_value="T7"
        ), mock.patch.object(
            run_evidence_pipeline, "run_audit_phase", return_value={"completed": [{"sample": "T7"}], "failures": [], "timing": []}
        ) as audit, mock.patch.object(
            run_evidence_pipeline, "evidence_processing_backlog", return_value={"pending": [], "clear_for_replan": True}
        ):
            result = run_evidence_pipeline.process_evidence_processing_backlog(args, gate, {"completed": []}, {str(score): score})
        audit.assert_called_once()
        self.assertTrue(result["clear_for_replan"])

    def test_exhausted_llm_backlog_is_deferred_before_required_replan(self):
        args = argparse.Namespace(outputs_dir="/tmp/out")
        gate = {
            "pending": [{
                "sample": "FuturePhage",
                "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                "state": "retryable_judgment_failure",
            }],
            "clear_for_replan": False,
        }
        refreshed = {
            "pending": [
                {
                    "sample": "FuturePhage",
                    "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                    "state": "non_executable_judgment_failure",
                },
                {
                    "sample": "FuturePhage",
                    "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                    "state": "claim_judgment_pending",
                },
            ],
            "clear_for_replan": False,
        }
        score = Path("/tmp/FuturePhage_score.json")
        with mock.patch.object(
            run_evidence_pipeline.fetch_papers,
            "process_pending_fulltext_actions",
            return_value={"attempted": 0, "obtained": 0, "remaining": 0},
        ), mock.patch.object(
            run_evidence_pipeline,
            "sample_from_score",
            return_value="FuturePhage",
        ), mock.patch.object(
            run_evidence_pipeline,
            "run_audit_phase",
            return_value={"completed": [{"sample": "FuturePhage"}], "failures": [], "timing": []},
        ), mock.patch.object(
            run_evidence_pipeline,
            "evidence_processing_backlog",
            return_value=refreshed,
        ), mock.patch.object(
            run_evidence_pipeline.evidence_audit,
            "live_llm_budget_stop_reason",
            return_value="llm_timeout_hard_stop_reached",
        ):
            result = run_evidence_pipeline.process_evidence_processing_backlog(
                args,
                gate,
                {"completed": []},
                {str(score): score},
            )

        self.assertTrue(result["clear_for_replan"])
        self.assertEqual(result["blocking_pending_after"], [])
        self.assertEqual(len(result["deferred_non_executable_judgments"]), 2)
        self.assertTrue(all(
            item["execution_state"] == "deferred_technical_blocker"
            for item in result["deferred_non_executable_judgments"]
        ))

    def test_exhausted_llm_does_not_defer_executable_fulltext_work(self):
        blocking, deferred = run_evidence_pipeline.partition_non_executable_llm_backlog([
            {
                "sample": "FuturePhage",
                "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                "state": "claim_judgment_pending",
            },
            {
                "sample": "FuturePhage",
                "claim_id": "FuturePhage_LIFECYCLE_BEHAVIOUR",
                "state": "pending_fulltext_action",
            },
        ], "llm_timeout_hard_stop_reached")

        self.assertEqual(
            [item["state"] for item in blocking],
            ["pending_fulltext_action"],
        )
        self.assertEqual(
            [item["state"] for item in deferred],
            ["claim_judgment_pending"],
        )

    def test_backend_reuse_is_blocked_by_pending_judgment(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            sample = "T3"
            manifest = {"manifest_version": "test", "sample": sample}
            run_evidence_pipeline.manifest_path_for_sample(outputs, sample).write_text(json.dumps(manifest))
            backend_path = Path(run_evidence_pipeline.audit_output_paths(outputs, sample)["backend_json"])
            backend_path.write_text(json.dumps({
                "claim_audits": [{
                    "claim_id": "T3_LYSOGENY_MARKERS",
                    "claim_type": "lifestyle_safety",
                    "paper_evidence_used": [{"judgment_status": "timeout_retryable"}],
                }]
            }))
            self.assertFalse(run_evidence_pipeline.audit_can_skip(outputs, sample, manifest))

    @unittest.skipUnless(os.environ.get("RUN_REAL_OLLAMA_JUDGE") == "1", "real local judge opt-in")
    def test_real_local_exact_candidate_judgment_flow(self):
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = False
        item = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "leaf_claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "claim_text": "T3 lacks a material temperate-lifestyle risk.",
            "source": "real-flow-exact-t3-passage",
            "source_type": "peer_reviewed_literature",
            "evidence_scope": "sample_specific",
            "evidence_quality": "direct_sample",
            "text": (
                "Bacteriophage T3 allows a shift from a lytic infection under normal growth "
                "conditions to a transient lysogenic infection under glucose starvation."
            ),
            "claim_support_quality": "partial_support",
            "paper_json_route": "requires_full_text_for_score_claim",
            "route_reason": "Exact-candidate passage requires paper-vs-score judgment.",
            "required_domain": "lysogeny_lifestyle",
        }
        result = evidence_audit.apply_optional_llm_judge(
            item, "T3", "lifestyle_safety", {"integrase": False, "lysogeny": False},
            model="llama3.1:8b", enabled=True,
        )
        self.assertTrue(result["llm_judge_used"], json.dumps(result, indent=2, default=str))
        self.assertTrue(result["llm_response_parsed"])
        self.assertIn(
            result["llm_evidence_verdict"],
            {"weakens_reported_claim", "contradicts_reported_claim"},
            json.dumps(result, indent=2, default=str),
        )
        self.assertTrue(result["llm_evidence_spans"])


if __name__ == "__main__":
    unittest.main()
