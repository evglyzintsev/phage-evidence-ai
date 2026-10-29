import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402


def chunk(source, text, scope="sample_specific"):
    return {
        "source": source,
        "source_path": f"/tmp/{source}",
        "source_type": "abstract_or_metadata_text",
        "evidence_scope": scope,
        "citation": source,
        "chunk_id": 0,
        "text": text,
    }


def classify_chunk_for_claim(claim, evidence_chunk):
    quality = evidence_audit.assess_evidence_quality(
        evidence_chunk,
        claim["sample"],
        claim_type=claim["claim_type"],
    )
    return evidence_audit.assess_claim_support_quality(
        {
            **evidence_chunk,
            "evidence_quality": quality["quality_tier"],
            "metadata_warnings": quality["metadata_warnings"],
        },
        claim["sample"],
        claim["claim_type"],
        report_values=claim.get("report_values", {}),
    )


class EvidenceAuditHardeningTests(unittest.TestCase):
    def setUp(self):
        # Fake judge responses must never land in the real project cache.
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        patcher = patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(cache.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        evidence_audit.LLM_JUDGE_ENABLED = False
        evidence_audit.LLM_JUDGE_FINALISTS_ONLY = False
        evidence_audit.LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG = False
        evidence_audit.LLM_JUDGE_MODEL = "llama3.1:8b"
        evidence_audit.LLM_JUDGE_TIMEOUT_SECONDS = 120.0
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = True
        evidence_audit.LLM_JUDGE_REFRESH_CACHE = False
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=None,
            max_timeouts=3,
            disable_after_timeout_rate=0.75,
        )
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit._LLM_JUDGE_SEEN_KEYS = set()
        evidence_audit._LLM_JUDGE_READY_MODELS.clear()
        evidence_audit.reset_llm_run_resource_state()

    def test_chunk_manifest_uses_configured_cache_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence_file = root / "paper.txt"
            evidence_file.write_text("lifecycle evidence", encoding="utf-8")
            configured_cache = root / "configured-cache"
            with patch.object(evidence_audit, "CACHE_DIR", configured_cache):
                manifest = evidence_audit.write_chunk_manifest(
                    [evidence_file],
                    [{
                        "source_path": str(evidence_file),
                        "chunk_id": "chunk-1",
                    }],
                )

            self.assertEqual(
                manifest,
                configured_cache / "evidence_chunks" / "manifest.json",
            )
            self.assertTrue(manifest.exists())

    def test_direct_amr_virulence_screening_supports_absence_claim(self):
        screening = chunk(
            "Genome_analysis_of_bacteriophage_T7_safety.txt",
            """Evidence scope: sample_specific
Database: PubMed
Title: Genome analysis of bacteriophage T7 found no antibiotic resistance genes or virulence factors

Abstract:
Genome analysis of bacteriophage T7 found no antibiotic resistance genes, virulence factors, or toxin genes.
""",
        )
        claim = {
            "claim_id": "T7_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "sample": "T7",
            "claim": "T7 has no detected antimicrobial resistance genes or virulence factor genes.",
            "report_values": {"amr": False, "virulence": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [screening],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "supports")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "direct_support")
        self.assertEqual(ev["paper_json_route"], "supports_score_claim")

    def test_llm_hallucinated_pipeline_fact_is_downgraded(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": """{
                        "claim_support_quality": "direct_support",
                        "paper_json_route": "supports_score_claim",
                        "manual_review_required": false,
                        "confidence": "high",
                        "route_reason": "The paper provides CheckV completeness for the genome.",
                        "paper_fact_used": "CheckV completeness",
                        "score_json_fact_used": "completeness=100",
                        "quoted_trigger": "bacteriophage T7"
                    }"""
                }

        item = {
            "source": "T7_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "sample_specific",
            "text": "Title: Imaging the Infection Cycle of T7\nAbstract:\nBacteriophage T7 infection was imaged.",
            "evidence_quality": "direct_sample",
            "metadata_warnings": [],
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "route_reason": "Deterministic context only.",
        }

        with patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()):
            merged = evidence_audit.apply_optional_llm_judge(
                item,
                "T7",
                "therapeutic_interpretation",
                {"completeness": 100.0, "contamination": 0.0},
                model="test-model",
                enabled=True,
            )

        self.assertTrue(merged["llm_judge_used"])
        self.assertIn("llm_attributed_pipeline_fact_to_paper", merged["metadata_warnings"])
        self.assertNotEqual(merged["claim_support_quality"], "direct_support")
        self.assertEqual(merged["paper_json_route"], "partially_supports_score_claim")

    def test_finalists_only_policy_judges_ranked_deterministic_finalist(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": '''{
                        "claim_support_quality": "partial_support",
                        "paper_json_route": "partially_supports_score_claim",
                        "manual_review_required": false,
                        "confidence": "medium",
                        "route_reason": "The exact-phage passage addresses host evidence.",
                        "paper_fact_used": "T7 infects Escherichia coli in plaque assays.",
                        "score_json_fact_used": "host=E. coli",
                        "quoted_trigger": "T7 infects Escherichia coli",
                        "identity_scope": "exact_candidate",
                        "required_domain": "host",
                        "evidence_verdict": "does_not_validate_reported_claim",
                        "exact_evidence_spans": ["T7 infects Escherichia coli in plaque assays."]
                    }'''
                }

        evidence_audit.LLM_JUDGE_FINALISTS_ONLY = True
        evidence_audit.LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG = False
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        item = {
            "source": "T7_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "sample_specific",
            "text": "Title: T7 host range\nAbstract:\nT7 infects Escherichia coli in plaque assays.",
            "evidence_quality": "direct_sample",
            "metadata_warnings": [],
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "route_reason": "Deterministic candidate before final ranking filter.",
            "claim_id": "T7_HOST_EVIDENCE",
        }

        with (
            patch.object(evidence_audit, "LLM_JUDGE_CACHE_ENABLED", False),
            patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()) as post,
        ):
            result = evidence_audit.apply_optional_llm_judge(
                item,
                "T7",
                "host_evidence",
                {"host": "E. coli"},
                model="test-model",
                enabled=True,
            )

        self.assertTrue(result["llm_judge_used"])
        self.assertFalse(result["llm_verdict_consumed"])
        self.assertFalse(result["llm_scientific_judgment_accepted"])
        self.assertIsNone(result["llm_durable_consumer"])
        post.assert_called_once()

    def test_judge_accepts_public_does_not_address_verdict(self):
        result = evidence_audit.validate_llm_judge_response({
            "evidence_verdict": "does_not_address_score_claim",
            "claim_support_quality": "does_not_support_claim",
            "paper_json_route": "does_not_address_score_claim",
            "manual_review_required": False,
            "confidence": "medium",
            "quoted_trigger": "The exact phage is named but the claim is not assessed.",
        })

        self.assertEqual(result["evidence_verdict"], "does_not_validate_reported_claim")
        self.assertEqual(result["paper_json_route"], "does_not_address_score_claim")

    def test_judge_accepts_route_vocabulary_in_verdict_field(self):
        result = evidence_audit.validate_llm_judge_response({
            "evidence_verdict": "contradicts_score_claim",
            "claim_support_quality": "direct_support",
            "paper_json_route": "contradicts_score_claim",
            "manual_review_required": True,
            "confidence": "high",
            "quoted_trigger": "T3 can enter transient lysogeny under starvation.",
        })

        self.assertEqual(result["evidence_verdict"], "contradicts_reported_claim")

    def test_judge_normalizes_exact_saved_run_verdict_aliases(self):
        unsupported = evidence_audit.validate_llm_judge_response({
            "evidence_verdict": "does_not_support_claim",
            "claim_support_quality": "does_not_support_claim",
            "paper_json_route": "does_not_address_score_claim",
            "manual_review_required": True,
            "confidence": "low",
        })
        direct = evidence_audit.validate_llm_judge_response({
            "evidence_verdict": "direct_support",
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "manual_review_required": False,
            "confidence": "high",
        })

        self.assertEqual(
            unsupported["evidence_verdict"],
            "does_not_validate_reported_claim",
        )
        self.assertEqual(direct["evidence_verdict"], "supports_reported_claim")

    def test_judge_request_uses_native_bounded_schema_contract(self):
        payload = evidence_audit.llm_judge_request_payload("qwen3:8b", "judge")

        self.assertEqual(payload["format"], evidence_audit.LLM_JUDGE_RESPONSE_SCHEMA)
        self.assertFalse(payload["think"])
        self.assertEqual(payload["options"]["num_predict"], 700)
        self.assertEqual(
            payload["format"]["properties"]["evidence_verdict"]["enum"],
            sorted(evidence_audit.LLM_EVIDENCE_VERDICTS),
        )

    def test_non_json_response_gets_one_bounded_repair_attempt(self):
        class FakeResponse:
            def __init__(self, response):
                self.response = response

            def raise_for_status(self):
                return None

            def json(self):
                return {"response": self.response}

        valid = json.dumps({
            "evidence_verdict": "does_not_validate_reported_claim",
            "identity_scope": "exact_candidate",
            "required_domain": "lysogeny_lifestyle",
            "claim_support_quality": "does_not_support_claim",
            "paper_json_route": "does_not_address_score_claim",
            "manual_review_required": True,
            "confidence": "low",
            "route_reason": "The passage does not assess the material claim.",
            "paper_fact_used": "The candidate is named.",
            "score_json_fact_used": "No lifestyle marker was reported.",
            "quoted_trigger": "candidate",
            "exact_evidence_spans": ["The candidate is named."],
            "more_fetching_needed": True,
            "suggested_next_query": "candidate lifecycle study",
        })
        item = {
            "claim_id": "FuturePhage_LIFESTYLE",
            "claim_text": "FuturePhage lacks lysogeny markers.",
            "text": "FuturePhage is named without a lifecycle result.",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
        }
        evidence_audit.reset_llm_run_resource_state("run-repair")
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(tmp)),
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_ENABLED", False),
                patch.object(
                    evidence_audit,
                    "llm_judge_http_post",
                    side_effect=[FakeResponse("not json"), FakeResponse(valid)],
                ) as post,
            ):
                result = evidence_audit.llm_judge_paper_json_route(
                    item,
                    "FuturePhage",
                    "lifestyle_safety",
                    {"lysogeny": False},
                    model="test-model",
                )

        self.assertEqual(result["evidence_verdict"], "does_not_validate_reported_claim")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(result["attempt_statuses"], [
            "parse_error_retryable",
            "completed_after_retry",
        ])
        self.assertEqual(len(evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS), 2)
        self.assertTrue(evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS[0]["parse_failure"])

    def test_run_scoped_timeout_hard_stop_spans_candidates(self):
        item = {
            "claim_id": "FuturePhage_LIFESTYLE",
            "claim_text": "FuturePhage lacks lysogeny markers.",
            "text": "FuturePhage lifecycle evidence.",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
        }
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=60,
            max_timeouts=3,
            disable_after_timeout_rate=1.0,
        )
        evidence_audit.reset_llm_run_resource_state("run-timeout-budget")
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(tmp)),
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_ENABLED", False),
                patch.object(
                    evidence_audit,
                    "llm_judge_http_post",
                    side_effect=evidence_audit.requests.Timeout("slow model"),
                ) as post,
            ):
                first = evidence_audit.llm_judge_paper_json_route(
                    item, "FuturePhage", "lifestyle_safety", {}, model="test-model",
                )
                second = evidence_audit.llm_judge_paper_json_route(
                    {**item, "claim_id": "OtherPhage_LIFESTYLE"},
                    "OtherPhage",
                    "lifestyle_safety",
                    {},
                    model="test-model",
                )
                third = evidence_audit.llm_judge_paper_json_route(
                    {**item, "claim_id": "ThirdPhage_LIFESTYLE"},
                    "ThirdPhage",
                    "lifestyle_safety",
                    {},
                    model="test-model",
                )

        self.assertEqual(first["llm_status"], "timeout_exhausted")
        self.assertEqual(second["llm_status"], "timeout_exhausted")
        self.assertEqual(third["llm_status"], "skipped_runtime_budget")
        self.assertEqual(post.call_count, 3)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_timeouts"], 3)
        self.assertEqual(len(evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS), 3)
        self.assertEqual(
            len({event["call_id"] for event in evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS}),
            3,
        )

    def test_judge_prompt_has_no_literal_placeholder_values(self):
        prompt = evidence_audit.build_llm_judge_prompt(
            {
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_text": "T7 has direct host-range evidence.",
                "claim_support_quality": "partial_support",
                "paper_json_route": "partially_supports_score_claim",
                "text": "Title: T7 host range\nAbstract: T7 infects E. coli.",
            },
            "T7",
            "host_evidence",
            {"host": "E. coli"},
        )

        self.assertNotIn('"..."', prompt)
        self.assertNotIn('"<', prompt)
        self.assertIn("Never write ellipses", prompt)

    def test_unconsumed_final_judge_verdict_is_persisted_without_constraining_route(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": '''{
                        "evidence_verdict": "does_not_address",
                        "identity_scope": "exact_candidate",
                        "required_domain": "host_range",
                        "claim_support_quality": "does_not_support_claim",
                        "paper_json_route": "does_not_address_score_claim",
                        "manual_review_required": true,
                        "confidence": "medium",
                        "route_reason": "The passage names T7 but does not establish its host range.",
                        "paper_fact_used": "The passage names T7.",
                        "score_json_fact_used": "The score claim requires host-range evidence.",
                        "quoted_trigger": "T7",
                        "exact_evidence_spans": ["T7 infects Escherichia coli in plaque assays."],
                        "more_fetching_needed": true,
                        "suggested_next_query": "T7 host range study"
                    }'''
                }

        evidence_audit.LLM_JUDGE_ENABLED = True
        evidence_audit.LLM_JUDGE_CACHE_ENABLED = False
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        result = evidence_audit.make_result({
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": "T7",
            "claim": "T7 has direct host-range evidence.",
            "report_values": {"host": "E. coli"},
        })
        evidence = [{
            "source": "T7_host_range.txt",
            "citation": "T7_host_range.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "sample_specific",
            "summary": "T7 infects Escherichia coli in plaque assays.",
            "snippet": "T7 infects Escherichia coli in plaque assays.",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "route_reason": "Deterministic candidate.",
        }]

        with patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()):
            result = evidence_audit.add_paper_json_consistency(
                result,
                "partially_supports",
                "Deterministic host context was retained.",
                evidence,
            )

        persisted = result["paper_json_consistency"]["evidence"][0]
        self.assertTrue(persisted["llm_judge_used"])
        self.assertFalse(persisted["llm_verdict_consumed"])
        self.assertFalse(persisted["llm_scientific_judgment_accepted"])
        self.assertIsNone(persisted["llm_durable_consumer"])
        self.assertEqual(persisted["llm_evidence_verdict"], "does_not_validate_reported_claim")
        self.assertEqual(result["paper_json_consistency"]["status"], "partially_supports")
        self.assertTrue(result["manual_review_required"])

    def test_llm_judge_cache_reuses_exact_same_claim_chunk_model(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "response": """{
                        "claim_support_quality": "general_context",
                        "paper_json_route": "supports_therapeutic_context_only",
                        "manual_review_required": true,
                        "confidence": "medium",
                        "route_reason": "General context only.",
                        "paper_fact_used": "phage therapy context",
                        "score_json_fact_used": "host evidence missing",
                        "quoted_trigger": "phage therapy"
                    }"""
                }

        item = {
            "source": "therapy_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "shared_general",
            "text": "Title: Phage therapy review\nAbstract:\nGeneral phage therapy context.",
            "evidence_quality": "general_context",
            "metadata_warnings": [],
            "claim_support_quality": "general_context",
            "paper_json_route": "supports_therapeutic_context_only",
            "route_reason": "Deterministic context only.",
        }

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(tmp)),
                patch.object(evidence_audit, "llm_judge_http_post", return_value=FakeResponse()) as post,
            ):
                first = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )
                second = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )
                cache_files = list(Path(tmp).glob("*.json"))

        self.assertTrue(first["llm_judge_used"])
        self.assertTrue(second["llm_judge_used"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_calls"], 1)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_cache_hits"], 0)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_run_reuses"], 1)
        self.assertTrue(second["llm_run_reuse"])

    def test_llm_judge_timeout_is_retryable_and_not_cached_as_science(self):
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=60, max_timeouts=3, disable_after_timeout_rate=0.75,
        )
        evidence_audit.reset_llm_run_resource_state()
        item = {
            "source": "therapy_context.txt",
            "source_type": "abstract_or_metadata_text",
            "evidence_scope": "shared_general",
            "text": "Title: Phage therapy review\nAbstract:\nGeneral phage therapy context.",
            "evidence_quality": "general_context",
            "metadata_warnings": [],
            "claim_support_quality": "general_context",
            "paper_json_route": "supports_therapeutic_context_only",
            "route_reason": "Deterministic context only.",
        }

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(evidence_audit, "LLM_JUDGE_CACHE_DIR", Path(tmp)),
                patch.object(evidence_audit, "LLM_JUDGE_TIMEOUT_SECONDS", 2.0),
                patch.object(evidence_audit, "llm_judge_http_post", side_effect=evidence_audit.requests.Timeout("slow model")) as post,
            ):
                first = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )
                second = evidence_audit.apply_optional_llm_judge(
                    dict(item), "T7", "therapeutic_interpretation", {"host_evidence_score": None}, model="test-model", enabled=True
                )
                cache_files = list(Path(tmp).glob("*.json"))

        self.assertFalse(first["llm_judge_used"])
        self.assertEqual(first["llm_status"], "timeout_exhausted")
        self.assertEqual(first["llm_judgement"], "not_validated")
        self.assertEqual(first["judgement"], "not_validated")
        self.assertEqual(first["confidence"], "low")
        self.assertEqual(first["claim_support_quality"], "general_context")
        self.assertEqual(first["paper_json_route"], "supports_therapeutic_context_only")
        self.assertEqual(post.call_count, 3)
        self.assertEqual(second["llm_status"], "timeout_exhausted")
        self.assertEqual(
            evidence_audit.live_llm_budget_stop_reason(),
            "llm_timeout_hard_stop_reached",
        )
        self.assertEqual(cache_files, [])
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_cache_hits"], 0)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_cached_timeouts"], 0)

    def test_llm_timeout_storm_stops_further_live_judging(self):
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=None,
            max_timeouts=2,
            disable_after_timeout_rate=0.5,
        )
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_calls"] = 1
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_timeouts"] = 1
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] = 1

        self.assertIsNone(evidence_audit.live_llm_budget_stop_reason())
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] = 2
        self.assertEqual(evidence_audit.live_llm_budget_stop_reason(), "consecutive_llm_technical_failures_exceeded")

        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=None,
            max_timeouts=10,
            disable_after_timeout_rate=0.5,
        )
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_calls"] = 4
        evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_timeouts"] = 3

        self.assertEqual(evidence_audit.live_llm_budget_stop_reason(), "llm_timeout_rate_exceeded")

    def test_llm_judge_allows_ambiguous_material_marker_claims(self):
        item = {
            "text": "Title: T7 genome context\nAbstract:\nBacteriophage T7 genome context.",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
        }

        response = {
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "evidence_verdict": "does_not_validate_reported_claim",
            "identity_scope": "exact_candidate",
            "required_domain": "lifestyle_and_transduction_risk",
            "manual_review_required": True,
            "confidence": "medium",
            "route_reason": "Ambiguous material passage.",
            "paper_fact_used": "T7 genome context.",
            "score_json_fact_used": "No lifestyle markers.",
            "quoted_trigger": "T7 genome context",
            "evidence_spans": [{"text": "T7 genome context"}],
        }
        with patch.object(evidence_audit, "llm_judge_paper_json_route", return_value=response):
            result = evidence_audit.apply_optional_llm_judge(
                item,
                "T7",
                "lifestyle_safety",
                {"integrase": False, "lysogeny": False},
                model="test-model",
                enabled=True,
            )

        self.assertTrue(result["llm_judge_used"])
        self.assertTrue(result["llm_response_parsed"])

    def test_literature_confidence_cap_for_context_only_or_rejected_evidence(self):
        paper_refs = [
            {
                "source": "a",
                "citation": "a",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "direct_sample",
                "claim_type": "lifestyle_safety",
                "claim_support_quality": "technical_context",
                "paper_json_route": "does_not_address_score_claim",
            },
            {
                "source": "b",
                "citation": "b",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "weak_context",
                "claim_type": "amr_virulence",
                "claim_support_quality": "does_not_support_claim",
                "paper_json_route": "rejected_for_this_claim",
            },
            {
                "source": "c",
                "citation": "c",
                "evidence_type": "abstract_or_metadata_text",
                "evidence_quality": "general_context",
                "claim_type": "therapeutic_interpretation",
                "claim_support_quality": "general_context",
                "paper_json_route": "supports_therapeutic_context_only",
            },
        ]
        score = evidence_audit.literature_score_from_quality(
            paper_refs,
            {"abstract_text_count": 3, "total_full_text_source_count": 0},
        )

        self.assertLessEqual(score, 0.45)

    def test_t3_host_range_engineering_is_therapeutic_context_only(self):
        engineering = chunk(
            "Engineering_T3_and_T7_host_range.txt",
            """Evidence scope: sample_specific
Title: Engineering T3 and T7 host range to target protein receptors and guide bacterial evolution

Abstract:
Bacteriophage T3 and T7 host range was engineered to target protein receptors and guide bacterial evolution.
""",
        )
        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "The current evidence is sufficient to treat T3 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [engineering])

        self.assertEqual(result["verdict"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["paper_json_consistency"]["status"], "general_context")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["paper_json_route"], "supports_therapeutic_context_only")
        self.assertNotEqual(ev["paper_json_route"], "supports_score_claim")

    def test_t3_direct_therapeutic_evidence_can_partially_support(self):
        direct = chunk(
            "T3_time_kill_mouse_model.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage T3 therapy in an E. coli infection model

Abstract:
Phage T3 reduced E. coli CFU by 4 logs in a time-kill assay and improved survival in a mouse infection treatment model.
""",
        )
        claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "T3",
            "claim": "The current evidence is sufficient to treat T3 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [direct])

        self.assertEqual(result["verdict"], "PARTIALLY_SUPPORTED")
        ev = result["supporting_evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "direct_support")
        self.assertEqual(ev["paper_json_route"], "supports_score_claim")

    def test_t3_packaging_transduction_is_technical_context_not_full_text_trigger(self):
        packaging = chunk(
            "Packaging_and_transduction_of_non_T3_DNA.txt",
            """Evidence scope: sample_specific
Title: Packaging and transduction of non-T3 DNA by bacteriophage T3

Abstract:
The study maps T3 DNA packaging sequences and a plasmid transduction assay.
""",
        )
        claim = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T3",
            "claim": "T3 has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [packaging],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "does_not_address")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["claim_support_quality"], "technical_context")
        self.assertEqual(ev["paper_json_route"], "does_not_address_score_claim")

    def test_t3_genome_quality_rejects_host_dna_primer_cassette_context(self):
        methods = chunk(
            "Host_dependent_modifications_of_bacteriophage_T3.txt",
            """Evidence scope: sample_specific
Title: Host-dependent modifications of bacteriophage T3 expressing changes in adsorption properties

Abstract:
Y. pestis chromosomal DNA was amplified with primers and a kanamycin cassette was inserted into the bacterial chromosome.
""",
        )
        claim = {
            "claim_id": "T3_GENOME_QUALITY",
            "claim_type": "genome_quality",
            "sample": "T3",
            "claim": "T3 has complete, low-contamination genome-quality metrics in score.json.",
            "report_values": {"completeness": 100.0, "contamination": 0.0, "n_contigs": 1},
        }

        support = classify_chunk_for_claim(claim, methods)

        self.assertNotEqual(support["claim_support_quality"], "direct_support")
        self.assertNotEqual(support["paper_json_route"], "partially_supports_score_claim")
        self.assertIn(support["claim_support_quality"], {"content_mismatch", "weak_context"})
        self.assertIn(support["paper_json_route"], {"does_not_address_score_claim", "rejected_for_this_claim"})

    def test_t3_samase_without_lifestyle_terms_does_not_alarm_absence_claim(self):
        samase = chunk(
            "SAMase_of_Bacteriophage_T3.txt",
            """Evidence scope: sample_specific
Title: SAMase of Bacteriophage T3 Inactivates Escherichia coli's Methionine S-Adenosyltransferase

Abstract:
Bacteriophage T3 SAMase inactivates Escherichia coli methionine S-adenosyltransferase during host restriction and transcription studies.
""",
        )
        claim = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "T3",
            "claim": "T3 has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        support = classify_chunk_for_claim(claim, samase)

        self.assertEqual(support["paper_json_route"], "does_not_address_score_claim")
        self.assertNotEqual(support["paper_json_route"], "requires_full_text_for_score_claim")
        self.assertNotIn("weakens the score.json absence claim", support["route_reason"])
        self.assertIn(support["claim_support_quality"], {"technical_context", "related_context"})

    def test_explicit_lifestyle_transition_in_exact_abstract_weakens_absence_claim(self):
        risk = chunk(
            "Bacteriophage_X_lifestyle.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage X lifestyle markers

Abstract:
Bacteriophage X forms lysogens and encodes an integrase/repressor.
""",
        )
        claim = {
            "claim_id": "X_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": "X",
            "claim": "Bacteriophage X has no detected integrase, lysogeny, recombinase, or transposase markers.",
            "report_values": {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        }

        result = evidence_audit.apply_literature_consistency_to_claim(
            evidence_audit.make_result(claim),
            claim,
            [risk],
        )

        self.assertEqual(result["paper_json_consistency"]["status"], "contradicts")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertEqual(ev["paper_json_route"], "weakens_score_claim")
        self.assertEqual(ev["claim_support_quality"], "risk_context")

    def test_metadata_warning_blocks_direct_score_support(self):
        item = {
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "route_reason": "Direct support before metadata check.",
            "metadata_warnings": ["title_body_topic_mismatch"],
            "claim_support_reasons": [],
            "downgrade_reasons": [],
        }

        downgraded = evidence_audit.apply_metadata_warning_downgrade(item, "therapeutic_interpretation")

        self.assertEqual(downgraded["metadata_warning_severity"], "high")
        self.assertNotEqual(downgraded["claim_support_quality"], "direct_support")
        self.assertNotEqual(downgraded["paper_json_route"], "supports_score_claim")

    def test_p22_therapeutic_contradiction_routes_as_manual_review_support(self):
        p22_risk = chunk(
            "P22_lysogeny_transduction.txt",
            """Evidence scope: sample_specific
Title: Bacteriophage P22 lysogeny and transduction in Salmonella

Abstract:
Bacteriophage P22 forms prophage during lysogeny and mediates generalized transduction in Salmonella Typhimurium.
""",
        )
        claim = {
            "claim_id": "P22_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": "P22",
            "claim": "The current evidence is sufficient to treat P22 as a therapeutically validated phage candidate.",
            "report_values": {"host_evidence_score": None},
        }
        warnings = [{"warning_type": "temperate_phage_risk", "severity": "high"}]

        result = evidence_audit.judge_claim_deterministically(claim, warnings, [p22_risk])

        self.assertEqual(result["verdict"], "CONTRADICTED")
        self.assertEqual(result["paper_json_consistency"]["status"], "supports_manual_review")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertIn(ev["paper_json_route"], {"supports_risk_penalty_not_priority", "supports_manual_review_decision"})
        profile = evidence_audit.calculate_validation_profile([result], warnings, [p22_risk])
        self.assertEqual(profile["therapeutic_readiness"]["score"], 0.0)

    def test_host_context_does_not_fill_missing_structured_host_score(self):
        host = chunk(
            "P22_Salmonella_transduction.txt",
            """Evidence scope: sample_specific
Title: Transduction by bacteriophage P22 in Salmonella Typhimurium

Abstract:
P22 infects Salmonella Typhimurium in transduction experiments.
""",
        )
        claim = {
            "claim_id": "P22_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": "P22",
            "claim": "Host-range evidence for P22 is missing or insufficient.",
            "report_values": {"host_evidence_score": None},
        }

        result = evidence_audit.judge_claim_deterministically(claim, [], [host])

        self.assertEqual(result["verdict"], "DATA_GAP_CONFIRMED")
        self.assertEqual(result["paper_json_consistency"]["status"], "external_context_only")
        ev = result["paper_json_consistency"]["evidence"][0]
        self.assertIn(ev["paper_json_route"], {"supports_external_context_not_score_field", "external_host_context_only"})

    def test_t7_t3_soft_tie_and_p22_hard_penalty(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "literature_consistency": "partially_supported",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
        }
        t7 = {**base, "phage_id": "T7", "genomic_safety_score": 1.0, "red_flag_count": 0}
        t3 = {**base, "phage_id": "T3", "genomic_safety_score": 1.0, "red_flag_count": 0}
        p22 = {
            **base,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_confidence_score": 0.85,
            "therapeutic_readiness_status": "contradicted_or_manual_review",
        }
        for phage in (t7, t3, p22):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        soft = compare_scores.compare_pair(t7, t3)
        self.assertEqual(soft["ranking_reliability"]["ranking_status"], "soft_tie")

        ranked = compare_scores.sort_phages([p22, t3, t7])
        self.assertNotEqual(ranked[0]["phage_id"], "P22")
        self.assertEqual(compare_scores.safety_tier(p22), 0)

    def test_biological_separator_ranks_p22_below_t7_without_pairwise_literature(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "literature_consistency": "context_only",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
        }
        t7 = {
            **base,
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
        }
        p22 = {
            **base,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "raw_marker_fields": {"integrase": True, "lysogeny": True, "amr": False, "virulence": False},
        }
        for phage in (t7, p22):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(t7, p22)

        self.assertEqual(comparison["validated_relation"], "T7_above_P22")
        self.assertTrue(comparison["hard_safety_separator"])
        self.assertEqual(comparison["reasoning_mode"], "deterministic_marker_based_inference")
        self.assertEqual(comparison["literature_support"], "not_required_for_this_separator")
        self.assertFalse(comparison["llm_judge_required"])
        self.assertIn("P22 has integrase/lysogeny marker detected", comparison["separator_basis"])
        self.assertEqual(comparison["ranking_relation_validation"]["status"], "not_validated")
        self.assertLessEqual(comparison["ranking_relation_validation"]["confidence"], 0.6)

    def test_score_json_marker_alone_does_not_create_high_external_reliability(self):
        clean = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "missing",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
        }
        p22 = {
            **clean,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "raw_marker_fields": {"integrase": True, "lysogeny": True, "amr": False, "virulence": False},
        }

        comparison = compare_scores.compare_pair(clean, p22)

        self.assertEqual(comparison["validated_relation"], "T7_above_P22")
        self.assertEqual(comparison["ranking_relation_validation"]["status"], "not_validated")
        self.assertEqual(comparison["ranking_reliability"]["external_literature_validation"], "not_validated")
        self.assertLessEqual(comparison["ranking_reliability"]["confidence"], 0.6)

    def test_literature_supported_claim_chain_raises_ranking_reliability(self):
        clean = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "partially_supported",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            "literature_evidence_items": [],
        }
        p22 = {
            **clean,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "raw_marker_fields": {"integrase": True, "lysogeny": True, "amr": False, "virulence": False},
            "literature_evidence_items": [{
                "verdict": "directly_supported",
                "paper_json_route": "supports_risk_penalty",
                "claim_relevance": "direct",
                "identity_precision": "exact_candidate",
                "precision_score": 0.95,
                "source": "P22 temperate biology paper",
                "pmid": "123456",
                "accession": "NC_002371",
                "snippet": "P22 is temperate and lysogenic; temperate phages require caution for therapy.",
            }],
        }

        comparison = compare_scores.compare_pair(clean, p22)

        self.assertEqual(comparison["ranking_relation_validation"]["status"], "externally_supported")
        self.assertGreaterEqual(comparison["ranking_relation_validation"]["confidence"], 0.9)
        self.assertEqual(comparison["ranking_reliability"]["external_literature_validation"], "externally_supported")
        self.assertEqual(len(comparison["ranking_claims_to_validate"]), 3)

    def test_literature_contradiction_lowers_score_and_ranking_reliability(self):
        clean = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "missing",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            "literature_evidence_items": [],
        }
        contradicted = {
            **clean,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "raw_marker_fields": {"integrase": True, "lysogeny": True, "amr": False, "virulence": False},
            "literature_evidence_items": [{
                "verdict": "contradicted",
                "paper_json_route": "contradicts_score_claim",
                "claim_relevance": "contradicts",
                "identity_precision": "exact_candidate",
                "source": "Contradicting exact phage paper",
            }],
        }

        comparison = compare_scores.compare_pair(clean, contradicted)
        score_reliability = compare_scores.score_reliability_external(contradicted)

        self.assertEqual(score_reliability["external_literature_validation"], "contradicted")
        self.assertEqual(comparison["ranking_relation_validation"]["status"], "not_validated")
        self.assertTrue(comparison["ranking_relation_validation"]["candidate_score_contradiction_present"])
        self.assertFalse(comparison["ranking_relation_validation"]["pairwise_relation_impact_proven"])
        self.assertEqual(comparison["ranking_reliability"]["external_literature_validation"], "not_validated")

    def test_same_tier_context_only_literature_keeps_soft_tie_external_status(self):
        base = {
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.9,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "context_only",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
            "literature_evidence_items": [{
                "verdict": "context_only",
                "paper_json_route": "supports_context_only",
                "claim_relevance": "context_only",
                "identity_precision": "derived_component",
                "source": "T7 polymerase tool paper",
            }],
        }
        phi29 = {**base, "phage_id": "Phi29"}
        t7 = {**base, "phage_id": "T7"}

        comparison = compare_scores.compare_pair(phi29, t7)

        self.assertEqual(comparison["validated_relation"], "unresolved_order_operational_soft_tie")
        self.assertEqual(comparison["ranking_relation_validation"]["status"], "unresolved_order_operational_soft_tie")
        self.assertEqual(
            comparison["soft_tie_validation"],
            "unresolved_no_validated_separator_found",
        )
        self.assertEqual(comparison["exact_order_validation"], "not_validated")
        self.assertEqual(comparison["literature_separator_validation"], "not_validated")
        self.assertEqual(comparison["confidence_in_soft_tie"], 0.60)
        self.assertEqual(comparison["confidence_no_order_is_justified"], 0.60)
        self.assertEqual(comparison["confidence_no_exact_order_is_justified"], 0.60)
        self.assertEqual(comparison["confidence_candidates_are_biologically_equal"], 0.20)
        self.assertEqual(comparison["confidence_candidates_are_biologically_equivalent"], 0.20)
        self.assertFalse(comparison["biological_equivalence_evidence_found"])
        self.assertLess(
            comparison["confidence_candidates_are_biologically_equal"],
            comparison["confidence_no_order_is_justified"],
        )
        self.assertEqual(comparison["confidence_in_exact_order"], 0.25)
        self.assertEqual(comparison["literature_separator_confidence"], 0.30)
        self.assertEqual(comparison["confidence_in_external_separator"], 0.30)
        self.assertIn("context_only_evidence", comparison["confidence_cap_reasons"])
        self.assertTrue(comparison["decision_trace"])

    def test_amr_virulence_marker_creates_hard_separator(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "literature_consistency": "missing",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
        }
        clean = {
            **base,
            "phage_id": "Clean",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "raw_marker_fields": {"amr": False, "virulence": False},
        }
        risky = {
            **base,
            "phage_id": "Risky",
            "genomic_safety_score": 0.4,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "safety_red_flag"}],
            "raw_marker_fields": {"amr": True, "virulence": False},
        }
        for phage in (clean, risky):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(clean, risky)
        separators = compare_scores.ranking_separators(risky)

        self.assertEqual(separators[0]["separator_type"], "amr_virulence")
        self.assertTrue(comparison["hard_safety_separator"])
        self.assertEqual(comparison["ranking_separators"][0]["ranking_weight"], "hard_penalty")

    def test_integrase_repressor_lysogeny_marker_creates_hard_safety_separator(self):
        phage = {
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "raw_marker_fields": {"integrase": True, "repressor": True, "lysogeny": True},
        }

        separators = compare_scores.ranking_separators(phage)

        self.assertEqual(separators[0]["separator_type"], "hard_safety")
        self.assertIn("integrase", separators[0]["evidence_basis"])
        self.assertFalse(separators[0]["requires_literature_line"])

    def test_same_hard_tier_same_score_no_separator_is_soft_tie(self):
        base = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "missing",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
        }
        a = {**base, "phage_id": "T7"}
        b = {**base, "phage_id": "Phi29"}

        comparison = compare_scores.compare_pair(a, b)

        self.assertEqual(comparison["validated_relation"], "unresolved_order_operational_soft_tie")
        # Equal proposed scores without an executed separator search are an
        # explicit operational soft tie, not evidence of an absent separator.
        self.assertEqual(comparison["reasoning_mode"], "no_dedicated_separator_search")
        self.assertEqual(comparison["confidence_for_soft_tie"], 0.9)
        self.assertEqual(comparison["confidence_for_exact_order"], 0.3)

    def test_literature_context_or_count_alone_does_not_create_separator(self):
        base = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "context_only",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
        }
        many_context = {
            **base,
            "phage_id": "T7",
            "literature_confidence_score": 0.9,
            "literature_evidence_items": [
                {"ranking_relevance": "context_only", "source": f"context_{idx}"}
                for idx in range(5)
            ],
        }
        no_context = {**base, "phage_id": "Phi29", "literature_confidence_score": 0.0}

        comparison = compare_scores.compare_pair(many_context, no_context)

        self.assertEqual(comparison["validated_relation"], "unresolved_order_operational_soft_tie")
        self.assertFalse(comparison["hard_safety_separator"])
        self.assertEqual(compare_scores.direct_separator_text(many_context), "none")

    def test_related_or_tool_component_paper_does_not_create_separator(self):
        phage = {
            "phage_id": "T3",
            "literature_evidence_items": [{
                "ranking_relevance": "context_only",
                "source": "T7 RNA polymerase expression vector paper",
                "evidence_scope": "shared_general",
            }],
        }

        self.assertEqual(compare_scores.direct_ranking_separator_items(phage), [])

    def test_ambiguous_marker_routes_to_manual_review_not_strong_ranking(self):
        base = {
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "uncertainty_warning_count": 0,
            "uncertainty_warnings": [],
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.0,
            "therapeutic_readiness_status": "insufficient_evidence",
            "score_arithmetic_status": "verified",
            "literature_consistency": "missing",
            "ranking_reason": {"reason_class": "ranking_reasonably_supported"},
        }
        ambiguous = {**base, "phage_id": "Ambiguous", "raw_marker_fields": {"integrase": "possible"}}
        clean = {**base, "phage_id": "Clean", "raw_marker_fields": {"integrase": False}}

        comparison = compare_scores.compare_pair(ambiguous, clean)

        self.assertEqual(comparison["validated_relation"], "unresolved_order_operational_soft_tie")
        self.assertEqual(comparison["reasoning_mode"], "manual_review_for_ambiguous_marker")
        self.assertTrue(comparison["llm_judge_required"])
        self.assertEqual(compare_scores.direct_separator_text(ambiguous), "none")

    def test_compare_scores_mixed_reliability_and_scoped_literature(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.3,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
            "claim_verdict_counts": {},
            "paper_json_route_counts": {},
            "metadata_warning_severity_counts": {},
        }
        t3 = {**base, "phage_id": "T3", "genomic_safety_score": 1.0, "red_flag_count": 0, "literature_consistency": "partially_supported_with_metadata_warnings"}
        t7 = {**base, "phage_id": "T7", "genomic_safety_score": 1.0, "red_flag_count": 0, "literature_consistency": "partially_supported"}
        p22 = {
            **base,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_consistency": "supported",
            "therapeutic_readiness_status": "contradicted_or_manual_review",
            "paper_json_route_counts": {"supports_risk_penalty_not_priority": 4},
        }
        for phage in (t3, t7, p22):
            phage["safety_tier"] = compare_scores.safety_tier(phage)
            phage["literature_support_scope"] = compare_scores.normalize_literature_consistency_for_ranking(phage)
            phage["hard_flag_types"] = compare_scores.hard_flag_types(phage)
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        ranked = compare_scores.sort_phages([p22, t3, t7])
        pairwise = compare_scores.compare_pairwise(ranked)
        reliability = compare_scores.overall_ranking_reliability(ranked, pairwise)
        validation = compare_scores.build_ranking_validation([t3, t7, p22], ranked)

        self.assertEqual(reliability["ranking_status"], "soft_tie")
        self.assertEqual(reliability["top_group_status"], "soft_tie")
        self.assertEqual(reliability["hard_penalty_separation_status"], "none")
        self.assertEqual(reliability["external_validation_status"], "not_validated")
        self.assertEqual(validation["overall_verdict"], "operational_hard_safety_separation_with_unresolved_order_groups")
        self.assertEqual(compare_scores.normalize_literature_consistency_for_ranking(p22), "risk_penalty_supported")
        self.assertEqual(compare_scores.normalize_literature_consistency_for_ranking(t3), "partially_supported_with_metadata_warnings")

    def test_compare_scores_falsifies_p22_literature_rescue(self):
        clean = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "red_flags": [],
            "literature_confidence_score": 0.2,
        }
        p22 = {
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "literature_confidence_score": 0.9,
        }

        validation = compare_scores.build_ranking_validation([p22, clean], [clean, p22])

        self.assertEqual(validation["order_status"], "contradicted")
        self.assertEqual(validation["hard_rule_status"], "failed")
        self.assertTrue(validation["order_status_is_diagnostic_only"])
        self.assertFalse(validation["exact_reported_ranking_validated"])

    def test_compare_scores_uses_unresolved_therapeutic_requests_for_soft_tie(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "therapeutic_readiness_status": "insufficient_evidence",
            "uncertainty_warning_count": 0,
            "red_flags": [],
            "uncertainty_warnings": [],
            "claim_verdict_counts": {},
            "paper_json_route_counts": {},
            "metadata_warning_severity_counts": {},
            "literature_consistency": "supported",
        }
        t3 = {
            **base,
            "phage_id": "T3",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "literature_confidence_score": 0.9,
            "literature_support_scope": "supported_for_score_claim",
            "unresolved_iterative_requests": [{
                "claim_id": "T3_THERAPEUTIC_READINESS",
                "claim_type": "therapeutic_interpretation",
                "priority": "high",
                "status": "open",
            }],
        }
        t7 = {
            **base,
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "literature_confidence_score": 0.2,
            "literature_support_scope": "partially_supported",
            "unresolved_iterative_requests": [],
        }
        for phage in (t3, t7):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(t3, t7)
        warnings = compare_scores.detect_interpretation_warnings([t3, t7])

        self.assertEqual(comparison["ranking_reliability"]["ranking_status"], "soft_tie")
        self.assertEqual(comparison["comparison_conclusion"], "soft_tie_unresolved_therapeutic_evidence")
        self.assertIn("unresolved_therapeutic_evidence_request", {w["warning_type"] for w in warnings})

    def test_compare_scores_soft_tie_display_ranks(self):
        base = {"red_flag_count": 0, "red_flags": [], "genomic_safety_score": 1.0}
        t3 = {**base, "phage_id": "T3"}
        t7 = {**base, "phage_id": "T7"}
        p22 = {"phage_id": "P22", "genomic_safety_score": 0.45, "red_flag_count": 1, "red_flags": [{"warning_type": "temperate_phage_risk"}]}

        rows = compare_scores.assign_display_ranks([t3, t7, p22])

        self.assertEqual(rows[0]["rank"], rows[1]["rank"])
        self.assertEqual(rows[0]["tie_group"], rows[1]["tie_group"])
        self.assertNotEqual(rows[1]["tie_group"], rows[2]["tie_group"])

    def test_compare_scores_preserves_input_order_inside_soft_ties(self):
        base = {
            "red_flag_count": 0,
            "red_flags": [],
            "genomic_safety_score": 1.0,
            "score_reliability_label": "internally_verified",
            "literature_consistency": "supported",
            "pipeline_confidence_score": 0.8,
            "uncertainty_warning_count": 0,
        }
        t7 = {**base, "phage_id": "T7", "literature_confidence_score": 0.1}
        t3 = {**base, "phage_id": "T3", "literature_confidence_score": 0.9}
        phi29 = {**base, "phage_id": "Phi29", "literature_confidence_score": 0.6}

        ranked = compare_scores.sort_phages([t7, t3, phi29])

        self.assertEqual([p["phage_id"] for p in ranked], ["T7", "T3", "Phi29"])

    def test_compare_scores_exact_order_not_verified_when_soft_ties_exist(self):
        top = {"genomic_safety_score": 1.0, "red_flag_count": 0, "red_flags": []}
        hard = {"genomic_safety_score": 0.45, "red_flag_count": 1, "red_flags": [{"warning_type": "temperate_phage_risk"}]}
        ranked = [
            {**top, "phage_id": "T7"},
            {**top, "phage_id": "T3"},
            {**top, "phage_id": "Phi29"},
            {**hard, "phage_id": "P22"},
            {**hard, "phage_id": "lambda_phage"},
        ]

        validation = compare_scores.build_ranking_validation(ranked, ranked)

        self.assertEqual(validation["order_status"], "exact_order_unresolved_operational_groups")
        self.assertEqual(validation["exact_order_status"], "not_fully_validated_soft_ties")
        self.assertEqual(validation["group_order_status"], "operational_grouping_only")
        self.assertEqual(validation["overall_verdict"], "operational_hard_safety_separation_with_unresolved_order_groups")
        self.assertEqual(validation["validated_group_ranking"], "")
        self.assertEqual(
            validation["operational_group_interpretation"],
            "T7/T3/Phi29 soft tie > P22/lambda_phage soft tie",
        )
        self.assertFalse(validation["tie_group_display_order_is_meaningful"])
        self.assertEqual(validation["soft_tie_groups"][0]["tie_group"], "A")
        self.assertFalse(validation["soft_tie_groups"][0]["internal_order_validated"])
        self.assertEqual(
            validation["soft_tie_groups"][0]["display_order_basis"],
            "input_order_or_stable_sort_only",
        )

    def test_compare_scores_ranking_scope_excludes_low_score_phages(self):
        top = {"genomic_safety_score": 1.0, "red_flag_count": 0, "red_flags": []}
        low = {"genomic_safety_score": 0.45, "red_flag_count": 1, "red_flags": [{"warning_type": "temperate_phage_risk"}]}
        phages = [
            {**top, "phage_id": "Phi29"},
            {**top, "phage_id": "T3"},
            {**top, "phage_id": "T7"},
            {**low, "phage_id": "P22"},
            {**low, "phage_id": "lambda_phage"},
        ]

        scope, included = compare_scores.build_ranking_scope(phages)
        validation = compare_scores.build_ranking_validation(included, included)

        self.assertEqual(scope["included_phages"], ["Phi29", "T3", "T7"])
        self.assertEqual(
            [item["phage_id"] for item in scope["excluded_phages"]],
            ["P22", "lambda_phage"],
        )
        self.assertEqual(
            validation["operational_group_interpretation"],
            "Phi29/T3/T7 soft tie",
        )
        self.assertEqual(validation["validated_group_ranking"], "")
        self.assertNotIn("P22", validation["operational_group_interpretation"])

    def test_standard_ranking_report_reads_like_ranking_validator(self):
        def backend(sample, literature_consistency, literature_score, claims, requests=None):
            return {
                "schema_version": "0.9.1",
                "phage_id": sample,
                "genomic_prediction": {
                    "genomic_safety_score": 1.0,
                    "host_evidence_score": None,
                },
                "evidence_validation": {
                    "validation_profile": {
                        "pipeline_confidence": {"score": 0.8, "label": "high"},
                        "literature_confidence": {"score": literature_score, "label": "medium"},
                        "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                        "evidence_confidence": {"score": 0.5, "label": "medium"},
                        "evidence_status": {},
                    }
                },
                "score_reliability": {
                    "score_arithmetic_status": "verified",
                    "input_support_status": "supported_by_pipeline",
                    "literature_consistency": literature_consistency,
                    "paper_json_route_counts": {},
                    "metadata_warning_severity_counts": {},
                },
                "internal_consistency_warnings": [],
                "classification": {"genomic_safety_label": "high_genomic_safety"},
                "claim_audits": claims,
                "iterative_evidence_requests": {"requests": requests or []},
            }

        phi29_claim = {
            "claim_id": "PHI29_SAFETY_CONTEXT",
            "claim_type": "genome_quality",
            "claim": "Phi29 genomic safety interpretation is checked against loaded records.",
            "paper_json_consistency": {
                "status": "partially_supports",
                "evidence": [{
                    "source_title": "Phi29 genome annotation study",
                    "source": "phi29_annotation.txt",
                    "evidence_type": "abstract_or_metadata_text",
                    "evidence_scope": "sample_specific",
                    "evidence_quality": "direct_sample",
                    "claim_support_quality": "partial_support",
                    "paper_json_route": "partially_supports_score_claim",
                    "pmid": "123456",
                    "year": 2024,
                    "snippet": "The loaded record describes Phi29 genome annotation context.",
                    "route_reason": "Provides partial sample-specific support for the score interpretation.",
                }],
            },
        }
        t3_claim = {
            "claim_id": "T3_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "claim": "Therapeutic readiness requires direct host, killing, in vivo, safety, or production evidence.",
            "missing_evidence": ["Direct killing/in vivo/safety evidence"],
            "paper_json_consistency": {
                "status": "general_context",
                "evidence": [{
                    "source_title": "Therapeutic context paper",
                    "source": "t3_context.txt",
                    "evidence_type": "abstract_or_metadata_text",
                    "evidence_scope": "shared_general",
                    "evidence_quality": "general_context",
                    "claim_support_quality": "general_context",
                    "paper_json_route": "supports_therapeutic_context_only",
                    "doi": "10.1000/t3",
                    "year": 2021,
                    "snippet": "The record discusses general phage therapy context, not T3-specific validation.",
                }],
            },
        }
        t7_claim = {
            "claim_id": "T7_HOST_METADATA",
            "claim_type": "host_evidence",
            "claim": "Host metadata should be sample-specific.",
            "paper_json_consistency": {
                "status": "does_not_address",
                "evidence": [{
                    "source": "t7_weak_context.txt",
                    "evidence_type": "abstract_or_metadata_text",
                    "evidence_scope": "shared_general",
                    "evidence_quality": "weak_context",
                    "claim_support_quality": "weak_context",
                    "paper_json_route": "does_not_address_score_claim",
                }],
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            payloads = [
                backend("Phi29", "partially_supported", 0.6, [phi29_claim], [{
                    "claim_id": "PHI29_ANNOTATION_PROVENANCE",
                    "claim_type": "annotation_completeness",
                    "priority": "medium",
                    "status": "open",
                    "reason": "Annotation provenance/database versions should be reviewed.",
                }]),
                backend("T3", "context_only", 0.6, [t3_claim], [{
                    "claim_id": "T3_THERAPEUTIC_READINESS",
                    "claim_type": "therapeutic_interpretation",
                    "priority": "high",
                    "status": "open",
                    "reason": "Needed to validate therapeutic relevance.",
                }]),
                backend("T7", "context_only", 0.45, [t7_claim]),
            ]
            for payload in payloads:
                (outputs / f"{payload['phage_id']}_evidence_audit_backend.json").write_text(
                    json.dumps(payload),
                    encoding="utf-8",
                )

            compare_scores.generate_report(outputs)

            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        self.assertIn("## Executive Ranking Verdict", report)
        self.assertIn("## User/Test Summary", report)
        self.assertIn("Operational ranking interpretation:", report)
        self.assertIn("Exact row order:", report)
        self.assertIn("Exact DELFI row order:", report)
        self.assertIn("Corrected interpretation trust:", report)
        self.assertIn("## Evidence Improvement Run Summary", report)
        self.assertLess(report.index("## User/Test Summary"), report.index("## Evidence Improvement Run Summary"))
        self.assertIn("## Reliability Dashboard", report)
        self.assertIn("## DELFI/Database Score Basis", report)
        self.assertIn("## Score Reliability by Candidate", report)
        self.assertIn("## Ranking Confidence Breakdown", report)
        self.assertIn("## Ranking Decision Table", report)
        self.assertIn("Direct ranking-separating evidence", report)
        self.assertIn("## Pairwise Ranking Matrix", report)
        self.assertIn("## Pairwise Claim Chains", report)
        self.assertIn("Final ranking reliability:", report)
        self.assertIn("Claim chain:", report)
        self.assertIn("## What Would Break This Tie?", report)
        self.assertIn("Detailed source-level evidence is available in the per-sample evidence audit outputs", report)
        self.assertNotIn("## Literature Evidence Support", report)
        self.assertNotIn("| Claim checked | Verdict | Evidence type | Source |", report)
        self.assertNotIn("Direct support | Context-only evidence | Contradictions | Missing high-priority evidence | Literature confidence", report)
        self.assertNotIn("| Pair | Hard safety comparison | Genomic safety comparison | Direct separator found? | Validated relation | External validation | Confidence |", report)
        for sample in ["Phi29", "T3", "T7"]:
            self.assertIn(f"### {sample}", report)
        self.assertIn("Context-only evidence: present, not used for ordering", report)
        self.assertIn("### Ranking-critical blockers", report)
        self.assertIn("### Optional direct separator gaps", report)
        self.assertIn("T3_THERAPEUTIC_READINESS", report)
        self.assertIn("### Non-ranking-critical research gaps", report)
        self.assertIn("PHI29_ANNOTATION_PROVENANCE", report)

        by_id = {row["phage_id"]: row for row in report_json["ranked_phages"]}
        self.assertEqual(by_id["T3"]["literature_evidence_counts"]["direct_support"], 0)
        self.assertEqual(by_id["T3"]["literature_evidence_counts"]["context_only_records"], 1)
        self.assertEqual(by_id["Phi29"]["literature_evidence_counts"]["supporting_records"], 1)
        self.assertEqual(by_id["T3"]["literature_evidence_items"][0]["ranking_relevance"], "context_only")
        self.assertIn("therapeutic_evidence", by_id["T3"])
        self.assertIn("pairwise_ranking_matrix", report_json)
        for field in [
            "user_test_summary",
            "reliability_dashboard",
            "score_reliability_by_candidate",
            "claim_level_score_validation",
            "ranking_confidence_breakdown",
            "confidence_scale",
            "confidence_cap_reasons",
            "soft_tie_validation",
            "exact_order_validation",
            "literature_separator_validation",
        ]:
            self.assertIn(field, report_json)
        self.assertEqual(len(report_json["reliability_dashboard"]), 3)
        user_summary = report_json["user_test_summary"]
        self.assertEqual(user_summary["exact_ranking_trust_level"], "not_trusted_exact_order")
        self.assertFalse(user_summary["exact_order_validated"])
        self.assertIn("pairwise_user_conclusions", user_summary)
        self.assertIn("candidate_literature_summary", user_summary)
        self.assertIn("candidate_score_validity_summary", user_summary)
        self.assertTrue(any(flag["flag"] == "exact_order_not_validated" for flag in user_summary["red_flags"]))
        self.assertTrue(any(
            item["conclusion"] == "Preserve unresolved order (operational tie; equivalence unproven)"
            for item in user_summary["pairwise_user_conclusions"]
        ))
        for sample in ["Phi29", "T3", "T7"]:
            reliability = report_json["score_reliability_by_candidate"][sample]
            self.assertIn("pipeline_score_provenance_confidence", reliability)
            self.assertIn("literature_validation_confidence", reliability)
            self.assertIn("score_reliability_confidence", reliability)
            self.assertIn("literature_validation_confidence", reliability["score_reliability_external"])
            self.assertIn("score_reliability_confidence", reliability["score_reliability_external"])
        self.assertTrue(
            any("context_only_evidence" in reason for reason in report_json["confidence_cap_reasons"]["phages"]["T3"])
        )
        for row in report_json["pairwise_ranking_matrix"]:
            if row["validated_relation"] == "unresolved_order_operational_soft_tie":
                self.assertIn("same_hard_tier", row["reason_codes"])
                self.assertIn("same_genomic_safety_score", row["reason_codes"])
                self.assertIn("confidence_in_soft_tie", row)
                self.assertIn("confidence_in_exact_order", row)
                self.assertLessEqual(row["confidence_in_exact_order"], 0.35)
                self.assertEqual(row["literature_separator_validation"], "not_validated")

    def test_full_ranking_report_still_contains_raw_literature_rows(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "Phi29",
            "genomic_prediction": {
                "genomic_safety_score": 1.0,
                "host_evidence_score": None,
            },
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.6, "label": "medium"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.5, "label": "medium"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [{
                "claim_id": "PHI29_SAFETY_CONTEXT",
                "claim_type": "genome_quality",
                "claim": "Phi29 genomic safety interpretation.",
                "paper_json_consistency": {
                    "status": "partially_supports",
                    "evidence": [{
                        "source_title": "Phi29 genome annotation study",
                        "source": "phi29_annotation.txt",
                        "evidence_scope": "sample_specific",
                        "evidence_quality": "direct_sample",
                        "claim_support_quality": "partial_support",
                        "paper_json_route": "partially_supports_score_claim",
                        "pmid": "123456",
                        "snippet": "The loaded record describes Phi29 genome annotation context.",
                    }],
                },
            }],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "Phi29_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs, report_detail="full")
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")

        self.assertIn("## Literature Evidence Support", report)
        self.assertIn("| Claim checked | Verdict | Evidence type | Source |", report)
        self.assertIn("Phi29 genome annotation study", report)
        self.assertIn("123456", report)

    def test_summary_ranking_report_keeps_only_core_sections(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {"genomic_safety_score": 1.0, "host_evidence_score": None},
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.0, "label": "none"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.5, "label": "medium"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs, report_detail="summary")
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")

        self.assertIn("## Executive Ranking Verdict", report)
        self.assertIn("## Pairwise Ranking Matrix", report)
        self.assertIn("## Operational Unresolved-Order Groups", report)
        self.assertNotIn("## Ranking Decision Table", report)
        self.assertNotIn("## Ranking-Relevant Evidence Summary", report)
        self.assertNotIn("## Literature Evidence Support", report)

    def test_duplicate_records_do_not_inflate_support_counts(self):
        claim = {
            "claim_id": "T7_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "claim": "T7 therapeutic readiness claim.",
            "paper_json_consistency": {
                "status": "supported",
                "evidence": [
                    {
                        "source_title": "Same T7 killing assay",
                        "source": "001_Same_T7_killing_assay.txt",
                        "pmid": "777",
                        "claim_support_quality": "direct_support",
                        "paper_json_route": "supports_score_claim",
                        "snippet": "T7 killing assay support.",
                    },
                    {
                        "source_title": "Same T7 killing assay",
                        "source": "099_Same_T7_killing_assay.txt",
                        "pmid": "777",
                        "claim_support_quality": "direct_support",
                        "paper_json_route": "supports_score_claim",
                        "snippet": "Duplicate chunk from the same source.",
                    },
                ],
            },
        }
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {"genomic_safety_score": 1.0, "host_evidence_score": 1.0},
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.8, "label": "high"},
                    "therapeutic_readiness": {"score": 0.8, "status": "partially_supported"},
                    "evidence_confidence": {"score": 0.8, "label": "high"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified", "input_support_status": "supported_by_pipeline"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [claim],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs)
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        counts = report_json["ranked_phages"][0]["literature_evidence_counts"]
        self.assertEqual(counts["direct_support"], 1)
        self.assertEqual(counts["supporting_records"], 1)
        self.assertEqual(counts["unique_source_count"], 1)
        self.assertEqual(counts["evidence_chunk_count"], 2)

    def test_compare_scores_refuses_plan_only_outputs_as_final_literature_support(self):
        plan_only = {
            "schema_version": "0.9.1",
            "audit_mode": "plan_only",
            "phage_id": "T7",
            "iterative_evidence_requests": {
                "requests": [{
                    "claim_id": "T7_THERAPY",
                    "claim_type": "therapeutic_interpretation",
                    "priority": "high",
                    "status": "open",
                }]
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_plan_only_audit_backend.json").write_text(json.dumps(plan_only), encoding="utf-8")
            compare_scores.generate_report(outputs)
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))
            report_md = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")

        self.assertEqual(report_json["literature_validation_status"], "unavailable")
        self.assertEqual(report_json["plan_only_backend_count"], 1)
        self.assertEqual(report_json["ranked_phages"], [])
        self.assertIn("Plan-only preflight outputs", report_md)

    def test_compare_scores_hard_flagged_soft_tie_not_ranked_by_therapeutic_gap(self):
        base = {
            "score_reliability_label": "internally_verified",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "literature_confidence_score": 0.8,
            "therapeutic_readiness_status": "blocked_by_hard_safety_flags_or_manual_review",
            "uncertainty_warning_count": 0,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "genomic_safety_score": 0.45,
            "unresolved_iterative_requests": [{
                "claim_type": "therapeutic_interpretation",
                "priority": "high",
                "status": "open",
            }],
        }
        p22 = {**base, "phage_id": "P22"}
        lam = {**base, "phage_id": "lambda_phage"}
        for phage in (p22, lam):
            phage["ranking_reason"] = compare_scores.classify_ranking_reason(phage)

        comparison = compare_scores.compare_pair(p22, lam)

        self.assertEqual(comparison["validated_relation"], "unresolved_order_operational_soft_tie")
        self.assertEqual(comparison["comparison_conclusion"], "hard_flagged_soft_tie_manual_review")
        self.assertIn("not strongly ordered", comparison["explanation"])
        self.assertIn("hard safety/temperate markers", comparison["explanation"])

    def test_compare_scores_therapeutic_status_respects_host_missing_and_hard_flags(self):
        promising = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "red_flag_count": 0,
            "host_evidence_score": None,
            "therapeutic_readiness_status": "partially_supported",
            "unresolved_iterative_requests": [],
        }
        hard_flagged = {
            **promising,
            "phage_id": "P22",
            "genomic_safety_score": 0.45,
            "red_flag_count": 1,
            "red_flags": [{"warning_type": "temperate_phage_risk"}],
            "therapeutic_readiness_status": "insufficient_evidence",
        }

        promising_status, _ = compare_scores.therapeutic_status_for_ranking(promising)
        hard_status, _ = compare_scores.therapeutic_status_for_ranking(hard_flagged)

        self.assertEqual(promising_status, "partially_supported_but_host_metadata_missing")
        self.assertEqual(hard_status, "blocked_by_hard_safety_flags_or_manual_review")

    def test_report_generation_does_not_call_llm_or_rerun_audits_by_default(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {
                "genomic_safety_score": 1.0,
                "host_evidence_score": None,
                "raw_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            },
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.0, "label": "none"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.5, "label": "medium"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_type": "host_evidence",
                "claim": "T7 host-range evidence is unresolved.",
                "paper_json_consistency": {"status": "not_validated", "evidence": []},
            }],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            with patch.object(evidence_audit, "apply_optional_llm_judge", side_effect=AssertionError("LLM should not be called")):
                with patch.object(evidence_audit, "run_audit", side_effect=AssertionError("full audit should not rerun")):
                    compare_scores.generate_report(outputs)

            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        self.assertEqual(report_json["ranked_phages"][0]["phage_id"], "T7")
        self.assertIn("reliability_dashboard", report_json)

    def test_missing_backend_fields_render_warning_without_recomputation(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "Sparse",
            "genomic_prediction": {},
            "evidence_validation": {"validation_profile": {}},
            "score_reliability": {},
            "internal_consistency_warnings": [],
            "classification": {},
            "claim_audits": [],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "Sparse_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs)
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        warning_types = {warning["warning_type"] for warning in report_json["interpretation_warnings"]}
        self.assertIn("missing_backend_reliability_fields", warning_types)
        self.assertIn("reported_genomic_safety_score", json.dumps(report_json["interpretation_warnings"]))
        self.assertIn("## Reliability Dashboard", report)
        self.assertIn(
            "raw_marker_fields",
            json.dumps(report_json["interpretation_warnings"]),
        )

    def test_product_maturity_thresholds_and_manual_review_override(self):
        self.assertEqual(
            compare_scores.maturity_state(0.45, external_status="not_validated")["evidence_maturity"],
            "research_needed",
        )
        self.assertEqual(
            compare_scores.maturity_state(
                0.55,
                external_status="externally_supported",
                manual_review_required=True,
                direct_evidence=True,
            )["evidence_maturity"],
            "research_needed",
        )
        self.assertEqual(
            compare_scores.maturity_state(
                0.75,
                external_status="partially_supported",
                promising_evidence=True,
            )["evidence_maturity"],
            "research_grade_provisional",
        )
        self.assertEqual(
            compare_scores.maturity_state(
                0.89,
                external_status="partially_supported",
                promising_evidence=True,
            )["evidence_maturity"],
            "research_grade_provisional",
        )
        self.assertEqual(
            compare_scores.maturity_state(
                0.90,
                external_status="externally_supported",
                direct_evidence=True,
            )["evidence_maturity"],
            "customer_grade_validated",
        )
        self.assertEqual(
            compare_scores.maturity_state(
                0.95,
                external_status="contradicted",
                direct_evidence=True,
            )["evidence_maturity"],
            "disproven",
        )

    def test_weakened_requires_concrete_rendered_trigger(self):
        false_weakening = {
            "phage_id": "T7",
            "score_arithmetic_status": "verified",
            "pipeline_confidence_score": 0.8,
            "literature_evidence_items": [{
                "verdict": "context_only",
                "paper_json_route": "weakens_score_claim",
                "claim_relevance": "context_only",
                "identity_precision": "derived_component",
                "source": "T7 polymerase method paper",
            }],
        }
        verdict = compare_scores.external_validation_for_phage(false_weakening)

        self.assertNotEqual(verdict["status"], "weakened")
        self.assertEqual(verdict["weakening_triggers"], [])

        real_weakening = {
            **false_weakening,
            "literature_evidence_items": [{
                "claim_id": "T7_SCORE",
                "verdict": "not_checked",
                "paper_json_route": "weakens_score_claim",
                "claim_relevance": "weakens",
                "identity_precision": "exact_candidate",
                "evidence_scope": "sample_specific",
                "source": "Exact T7 safety finding",
                "snippet": "Exact-candidate finding weakens the reported score claim.",
            }],
        }
        verdict = compare_scores.external_validation_for_phage(real_weakening)

        self.assertEqual(verdict["status"], "weakened")
        self.assertEqual(len(verdict["weakening_triggers"]), 1)
        self.assertEqual(verdict["validation_direction"], "negative")

    def test_missing_delfi_provenance_caps_traceability(self):
        phage = {
            "phage_id": "T7",
            "source_file": "outputs/T7_evidence_audit_backend.json",
            "genomic_safety_score": 1.0,
            "pipeline_confidence_score": 0.95,
            "score_arithmetic_status": "verified",
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            "red_flags": [],
        }

        trace = compare_scores.delfi_database_traceability_from_phage(phage)

        self.assertEqual(trace["status"], "weakly_traceable")
        self.assertLessEqual(trace["confidence"], 0.70)
        self.assertIn("database_names", trace["missing_provenance"])
        self.assertIn("missing_database_names", trace["traceability_cap_reasons"])

    def test_product_summary_renders_research_needed_not_false_validation(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {
                "genomic_safety_score": 1.0,
                "host_evidence_score": None,
                "raw_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            },
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.75, "label": "medium"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.55, "label": "medium"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {
                "score_arithmetic_status": "verified",
                "input_support_status": "supported_by_pipeline",
                "literature_consistency": "context_only",
            },
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [{
                "claim_id": "T7_CONTEXT",
                "claim_type": "host_evidence",
                "claim": "Host evidence should be direct.",
                "paper_json_consistency": {
                    "status": "does_not_address",
                    "evidence": [{
                        "source": "context.txt",
                        "evidence_scope": "shared_general",
                        "evidence_quality": "general_context",
                        "claim_support_quality": "general_context",
                        "paper_json_route": "supports_context_only",
                    }],
                },
            }],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs)
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        self.assertIn("## Product-Grade Conclusions", report)
        self.assertIn("## Research-Grade Provisional Findings", report)
        self.assertIn("## Research Needed", report)
        self.assertIn("Research needed", report)
        self.assertIn("external_score_claim_validation_required", report)
        self.assertNotIn("Validated with 55% confidence", report)
        self.assertEqual(
            report_json["ranked_phages"][0]["score_reliability_external"]["final_score_reliability"],
            "traceable_but_externally_under_validated",
        )
        for field in [
            "score_provenance",
            "external_validation",
            "technical_reliability",
            "product_maturity",
            "research_plan",
        ]:
            self.assertIn(field, report_json)
        self.assertFalse(report_json["product_validation_summary"][0]["customer_grade"])
        self.assertEqual(
            report_json["product_validation_summary"][0]["evidence_improvement_status"],
            "not_attempted",
        )
        self.assertEqual(
            report_json["product_validation_summary"][0]["skip_reason"],
            "external_score_claim_validation_required",
        )
        self.assertTrue(report_json["product_evidence_acquisition_plan"])

    def test_evidence_improvement_ledger_and_proof_rows_render(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {
                "genomic_safety_score": 1.0,
                "host_evidence_score": None,
                "raw_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            },
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.75, "label": "medium"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.55, "label": "medium"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified", "literature_consistency": "partially_supported"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [{
                "claim_id": "T7_GENOME_QUALITY",
                "claim_type": "genome_quality",
                "claim": "T7 genome quality is supported by loaded literature.",
                "paper_json_consistency": {
                    "status": "partially_supports",
                    "evidence": [{
                        "source_title": "T7 genome study",
                        "source": "t7_genome.txt",
                        "evidence_scope": "sample_specific",
                        "evidence_quality": "direct_sample",
                        "claim_support_quality": "partial_support",
                        "paper_json_route": "partially_supports_score_claim",
                        "pmid": "777",
                        "snippet": "The loaded record addresses T7 genome evidence.",
                        "route_reason": "Directly relevant to the reported T7 score claim.",
                    }],
                },
            }],
            "iterative_evidence_requests": {"requests": []},
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            compare_scores.generate_report(outputs)
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        self.assertIn("## Evidence Improvement Run Summary", report)
        self.assertIn("## Evidence Improvement Confidence Ledger", report)
        self.assertIn("## Literature / Database Proof Tables", report)
        self.assertIn("T7 genome study", report)
        self.assertIn("evidence_improvement_ledger", report_json)
        self.assertIn("literature_database_proof_rows", report_json)
        self.assertTrue(report_json["evidence_improvement_ledger"])
        self.assertTrue(report_json["literature_database_proof_rows"])
        self.assertEqual(report_json["evidence_improvement_run_summary"]["mode"], "validate")

    def test_evidence_improve_exhausted_requires_and_renders_query_attempts(self):
        backend = {
            "schema_version": "0.9.1",
            "phage_id": "T7",
            "genomic_prediction": {
                "genomic_safety_score": 1.0,
                "host_evidence_score": None,
                "raw_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            },
            "evidence_validation": {
                "validation_profile": {
                    "pipeline_confidence": {"score": 0.8, "label": "high"},
                    "literature_confidence": {"score": 0.0, "label": "none"},
                    "therapeutic_readiness": {"score": 0.2, "status": "insufficient_evidence"},
                    "evidence_confidence": {"score": 0.3, "label": "low"},
                    "evidence_status": {},
                }
            },
            "score_reliability": {"score_arithmetic_status": "verified", "literature_consistency": "missing"},
            "internal_consistency_warnings": [],
            "classification": {"genomic_safety_label": "high_genomic_safety"},
            "claim_audits": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_type": "host_evidence",
                "claim": "T7 host-range evidence is unresolved.",
                "paper_json_consistency": {"status": "not_validated", "evidence": []},
            }],
            "iterative_evidence_requests": {"requests": []},
        }
        manifest = {
            "attempts": [{
                "sample": "T7",
                "claim_id": "T7_host_evidence",
                "evidence_request_id": "req-host",
                "normalized_query": "t7 host range eop",
                "query_hash": "abc123",
                "source": "PubMed",
                "timestamp": "2026-07-08T00:00:00+00:00",
                "records_found": 3,
                "records_accepted": 1,
                "records_useful_for_claim": 0,
                "status": "no_useful_records",
            }]
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            (outputs / "fetch_attempt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (outputs / "pipeline_timing_report.json").write_text(json.dumps({
                "rows": [{"stage": "targeted_fetch", "seconds": 1.0, "skipped": False}],
            }), encoding="utf-8")
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "started_at_utc": "2026-07-01T00:00:00+00:00",
            }), encoding="utf-8")
            (outputs / "pipeline_execution_context.json").write_text(json.dumps({
                "optional_separator_fetch_requested": True,
                "include_optional_separator_evidence": True,
            }), encoding="utf-8")
            compare_scores.generate_report(outputs, report_mode="evidence-improve")
            report = (outputs / "ranking_validation_report.md").read_text(encoding="utf-8")
            report_json = json.loads((outputs / "ranking_validation_report.json").read_text(encoding="utf-8"))

        exhausted = [
            row for row in report_json["evidence_improvement_ledger"]
            if row["improvement_status"] == "attempted_optional_separator_exhausted"
        ]
        self.assertTrue(exhausted)
        self.assertNotIn(
            "Exact internal row order",
            {row["claim_id"] for row in report_json["evidence_improvement_ledger"]},
        )
        self.assertEqual(exhausted[0]["queries_attempted"][0]["source"], "PubMed")
        self.assertIn("Evidence improvement was attempted and exhausted", report)
        self.assertEqual(
            report_json["evidence_improvement_run_summary"]["queries_attempted"],
            sum(len(row["queries_attempted"]) for row in report_json["evidence_improvement_ledger"]),
        )

    def test_exhausted_without_query_attempts_fails_consistency_validation(self):
        final = {
            "evidence_improvement_ledger": [{
                "claim_id": "T7 host evidence",
                "improvement_status": "exhausted",
                "confidence_after_improvement": 0.35,
                "confidence_gain": 0.0,
                "queries_attempted": [],
            }],
            "ranking_relation_evidence_ledger": [],
            "product_validation_summary": [],
        }

        with self.assertRaisesRegex(ValueError, "exhausted requires"):
            compare_scores.validate_evidence_improvement_integrity(final)

    def test_confidence_gain_without_evidence_attribution_fails(self):
        final = {
            "evidence_improvement_ledger": [{
                "claim_id": "T7 score reliability",
                "improvement_status": "reached_research_grade",
                "confidence_after_improvement": 0.72,
                "confidence_gain": 0.12,
                "queries_attempted": [{"query": "T7", "source": "PubMed"}],
                "evidence_items_responsible_for_confidence_gain": [],
            }],
            "ranking_relation_evidence_ledger": [],
            "product_validation_summary": [],
        }

        with self.assertRaisesRegex(ValueError, "confidence_gain requires"):
            compare_scores.validate_evidence_improvement_integrity(final)

    def test_soft_tie_high_confidence_requires_separator_search(self):
        final = {
            "evidence_improvement_ledger": [],
            "ranking_relation_evidence_ledger": [{
                "relation": "T7 vs T3",
                "separator_search_status": "not_attempted",
                "confidence_in_soft_tie": 0.85,
            }],
            "product_validation_summary": [],
        }

        with self.assertRaisesRegex(ValueError, "soft tie confidence"):
            compare_scores.validate_evidence_improvement_integrity(final)

    def test_cache_reused_requires_key_timestamp_and_prior_summary(self):
        final = {
            "evidence_improvement_ledger": [{
                "claim_id": "T7 host evidence",
                "improvement_status": "cache_reused",
                "confidence_after_improvement": 0.72,
                "confidence_gain": 0.0,
                "queries_attempted": [],
                "cache_key": "cache-key",
                "cache_timestamp": None,
                "prior_attempt_summary": {"queries_attempted": 1},
            }],
            "ranking_relation_evidence_ledger": [],
            "product_validation_summary": [],
        }

        with self.assertRaisesRegex(ValueError, "cache_reused requires"):
            compare_scores.validate_evidence_improvement_integrity(final)

    def test_score_claims_are_components_not_raw_score_or_host_gap(self):
        phage = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "host_evidence_score": None,
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
        }

        claims = compare_scores.reported_score_claims_from_phage(phage)

        claim_ids = {claim["claim_id"] for claim in claims}
        claim_types = {claim["claim_type"] for claim in claims}
        self.assertIn("T7_GENOMIC_SAFETY_SCORE", claim_ids)
        score_parent = next(
            claim for claim in claims if claim["claim_id"] == "T7_GENOMIC_SAFETY_SCORE"
        )
        self.assertEqual(score_parent["aggregation_role"], "compound_parent")
        self.assertIsNone(score_parent["leaf_claim_id"])
        self.assertNotIn("host_evidence", claim_types)
        self.assertIn("amr_virulence_absence", claim_types)
        self.assertIn("temperate_lifestyle_risk_absence", claim_types)

    def test_absence_claim_context_only_is_not_partial_support(self):
        phage = {
            "phage_id": "T7",
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            "delfi_database_traceability": {
                "status": "weakly_traceable",
                "confidence": 0.7,
                "missing_provenance": ["database_names"],
            },
            "literature_evidence_items": [{
                "claim_type": "amr_virulence",
                "verdict": "partially_supported",
                "paper_json_route": "partially_supports_score_claim",
                "evidence_scope": "shared_general",
                "claim_relevance": "context_only",
                "identity_precision": "general_context",
                "precision_score": 0.1,
            }],
        }
        claim = {
            "claim_id": "T7_AMR_VIRULENCE",
            "claim_type": "amr_virulence_absence",
        }

        validation = compare_scores.external_validation_for_score_claim(phage, claim)

        self.assertEqual(validation["status"], "provenance_insufficient")
        row = compare_scores.claim_level_score_validation_for_phage({
            **phage,
            "reported_score_claims": [{**claim, "reported_value": "no reported AMR/virulence markers"}],
        })[0]
        self.assertEqual(row["validation_route"], "structured_annotation")
        self.assertEqual(row["validation_direction"], "neutral_insufficient")
        self.assertLessEqual(row["confidence_in_reported_claim"], 0.70)

    def test_product_plan_records_target_achieved_and_budget(self):
        row = compare_scores.product_summary_row(
            "T7 host evidence",
            compare_scores.maturity_state(
                0.70,
                external_status="partially_supported",
                promising_evidence=True,
            ),
            next_needed=[{
                "evidence_type": "host_range_or_EOP",
                "priority": "high",
                "suggested_queries": ["T7 host range EOP"],
                "would_change_decision": True,
            }],
        )

        plan = compare_scores.build_product_evidence_acquisition_plan([row])

        self.assertEqual(row["evidence_maturity"], "research_needed")
        self.assertEqual(row["target_confidence"], 0.90)
        self.assertEqual(row["achieved_confidence"], 0.70)
        self.assertFalse(row["customer_grade"])
        self.assertTrue(plan[0]["should_attempt_improvement"])
        self.assertEqual(plan[0]["budget"]["max_queries_per_claim"], 2)
        self.assertEqual(plan[0]["target_confidence"], 0.90)
        self.assertTrue(plan[0]["evidence_improvement_plan"])

    def test_excluded_candidates_are_not_main_product_rows(self):
        in_scope = {
            "phage_id": "T7",
            "genomic_safety_score": 1.0,
            "pipeline_confidence_score": 0.8,
            "score_arithmetic_status": "verified",
            "raw_marker_fields": {"integrase": False, "lysogeny": False, "amr": False, "virulence": False},
            "external_literature_validation": {"status": "not_validated", "confidence": 0.3},
            "score_reliability_external": {"score_reliability_confidence": 0.6},
        }
        excluded = {
            **in_scope,
            "phage_id": "P22",
            "genomic_safety_score": 0.2,
            "external_literature_validation": {"status": "externally_supported", "confidence": 0.9},
        }
        ranking_scope, included = compare_scores.build_ranking_scope([in_scope, excluded])
        product_rows = compare_scores.build_product_validation_summary(included, [], {"exact_order_status": "verified"})
        excluded_rows = compare_scores.build_excluded_candidate_audit_summary([in_scope, excluded], ranking_scope)

        self.assertTrue(all(not row["claim_or_relation"].startswith("P22 ") for row in product_rows))
        self.assertEqual(excluded_rows[0]["phage_id"], "P22")


if __name__ == "__main__":
    unittest.main()
