import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_evidence_pipeline  # noqa: E402
import compare_scores  # noqa: E402

DEFAULT_LLM_JUDGE_MAX_CANDIDATES = run_evidence_pipeline.evidence_audit.LLM_JUDGE_MAX_CANDIDATES


class RunEvidencePipelineTests(unittest.TestCase):
    def tearDown(self):
        run_evidence_pipeline.evidence_audit.LLM_JUDGE_MAX_CANDIDATES = DEFAULT_LLM_JUDGE_MAX_CANDIDATES

    def make_args(self, reports_dir, outputs_dir, **overrides):
        defaults = {
            "reports_dir": str(reports_dir),
            "outputs_dir": str(outputs_dir),
            "fetch_first": False,
            "skip_fetch": False,
            "skip_audit": False,
            "skip_compare": False,
            "mode": "research",
            "run_profile": "ranking-reliability",
            "precision_profile": "standard",
            "attempt_literature_90_for_targetable_claims": False,
            "speed_profile": "standard",
            "speed_debug_profile": False,
            "report_audience": "client",
            "cached_report_only": False,
            "fetch_missing_ranking_critical": False,
            "full_clean_rebuild": False,
            "force_literature_fetch": False,
            "include_optional_separator_evidence": False,
            "iterative": False,
            "enable_iterative_fetch": False,
            "disable_iterative_fetch": False,
            "max_targeted_iterations": 2,
            "max_fetch_iterations_per_claim": None,
            "max_queries_per_iteration": None,
            "max_records_per_iteration": None,
            "max_fulltexts_per_claim": None,
            "max_live_llm_per_claim": None,
            "use_existing_cache": False,
            "no_global_cache_refresh": False,
            "ranking_first": False,
            "fetch_ranking_critical_only": False,
            "skip_non_ranking_critical_claims": False,
            "verify_audit_integrity": False,
            "strict_audit_integrity": False,
            "force_audit": False,
            "force_fetch": False,
            "force_research": False,
            "fetch_workers": 2,
            "targeted_fetch_workers": 1,
            "audit_workers": 1,
            "fetch_retry_after_days": 14,
            "max_results": 3,
            "top_missing": 4,
            "no_reset_fetch": False,
            "max_queries_per_claim": 2,
            "max_queries_per_pair": 2,
            "max_queries_per_candidate": None,
            "max_backend_queries_per_claim": None,
            "max_backend_queries_per_candidate": None,
            "max_backend_queries_total": None,
            "max_sources_per_claim": 5,
            "max_records_per_claim": None,
            "max_records_per_pair": 5,
            "max_records_per_candidate": None,
            "max_llm_calls_per_claim": 1,
            "max_llm_judgments_per_claim": None,
            "max_llm_judgments_per_pair": 1,
            "max_live_llm_calls_total": None,
            "max_seconds_per_claim": 30,
            "max_seconds_per_pair": 30,
            "max_seconds_per_candidate": None,
            "max_total_improvement_seconds": 180,
            "max_total_runtime_seconds": None,
            "min_expected_confidence_gain": 0.05,
            "max_llm_timeouts_per_run": 2,
            "max_llm_timeouts": None,
            "disable_live_llm_after_timeout_rate": 0.5,
            "literature_target_confidence": None,
            "max_literature_escalation_queries_per_claim": None,
            "max_literature_escalation_records_per_claim": None,
            "max_fulltext_per_claim": None,
            "max_llm_finalists_per_claim": None,
            "pairwise_scheduling": "ranking-critical",
            "max_pairs_to_audit": None,
            "deterministic_prefilter": True,
            "judge_finalists_only": True,
            "allow_non_finalist_llm_debug_judging": False,
            "customer_grade_target_confidence": 0.90,
            "research_grade_min_confidence": 0.70,
            "max_reasonable_confidence_without_direct_evidence": 0.70,
            "embed_model": "test-embed",
            "top_k": 2,
            "rebuild_cache": False,
            "ignore_manual_papers": False,
            "use_rag": False,
            "use_llm_judge": False,
            "llm_rejudge_ranking_finalists": False,
            "use_qwen8_judge": False,
            "llm_judge_model": "test-judge",
            "llm_timeout": 11.0,
            "llm_judge_max_candidates": 4,
            "enable_llm_borderline_triage": False,
            "disable_llm_borderline_triage": False,
            "max_llm_triage_calls_per_claim": 1,
            "max_llm_triage_calls_total": 6,
            "verify_metadata_online": False,
            "continue_on_audit_error": False,
            "refresh_literature_cache": False,
            "no_literature_cache": False,
            "refresh_llm_judge_cache": False,
            "no_llm_judge_cache": False,
            "force_full_cache_rebuild": False,
            "min_genomic_safety_score": 0.5,
        }
        defaults.update(overrides)
        return Namespace(**defaults)

    def score_payload(self, sample, genomic_safety_score):
        low_score = genomic_safety_score < 0.5
        return {
            "sample": sample,
            "genomic_safety_score": {"value": genomic_safety_score},
            "raw_fields": {
                "integrase": low_score,
                "lysogeny": low_score,
                "recombinase": False,
                "transposase": False,
                "amr": False,
                "virulence": False,
            },
        }

    def test_pipeline_audits_first_then_compares_when_no_fetchable_gaps(self):
        calls = []

        def fake_run_audit(score_file, **kwargs):
            calls.append(("audit", Path(score_file).name))
            sample = Path(score_file).stem.replace("_score", "")
            (outputs / f"{sample}_missing_evidence_requests.json").write_text(
                json.dumps({
                    "sample": sample,
                    "score_file": str(score_file),
                    "requests": [
                        {"claim_id": f"{sample}_AMR_VIRULENCE", "status": "satisfied"},
                        {"claim_id": f"{sample}_GENOMIC_LYSOGENY_MARKERS", "status": "satisfied"},
                        {"claim_id": f"{sample}_LIFECYCLE_BEHAVIOUR", "status": "satisfied"},
                    ],
                }),
                encoding="utf-8",
            )

        def fake_compare(outputs_dir, **kwargs):
            calls.append(("compare", str(outputs_dir)))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            (reports / "P22_score.json").write_text(json.dumps(self.score_payload("P22", 1.0)), encoding="utf-8")

            args = self.make_args(reports, outputs)

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("broad fetch should be skipped by default")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=AssertionError("targeted fetch should not run without requests")),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=fake_compare),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

            saved_summary = json.loads((outputs / "evidence_pipeline_run.json").read_text(encoding="utf-8"))
            evidence_need_plan = json.loads((outputs / "evidence_need_plan.json").read_text(encoding="utf-8"))

        self.assertEqual(calls, [
            ("audit", "P22_score.json"),
            ("audit", "T7_score.json"),
            ("audit", "P22_score.json"),
            ("audit", "T7_score.json"),
            ("compare", str(outputs)),
        ])
        self.assertTrue(summary["phases"]["broad_fetch"]["skipped"])
        self.assertTrue(summary["phases"]["targeted_fetch"]["skipped"])
        self.assertEqual(summary["phases"]["preflight_audit"]["completed_count"], 2)
        self.assertEqual(summary["phases"]["preflight_audit"]["audit_mode"], "plan_only")
        self.assertEqual(summary["phases"]["final_validation_audit"]["audit_mode"], "full")
        self.assertEqual(evidence_need_plan["targeted_fetch_required_count"], 0)
        self.assertEqual(saved_summary["phases"]["compare"]["skipped"], False)

    def test_lifecycle_literature_scope_excludes_marker_network_requests(self):
        self.assertTrue(
            run_evidence_pipeline.is_lifecycle_behavior_literature_request({
                "leaf_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                "semantic_domain": "lysogeny_lifestyle",
            })
        )
        self.assertFalse(
            run_evidence_pipeline.is_lifecycle_behavior_literature_request({
                "leaf_claim_id": "T7_GENOMIC_LYSOGENY_MARKERS",
                "semantic_domain": "lysogeny_lifestyle",
            })
        )
        self.assertFalse(
            run_evidence_pipeline.is_lifecycle_behavior_literature_request({
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "semantic_domain": "amr_virulence",
            })
        )

    def test_pipeline_skips_low_score_phages_before_audit_and_fetch_plan(self):
        calls = []

        def fake_run_audit(score_file, **kwargs):
            calls.append(("audit", Path(score_file).name))
            sample = Path(score_file).stem.replace("_score", "")
            request_payload = {
                "sample": sample,
                "score_file": str(score_file),
                "requests": [{
                    "claim_id": f"{sample}_RANKING_SEPARATOR",
                    "claim_type": "ranking_claim",
                    "direct_separator_target": True,
                    "priority": "high",
                    "status": "open",
                    "suggested_queries": [{
                        "europe_pmc_query": f"{sample} host evidence",
                        "pubmed_query": f"{sample} host evidence",
                    }],
                }],
            }
            (outputs / f"{sample}_missing_evidence_requests.json").write_text(
                json.dumps(request_payload),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            (reports / "T7_score.json").write_text(
                json.dumps(self.score_payload("T7", 1.0)),
                encoding="utf-8",
            )
            (reports / "P22_score.json").write_text(
                json.dumps(self.score_payload("P22", 0.45)),
                encoding="utf-8",
            )

            args = self.make_args(reports, outputs, skip_fetch=True)

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=AssertionError("targeted fetch should be skipped")),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

            saved_summary = json.loads((outputs / "evidence_pipeline_run.json").read_text(encoding="utf-8"))
            evidence_need_plan = json.loads((outputs / "evidence_need_plan.json").read_text(encoding="utf-8"))

        self.assertEqual(calls, [
            ("audit", "T7_score.json"),
            ("audit", "T7_score.json"),
            ("compare", str(outputs)),
        ])
        self.assertEqual(summary["customer_scope"]["included_samples"], ["T7"])
        self.assertEqual(summary["customer_scope"]["excluded"][0]["sample"], "P22")
        self.assertEqual(summary["customer_scope"]["excluded"][0]["reason"], "below_minimum_genomic_safety_score")
        p22_audit = next(
            item for item in summary["customer_scope"]["eligibility_audits"]
            if item["sample"] == "P22"
        )
        self.assertTrue(p22_audit["parseable"])
        self.assertTrue(p22_audit["hard_safety_fields_exist"])
        self.assertTrue(p22_audit["cheap_score_sanity_check_passed"])
        self.assertEqual(evidence_need_plan["targeted_score_files"], [str(reports / "T7_score.json")])
        self.assertNotIn(str(reports / "P22_score.json"), evidence_need_plan["targeted_score_files"])
        p22_timing = [
            row for row in saved_summary["phases"]["preflight_audit"].get("timing", [])
            if row.get("sample") == "P22"
        ]
        self.assertEqual(p22_timing, [])

    def test_pipeline_runs_targeted_fetch_and_reaudits_affected_sample(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T3_score.json"
            score_file.write_text(json.dumps(self.score_payload("T3", 1.0)), encoding="utf-8")

            args = self.make_args(reports, outputs)

            def fake_run_audit(score_file_arg, **kwargs):
                calls.append(("audit", Path(score_file_arg).name))
                if calls.count(("audit", Path(score_file_arg).name)) == 1:
                    request_payload = {
                        "sample": "T3",
                        "score_file": str(score_file),
                        "requests": [{
                            "claim_id": "T3_RANKING_SEPARATOR",
                            "claim_type": "ranking_claim",
                            "direct_separator_target": True,
                            "priority": "high",
                            "status": "open",
                            "needed_evidence_types": ["time_kill"],
                            "suggested_queries": [{
                                "label": "T3 killing assay",
                                "europe_pmc_query": "T3 bacteriophage time kill",
                                "pubmed_query": "T3 bacteriophage time kill",
                            }],
                        }],
                    }
                    (outputs / "T3_missing_evidence_requests.json").write_text(
                        json.dumps(request_payload),
                        encoding="utf-8",
                    )
                    return {"iterative_evidence_requests": request_payload}
                if kwargs.get("audit_mode") == "full":
                    backend = {
                        "phage_id": "T3",
                        "iterative_evidence_requests": {"sample": "T3", "requests": []},
                        "performance_counters": {
                            "llm_judge": {
                                "llm_judge_calls": 3,
                                "llm_judge_cache_hits": 0,
                                "llm_judge_cache_misses": 3,
                                "llm_judge_timeouts": 1,
                                "llm_judge_errors": 0,
                                "llm_judge_seconds": 12.5,
                            },
                            "audit_subtimers": {},
                        },
                    }
                    (outputs / "T3_evidence_audit_backend.json").write_text(
                        json.dumps(backend),
                        encoding="utf-8",
                    )
                    return backend

            def fake_fetch_for_score(**kwargs):
                calls.append(("targeted_fetch", Path(kwargs["query_plan"]).name, kwargs["targeted_only"]))
                return {"sample": "T3", "accepted_count": 1, "failed_count": 0}

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("broad fetch should be skipped by default")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=fake_fetch_for_score),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

            evidence_need_plan = json.loads((outputs / "evidence_need_plan.json").read_text(encoding="utf-8"))

        self.assertEqual(calls, [
            ("audit", "T3_score.json"),
            ("targeted_fetch", "T3_targeted_fetch_plan.json", True),
            ("audit", "T3_score.json"),
            ("compare", str(outputs)),
        ])
        self.assertFalse(summary["phases"]["targeted_fetch"]["skipped"])
        self.assertEqual(summary["phases"]["targeted_fetch"]["workers"], 1)
        self.assertEqual(summary["phases"]["post_fetch_audit"]["completed_count"], 1)
        self.assertEqual(summary["phases"]["final_validation_audit"]["reused_count"], 1)
        self.assertEqual(
            summary["phases"]["final_validation_audit"]["timing"][0]["skip_reason"],
            "reused_current_post_fetch_full_audit",
        )
        reuse_timing = summary["phases"]["final_validation_audit"]["timing"][0]
        self.assertEqual(reuse_timing["llm_judge_calls"], 0)
        self.assertEqual(reuse_timing["llm_judge_seconds"], 0.0)
        self.assertEqual(reuse_timing["reused_llm_judge_calls"], 3)
        self.assertEqual(reuse_timing["reused_llm_judge_seconds"], 12.5)
        self.assertEqual(evidence_need_plan["targeted_fetch_required_count"], 1)

    def test_targeted_fetch_context_only_records_do_not_force_post_fetch_audit(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T3_score.json"
            score_file.write_text(json.dumps(self.score_payload("T3", 1.0)), encoding="utf-8")

            args = self.make_args(reports, outputs)

            def fake_run_audit(score_file_arg, **kwargs):
                calls.append(("audit", Path(score_file_arg).name, kwargs.get("audit_mode")))
                sample = Path(score_file_arg).stem.replace("_score", "")
                if kwargs.get("audit_mode") == "plan_only":
                    request_payload = {
                        "sample": sample,
                        "score_file": str(score_file),
                        "requests": [{
                            "claim_id": "T3_RANKING_SEPARATOR",
                            "claim_type": "ranking_claim",
                            "direct_separator_target": True,
                            "priority": "high",
                            "status": "open",
                            "evidence_request_id": "req-therapy",
                            "needed_evidence_types": ["time_kill"],
                            "suggested_queries": [{
                                "label": "T3 killing assay",
                                "europe_pmc_query": "T3 bacteriophage time kill",
                                "pubmed_query": "T3 bacteriophage time kill",
                            }],
                        }],
                    }
                    (outputs / "T3_missing_evidence_requests.json").write_text(
                        json.dumps(request_payload),
                        encoding="utf-8",
                    )
                    return {"iterative_evidence_requests": request_payload}
                backend = {
                    "phage_id": "T3",
                    "iterative_evidence_requests": {"sample": "T3", "requests": []},
                    "performance_counters": {
                        "llm_judge": {},
                        "audit_subtimers": {},
                    },
                }
                (outputs / "T3_evidence_audit_backend.json").write_text(
                    json.dumps(backend),
                    encoding="utf-8",
                )
                return backend

            def fake_fetch_for_score(**kwargs):
                calls.append(("targeted_fetch", Path(kwargs["query_plan"]).name, kwargs["targeted_only"]))
                archive_dir = base / "papers_auto" / "batch_runs" / "T3"
                archive_dir.mkdir(parents=True)
                metadata = {
                    "records": [{
                        "title": "Generic T3 biology context",
                        "database": "PubMed",
                        "query": "T3 bacteriophage time kill",
                        "triggered_by_claim_id": "T3_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": "req-therapy",
                        "abstract_sufficiency": "insufficient_needs_pdf",
                        "full_text_downloaded": False,
                    }],
                    "fetch_log": [{
                        "database": "PubMed",
                        "query": "T3 bacteriophage time kill",
                        "result_count": 1,
                        "triggered_by_claim_id": "T3_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": "req-therapy",
                    }],
                }
                (archive_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                return {
                    "sample": "T3",
                    "accepted_count": 1,
                    "failed_count": 0,
                    "archive_dir": str(archive_dir),
                }

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("broad fetch should be skipped by default")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=fake_fetch_for_score),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

            fetch_manifest = json.loads((outputs / "fetch_attempt_manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(calls, [
            ("audit", "T3_score.json", "plan_only"),
            ("targeted_fetch", "T3_targeted_fetch_plan.json", True),
            ("audit", "T3_score.json", "full"),
            ("compare", str(outputs)),
        ])
        self.assertTrue(summary["phases"]["post_fetch_audit"]["skipped"])
        self.assertEqual(summary["phases"]["post_fetch_audit"]["reason"], "No targeted fetch accepted claim-affecting records.")
        self.assertEqual(summary["phases"]["targeted_fetch"]["reaudit_score_files"], [])
        therapy_attempts = [
            attempt for attempt in fetch_manifest["attempts"]
            if attempt.get("evidence_request_id") == "req-therapy"
        ]
        self.assertTrue(therapy_attempts)
        self.assertEqual(therapy_attempts[0]["status"], "no_useful_records")

    def test_plan_only_requests_distinguish_fetchable_and_non_fetchable_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            request_payload = {
                "sample": "T7",
                "requests": [
                    {
                        "claim_id": "T7_RANKING_SEPARATOR",
                        "claim_type": "ranking_claim",
                        "direct_separator_target": True,
                        "priority": "high",
                        "status": "open",
                        "suggested_queries": ["T7 phage time kill"],
                    },
                    {
                        "claim_id": "T7_AMR_DB",
                        "claim_type": "amr_virulence",
                        "priority": "high",
                        "status": "open",
                        "reason": "AMR database names and database versions are missing.",
                        "needed_evidence_types": ["AMR database names", "database versions", "search thresholds"],
                        "suggested_queries": ["T7 AMR database version"],
                    },
                    {
                        "claim_id": "T7_HYPOTHETICAL",
                        "claim_type": "annotation_completeness",
                        "priority": "high",
                        "status": "open",
                        "reason": "manual review of hypothetical proteins is required.",
                        "needed_evidence_types": ["manual review of hypothetical proteins"],
                        "suggested_queries": ["T7 hypothetical protein"],
                    },
                ],
            }
            (outputs / "T7_missing_evidence_requests.json").write_text(json.dumps(request_payload), encoding="utf-8")

            args = self.make_args(reports, outputs)
            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score_file])
            artifact_plan_exists = (outputs / "audit_integrity_artifacts" / "evidence_need_plan.json").exists()

        sample_plan = plan["samples"][0]
        self.assertEqual(plan["targeted_fetch_required_count"], 1)
        self.assertEqual(sample_plan["request_type_counts"]["fetchable_literature_gap"], 4)
        self.assertEqual(sample_plan["request_type_counts"]["pipeline_provenance_gap"], 1)
        self.assertEqual(sample_plan["request_type_counts"]["automated_adjudication_gap"], 1)
        self.assertEqual(sample_plan["high_priority_fetchable_request_count"], 2)
        self.assertEqual(len(sample_plan["non_fetchable_requests"]), 2)
        fetchable = sample_plan["requests"][0]
        self.assertTrue(fetchable["ranking_critical"])
        self.assertTrue(fetchable["targetable_by_literature"])
        self.assertEqual(fetchable["required_evidence_route"], "external_literature_route")
        self.assertEqual(fetchable["max_queries"], 2)
        self.assertEqual(fetchable["max_records"], 5)
        provenance_gap = next(row for row in sample_plan["non_fetchable_requests"] if row["claim_id"] == "T7_AMR_DB")
        self.assertTrue(provenance_gap["targetable_by_structured_provenance"])
        self.assertEqual(provenance_gap["stop_reason"], "authoritative_database_lookup_required")
        self.assertTrue(artifact_plan_exists)

    def test_caution_like_fetched_records_force_post_fetch_audit(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T3_score.json"
            score_file.write_text(json.dumps(self.score_payload("T3", 1.0)), encoding="utf-8")
            args = self.make_args(reports, outputs)

            def fake_run_audit(score_file_arg, **kwargs):
                calls.append(("audit", Path(score_file_arg).name, kwargs.get("audit_mode")))
                if kwargs.get("audit_mode") == "plan_only":
                    payload = {
                        "sample": "T3",
                        "requests": [{
                            "claim_id": "T3_RANKING_SEPARATOR",
                            "claim_type": "ranking_claim",
                            "direct_separator_target": True,
                            "priority": "high",
                            "status": "open",
                            "evidence_request_id": "req-caution",
                            "suggested_queries": ["T3 therapy"],
                        }],
                    }
                    (outputs / "T3_missing_evidence_requests.json").write_text(json.dumps(payload), encoding="utf-8")
                    return {"iterative_evidence_requests": payload}
                backend = {
                    "phage_id": "T3",
                    "claim_audits": [],
                    "classification": {},
                    "evidence_validation": {"validation_profile": {}, "evidence_references": []},
                    "human_readable": {"text_description": "T3"},
                    "iterative_evidence_requests": {"sample": "T3", "requests": []},
                    "performance_counters": {"llm_judge": {}, "audit_subtimers": {}},
                }
                (outputs / "T3_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
                return backend

            def fake_fetch_for_score(**kwargs):
                calls.append(("targeted_fetch", Path(kwargs["query_plan"]).name, kwargs["targeted_only"]))
                archive_dir = base / "papers_auto" / "batch_runs" / "T3"
                archive_dir.mkdir(parents=True)
                metadata = {
                    "records": [{
                        "title": "Temperate phage integrase and transduction caution",
                        "database": "PubMed",
                        "query": "T3 therapy",
                        "triggered_by_claim_id": "T3_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": "req-caution",
                        "abstract_sufficiency": "insufficient_needs_pdf",
                        "full_text_downloaded": False,
                    }],
                    "fetch_log": [{
                        "database": "PubMed",
                        "query": "T3 therapy",
                        "result_count": 1,
                        "triggered_by_claim_id": "T3_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": "req-caution",
                    }],
                }
                (archive_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                return {"sample": "T3", "accepted_count": 1, "failed_count": 0, "archive_dir": str(archive_dir)}

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=fake_fetch_for_score),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertFalse(summary["phases"]["post_fetch_audit"]["skipped"])
        self.assertEqual(summary["phases"]["targeted_fetch"]["reaudit_score_files"], [str(score_file)])
        self.assertEqual(summary["phases"]["targeted_fetch"]["completed"][0]["fetch_impact"]["contradiction_or_caution_candidate_count"], 1)

    def test_successful_fetch_attempts_are_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            query = "T7 phage time kill"
            request_payload = {
                "sample": "T7",
                "requests": [{
                    "claim_id": "T7_RANKING_SEPARATOR",
                    "claim_type": "ranking_claim",
                    "direct_separator_target": True,
                    "priority": "high",
                    "status": "open",
                    "evidence_request_id": "req-done",
                    "suggested_queries": [query],
                }, {
                    "claim_id": "T7_AMR_VIRULENCE",
                    "status": "satisfied",
                }, {
                    "claim_id": "T7_GENOMIC_LYSOGENY_MARKERS",
                    "status": "satisfied",
                }, {
                    "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                    "status": "satisfied",
                }],
            }
            (outputs / "T7_missing_evidence_requests.json").write_text(json.dumps(request_payload), encoding="utf-8")
            manifest = {
                "attempts": [
                    {
                        "sample": "T7",
                        "claim_id": "T7_RANKING_SEPARATOR",
                        "evidence_request_id": "req-done",
                        "query_hash": run_evidence_pipeline.query_hash(query),
                        "source": "PubMed",
                        "timestamp": run_evidence_pipeline.utc_now(),
                        "status": "resolved",
                        "retry_after_days": 14,
                    },
                    {
                        "sample": "T7",
                        "claim_id": "T7_RANKING_SEPARATOR",
                        "evidence_request_id": "req-done",
                        "query_hash": run_evidence_pipeline.query_hash(query),
                        "source": "Europe PMC",
                        "timestamp": run_evidence_pipeline.utc_now(),
                        "status": "resolved",
                        "retry_after_days": 14,
                    },
                ]
            }
            (outputs / "fetch_attempt_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            plan = run_evidence_pipeline.build_evidence_need_plan(self.make_args(reports, outputs), [score_file])

        self.assertEqual(plan["targeted_fetch_required_count"], 0)
        # Ranking separators are outside a genomic-safety-only plan, so their
        # historical fetches are neither scheduled nor counted as cache skips.
        self.assertEqual(plan["skipped_recent_fetch_attempts"], [])

    def test_renderer_regenerates_markdown_without_rerunning_full_audit(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            archive = base / "papers_auto" / "archive" / "T7"
            reports.mkdir()
            outputs.mkdir()
            archive.mkdir(parents=True)
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            (archive / "metadata.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps({
                "phage_id": "T7",
                "claim_audits": [],
                "classification": {},
                "evidence_validation": {"validation_profile": {}, "evidence_references": []},
                "human_readable": {"text_description": "T7"},
                "performance_counters": {"llm_judge": {}, "audit_subtimers": {}},
                "iterative_evidence_requests": {"sample": "T7", "requests": []},
            }), encoding="utf-8")
            args = self.make_args(reports, outputs, skip_fetch=True, skip_compare=True)
            manifest = run_evidence_pipeline.build_run_manifest(args, score_file, "T7", False, "test-judge")
            run_evidence_pipeline.write_run_manifest(outputs, "T7", manifest)

            def fake_run_audit(score_file_arg, **kwargs):
                if kwargs.get("audit_mode") == "full":
                    raise AssertionError("full audit should not rerun for renderer-only refresh")
                return {"iterative_evidence_requests": {"requests": []}}

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.evidence_audit, "write_markdown_report", side_effect=lambda path, backend: calls.append(("render", Path(path).name))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertIn(("render", "T7_evidence_audit.md"), calls)
        self.assertTrue(summary["phases"]["final_validation_audit"]["completed"][0]["skipped_unchanged_sample"])

    def test_stale_backend_not_reused_when_relevant_config_changes(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            archive = base / "papers_auto" / "archive" / "T7"
            reports.mkdir()
            outputs.mkdir()
            archive.mkdir(parents=True)
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            (archive / "metadata.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps({"phage_id": "T7"}), encoding="utf-8")
            old_args = self.make_args(reports, outputs, skip_fetch=True, min_genomic_safety_score=0.5)
            manifest = run_evidence_pipeline.build_run_manifest(old_args, score_file, "T7", False, "test-judge")
            run_evidence_pipeline.write_run_manifest(outputs, "T7", manifest)
            new_args = self.make_args(reports, outputs, skip_fetch=True, skip_compare=True, min_genomic_safety_score=0.75)

            def fake_run_audit(score_file_arg, **kwargs):
                calls.append(kwargs.get("audit_mode"))
                return {
                    "iterative_evidence_requests": {"requests": []},
                    "performance_counters": {"llm_judge": {}, "audit_subtimers": {}},
                }

            with patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit):
                run_evidence_pipeline.run_pipeline(new_args)

        self.assertEqual(calls, ["plan_only", "full"])

    def test_skip_fetch_uses_existing_archives_but_still_audits_and_compares(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T3_score.json").write_text(json.dumps(self.score_payload("T3", 1.0)), encoding="utf-8")

            args = self.make_args(reports, outputs, skip_fetch=True)

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("fetch should be skipped")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=AssertionError("targeted fetch should be skipped")),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=lambda score_file, **kwargs: calls.append(("audit", Path(score_file).name))),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertTrue(summary["phases"]["broad_fetch"]["skipped"])
        self.assertTrue(summary["phases"]["targeted_fetch"]["skipped"])
        self.assertEqual(calls, [
            ("audit", "T3_score.json"),
            ("audit", "T3_score.json"),
            ("compare", str(outputs)),
        ])

    def test_unchanged_manifest_skips_audit_but_still_compares(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            papers_archive = base / "papers_auto" / "archive" / "T7"
            reports.mkdir()
            outputs.mkdir()
            papers_archive.mkdir(parents=True)
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            (papers_archive / "metadata.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps({"phage_id": "T7"}), encoding="utf-8")

            args = self.make_args(reports, outputs, skip_fetch=True)
            manifest = run_evidence_pipeline.build_run_manifest(
                args,
                score_file,
                "T7",
                use_llm_judge=False,
                llm_judge_model="test-judge",
            )
            run_evidence_pipeline.write_run_manifest(outputs, "T7", manifest)

            def fake_run_audit(score_file_arg, **kwargs):
                if kwargs.get("audit_mode") != "plan_only":
                    raise AssertionError("full audit should be skipped")

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir, **kwargs: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertEqual(calls, [("compare", str(outputs))])
        self.assertFalse(summary["phases"]["preflight_audit"]["completed"][0]["skipped_unchanged_sample"])
        self.assertTrue(summary["phases"]["final_validation_audit"]["completed"][0]["skipped_unchanged_sample"])
        self.assertFalse(summary["phases"]["compare"]["skipped"])

    def test_force_audit_ignores_unchanged_manifest(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            papers_archive = base / "papers_auto" / "archive" / "T7"
            reports.mkdir()
            outputs.mkdir()
            papers_archive.mkdir(parents=True)
            score_file = reports / "T7_score.json"
            score_file.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            (papers_archive / "metadata.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps({"phage_id": "T7"}), encoding="utf-8")

            args = self.make_args(reports, outputs, skip_fetch=True, skip_compare=True, force_audit=True)
            manifest = run_evidence_pipeline.build_run_manifest(
                args,
                score_file,
                "T7",
                use_llm_judge=False,
                llm_judge_model="test-judge",
            )
            run_evidence_pipeline.write_run_manifest(outputs, "T7", manifest)

            with patch.object(
                run_evidence_pipeline.evidence_audit,
                "run_audit",
                side_effect=lambda score_file, **kwargs: calls.append(("audit", Path(score_file).name)),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertEqual(calls, [("audit", "T7_score.json"), ("audit", "T7_score.json")])
        self.assertFalse(summary["phases"]["final_validation_audit"]["completed"][0]["skipped_unchanged_sample"])

    def test_qwen8_shortcut_enables_llm_judge_with_qwen3_8b_model(self):
        audit_kwargs = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")

            args = self.make_args(
                reports,
                outputs,
                skip_fetch=True,
                skip_compare=True,
                use_qwen8_judge=True,
                llm_judge_max_candidates=2,
            )

            with patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=lambda score_file, **kwargs: audit_kwargs.append(kwargs)):
                run_evidence_pipeline.run_pipeline(args)

        self.assertEqual(len(audit_kwargs), 2)
        self.assertTrue(audit_kwargs[-1]["use_llm_judge"])
        self.assertEqual(audit_kwargs[-1]["llm_judge_model"], "qwen3:8b")
        self.assertEqual(audit_kwargs[-1]["llm_timeout"], 11.0)
        self.assertEqual(run_evidence_pipeline.evidence_audit.LLM_JUDGE_MAX_CANDIDATES, 2)

    def test_llm_rejudge_forwards_finalist_gate_to_audit(self):
        audit_kwargs = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")

            args = self.make_args(
                reports,
                outputs,
                skip_fetch=True,
                skip_compare=True,
                llm_rejudge_ranking_finalists=True,
            )

            with patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=lambda score_file, **kwargs: audit_kwargs.append(kwargs)):
                run_evidence_pipeline.run_pipeline(args)

        self.assertTrue(audit_kwargs)
        self.assertTrue(audit_kwargs[-1]["use_llm_judge"])
        self.assertTrue(audit_kwargs[-1]["judge_finalists_only"])
        self.assertFalse(audit_kwargs[-1]["allow_non_finalist_llm_debug_judging"])

    def test_validate_mode_is_cached_report_only(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            mode="validate",
            fetch_first=True,
            iterative=True,
            use_rag=True,
            use_llm_judge=True,
            use_qwen8_judge=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertTrue(args.skip_fetch)
        self.assertTrue(args.skip_audit)
        self.assertFalse(args.fetch_first)
        self.assertFalse(args.iterative)
        self.assertFalse(args.use_rag)
        self.assertFalse(args.use_llm_judge)
        self.assertFalse(args.use_qwen8_judge)

    def test_literature_90_zero_record_batch_uses_a_bounded_refined_retry_sequence(self):
        fetch_plans = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            args = self.make_args(
                reports,
                outputs,
                precision_profile="literature-90",
                skip_compare=True,
            )

            request_payload = {
                "sample": "T7",
                "score_file": str(score),
                "requests": [{
                        "claim_id": "T7_RANKING_SEPARATOR",
                        "claim_type": "ranking_claim",
                    "priority": "high",
                    "status": "open",
                    "needed_evidence_types": ["host_range", "EOP"],
                    "suggested_queries": [{
                        "label": "exact host range",
                        "europe_pmc_query": '"bacteriophage T7" host range',
                        "pubmed_query": '"bacteriophage T7" host range',
                    }],
                }],
            }

            def fake_audit(score_file_arg, **kwargs):
                if kwargs.get("audit_mode") == "plan_only":
                    (outputs / "T7_missing_evidence_requests.json").write_text(
                        json.dumps(request_payload),
                        encoding="utf-8",
                    )
                    return {"iterative_evidence_requests": request_payload}
                backend = {
                    "phage_id": "T7",
                    "iterative_evidence_requests": request_payload,
                    "performance_counters": {"llm_judge": {}, "audit_subtimers": {}},
                }
                (outputs / "T7_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
                return backend

            def fake_fetch_for_score(**kwargs):
                plan = json.loads(Path(kwargs["query_plan"]).read_text(encoding="utf-8"))
                fetch_plans.append(plan)
                iteration = int(plan.get("iteration") or 1)
                archive = base / f"fetch_iteration_{iteration}"
                archive.mkdir()
                query = plan["requests"][0]["suggested_queries"][0]
                query_text = query.get("europe_pmc_query") if isinstance(query, dict) else query
                metadata = {
                    "sample": "T7",
                    "query_pairs": [{
                        "europe_pmc_query": query_text,
                        "pubmed_query": query_text,
                        "query_plan_reason": plan["requests"][0].get("reason"),
                        "refinement_reason": query.get("refinement_reason") if isinstance(query, dict) else None,
                    }],
                    "records": [],
                    "rejected_records_preview": [],
                    "fetch_log": [{
                        "database": "Europe PMC",
                        "query": query_text,
                        "status": "searched",
                        "result_count": 0,
                        "triggered_by_claim_id": "T7_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": plan["requests"][0].get("evidence_request_id"),
                        "query_iteration": iteration,
                    }, {
                        "database": "PubMed",
                        "query": query_text,
                        "status": "searched",
                        "result_count": 0,
                        "triggered_by_claim_id": "T7_RANKING_SEPARATOR",
                        "triggered_by_claim_type": "ranking_claim",
                        "evidence_request_id": plan["requests"][0].get("evidence_request_id"),
                        "query_iteration": iteration,
                    }],
                }
                (archive / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                return {
                    "sample": "T7",
                    "archive_dir": str(archive),
                    "accepted_count": 0,
                    "failed_count": 0,
                }

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_audit),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=fake_fetch_for_score),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertEqual(len(fetch_plans), 8)
        self.assertEqual(fetch_plans[0]["iteration"], 1)
        self.assertEqual(fetch_plans[1]["iteration"], 2)
        self.assertEqual(fetch_plans[-1]["iteration"], 8)
        query_texts = [
            plan["requests"][0]["suggested_queries"][0]["europe_pmc_query"]
            for plan in fetch_plans
        ]
        self.assertEqual(len(set(query_texts)), len(query_texts))
        self.assertIn(
            "score_claim_switch_to_exact_phage_annotation_and_lifecycle_strategy",
            fetch_plans[1]["requests"][0]["reason"],
        )
        iterative = summary["phases"]["iterative"]
        self.assertTrue(iterative["enabled"])
        self.assertEqual(iterative["iterations_run"], 8)
        self.assertTrue(iterative["adaptive_extension_granted"])
        self.assertTrue(any("zero_records_mandatory_refined_retry" in reason for reason in iterative["adaptive_extension_reasons"]))
        self.assertEqual(iterative["stop_reason"], "zero_records_after_retry")
        self.assertTrue(any(row["refined_next_query"] for row in iterative["claim_traces"] if row["iteration_number"] == 1))

    def test_score_leaf_strategy_ladder_changes_query_and_action_by_iteration(self):
        request = {
            "claim_id": "T7_TRANSDUCTION_SAFETY",
            "leaf_claim_id": "T7_TRANSDUCTION_SAFETY",
            "claim_type": "transduction_safety",
            "score_critical": True,
            "suggested_queries": ['"bacteriophage T7" transduction safety'],
        }
        outcome = {
            "records_found": 0,
            "records_after_identity_filter": 0,
            "records_after_directness_filter": 0,
            "evidence_link_count": 0,
            "more_fetching_can_help": True,
        }

        observed = []
        for iteration in range(2, 9):
            queries, reason = run_evidence_pipeline.refined_queries_for_request(
                request, "T7", {"genome_accession": "NC_001604.1"}, outcome,
                iteration=iteration, max_queries=2,
            )
            observed.append((reason, queries[0]["europe_pmc_query"], queries[0]["action_type"]))

        self.assertEqual(observed[0][0], "score_claim_switch_to_exact_phage_annotation_and_lifecycle_strategy")
        self.assertIn("score_claim_switch_to_citation_chain_strategy", {reason for reason, _, _ in observed})
        self.assertIn("score_claim_final_cross_source_literature_strategy", {reason for reason, _, _ in observed})
        self.assertEqual(len({query for _, query, _ in observed}), len(observed))
        self.assertEqual(
            run_evidence_pipeline.adaptive_extension_reasons({"T7_TRANSDUCTION_SAFETY": outcome}),
            ["T7_TRANSDUCTION_SAFETY:zero_records_mandatory_refined_retry"],
        )

    def test_query_refinement_uses_filter_failure_class(self):
        request = {
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "suggested_queries": ['"bacteriophage T7" host range'],
        }
        score = {"genome_accession": "NC_001604"}
        cases = [
            ({"records_found": 1, "rejection_reason_counts": {"wrong_domain": 1}}, "wrong_domain_tighten_domain_terms", "direct assay"),
            ({"records_found": 1, "rejection_reason_counts": {"identity_not_exact": 1}}, "identity_not_exact_add_accession_alias_exact_phrase", "NC_001604"),
            ({"records_found": 1, "rejection_reason_counts": {"tool_component_only": 1}}, "tool_component_only_exclude_component_terms", "NOT display"),
            ({"records_found": 1, "rejection_reason_counts": {"context_only": 1}}, "context_only_add_direct_assay_terms", "direct efficacy assay"),
            ({"records_found": 0, "rejection_reason_counts": {}}, "zero_records_broaden_exact_name_once", "T7 host range"),
        ]

        for outcome, expected_reason, expected_query_text in cases:
            with self.subTest(reason=expected_reason):
                queries, reason = run_evidence_pipeline.refined_queries_for_request(
                    request,
                    "T7",
                    score,
                    outcome,
                    iteration=2,
                    max_queries=2,
                )
                rendered = " ".join(query["europe_pmc_query"] for query in queries)
                self.assertEqual(reason, expected_reason)
                self.assertIn(expected_query_text, rendered)

    def test_adaptive_retry_recovers_missing_score_claim_from_stale_request_state(self):
        request = run_evidence_pipeline.adaptive_retry_request_for_outcome(
            "T3",
            "T3_NO_HARD_SAFETY_MARKERS",
            {"records_found": 0, "records_after_identity_filter": 0, "records_after_directness_filter": 0},
            iteration=2,
        )

        self.assertIsNotNone(request)
        self.assertEqual(request["claim_type"], "lifestyle_safety")
        self.assertEqual(request["budget_source"], "adaptive_extension")
        self.assertIn("zero_records_mandatory_refined_retry", request["extension_reason"])
        self.assertTrue(request["suggested_queries"])

    def test_global_budget_trim_registers_claim_bound_skipped_slots(self):
        requests = [{
            "claim_id": "T7_THERAPEUTIC_READINESS",
            "leaf_claim_id": "T7_THERAPEUTIC_READINESS",
            "query_iteration": 3,
            "budget_source": "adaptive_extension",
            "extension_reason": "zero_records_mandatory_refined_retry",
            "suggested_queries": [
                {"europe_pmc_query": '"T7" biofilm assay'},
                {"europe_pmc_query": '"T7" in vivo efficacy'},
            ],
        }]

        kept, event = run_evidence_pipeline.trim_requests_to_query_pair_budget(requests, 1)

        self.assertEqual(len(kept[0]["suggested_queries"]), 1)
        self.assertEqual(event["query_pairs_dropped_by_total_cap"], 1)
        skipped = event["dropped_query_slots"][0]
        self.assertEqual(skipped["claim_id"], "T7_THERAPEUTIC_READINESS")
        self.assertTrue(skipped["slot_id"])
        self.assertEqual(skipped["state"], "skipped")
        self.assertEqual(skipped["stop_reason"], "hard_global_budget_exhausted")

    def test_replanner_supplied_slot_id_survives_canonical_query_materialization(self):
        request = {
            "claim_id": "T7_RANKING_SEPARATOR",
            "required_evidence_route": "external_literature_route",
            "query_iteration": 3,
            "budget_source": "adaptive_extension",
            "extension_reason": "zero_records_mandatory_refined_retry",
            "suggested_queries": [{
                "europe_pmc_query": '"T7" receptor susceptibility panel',
                "slot_id": "replanner-slot-t7-host-1",
            }],
        }

        pairs = run_evidence_pipeline.planned_query_pairs_for_requests([request], max_queries_per_claim=2)

        self.assertEqual(pairs[0]["slot_id"], "replanner-slot-t7-host-1")
        self.assertEqual(pairs[0]["budget_source"], "adaptive_extension")
        self.assertEqual(pairs[0]["route"], "external_literature_route")
        self.assertEqual(pairs[0]["normalized_query"], '"t7" receptor susceptibility panel')

    def test_query_refinement_stops_when_failure_is_a_routing_bug(self):
        request = {
            "claim_id": "T3_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "suggested_queries": ['"bacteriophage T3" host range'],
        }

        queries, reason = run_evidence_pipeline.refined_queries_for_request(
            request,
            "T3",
            {},
            {"records_found": 1, "rejection_reason_counts": {"routing_invariant_failure": 1}},
            iteration=2,
            max_queries=2,
        )

        self.assertEqual(queries, [])
        self.assertEqual(reason, "routing_invariant_failure_fix_router_before_refetch")

    def test_poor_recall_llm_replanner_is_bounded_material_and_confidence_neutral(self):
        request = {
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "suggested_queries": [{"europe_pmc_query": '"T7" host range', "pubmed_query": '"T7" host range'}],
        }
        outcome = {
            "records_found": 4,
            "records_after_identity_filter": 0,
            "rejection_reason_counts": {"identity_not_exact": 4},
        }
        args = Namespace(
            outputs_dir="/tmp",
            llm_query_replanner_enabled=True,
            max_llm_query_replans_per_claim=1,
            max_llm_query_replans_total=1,
        )
        llm_result = {
            "refined_query_variants": ['"bacteriophage T7" E. coli host range EOP assay'],
            "reason": "expand canonical alias and add host/assay terms",
            "model": "qwen3:8b",
            "cache_hit": True,
            "live_call_attempted": False,
            "status": "ok",
        }

        with patch.object(run_evidence_pipeline, "call_llm_query_replanner", return_value=llm_result) as replanner:
            queries, _ = run_evidence_pipeline.refined_queries_for_request(
                request,
                "T7",
                {},
                outcome,
                iteration=2,
                max_queries=2,
                args=args,
            )

        self.assertEqual(replanner.call_count, 1)
        self.assertNotEqual(
            run_evidence_pipeline.normalize_query_text(queries[0]["europe_pmc_query"]),
            run_evidence_pipeline.normalize_query_text('"T7" host range'),
        )
        self.assertEqual(queries[0]["refinement_trigger"], "zero_identity_survivors")
        self.assertTrue(queries[0]["query_diff_reason"])
        self.assertTrue(queries[0]["terms_added"])
        self.assertEqual(queries[0]["llm_query_replanner"]["confidence_effect"], 0.0)
        self.assertEqual(queries[0]["llm_query_replanner"]["refined_query_variants"], [queries[0]["europe_pmc_query"]])

    def test_cached_report_only_alias_sets_validate_mode(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            cached_report_only=True,
            fetch_first=True,
            use_llm_judge=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.mode, "validate")
        self.assertTrue(args.skip_fetch)
        self.assertTrue(args.skip_audit)
        self.assertFalse(args.fetch_first)
        self.assertFalse(args.use_llm_judge)

    def test_fetch_missing_ranking_critical_alias_is_ranking_first(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            fetch_missing_ranking_critical=True,
            fetch_first=True,
            skip_fetch=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.mode, "research")
        self.assertFalse(args.skip_fetch)
        self.assertFalse(args.fetch_first)
        self.assertTrue(args.fetch_ranking_critical_only)
        self.assertTrue(args.skip_non_ranking_critical_claims)

    def test_full_clean_rebuild_forces_refresh_knobs_and_qwen8_judge(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            full_clean_rebuild=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.mode, "deep-research")
        self.assertTrue(args.force_audit)
        self.assertTrue(args.force_fetch)
        self.assertTrue(args.rebuild_cache)
        self.assertTrue(args.force_full_cache_rebuild)
        self.assertTrue(args.refresh_literature_cache)
        self.assertTrue(args.refresh_llm_judge_cache)
        self.assertTrue(args.use_qwen8_judge)
        self.assertEqual(
            run_evidence_pipeline.execution_policy_for(args).embedding_cache_reuse_policy,
            "reuse_valid_keyed_vectors",
        )

    def test_full_clean_accepts_literature_90_fetch_normalization(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            full_clean_rebuild=True,
            precision_profile="literature-90",
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.mode, "deep-research")
        self.assertTrue(args.fetch_missing_ranking_critical)
        self.assertTrue(args.full_clean_rebuild)
        self.assertTrue(args.force_fetch)

    def test_llm_rejudge_ranking_finalists_enables_finalist_only_judge(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            llm_rejudge_ranking_finalists=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertTrue(args.use_llm_judge)
        self.assertTrue(args.judge_finalists_only)
        self.assertTrue(args.fetch_ranking_critical_only)
        self.assertTrue(args.skip_non_ranking_critical_claims)

    def test_execution_context_records_llm_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            args = self.make_args(
                Path("/tmp/reports"),
                outputs,
                use_llm_judge=True,
                max_llm_judgments_per_pair=2,
                llm_rejudge_ranking_finalists=True,
            )
            run_evidence_pipeline.apply_pipeline_mode(args)

            path = run_evidence_pipeline.write_pipeline_execution_context(args, outputs)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(payload["llm_budget_enabled"])
        self.assertEqual(payload["llm_budget_max_calls"], 2)
        self.assertTrue(payload["llm_rejudge_ranking_finalists"])
        self.assertTrue(payload["cached_evidence_deterministically_revalidated"])

    def test_literature_target_aliases_tighten_budgets_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            args = self.make_args(
                Path("/tmp/reports"),
                outputs,
                literature_target_confidence=0.9,
                max_queries_per_claim=5,
                max_literature_escalation_queries_per_claim=1,
                max_records_per_claim=6,
                max_literature_escalation_records_per_claim=2,
                max_llm_calls_per_claim=4,
                max_llm_finalists_per_claim=1,
                max_fulltext_per_claim=1,
            )
            run_evidence_pipeline.apply_pipeline_mode(args)

            path = run_evidence_pipeline.write_pipeline_execution_context(args, outputs)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(args.customer_grade_target_confidence, 0.9)
        self.assertEqual(args.max_backend_queries_per_claim, 1)
        self.assertEqual(args.max_queries_per_claim, 1)
        self.assertEqual(args.max_records_per_claim, 2)
        self.assertEqual(args.max_llm_calls_per_claim, 1)
        self.assertEqual(payload["literature_target_confidence"], 0.9)
        self.assertEqual(payload["max_literature_escalation_queries_per_claim"], 1)
        self.assertEqual(payload["max_literature_escalation_records_per_claim"], 2)
        self.assertEqual(payload["max_fulltext_per_claim"], 1)
        self.assertEqual(payload["max_llm_finalists_per_claim"], 1)

    def test_cached_report_conflicts_with_fresh_modes(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            cached_report_only=True,
            fetch_missing_ranking_critical=True,
        )

        with self.assertRaises(ValueError):
            run_evidence_pipeline.apply_pipeline_mode(args)

    def test_deep_research_mode_keeps_score_leaf_budget_without_forcing_llm(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            mode="deep-research",
            max_results=8,
            max_queries_per_claim=5,
            use_llm_judge=False,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.max_results, 20)
        self.assertEqual(args.max_queries_per_claim, 10)
        self.assertFalse(args.use_llm_judge)
        self.assertTrue(args.ranking_first)
        self.assertTrue(args.fetch_ranking_critical_only)
        self.assertTrue(args.skip_non_ranking_critical_claims)

    def test_evidence_improve_mode_preserves_explicit_research_allocations(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            mode="evidence-improve",
            fetch_first=True,
            iterative=True,
            max_queries_per_claim=8,
            max_sources_per_claim=12,
            max_llm_calls_per_claim=4,
            max_seconds_per_claim=90,
            max_total_improvement_seconds=600,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertFalse(args.fetch_first)
        self.assertFalse(args.iterative)
        self.assertEqual(args.max_queries_per_claim, 8)
        self.assertEqual(args.max_sources_per_claim, 12)
        self.assertEqual(args.max_llm_calls_per_claim, 4)
        self.assertEqual(args.max_seconds_per_claim, 90)
        self.assertEqual(args.max_total_improvement_seconds, 600)

    def test_force_research_alias_forces_fetch_attempt_cache_refresh(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            force_research=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertTrue(args.force_fetch)

    def test_ranking_reliability_pair_budgets_do_not_clamp_score_leaves(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            fetch_first=True,
            max_queries_per_claim=8,
            max_queries_per_pair=3,
            max_sources_per_claim=12,
            max_records_per_pair=4,
            max_llm_calls_per_claim=5,
            max_llm_judgments_per_pair=2,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertTrue(args.ranking_first)
        self.assertTrue(args.fetch_ranking_critical_only)
        self.assertTrue(args.skip_non_ranking_critical_claims)
        self.assertFalse(args.fetch_first)
        self.assertEqual(args.max_queries_per_claim, 8)
        self.assertEqual(args.max_sources_per_claim, 12)
        self.assertEqual(args.max_llm_calls_per_claim, 5)

    def test_preferred_budget_aliases_feed_internal_budget_names(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            max_records_per_claim=6,
            max_records_per_pair=4,
            max_llm_judgments_per_claim=3,
            max_llm_judgments_per_pair=2,
            max_seconds_per_claim=50,
            max_seconds_per_pair=12,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.max_sources_per_claim, 6)
        self.assertEqual(args.max_records_per_claim, 6)
        self.assertEqual(args.max_llm_calls_per_claim, 3)
        self.assertEqual(args.max_llm_judgments_per_claim, 3)
        self.assertEqual(args.max_seconds_per_claim, 50)
        self.assertTrue(args.deterministic_prefilter)
        self.assertTrue(args.judge_finalists_only)

    def write_missing_request(self, outputs, sample, claim_type="host_evidence"):
        path = run_evidence_pipeline.request_path_for_sample(outputs, sample)
        path.write_text(json.dumps({
            "sample": sample,
            "requests": [{
                "claim_id": f"{sample}_HOST_EVIDENCE",
                "claim_type": claim_type,
                "priority": "high",
                "status": "open",
                "ranking_critical": True,
                "suggested_queries": [{"query": f"{sample} host range"}],
            }],
        }), encoding="utf-8")
        return path

    def test_ranking_reliability_skips_optional_host_fetch_without_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            self.write_missing_request(outputs, "T7")
            args = self.make_args(reports, outputs, full_clean_rebuild=True)
            run_evidence_pipeline.apply_pipeline_mode(args)

            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score])

        sample_plan = plan["samples"][0]
        self.assertEqual(
            {request["semantic_domain"] for request in sample_plan["requests"]},
            {"lysogeny_lifestyle"},
        )
        skipped = next(
            request for request in sample_plan["non_fetchable_requests"]
            if request.get("claim_type") == "host_evidence"
        )
        self.assertTrue(skipped["optional_separator_gap"])
        self.assertFalse(skipped["fetched"])
        self.assertEqual(skipped["why_not_fetched"], "optional_separator_gap_not_targeted")

    def test_optional_host_opt_in_does_not_route_experimental_evidence_to_literature(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            self.write_missing_request(outputs, "T7")
            args = self.make_args(reports, outputs, include_optional_separator_evidence=True)
            run_evidence_pipeline.apply_pipeline_mode(args)

            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score])

        request = plan["samples"][0]["non_fetchable_requests"][0]
        self.assertTrue(request["optional_separator_gap"])
        self.assertTrue(request["explicit_user_requested"])
        self.assertFalse(request["fetched"])
        self.assertEqual(request["required_evidence_route"], "external_experimental_route")
        self.assertEqual(request["why_not_fetched"], "experimental_evidence_required")

    def test_literature_90_does_not_route_optional_experimental_evidence_to_literature(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            self.write_missing_request(outputs, "T7")
            args = self.make_args(reports, outputs, precision_profile="literature-90")
            run_evidence_pipeline.apply_pipeline_mode(args)

            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score])
            context_path = run_evidence_pipeline.write_pipeline_execution_context(args, outputs)
            context = json.loads(context_path.read_text(encoding="utf-8"))

        self.assertTrue(args.attempt_literature_90_for_targetable_claims)
        self.assertTrue(args.fetch_missing_ranking_critical)
        self.assertFalse(args.include_optional_separator_evidence)
        request = plan["samples"][0]["non_fetchable_requests"][0]
        self.assertTrue(request["optional_separator_gap"])
        self.assertFalse(request["explicit_user_requested"])
        self.assertTrue(request["product_interpretation_relevant"])
        self.assertFalse(request["literature_targetable"])
        self.assertFalse(request["structured_provenance_required"])
        self.assertEqual(request["target_confidence"], 0.9)
        self.assertFalse(request["fetched"])
        self.assertEqual(request["why_not_fetched"], "optional_separator_gap_not_targeted")
        self.assertEqual(context["precision_profile"], "literature-90")
        self.assertTrue(context["attempt_literature_90_for_targetable_claims"])
        self.assertFalse(context["include_optional_separator_evidence"])

    def test_force_literature_fetch_records_effective_precision_attempt_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            args = self.make_args(reports, outputs, force_literature_fetch=True)

            run_evidence_pipeline.apply_pipeline_mode(args)
            context_path = run_evidence_pipeline.write_pipeline_execution_context(args, outputs)
            context = json.loads(context_path.read_text(encoding="utf-8"))

        self.assertEqual(context["requested_precision_profile"], "standard")
        self.assertEqual(context["effective_precision_profile"], "literature-90")
        self.assertEqual(context["literature_attempt_source"], "force_literature_fetch")
        self.assertTrue(context["attempt_literature_90_for_targetable_claims"])
        self.assertTrue(context["iterative_fetch_enabled"])
        self.assertIsNone(context["iterative_fetch_disabled_reason"])
        self.assertEqual(args.max_fetch_iterations_per_claim, 3)
        self.assertEqual(args.max_queries_per_iteration, 2)
        self.assertEqual(args.max_records_per_iteration, 8)

    def test_effective_literature_90_allows_explicit_iterative_disable_with_reason(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            force_literature_fetch=True,
            disable_iterative_fetch=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.effective_precision_profile, "literature-90")
        self.assertFalse(args.enable_iterative_fetch)
        self.assertFalse(args.iterative)
        self.assertEqual(args.iterative_fetch_disabled_reason, "explicitly_disabled_by_cli")

    def test_cli_leaf_defaults_do_not_override_explicit_iterative_disable(self):
        args = run_evidence_pipeline.build_parser().parse_args([
            "--force-literature-fetch",
            "--disable-iterative-fetch",
            "--max-targeted-iterations",
            "1",
        ])

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertIsNone(args.max_iterations_per_leaf)
        self.assertFalse(args.enable_iterative_fetch)
        self.assertFalse(args.iterative)
        self.assertEqual(args.max_targeted_iterations, 1)

    def test_ranking_critical_fetch_enables_iteration_without_opt_in_optional_gaps(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            fetch_missing_ranking_critical=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.effective_precision_profile, "literature-90")
        self.assertTrue(args.enable_iterative_fetch)
        self.assertTrue(args.iterative)
        self.assertFalse(args.include_optional_separator_evidence)
        optional_request = run_evidence_pipeline.apply_runtime_fetch_policy(args, {
            "claim_id": "T7_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "fetch_allowed": True,
        })
        self.assertFalse(optional_request["fetch_allowed"])

    def test_literature_90_uses_bounded_adaptive_budget(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            fetch_missing_ranking_critical=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertEqual(args.base_max_targeted_iterations, 3)
        self.assertEqual(args.adaptive_max_targeted_iterations, 8)
        self.assertEqual(args.base_max_records_per_iteration, 8)
        self.assertEqual(args.adaptive_max_records_per_iteration, 20)
        self.assertEqual(args.base_max_fulltexts_per_claim, 4)
        self.assertEqual(args.adaptive_max_fulltexts_per_claim, 20)
        self.assertEqual(args.base_max_live_llm_per_claim, 4)
        self.assertEqual(args.adaptive_max_live_llm_per_claim, 4)
        self.assertGreaterEqual(args.max_total_improvement_seconds, 2700)
        self.assertGreaterEqual(args.max_backend_queries_total, 600)
        self.assertTrue(args.adaptive_extension_enabled)

    def test_local_judge_enables_budgeted_borderline_triage(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            use_qwen8_judge=True,
        )

        run_evidence_pipeline.apply_pipeline_mode(args)

        self.assertTrue(args.llm_triage_enabled)
        self.assertIsNone(args.llm_triage_disabled_reason)
        self.assertEqual(args.max_llm_triage_calls_per_claim, 1)
        self.assertEqual(args.max_llm_triage_calls_total, 6)
        self.assertTrue(args.judge_finalists_only)

    def test_borderline_triage_is_bounded_and_never_allows_confidence_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "archive"
            archive.mkdir()

            def candidate(claim_id, title, tool=False):
                return {
                    "triggered_by_claim_id": claim_id,
                    "triggered_by_claim_type": "host_evidence",
                    "title": title,
                    "database": "PubMed",
                    "pmid": title,
                    "abstract": "Exact phage host range assay result.",
                    "identity_tier": "exact_canonical_name",
                    "expected_confidence_gain": 0.05,
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "domain_pass": True,
                        "directness_pass": True,
                        "source_is_tool_component": tool,
                        "source_is_family_background": False,
                        "source_is_component_or_family": tool,
                    },
                }

            metadata = {
                "records": [
                    candidate("T7_HOST_EVIDENCE", "1"),
                    candidate("T7_HOST_EVIDENCE", "2"),
                    candidate("T3_HOST_EVIDENCE", "3"),
                    candidate("T3_HOST_EVIDENCE", "tool", tool=True),
                ]
            }
            (archive / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            args = self.make_args(root / "reports", root / "outputs", use_qwen8_judge=True)
            run_evidence_pipeline.apply_pipeline_mode(args)
            args.max_llm_triage_calls_per_claim = 1
            args.max_llm_triage_calls_total = 2

            def fake_triage(_args, record):
                return {
                    "decision": (
                        "accepted_resolving_evidence"
                        if record["triggered_by_claim_id"].startswith("T7")
                        else "terminal_automated_adjudication_failure"
                    ),
                    "final_fate": (
                        "accepted_resolving_evidence"
                        if record["triggered_by_claim_id"].startswith("T7")
                        else "terminal_automated_adjudication_failure"
                    ),
                    "reason": "borderline routing test",
                    "excerpt": record["abstract"],
                    "model": "qwen3:8b",
                    "cache_hit": False,
                    "live_call_attempted": True,
                    "status": "ok",
                }

            with patch.object(run_evidence_pipeline, "call_llm_borderline_triage", side_effect=fake_triage):
                phase = run_evidence_pipeline.run_llm_borderline_triage_phase(
                    args,
                    {"completed": [{"archive_dir": str(archive)}]},
                    iteration=1,
                )

        self.assertEqual(phase["llm_triage_candidates"], 3)
        self.assertEqual(phase["llm_triage_calls_planned"], 2)
        self.assertEqual(phase["llm_triage_calls_attempted"], 2)
        self.assertEqual(phase["llm_triage_to_finalist"], 0)
        self.assertEqual(phase["llm_triage_to_automated_terminal"], 1)
        self.assertEqual(phase["llm_triage_to_rejected"], 0)
        self.assertEqual(phase["llm_triage_skip_reason"], "llm_triage_budget_exhausted")
        self.assertTrue(all(item["confidence_delta_allowed"] is False for item in phase["items"]))
        self.assertTrue(all(item["ambiguity_type"] == "exact_canonical_name_ambiguity" for item in phase["items"]))
        self.assertEqual(
            {item["route_after_triage"] for item in phase["items"] if item["llm_status"] == "ok"},
            {"candidate_for_reaudit", "technical_failure"},
        )
        direct = next(
            item for item in phase["items"]
            if item.get("llm_triage_decision")
            == "accepted_resolving_evidence"
        )
        self.assertIsNone(direct["terminal_result"])
        self.assertEqual(sum(item["llm_status"] == "ok" for item in phase["items"]), 2)

    def test_literature_90_routes_genomic_screens_separately_from_lifecycle_literature(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score.write_text(json.dumps(self.score_payload("T7", 1.0)), encoding="utf-8")
            self.write_missing_request(outputs, "T7", claim_type="amr_virulence")
            args = self.make_args(reports, outputs, precision_profile="literature-90")
            run_evidence_pipeline.apply_pipeline_mode(args)

            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score])

        self.assertEqual(plan["targeted_fetch_required_count"], 1)
        requests = plan["samples"][0]["requests"]
        self.assertEqual(
            {request["semantic_domain"] for request in requests},
            {"lysogeny_lifestyle"},
        )
        self.assertTrue(any(
            "lytic" in str(query.get("query_text") or query.get("europe_pmc_query") or "").lower()
            for request in requests
            for query in request.get("suggested_queries") or []
        ))

    def test_required_lysogeny_leaf_gets_database_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score = reports / "T7_score.json"
            score_payload = self.score_payload("T7", 1.0)
            score_payload["raw_fields"]["transduction"] = False
            score_payload["safety_gate"] = {}
            score.write_text(json.dumps(score_payload), encoding="utf-8")
            run_evidence_pipeline.request_path_for_sample(outputs, "T7").write_text(json.dumps({
                "sample": "T7",
                "requests": [
                    {
                        "claim_id": "T7_AMR_VIRULENCE",
                        "leaf_claim_id": "T7_AMR_VIRULENCE",
                        "claim_type": "amr_virulence",
                        "priority": "high",
                        "status": "open",
                        "suggested_queries": [{"query": "T7 AMR virulence genome"}],
                    },
                    {
                        "claim_id": "T7_GENOMIC_LYSOGENY_MARKERS",
                        "leaf_claim_id": "T7_GENOMIC_LYSOGENY_MARKERS",
                        "claim_type": "lysogeny_lifestyle",
                        "priority": "high",
                        "status": "open",
                        "suggested_queries": [{"query": "T7 lysogeny genome"}],
                    },
                    {
                        "claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                        "leaf_claim_id": "T7_LIFECYCLE_BEHAVIOUR",
                        "claim_type": "lysogeny_lifestyle",
                        "priority": "high",
                        "status": "open",
                        "suggested_queries": [{"query": "T7 natural lifecycle"}],
                    },
                ],
            }), encoding="utf-8")
            args = self.make_args(reports, outputs, precision_profile="literature-90")
            run_evidence_pipeline.apply_pipeline_mode(args)

            plan = run_evidence_pipeline.build_evidence_need_plan(args, [score])

        database_leaf_ids = {
            leaf_claim_id
            for request in plan["samples"][0]["database_requests"]
            for leaf_claim_id in request["suggested_queries"][0]["target_leaf_claim_ids"]
        }
        self.assertEqual(database_leaf_ids, {
            "T7_AMR_VIRULENCE",
            "T7_GENOMIC_LYSOGENY_MARKERS",
        })
        literature_leaf_ids = {
            request["leaf_claim_id"]
            for request in plan["samples"][0]["requests"]
        }
        self.assertEqual(literature_leaf_ids, {
            "T7_GENOMIC_LYSOGENY_MARKERS",
            "T7_LIFECYCLE_BEHAVIOUR",
        })

    def test_audit_integrity_phase_runs_strict_verifier(self):
        args = self.make_args(
            Path("/tmp/reports"),
            Path("/tmp/outputs"),
            verify_audit_integrity=True,
            strict_audit_integrity=True,
        )

        with patch.object(
            run_evidence_pipeline.verify_audit_integrity,
            "verify",
            return_value=[],
        ) as verify:
            result = run_evidence_pipeline.run_audit_integrity_phase(args)

        self.assertFalse(result["skipped"])
        self.assertTrue(result["strict"])
        self.assertTrue(result["passed"])
        verify.assert_called_once()
        self.assertTrue(verify.call_args.kwargs["strict"])

    def test_strict_failure_preserves_last_valid_report_and_marks_new_report_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            artifacts = outputs / "audit_integrity_artifacts"
            artifacts.mkdir()
            report_path = outputs / "ranking_validation_report.json"
            markdown_path = outputs / "ranking_validation_report.md"
            operations = {
                "operations": [
                    {
                        "operation_id": "strict_verification",
                        "requested": True,
                        "planned": True,
                        "executed": True,
                        "succeeded": True,
                        "achieved_target": True,
                        "skipped_reason": None,
                        "failure_reason": None,
                        "actuals": {},
                    },
                    {
                        "operation_id": "report_generation",
                        "requested": True,
                        "planned": True,
                        "executed": True,
                        "succeeded": True,
                        "achieved_target": True,
                        "skipped_reason": None,
                        "failure_reason": None,
                        "actuals": {"report_valid": True, "client_ready": True},
                    },
                ],
            }
            report_path.write_text(json.dumps({
                "report_validated_by_strict_verifier": True,
                "report_valid": True,
                "operation_execution_ledger": operations,
            }), encoding="utf-8")
            markdown_path.write_text(
                "> Strict audit integrity verification passed; this report is marked valid for the audited scope.\n\n# Valid report\n",
                encoding="utf-8",
            )

            snapshot = run_evidence_pipeline.snapshot_last_valid_report(outputs)
            run_evidence_pipeline.write_report_verification_status(
                outputs,
                validated=False,
                errors=["proof invariant failed"],
                strict=True,
            )

            current = json.loads(report_path.read_text(encoding="utf-8"))
            last_valid = json.loads(Path(snapshot["json"]).read_text(encoding="utf-8"))
            operation_artifact = json.loads(
                (artifacts / "operation_execution_ledger.json").read_text(encoding="utf-8")
            )
            markdown = markdown_path.read_text(encoding="utf-8")

        self.assertFalse(current["report_valid"])
        self.assertFalse(current["report_validated_by_strict_verifier"])
        self.assertEqual(current["verifier_errors"], ["proof invariant failed"])
        self.assertTrue(last_valid["report_valid"])
        self.assertTrue(markdown.startswith("> Strict audit integrity verification failed;"))
        self.assertIn("invalid and not client-ready", markdown)
        strict_row = next(
            row for row in operation_artifact["operations"]
            if row["operation_id"] == "strict_verification"
        )
        self.assertTrue(strict_row["executed"])
        self.assertFalse(strict_row["succeeded"])
        self.assertEqual(strict_row["failure_reason"], "proof invariant failed")

    def test_final_verification_status_reconciles_honesty_first_markdown(self):
        ledger = {
            "operations": [
                {
                    "operation_id": "ranking_critical_fetch",
                    "requested": True,
                    "planned": False,
                    "executed": False,
                    "succeeded": False,
                    "achieved_target": False,
                    "skipped_reason": "no_targetable_gap",
                    "failure_reason": None,
                    "actuals": {},
                },
                {
                    "operation_id": "llm_finalist_judge",
                    "requested": True,
                    "planned": False,
                    "executed": False,
                    "succeeded": False,
                    "achieved_target": False,
                    "skipped_reason": "no_finalist_evidence",
                    "failure_reason": None,
                    "actuals": {"enabled": True},
                },
                {
                    "operation_id": "strict_verification",
                    "requested": True,
                    "planned": True,
                    "executed": True,
                    "succeeded": True,
                    "achieved_target": True,
                    "skipped_reason": None,
                    "failure_reason": None,
                    "actuals": {},
                },
                {
                    "operation_id": "report_generation",
                    "requested": True,
                    "planned": True,
                    "executed": True,
                    "succeeded": True,
                    "achieved_target": True,
                    "skipped_reason": None,
                    "failure_reason": None,
                    "actuals": {},
                },
            ],
        }
        stale = """## Honesty-First Status

- **Executed:** none.
- **Requested but not executed:** strict_verification, report_generation.
- **LLM use:** LLM was requested but not executed (no_finalist_evidence).
- **Failed operations:** none.
- **Requested targets not achieved:** ranking_critical_fetch, llm_finalist_judge, strict_verification, report_generation.
"""

        reconciled = run_evidence_pipeline.sync_honesty_operation_status(stale, ledger)

        self.assertIn("**Executed:** strict_verification, report_generation.", reconciled)
        self.assertIn("**Requested targets not achieved:** ranking_critical_fetch, llm_finalist_judge.", reconciled)
        self.assertNotIn("not achieved:** ranking_critical_fetch, llm_finalist_judge, strict_verification", reconciled)
        self.assertIn("LLM was enabled but not used because no valid finalist existed.", reconciled)


if __name__ == "__main__":
    unittest.main()
