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
            "force_audit": False,
            "fetch_workers": 2,
            "targeted_fetch_workers": 1,
            "max_results": 3,
            "top_missing": 4,
            "no_reset_fetch": False,
            "max_queries_per_claim": 5,
            "embed_model": "test-embed",
            "top_k": 2,
            "rebuild_cache": False,
            "ignore_manual_papers": False,
            "use_rag": False,
            "use_llm_judge": False,
            "use_qwen8_judge": False,
            "llm_judge_model": "test-judge",
            "llm_judge_max_candidates": 4,
            "verify_metadata_online": False,
            "continue_on_audit_error": False,
            "refresh_literature_cache": False,
            "no_literature_cache": False,
            "refresh_llm_judge_cache": False,
            "no_llm_judge_cache": False,
        }
        defaults.update(overrides)
        return Namespace(**defaults)

    def test_pipeline_audits_first_then_compares_when_no_fetchable_gaps(self):
        calls = []

        def fake_run_audit(score_file, **kwargs):
            calls.append(("audit", Path(score_file).name))

        def fake_compare(outputs_dir):
            calls.append(("compare", str(outputs_dir)))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (reports / "P22_score.json").write_text(json.dumps({"sample": "P22"}), encoding="utf-8")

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
            ("compare", str(outputs)),
        ])
        self.assertTrue(summary["phases"]["broad_fetch"]["skipped"])
        self.assertTrue(summary["phases"]["targeted_fetch"]["skipped"])
        self.assertEqual(summary["phases"]["preflight_audit"]["completed_count"], 2)
        self.assertEqual(evidence_need_plan["targeted_fetch_required_count"], 0)
        self.assertEqual(saved_summary["phases"]["compare"]["skipped"], False)

    def test_pipeline_runs_targeted_fetch_and_reaudits_affected_sample(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            outputs.mkdir()
            score_file = reports / "T3_score.json"
            score_file.write_text(json.dumps({"sample": "T3"}), encoding="utf-8")

            args = self.make_args(reports, outputs)

            def fake_run_audit(score_file_arg, **kwargs):
                calls.append(("audit", Path(score_file_arg).name))
                if calls.count(("audit", Path(score_file_arg).name)) == 1:
                    request_payload = {
                        "sample": "T3",
                        "score_file": str(score_file),
                        "requests": [{
                            "claim_id": "therapeutic_readiness",
                            "claim_type": "therapeutic_interpretation",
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

            def fake_fetch_for_score(**kwargs):
                calls.append(("targeted_fetch", Path(kwargs["query_plan"]).name, kwargs["targeted_only"]))
                return {"sample": "T3", "accepted_count": 1, "failed_count": 0}

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("broad fetch should be skipped by default")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=fake_fetch_for_score),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=fake_run_audit),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir: calls.append(("compare", str(outputs_dir)))),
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
        self.assertEqual(evidence_need_plan["targeted_fetch_required_count"], 1)

    def test_skip_fetch_uses_existing_archives_but_still_audits_and_compares(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T3_score.json").write_text(json.dumps({"sample": "T3"}), encoding="utf-8")

            args = self.make_args(reports, outputs, skip_fetch=True)

            with (
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_all_reports", side_effect=AssertionError("fetch should be skipped")),
                patch.object(run_evidence_pipeline.fetch_papers, "fetch_for_score", side_effect=AssertionError("targeted fetch should be skipped")),
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=lambda score_file, **kwargs: calls.append(("audit", Path(score_file).name))),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertTrue(summary["phases"]["broad_fetch"]["skipped"])
        self.assertTrue(summary["phases"]["targeted_fetch"]["skipped"])
        self.assertEqual(calls, [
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
            score_file.write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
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

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", side_effect=AssertionError("audit should be skipped")),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=lambda outputs_dir: calls.append(("compare", str(outputs_dir)))),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)

        self.assertEqual(calls, [("compare", str(outputs))])
        self.assertTrue(summary["phases"]["preflight_audit"]["completed"][0]["skipped_unchanged_sample"])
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
            score_file.write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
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

        self.assertEqual(calls, [("audit", "T7_score.json")])
        self.assertFalse(summary["phases"]["preflight_audit"]["completed"][0]["skipped_unchanged_sample"])

    def test_qwen8_shortcut_enables_llm_judge_with_qwen3_8b_model(self):
        audit_kwargs = []

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")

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

        self.assertEqual(len(audit_kwargs), 1)
        self.assertTrue(audit_kwargs[0]["use_llm_judge"])
        self.assertEqual(audit_kwargs[0]["llm_judge_model"], "qwen3:8b")
        self.assertEqual(run_evidence_pipeline.evidence_audit.LLM_JUDGE_MAX_CANDIDATES, 2)


if __name__ == "__main__":
    unittest.main()
