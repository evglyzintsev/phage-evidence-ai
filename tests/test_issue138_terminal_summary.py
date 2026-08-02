import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


FIXTURE = (
    ROOT / "tests" / "fixtures"
    / "run_ddcf42_terminal_summary.json"
)


class TerminalSummaryOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.report = self.fixture["report"]
        self.base_completion = {
            "run_id": self.fixture["run_id"],
            "integrity_valid": True,
            "strict_verification_passed": True,
            "client_publishable": True,
            "runtime_seconds": 1.25,
            "report": "ranking_validation_report.json",
            "persistent_run_directory": "artifact://run",
            "exit_status": 0,
        }

    def test_accepted_run_builds_three_child_terminal_truth(self):
        summary = run_evidence_pipeline.build_terminal_summary(
            self.report, self.base_completion
        )
        by_candidate = {
            row["candidate_id"]: row for row in summary["candidates"]
        }
        self.assertEqual(
            (
                by_candidate["Phi29"]["addressed_children"],
                by_candidate["Phi29"]["total_children"],
                by_candidate["Phi29"]["verdict_label"],
            ),
            (3, 3, "consistent"),
        )
        self.assertEqual(
            (
                by_candidate["T3"]["addressed_children"],
                by_candidate["T3"]["total_children"],
                by_candidate["T3"]["verdict_label"],
                by_candidate["T3"]["child_counts"]["weakened"],
            ),
            (3, 3, "potentially inconsistent", 1),
        )
        self.assertEqual(
            (
                by_candidate["T7"]["addressed_children"],
                by_candidate["T7"]["total_children"],
                by_candidate["T7"]["verdict_label"],
                by_candidate["T7"]["child_counts"][
                    "terminal_evidence_insufficient"
                ],
            ),
            (2, 3, "partially consistent", 1),
        )
        self.assertEqual(
            summary["canonical_consumed_evidence_links"]["count"], 9
        )
        self.assertEqual(summary["evidence_judgments_consumed"], 9)
        self.assertEqual(summary["llm_judgments_consumed"], 0)
        self.assertFalse(summary["selected_scope"]["confidence_target_achieved"])
        self.assertTrue(summary["publication"]["valid_client_report_produced"])
        self.assertEqual(summary["publication"]["state"], "customer_ready")
        self.assertFalse(summary["whole_delfi"]["assessment_complete"])
        self.assertEqual(summary["ranking_status"], "not_assessed")

    def test_scoped_console_renders_only_canonical_terminal_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "ranking_validation_report.json").write_text(
                json.dumps(self.report), encoding="utf-8"
            )
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                run_evidence_pipeline.write_run_completion(
                    outputs, dict(self.base_completion)
                )
            text = captured.getvalue()
            artifact = json.loads(
                (outputs / "terminal_summary.json").read_text(
                    encoding="utf-8"
                )
            )
        self.assertIn("Phi29 Phi29_GENOMIC_SAFETY_SCORE: CONSISTENT; addressed children=3/3", text)
        self.assertIn("T3 T3_GENOMIC_SAFETY_SCORE: POTENTIALLY INCONSISTENT; addressed children=3/3", text)
        self.assertIn("T7 T7_GENOMIC_SAFETY_SCORE: PARTIALLY CONSISTENT; addressed children=2/3", text)
        self.assertIn("Canonical consumed EvidenceClaimLinks: 9", text)
        self.assertIn("Selected-scope confidence target achieved: NO", text)
        self.assertIn("Valid client report produced: YES", text)
        self.assertIn("Publication state: CUSTOMER READY", text)
        self.assertIn("Whole-DELFI assessment complete: NO", text)
        self.assertIn("Ranking: NOT ASSESSED", text)
        self.assertNotIn("3/5", text)
        self.assertNotIn("=== SCORE VS LITERATURE VALIDATION ===", text)
        self.assertEqual(artifact["owner"], "canonical_terminal_summary")

    def test_strict_reconciliation_accepts_canonical_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            completion = run_evidence_pipeline.write_terminal_summary_artifact(
                Path(tmp), self.report, dict(self.base_completion)
            )
            summary = json.loads(
                (Path(tmp) / "terminal_summary.json").read_text(
                    encoding="utf-8"
                )
            )
        errors = []
        verify_audit_integrity.verify_terminal_summary_artifact(
            self.report, completion, summary, errors
        )
        self.assertEqual(errors, [])

    def test_old_five_leaf_zero_link_summary_is_rejected(self):
        legacy = self.fixture["legacy_terminal_summary"]
        completion = {
            **self.base_completion,
            "terminal_summary": legacy,
            "selected_scope_execution_complete": True,
            "selected_scope_assessment_complete": True,
            "selected_scope_positive_validation_achieved": False,
            "selected_scope_target_confidence_achieved": False,
            "whole_delfi_assessment_complete": False,
            "canonical_consumed_evidence_link_count": 0,
        }
        errors = []
        verify_audit_integrity.verify_terminal_summary_artifact(
            self.report, completion, legacy, errors
        )
        self.assertTrue(any("consumed evidence-link" in error for error in errors))
        self.assertTrue(any("denominator" in error for error in errors))
        self.assertTrue(any("verdict mismatch for Phi29" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
