import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class ConfidenceTraceRecomputesTests(unittest.TestCase):
    def test_trace_formula_must_recompute_after_value(self):
        def mutate(artifacts):
            trace = artifacts["confidence_trace"]["confidence_values"][0]
            trace["before_value"] = 0.4
            trace["after_value"] = 0.8
            trace["inputs_used"]["evidence_contributions"] = [{"confidence_delta": 0.1}]
            trace["caps_applied"]["max_confidence"] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("confidence_trace formula recomputes" in error for error in errors))

    def test_newly_improved_status_requires_positive_gain(self):
        def mutate_report(report):
            row = report["evidence_improvement_ledger"][0]
            row["improvement_status"] = "newly_reached_research_grade"
            row["confidence_before_improvement"] = 0.75
            row["confidence_after_improvement"] = 0.75
            row["confidence_gain"] = 0.0

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), report_mutator=mutate_report)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("requires before < after" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
