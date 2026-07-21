import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class AuditIntegrityMetricsTests(unittest.TestCase):
    def test_queries_attempted_must_match_search_log_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=lambda report: report["evidence_improvement_run_summary"].update({"queries_attempted": 2}),
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("queries_attempted mismatch" in error for error in errors))

    def test_zero_runtime_with_non_cache_query_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=lambda report: report["evidence_improvement_run_summary"].update({"evidence_improvement_runtime_seconds": 0.0}),
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("runtime_seconds is 0" in error for error in errors))

    def test_records_found_must_recompute_from_search_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=lambda report: report["evidence_improvement_run_summary"].update({"records_found": 2}),
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("records_found mismatch" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
