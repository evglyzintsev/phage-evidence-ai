import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class MarkdownMatchesJsonTests(unittest.TestCase):
    def test_markdown_metric_must_match_json_source(self):
        def mutate_markdown(markdown):
            return markdown.replace("| Queries attempted | 1 |", "| Queries attempted | 99 |")

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), markdown_mutator=mutate_markdown)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("Markdown metric" in error and "Queries attempted" in error for error in errors))

    def test_proof_rows_omitted_requires_json_rows(self):
        def mutate_report(report):
            report["literature_database_proof_rows"] = []
            report["evidence_improvement_ledger"][0]["proof_rows"] = []

        def mutate_markdown(markdown):
            return markdown + "\n| Additional proof rows omitted from Markdown | not_rendered | 2 more row(s) | NA |\n"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(
                Path(tmp),
                report_mutator=mutate_report,
                markdown_mutator=mutate_markdown,
            )

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("proof rows omitted" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
