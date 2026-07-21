import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class EvidenceClaimDomainMatchingTests(unittest.TestCase):
    def test_host_claim_cannot_be_supported_only_by_genome_quality_domain(self):
        def mutate(artifacts):
            artifacts["evidence_links"][0]["evidence_domain"] = "genome_quality"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("host/therapeutic direct evidence" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
