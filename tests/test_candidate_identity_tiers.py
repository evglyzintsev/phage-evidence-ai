import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class CandidateIdentityTiersTests(unittest.TestCase):
    def test_sample_specific_direct_evidence_requires_accession_tier(self):
        def mutate(artifacts):
            artifacts["evidence_links"][0]["identity_tier"] = "exact_candidate_name_only"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("lacks exact candidate accession" in error for error in errors))

    def test_close_relative_cannot_be_direct_exact_candidate_support(self):
        def mutate(artifacts):
            link = artifacts["evidence_links"][0]
            link["identity_tier"] = "close_relative"
            link["sample_specific"] = False
            link["claim_relevance"] = "direct"
            link["verdict"] = "supports"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("close_relative source treated as direct" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
