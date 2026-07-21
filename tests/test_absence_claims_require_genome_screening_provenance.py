import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import verify_audit_integrity  # noqa: E402
from audit_integrity_test_utils import write_case  # noqa: E402


class AbsenceClaimsRequireGenomeScreeningProvenanceTests(unittest.TestCase):
    def test_customer_grade_amr_absence_requires_exact_screening_provenance(self):
        def mutate(artifacts):
            link = artifacts["evidence_links"][0]
            link["claim_id"] = "T7_AMR_VIRULENCE_ABSENCE"
            link["claim_type"] = "amr_virulence_absence"
            link["evidence_domain"] = "AMR_virulence"
            link["customer_grade_claim"] = True
            artifacts["confidence_trace"]["confidence_values"][0]["claim_id"] = "T7_AMR_VIRULENCE_ABSENCE"

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertTrue(any("missing genome screening provenance" in error for error in errors))

    def test_complete_screening_provenance_satisfies_absence_rule(self):
        def mutate(artifacts):
            link = artifacts["evidence_links"][0]
            link["claim_id"] = "T7_AMR_VIRULENCE_ABSENCE"
            link["claim_type"] = "amr_virulence_absence"
            link["evidence_domain"] = "AMR_virulence"
            link["customer_grade_claim"] = True
            artifacts["confidence_trace"]["confidence_values"][0]["claim_id"] = "T7_AMR_VIRULENCE_ABSENCE"
            artifacts["confidence_trace"]["genome_screening_provenance"] = {
                "T7_AMR_VIRULENCE_ABSENCE": {
                    "tool_version": "amrfinder 4.0",
                    "database_version": "2026-07",
                    "thresholds": {"identity": 0.9},
                    "raw_hit_table": "hits.tsv",
                    "input_genome_hash": "abc",
                }
            }

        with tempfile.TemporaryDirectory() as tmp:
            report_json, markdown, artifacts = write_case(Path(tmp), artifact_mutator=mutate)

            errors = verify_audit_integrity.verify(report_json, markdown, artifacts)

        self.assertFalse(any("missing genome screening provenance" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
