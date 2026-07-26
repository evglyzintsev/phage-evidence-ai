import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import proposed_score_audit  # noqa: E402


class ProposedScoreAuditTests(unittest.TestCase):
    def score_payload(self, **raw_updates):
        payload = {
            "sample": "T7",
            "genomic_safety_score": {"value": 1.0},
            "raw_fields": {
                "integrase": False, "lysogeny": False, "recombinase": False,
                "transposase": False, "amr": False, "virulence": False,
            },
        }
        payload["raw_fields"].update(raw_updates)
        return payload

    def test_existing_json_fields_are_reconstructed_without_genome_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports, outputs = root / "reports", root / "outputs"
            reports.mkdir()
            outputs.mkdir()
            (reports / "T7_score.json").write_text(json.dumps(self.score_payload()), encoding="utf-8")

            audit = proposed_score_audit.build_score_audit(reports, outputs, ["T7"])

        contract = audit["score_audit_contract"]["candidates"][0]
        recalculation = audit["audited_score_recalculation"]["candidates"][0]
        self.assertEqual(contract["audit_route_terminal_state"], "completed_score_json_consistency")
        self.assertTrue(contract["succeeded"])
        self.assertEqual(recalculation["score_logic_verdict"], "consistent")
        self.assertEqual(recalculation["score_reconstructed_from_json"], 1.0)
        self.assertEqual(
            recalculation["score_input_binding_status"],
            "bound_existing_score_json",
        )
        self.assertEqual(
            recalculation["score_input_source_path"],
            str((reports / "T7_score.json").resolve()),
        )
        self.assertEqual(len(recalculation["score_input_sha256"]), 64)
        self.assertEqual(
            contract["score_input_sha256"],
            recalculation["score_input_sha256"],
        )
        self.assertEqual(recalculation["external_claim_validation_status"], "unresolved")
        self.assertEqual(
            audit["independent_marker_screening"]["candidates"][0]["status"],
            "not_performed_by_policy",
        )

    def test_hard_flag_with_unchanged_score_is_inconsistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports, outputs = root / "reports", root / "outputs"
            reports.mkdir()
            outputs.mkdir()
            (reports / "T7_score.json").write_text(
                json.dumps(self.score_payload(amr=True)), encoding="utf-8"
            )

            audit = proposed_score_audit.build_score_audit(reports, outputs, ["T7"])

        recalculation = audit["audited_score_recalculation"]["candidates"][0]
        self.assertEqual(recalculation["score_logic_verdict"], "inconsistent")
        self.assertEqual(recalculation["score_reconstructed_from_json"], 0.65)
        self.assertEqual(recalculation["score_delta"], -0.35)
        self.assertIn("amr", recalculation["hard_flags"])
        self.assertEqual(
            audit["reported_vs_audited_ranking"]["ranking_reliability"],
            "diagnostic_inconsistency_requires_external_review",
        )


if __name__ == "__main__":
    unittest.main()
