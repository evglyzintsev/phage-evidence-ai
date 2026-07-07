import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_iterative_audit  # noqa: E402


class IterativeAuditTests(unittest.TestCase):
    def make_args(self, **overrides):
        defaults = {
            "max_iterations": 2,
            "max_queries_per_claim": 5,
            "max_results_per_query": 8,
            "top_missing": 5,
            "refetch": False,
            "ignore_manual_papers": False,
            "use_rag": False,
            "use_llm_judge": False,
            "llm_judge_model": "test-model",
            "verify_metadata_online": False,
        }
        defaults.update(overrides)
        return Namespace(**defaults)

    def test_no_new_records_stops_and_marks_persistent_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outputs = base / "outputs"
            outputs.mkdir()
            score_file = base / "T3_score.json"
            score_file.write_text(json.dumps({"sample": "T3"}), encoding="utf-8")

            request_payload = {
                "sample": "T3",
                "requests": [{
                    "claim_id": "T3_THERAPEUTIC_READINESS",
                    "claim_type": "therapeutic_interpretation",
                    "priority": "high",
                    "status": "open",
                    "reason": "missing therapeutic evidence",
                    "needed_evidence_types": ["time_kill"],
                    "suggested_queries": ['"bacteriophage T3" time-kill'],
                }],
            }
            backend = {
                "iterative_audit": {},
                "iterative_evidence_requests": request_payload,
                "claim_audits": [{"claim_id": "T3_THERAPEUTIC_READINESS"}],
            }
            (outputs / "T3_missing_evidence_requests.json").write_text(json.dumps(request_payload), encoding="utf-8")
            (outputs / "T3_evidence_audit_backend.json").write_text(json.dumps(backend), encoding="utf-8")
            (outputs / "T3_evidence_audit.md").write_text("# Evidence Audit: T3\n", encoding="utf-8")

            calls = []

            def fake_fetch(**kwargs):
                calls.append(kwargs)
                return {"accepted_count": 0}

            with (
                patch.object(run_iterative_audit, "OUTPUTS_DIR", outputs),
                patch.object(run_iterative_audit, "auto_evidence_exists", return_value=True),
                patch.object(run_iterative_audit, "prepare_current_evidence"),
                patch.object(run_iterative_audit, "run_audit_once"),
                patch.object(run_iterative_audit.fetch_papers, "fetch_for_score", side_effect=fake_fetch),
            ):
                state = run_iterative_audit.run_iterative_audit(score_file, self.make_args())

            saved_backend = json.loads((outputs / "T3_evidence_audit_backend.json").read_text(encoding="utf-8"))
            saved_md = (outputs / "T3_evidence_audit.md").read_text(encoding="utf-8")

        self.assertEqual(state["stop_reason"], "no_new_evidence")
        self.assertEqual(state["persistent_missing_claims"], ["T3_THERAPEUTIC_READINESS"])
        self.assertTrue(calls[0]["targeted_only"])
        self.assertIn("persistent_missing_evidence", json.dumps(saved_backend))
        self.assertIn("persistent_missing_evidence", saved_md)


if __name__ == "__main__":
    unittest.main()
