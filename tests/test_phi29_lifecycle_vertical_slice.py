import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "phi29_lifecycle"
CLAIM_ID = "Phi29_LIFECYCLE_BEHAVIOUR"
PARENT_ID = "Phi29_GENOMIC_SAFETY_SCORE"


class Phi29LifecycleVerticalSliceTest(unittest.TestCase):
    maxDiff = None

    def test_weak_exact_phi29_evidence_remains_pending_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix="phi29-lifecycle-regression-") as tmp:
            output_root = Path(tmp) / "outputs"
            command = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_evidence_pipeline.py"),
                "--reports-dir",
                str(FIXTURE_ROOT / "reports"),
                "--outputs-dir",
                str(output_root),
                "--skip-fetch",
                "--ignore-manual-papers",
                "--disable-llm-judge",
                "--disable-llm-borderline-triage",
                "--verify-audit-integrity",
                "--strict-audit-integrity",
                "--report-detail",
                "summary",
                "--audit-workers",
                "1",
            ]
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = "0"
            result = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
            # The fixture intentionally validates one vertical slice, not the
            # full phage, so exit 2 (integrity-valid but scientifically
            # incomplete) is the correct whole-run completion state.
            self.assertEqual(result.returncode, 2, result.stdout)

            pointer = json.loads(
                (output_root / "latest" / "draft" / "run_pointer.json")
                .read_text(encoding="utf-8")
            )
            run_dir = output_root / "runs" / pointer["run_id"]
            report = json.loads(
                (run_dir / "reports" / "ranking_validation_report.json")
                .read_text(encoding="utf-8")
            )
            completion = json.loads(
                (run_dir / "reports" / "run_completion.json")
                .read_text(encoding="utf-8")
            )
            markdown = (
                run_dir / "reports" / "ranking_validation_report.md"
            ).read_text(encoding="utf-8")

            self.assertTrue(report["strict_verification_passed"])
            self.assertEqual(report["verifier_errors"], [])
            self.assertTrue(completion["integrity_valid"])
            self.assertEqual(completion["exit_status"], 2)

            leaf_rows = {
                row["leaf_claim_id"]: row
                for row in (
                    report["score_leaf_publication_gate"]
                    ["canonical_material_leaf_ledger"]
                )
            }
            lifecycle = leaf_rows[CLAIM_ID]
            self.assertEqual(lifecycle["state"], "pending_automated_action")
            self.assertEqual(lifecycle["terminal_state"], "pending_replan")
            self.assertFalse(lifecycle["execution_terminal"])
            self.assertFalse(lifecycle["scientifically_resolved"])
            # The configured lifecycle action is now materialized even in
            # skip-fetch mode; the two slots remain outstanding because this
            # fixture deliberately disables network execution.
            self.assertEqual(len(lifecycle["outstanding_slot_ids"]), 2)
            self.assertTrue(all(
                slot_id.startswith(f"{CLAIM_ID}::external_literature_route::")
                for slot_id in lifecycle["outstanding_slot_ids"]
            ))
            self.assertEqual(
                lifecycle["next_action"], "run_bounded_query_replanner"
            )

            resolving_links = [
                link for link in report["evidence_claim_links"]
                if link.get("consumed")
                and link.get("evidence_link_verdict") in {
                    "supports", "weakens", "contradicts",
                }
            ]
            self.assertEqual(resolving_links, [])
            proof = next(
                row for row in report["literature_database_proof_rows"]
                if row["claim_id"] == CLAIM_ID
            )
            self.assertEqual(proof["proof_strength"], "weak")
            self.assertEqual(proof["final_route"], "reject")
            self.assertEqual(
                proof["exact_rejection_reason"],
                "proof_quality_not_sufficient",
            )

            parent = (
                report["ranked_phages"][0]["score_vs_literature_verdict"]
                ["score_parent_verdicts"][PARENT_ID]
            )
            self.assertEqual(
                parent["direct_leaf_claim_ids"],
                [
                    "Phi29_AMR_VIRULENCE",
                    "Phi29_GENOMIC_LYSOGENY_MARKERS",
                    CLAIM_ID,
                ],
            )
            self.assertNotIn(
                "Phi29_GENOME_QUALITY", parent["direct_leaf_claim_ids"]
            )
            self.assertNotIn(
                "Phi29_ANNOTATION_CONFIDENCE", parent["direct_leaf_claim_ids"]
            )
            self.assertNotIn(CLAIM_ID, parent["supported_claim_ids"])
            self.assertIn(CLAIM_ID, parent["unresolved_claim_ids"])
            parent_leaf = next(
                row for row in parent["canonical_material_leaf_ledger"]
                if row["leaf_claim_id"] == CLAIM_ID
            )
            self.assertEqual(parent_leaf["state"], "pending_automated_action")

            unrelated_states = {
                claim_id: row["state"]
                for claim_id, row in leaf_rows.items()
                if claim_id != CLAIM_ID
            }
            self.assertEqual(
                unrelated_states,
                {
                    "Phi29_AMR_VIRULENCE": "pending_automated_action",
                    "Phi29_ANNOTATION_CONFIDENCE": "pending_automated_action",
                    "Phi29_GENOME_QUALITY": "pending_automated_action",
                    "Phi29_GENOMIC_LYSOGENY_MARKERS": "pending_automated_action",
                },
            )
            self.assertFalse(any(
                row.get("source") == "missing evidence request"
                or row.get("source_title") == "missing evidence request"
                for row in report["literature_database_proof_rows"]
            ))

            lifecycle_actions = [
                row for row in report["operation_execution_ledger"]["scientific_actions"]
                if row.get("consumer_claim_id") == CLAIM_ID
            ]
            planned_query_slots = [
                row for row in lifecycle_actions
                if row.get("action_type") == "evidence_query_slot"
                and row.get("terminal") is False
            ]
            self.assertEqual(len(planned_query_slots), 2)
            self.assertTrue(all(
                row.get("executed") is False for row in lifecycle_actions
            ))
            self.assertTrue(all(
                row.get("terminal_state") in {None, "planned", "skipped"}
                for row in lifecycle_actions
            ))

            self.assertIn(
                CLAIM_ID,
                {row["leaf_claim_id"] for row in completion["blocked_leaves"]},
            )
            self.assertEqual(
                completion["required_score_leaves"]["scientifically_resolved"], 0
            )
            self.assertIn(
                f"**{CLAIM_ID}:** pending_automated_action", markdown
            )
            self.assertNotIn(
                "Molecular basis for the exploitation of spore formation",
                markdown,
            )
            self.assertNotIn(
                "Phage phi29 is a virulent phage of Bacillus subtilis "
                "with no known lysogenic cycle.",
                markdown,
            )
            genomic_section = markdown.split(
                "## Genomic-Safety Audit", 1
            )[1].split("## Candidate Scientific Findings", 1)[0]
            self.assertIn(
                "`Phi29_GENOMIC_SAFETY_SCORE` is not yet established by independent evidence",
                genomic_section,
            )
            for child_id in parent["direct_leaf_claim_ids"]:
                self.assertIn(child_id, genomic_section)
            self.assertNotIn("Phi29_GENOME_QUALITY", genomic_section)
            self.assertNotIn("Phi29_ANNOTATION_CONFIDENCE", genomic_section)


if __name__ == "__main__":
    unittest.main()
