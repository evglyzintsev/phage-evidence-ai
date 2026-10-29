import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


_OFFLINE_CUSTOMER_PROFILE_RUN = {}


def _execute_offline_customer_profile_run():
    with tempfile.TemporaryDirectory(
        prefix="issue134-customer-profile-"
    ) as tmp:
        root = Path(tmp)
        reports = root / "reports"
        outputs = root / "outputs"
        reports.mkdir()
        for candidate in ("Phi29", "T3", "T7"):
            shutil.copy2(
                ROOT / "reports" / f"{candidate}_score.json",
                reports / f"{candidate}_score.json",
            )
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_evidence_pipeline.py"),
            "--reports-dir", str(reports),
            "--outputs-dir", str(outputs),
            "--mode", "deep-research",
            "--run-profile", "full-phage-literature-profile",
            "--precision-profile", "literature-90",
            "--attempt-literature-90-for-targetable-claims",
            "--genomic-safety-only",
            "--report-audience", "client",
            "--min-genomic-safety-score", "0",
            "--full-clean-rebuild",
            "--force-audit",
            "--force-fetch",
            "--force-research",
            "--force-literature-fetch",
            "--enable-iterative-fetch",
            "--use-llm-judge",
            "--enable-llm-borderline-triage",
            "--max-live-llm-calls-total", "0",
            "--max-iterations-per-leaf", "1",
            "--max-queries-per-iteration", "1",
            "--max-records-per-iteration", "1",
            "--max-fulltexts-per-leaf", "0",
            "--max-evidence-runtime-seconds", "60",
            "--max-backend-requests-total", "20",
            "--max-results", "1",
            "--offline-screening-only",
            "--ignore-manual-papers",
            "--continue-on-audit-error",
            "--verify-audit-integrity",
            "--strict-audit-integrity",
            "--report-detail", "full",
            "--audit-workers", "1",
            "--targeted-fetch-workers", "1",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": "0"},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
            check=False,
        )
        if completed.returncode != 2:
            return {
                "error": (
                    "offline customer-profile run: expected exit status 2, "
                    f"got {completed.returncode}\n{completed.stdout}"
                ),
            }
        pointer = json.loads(
            (outputs / "latest" / "draft" / "run_pointer.json")
            .read_text(encoding="utf-8")
        )
        reports_dir = outputs / "runs" / pointer["run_id"] / "reports"
        return {
            "report": json.loads(
                (reports_dir / "ranking_validation_report.json")
                .read_text(encoding="utf-8")
            ),
            "completion": json.loads(
                (reports_dir / "run_completion.json")
                .read_text(encoding="utf-8")
            ),
            "concise": (
                reports_dir / "ranking_validation_report.md"
            ).read_bytes(),
            "detailed": (
                reports_dir / "ranking_validation_report_full.md"
            ).read_bytes(),
        }


def offline_customer_profile_run():
    """Run the offline three-candidate customer profile once per process.

    Tests that need a real ranking report use this instead of the gitignored
    outputs/customer-grade/ artifact, which only exists where that profile
    was run locally.
    """
    if "run" not in _OFFLINE_CUSTOMER_PROFILE_RUN:
        _OFFLINE_CUSTOMER_PROFILE_RUN["run"] = (
            _execute_offline_customer_profile_run()
        )
    run = _OFFLINE_CUSTOMER_PROFILE_RUN["run"]
    if run.get("error"):
        raise AssertionError(run["error"])
    return copy.deepcopy(run)


class Issue134FinalizationLayoutTests(unittest.TestCase):
    def test_verifier_rejects_replanner_event_without_canonical_slots(self):
        report = {
            "run_id": "run-lineage",
            "current_run_id": "run-lineage",
            "llm_event_ledger": {"events": [{
                "event_id": "run-lineage:llm-call-000001",
                "run_id": "run-lineage",
                "stage": "query_replanner",
                "attempted": True,
                "proposed_queries": ['"Phi29" lifecycle'],
                "proposals_accepted": 1,
                "durably_assigned_query_slots": 1,
                "query_slots_executed": 0,
            }]},
            "query_budget_accounting": {"query_slot_records": []},
        }
        errors = []

        verify_audit_integrity.verify_live_query_proposal_lineage(
            report, errors
        )

        self.assertTrue(any("durable-slot count" in error for error in errors))
        self.assertTrue(any("accepted-proposal count" in error for error in errors))

    def test_exact_customer_profile_three_candidate_offline_integration(self):
        """Exercise production orchestration with deterministic I/O bounds."""
        run = offline_customer_profile_run()
        report = run["report"]
        completion = run["completion"]
        concise = run["concise"]
        detailed = run["detailed"]

        self.assertEqual(
            [
                row["candidate_id"]
                for row in report["run_input_manifest"]["input_files"]
            ],
            ["Phi29", "T3", "T7"],
        )
        self.assertEqual(
            report["audit_scope"],
            "genomic_safety_schema_parent_only",
        )
        self.assertEqual(report["ranking_status"], "not_assessed")
        self.assertEqual(report["report_audience"], "client")
        self.assertTrue(completion["strict_verification_passed"])
        self.assertNotEqual(concise, detailed)

    def test_run_input_manifest_binds_every_score_file_in_candidate_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            t7 = reports / "T7_scores.json"
            phi29 = reports / "Phi29_scores.json"
            t7.write_text('{"sample":"T7"}', encoding="utf-8")
            phi29.write_text('{"sample":"Phi29"}', encoding="utf-8")

            first = run_evidence_pipeline.build_run_level_input_manifest(
                [t7, phi29], reports,
            )
            second = run_evidence_pipeline.build_run_level_input_manifest(
                [phi29, t7], reports,
            )

        self.assertEqual(first, second)
        self.assertEqual(first["input_count"], 2)
        self.assertEqual(
            [row["candidate_id"] for row in first["input_files"]],
            ["Phi29", "T7"],
        )
        self.assertTrue(first["score_json_hash"])
        self.assertEqual(
            first["score_json_hash"],
            first["multi_input_score_hash"]["sha256"],
        )
        self.assertTrue(all(
            row["schema_adapter"]
            == run_evidence_pipeline.SCORE_SCHEMA_ADAPTER
            for row in first["input_files"]
        ))

    def test_archived_controller_stop_has_separate_truthful_terminal_trace(self):
        phages = [{
            "external_evidence_route": {
                "leaf_routes": {
                    "T7_LIFECYCLE_BEHAVIOUR": {
                        "terminal_state": "pending_replan",
                        "more_fetching_can_help": True,
                        "iteration_traces": [{
                            "iteration_outcome": "pending_replan",
                            "terminal": False,
                        }],
                    },
                },
            },
        }]
        compare_scores.apply_controller_stop_to_pending_leaf_routes(
            phages,
            {
                "phases": {
                    "iterative": {
                        "stop_reason": "backlog_processing_incomplete",
                    },
                },
            },
        )
        route = phages[0]["external_evidence_route"]["leaf_routes"][
            "T7_LIFECYCLE_BEHAVIOUR"
        ]
        self.assertEqual(
            route["iteration_traces"][-1]["iteration_outcome"],
            "pending_replan",
        )
        self.assertFalse(route["iteration_traces"][-1]["terminal"])
        self.assertTrue(
            route["controller_terminalization_trace"]["terminal"]
        )
        self.assertFalse(
            route["controller_terminalization_trace"][
                "scientific_exhaustion_claimed"
            ]
        )

    def test_reused_judgment_links_do_not_claim_current_llm_operation_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = compare_scores.build_operation_execution_ledger({
                "outputs_dir": tmp,
                "evidence_improvement_run_summary": {
                    "claim_evidence_judgment_link_count": 3,
                    "llm_judgments_total_used": 3,
                },
                "llm_usage": {
                    "stages": {
                        "final_judge": {
                            "planned": 0,
                            "live_calls_attempted": 0,
                            "succeeded": 0,
                        },
                    },
                },
                "claim_execution_states": {"claims": []},
                "query_budget_accounting": {},
                "ranking_validation": {},
            })
        operation = next(
            row for row in ledger["operations"]
            if row["operation_id"] == "llm_finalist_judge"
        )
        self.assertFalse(operation["executed"])
        self.assertFalse(operation["achieved_target"])
        self.assertEqual(operation["actuals"]["decisions_used"], 0)

    def test_empty_run_scoped_llm_ledger_does_not_relabel_reused_screens_as_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(
                json.dumps({
                    "run_id": "run-current",
                    "llm_attempt_ledger": {
                        "schema_version": "2026-07-26.run-scoped-llm-attempt-ledger-v1",
                        "run_id": "run-current",
                        "events": [],
                        "counters": {},
                    },
                }),
                encoding="utf-8",
            )
            ledger = compare_scores.build_llm_event_ledger({
                "outputs_dir": str(outputs),
                "llm_screening_events": [{
                    "event_id": "prior-screen",
                    "attempted": True,
                    "live": True,
                    "response_parsed": True,
                }],
            })
        self.assertEqual(ledger["events"], [])
        self.assertEqual(ledger["totals"]["live_attempted"], 0)
        self.assertEqual(
            ledger["source_of_truth"],
            "run_scoped_llm_attempt_ledger",
        )

    def test_strict_leaf_reconstruction_keeps_unfinished_review_pending(self):
        row = verify_audit_integrity.reconstruct_leaf_state_for_verification(
            "FuturePhage",
            "FuturePhage_LIFECYCLE_BEHAVIOUR",
            {
                "terminal_state": "weakened",
                "leaf_audits_terminal": True,
                "more_fetching_can_help": False,
                "pending_material_review_items": [{
                    "evidence_id": "future-evidence",
                    "judgment_pending": True,
                }],
            },
            0.9,
        )
        self.assertEqual(row["state"], "pending_automated_action")
        self.assertFalse(row["execution_terminal"])

    def test_strict_request_executes_verifier_in_strict_mode(self):
        args = SimpleNamespace(
            outputs_dir="/tmp/issue134",
            verify_audit_integrity=True,
            strict_audit_integrity=True,
        )
        with mock.patch.object(
            run_evidence_pipeline.verify_audit_integrity,
            "verify",
            return_value=[],
        ) as verify:
            result = run_evidence_pipeline.run_audit_integrity_phase(args)
        self.assertTrue(verify.call_args.kwargs["strict"])
        self.assertTrue(result["strict_requested"])
        self.assertTrue(result["strict_executed"])
        self.assertTrue(result["strict_passed"])

    def test_strict_failure_is_recorded_after_real_strict_exception(self):
        args = SimpleNamespace(
            outputs_dir="/tmp/issue134",
            verify_audit_integrity=True,
            strict_audit_integrity=True,
        )
        with mock.patch.object(
            run_evidence_pipeline.verify_audit_integrity,
            "verify",
            side_effect=verify_audit_integrity.AuditIntegrityError("first\nsecond"),
        ):
            result = run_evidence_pipeline.run_audit_integrity_phase(args)
        self.assertFalse(result["passed"])
        self.assertFalse(result["strict_passed"])
        self.assertEqual(result["errors"], ["first", "second"])

    def test_compare_receives_the_exact_discovered_score_input_directory(self):
        reports = Path("/project/input-reports")
        args = SimpleNamespace(
            skip_compare=False,
            outputs_dir="/project/output-workspace",
            reports_dir=str(reports),
            report_detail="standard",
            speed_profile="standard",
        )
        policy = SimpleNamespace(
            mode="research",
            run_profile="ranking-reliability",
            report_audience="client",
        )
        with (
            mock.patch.object(
                run_evidence_pipeline,
                "execution_policy_for",
                return_value=policy,
            ),
            mock.patch.object(
                run_evidence_pipeline.compare_scores,
                "generate_report",
            ) as generate,
        ):
            run_evidence_pipeline.run_compare_phase(args)
        self.assertEqual(generate.call_args.kwargs["reports_dir"], reports)

    def test_concise_and_full_markdown_share_semantics_but_not_accounting_volume(self):
        report = offline_customer_profile_run()["report"]
        report.update({
            "strict_verification_requested": True,
            "strict_verification_executed": True,
            "strict_verification_passed": True,
            "runtime_seconds": 12.5,
            "exit_status": 2,
        })
        with tempfile.TemporaryDirectory() as tmp:
            concise = Path(tmp) / "ranking_validation_report.md"
            full = Path(tmp) / "ranking_validation_report_full.md"
            compare_scores.write_markdown_report(concise, report, report_detail="summary")
            compare_scores.write_markdown_report(full, report, report_detail="full")
            concise_text = concise.read_text(encoding="utf-8")
            full_text = full.read_text(encoding="utf-8")
            concise_semantics, _ = verify_audit_integrity.markdown_artifact_semantics(concise)
            full_semantics, _ = verify_audit_integrity.markdown_artifact_semantics(full)
        self.assertEqual(concise_semantics, full_semantics)
        self.assertNotIn("## Query Budget Accounting", concise_text)
        self.assertIn("## Query Budget Accounting", full_text)
        self.assertIn("## Candidate Scientific Findings", concise_text)
        self.assertLess(len(concise_text), len(full_text))

    def test_nonpublishable_projection_updates_draft_and_preserves_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = run_evidence_pipeline.build_output_layout(
                Path(tmp) / "outputs",
                "run-134",
                structured=True,
            )
            run_evidence_pipeline.configure_runtime_storage(SimpleNamespace(), layout)
            for name, content in (
                ("ranking_validation_report.json", "{}"),
                ("ranking_validation_report.md", "concise"),
                ("ranking_validation_report_full.md", "full"),
                ("run_completion.json", "{}"),
                ("audit_integrity_verification.json", "{}"),
            ):
                (layout.workspace / name).write_text(content, encoding="utf-8")
            invalid_drafts = layout.workspace / "invalid_drafts"
            invalid_drafts.mkdir()
            (invalid_drafts / "T7_short_description.txt").write_text(
                "Invalid draft: source report failed strict verification",
                encoding="utf-8",
            )
            targeted_fetch = layout.workspace / "targeted_fetch_metadata"
            targeted_fetch.mkdir()
            (targeted_fetch / "T7_lifecycle.json").write_text(
                '{"raw_record": "unique"}',
                encoding="utf-8",
            )
            targeted_screen = layout.workspace / "targeted_genome_database_metadata"
            targeted_screen.mkdir()
            (targeted_screen / "T7_screen.tsv").write_text(
                "Protein identifier\tElement type\n",
                encoding="utf-8",
            )
            layout.latest_published.mkdir(parents=True)
            published = layout.latest_published / "ranking_validation_report.md"
            published.write_text("previous-valid", encoding="utf-8")

            projection = run_evidence_pipeline.project_run_artifacts(
                layout,
                {
                    "client_publishable": False,
                    "strict_verification_passed": True,
                },
            )
            self.assertTrue((layout.latest_draft / "ranking_validation_report.md").exists())
            self.assertEqual(published.read_text(encoding="utf-8"), "previous-valid")
            self.assertFalse(projection["published"])
            self.assertTrue((layout.run_dir / "reports" / "ranking_validation_report_full.md").exists())
            self.assertTrue(
                (
                    layout.reports
                    / "invalid_drafts"
                    / "T7_short_description.txt"
                ).exists()
            )
            reusable = layout.evidence / "execution_workspace"
            self.assertFalse(layout.workspace.exists())
            self.assertTrue(reusable.exists())
            self.assertFalse(
                (reusable / "ranking_validation_report.json").exists()
            )
            self.assertFalse(
                (reusable / "ranking_validation_report.md").exists()
            )
            self.assertFalse(
                (
                    reusable
                    / "ranking_validation_report_full.md"
                ).exists()
            )
            self.assertFalse(
                (reusable / "run_completion.json").exists()
            )
            self.assertEqual(
                (
                    layout.reports
                    / "invalid_drafts"
                    / "T7_short_description.txt"
                ).stat().st_ino,
                (
                    reusable
                    / "invalid_drafts"
                    / "T7_short_description.txt"
                ).stat().st_ino,
            )
            self.assertTrue(
                (reusable / "targeted_fetch_metadata" / "T7_lifecycle.json").exists()
            )
            self.assertTrue(
                (
                    reusable
                    / "targeted_genome_database_metadata"
                    / "T7_screen.tsv"
                ).exists()
            )
            self.assertFalse((layout.evidence / "targeted_fetch_metadata").exists())
            self.assertFalse(
                (layout.evidence / "targeted_genome_database_metadata").exists()
            )
            layout_manifest = json.loads(
                (layout.run_dir / "run_layout.json").read_text(encoding="utf-8")
            )
            self.assertFalse(
                layout_manifest["byte_identical_staging_copies_retained"]
            )
            self.assertEqual(
                layout_manifest["targeted_metadata_owner"],
                str(reusable),
            )

    def test_default_cache_is_beneath_the_selected_output_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project-output"
            layout = run_evidence_pipeline.build_output_layout(
                root,
                "run-134",
                structured=True,
            )
        self.assertEqual(layout.cache_root, (root / "cache").resolve())

    def test_structured_verifier_resolves_canonical_candidate_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "runs" / "run-134"
            reports = run_root / "reports"
            candidate_dir = run_root / "candidates" / "T7"
            reports.mkdir(parents=True)
            candidate_dir.mkdir(parents=True)
            (candidate_dir / "short_description.txt").write_text(
                "T7 summary. Evidence signature: 1 strict direct exact support "
                "source(s). Strongest supported literature domain: "
                "lysogeny/lifestyle. Structured provenance blocker: none. "
                "Literature separator blocker: ranking not assessed.",
                encoding="utf-8",
            )
            report = {
                "report_validated_by_strict_verifier": True,
                "client_publishable": True,
                "publication_state": "customer_ready",
                "literature_evidence_coverage_matrix": [{
                    "candidate": "T7",
                    "direct_exact_candidate_supporting_sources": 1,
                }],
                "final_short_descriptions": {
                    "T7": {
                        "path": (
                            "artifact://run/candidates/T7/"
                            "short_description.txt"
                        ),
                        "publication_state": "customer_ready",
                        "source_report_valid": True,
                    },
                },
            }
            errors = []
            verify_audit_integrity.verify_short_descriptions(
                report,
                reports,
                errors,
            )
        self.assertEqual(errors, [])

    def test_structured_verifier_resolves_invalid_draft_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "runs" / "run-134"
            reports = run_root / "reports"
            invalid = reports / "invalid_drafts"
            invalid.mkdir(parents=True)
            (invalid / "T3_short_description.txt").write_text(
                "Invalid draft: source report failed strict verification\n",
                encoding="utf-8",
            )
            report = {
                "report_validated_by_strict_verifier": True,
                "client_publishable": False,
                "publication_state": "structurally_valid_draft",
                "literature_evidence_coverage_matrix": [{
                    "candidate": "T3",
                    "direct_exact_candidate_supporting_sources": 0,
                }],
                "final_short_descriptions": {
                    "T3": {
                        "path": (
                            "artifact://run/reports/invalid_drafts/"
                            "T3_short_description.txt"
                        ),
                        "publication_state": "invalid_draft",
                        "source_report_valid": False,
                    },
                },
            }
            errors = []
            verify_audit_integrity.verify_short_descriptions(
                report,
                reports,
                errors,
            )
        self.assertEqual(errors, [])

    def test_staging_paths_are_rebased_before_final_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = run_evidence_pipeline.build_output_layout(
                Path(tmp) / "outputs",
                "run-134",
                structured=True,
            )
            run_evidence_pipeline.configure_runtime_storage(SimpleNamespace(), layout)
            reusable = layout.evidence / "execution_workspace"
            nested = {
                "workspace": str(layout.workspace),
                "artifact": str(layout.workspace / "candidate.json"),
                "command_output": (
                    "Running tool --input "
                    f"{layout.workspace / 'screen_input.fasta'}"
                ),
                "external": str(Path(tmp) / "external.json"),
            }
            (layout.workspace / "paths.json").write_text(
                json.dumps(nested),
                encoding="utf-8",
            )
            (layout.workspace / "paths.md").write_text(
                f"Artifact: {layout.workspace / 'candidate.json'}\n",
                encoding="utf-8",
            )
            run_evidence_pipeline.rebase_workspace_artifact_paths(
                layout.workspace,
                reusable,
            )
            rebased = json.loads((layout.workspace / "paths.json").read_text(encoding="utf-8"))
            self.assertEqual(rebased["workspace"], str(reusable))
            self.assertEqual(rebased["artifact"], str(reusable / "candidate.json"))
            self.assertEqual(
                rebased["command_output"],
                f"Running tool --input {reusable / 'screen_input.fasta'}",
            )
            self.assertEqual(rebased["external"], nested["external"])
            self.assertNotIn(
                str(layout.workspace),
                (layout.workspace / "paths.md").read_text(encoding="utf-8"),
            )

    def test_finalization_semantic_mismatch_fails_closed(self):
        snapshot = {
            "run_id": "run-134",
            "execution_complete": False,
            "scientific_validation_complete": False,
            "audit_complete": False,
            "external_validation_achieved": False,
            "client_publishable": False,
            "target_confidence_achieved": False,
            "strict_verification_requested": True,
            "strict_verification_executed": True,
            "strict_verification_passed": True,
            "exit_status": 2,
            "runtime_seconds": 3.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            completion = root / "completion.json"
            concise = root / "concise.md"
            full = root / "full.md"
            sidecar = root / "sidecar.json"
            report.write_text(json.dumps(snapshot), encoding="utf-8")
            completion.write_text(json.dumps({**snapshot, "exit_status": 0}), encoding="utf-8")
            marker = "<!-- artifact_semantics: " + json.dumps(snapshot, sort_keys=True) + " -->\n"
            concise.write_text(marker + "draft\n", encoding="utf-8")
            full.write_text(marker + "draft\n", encoding="utf-8")
            sidecar.write_text(json.dumps({
                "strict_requested": True,
                "strict_executed": True,
                "strict_passed": True,
            }), encoding="utf-8")
            errors = verify_audit_integrity.verify_finalization_artifacts(
                report, concise, full, completion, sidecar,
            )
        self.assertIn("completion mismatch for exit_status", errors)

    def test_finalization_hash_mismatch_fails_closed(self):
        snapshot = {
            "run_id": "run-134",
            "execution_complete": True,
            "scientific_validation_complete": False,
            "audit_complete": False,
            "external_validation_achieved": False,
            "client_publishable": False,
            "target_confidence_achieved": False,
            "strict_verification_requested": True,
            "strict_verification_executed": True,
            "strict_verification_passed": True,
            "exit_status": 2,
            "runtime_seconds": 3.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            completion = root / "completion.json"
            concise = root / "concise.md"
            full = root / "full.md"
            sidecar = root / "sidecar.json"
            report.write_text(json.dumps(snapshot), encoding="utf-8")
            marker = "<!-- artifact_semantics: " + json.dumps(snapshot, sort_keys=True) + " -->\n"
            concise.write_text(marker + "concise\n", encoding="utf-8")
            full.write_text(marker + "full\n", encoding="utf-8")
            hashes = {
                "report_json": run_evidence_pipeline.sha256_file(report),
                "markdown": run_evidence_pipeline.sha256_file(full),
                "concise_markdown": run_evidence_pipeline.sha256_file(concise),
                "full_markdown": "stale-hash",
            }
            completion.write_text(
                json.dumps({**snapshot, "artifact_hashes": hashes}),
                encoding="utf-8",
            )
            sidecar.write_text(json.dumps({
                "strict_requested": True,
                "strict_executed": True,
                "strict_passed": True,
                "report_json_sha256": run_evidence_pipeline.sha256_file(report),
                "report_markdown_sha256": run_evidence_pipeline.sha256_file(concise),
                "report_full_markdown_sha256": run_evidence_pipeline.sha256_file(full),
            }), encoding="utf-8")
            errors = verify_audit_integrity.verify_finalization_artifacts(
                report, concise, full, completion, sidecar,
            )
        self.assertIn("run completion full_markdown artifact hash mismatch", errors)

    def test_finalization_rejects_transient_staging_paths(self):
        snapshot = {
            "run_id": "run-134",
            "execution_complete": True,
            "scientific_validation_complete": False,
            "audit_complete": False,
            "external_validation_achieved": False,
            "client_publishable": False,
            "target_confidence_achieved": False,
            "strict_verification_requested": True,
            "strict_verification_executed": True,
            "strict_verification_passed": True,
            "exit_status": 2,
            "runtime_seconds": 3.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            completion = root / "completion.json"
            concise = root / "concise.md"
            full = root / "full.md"
            sidecar = root / "sidecar.json"
            report.write_text(json.dumps({
                **snapshot,
                "artifact": "/output/runs/run-134/temporary/result.json",
            }), encoding="utf-8")
            marker = "<!-- artifact_semantics: " + json.dumps(snapshot, sort_keys=True) + " -->\n"
            concise.write_text(marker + "concise\n", encoding="utf-8")
            full.write_text(marker + "full\n", encoding="utf-8")
            completion.write_text(json.dumps({
                **snapshot,
                "artifact_hashes": {
                    "report_json": run_evidence_pipeline.sha256_file(report),
                    "markdown": run_evidence_pipeline.sha256_file(full),
                    "concise_markdown": run_evidence_pipeline.sha256_file(concise),
                    "full_markdown": run_evidence_pipeline.sha256_file(full),
                },
            }), encoding="utf-8")
            sidecar.write_text(json.dumps({
                "strict_requested": True,
                "strict_executed": True,
                "strict_passed": True,
                "report_json_sha256": run_evidence_pipeline.sha256_file(report),
                "report_markdown_sha256": run_evidence_pipeline.sha256_file(concise),
                "report_full_markdown_sha256": run_evidence_pipeline.sha256_file(full),
            }), encoding="utf-8")
            errors = verify_audit_integrity.verify_finalization_artifacts(
                report, concise, full, completion, sidecar,
            )
        self.assertIn("final artifacts reference transient staging paths", errors)

    def test_legacy_organizer_indexes_without_moving_or_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "ranking_validation_report.json"
            legacy.write_text("{}", encoding="utf-8")
            manifest_path, payload = run_evidence_pipeline.organize_legacy_outputs(root)
            self.assertTrue(legacy.exists())
            self.assertTrue(manifest_path.exists())
            self.assertFalse(payload["destructive_moves_performed"])
            self.assertFalse(payload["published_projection_modified"])
            self.assertEqual(payload["artifacts"][0]["action"], "indexed_in_place")

    def test_paused_evidence_plan_preserves_zero_work_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                reports_dir=str(Path(tmp) / "reports"),
                outputs_dir=str(Path(tmp) / "outputs"),
                llm_query_replanner_enabled=False,
                max_llm_query_replans_per_claim=1,
                max_llm_query_replans_total=12,
            )
            Path(args.outputs_dir).mkdir()
            plan = run_evidence_pipeline.build_paused_evidence_need_plan(
                args,
                1,
                "pending applicability review",
            )
            errors = []
            verify_audit_integrity.verify_evidence_need_plan(plan, errors)
        self.assertEqual(errors, [])
        self.assertEqual(plan["query_deduplication"]["logical_queries_generated"], 0)
        self.assertEqual(plan["query_deduplication"]["backend_requests_planned"], 0)
        self.assertEqual(
            plan["llm_query_replanner"]["execution_contract"]["planned_count"],
            0,
        )

    def test_reported_score_parents_use_adapter_declared_leaf_closures(self):
        report = offline_customer_profile_run()["report"]
        phage = report["ranked_phages"][0]
        expected = {
            row["claim_id"]: sorted(row.get("required_leaf_claim_ids") or [])
            for row in phage["claim_spec_contract"]["score_parent_claim_specs"]
        }
        self.assertTrue(expected, "report declares no score-parent claim specs")
        parent_rows = {
            row["claim_id"]: row
            for row in compare_scores.reported_score_claims_from_phage(phage)
            if row.get("aggregation_role") == "compound_parent"
            and row.get("claim_id") in expected
        }
        self.assertEqual(set(parent_rows), set(expected))
        for parent_id, leaves in expected.items():
            self.assertEqual(parent_rows[parent_id]["required_leaf_claim_ids"], leaves)

    def test_legacy_evidence_is_read_through_compatibility_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary_archive = root / "cache" / "literature" / "archive"
            legacy_archive = root / "papers_auto" / "archive"
            sample_dir = legacy_archive / "FuturePhage"
            sample_dir.mkdir(parents=True)
            (sample_dir / "metadata.json").write_text(
                json.dumps({"sample": "FuturePhage", "records": []}),
                encoding="utf-8",
            )
            with (
                mock.patch.object(evidence_audit, "AUTO_ARCHIVE_DIR", primary_archive),
                mock.patch.object(evidence_audit, "AUTO_CURRENT_DIR", root / "cache" / "literature" / "current"),
                mock.patch.object(evidence_audit, "AUTO_COMPAT_ARCHIVE_DIRS", [legacy_archive]),
                mock.patch.object(evidence_audit, "AUTO_COMPAT_CURRENT_DIRS", []),
            ):
                resolved = evidence_audit.resolve_auto_evidence_dir("FuturePhage")
        self.assertEqual(resolved, sample_dir)

    def test_zero_query_score_parent_requires_external_source_without_false_exhaustion(self):
        final = {
            "evidence_improvement_run_summary": {
                "iterative_fetch_enabled": True,
                "enable_iterative_fetch": True,
            },
            "ranked_phages": [{"phage_id": "FuturePhage"}],
            "evidence_improvement_ledger": [{
                "claim_id": "FuturePhage score reliability",
                "confidence_after_improvement": 0.0,
                "target_confidence": 0.9,
                "literature_targetable": True,
                "queries_attempted": [{
                    "query": "planned but not executed",
                    "slot_id": "planned-slot",
                    "executed": False,
                }],
                "queries_loaded_or_reused": [],
                "external_evidence_route": {
                    "leaf_routes": {
                        "FuturePhage_AMR_VIRULENCE": {
                            "terminal_state": "pending_replan",
                            "more_fetching_can_help": True,
                        },
                    },
                },
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            route = compare_scores.build_unsupported_claim_routes(
                final,
                Path(tmp),
            )[0]
        self.assertEqual(route["missing_evidence_route"], "external_source_required")
        self.assertEqual(route["execution_state"], "planned")
        self.assertEqual(route["final_state"], "external_source_pending")
        self.assertFalse(route["bounded_search_completed"])
        self.assertEqual(route["queries_used"], [])
        final["unsupported_claim_routes"] = [route]
        compare_scores.build_claim_execution_states(final)
        self.assertFalse(route["search_attempted"])
        self.assertFalse(route["search_or_audit_attempted"])

    def test_non_executable_judgment_backlog_does_not_block_search_replanning(self):
        args = SimpleNamespace(outputs_dir="/tmp/issue134")
        gate = {
            "pending": [{
                "state": "claim_judgment_pending",
                "sample": "FuturePhage",
            }],
        }
        refreshed = {
            "pending": [{
                "state": "claim_judgment_pending",
                "sample": "FuturePhage",
            }],
        }
        capacity = {
            "eligible_ambiguous_material_evidence": True,
            "llm_requested": False,
            "explicitly_disabled": True,
            "global_live_budget_remaining": False,
        }
        with (
            mock.patch.object(
                run_evidence_pipeline,
                "ensure_judgment_capacity_for_pending_ambiguity",
                return_value=capacity,
            ),
            mock.patch.object(
                run_evidence_pipeline,
                "run_audit_phase",
                return_value={"completed": [], "failures": [], "timing": []},
            ),
            mock.patch.object(
                run_evidence_pipeline,
                "evidence_processing_backlog",
                return_value=refreshed,
            ),
            mock.patch.object(
                run_evidence_pipeline,
                "sample_from_score",
                return_value="FuturePhage",
            ),
        ):
            result = run_evidence_pipeline.process_evidence_processing_backlog(
                args,
                gate,
                {"completed": []},
                {"future.json": Path("future.json")},
            )
        self.assertTrue(result["clear_for_replan"])
        self.assertEqual(result["blocking_after"], [])
        self.assertEqual(
            result["deferred_non_executable_judgments"],
            refreshed["pending"],
        )

    def test_judgment_candidate_limit_is_terminal_for_replanning_not_scientific_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            sample = "FuturePhage"
            metadata_dir = outputs / "metadata"
            metadata_dir.mkdir()
            (metadata_dir / "metadata.json").write_text(json.dumps({
                "records": [{
                    "title": "Unjudged exact-candidate record",
                    "triggered_by_claim_id": f"{sample}_LIFESTYLE",
                    "triggered_by_claim_type": "lifestyle_safety",
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "directness_pass": True,
                        "llm_judgment_candidate": True,
                    },
                }],
            }), encoding="utf-8")
            backend = {
                "models": {
                    "llm_judge_max_candidates_global": 1,
                    "llm_judge_max_candidates_by_claim_type": {"safety": 1},
                },
                "claim_audits": [{
                    "claim_id": f"{sample}_LIFESTYLE",
                    "claim_type": "lifestyle_safety",
                    "paper_evidence_used": [{
                        "source_title": "Different judged record",
                        "llm_judge_used": True,
                        "paper_json_route": "does_not_address_score_claim",
                    }],
                }],
            }
            Path(run_evidence_pipeline.audit_output_paths(outputs, sample)["backend_json"]).write_text(
                json.dumps(backend),
                encoding="utf-8",
            )
            phase = {
                "completed": [{
                    "sample": sample,
                    "archive_dir": str(metadata_dir),
                }],
            }
            backlog = run_evidence_pipeline.evidence_processing_backlog(outputs, phase)
            self.assertEqual(
                backlog["pending"][0]["state"],
                "judgment_candidate_limit_exhausted",
            )
            self.assertEqual(
                backlog["pending"][0]["terminal_reason"],
                "bounded_llm_candidates_per_claim_exhausted",
            )

            args = SimpleNamespace(
                outputs_dir=str(outputs),
                use_llm_judge=True,
                use_qwen8_judge=False,
                disable_llm_judge=False,
                max_live_llm_calls_total=60,
                max_llm_calls_per_claim=1,
                max_llm_judgments_per_claim=1,
            )
            with mock.patch.object(
                run_evidence_pipeline,
                "run_audit_phase",
                return_value={"completed": [], "failures": [], "timing": []},
            ):
                result = run_evidence_pipeline.process_evidence_processing_backlog(
                    args,
                    backlog,
                    phase,
                    {"future.json": Path("future.json")},
                )
            self.assertTrue(result["clear_for_replan"])
            self.assertEqual(result["blocking_after"], [])
            self.assertEqual(
                result["deferred_non_executable_judgments"][0]["execution_state"],
                "deferred_resource_limit",
            )

    def test_llm_plan_uses_authoritative_run_scoped_live_attempts(self):
        screening_events = [
            {
                "event_id": "screen-live",
                "candidate_id": "FuturePhage",
                "claim_id": "FuturePhage_LIFESTYLE",
                "claim_type": "lifestyle_safety",
                "evidence_id": "evidence-live",
                "attempted": True,
                "live": True,
                "response_parsed": True,
            },
            {
                "event_id": "screen-reuse",
                "candidate_id": "FuturePhage",
                "claim_id": "FuturePhage_LIFESTYLE",
                "claim_type": "lifestyle_safety",
                "evidence_id": "evidence-reuse",
                "attempted": True,
                "live": False,
                "run_reuse": True,
                "response_parsed": True,
            },
        ]
        final = {
            "llm_plan_events": [
                {
                    "plan_event_id": "plan-1",
                    "candidate_id": "FuturePhage",
                    "claim_id": "FuturePhage_LIFESTYLE",
                    "claim_type": "lifestyle_safety",
                    "evidence_id": "evidence-live",
                    "target_type": "manual_review",
                    "identity_tier": "direct_sample",
                    "evidence_domain": "lysogeny_lifestyle",
                    "claim_domain": "lifestyle_safety",
                    "directness": "ambiguous_exact_candidate_screen",
                    "rejection_status": "accepted_manual_review_screen",
                    "should_judge": True,
                    "skip_reason": None,
                    "source_selection_path": "test",
                    "planned_before_execution": True,
                },
                {
                    "plan_event_id": "plan-2",
                    "candidate_id": "FuturePhage",
                    "claim_id": "FuturePhage_LIFESTYLE",
                    "claim_type": "lifestyle_safety",
                    "evidence_id": "evidence-reuse",
                    "target_type": "manual_review",
                    "identity_tier": "direct_sample",
                    "evidence_domain": "lysogeny_lifestyle",
                    "claim_domain": "lifestyle_safety",
                    "directness": "ambiguous_exact_candidate_screen",
                    "rejection_status": "accepted_manual_review_screen",
                    "should_judge": True,
                    "skip_reason": None,
                    "source_selection_path": "test",
                    "planned_before_execution": True,
                },
            ],
            "llm_screening_events": screening_events,
            "llm_event_ledger": {
                "events": [
                    {
                        "event_id": "call-1",
                        "stage": "final_judge",
                        "candidate_id": "FuturePhage",
                        "target": "FuturePhage_LIFESTYLE",
                        "plan_event_id": "plan-1",
                        "attempted": True,
                        "live": True,
                        "status": "completed",
                    },
                    {
                        "event_id": "call-2",
                        "stage": "final_judge",
                        "candidate_id": "FuturePhage",
                        "target": "FuturePhage_LIFESTYLE",
                        "plan_event_id": "plan-2",
                        "attempted": True,
                        "live": True,
                        "status": "completed",
                    },
                ],
            },
            "evidence_improvement_run_summary": {
                "llm_judge_enabled": True,
                "llm_live_call_budget_total": 4,
                "llm_live_calls_planned": 2,
                "llm_live_calls_attempted": 2,
            },
        }
        plan = compare_scores.build_llm_judge_plan_artifact(final)
        self.assertEqual(len(plan["live_call_records"]), 2)
        self.assertEqual(
            [row["event_id"] for row in plan["live_call_records"]],
            ["call-1", "call-2"],
        )
        self.assertTrue(all(row["allowed_by_plan"] for row in plan["live_call_records"]))

    def test_screening_summary_separates_current_creation_from_cache_reuse(self):
        reused = {
            "llm_screening_events": [
                {
                    "attempted": True,
                    "run_reuse": True,
                    "response_parsed": True,
                    "verdict_consumed": True,
                    "scientific_judgment_accepted": True,
                    "candidate_id": "FuturePhage",
                    "durable_consumer": {
                        "consumer_type": "material_leaf",
                        "consumer_id": "FuturePhage_LIFECYCLE",
                    },
                },
                {
                    "attempted": True,
                    "run_reuse": True,
                    "response_parsed": True,
                    "verdict_consumed": True,
                    "scientific_judgment_accepted": True,
                    "candidate_id": "FuturePhage",
                    "durable_consumer": {
                        "consumer_type": "material_leaf",
                        "consumer_id": "FuturePhage_AMR",
                    },
                },
            ],
            "candidate_identity_contract": {
                "candidates": [{"candidate_id": "FuturePhage"}],
            },
            "evidence_improvement_run_summary": {
                "llm_successful_judge_cache_hits": 2,
            },
        }
        compare_scores.apply_llm_screening_summary(reused)
        self.assertEqual(
            reused["evidence_improvement_run_summary"]["llm_judgments_created"],
            0,
        )
        self.assertEqual(
            reused["evidence_improvement_run_summary"]["llm_judgments_reused"],
            2,
        )

        created = {
            "llm_screening_events": reused["llm_screening_events"],
            "candidate_identity_contract": reused[
                "candidate_identity_contract"
            ],
            "evidence_improvement_run_summary": {
                "llm_successful_judge_cache_hits": 0,
            },
        }
        compare_scores.apply_llm_screening_summary(created)
        self.assertEqual(
            created["evidence_improvement_run_summary"]["llm_judgments_created"],
            2,
        )
        self.assertEqual(
            created["evidence_improvement_run_summary"]["llm_judgments_reused"],
            0,
        )

    def test_backlog_audit_runtime_counts_as_evidence_improvement_runtime(self):
        summary = compare_scores.build_evidence_improvement_run_summary(
            [],
            [],
            {
                "rows": [{
                    "stage": "backlog_judgment_audit:FuturePhage",
                    "seconds": 4.25,
                }],
                "pipeline_elapsed_seconds": 7.0,
            },
            {"elapsed_seconds": 7.0},
            "full_clean",
            proof_rows=[],
            pipeline_context={},
        )
        self.assertEqual(summary["evidence_improvement_runtime_seconds"], 4.25)

    def test_full_clean_zero_query_summary_discloses_no_fresh_search(self):
        output = io.StringIO()
        compare_scores.write_evidence_improvement_run_summary(
            output,
            {
                "evidence_improvement_run_summary": {
                    "run_evidence_mode": "full_clean",
                    "new_evidence_improvement_attempted": False,
                },
            },
        )
        text = output.getvalue()
        self.assertIn("Full-clean rebuild mode was requested", text)
        self.assertIn("No fresh evidence-improvement search", text)


if __name__ == "__main__":
    unittest.main()
