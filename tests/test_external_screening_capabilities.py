import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import genome_database  # noqa: E402
import screening_capabilities  # noqa: E402
import requests  # noqa: E402


FIXTURES = ROOT / "tests" / "fixtures" / "external_screening"
PHI29_REFERENCE = (
    ROOT / "tests" / "fixtures" / "phi29_lifecycle" / "genome_reference"
)


def available_capability(tool):
    if tool == "amrfinder":
        return {
            "available": True,
            "state": "available_executable",
            "executable": "/fixture/amrfinder",
            "tool_version": screening_capabilities.PINNED_AMRFINDER_VERSION,
            "database": {
                "path": "/fixture/amrfinder-db",
                "version": "2026-01-31.1",
                "release_date": "2026-01-31",
                "identity_sha256": "amrfinder-db-fixture-hash",
            },
        }
    return {
        "available": True,
        "state": "available_executable",
        "executable": "/fixture/pharokka.py",
        "tool_version": screening_capabilities.PINNED_PHAROKKA_VERSION,
        "database": {
            "path": "/fixture/pharokka-db",
            "version": screening_capabilities.PINNED_PHAROKKA_DATABASE_VERSION,
            "release_date": screening_capabilities.PINNED_PHAROKKA_DATABASE_DATE,
            "identity_sha256": "pharokka-db-fixture-hash",
        },
    }


def screening_request(leaf, capability_name, capability):
    return {
        "candidate_id": "Phi29",
        "leaf_claim_id": leaf,
        "candidate_identity_terms": ["Phi29"],
        "independent_sequence_screen": {
            "capability_snapshot": {
                "capabilities": {capability_name: capability},
            },
        },
    }


class ExternalScreeningCapabilityTests(unittest.TestCase):
    def test_amrfinder_detected_and_no_detected_outputs_are_distinct(self):
        detected = screening_capabilities.parse_amrfinder_tsv(
            (FIXTURES / "amrfinder_marker_detected.tsv").read_text()
        )
        absent = screening_capabilities.parse_amrfinder_tsv(
            (FIXTURES / "amrfinder_no_marker.tsv").read_text()
        )

        self.assertEqual(detected["status"], "completed")
        self.assertEqual(detected["amr_hit_count"], 1)
        self.assertEqual(detected["virulence_hit_count"], 1)
        self.assertTrue(detected["marker_detected"])
        self.assertEqual(absent["status"], "completed")
        self.assertEqual(absent["row_count"], 0)
        self.assertFalse(absent["marker_detected"])

    def test_pharokka_detected_and_no_detected_outputs_are_distinct(self):
        detected = screening_capabilities.parse_pharokka_gff(
            (FIXTURES / "pharokka_marker_detected.gff").read_text()
        )
        absent = screening_capabilities.parse_pharokka_gff(
            (FIXTURES / "pharokka_no_marker.gff").read_text()
        )

        self.assertEqual(detected["status"], "completed")
        self.assertEqual(
            {row["marker_type"] for row in detected["markers"]},
            {"integrase", "transposase"},
        )
        self.assertTrue(all(row.get("start") for row in detected["markers"]))
        self.assertEqual(absent["status"], "completed")
        self.assertEqual(absent["marker_count"], 0)
        self.assertFalse(absent["marker_detected"])

    def test_pharokka_embedded_fasta_is_not_parsed_as_feature_rows(self):
        payload = (
            (FIXTURES / "pharokka_no_marker.gff").read_text()
            + "\n##FASTA\n>NC_FIXTURE.1\nACGTACGT\n"
        )
        parsed = screening_capabilities.parse_pharokka_gff(payload)

        self.assertEqual(parsed["status"], "completed")
        self.assertFalse(parsed["marker_detected"])

    def test_malformed_payloads_are_not_zero_results(self):
        amr = screening_capabilities.parse_amrfinder_tsv(
            (FIXTURES / "amrfinder_malformed.tsv").read_text()
        )
        lysogeny = screening_capabilities.parse_pharokka_gff(
            (FIXTURES / "pharokka_malformed.gff").read_text()
        )

        self.assertEqual(amr["status"], "malformed_output")
        self.assertEqual(lysogeny["status"], "malformed_output")
        self.assertNotIn("marker_detected", amr)
        self.assertNotIn("marker_detected", lysogeny)

    def test_authoritative_http_rate_limit_and_transport_failures_are_typed(self):
        for error, expected_status in (
            (
                requests.HTTPError(
                    "backend failed",
                    response=mock.Mock(status_code=503),
                ),
                "http_failure",
            ),
            (
                requests.HTTPError(
                    "rate limited",
                    response=mock.Mock(status_code=429),
                ),
                "rate_limited",
            ),
            (requests.ConnectionError("transport failed"), "backend_failure"),
        ):
            calls = []
            with self.subTest(expected_status=expected_status), mock.patch.object(
                genome_database, "_ncbi_get", side_effect=error
            ):
                text = genome_database._ncbi_text(
                    "https://fixture.invalid",
                    {"db": "nuccore"},
                    calls,
                    "fixture_request",
                    expected_format="genbank",
                )
            self.assertEqual(text, "")
            self.assertEqual(calls[0]["result_status"], expected_status)
            self.assertNotEqual(
                calls[0]["result_status"], "successful_zero_result"
            )

    def test_capability_discovery_distinguishes_executable_and_database_absence(self):
        unavailable = screening_capabilities.discover_tool_capability(
            "amrfinder",
            {"amrfinder_executable": "/definitely/missing/amrfinder"},
        )
        self.assertEqual(unavailable["state"], "unavailable_installable")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            screening_capabilities,
            "_resolve_executable",
            return_value="/fixture/amrfinder",
        ), mock.patch.object(
            screening_capabilities,
            "_probe",
            return_value={"status": "success", "output": "AMRFinderPlus 4.2.7"},
        ):
            database_missing = (
                screening_capabilities.discover_tool_capability(
                    "amrfinder",
                    {
                        "amrfinder_database": tmp,
                        "amrfinder_database_version": "fixture",
                        "amrfinder_database_date": "2026-01-01",
                    },
                )
            )
        self.assertEqual(database_missing["state"], "database_unavailable")
        self.assertEqual(
            database_missing["reason"],
            "database_directory_empty_or_unreadable",
        )

    def test_policy_blocker_is_explicit_and_not_execution_failure(self):
        capability = screening_capabilities.discover_tool_capability(
            "pharokka", {"pharokka_policy": "blocked"}
        )
        self.assertEqual(capability["state"], "blocked_by_policy")
        self.assertFalse(capability["available"])

    def test_timeout_and_nonzero_exit_are_typed_failures(self):
        fasta = (PHI29_REFERENCE / "NC_011048.1.fasta").read_text()
        amr_request = screening_request(
            "Phi29_AMR_VIRULENCE",
            "amr_virulence_screen",
            available_capability("amrfinder"),
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.subprocess,
            "run",
            side_effect=genome_database.subprocess.TimeoutExpired(
                ["/fixture/amrfinder"], 3
            ),
        ):
            timeout = genome_database.execute_independent_sequence_screen(
                fasta, "NC_011048.1", amr_request, Path(tmp)
            )
        self.assertEqual(timeout["result_status"], "timeout")
        self.assertEqual(timeout["failure_class"], "timeout")

        lysogeny_request = screening_request(
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "lysogeny_mobile_element_screen",
            available_capability("pharokka"),
        )
        completed = genome_database.subprocess.CompletedProcess(
            ["/fixture/pharokka.py"], 7, stdout="", stderr="fixture failure"
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.subprocess, "run", return_value=completed
        ):
            failed = genome_database.execute_independent_lifestyle_screen(
                fasta, "NC_011048.1", lysogeny_request, Path(tmp)
            )
        self.assertEqual(failed["result_status"], "nonzero_exit")
        self.assertEqual(failed["failure_class"], "tool_failure")

    def test_successful_tool_with_malformed_output_is_typed_failure(self):
        fasta = (PHI29_REFERENCE / "NC_011048.1.fasta").read_text()
        request = screening_request(
            "Phi29_AMR_VIRULENCE",
            "amr_virulence_screen",
            available_capability("amrfinder"),
        )
        completed = genome_database.subprocess.CompletedProcess(
            ["/fixture/amrfinder"], 0, stdout="unexpected\tcolumn\nx\ty\n", stderr=""
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.subprocess, "run", return_value=completed
        ):
            result = genome_database.execute_independent_sequence_screen(
                fasta, "NC_011048.1", request, Path(tmp)
            )
        self.assertEqual(result["result_status"], "malformed_output")
        self.assertEqual(result["failure_class"], "malformed_output")

    def test_pharokka_executor_returns_structured_markers_with_coordinates(self):
        fasta = (PHI29_REFERENCE / "NC_011048.1.fasta").read_text()
        request = screening_request(
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "lysogeny_mobile_element_screen",
            available_capability("pharokka"),
        )
        fixture_gff = (FIXTURES / "pharokka_marker_detected.gff").read_text()

        def fixture_run(command, **_kwargs):
            output_dir = Path(command[command.index("-o") + 1])
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "Phi29.gff").write_text(
                fixture_gff, encoding="utf-8"
            )
            return genome_database.subprocess.CompletedProcess(
                command, 0, stdout="fixture", stderr=""
            )

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.subprocess, "run", side_effect=fixture_run
        ):
            result = genome_database.execute_independent_lifestyle_screen(
                fasta, "NC_011048.1", request, Path(tmp)
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"]["marker_count"], 2)
        self.assertEqual(
            {row["marker_type"] for row in result["summary"]["markers"]},
            {"integrase", "transposase"},
        )
        self.assertTrue(result["output_sha256"])
        self.assertGreaterEqual(result["runtime_seconds"], 0.0)
        self.assertEqual(result["identity_scope"], "canonical_reference_entity")
        self.assertFalse(result["exact_delfi_input_identity_proven"])

    def test_cache_rejects_tool_database_parameter_and_parser_changes(self):
        base = {
            "sequence_sha256": "sequence",
            "accession": "NC_011048.1",
            "tool": "fixture",
            "tool_version": "1.0",
            "database_version": "db1",
            "database_date": "2026-01-01",
            "database_identity_sha256": "database-content-1",
            "parameters": {"threshold": "1e-5"},
            "parser_schema_version": "parser1",
        }
        key = screening_capabilities.screening_cache_key(**base)
        with tempfile.TemporaryDirectory() as tmp:
            screening_capabilities.write_screen_cache(
                tmp, key, {"status": "completed", "result_status": "success"}
            )
            self.assertIsNotNone(
                screening_capabilities.load_screen_cache(tmp, key)
            )
            for field, value in (
                ("tool_version", "2.0"),
                ("database_version", "db2"),
                ("database_date", "2026-02-01"),
                ("database_identity_sha256", "database-content-2"),
                ("parameters", {"threshold": "1e-10"}),
                ("parser_schema_version", "parser2"),
                ("accession", "NC_011048.2"),
            ):
                changed = dict(base)
                changed[field] = value
                stale_key = screening_capabilities.screening_cache_key(
                    **changed
                )
                self.assertIsNone(
                    screening_capabilities.load_screen_cache(tmp, stale_key),
                    field,
                )

    def test_legacy_cache_reuse_requires_matching_database_identity(self):
        base = {
            "sequence_sha256": "sequence",
            "accession": "NC_011048.1",
            "tool": "fixture",
            "tool_version": "1.0",
            "database_version": "db1",
            "database_date": "2026-01-01",
            "database_identity_sha256": "database-content-1",
            "parameters": {"threshold": "1e-5"},
            "parser_schema_version": "parser1",
        }
        expected_key = screening_capabilities.screening_cache_key(**base)
        legacy_contract = dict(expected_key["contract"])
        legacy_contract.pop("database_identity_sha256")
        legacy_key = {
            "contract": legacy_contract,
            "key_sha256": screening_capabilities.sha256_text(
                json.dumps(legacy_contract, sort_keys=True)
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            screening_capabilities.write_screen_cache(
                tmp,
                legacy_key,
                {
                    "status": "completed",
                    "result_status": "success",
                    "database_identity_sha256": "database-content-1",
                },
            )
            reused = screening_capabilities.load_screen_cache(
                tmp, expected_key,
            )
            self.assertIsNotNone(reused)
            self.assertTrue(reused["cache_hit"])
            self.assertEqual(
                reused["cache_compatibility_mode"],
                "validated_legacy_key_without_database_identity",
            )
            self.assertEqual(reused["requested_cache_key"], expected_key)

            stale_payload_path = Path(tmp) / f"{legacy_key['key_sha256']}.json"
            stale_payload = json.loads(stale_payload_path.read_text())
            stale_payload["result"]["database_identity_sha256"] = (
                "different-database-content"
            )
            stale_payload_path.write_text(json.dumps(stale_payload))
            self.assertIsNone(
                screening_capabilities.load_screen_cache(tmp, expected_key)
            )

    def test_screen_cache_reuse_avoids_both_subprocesses_and_keeps_lineage(self):
        fasta = (PHI29_REFERENCE / "NC_011048.1.fasta").read_text()
        amr_output = (FIXTURES / "amrfinder_no_marker.tsv").read_text()
        pharokka_output = (FIXTURES / "pharokka_no_marker.gff").read_text()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "screen-cache"
            cases = [
                (
                    genome_database.execute_independent_sequence_screen,
                    screening_request(
                        "Phi29_AMR_VIRULENCE",
                        "amr_virulence_screen",
                        available_capability("amrfinder"),
                    ),
                    amr_output,
                    "amrfinder",
                ),
                (
                    genome_database.execute_independent_lifestyle_screen,
                    screening_request(
                        "Phi29_GENOMIC_LYSOGENY_MARKERS",
                        "lysogeny_mobile_element_screen",
                        available_capability("pharokka"),
                    ),
                    pharokka_output,
                    "pharokka",
                ),
            ]
            for executor, request, output_text, tool in cases:
                request["independent_sequence_screen"][
                    "screening_cache_dir"
                ] = str(cache_dir / tool)
                run_count = 0

                def fixture_run(command, **_kwargs):
                    nonlocal run_count
                    run_count += 1
                    if tool == "amrfinder":
                        output_path = Path(
                            command[command.index("--output") + 1]
                        )
                    else:
                        output_dir = Path(command[command.index("-o") + 1])
                        output_dir.mkdir(parents=True, exist_ok=True)
                        output_path = output_dir / "Phi29.gff"
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text(output_text, encoding="utf-8")
                    return genome_database.subprocess.CompletedProcess(
                        command, 0, stdout="", stderr=""
                    )

                with self.subTest(tool=tool), mock.patch.object(
                    genome_database.subprocess,
                    "run",
                    side_effect=fixture_run,
                ):
                    fresh = executor(
                        fasta, "NC_011048.1", request, root / f"{tool}-fresh"
                    )
                    reused = executor(
                        fasta, "NC_011048.1", request, root / f"{tool}-reused"
                    )

                self.assertEqual(run_count, 1)
                self.assertFalse(fresh["cache_hit"])
                self.assertTrue(fresh["subprocess_executed"])
                self.assertTrue(reused["cache_hit"])
                self.assertFalse(reused["subprocess_executed"])
                self.assertFalse(reused["executed"])
                self.assertEqual(reused["execution_mode"], "cache_reuse")
                self.assertEqual(reused["runtime_seconds"], 0.0)
                self.assertEqual(reused["summary"], fresh["summary"])
                self.assertEqual(
                    Path(reused["output_path"]).read_bytes(),
                    Path(fresh["output_path"]).read_bytes(),
                )
                self.assertTrue(reused["output_sha256"])
                self.assertTrue(reused["cache_artifact_materialized"])

    def test_catalog_reference_is_not_labelled_score_input_accession(self):
        identity = genome_database.resolve_accession(
            "Phi29",
            ["Phi29", "NC_011048.1"],
            [],
            candidate_identity_contract={
                "reported_input_accessions": [],
                "canonical_reference_accession": "NC_011048.1",
                "exact_delfi_input_identity_proven": False,
            },
        )
        self.assertEqual(
            identity["identity_basis"],
            "curated_ncbi_reference_catalog",
        )
        self.assertIsNone(identity["reported_input_accession"])
        self.assertEqual(
            identity["canonical_catalog_accession"], "NC_011048.1"
        )
        self.assertEqual(
            identity["resolved_retrieval_accession"], "NC_011048.1"
        )
        self.assertEqual(
            identity["evidence_identity_scope"],
            "canonical_reference_entity",
        )
        self.assertFalse(identity["exact_delfi_input_identity_proven"])

    def test_accession_version_mismatch_blocks_both_screens(self):
        fasta = ">NC_011048.2 wrong version\nACGT\n"
        for executor, leaf, capability_name, tool in (
            (
                genome_database.execute_independent_sequence_screen,
                "Phi29_AMR_VIRULENCE",
                "amr_virulence_screen",
                "amrfinder",
            ),
            (
                genome_database.execute_independent_lifestyle_screen,
                "Phi29_GENOMIC_LYSOGENY_MARKERS",
                "lysogeny_mobile_element_screen",
                "pharokka",
            ),
        ):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as tmp:
                result = executor(
                    fasta,
                    "NC_011048.1",
                    screening_request(
                        leaf, capability_name, available_capability(tool)
                    ),
                    Path(tmp),
                )
            self.assertEqual(
                result["result_status"], "accession_version_mismatch"
            )
            self.assertEqual(result["failure_class"], "identity")

    def test_reference_scope_is_preserved_and_screen_domains_do_not_leak(self):
        marker_action = {
            "source_type": "independent_genomic_marker_screen",
            "accession": "NC_011048.1",
            "finding": "Pharokka completed with no configured marker hits",
            "screening_result": {
                "executed": True,
                "status": "completed",
                "tool": "Pharokka/PHROGs",
                "tool_version": "1.7.3",
                "database": "/fixture/pharokka-db",
                "database_version": "1.4.0-v2",
                "database_date": "2023-08-23",
                "database_identity_sha256": "db-hash",
                "parameters": {"evalue": "1e-05"},
                "parser_schema_version": "parser-v1",
                "input_fasta_sha256": "fasta-hash",
                "output_sha256": "gff-hash",
                "returncode": 0,
                "summary": {"marker_count": 0, "markers": []},
                "negative_result_limitation": "Divergent genes are not excluded.",
            },
        }
        marker_lineage = [{
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "action_result_trace": [marker_action],
        }]
        marker_spec = {
            "claim_scope": "genomic_marker_screen",
            "claim_direction": "absence",
        }
        rows = compare_scores.independent_lifestyle_screen_evidence_rows(
            "Phi29",
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
            marker_lineage,
            marker_spec,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evidence_scope"], "canonical_reference_entity")
        self.assertFalse(rows[0]["exact_delfi_input_identity_proven"])
        self.assertEqual(
            rows[0]["canonical_reference_accession"], "NC_011048.1"
        )
        self.assertEqual(
            compare_scores.independent_lifestyle_screen_evidence_rows(
                "Phi29",
                "Phi29_LIFECYCLE_BEHAVIOUR",
                marker_lineage,
                {"claim_scope": "observed_lifecycle_behavior"},
            ),
            [],
        )
        applicable, reason = compare_scores.evidence_applicability_for_claim_spec(
            {"claim_scope": "observed_lifecycle_behavior"},
            rows[0],
            "independent_genomic_marker_screen",
        )
        self.assertFalse(applicable)
        self.assertIn("does_not_establish_observed_lifecycle", reason)

        amr_row = {
            "evidence_source_type": "independent_sequence_screen",
        }
        applicable, reason = compare_scores.evidence_applicability_for_claim_spec(
            {
                "claim_scope": "genomic_marker_screen",
                "semantic_domain": "lysogeny_lifestyle",
            },
            amr_row,
            "independent_sequence_screen",
        )
        self.assertFalse(applicable)
        self.assertEqual(
            reason, "amr_virulence_screen_does_not_validate_marker_screen"
        )
        applicable, reason = compare_scores.evidence_applicability_for_claim_spec(
            {
                "claim_scope": "genomic_marker_screen",
                "semantic_domain": "amr_virulence",
            },
            amr_row,
            "independent_sequence_screen",
        )
        self.assertTrue(applicable)
        self.assertEqual(reason, "marker_claim_compatible_external_evidence")

    def test_completed_pharokka_screen_creates_one_consumed_resolving_link(self):
        action = {
            "action_id": "phi29-pharokka-action",
            "action_type": "independent_genomic_marker_screen",
            "executor": "pharokka_phrogs_marker_executor",
            "source_type": "independent_genomic_marker_screen",
            "result_status": "completed",
            "accession": "NC_011048.1",
            "finding": "Pharokka completed with no configured marker hits",
            "screening_result": {
                "executed": True,
                "status": "completed",
                "tool": "Pharokka/PHROGs",
                "tool_version": "1.7.3",
                "database": "/fixture/pharokka-db",
                "database_version": "1.4.0-v2",
                "database_date": "2023-08-23",
                "database_identity_sha256": "db-hash",
                "parameters": {"evalue": "1e-05"},
                "parser_schema_version": "parser-v1",
                "input_fasta_sha256": "fasta-hash",
                "output_sha256": "gff-hash",
                "returncode": 0,
                "summary": {"marker_count": 0, "markers": []},
                "negative_result_limitation": "Divergent genes are not excluded.",
            },
        }
        query = {
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "primary_leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "candidate_id": "Phi29",
            "claim_type": "temperate_lifestyle_risk_absence",
            "evidence_domain": "lysogeny_lifestyle",
            "slot_id": "phi29-pharokka-slot",
            "logical_query_id": "phi29-pharokka-query",
            "backend_request_id": "phi29-pharokka-backend",
            "query_iteration": 1,
            "executed": True,
            "state": "executed",
            "scope": "current_run",
            "action_type": "authoritative_database_lookup",
            "action_result_trace": [action],
        }
        spec = {
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "parent_claim_id": "Phi29_GENOMIC_SAFETY_SCORE",
            "score_parent_family": "genomic_safety",
            "material_to_score_parent": True,
            "claim_type": "temperate_lifestyle_risk_absence",
            "semantic_domain": "lysogeny_lifestyle",
            "claim_scope": "genomic_marker_screen",
            "claim_direction": "absence",
            "reported_score_effect": "supports_reported_score",
            "required_evidence_source_types": [
                "authoritative_genome_annotation_database",
                "independent_genomic_marker_screen",
                "peer_reviewed_literature",
            ],
            "resolving_evidence_source_types": [
                "independent_genomic_marker_screen",
            ],
        }
        route = compare_scores.score_leaf_route(
            "Phi29",
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
            [],
            [query],
            {"target_confidence": 0.90, "queries_attempted": [query]},
            claim_spec_row=spec,
        )
        links = route["evidence_claim_links"]

        self.assertEqual(route["status"], "externally_supported")
        self.assertEqual(route["terminal_state"], "target_reached")
        self.assertEqual(len(links), 1)
        self.assertTrue(links[0]["consumed"])
        self.assertTrue(links[0]["resolving_source_contract_satisfied"])
        self.assertEqual(
            links[0]["durable_consumer"]["consumer_id"],
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
        )
        state = compare_scores.canonical_material_leaf_state(
            "Phi29_GENOMIC_LYSOGENY_MARKERS", route, 0.90
        )
        self.assertEqual(state["state"], "resolved_support")

    def test_fixture_diagnostic_covers_both_positive_and_negative_results(self):
        result = screening_capabilities.verify_deterministic_fixtures(
            FIXTURES
        )
        self.assertTrue(result["passed"])
        self.assertEqual(
            set(result["cases"]),
            {
                "amr_marker_detected",
                "amr_no_marker",
                "lysogeny_marker_detected",
                "lysogeny_no_marker",
            },
        )

    def test_pinned_deployment_manifests_match_the_diagnostic_contract(self):
        amrfinder_environment = (
            ROOT / "environments" / "amrfinderplus-4.2.7.yml"
        ).read_text()
        pharokka_environment = (
            ROOT / "environments" / "pharokka-1.7.3.yml"
        ).read_text()
        setup_guide = (
            ROOT / "docs" / "EXTERNAL_SCREENING_SETUP.md"
        ).read_text()

        self.assertIn("ncbi-amrfinderplus=4.2.7", amrfinder_environment)
        self.assertIn("pharokka=1.7.3", pharokka_environment)
        self.assertIn(
            "scripts/screening_capabilities.py diagnose", setup_guide
        )
        self.assertIn(
            screening_capabilities.PINNED_PHAROKKA_DATABASE_MD5,
            setup_guide,
        )
        self.assertIn(
            screening_capabilities.PINNED_PHAROKKA_DATABASE_VERSION,
            setup_guide,
        )

    def test_phi29_offline_requests_end_in_precise_capability_blockers(self):
        cases = (
            (
                "Phi29_AMR_VIRULENCE",
                "amr_virulence",
                "amr_virulence",
                "blocked_missing_sequence_screen_capability",
            ),
            (
                "Phi29_GENOMIC_LYSOGENY_MARKERS",
                "lifestyle_safety",
                "lysogeny_lifestyle",
                "blocked_missing_lysogeny_screen_capability",
            ),
        )
        for leaf, claim_type, domain, terminal in cases:
            request = {
                "candidate_id": "Phi29",
                "leaf_claim_id": leaf,
                "claim_type": claim_type,
                "semantic_domain": domain,
                "candidate_identity_terms": ["Phi29"],
                "independent_sequence_screen": {
                    "saved_reference_fixture_dir": str(PHI29_REFERENCE),
                    "capability_snapshot": (
                        screening_capabilities.discover_screening_capabilities({})
                    ),
                },
            }
            with self.subTest(leaf=leaf), tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                genome_database.requests,
                "get",
                side_effect=AssertionError("offline fixture must not use network"),
            ):
                result = genome_database.execute_database_request(
                    request, Path(tmp)
                )
            self.assertEqual(result["terminal_reason"], terminal)
            blocker = result["action_result_trace"][1]
            self.assertEqual(blocker["result_status"], "capability_blocker")
            self.assertEqual(blocker["failure_class"], "capability")
            self.assertTrue(
                blocker["screening_result"].get("setup_hint")
            )
            self.assertNotEqual(
                blocker["result_status"], "successful_zero_result"
            )

    def test_phi29_offline_genomic_safety_report_is_strict_and_consistent(self):
        fixture_root = ROOT / "tests" / "fixtures" / "phi29_lifecycle"
        with tempfile.TemporaryDirectory(
            prefix="phi29-external-screening-"
        ) as tmp:
            output_root = Path(tmp) / "outputs"
            command = [
                sys.executable,
                str(ROOT / "scripts" / "run_evidence_pipeline.py"),
                "--reports-dir",
                str(fixture_root / "reports"),
                "--outputs-dir",
                str(output_root),
                "--genome-reference-fixture-dir",
                str(fixture_root / "genome_reference"),
                "--offline-screening-only",
                "--ignore-manual-papers",
                "--disable-llm-judge",
                "--disable-llm-borderline-triage",
                "--verify-audit-integrity",
                "--strict-audit-integrity",
                "--report-detail",
                "summary",
                "--audit-workers",
                "1",
                "--targeted-fetch-workers",
                "1",
            ]
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = "0"
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
            self.assertEqual(completed.returncode, 2, completed.stdout)
            pointer = json.loads(
                (
                    output_root / "latest" / "draft" / "run_pointer.json"
                ).read_text()
            )
            run_dir = output_root / "runs" / pointer["run_id"]
            report = json.loads(
                (
                    run_dir / "reports"
                    / "ranking_validation_report.json"
                ).read_text()
            )
            completion = json.loads(
                (run_dir / "reports" / "run_completion.json").read_text()
            )
            markdown = (
                run_dir / "reports" / "ranking_validation_report.md"
            ).read_text()
            capabilities = json.loads(
                (
                    run_dir / "traces" / "screening_capabilities.json"
                ).read_text()
            )

        self.assertTrue(report["strict_verification_passed"])
        self.assertEqual(report["verifier_errors"], [])
        self.assertTrue(completion["integrity_valid"])
        self.assertEqual(completion["exit_status"], 2)
        leaves = {
            row["leaf_claim_id"]: row
            for row in (
                report["score_leaf_publication_gate"]
                ["canonical_material_leaf_ledger"]
            )
        }
        self.assertEqual(
            leaves["Phi29_LIFECYCLE_BEHAVIOUR"]["state"],
            "pending_automated_action",
        )
        self.assertEqual(
            leaves["Phi29_AMR_VIRULENCE"]["state"],
            "technical_blocker",
        )
        self.assertEqual(
            leaves["Phi29_GENOMIC_LYSOGENY_MARKERS"]["state"],
            "technical_blocker",
        )
        self.assertEqual(
            leaves["Phi29_AMR_VIRULENCE"]["terminal_state"],
            "blocked_missing_sequence_screen_capability",
        )
        self.assertEqual(
            leaves["Phi29_GENOMIC_LYSOGENY_MARKERS"]["terminal_state"],
            "blocked_missing_lysogeny_screen_capability",
        )
        parent = (
            report["ranked_phages"][0]["score_vs_literature_verdict"]
            ["score_parent_verdicts"]["Phi29_GENOMIC_SAFETY_SCORE"]
        )
        self.assertEqual(
            parent["direct_leaf_claim_ids"],
            [
                "Phi29_AMR_VIRULENCE",
                "Phi29_GENOMIC_LYSOGENY_MARKERS",
                "Phi29_LIFECYCLE_BEHAVIOUR",
            ],
        )
        self.assertEqual(
            parent["score_consistency_verdict"],
            "not_externally_verified",
        )
        self.assertEqual(
            parent["supported_claim_ids"],
            [],
        )
        self.assertIn(
            "`Phi29_GENOMIC_SAFETY_SCORE` is not yet established by "
            "independent evidence",
            markdown,
        )
        self.assertIn(
            "Phi29_GENOMIC_LYSOGENY_MARKERS: technical_blocker",
            markdown,
        )
        self.assertIn(
            "amrfinder_capability_pinned_executable_not_found",
            markdown,
        )
        self.assertIn(
            "pharokka_capability_pinned_executable_not_found",
            markdown,
        )
        self.assertIn(
                "Phi29_LIFECYCLE_BEHAVIOUR: pending_automated_action",
            markdown,
        )
        genomic_section = markdown.split(
            "## Genomic-Safety Audit", 1
        )[1].split("## Candidate Scientific Findings", 1)[0]
        self.assertNotIn("Phi29_GENOME_QUALITY", genomic_section)
        self.assertNotIn("Phi29_ANNOTATION_CONFIDENCE", genomic_section)
        self.assertEqual(
            capabilities["capabilities"]["amr_virulence_screen"]["state"],
            "unavailable_installable",
        )
        self.assertEqual(
            capabilities["capabilities"][
                "lysogeny_mobile_element_screen"
            ]["state"],
            "unavailable_installable",
        )
        self.assertEqual(
            report["llm_usage"]["totals"]["live_calls_attempted"], 0
        )


if __name__ == "__main__":
    unittest.main()
