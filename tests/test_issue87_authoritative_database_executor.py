import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import genome_database  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402
import claim_spec  # noqa: E402
import evidence_audit  # noqa: E402


class FakeResponse:
    def __init__(self, *, payload=None, text="", status_code=200):
        self._payload = payload or {}
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class Issue87AuthoritativeDatabaseExecutorTests(unittest.TestCase):
    def test_genomic_marker_screen_executor_is_not_candidate_specific(self):
        genbank = (
            "LOCUS       NC_003298              20 bp    DNA     linear   PHG\n"
            "DEFINITION  Enterobacteria phage T3 fixture.\n"
            "ACCESSION   NC_003298\n"
            "VERSION     NC_003298.1\n"
            "FEATURES             Location/Qualifiers\n"
            "     source          1..20\n"
            "ORIGIN\n"
            "        1 acgtacgtac gtacgtacgt\n"
            "//\n"
        )
        fasta = ">NC_003298.1 Enterobacteria phage T3 fixture\nACGTACGTACGTACGTACGT\n"
        screen_result = {
            "executed": True,
            "status": "completed",
            "result_status": "success",
            "summary": {"feature_count": 1, "marker_count": 0, "markers": []},
            "output_path": "/fixture/T3.gff",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "NC_003298.1.gb").write_text(genbank, encoding="utf-8")
            (root / "NC_003298.1.fasta").write_text(fasta, encoding="utf-8")
            request = {
                "candidate_id": "T3",
                "leaf_claim_id": "T3_GENOMIC_LYSOGENY_MARKERS",
                "claim_type": "temperate_lifestyle_risk",
                "semantic_domain": "lysogeny_lifestyle",
                "candidate_identity_terms": ["T3", "NC_003298.1"],
                "independent_sequence_screen": {
                    "saved_reference_fixture_dir": str(root),
                    "capability_snapshot": {
                        "capabilities": {
                            "lysogeny_mobile_element_screen": {
                                "available": True,
                            },
                        },
                    },
                },
            }
            with mock.patch.object(
                genome_database,
                "execute_independent_lifestyle_screen",
                return_value=screen_result,
            ):
                result = genome_database.execute_database_request(
                    request,
                    root / "artifacts",
                )

        self.assertEqual(
            result["terminal_reason"],
            "independent_genomic_marker_screen_completed",
        )
        screen_action = result["action_result_trace"][1]
        self.assertEqual(
            screen_action["action_type"],
            "independent_genomic_marker_screen",
        )
        self.assertEqual(screen_action["accession"], "NC_003298.1")

    def test_phi29_schema_children_have_source_aware_acquisition_contracts(self):
        payload = json.loads(
            (
                ROOT / "tests" / "fixtures" / "phi29_lifecycle"
                / "reports" / "Phi29_score.json"
            ).read_text(encoding="utf-8")
        )
        contract = claim_spec.extract_material_claim_specs(payload)
        children = {
            row["claim_id"]: row
            for row in contract["material_claim_specs"]
            if row.get("parent_claim_id") == "Phi29_GENOMIC_SAFETY_SCORE"
        }
        self.assertEqual(
            set(children),
            {
                "Phi29_AMR_VIRULENCE",
                "Phi29_GENOMIC_LYSOGENY_MARKERS",
                "Phi29_LIFECYCLE_BEHAVIOUR",
            },
        )
        self.assertEqual(
            children["Phi29_LIFECYCLE_BEHAVIOUR"][
                "required_evidence_source_types"
            ],
            ["peer_reviewed_literature"],
        )
        self.assertEqual(
            set(
                children["Phi29_GENOMIC_LYSOGENY_MARKERS"][
                    "required_evidence_source_types"
                ]
            ),
            {
                "authoritative_genome_annotation_database",
                "independent_genomic_marker_screen",
                "peer_reviewed_literature",
            },
        )
        self.assertEqual(
            set(
                children["Phi29_AMR_VIRULENCE"][
                    "required_evidence_source_types"
                ]
            ),
            {
                "authoritative_genome_annotation_database",
                "independent_sequence_screen",
            },
        )
        marker_queries = evidence_audit.schema_claim_queries(
            "Phi29", children["Phi29_GENOMIC_LYSOGENY_MARKERS"]
        )
        lifecycle_queries = evidence_audit.schema_claim_queries(
            "Phi29", children["Phi29_LIFECYCLE_BEHAVIOUR"]
        )
        self.assertIn("complete genome", marker_queries[0])
        self.assertIn("integrase", marker_queries[1])
        self.assertIn(
            '"lytic cycle"[Title/Abstract]',
            lifecycle_queries[0]["pubmed_query"],
        )
        self.assertNotEqual(marker_queries, lifecycle_queries)

    def test_full_audit_open_gaps_are_enriched_without_recreating_resolved_leaf(self):
        payload = json.loads(
            (
                ROOT / "tests" / "fixtures" / "phi29_lifecycle"
                / "reports" / "Phi29_score.json"
            ).read_text(encoding="utf-8")
        )
        open_request = {
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "status": "open",
        }

        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(
            "Phi29",
            payload,
            [open_request],
            materialize_absent=False,
        )

        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0]["required_evidence_source_types"],
            [
                "authoritative_genome_annotation_database",
                "independent_genomic_marker_screen",
                "peer_reviewed_literature",
            ],
        )
        self.assertNotIn(
            "Phi29_LIFECYCLE_BEHAVIOUR",
            {row["leaf_claim_id"] for row in requests},
        )

    def test_marker_route_schedules_independent_screen_after_annotation(self):
        query = {
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "primary_leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "candidate_id": "Phi29",
            "slot_id": "phi29-marker-slot",
            "logical_query_id": "phi29-marker-query",
            "backend_request_ids": ["phi29-marker-backend"],
            "query_iteration": 1,
            "executed": True,
            "state": "executed",
            "scope": "current_run",
            "action_type": "keyword_literature_search",
            "action_result_trace": [
                {
                    "source_type": "authoritative_genome_annotation_database",
                    "result_status": "success",
                },
                {
                    "source_type": "peer_reviewed_literature",
                    "result_status": "successful_zero_result",
                },
            ],
        }
        claim_spec_row = {
            "claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "claim_type": "temperate_lifestyle_risk",
            "semantic_domain": "lysogeny_lifestyle",
            "required_evidence_source_types": [
                "authoritative_genome_annotation_database",
                "independent_genomic_marker_screen",
                "peer_reviewed_literature",
            ],
            "resolving_evidence_source_types": [
                "authoritative_annotation",
                "exact_candidate_experiment",
                "peer_reviewed_full_text",
            ],
        }

        route = compare_scores.score_leaf_route(
            "Phi29",
            "Phi29_GENOMIC_LYSOGENY_MARKERS",
            [],
            [query],
            {"target_confidence": 0.90, "queries_attempted": [query]},
            claim_spec_row=claim_spec_row,
        )

        self.assertEqual(route["terminal_state"], "pending_replan")
        self.assertEqual(
            route["next_required_source_type"],
            "independent_genomic_marker_screen",
        )
        self.assertEqual(route["next_action"], "authoritative_database_lookup")

    def test_exact_accession_fetches_genbank_but_does_not_infer_absence(self):
        genbank = """LOCUS       TEST 100 bp DNA\nFEATURES             Location/Qualifiers\n     CDS             1..99\n                     /product=\"integrase\"\nORIGIN\n//\n"""
        request = {
            "candidate_id": "T7",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "candidate_identity_terms": ["NC_001604.1"],
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.requests,
            "get",
            return_value=FakeResponse(text=genbank),
        ) as get:
            result = genome_database.execute_database_request(request, Path(tmp))

        self.assertEqual(get.call_count, 1)
        self.assertEqual(result["artifact"]["accession"], "NC_001604.1")
        self.assertEqual(
            result["terminal_reason"],
            "blocked_missing_sequence_screen_capability",
        )
        self.assertEqual(
            result["artifact"]["terminal_detail"],
            "amrfinder_capability_pinned_executable_not_found",
        )
        self.assertEqual(
            result["action_result_trace"][0]["source_type"],
            "authoritative_genome_annotation_database",
        )
        self.assertEqual(result["artifact"]["safety_conclusion"], "not_inferred_from_annotation_absence")

    def test_canonical_reference_name_fetches_mapped_refseq_without_ambiguous_search(self):
        genbank = """LOCUS       TEST 100 bp DNA
FEATURES             Location/Qualifiers
     CDS             1..99
                     /product="capsid protein"
ORIGIN
//
"""
        request = {
            "candidate_id": "T7",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_identity_terms": ["T7"],
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.requests,
            "get",
            return_value=FakeResponse(text=genbank),
        ) as get:
            result = genome_database.execute_database_request(request, Path(tmp))

        self.assertEqual(get.call_count, 1)
        self.assertEqual(result["artifact"]["accession"], "NC_001604.1")
        identity = result["artifact"]["identity_resolution"]
        self.assertEqual(identity["status"], "resolved_canonical_reference_accession")
        self.assertEqual(identity["identity_basis"], "curated_ncbi_reference_catalog")
        self.assertEqual(
            identity["reference_identity"]["identity_scope"],
            "canonical_reference_entity",
        )
        self.assertIn("does not prove", identity["reference_identity"]["scope_limitation"])

    def test_configured_independent_screen_fetches_fasta_and_records_hashes(self):
        genbank = """LOCUS       TEST 100 bp DNA
FEATURES             Location/Qualifiers
     CDS             1..99
                     /product="capsid protein"
ORIGIN
//
"""
        fasta = ">NC_001604.1\nACGTACGT\n"
        request = {
            "candidate_id": "T7",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "candidate_identity_terms": ["NC_001604.1"],
            "independent_sequence_screen": {
                "capability_snapshot": {
                    "capabilities": {
                        "amr_virulence_screen": {
                            "available": True,
                            "state": "available_executable",
                            "executable": sys.executable,
                            "tool_version": "4.2.7",
                            "database": {
                                "path": "/fixture/amrfinder-db",
                                "version": "fixture-db",
                                "release_date": "2026-01-01",
                                "identity_sha256": "fixture-db-hash",
                            },
                        },
                    },
                },
            },
        }
        fixture_output = (
            ROOT / "tests" / "fixtures" / "external_screening"
            / "amrfinder_no_marker.tsv"
        ).read_text(encoding="utf-8")
        completed = genome_database.subprocess.CompletedProcess(
            [sys.executable], 0, stdout=fixture_output, stderr=""
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.requests, "get", side_effect=[
                FakeResponse(text=genbank), FakeResponse(text=fasta),
            ]
        ) as get, mock.patch.object(
            genome_database.subprocess, "run", return_value=completed
        ):
            result = genome_database.execute_database_request(request, Path(tmp))

        self.assertEqual(get.call_count, 2)
        self.assertEqual(result["terminal_reason"], "independent_sequence_screen_completed")
        screen = result["artifact"]["independent_sequence_screen"]
        self.assertTrue(screen["executed"])
        self.assertEqual(screen["status"], "completed")
        self.assertTrue(screen["input_fasta_sha256"])
        self.assertEqual(result["action_result_trace"][1]["source_type"], "independent_sequence_screen")

    def test_completed_canonical_accession_screen_materializes_a_resolving_evidence_row(self):
        lineage = [{
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "action_result_trace": [{
                "source_type": "independent_sequence_screen",
                "identity_status": "resolved_explicit_accession",
                "accession": "NC_001604.1",
                "finding": "AMRFinderPlus completed with no AMR or virulence marker hits",
                "screening_result": {
                    "executed": True,
                    "status": "completed",
                    "tool": "NCBI AMRFinderPlus",
                    "input_fasta_sha256": "fasta-hash",
                    "output_sha256": "output-hash",
                    "returncode": 0,
                    "summary": {"amr_hit_count": 0, "virulence_hit_count": 0},
                },
            }],
        }]

        rows = compare_scores.independent_sequence_screen_evidence_rows(
            "T7", "T7_AMR_VIRULENCE", lineage
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evidence_source_type"], "independent_sequence_screen")
        self.assertEqual(rows[0]["identity_tier"], "canonical_reference_entity")
        self.assertFalse(rows[0]["exact_delfi_input_identity_proven"])
        self.assertEqual(rows[0]["canonical_reference_accession"], "NC_001604.1")
        self.assertEqual(rows[0]["verdict"], "directly_supported")

    def test_completed_exact_accession_screen_can_resolve_its_amr_leaf(self):
        query = {
            "claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "claim_type": "amr_virulence",
            "slot_id": "screen-slot",
            "logical_query_id": "screen-query",
            "backend_request_id": "screen-backend",
            "query_iteration": 1,
            "executed": True,
            "state": "executed",
            "scope": "current_run",
            "action_type": "authoritative_database_lookup",
            "action_result_trace": [{
                "source_type": "independent_sequence_screen",
                "identity_status": "resolved_explicit_accession",
                "accession": "NC_001604.1",
                "finding": "AMRFinderPlus completed with no AMR or virulence marker hits",
                "screening_result": {
                    "executed": True,
                    "status": "completed",
                    "tool": "NCBI AMRFinderPlus",
                    "input_fasta_sha256": "fasta-hash",
                    "output_sha256": "output-hash",
                    "returncode": 0,
                    "summary": {"amr_hit_count": 0, "virulence_hit_count": 0},
                },
            }],
        }
        ledger = {"target_confidence": 0.90, "queries_attempted": [query]}
        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", [], [query], ledger
        )
        verdict = compare_scores.score_vs_literature_verdict(
            "T7", {"T7_AMR_VIRULENCE": route}, 0.90
        )

        self.assertEqual(route["status"], "externally_supported")
        self.assertTrue(route["external_validation_achieved"])
        self.assertEqual(verdict["external_validation_confidence"], 0.95)
        self.assertTrue(verdict["classification_target_achieved"])

    def test_ambiguous_nonreference_search_retains_ambiguity_and_never_fetches_a_genome(self):
        responses = [
            FakeResponse(payload={"esearchresult": {"idlist": ["1", "2"]}}),
            FakeResponse(payload={"result": {
                "1": {"accessionversion": "NC_000001.1"},
                "2": {"accessionversion": "NC_000002.1"},
            }}),
        ]
        request = {
            "candidate_id": "T7-like",
            "leaf_claim_id": "T7-like_AMR_VIRULENCE",
            "candidate_identity_terms": ["T7-like"],
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.requests, "get", side_effect=responses
        ) as get:
            result = genome_database.execute_database_request(request, Path(tmp))

        self.assertEqual(get.call_count, 2)
        self.assertIsNone(result["artifact"]["accession"])
        self.assertEqual(result["terminal_reason"], "blocked_exact_accession_required")
        self.assertEqual(
            result["artifact"]["identity_resolution"]["status"],
            "ambiguous_search_accessions",
        )

    def test_reference_mapping_rejects_derivatives_and_conflicting_canonical_names(self):
        self.assertIsNone(
            genome_database.reference_identity.canonical_reference_identity(
                "T7-like",
                ["T7-like"],
            )
        )
        self.assertIsNone(
            genome_database.reference_identity.canonical_reference_identity(
                "T7",
                ["T7", "T3"],
            )
        )

    def test_lambda_lysogen_host_phenotype_is_not_a_lifestyle_marker(self):
        genbank = """LOCUS       TEST 100 bp DNA
FEATURES             Location/Qualifiers
     CDS             1..99
                     /function="growth on lambda lysogens"
ORIGIN
//
"""
        summary = genome_database.parse_genbank_annotations(genbank)
        self.assertEqual(
            summary["annotation_term_hits"]["lifestyle_marker_annotations"],
            [],
        )

    def test_database_job_is_registered_as_an_executed_canonical_slot(self):
        base_request = run_evidence_pipeline.annotate_request_fetchability(
            "T7",
            {
                "claim_id": "T7_AMR_VIRULENCE",
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "claim_type": "amr_virulence",
                "priority": "high",
                "candidate_id": "T7",
                "candidate_identity_terms": ["NC_001604.1"],
            },
        )
        request = run_evidence_pipeline.database_request_for_execution(base_request, 1, run_id="run-87")
        query = request["suggested_queries"][0]
        plan = {
            "samples": [{"sample": "T7", "database_requests": [request]}],
            "query_deduplication": {"query_slot_records": [{
                "slot_id": query["slot_id"],
                "state": "generated",
            }]},
        }
        fake_result = {
            "artifact_path": "/tmp/mock-genbank.json",
            "backend_requests": [{"backend_request_id": "ncbi-87", "backend_call_id": "ncbi-87"}],
            "action_result_trace": [{
                "action_type": "authoritative_database_lookup",
                "source_type": "authoritative_genome_annotation_database",
            }],
            "records_found": 1,
            "terminal_reason": "terminal_unresolved",
        }
        args = SimpleNamespace(skip_fetch=False, outputs_dir=None, current_run_id="run-87")
        with tempfile.TemporaryDirectory() as tmp:
            args.outputs_dir = tmp
            with mock.patch.object(
                run_evidence_pipeline.genome_database,
                "execute_database_request",
                return_value=fake_result,
            ):
                phase = run_evidence_pipeline.run_targeted_fetch_phase(args, plan, {}, iteration=1)
            manifest = json.loads((Path(tmp) / "fetch_attempt_manifest.json").read_text(encoding="utf-8"))

        self.assertFalse(phase["skipped"])
        self.assertEqual(phase["database_completed_count"], 1)
        attempt = manifest["attempts"][0]
        self.assertTrue(attempt["executed"])
        self.assertEqual(attempt["required_route"], "external_database_route")
        self.assertEqual(attempt["stop_reason"], "terminal_unresolved")
        self.assertEqual(attempt["source_types_attempted"], ["authoritative_genome_annotation_database"])

    def test_missing_sequence_screen_is_truthful_terminal_capability_blocker(self):
        database_query = {
            "claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "claim_type": "amr_virulence",
            "slot_id": "t7-db",
            "logical_query_id": "logical-t7-db",
            "backend_request_id": "ncbi-t7-db",
            "query_iteration": 1,
            "executed": True,
            "state": "executed",
            "action_type": "authoritative_database_lookup",
            "action_result_trace": [{
                "action_type": "independent_sequence_screen",
                "source_type": "authoritative_genome_annotation_database",
                "result_status": "capability_blocker",
                "terminal_reason": "blocked_missing_sequence_screen_capability",
                "terminal_detail": "no_independent_sequence_screen_executor_configured",
                "safety_conclusion": "not_inferred_without_completed_independent_screen",
            }],
        }
        literature_query = {
            "claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "claim_type": "amr_virulence",
            "slot_id": "t7-literature",
            "logical_query_id": "logical-t7-literature",
            "backend_request_id": "pubmed-t7",
            "query_iteration": 1,
            "executed": True,
            "state": "executed",
            "action_type": "keyword_literature_search",
            "stop_reason": "literature_route_exhausted",
        }
        ledger = {"queries_attempted": [database_query, literature_query]}
        lineage = compare_scores.typed_score_query_lineage(
            "T7", ledger, ledger["queries_attempted"], include_nonexecuted=True
        )

        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", [], lineage, ledger
        )

        self.assertEqual(route["status"], "unresolved")
        self.assertEqual(
            route["terminal_state"],
            "blocked_missing_sequence_screen_capability",
        )
        self.assertTrue(route["leaf_audits_terminal"])
        self.assertFalse(route["external_validation_achieved"])
        self.assertFalse(route["more_fetching_can_help"])
        self.assertEqual(
            compare_scores.canonical_material_leaf_state(
                "T7_AMR_VIRULENCE", route, 0.90
            )["state"],
            "technical_blocker",
        )

    def test_strict_verifier_only_accepts_documented_sequence_screen_boundary(self):
        ledger = {
            "queries_attempted": [{
                "action_type": "authoritative_database_lookup",
                "action_result_trace": [{
                    "terminal_reason": "terminal_evidence_insufficient",
                    "terminal_detail": "independent_sequence_screen_executor_not_configured",
                    "safety_conclusion": "not_inferred_from_annotation_absence",
                }],
            }],
        }

        self.assertTrue(
            verify_audit_integrity.independent_sequence_screen_capability_boundary(ledger)
        )
        ledger["queries_attempted"][0]["action_result_trace"][0].pop("safety_conclusion")
        self.assertFalse(
            verify_audit_integrity.independent_sequence_screen_capability_boundary(ledger)
        )

    def test_strict_verifier_accepts_explicit_sequence_screen_capability_blocker(self):
        ledger = {
            "queries_attempted": [{
                "action_type": "authoritative_database_lookup",
                "action_result_trace": [{
                    "action_type": "independent_sequence_screen",
                    "result_status": "capability_blocker",
                    "terminal_reason": "blocked_missing_sequence_screen_capability",
                    "safety_conclusion": "not_inferred_without_completed_independent_screen",
                }],
            }],
        }

        self.assertTrue(
            verify_audit_integrity.independent_sequence_screen_capability_boundary(
                ledger
            )
        )

    def test_authoritative_zero_result_is_distinct_from_timeout_and_malformed_payload(self):
        request = {
            "candidate_id": "T7",
            "leaf_claim_id": "T7_GENOMIC_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "candidate_identity_terms": ["NC_001604.1"],
        }
        cases = [
            (
                FakeResponse(text=""),
                "successful_zero_result",
                "terminal_unresolved",
            ),
            (
                genome_database.requests.Timeout("bounded timeout"),
                "timeout",
                "blocked_authoritative_backend",
            ),
            (
                FakeResponse(text="<html>backend error</html>"),
                "malformed_payload",
                "blocked_authoritative_backend",
            ),
        ]
        for response_or_error, expected_status, expected_terminal in cases:
            with self.subTest(expected_status=expected_status), tempfile.TemporaryDirectory() as tmp:
                effect = (
                    {"side_effect": response_or_error}
                    if isinstance(response_or_error, Exception)
                    else {"return_value": response_or_error}
                )
                with mock.patch.object(
                    genome_database.requests,
                    "get",
                    **effect,
                ):
                    result = genome_database.execute_database_request(
                        request, Path(tmp)
                    )
            backend = result["backend_requests"][-1]
            self.assertEqual(backend["result_status"], expected_status)
            self.assertEqual(result["terminal_reason"], expected_terminal)
            self.assertEqual(result["records_found"], 0)

    def test_saved_reference_fixture_is_offline_and_reference_level(self):
        fixture_dir = (
            ROOT / "tests" / "fixtures" / "phi29_lifecycle"
            / "genome_reference"
        )
        request = {
            "candidate_id": "Phi29",
            "leaf_claim_id": "Phi29_GENOMIC_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "semantic_domain": "lysogeny_lifestyle",
            "candidate_identity_terms": ["Phi29"],
            "independent_sequence_screen": {
                "saved_reference_fixture_dir": str(fixture_dir),
            },
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            genome_database.requests,
            "get",
            side_effect=AssertionError("offline fixture must not use the network"),
        ):
            result = genome_database.execute_database_request(
                request, Path(tmp)
            )

        self.assertEqual(result["records_found"], 1)
        self.assertEqual(
            result["terminal_reason"],
            "blocked_missing_lysogeny_screen_capability",
        )
        action = result["action_result_trace"][0]
        self.assertEqual(action["result_status"], "success")
        self.assertIn("saved NCBI", action["authoritative_source"])
        self.assertFalse(
            result["artifact"]["identity_resolution"]["reference_identity"].get(
                "proves_exact_delfi_input", False
            )
        )

    def test_database_and_screen_subactions_share_the_canonical_action_ledger(self):
        final = {
            "ranked_phages": [{
                "phage_id": "Phi29",
                "external_evidence_route": {"leaf_routes": {}},
            }],
            "query_budget_accounting": {
                "query_slot_records": [{
                    "slot_id": "phi29-amr-slot",
                    "candidate_id": "Phi29",
                    "primary_leaf_claim_id": "Phi29_AMR_VIRULENCE",
                    "action_result_trace": [{
                        "action_id": "phi29-screen-action",
                        "action_type": "independent_sequence_screen",
                        "source_type": "independent_sequence_screen",
                        "status": "capability_blocker",
                        "result_status": "capability_blocker",
                        "terminal_reason": "blocked_missing_sequence_screen_capability",
                    }],
                }],
            },
        }

        ledger = compare_scores.build_operation_execution_ledger(final)
        action = next(
            row for row in ledger["scientific_actions"]
            if row["action_id"] == "phi29-screen-action"
        )
        self.assertEqual(
            action["declared_consumer"]["consumer_id"],
            "Phi29_AMR_VIRULENCE",
        )
        self.assertTrue(action["terminal"])
        self.assertFalse(action["executed"])
        self.assertEqual(action["terminal_state"], "capability_blocker")


if __name__ == "__main__":
    unittest.main()
