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
            "terminal_unresolved",
        )
        self.assertEqual(
            result["artifact"]["terminal_detail"],
            "independent_sequence_screen_executor_not_configured",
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
            "independent_sequence_screen": {"amrfinder_executable": sys.executable},
        }
        completed = genome_database.subprocess.CompletedProcess(
            [sys.executable], 0, stdout="Element type\n", stderr=""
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

    def test_missing_sequence_screen_does_not_stop_literature_replanning(self):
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
                "source_type": "authoritative_genome_annotation_database",
                "terminal_reason": "terminal_unresolved",
                "terminal_detail": "independent_sequence_screen_executor_not_configured",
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
        self.assertEqual(route["terminal_state"], "pending_replan")
        self.assertFalse(route["leaf_audits_terminal"])
        self.assertFalse(route["external_validation_achieved"])
        self.assertTrue(route["more_fetching_can_help"])

    def test_strict_verifier_only_accepts_documented_sequence_screen_boundary(self):
        ledger = {
            "queries_attempted": [{
                "action_type": "authoritative_database_lookup",
                "action_result_trace": [{
                    "terminal_reason": "terminal_unresolved",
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


if __name__ == "__main__":
    unittest.main()
