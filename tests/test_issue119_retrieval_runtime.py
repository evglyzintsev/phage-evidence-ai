import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import benchmark_issue119_scaling  # noqa: E402
import fetch_papers  # noqa: E402
import genome_database  # noqa: E402
import run_evidence_pipeline  # noqa: E402
from tests.test_run_evidence_pipeline import RunEvidencePipelineTests  # noqa: E402


class Issue119RetrievalRuntimeTests(unittest.TestCase):
    def test_runtime_route_ledger_reconciles_and_reads_all_iteration_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            fetch_dir = outputs / "targeted_fetch_metadata"
            screen_dir = outputs / "targeted_genome_database_metadata"
            fetch_dir.mkdir()
            screen_dir.mkdir()
            for iteration in (1, 2):
                (fetch_dir / f"T7_iter{iteration}.json").write_text(json.dumps({
                    "fetch_log": [{
                        "database": "PubMed", "executed": True,
                        "elapsed_seconds": 0.2, "result_count": 2,
                        "new_identity_survivors": 1,
                        "new_directness_survivors": 1,
                    }],
                    "fulltext_retrieval": {
                        "elapsed_seconds": 0.1,
                        "retrieval_requests": 1,
                        "obtained": 1,
                    },
                }), encoding="utf-8")
            (screen_dir / "T7_screen_genome_database.json").write_text(json.dumps({
                "independent_sequence_screen": {
                    "tool": "Pharokka/PHROGs", "executed": True,
                    "result_status": "success", "runtime_seconds": 1.5,
                    "subprocess_executed": True,
                },
            }), encoding="utf-8")
            ledger = run_evidence_pipeline.build_runtime_route_ledger(
                outputs,
                {
                    "run_id": "run-test", "status": "completed",
                    "elapsed_seconds": 10.0, "phases": {},
                    "llm_attempt_ledger": {"events": [{
                        "stage": "final_evidence_judge",
                        "elapsed_seconds": 2.0,
                        "scientific_judgment_accepted": True,
                        "durable_consumer": "link-1",
                    }]},
                },
                [{"stage": "targeted_fetch", "seconds": 4.0}],
            )
        pubmed = ledger["routes"]["literature_backends"]["PubMed"]
        self.assertEqual(pubmed["call_count"], 2)
        self.assertEqual(pubmed["raw_result_yield"], 4)
        self.assertEqual(
            ledger["routes"]["direct_genome_screens"]
            ["Pharokka/PHROGs"]["fresh_subprocess_executions"],
            1,
        )
        self.assertTrue(ledger["reconciliation"]["within_tolerance"])
        self.assertEqual(ledger["reconciliation"]["difference_seconds"], 0.0)

    def test_backend_circuit_breaker_requires_distinct_zero_yield_and_alternate_yield(self):
        states = {}
        leaf = "T7_LIFECYCLE_BEHAVIOUR"
        for index in (1, 2):
            fetch_papers.record_backend_circuit_observation(states, {
                "database": "Europe PMC", "leaf_claim_id": leaf,
                "executed": True, "normalized_query_hash": f"epmc-{index}",
                "result_count": 0, "new_identity_survivors": 0,
                "new_directness_survivors": 0,
            })
            fetch_papers.record_backend_circuit_observation(states, {
                "database": "PubMed", "leaf_claim_id": leaf,
                "executed": True, "normalized_query_hash": f"pubmed-{index}",
                "result_count": 1, "new_identity_survivors": 1,
                "new_directness_survivors": 1,
            })
        fetch_papers.evaluate_backend_circuit_breakers(states, leaf)
        epmc = fetch_papers.backend_circuit_state(states, leaf, "Europe PMC")
        self.assertTrue(epmc["open"])
        self.assertIn("fulltext_lookup", epmc["remaining_lookup_routes"])
        self.assertFalse(fetch_papers.backend_circuit_state(states, leaf, "PubMed")["open"])

    def test_backend_failure_does_not_open_zero_yield_circuit(self):
        states = {}
        leaf = "T7_LIFECYCLE_BEHAVIOUR"
        for index in (1, 2):
            fetch_papers.record_backend_circuit_observation(states, {
                "database": "Europe PMC", "leaf_claim_id": leaf,
                "executed": True, "normalized_query_hash": f"failed-{index}",
                "result_count": 0, "new_directness_survivors": 0,
                "status": "search_failed", "error": "malformed query",
            })
            fetch_papers.record_backend_circuit_observation(states, {
                "database": "PubMed", "leaf_claim_id": leaf,
                "executed": True, "normalized_query_hash": f"usable-{index}",
                "result_count": 1, "new_directness_survivors": 1,
            })
        fetch_papers.evaluate_backend_circuit_breakers(states, leaf)
        self.assertFalse(fetch_papers.backend_circuit_state(states, leaf, "Europe PMC")["open"])

    def record(self, title="Exact bacteriophage NovelX lifecycle", abstract=""):
        return {
            "title": title,
            "abstract": abstract,
            "database": "PubMed",
            "evidence_scope": "sample_specific",
            "triggered_by_claim_type": "temperate_lifestyle_risk_absence",
            "claim_roles": ["temperate_or_transduction_risk_context"],
            "expected_confidence_gain": 0.05,
            "pdf_required": True,
        }

    def test_directness_vocabulary_covers_issue_terms(self):
        term_groups = (
            fetch_papers.LIFESTYLE_DIRECTNESS_TERMS,
            fetch_papers.TRANSDUCTION_DIRECTNESS_TERMS,
            fetch_papers.AMR_VIRULENCE_DIRECTNESS_TERMS,
        )
        required = {
            "strictly lytic", "obligately lytic", "virulent phage", "no known lysogenic cycle",
            "carrier state", "pseudolysogeny", "generalized transduction",
            "specialized transduction", "host dna packaging", "packaging error",
            "transducing particle", "gene mobilization", "resistance determinant",
            "pathogenicity determinant", "undesirable gene",
        }
        self.assertTrue(required.issubset(set().union(*map(set, term_groups))))

    def test_ambiguous_candidate_survives_for_judgment(self):
        record = self.record(
            title="Lifecycle analysis of a coliphage",
            abstract="Bacteriophage NovelX was described as strictly lytic.",
        )
        with patch.object(fetch_papers, "get_phage_aliases", return_value=["NovelX", "bacteriophage NovelX"]):
            screen = fetch_papers.pre_pdf_screen_record(record, "NovelX")
        self.assertTrue(screen["metadata_identity_pass"])
        self.assertFalse(screen["exact_identity_pass"])
        self.assertTrue(screen["llm_judgment_candidate"])
        self.assertEqual(screen["candidate_identity_tier"], "ambiguous_exact_candidate")

    def test_fulltext_routes_are_typed_capped_and_cached(self):
        record = self.record(abstract="NovelX requires full-text inspection for lysogeny.")
        urls = [
            "https://example.org/a.pdf",
            "https://example.org/b.pdf",
            "https://example.org/c.pdf",
            "https://publisher.example/article/landing",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            auto = Path(tmp) / "auto"
            cache = Path(tmp) / "cache"
            with (
                patch.object(fetch_papers, "AUTO_DIR", auto),
                patch.object(fetch_papers, "PAPERS_CACHE_DIR", cache),
                patch.object(fetch_papers, "fetch_pmc_fulltext", return_value=(None, "no PMCID")),
                patch.object(fetch_papers, "extract_pdf_urls_from_europe_pmc", return_value=urls),
                patch.object(fetch_papers, "query_unpaywall_locations", return_value=[]),
                patch.object(fetch_papers, "query_openalex_locations", return_value=[]),
                patch.object(fetch_papers, "download_pdf", return_value=(False, "HTTP 404")) as download,
            ):
                fetch_papers.ensure_dirs(auto)
                first = fetch_papers.try_download_for_record(dict(record), {"id": "raw"}, 1)
                second = fetch_papers.try_download_for_record(dict(record), {"id": "raw"}, 1)
        self.assertEqual(download.call_count, 3)
        self.assertLessEqual(first["fulltext_route_metrics"]["routes_attempted"], 3)
        self.assertEqual(second["fulltext_route_metrics"]["retrieval_requests"], 0)
        self.assertGreaterEqual(second["fulltext_route_metrics"]["duplicate_requests_avoided"], 3)
        self.assertTrue(all(row.get("route_type") == "pdf" for row in first["download_attempts"]))

    def test_record_level_fulltext_work_is_concurrent(self):
        records = []
        for index in range(4):
            record = self.record(title=f"Exact bacteriophage NovelX lifecycle {index}")
            record["pre_pdf_screen"] = {"selected_for_expensive_fulltext": True}
            record["_record_index"] = index + 1
            records.append(record)

        def slow_success(record, _raw, _index):
            time.sleep(0.04)
            record["full_text_downloaded"] = True
            record["full_text_kind"] = "structured_text"
            record["fulltext_route_metrics"] = {"retrieval_requests": 1, "routes_attempted": 1}
            return record

        counters = fetch_papers.new_pre_pdf_counters()
        started = time.perf_counter()
        with patch.object(fetch_papers, "try_download_for_record", side_effect=slow_success):
            metrics = fetch_papers.retrieve_fulltexts_concurrently(records, "NovelX", {}, counters, max_workers=4)
        elapsed = time.perf_counter() - started
        self.assertEqual(metrics["workers"], 4)
        self.assertEqual(metrics["obtained"], 4)
        self.assertLess(elapsed, 0.13)
        self.assertEqual(metrics["policy"], "abstract_first_material_ambiguity_only")

    def test_missing_amrfinder_does_not_block_lifestyle_or_transduction(self):
        annotation = {
            "feature_count": 2,
            "annotation_term_hits": {
                "amr_or_virulence_annotations": [],
                "lifestyle_marker_annotations": ["integrase"],
                "transduction_related_annotations": ["mobilization"],
            },
            "annotation_excerpt_hash": "hash",
        }
        for semantic_domain, claim_type in (
            ("lysogeny_lifestyle", "temperate_lifestyle_risk"),
            ("transduction_safety", "transduction_safety"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                with (
                    patch.object(genome_database, "resolve_accession", return_value={"status": "resolved", "accession": "NC_000001.1"}),
                    patch.object(genome_database, "_ncbi_text", return_value="FEATURES\nORIGIN\n"),
                    patch.object(genome_database, "parse_genbank_annotations", return_value=annotation),
                ):
                    result = genome_database.execute_database_request({
                        "candidate_id": "NovelX",
                        "claim_id": "NovelX_LEAF",
                        "leaf_claim_id": "NovelX_LEAF",
                        "claim_type": claim_type,
                        "semantic_domain": semantic_domain,
                    }, Path(tmp))
            self.assertEqual(result["terminal_reason"], "authoritative_annotation_retrieved")
            self.assertNotIn("amrfinder", result["artifact"]["terminal_detail"])

    def test_positive_authoritative_annotation_becomes_resolving_evidence(self):
        lineage = [{
            "claim_type": "temperate_lifestyle_risk_absence",
            "action_result_trace": [{
                "source_type": "authoritative_genome_annotation_database",
                "accession": "NC_000001.1",
                "annotation_summary": {
                    "annotation_term_hits": {
                        "lifestyle_marker_annotations": ["integrase"],
                    },
                },
            }],
        }]
        rows = compare_scores.authoritative_annotation_evidence_rows(
            "NovelX",
            "NovelX_LIFESTYLE",
            lineage,
            claim_spec_row={
                "semantic_domain": "lysogeny_lifestyle",
                "claim_direction": "absence",
            },
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["effect_direction"], "contradicts")
        self.assertEqual(rows[0]["verdict"], "contradicted")
        self.assertEqual(rows[0]["canonical_reference_accession"], "NC_000001.1")
        self.assertFalse(rows[0]["exact_delfi_input_identity_proven"])

    def test_pairwise_search_scales_linearly_after_candidate_audits(self):
        phages = [
            {
                "phage_id": f"P{index}",
                "genomic_safety_score": 1.0 - index * 0.01,
                "red_flag_count": 0,
                "raw_fields": {},
                "literature_evidence_items": [],
            }
            for index in range(10)
        ]
        comparison = {
            "reported_relation": "higher",
            "validated_relation": compare_scores.OPERATIONAL_SOFT_TIE,
            "pairwise_validation_status": "soft_tie_not_strong_order",
            "explanation": "no separator",
            "confidence_in_exact_order": 0.0,
            "confidence_in_soft_tie": 0.6,
            "ranking_relation_confidence": 0.6,
        }
        with patch.object(compare_scores, "compare_pair", return_value=comparison):
            matrix = compare_scores.build_pairwise_ranking_matrix(phages, [])
        eligible = [row for row in matrix if row["dedicated_search_eligible"]]
        self.assertEqual(len(matrix), 45)
        self.assertLessEqual(len(eligible), 9)
        self.assertTrue(all(row["candidate_audits_completed_first"] for row in matrix))

    def test_verification_sidecar_records_single_pass_without_report_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            report = outputs / "ranking_validation_report.json"
            markdown = outputs / "ranking_validation_report.md"
            report.write_text(json.dumps({"canonical": True}), encoding="utf-8")
            markdown.write_text("canonical\n", encoding="utf-8")
            before = report.read_bytes()
            sidecar = run_evidence_pipeline.write_verification_sidecar(
                outputs,
                {"passed": True, "strict": True, "skipped": False, "error_count": 0, "errors": []},
                report_generation_count=1,
                verifier_count=1,
            )
            after = report.read_bytes()
        self.assertEqual(before, after)
        self.assertEqual(sidecar["report_generation_count"], 1)
        self.assertEqual(sidecar["verifier_count"], 1)
        self.assertFalse(sidecar["canonical_report_regenerated_after_verification"])

    def test_strict_pipeline_generates_and_verifies_once(self):
        helper = RunEvidencePipelineTests()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            outputs = base / "outputs"
            reports.mkdir()
            score = reports / "NovelX_score.json"
            score.write_text(json.dumps(helper.score_payload("NovelX", 1.0)), encoding="utf-8")
            args = helper.make_args(
                reports,
                outputs,
                skip_fetch=True,
                verify_audit_integrity=True,
                strict_audit_integrity=True,
            )
            counts = {"report": 0, "verifier": 0}

            def generate(outputs_dir, **_kwargs):
                counts["report"] += 1
                Path(outputs_dir, "ranking_validation_report.json").write_text("{}", encoding="utf-8")
                Path(outputs_dir, "ranking_validation_report.md").write_text("report\n", encoding="utf-8")

            def verify(_args):
                counts["verifier"] += 1
                return {"skipped": False, "strict": True, "passed": True, "error_count": 0, "errors": []}

            with (
                patch.object(run_evidence_pipeline.evidence_audit, "run_audit", return_value={}),
                patch.object(run_evidence_pipeline.compare_scores, "generate_report", side_effect=generate),
                patch.object(run_evidence_pipeline, "run_audit_integrity_phase", side_effect=verify),
            ):
                summary = run_evidence_pipeline.run_pipeline(args)
            sidecar = json.loads((outputs / "audit_integrity_verification.json").read_text(encoding="utf-8"))
        self.assertEqual(counts, {"report": 1, "verifier": 1})
        self.assertEqual(summary["report_generation_count"], 1)
        self.assertEqual(summary["verifier_count"], 1)
        self.assertEqual(sidecar["report_generation_count"], 1)
        self.assertEqual(sidecar["verifier_count"], 1)

    def test_scaling_benchmark_measures_one_three_and_ten_candidates(self):
        benchmark = benchmark_issue119_scaling.run_benchmark()
        self.assertEqual([row["candidate_count"] for row in benchmark["rows"]], [1, 3, 10])
        self.assertEqual(benchmark["rag_model_calls"], 0)
        self.assertEqual(
            [row["dedicated_pairwise_search_upper_bound"] for row in benchmark["rows"]],
            [0, 2, 9],
        )
        self.assertTrue(all(row["elapsed_seconds"] >= 0 for row in benchmark["rows"]))


if __name__ == "__main__":
    unittest.main()
