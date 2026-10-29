import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import query_utils  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue84GlobalEmbeddingTests(unittest.TestCase):
    def test_empty_pipeline_rag_plan_does_not_fall_back_to_ad_hoc_therapeutic_rag(self):
        claims = [{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation"}]

        self.assertEqual(evidence_audit.scheduled_rag_claim_ids_for_audit(claims, []), set())
        self.assertEqual(
            evidence_audit.scheduled_rag_claim_ids_for_audit(claims, None),
            {"T7_THERAPY"},
        )

    def test_ranking_profile_skips_rag_when_no_consumer_is_scheduled(self):
        args = SimpleNamespace(
            use_rag=True,
            embedding_model_revision="test-revision",
            cached_report_only=False,
            run_profile="ranking-reliability",
            include_optional_separator_evidence=False,
            llm_query_replanner_enabled=True,
            llm_triage_enabled=True,
            use_llm_judge=True,
            use_qwen8_judge=False,
        )
        plan = run_evidence_pipeline.build_rag_execution_plan(args, [])

        self.assertTrue(plan["rag_requested"])
        self.assertTrue(plan["rag_enabled"])
        self.assertFalse(plan["rag_execution_required"])
        self.assertFalse(plan["rag_executed"])
        self.assertEqual(plan["rag_consuming_stages"], [])
        self.assertEqual(plan["rag_skip_reason"], "no_rag_consuming_stage_scheduled")
        self.assertTrue(next(stage for stage in plan["stages"] if stage["stage"] == "query_replanner")["scheduled"])

    def test_no_rag_consumer_makes_zero_embedding_calls(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(evidence_audit, "ollama_embed_batch") as embed:
            result = evidence_audit.prepare_global_rag_context(
                [], Path(tmp), {}, embedding_batch_size=8,
            )

        self.assertFalse(result["rag_executed"])
        self.assertEqual(result["rag_skip_reason"], "no_rag_consuming_stage_scheduled")
        embed.assert_not_called()

    def test_therapeutic_rag_is_deferred_until_score_verdict_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score = root / "T7_score.json"
            score.write_text(json.dumps({
                "sample": "T7",
                "claims": [{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation"}],
            }), encoding="utf-8")
            args = SimpleNamespace(
                outputs_dir=str(root / "outputs"),
                use_rag=True,
                embedding_model_revision="test-revision",
                cached_report_only=False,
                run_profile="full-phage-literature-profile",
                include_optional_separator_evidence=False,
                llm_query_replanner_enabled=False,
                llm_triage_enabled=False,
                use_llm_judge=False,
                use_qwen8_judge=False,
            )

            plan = run_evidence_pipeline.build_rag_execution_plan(args, [score])

            self.assertFalse(plan["rag_execution_required"])
            self.assertEqual(plan["rag_skip_reason"], "score_validation_pending")
            self.assertEqual(plan["deferred_candidate_claim_ids"], {"T7": ["T7_THERAPEUTIC_READINESS"]})

    def test_therapeutic_rag_runs_after_target_score_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = root / "outputs"
            outputs.mkdir()
            score = root / "T7_score.json"
            score.write_text(json.dumps({
                "sample": "T7",
                "claims": [{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation"}],
            }), encoding="utf-8")
            (outputs / "ranking_validation_report.json").write_text(json.dumps({
                "ranked_phages": [{
                    "phage_id": "T7",
                    "external_evidence_route": {"score_vs_literature_verdict": {
                        "verdict": "matches_literature",
                        "external_validation_achieved": True,
                    }},
                }],
            }), encoding="utf-8")
            args = SimpleNamespace(
                outputs_dir=str(outputs),
                use_rag=True,
                embedding_model_revision="test-revision",
                cached_report_only=False,
                run_profile="full-phage-literature-profile",
                include_optional_separator_evidence=False,
                llm_query_replanner_enabled=False,
                llm_triage_enabled=False,
                use_llm_judge=False,
                use_qwen8_judge=False,
            )

            plan = run_evidence_pipeline.build_rag_execution_plan(args, [score])

            self.assertTrue(plan["rag_execution_required"])
            self.assertEqual(plan["candidate_claim_ids"], {"T7": ["T7_THERAPEUTIC_READINESS"]})

    def test_global_embedding_deduplicates_text_and_persists_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score_file = root / "T7_score.json"
            score_file.write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            shared_text = (
                "Evidence scope: sample_specific\n"
                "Title: Therapeutic evaluation of bacteriophage T7\n"
                "Abstract: Bacteriophage T7 reduced Escherichia coli burden in a therapeutic mouse model."
            )
            chunks = [
                {
                    "source_type": "manual_text",
                    "source": "one.txt",
                    "source_path": str(root / "one.txt"),
                    "chunk_id": 0,
                    "citation": "one.txt | chunk 0",
                    "evidence_scope": "shared_general",
                    "text": shared_text,
                },
                {
                    "source_type": "manual_text",
                    "source": "two.txt",
                    "source_path": str(root / "two.txt"),
                    "chunk_id": 0,
                    "citation": "two.txt | chunk 0",
                    "evidence_scope": "shared_general",
                    "text": shared_text,
                },
            ]
            (root / "one.txt").write_text(shared_text, encoding="utf-8")
            (root / "two.txt").write_text(shared_text, encoding="utf-8")
            original_cache = evidence_audit.CACHE_DIR
            original_rebuild = evidence_audit.REBUILD_CACHE
            calls = []
            try:
                evidence_audit.CACHE_DIR = root / "cache"
                evidence_audit.REBUILD_CACHE = False
                with mock.patch.object(evidence_audit, "load_or_build_evidence_index", return_value=(chunks, {})), mock.patch.object(
                    evidence_audit,
                    "extract_claims_from_score",
                    return_value=[{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation", "claim": "therapy evidence"}],
                ), mock.patch.object(
                    evidence_audit,
                    "ollama_embed_batch",
                    side_effect=lambda texts, batch_size=None: calls.append(list(texts)) or [np.array([float(index + 1), 1.0], dtype=np.float32) for index, _ in enumerate(texts)],
                ):
                    first = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]}, embedding_batch_size=8,
                    )
                    second = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]}, embedding_batch_size=8,
                    )
                    cold = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]},
                        embedding_batch_size=8,
                        reuse_embedding_cache=False,
                    )
            finally:
                evidence_audit.CACHE_DIR = original_cache
                evidence_audit.REBUILD_CACHE = original_rebuild

            self.assertEqual(len(calls), 2)
            self.assertEqual(first["chunks"], 2)
            self.assertEqual(first["unique_texts"], 2)  # one shared chunk text plus the query
            self.assertEqual(second["fresh_vectors"], 0)
            self.assertEqual(cold["fresh_vectors"], 2)
            self.assertEqual(cold["cache_vectors"], 0)
            self.assertEqual(cold["embedding_cache_reuse_policy"], "recompute_without_embedding_cache_reuse")
            lineage = json.loads(Path(first["lineage_path"]).read_text(encoding="utf-8"))["chunks"]
            self.assertEqual(len(lineage), 2)
            self.assertEqual(len({row["text_hash"] for row in lineage}), 1)
            for row in lineage:
                self.assertEqual(row["eligible_candidate_ids"], ["T7"])
                self.assertEqual(row["eligible_leaf_claim_ids"], ["T7_THERAPY"])
                self.assertIn(row["vector_source"], {"fresh", "cache"})
                self.assertTrue(row["embedding_cache_key"])

    def test_global_embedding_rejects_known_non_target_chunk_before_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score_file = root / "T7_score.json"
            score_file.write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            retained = (
                "Evidence scope: sample_specific\n"
                "Title: Therapeutic evaluation of bacteriophage T7\n"
                "Abstract: Bacteriophage T7 reduced Escherichia coli burden in a therapeutic mouse model."
            )
            rejected = (
                "Evidence scope: sample_specific\n"
                "Title: Bacteriophage T7 therapeutic evaluation\n"
                "Abstract: This study evaluates Salmonella bacteriophage P22 in a mouse model."
            )
            chunks = [
                {
                    "source_type": "manual_text", "source": "retained.txt",
                    "source_path": str(root / "retained.txt"), "chunk_id": 0,
                    "citation": "retained.txt | chunk 0", "evidence_scope": "sample_specific", "text": retained,
                },
                {
                    "source_type": "manual_text", "source": "rejected.txt",
                    "source_path": str(root / "rejected.txt"), "chunk_id": 0,
                    "citation": "rejected.txt | chunk 0", "evidence_scope": "sample_specific", "text": rejected,
                },
            ]
            (root / "retained.txt").write_text(retained, encoding="utf-8")
            (root / "rejected.txt").write_text(rejected, encoding="utf-8")
            original_cache = evidence_audit.CACHE_DIR
            original_rebuild = evidence_audit.REBUILD_CACHE
            embedded = []
            try:
                evidence_audit.CACHE_DIR = root / "cache"
                evidence_audit.REBUILD_CACHE = False
                with mock.patch.object(evidence_audit, "load_or_build_evidence_index", return_value=(chunks, {})), mock.patch.object(
                    evidence_audit, "extract_claims_from_score",
                    return_value=[{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation", "claim": "therapy evidence"}],
                ), mock.patch.object(
                    evidence_audit, "ollama_embed_batch",
                    side_effect=lambda texts, batch_size=None: embedded.append(list(texts)) or [np.array([1.0, 1.0], dtype=np.float32) for _ in texts],
                ):
                    result = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]}, embedding_batch_size=8,
                    )
            finally:
                evidence_audit.CACHE_DIR = original_cache
                evidence_audit.REBUILD_CACHE = original_rebuild

            self.assertEqual(result["chunks"], 1)
            self.assertEqual(result["screened_out_chunks"], 1)
            self.assertEqual(len(embedded), 1)
            self.assertEqual(len(embedded[0]), 2)  # retained chunk plus claim query
            screen = json.loads(Path(result["screening_path"]).read_text(encoding="utf-8"))
            rejected_rows = [row for row in screen["rows"] if not row["eligible"]]
            self.assertEqual(rejected_rows[0]["reason"], "hard_metadata_identity_rejection")

    def test_full_clean_rebuild_preserves_valid_model_versioned_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score_file = root / "T7_score.json"
            score_file.write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            text = (
                "Evidence scope: sample_specific\n"
                "Title: Therapeutic evaluation of bacteriophage T7\n"
                "Abstract: Bacteriophage T7 reduced Escherichia coli burden in a therapeutic mouse model."
            )
            chunk = {
                "source_type": "manual_text", "source": "t7.txt", "source_path": str(root / "t7.txt"),
                "chunk_id": 0, "citation": "t7.txt | chunk 0", "evidence_scope": "sample_specific", "text": text,
            }
            (root / "t7.txt").write_text(text, encoding="utf-8")
            original_cache = evidence_audit.CACHE_DIR
            original_rebuild = evidence_audit.REBUILD_CACHE
            calls = []
            try:
                evidence_audit.CACHE_DIR = root / "cache"
                with mock.patch.object(evidence_audit, "load_or_build_evidence_index", return_value=([chunk], {})), mock.patch.object(
                    evidence_audit, "extract_claims_from_score",
                    return_value=[{"claim_id": "T7_THERAPY", "claim_type": "therapeutic_interpretation", "claim": "therapy evidence"}],
                ), mock.patch.object(
                    evidence_audit, "ollama_embed_batch",
                    side_effect=lambda texts, batch_size=None: calls.append(list(texts)) or [np.array([1.0, 1.0], dtype=np.float32) for _ in texts],
                ):
                    evidence_audit.REBUILD_CACHE = False
                    first = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]}, model_revision="test-revision",
                    )
                    evidence_audit.REBUILD_CACHE = True
                    full_clean = evidence_audit.prepare_global_rag_context(
                        [score_file], root / "outputs", {"T7": ["T7_THERAPY"]}, model_revision="test-revision",
                    )
            finally:
                evidence_audit.CACHE_DIR = original_cache
                evidence_audit.REBUILD_CACHE = original_rebuild

            self.assertEqual(len(calls), 1)
            self.assertGreater(first["fresh_vectors"], 0)
            self.assertEqual(full_clean["fresh_vectors"], 0)
            self.assertEqual(full_clean["cache_vectors"], first["unique_texts"])

    def test_precomputed_query_vector_preserves_retrieval_ordering(self):
        chunks = [
            {"citation": "first", "source": "first", "source_type": "manual_text", "chunk_id": 0, "text": "first evidence"},
            {"citation": "second", "source": "second", "source_type": "manual_text", "chunk_id": 1, "text": "second evidence"},
            {"citation": "third", "source": "third", "source_type": "manual_text", "chunk_id": 2, "text": "third evidence"},
        ]
        matrix = np.array([
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
        ], dtype=np.float32)
        query_vector = np.array([1.0, 0.0], dtype=np.float32)

        with mock.patch.object(evidence_audit, "ollama_embed", return_value=query_vector):
            ad_hoc = evidence_audit.retrieve_evidence("therapy evidence", chunks, matrix, top_k=3)
        prepared = evidence_audit.retrieve_evidence(
            "therapy evidence", chunks, matrix, top_k=3, query_vector=query_vector,
        )

        self.assertEqual([row["citation"] for row in prepared], [row["citation"] for row in ad_hoc])
        self.assertEqual([row["similarity"] for row in prepared], [row["similarity"] for row in ad_hoc])


class Issue85RequiredLeafTests(unittest.TestCase):
    def test_terminal_inconclusive_score_aggregate_cannot_consume_a_verdict(self):
        route = {
            "aggregation_state": "terminal_inconclusive_leaf_audits",
            "terminal_state": "terminal_unresolved",
            "leaf_verdicts_resolved": False,
            "external_validation_achieved": False,
            "verdict_consumed": False,
        }

        self.assertTrue(verify_audit_integrity.terminal_inconclusive_score_aggregate(route))
        route["verdict_consumed"] = True
        self.assertFalse(verify_audit_integrity.terminal_inconclusive_score_aggregate(route))

    def test_candidate_score_verdict_requires_evidence_and_a_resolved_leaf(self):
        route = {
            "aggregation_state": "final_from_candidate_score_vs_literature_verdict",
            "terminal_state": "no_materially_new_strategy",
            "leaf_audits_terminal": True,
            "leaf_verdicts_resolved": False,
            "external_validation_achieved": True,
            "target_confidence_achieved": True,
            "verdict_consumed": True,
            "score_vs_literature_verdict": {
                "verdict": "matches_literature",
                "classification_target_achieved": True,
                "external_validation_achieved": True,
                "score_consistency_verdict": "matches_literature",
                "material_score_claims_addressed": ["T7_AMR_VIRULENCE"],
                "consumed_resolving_evidence_link_ids": ["evidence-link-1"],
                "fulltext_reviewed_evidence_ids": ["paper-1"],
                "llm_judgment_consumed_evidence_ids": [],
                "externally_resolved_leaf_claim_ids": ["T7_AMR_VIRULENCE"],
            },
        }

        self.assertTrue(verify_audit_integrity.final_candidate_score_verdict_aggregate(route))
        route["score_vs_literature_verdict"]["classification_target_achieved"] = False
        self.assertFalse(verify_audit_integrity.final_candidate_score_verdict_aggregate(route))

    def test_terminal_unresolved_leaf_is_not_rendered_as_a_consumed_verdict(self):
        phage = {
            "phage_id": "T7",
            "reported_score_claims": [{
                "claim_id": "T7_AMR_VIRULENCE",
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "claim_type": "amr_virulence",
            }],
        }
        route = {"leaf_routes": {"T7_AMR_VIRULENCE": {
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "leaf_claim_type": "amr_virulence",
            "claim_domain": "amr_virulence",
            "status": "unresolved",
            "external_verdict": "unresolved",
            "confidence": 0.0,
            "leaf_audits_terminal": True,
            "leaf_verdicts_resolved": False,
            "terminal_state": "blocked_missing_database_executor",
            "verdict_consumed": False,
        }}}

        rows = compare_scores.score_claim_validation_rows_from_external_route(phage, route)

        self.assertTrue(rows[0]["leaf_audits_terminal"])
        self.assertFalse(rows[0]["verdict_consumed"])

    def test_execution_policy_marks_explicit_cold_embedding_validation(self):
        policy = run_evidence_pipeline.build_execution_policy(
            SimpleNamespace(no_embedding_cache_reuse=True)
        )

        self.assertEqual(
            policy.embedding_cache_reuse_policy,
            "recompute_without_embedding_cache_reuse",
        )

    def test_rag_rejects_an_unspecified_embedding_model_revision(self):
        with self.assertRaisesRegex(ValueError, "embedding-model-revision"):
            run_evidence_pipeline.build_execution_policy(
                SimpleNamespace(use_rag=True, embedding_model_revision="unspecified")
            )

    def test_score_contract_materializes_all_independent_leaves(self):
        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(
            "T7", {"sample": "T7", "raw_fields": {
                "amr": False, "virulence": False, "integrase": False,
                "lysogeny": False, "transduction": False,
            }}, [],
        )
        by_leaf = {row["leaf_claim_id"]: row for row in requests}

        self.assertEqual(set(by_leaf), {
            "T7_AMR_VIRULENCE", "T7_GENOMIC_LYSOGENY_MARKERS", "T7_LIFECYCLE_BEHAVIOUR",
        })
        for leaf in by_leaf.values():
            self.assertEqual(leaf["request_type"], "fetchable_literature_gap")
            self.assertEqual(len(leaf["suggested_queries"]), 2)
        self.assertTrue(by_leaf["T7_AMR_VIRULENCE"]["database_evidence_required"])
        self.assertTrue(by_leaf["T7_GENOMIC_LYSOGENY_MARKERS"]["database_evidence_required"])
        self.assertFalse(by_leaf["T7_LIFECYCLE_BEHAVIOUR"]["database_evidence_required"])

    def test_unplanned_leaf_remains_a_scheduler_obligation(self):
        route = compare_scores.score_leaf_route(
            "T7", "T7_AMR_VIRULENCE", [], [], {"claim_id": "T7 score reliability"},
        )

        self.assertFalse(route["leaf_audits_terminal"])
        self.assertEqual(route["terminal_state"], "pending_replan")
        self.assertTrue(route["more_fetching_can_help"])

    def test_blocked_database_leaf_remains_explicit_terminal_state(self):
        route = compare_scores.score_leaf_route(
            "T7",
            "T7_AMR_VIRULENCE",
            [],
            [{
                "leaf_claim_id": "T7_AMR_VIRULENCE",
                "candidate_id": "T7",
                "scope": "current_run",
                "state": "skipped",
                "executed": False,
                "stop_reason": "blocked_missing_database_executor",
            }],
            {"claim_id": "T7 score reliability"},
        )

        self.assertTrue(route["leaf_audits_terminal"])
        self.assertEqual(route["terminal_state"], "blocked_missing_database_executor")

    def test_typed_lineage_preserves_blocked_slot_and_does_not_reopen_it(self):
        query = {
            "leaf_claim_id": "T7_AMR_VIRULENCE",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "candidate_id": "T7",
            "scope": "current_run",
            "state": "skipped",
            "executed": False,
            "slot_id": "t7-amr-db-slot",
            "logical_query_id": "t7-amr-db-logical",
            "backend_request_id": "t7-amr-db-request",
            "normalized_query_hash": "t7-amr-db-hash",
            "query_iteration": 1,
            "stop_reason": "blocked_missing_database_executor",
            "skip_reason": "blocked_missing_database_executor",
            "state_reason_trace": [{
                "state": "skipped",
                "reason": "blocked_missing_database_executor",
            }],
        }
        ledger = {"claim_id": "T7 score reliability", "queries_attempted": [query]}
        typed = compare_scores.typed_score_query_lineage("T7", ledger, [query], include_nonexecuted=True)
        route = compare_scores.build_external_score_validation_route(
            {"phage_id": "T7", "raw_marker_fields": {"amr": False, "virulence": False}}, ledger, [],
        )["external_evidence_route"]

        self.assertEqual(typed[0]["stop_reason"], "blocked_missing_database_executor")
        self.assertEqual(
            route["leaf_routes"]["T7_AMR_VIRULENCE"]["terminal_state"],
            "blocked_missing_database_executor",
        )
        self.assertIn(
            "t7-amr-db-slot",
            route["leaf_routes"]["T7_AMR_VIRULENCE"]["terminal_slot_ids"],
        )

    def test_terminal_skipped_slot_is_not_pending_but_is_not_customer_publishable(self):
        gate = compare_scores.build_score_leaf_publication_gate([{
            "phage_id": "T7",
            "external_evidence_route": {"leaf_routes": {
                "T7_AMR_VIRULENCE": {
                    "leaf_audits_terminal": True,
                    "terminal_state": "blocked_missing_database_executor",
                    "planned_slot_ids": ["db-slot"],
                    "executed_slot_ids": [],
                    "terminal_slot_ids": ["db-slot"],
                },
            }},
        }])

        # A terminal executor state is not itself a candidate verdict.
        self.assertFalse(gate["audit_complete"])
        self.assertFalse(gate["external_validation_achieved"])
        self.assertFalse(gate["client_publishable"])
        self.assertTrue(any(
            blocker["reason"] == "canonical_score_vs_literature_verdict_missing"
            for blocker in gate["publication_blockers"]
        ))

    def test_candidate_verdict_requires_literature_not_terminal_leaf_states(self):
        def leaf(leaf_id, effect="supports"):
            return {
                "confidence": 0.95,
                "terminal_state": "target_reached",
                "leaf_audits_terminal": True,
                "logical_queries_executed": 2,
                "iteration_traces": [
                    {"query_diff_reason": "exact identity"},
                    {"query_diff_reason": "historical alias and claim"},
                ],
                "evidence_claim_links": [{
                    "evidence_link_id": f"{leaf_id}-link",
                    "evidence_id": f"{leaf_id}-paper",
                    "canonical_evidence_id": f"{leaf_id}-paper",
                    "candidate_id": "T7",
                    "claim_id": leaf_id,
                    "source_query_leaf_id": leaf_id,
                    "target_leaf_claim_id": leaf_id,
                    "source_type": "exact_natural_lifecycle_literature",
                    "evidence_link_verdict": effect,
                    "evidence_direction": "supports_score",
                    "consumed": True,
                    "judgment_method": "deterministic",
                    "judgment_event_id": f"{leaf_id}-judgment",
                    "passage_ids": [f"{leaf_id}-passage"],
                    "verdict_confidence": 0.95,
                    "fulltext_checked": True,
                }],
                "external_validation_achieved": True,
            }

        leaf_routes = {
            "T7_AMR_VIRULENCE": leaf("amr"),
            "T7_LYSOGENY_MARKERS": leaf("lifestyle"),
            "T7_TRANSDUCTION_SAFETY": leaf("transduction"),
        }
        verdict = compare_scores.score_vs_literature_verdict("T7", leaf_routes, 0.90)

        self.assertEqual(verdict["verdict"], "matches_literature")
        self.assertTrue(verdict["classification_target_achieved"])
        self.assertEqual(len(verdict["material_score_claims_addressed"]), 3)
        self.assertEqual(verdict["database_evidence_ids"], [])

    def test_literature_silence_is_not_support_even_after_terminal_routes(self):
        leaf_routes = {
            leaf_id: {
                "confidence": 0.95,
                "terminal_state": "terminal_unresolved",
                "leaf_audits_terminal": True,
                "logical_queries_executed": 1,
                "iteration_traces": [{"query_diff_reason": "exact identity"}],
                "evidence_claim_links": [],
            }
            for leaf_id in (
                "T7_AMR_VIRULENCE",
                "T7_LYSOGENY_MARKERS",
                "T7_TRANSDUCTION_SAFETY",
            )
        }

        verdict = compare_scores.score_vs_literature_verdict("T7", leaf_routes, 0.90)

        self.assertEqual(verdict["verdict"], "literature_insufficient")
        self.assertFalse(verdict["classification_target_achieved"])

    def test_pending_or_failed_searches_cannot_make_literature_insufficient_high_confidence(self):
        def leaf(leaf_id, *, terminal_state, source_failures=None):
            return {
                "confidence": 0.30,
                "terminal_state": terminal_state,
                "logical_queries_executed": 8,
                "comprehensive_literature_search_completed": True,
                "literature_source_failures": source_failures or [],
                "iteration_traces": [
                    {"query_diff_reason": f"strategy-{index}"}
                    for index in range(8)
                ],
                "evidence_claim_links": [],
            }

        pending = {
            leaf_id: leaf(leaf_id, terminal_state="pending_replan")
            for leaf_id in (
                "T7_AMR_VIRULENCE", "T7_LYSOGENY_MARKERS", "T7_TRANSDUCTION_SAFETY",
            )
        }
        self.assertFalse(compare_scores.score_vs_literature_verdict("T7", pending, 0.90)["classification_target_achieved"])

        failed = {
            leaf_id: leaf(
                leaf_id,
                terminal_state="comprehensive_search_supports_insufficient_verdict",
                source_failures=[{"backend": "PubMed", "error": "429 Too Many Requests"}],
            )
            for leaf_id in pending
        }
        self.assertFalse(compare_scores.score_vs_literature_verdict("T7", failed, 0.90)["classification_target_achieved"])

    def test_skipped_capacity_slot_does_not_require_a_fake_normalized_query(self):
        slot = query_utils.build_canonical_query_record({
            "run_id": "run-test",
            "scope": "current_run",
            "slot_id": "T7_AMR_VIRULENCE::iteration-1::position-3",
            "logical_query_id": "logical-test",
            "candidate_id": "T7",
            "primary_leaf_claim_id": "T7_AMR_VIRULENCE",
            "route_type": "external_literature_route",
            "leaf_registry_key": "amr_virulence",
            "source_types_attempted": [],
            "action_type": "keyword_literature_search",
            "proposal_source": "deterministic",
            "normalized_query_hash": "abc",
            "iteration": 1,
            "state": "skipped",
            "backend_request_ids": [],
            "action_result_trace": [{"result_status": "skipped"}],
            "state_reason_trace": [{"reason": "no_query_variant_generated_for_claim_slot"}],
        })

        self.assertTrue(slot["canonical_schema_valid"])
        self.assertNotIn("normalized_query", slot["canonical_schema_errors"])

    def test_confidence_path_scan_excludes_count_metrics(self):
        paths = dict(verify_audit_integrity.confidence_paths({
            "candidate_score_vs_literature_counts": {"confidence_at_or_above_target": 3},
            "verdict_confidence": 0.90,
        }))

        self.assertEqual(paths, {"$.verdict_confidence": 0.90})

    def test_live_replanner_lineage_overrides_fetch_manifest_default(self):
        merged = compare_scores.merge_score_leaf_plan_attempt_rows(
            [{
                "slot_id": "lyso-slot",
                "proposal_source": "deterministic",
                "executed": True,
            }],
            [{
                "slot_id": "lyso-slot",
                "proposal_source": "live_llm",
                "live_call_id": "live-call-1",
                "action_id": "action-1",
                "action_executor": "literature_executor",
            }],
        )

        self.assertEqual(merged[0]["proposal_source"], "live_llm")
        self.assertEqual(merged[0]["live_call_id"], "live-call-1")
        self.assertEqual(merged[0]["action_id"], "action-1")

    def test_skipped_plan_slot_is_injected_into_score_leaf_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_need_plan.json").write_text(json.dumps({
                "query_deduplication": {"query_slot_records": [{
                    "slot_id": "db-slot",
                    "candidate_id": "T7",
                    "claim_id": "T7_AMR_VIRULENCE",
                    "leaf_claim_id": "T7_AMR_VIRULENCE",
                    "state": "skipped",
                    "required_route": "external_database_route",
                    "stop_reason": "blocked_missing_database_executor",
                }]},
            }), encoding="utf-8")
            rows = compare_scores.score_leaf_plan_attempt_rows(outputs, "T7 score reliability", "run-1")
            route = compare_scores.score_leaf_route(
                "T7", "T7_AMR_VIRULENCE", [], rows, {"claim_id": "T7 score reliability"},
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["claim_id"], "T7_AMR_VIRULENCE")
        self.assertEqual(rows[0]["score_parent_claim_id"], "T7 score reliability")
        self.assertEqual(route["terminal_state"], "blocked_missing_database_executor")

    def test_iterative_trace_reparents_real_score_leaf_execution_without_database_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"iterative": {"claim_traces": [{
                    "claim_id": "T7_LYSOGENY_MARKERS",
                    "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                    "iteration_number": 2,
                    "query": "T7 lysogeny safety",
                    "refinement_trigger": "zero_usable_evidence_links",
                    "query_diff_reason": "added exact lifestyle safety terms",
                }]}},
            }), encoding="utf-8")
            artifact = compare_scores.build_iterative_fetch_trace_artifact({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {"iterative_fetch_enabled": True},
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "literature_targetable": True,
                    "expected_confidence_gain": 0.1,
                    "queries_attempted": [
                        {
                            "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                            "query_iteration": 2,
                            "query": "T7 lysogeny safety",
                            "refinement_trigger": "zero_usable_evidence_links",
                            "query_diff_reason": "added exact lifestyle safety terms",
                        },
                        {
                            "leaf_claim_id": "T7_AMR_VIRULENCE",
                            "query_iteration": 2,
                            "query": "T7 genome annotation",
                            "executed": False,
                            "stop_reason": "blocked_missing_database_executor",
                        },
                    ],
                }],
            })

        rows = artifact["iterations"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["claim_id"], "T7 score reliability")
        self.assertEqual(rows[0]["leaf_claim_id"], "T7_LYSOGENY_MARKERS")
        self.assertEqual(rows[0]["refinement_trigger"], "zero_usable_evidence_links")

    def test_iterative_trace_merges_later_ledger_iterations_after_initial_pipeline_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {"iterative": {"claim_traces": [{
                    "claim_id": "T7_LYSOGENY_MARKERS",
                    "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                    "logical_query_id": "lyso-one",
                    "iteration_number": 1,
                    "query": "T7 lysogeny safety",
                }]}},
            }), encoding="utf-8")
            artifact = compare_scores.build_iterative_fetch_trace_artifact({
                "outputs_dir": str(outputs),
                "evidence_improvement_run_summary": {
                    "iterative_fetch_enabled": True,
                    "max_fetch_iterations_per_claim": 8,
                },
                "evidence_improvement_ledger": [{
                    "claim_id": "T7 score reliability",
                    "literature_targetable": True,
                    "expected_confidence_gain": 0.1,
                    "queries_attempted": [
                        {
                            "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                            "logical_query_id": "lyso-one",
                            "query_iteration": 1,
                            "query": "T7 lysogeny safety",
                        },
                        {
                            "leaf_claim_id": "T7_LYSOGENY_MARKERS",
                            "logical_query_id": "lyso-two",
                            "query_iteration": 2,
                            "query": "T7 lysogeny safety exact lifestyle",
                            "refinement_trigger": "zero_usable_evidence_links",
                            "query_diff_reason": "added exact lifestyle safety terms",
                        },
                    ],
                }],
            })

        rows = artifact["iterations"]
        self.assertEqual([row["iteration_number"] for row in rows], [1, 2])
        self.assertEqual(rows[1]["logical_query_ids"], ["lyso-two"])

    def test_full_phage_literature_profile_is_a_ranking_reliability_profile(self):
        self.assertTrue(verify_audit_integrity.is_ranking_reliability_runtime_profile({
            "run_profile": "full-phage-literature-profile",
            "ranking_first": True,
        }))
        self.assertFalse(verify_audit_integrity.is_ranking_reliability_runtime_profile({
            "run_profile": "unknown-profile",
            "ranking_first": True,
        }))

    def test_failed_strict_verification_does_not_rewrite_completed_report_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            artifacts = outputs / "audit_integrity_artifacts"
            artifacts.mkdir()
            (outputs / "ranking_validation_report.json").write_text(json.dumps({
                "client_publishable": True,
                "operation_execution_ledger": {"operations": [
                    {"operation_id": "strict_verification", "actuals": {}},
                    {"operation_id": "report_generation", "actuals": {}},
                ]},
            }), encoding="utf-8")
            (outputs / "ranking_validation_report.md").write_text("# Report\n", encoding="utf-8")

            run_evidence_pipeline.write_report_verification_status(
                outputs,
                validated=False,
                errors=["synthetic verifier failure"],
                strict=True,
            )
            report = json.loads((outputs / "ranking_validation_report.json").read_text())
            generation = next(
                row for row in report["operation_execution_ledger"]["operations"]
                if row["operation_id"] == "report_generation"
            )

        self.assertTrue(generation["achieved_target"])
        self.assertFalse(generation["actuals"]["client_ready"])

    def test_zero_yield_literature_slot_reopens_with_a_new_strategy(self):
        query = {
            "leaf_claim_id": "T7_LYSOGENY_MARKERS",
            "candidate_id": "T7",
            "scope": "current_run",
            "state": "executed",
            "executed": True,
            "logical_query_id": "lysis-query",
            "slot_id": "lysis-slot",
            "query_iteration": 1,
            "records_found": 0,
            "records_after_identity_filter": 0,
            "records_after_domain_filter": 0,
            "records_after_directness_filter": 0,
            "stop_reason": "literature_route_exhausted",
        }
        route = compare_scores.score_leaf_route(
            "T7",
            "T7_LYSOGENY_MARKERS",
            [],
            [query],
            {"claim_id": "T7 score reliability", "queries_attempted": [query]},
        )

        self.assertFalse(route["leaf_audits_terminal"])
        self.assertEqual(route["terminal_state"], "pending_replan")
        self.assertTrue(route["more_fetching_can_help"])


if __name__ == "__main__":
    unittest.main()
