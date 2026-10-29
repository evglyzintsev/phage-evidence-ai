import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import verify_audit_integrity  # noqa: E402


class EvidenceJudgmentChainTests(unittest.TestCase):
    def test_score_audit_materializes_only_explicit_transduction_safety_claim(self):
        claims = evidence_audit.extract_claims_from_score({
            "sample": "T7",
            "raw_fields": {"transduction": False},
            "material_fields": ["transduction"],
        })

        claim = next(item for item in claims if item["claim_id"] == "T7_TRANSDUCTION_SAFETY")
        self.assertEqual(claim["claim_type"], "transduction_safety")

    def test_explicit_exact_phage_abstract_lifestyle_transition_is_a_weakening_judgment(self):
        assessment = evidence_audit.assess_claim_support_quality(
            {
                "evidence_quality": "direct_sample",
                "text": (
                    "Bacteriophage T3 can shift from a lytic infection under normal growth "
                    "conditions to a transient lysogenic infection under glucose starvation."
                ),
            },
            "T3",
            "lifestyle_safety",
            {"integrase": False, "lysogeny": False, "recombinase": False, "transposase": False},
        )

        self.assertEqual(assessment["paper_json_route"], "weakens_score_claim")
        self.assertEqual(assessment["claim_support_quality"], "risk_context")

    def test_t3_lysogenic_transition_exports_the_claim_addressing_passage(self):
        text = (
            "Evidence scope: sample_specific\n"
            "Title: Exact T3 lifecycle study\n\n"
            "Abstract: It allows T3 to shift from a lytic infection under normal growth "
            "conditions to a transient lysogenic infection under glucose starvation."
        )
        evidence = evidence_audit.matches_to_paper_evidence([{
            "source": "t3.txt",
            "source_path": "/tmp/t3.txt",
            "source_type": "abstract_or_metadata_text",
            "citation": "T3 abstract",
            "evidence_scope": "sample_specific",
            "text": text,
            "claim_id": "T3_LYSOGENY_MARKERS",
            "claim_type": "temperate_lifestyle_risk",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "risk_context",
            "paper_json_route": "weakens_score_claim",
        }])[0]

        self.assertIn("transient lysogenic infection", evidence["judgment_passage"].lower())
        self.assertEqual(evidence["snippet_or_finding"], evidence["judgment_passage"])

    def test_score_parent_funnel_aggregates_its_material_leaf_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            (metadata_dir / "T7_iter1.json").write_text(json.dumps({
                "records": [
                    {
                        "title": "T7 lifestyle study",
                        "triggered_by_claim_id": "T7_LYSOGENY_MARKERS",
                        "pre_pdf_screen": {
                            "metadata_identity_pass": True,
                            "domain_pass": True,
                            "directness_pass": True,
                        },
                    },
                    {
                        "title": "T7 packaging study",
                        "triggered_by_claim_id": "T7_TRANSDUCTION_SAFETY",
                        "pre_pdf_screen": {
                            "metadata_identity_pass": True,
                            "domain_pass": True,
                            "directness_pass": False,
                        },
                    },
                ],
            }), encoding="utf-8")

            funnel = compare_scores.literature_fetch_funnel_for_claim(
                outputs,
                "T7 score reliability",
                {"proof_rows": []},
            )

        self.assertEqual(funnel["unique_records"], 2)
        self.assertEqual(funnel["records_after_identity_filter"], 2)
        self.assertEqual(funnel["records_after_domain_filter"], 2)
        self.assertEqual(funnel["records_after_directness_filter"], 1)
        self.assertEqual(funnel["finalist_records"], 0)

    def test_legacy_customer_grade_row_cannot_skip_primary_external_score_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger, _proof_rows, _relation_ledgers = compare_scores.build_evidence_improvement_ledger(
                [{
                    "claim_or_relation": "Phi29 score reliability",
                    "achieved_confidence": 0.90,
                    "target_confidence": 0.90,
                    "confidence_before_improvement": 0.90,
                    "confidence_after_improvement": 0.90,
                }],
                [{"phage_id": "Phi29"}],
                [],
                [],
                Path(tmp),
            )

        self.assertEqual(len(ledger), 1)
        self.assertTrue(ledger[0]["primary_external_score_audit"])
        self.assertEqual(ledger[0]["confidence_before_improvement"], 0.0)
        self.assertEqual(ledger[0]["confidence_after_improvement"], 0.0)
        self.assertEqual(ledger[0]["legacy_product_confidence_ignored_for_external_score_audit"], 0.90)

    def test_deduplication_keeps_same_paper_attached_to_each_distinct_claim(self):
        source = {
            "pmid": "16193065",
            "source_title": "Exact phi29 lifestyle study",
            "snippet": "Phi29 is a virulent phage with no known lysogenic cycle.",
        }
        items, duplicates = compare_scores.deduplicate_literature_items([
            {**source, "claim_id": "Phi29_GENOME_QUALITY"},
            {**source, "claim_id": "Phi29_LYSOGENY_MARKERS"},
            {**source, "claim_id": "Phi29_LYSOGENY_MARKERS"},
        ])

        self.assertEqual([item["claim_id"] for item in items], [
            "Phi29_GENOME_QUALITY", "Phi29_LYSOGENY_MARKERS",
        ])
        self.assertEqual(len(duplicates), 1)

    def test_direct_abstract_passage_is_preserved_and_consumed_at_abstract_confidence(self):
        text = """Evidence scope: sample_specific
Title: Molecular basis for the exploitation of spore formation as survival mechanism by virulent phage phi29.
PMID: 16193065

Abstract: Phage phi29 is a virulent phage of Bacillus subtilis with no known lysogenic cycle. Indeed, lysis occurs rapidly following infection.
"""
        evidence = evidence_audit.matches_to_paper_evidence([{
            "source": "phi29.txt",
            "source_path": "/tmp/phi29.txt",
            "source_type": "abstract_or_metadata_text",
            "citation": "phi29 abstract",
            "evidence_scope": "sample_specific",
            "text": text,
            "claim_id": "Phi29_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "claim_text": "Phi29 lacks detected lysogeny markers.",
            "evidence_quality": "direct_sample",
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "route_reason": "Direct lytic evidence.",
        }])[0]
        item = compare_scores.build_literature_evidence_item({
            "claim_id": "Phi29_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "claim": "Phi29 lacks detected lysogeny markers.",
        }, evidence, sample="Phi29")
        proof = compare_scores.proof_row_from_evidence_item("Phi29", item)
        link = compare_scores.score_evidence_claim_links(
            "Phi29", "Phi29_LYSOGENY_MARKERS", [proof], "target_reached",
        )[0]

        self.assertIn("virulent phage", link["compatibility_evidence"]["passage_or_finding"].lower())
        self.assertEqual(link["source_type"], "exact_natural_lifecycle_literature")
        self.assertTrue(link["consumed"])
        self.assertEqual(link["judgment_method"], "deterministic")
        self.assertEqual(link["verdict_confidence"], 0.9)

    def test_fulltext_required_route_is_not_consumed_as_a_weakening_link(self):
        row = {
            "claim_id": "T3_LYSOGENY_MARKERS",
            "leaf_claim_id": "T3_LYSOGENY_MARKERS",
            "claim_relevance": "weakens",
            "paper_json_route": "requires_full_text_for_score_claim",
            "strict_evidence_validated": False,
            "source_type": "exact_natural_lifecycle_literature",
            "evidence_source_type": "exact_natural_lifecycle_literature",
            "identity_precision": "exact_candidate",
            "identity_basis": "canonical_reference_accession",
            "evidence_domain": "lysogeny_lifestyle",
            "snippet_or_finding": "T3 was examined in P1-lysogenic cells.",
            "canonical_evidence_id": "t3-ambiguous-paper",
        }

        links = compare_scores.score_evidence_claim_links(
            "T3", "T3_LYSOGENY_MARKERS", [row], "terminal_unresolved",
        )

        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["evidence_link_verdict"], "does_not_address")
        self.assertFalse(links[0]["consumed"])
        self.assertIsNone(links[0]["judgment_method"])

    def test_explicit_deterministic_passage_creates_complete_consumed_link(self):
        row = {
            "claim_id": "T7_LYSOGENY_MARKERS",
            "leaf_claim_id": "T7_LYSOGENY_MARKERS",
            "claim_relevance": "direct",
            "paper_json_route": "supports_score_claim",
            "strict_evidence_validated": True,
            "source_type": "exact_natural_lifecycle_literature",
            "evidence_source_type": "exact_natural_lifecycle_literature",
            "identity_precision": "exact_candidate",
            "identity_basis": "canonical_reference_accession",
            "identity_confidence": 0.95,
            "evidence_domain": "lysogeny_lifestyle",
            "snippet_source_type": "full_text",
            "fulltext_checked": True,
            "snippet_or_finding": "Bacteriophage T7 is a strictly lytic phage.",
            "canonical_evidence_id": "t7-lytic-paper",
        }

        link = compare_scores.score_evidence_claim_links(
            "T7", "T7_LYSOGENY_MARKERS", [row], "target_reached",
        )[0]

        self.assertTrue(link["consumed"])
        self.assertEqual(link["evidence_link_verdict"], "supports")
        self.assertEqual(link["judgment_method"], "deterministic")
        self.assertTrue(link["passage_ids"])
        self.assertTrue(link["judgment_event_id"])
        self.assertGreater(link["verdict_confidence"], 0.0)

    def test_verifier_rejects_a_consumed_link_without_judgment_event(self):
        report = {
            "ranked_phages": [{
                "phage_id": "T3",
                "external_evidence_route": {"leaf_routes": {
                    "T3_LYSOGENY_MARKERS": {"evidence_claim_links": [{
                        "evidence_link_id": "bad-link",
                        "canonical_evidence_id": "bad-evidence",
                        "candidate_id": "T3",
                        "claim_id": "T3_LYSOGENY_MARKERS",
                        "evidence_link_verdict": "weakens",
                        "consumed": True,
                        "passage_ids": ["passage-1"],
                        "verdict_confidence": 0.75,
                        "judgment_method": None,
                        "judgment_event_id": None,
                        "reason": "missing event",
                    }]},
                }},
            }],
            "candidate_evidence_flow": [{
                "candidate_id": "T3", "consumed_evidence_links": 1,
                "deterministic_judgments": 0, "llm_judgments_consumed": 0,
            }],
        }
        errors = []

        verify_audit_integrity.verify_consumed_evidence_judgments(report, errors)

        self.assertTrue(any("missing judgment_method" in error for error in errors))
        self.assertTrue(any("lacks deterministic or LLM judgment" in error for error in errors))

    def test_trace_assigns_exact_identity_terminal_fate_without_directness_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            run_id = "run-test"
            (outputs / "evidence_pipeline_run.json").write_text(
                json.dumps({"run_id": run_id, "phases": {}}), encoding="utf-8",
            )
            (metadata_dir / "T7.json").write_text(json.dumps({
                "run_id": run_id,
                "records": [{
                    "candidate_id": "T7",
                    "triggered_by_claim_id": "T7_LYSOGENY_MARKERS",
                    "title": "Bacteriophage T7 receptor study",
                    "database": "PubMed",
                    "slot_id": "slot-1",
                    "logical_query_id": "query-1",
                    "backend_request_id": "request-1",
                    "query_iteration": 1,
                    "run_id": run_id,
                    "pre_pdf_screen": {
                        "metadata_identity_pass": True,
                        "selected_for_expensive_fulltext": False,
                        "domain_pass": True,
                        "directness_pass": False,
                    },
                }],
            }), encoding="utf-8")
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs), "run_id": run_id,
                "literature_database_proof_rows": [],
            })

        self.assertEqual(len(trace["records"]), 1)
        self.assertEqual(trace["records"][0]["evidence_terminal_fate"], "accepted_context_only")
        self.assertEqual(trace["summary"]["exact_identity_survivors_checked"], 1)

    def test_trace_uses_reject_route_for_identity_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            metadata_dir = outputs / "targeted_fetch_metadata"
            metadata_dir.mkdir()
            run_id = "run-test"
            (outputs / "evidence_pipeline_run.json").write_text(
                json.dumps({"run_id": run_id, "phases": {}}), encoding="utf-8",
            )
            (metadata_dir / "T3.json").write_text(json.dumps({
                "run_id": run_id,
                "records": [{
                    "candidate_id": "T3",
                    "triggered_by_claim_id": "T3_TRANSDUCTION_SAFETY",
                    "title": "T3 packaging context",
                    "database": "PubMed",
                    "slot_id": "slot-1",
                    "logical_query_id": "query-1",
                    "backend_request_id": "request-1",
                    "query_iteration": 1,
                    "run_id": run_id,
                    "pre_pdf_screen": {"metadata_identity_pass": True},
                }],
            }), encoding="utf-8")
            proof = {
                "claim_id": "T3_TRANSDUCTION_SAFETY",
                "title": "T3 packaging context",
                "source_title": "T3 packaging context",
                "identity_precision": "related_phage",
                "claim_relevance": "context_only",
                "evidence_domain": "transduction_safety",
            }
            trace = compare_scores.build_post_fulltext_candidate_trace_artifact({
                "outputs_dir": str(outputs), "run_id": run_id,
                "literature_database_proof_rows": [proof],
            })

        row = trace["records"][0]
        self.assertEqual(row["final_route"], "rejected")
        self.assertEqual(row["exact_rejection_reason"], "identity_mismatch_after_fulltext")

    def test_controller_backlog_blocks_replan_for_unattempted_exact_fulltext(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            archive = outputs / "archive"
            archive.mkdir(parents=True)
            (archive / "metadata.json").write_text(json.dumps({"records": [{
                "candidate_id": "T7",
                "title": "Bacteriophage T7 lifestyle paper",
                "triggered_by_claim_id": "T7_LYSOGENY_MARKERS",
                "pre_pdf_screen": {
                    "metadata_identity_pass": True,
                    "selected_for_expensive_fulltext": True,
                    "directness_pass": True,
                },
            }]}), encoding="utf-8")
            gate = run_evidence_pipeline.evidence_processing_backlog(
                outputs, {"completed": [{"sample": "T7", "archive_dir": str(archive)}]},
            )

        self.assertFalse(gate["clear_for_replan"])
        self.assertEqual(gate["pending"][0]["state"], "fulltext_attempt_pending")

    def test_failed_only_llm_timeouts_are_not_treated_as_judgment_success(self):
        # A real local-model outage must lead to an evidence-insufficient
        # result, not an integrity error or a phantom cached LLM judgment.
        runtime_profile = {
            "total_runtime_seconds": 1.0,
            "wall_clock_runtime_seconds": 1.0,
            "pipeline_runtime_seconds": 1.0,
            "evidence_improvement_runtime_seconds": 1.0,
            "unaccounted_runtime_seconds": 0.0,
            "unaccounted_runtime_fraction": 0.0,
            "llm_success_runtime_seconds": 0.0,
            "llm_failed_runtime_seconds": 45.0,
            "llm_timeout_runtime_seconds": 45.0,
            "live_llm_calls_runtime_seconds": 45.0,
            "live_llm_calls": 3,
            "finalist_records": 0,
            "judge_finalists_only_requested": True,
            "llm_timeout_budget": 2,
            "timeout_stop_triggered": True,
            "evidence_links_after_filter": 0,
            "claim_links_after_filter": 0,
        }
        run_summary = {
            "total_runtime_seconds": 1.0,
            "wall_clock_runtime_seconds": 1.0,
            "llm_live_calls_attempted": 3,
            "llm_live_calls_succeeded": 0,
            "llm_live_calls_failed": 3,
            "llm_judgments_total_used": 0,
            "llm_timeout_count": 3,
        }
        errors = []

        verify_audit_integrity.verify_runtime_profile(runtime_profile, run_summary, errors)

        self.assertFalse(any("zero finalist records" in error for error in errors))
        self.assertFalse(any("zero filtered evidence" in error for error in errors))
        self.assertFalse(any("timeout count exceeded" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
