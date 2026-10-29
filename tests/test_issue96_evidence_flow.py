import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import verify_audit_integrity  # noqa: E402


class Issue96EvidenceFlowTests(unittest.TestCase):
    def test_candidate_flow_reconciles_canonical_links_and_confidence(self):
        final = {
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {
                    "score_vs_literature_verdict": {"external_validation_confidence": 0.90},
                    "leaf_routes": {
                        "T7_AMR_VIRULENCE": {
                            "fresh_records_returned": 2,
                            "logical_query_ids": ["query-1"],
                            "iteration_traces": [{
                                "identity_survivors": 1,
                                "confidence_before": 0.20,
                            }],
                            "evidence_claim_links": [{
                            "evidence_link_id": "link-1",
                            "evidence_link_verdict": "supports",
                            "consumed": True,
                            "target_leaf_claim_id": "T7_AMR_VIRULENCE",
                            "durable_consumer": {
                                "consumer_type": "material_leaf",
                                "consumer_id": "T7_AMR_VIRULENCE",
                            },
                            "judgment_method": "deterministic",
                            "judgment_event_id": "judgment-1",
                            "passage_ids": ["passage-1"],
                            "verdict_confidence": 0.90,
                            "scientific_work_completed": True,
                        }],
                        },
                    },
                },
            }],
            "literature_database_proof_rows": [{
                "candidate_id": "T7",
                "claim_relevance": "direct",
                "deterministic_paper_json_route": "supports_score_claim",
                "llm_judge_used": True,
                "llm_verdict_consumed": True,
            }],
        }

        flow = compare_scores.build_candidate_evidence_flow(final)

        self.assertEqual(len(flow), 1)
        row = flow[0]
        self.assertEqual(row["candidate_id"], "T7")
        self.assertEqual(row["records_returned"], 2)
        self.assertEqual(row["identity_survivors"], 1)
        self.assertEqual(row["claim_addressing_passages"], 1)
        self.assertEqual(row["deterministic_judgments"], 1)
        self.assertEqual(row["llm_judgments_consumed"], 0)
        self.assertEqual(row["consumed_evidence_links"], 1)
        self.assertEqual(row["confidence_change"], 0.7)

    def test_strict_verifier_rejects_many_queries_without_reconciled_fulltext(self):
        row = {
            "candidate_id": "T7",
            "records_returned": 51,
            "identity_survivors": 2,
            "fulltext_attempts": 0,
            "fulltexts_obtained": 0,
            "claim_addressing_passages": 0,
            "deterministic_judgments": 0,
            "llm_judgments": 0,
            "llm_judgments_consumed": 0,
            "consumed_evidence_links": 0,
            "external_validation_confidence_before": 0.0,
            "external_validation_confidence_after": 0.0,
            "confidence_change": 0.0,
            "logical_queries_executed": 51,
            "fetched_record_count": 51,
            "pre_fulltext_rejections_with_reason": 50,
            "fulltext_eligible_without_attempt": 1,
            "unreconciled_pre_fulltext_records": 1,
            "fulltext_escalation_reconciled": False,
        }
        report = {
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {"leaf_routes": {
                    "T7_AMR_VIRULENCE": {"evidence_claim_links": []},
                }},
            }],
            "candidate_evidence_flow": [row],
        }
        errors = []

        verify_audit_integrity.verify_candidate_evidence_flow(
            [row], report, "## Candidate Evidence Flow", errors,
        )

        self.assertTrue(any("full-text-eligible records were not attempted" in error for error in errors))
        self.assertTrue(any("51+ queries" in error for error in errors))

    def test_database_route_records_do_not_break_zero_result_literature_reconciliation(self):
        final = {
            "ranked_phages": [{
                "phage_id": "Phi29",
                "external_evidence_route": {
                    "score_vs_literature_verdict": {"external_validation_confidence": 0.0},
                    "leaf_routes": {
                        f"Phi29_LEAF_{index}": {
                            "fresh_records_returned": 1,
                            "logical_query_ids": [f"query-{query}" for query in range(index * 17, (index + 1) * 17)],
                            "iteration_traces": [{"identity_survivors": 0, "confidence_before": 0.0}],
                            "evidence_claim_links": [],
                        }
                        for index in range(3)
                    },
                },
            }],
            "literature_database_proof_rows": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            metadata_path = Path(tmp) / "Phi29_iter1.json"
            metadata_path.write_text(json.dumps({"records": [], "rejected_records_preview": []}), encoding="utf-8")
            with mock.patch.object(compare_scores, "current_run_fetch_metadata_paths", return_value=[metadata_path]):
                row = compare_scores.build_candidate_evidence_flow(final)[0]

        self.assertEqual(row["records_returned"], 0)
        self.assertEqual(row["route_records_returned"], 3)
        self.assertEqual(row["non_literature_or_duplicate_route_records"], 3)
        self.assertTrue(row["fulltext_escalation_reconciled"])

    def test_obtained_structured_text_is_an_identity_survivor_not_an_unattempted_record(self):
        final = {
            "ranked_phages": [{
                "phage_id": "T7",
                "external_evidence_route": {
                    "score_vs_literature_verdict": {"external_validation_confidence": 0.0},
                    "leaf_routes": {
                        "T7_AMR_VIRULENCE": {
                            "fresh_records_returned": 1,
                            "logical_query_ids": ["query-1"],
                            "iteration_traces": [{"identity_survivors": 0, "confidence_before": 0.0}],
                            "evidence_claim_links": [],
                        },
                    },
                },
            }],
            "literature_database_proof_rows": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            metadata_path = Path(tmp) / "T7_iter1.json"
            metadata_path.write_text(json.dumps({"records": [{
                "candidate_id": "T7",
                "pmid": "123",
                "title": "Bacteriophage T7 genome annotation",
                "full_text_downloaded": True,
                "pre_pdf_screen": {
                    "metadata_identity_pass": True,
                    "selected_for_expensive_fulltext": True,
                },
            }], "rejected_records_preview": []}), encoding="utf-8")
            with mock.patch.object(compare_scores, "current_run_fetch_metadata_paths", return_value=[metadata_path]):
                row = compare_scores.build_candidate_evidence_flow(final)[0]

        self.assertEqual(row["identity_survivors"], 1)
        self.assertEqual(row["fulltexts_obtained"], 1)
        self.assertEqual(row["fulltext_eligible_without_attempt"], 0)


if __name__ == "__main__":
    unittest.main()
