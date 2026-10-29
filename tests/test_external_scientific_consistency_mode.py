import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import fetch_papers  # noqa: E402
import run_evidence_pipeline  # noqa: E402


class ExternalScientificConsistencyModeTests(unittest.TestCase):
    def test_named_reference_identity_is_separate_from_delfi_input_identity(self):
        contract = compare_scores.build_candidate_identity_contract_artifact([{
            "phage_id": "T7",
            "input_files": {"score_file": "reports/T7_score.json"},
        }])["candidates"][0]

        self.assertEqual(contract["canonical_name"], "Enterobacteria phage T7")
        self.assertEqual(contract["canonical_reference_accessions"], ["NC_001604.1"])
        self.assertEqual(contract["candidate_identity_confidence"], 0.95)
        self.assertFalse(contract["exact_delfi_input_identity_proven"])
        self.assertIsNone(contract["exact_delfi_input_hash"])

    def test_search_terms_include_resolved_alias_and_accession_without_fasta(self):
        terms = run_evidence_pipeline.score_identity_terms({"sample": "T7"}, "T7")

        self.assertIn("Enterobacteria phage T7", terms)
        self.assertIn("NC_001604.1", terms)
        self.assertIn("bacteriophage t7", terms)

    def test_fetch_bootstrap_uses_canonical_reference_not_noisy_search_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "identity_bootstrap.json").write_text(
                '{"status": "ambiguous", "accessions": ["wrong-reference"]}',
                encoding="utf-8",
            )
            bootstrap = fetch_papers.bootstrap_candidate_identity("T7", path)

        self.assertEqual(bootstrap["status"], "resolved_canonical_reference_entity")
        self.assertEqual(bootstrap["accessions"], ["NC_001604.1"])
        self.assertFalse(bootstrap["exact_delfi_input_identity_proven"])

    def test_canonical_reference_evidence_can_validate_named_candidate_without_input_proof(self):
        def resolved_leaf(leaf_id):
            evidence_id = "evidence-" + leaf_id
            return {
                "confidence": 0.90,
                "terminal_state": "target_reached",
                "leaf_audits_terminal": True,
                "logical_queries_executed": 2,
                "comprehensive_literature_search_completed": True,
                "literature_source_failures": [],
                "iteration_traces": [
                    {"query_diff_reason": f"strategy-{index}"}
                    for index in range(8)
                ],
                "external_validation_achieved": True,
                "evidence_claim_links": [{
                    "evidence_link_id": "link-" + leaf_id,
                    "evidence_id": evidence_id,
                    "canonical_evidence_id": evidence_id,
                    "candidate_id": "T7",
                    "claim_id": leaf_id,
                    "source_type": "exact_candidate_literature",
                    "evidence_link_verdict": "supports",
                    "consumed": True,
                    "passage_ids": ["passage-" + leaf_id],
                    "judgment_method": "deterministic",
                    "judgment_event_id": "judgment-" + leaf_id,
                    "reason": "explicit exact-reference passage",
                    "verdict_confidence": 0.90,
                    "fulltext_checked": True,
                    "evidence_identity_scope": "canonical_reference_entity",
                    "canonical_reference_accession": "NC_001604.1",
                    "exact_delfi_input_identity_proven": False,
                }],
            }

        leaf_routes = {
            leaf_id: resolved_leaf(leaf_id)
            for leaf_id in (
                "T7_AMR_VIRULENCE",
                "T7_LYSOGENY_MARKERS",
                "T7_TRANSDUCTION_SAFETY",
            )
        }
        verdict = compare_scores.score_vs_literature_verdict("T7", leaf_routes, 0.90)

        self.assertEqual(verdict["score_consistency_verdict"], "consistent_with_external_evidence")
        self.assertEqual(verdict["external_validation_confidence"], 0.90)
        self.assertTrue(verdict["classification_target_achieved"])


if __name__ == "__main__":
    unittest.main()
