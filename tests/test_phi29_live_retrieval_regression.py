import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_scores  # noqa: E402
import evidence_audit  # noqa: E402
import fetch_papers  # noqa: E402


CLAIM_ID = "Phi29_LIFECYCLE_BEHAVIOUR"
PARENT_ID = "Phi29_GENOMIC_SAFETY_SCORE"
ORACLE = (
    ROOT / "tests" / "fixtures" / "phi29_lifecycle"
    / "live_retrieval_oracle.json"
)


class Phi29LiveRetrievalRegression(unittest.TestCase):
    def claim_spec(self):
        return {
            "claim_id": CLAIM_ID,
            "claim_text": (
                "Phi29 has a reported lytic/non-lysogenic lifecycle "
                "interpretation."
            ),
            "claim_type": "temperate_lifestyle_risk",
            "claim_scope": "observed_lifecycle_behavior",
            "semantic_domain": "lysogeny_lifestyle",
            "score_component_key": "lifecycle_behaviour",
            "parent_claim_id": PARENT_ID,
            "score_parent_family": "genomic_safety",
            "material_to_score_parent": True,
            "reported_score_effect": "supports_reported_score",
            "required_evidence_source_types": ["peer_reviewed_literature"],
            "resolving_evidence_source_types": [
                "exact_natural_lifecycle_literature",
                "exact_phage_experimental_characterization",
            ],
        }

    def test_backend_specific_initial_query_can_recall_oracle_wording(self):
        queries = evidence_audit.schema_claim_queries(
            "Phi29", self.claim_spec()
        )
        self.assertEqual(
            queries[0]["strategy_class"],
            "exact_candidate_lifecycle_terminology",
        )
        self.assertEqual(queries[0]["identity_filter_mode"], "already_scoped")
        self.assertIn('"phage Phi29"[Title/Abstract]', queries[0]["pubmed_query"])
        self.assertIn('"lytic cycle"[Title/Abstract]', queries[0]["pubmed_query"])
        self.assertIn('ABSTRACT:"lytic cycle"', queries[0]["europe_pmc_query"])

        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({
                "sample": "Phi29",
                "iteration": 1,
                "requests": [{
                    "claim_id": CLAIM_ID,
                    "leaf_claim_id": CLAIM_ID,
                    "candidate_id": "Phi29",
                    "claim_type": "temperate_lifestyle_risk",
                    "evidence_domain": "lysogeny_lifestyle",
                    "suggested_queries": queries,
                }],
            }), encoding="utf-8")
            pairs = fetch_papers.load_query_plan(
                plan,
                max_queries_per_claim=1,
                identity_bootstrap={
                    "status": "resolved_canonical_reference_entity",
                    "taxonomy_names": ["Bacillus phage phi29"],
                    "accessions": ["NC_011048.1"],
                    "candidate_aliases": ["phage phi29", "Phi29"],
                },
            )
        self.assertEqual(len(pairs), 1)
        self.assertNotIn("NC_011048.1", pairs[0]["pubmed_query"])
        self.assertEqual(
            pairs[0]["identity_filter_mode"], "already_scoped"
        )

    def test_transient_spore_oracle_is_recalled_but_not_consumed(self):
        record = json.loads(ORACLE.read_text(encoding="utf-8"))
        accepted, scope = fetch_papers.accept_record(record, "Phi29")
        self.assertTrue(accepted)
        record["evidence_scope"] = scope
        fetch_papers.classify_abstract_sufficiency(record, "Phi29", {})
        screen = fetch_papers.pre_pdf_screen_record(record, "Phi29")
        self.assertTrue(screen["exact_identity_pass"])
        self.assertTrue(screen["domain_pass"])
        self.assertTrue(screen["directness_pass"])

        spec = self.claim_spec()
        phage = {
            "phage_id": "Phi29",
            "raw_fields": {"lysogeny": False, "integrase": False},
            "claim_spec_contract": {"material_claim_specs": [spec]},
            "literature_evidence_items": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            metadata = output / "targeted_fetch_metadata"
            metadata.mkdir()
            record.pop("candidate_id")
            (metadata / "Phi29_iter1.json").write_text(json.dumps({
                "sample": "Phi29",
                "run_id": "live-retrieval-oracle",
                "record_occurrence_ledger": [record],
            }), encoding="utf-8")
            processed = compare_scores.current_run_processed_fetch_records({
                "outputs_dir": str(output),
                "ranked_phages": [phage],
            })
            self.assertEqual(len(processed), 1)
            self.assertEqual(processed[0]["candidate_id"], "Phi29")
            compare_scores.attach_current_run_fetch_evidence([phage], output)

        self.assertEqual(phage["literature_evidence_items"], [])


if __name__ == "__main__":
    unittest.main()
