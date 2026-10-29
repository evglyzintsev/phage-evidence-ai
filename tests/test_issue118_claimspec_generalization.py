import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import claim_spec
import compare_scores
import evidence_audit
import fetch_papers
import reference_identity
import run_evidence_pipeline


FIXTURE = ROOT / "tests" / "fixtures" / "issue118_claimspec_cases.json"


class Issue118ClaimSpecGeneralizationTests(unittest.TestCase):
    def candidates(self):
        return json.loads(FIXTURE.read_text(encoding="utf-8"))["candidates"]

    def test_claimspec_contract_has_every_required_field(self):
        contract = claim_spec.extract_material_claim_specs(self.candidates()[0])
        required = {
            "claim_id", "candidate_id", "source_json_path", "reported_value", "claim_text",
            "semantic_domain", "claim_direction", "score_materiality", "reported_score_effect",
            "ranking_materiality", "required_evidence_source_types", "resolving_evidence_source_types",
            "synonyms", "deterministic_rules", "llm_judge_allowed", "parent_claim_id",
            "score_parent_family", "score_component_key", "material_to_score_parent",
            "required_for_positive_validation", "optional_context", "diagnostic_only",
            "claim_scope", "comparison_policy", "identity_scope_required",
            "aggregate_parent_claim_ids", "schema_adapter_version",
        }
        self.assertEqual(set(contract["material_claim_specs"][0]), required)

    def test_ten_candidates_have_dynamic_not_candidate_count_times_three_denominator(self):
        inventory = claim_spec.claim_spec_inventory(self.candidates())
        actual = sum(len(claim_spec.leaf_claim_specs(candidate)) for candidate in self.candidates())
        self.assertEqual(inventory["candidate_count"], 10)
        self.assertEqual(inventory["required_material_claim_count"], actual)
        self.assertNotEqual(actual, 30)

    def test_new_boolean_material_field_blocks_but_nonmaterial_field_does_not(self):
        material = claim_spec.extract_material_claim_specs(self.candidates()[6])
        nonmaterial = claim_spec.extract_material_claim_specs(self.candidates()[7])
        self.assertTrue(material["completion_blocked"])
        self.assertEqual(material["unmapped_material_claims"][0]["semantic_domain"], "unmapped_material")
        self.assertFalse(nonmaterial["completion_blocked"])
        self.assertIn("lab_batch", nonmaterial["ignored_nonmaterial_fields"])

    def test_new_numeric_component_is_material_and_queryable(self):
        payload = self.candidates()[5]
        spec = claim_spec.leaf_claim_specs(payload)[0]
        self.assertEqual(spec["semantic_domain"], "score_component")
        self.assertEqual(spec["reported_value"], 0.83)
        queries = fetch_papers.build_queries(payload)
        self.assertTrue(queries)
        self.assertEqual(queries[0]["candidate_id"], "NovelPhage-F")

    def test_v2_renamed_fields_are_mapped_by_versioned_adapter(self):
        contract = claim_spec.extract_material_claim_specs(self.candidates()[8])
        self.assertEqual(contract["schema_adapter_version"], "DelfiReportedFieldsV2Adapter/2.0")
        domains = {spec["semantic_domain"] for spec in contract["material_claim_specs"]}
        self.assertEqual(domains, {"amr_virulence", "lysogeny_lifestyle"})

    def test_parent_children_and_required_denominator_are_dynamic(self):
        phage = {"phage_id": "NovelPhage-F", "score_components": {"infectivity_index": 0.83}}
        claims = compare_scores.reported_score_claims_from_phage(phage)
        leaves = [claim for claim in claims if claim.get("aggregation_role") == "independent_material_claim"]
        parent = next(claim for claim in claims if claim.get("claim_type") == "score_reliability")
        self.assertEqual(parent["required_leaf_claim_ids"], [leaf["leaf_claim_id"] for leaf in leaves])
        self.assertEqual(compare_scores.canonical_score_leaf_ids("NovelPhage-F", claims), parent["required_leaf_claim_ids"])

    def test_absence_claim_generates_positive_contradiction_search(self):
        payload = self.candidates()[0]
        claims = evidence_audit.extract_claims_from_score(payload)
        claim = claims[0]
        self.assertEqual(claim["claim_direction"], "absence")
        queries = evidence_audit.schema_claim_queries(payload["sample"], claim)
        self.assertTrue(any("detected present risk" in query for query in queries))

    def test_runtime_materializes_only_actual_adapter_leaves(self):
        payload = self.candidates()[0]
        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(payload["sample"], payload, [])
        self.assertEqual([request["leaf_claim_id"] for request in requests], ["NovelPhage-A_AMR_VIRULENCE"])
        self.assertNotIn("TRANSDUCTION", json.dumps(requests))

    def test_genomic_marker_screen_contract_is_candidate_agnostic(self):
        spec = claim_spec.leaf_claim_specs(self.candidates()[1])[0]
        self.assertEqual(spec["candidate_id"], "NovelPhage-B")
        self.assertIn(
            "independent_genomic_marker_screen",
            spec["required_evidence_source_types"],
        )
        self.assertIn(
            "independent_genomic_marker_screen",
            spec["resolving_evidence_source_types"],
        )

    def test_versioned_registry_and_reported_accession_preserve_provenance(self):
        registry = reference_identity.load_reference_identity_registry()
        self.assertEqual(registry["t3"]["accession"], "NC_003298.1")
        self.assertEqual(registry["t7"]["accession"], "NC_001604.1")

        resolver = reference_identity.CandidateIdentityResolver()
        resolved = resolver.resolve({"candidate_label": "T3"})
        unseen = resolver.resolve({
            "candidate_label": "UnseenPhage",
            "reported_accession": "NC_UNSEEN.1",
            "aliases": ["Unseen phage isolate U"],
            "host": "Fixture host",
            "strain": "Fixture strain",
        })
        self.assertEqual(resolved["canonical_reference_accession"], "NC_003298.1")
        self.assertEqual(unseen["reported_accession"], "NC_UNSEEN.1")
        self.assertEqual(unseen["canonical_reference_accession"], "NC_UNSEEN.1")
        self.assertEqual(unseen["candidate_id"], "UnseenPhage")
        self.assertEqual(
            unseen["host_strain_metadata"],
            {"host": "Fixture host", "strain": "Fixture strain"},
        )
        self.assertIn("reported_DELFI_accession", unseen["identity_source"])

    def test_generic_identity_resolver_retains_ambiguity_and_rejects_derivative(self):
        resolver = reference_identity.CandidateIdentityResolver()
        ambiguous = resolver.resolve(
            {"candidate_label": "NovelPhage-X"},
            external_records=[
                {"accession": "NC_1", "canonical_name": "Phage X alpha", "source": "NCBI"},
                {"accession": "NC_2", "canonical_name": "Phage X beta", "source": "NCBI"},
            ],
        )
        derivative = resolver.resolve({"candidate_label": "T7 engineered derivative"})
        self.assertEqual(ambiguous["status"], "ambiguous_identity")
        self.assertTrue(ambiguous["ambiguity_retained"])
        self.assertEqual(derivative["status"], "engineered_or_derivative_identity")
        self.assertFalse(derivative["exact_delfi_input_identity_proven"])

    def test_unmapped_material_claim_cannot_default_to_complete(self):
        claim = evidence_audit.extract_claims_from_score(self.candidates()[6])[0]
        result = evidence_audit.judge_claim_deterministically(claim, [], [])
        self.assertEqual(result["verdict"], "UNMAPPED_MATERIAL_CLAIM")
        self.assertTrue(result["affects_ranking"])
        self.assertTrue(result["completion_blocking"])
        self.assertFalse(result["client_publishable"])


if __name__ == "__main__":
    unittest.main()
