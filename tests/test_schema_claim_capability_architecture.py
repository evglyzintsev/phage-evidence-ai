import ast
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import adaptive_evidence_allocator as allocator  # noqa: E402
import claim_spec  # noqa: E402
import compare_scores  # noqa: E402
import run_evidence_pipeline  # noqa: E402
import scientific_claim_registry as registry  # noqa: E402
import verify_audit_integrity  # noqa: E402


def declared_payload(child_count=3, *, candidate="UnseenPhage", children=None, facts=None):
    default_types = (
        "amr_virulence",
        "genomic_lysogeny_markers",
        "lifecycle_behaviour",
    )
    if children is None:
        children = [
            {
                "claim_id": f"{candidate}_CLAIM_{index}",
                "canonical_claim_type": default_types[(index - 1) % len(default_types)],
                "source_path": f"/declared_values/value_{index}",
                "source_field": f"value_{index}",
                "role": "material",
            }
            for index in range(1, child_count + 1)
        ]
    return {
        "sample": candidate,
        "declared_values": {
            f"value_{index}": False for index in range(1, child_count + 1)
        },
        "genomic_safety_score": {"value": 1.0},
        "candidate_facts": facts or {},
        "score_schema": {
            "schema_id": "fixture.variable-safety",
            "schema_version": "fixture-1",
            "parents": [{
                "parent_id": f"{candidate}_DECLARED_SAFETY",
                "parent_type": "genomic_safety",
                "display_label": "Declared safety",
                "source_path": "/genomic_safety_score",
                "confidence_target": 0.90,
                "children": children,
            }],
        },
    }


class SchemaClaimCapabilityArchitectureTests(unittest.TestCase):
    def test_registry_contracts_are_versioned_and_candidate_neutral(self):
        snapshot = registry.registry_snapshot()
        self.assertEqual(
            set(snapshot["claims"]),
            {"amr_virulence", "genomic_lysogeny_markers", "lifecycle_behaviour"},
        )
        for claim_type, contract in snapshot["claims"].items():
            self.assertEqual(contract["canonical_type_id"], claim_type)
            self.assertTrue(contract["version"])
            self.assertNotIn("Phi29", str(contract))
            self.assertNotIn("T3", str(contract))
            self.assertNotIn("T7", str(contract))

    def test_declared_schema_is_sole_topology_owner_for_variable_counts(self):
        for child_count in (1, 2, 3, 4, 6):
            with self.subTest(child_count=child_count):
                contract = claim_spec.extract_material_claim_specs(
                    declared_payload(child_count)
                )
                parent = contract["score_parent_claim_specs"][0]
                self.assertEqual(len(parent["child_claim_ids"]), child_count)
                self.assertEqual(len(parent["required_leaf_claim_ids"]), child_count)
                self.assertEqual(parent["applicable_material_child_count"], child_count)
                self.assertEqual(contract["material_claim_count"], child_count)

    def test_optional_and_verified_not_applicable_children_leave_denominator(self):
        children = [
            {
                "claim_id": "Diverse_AMR",
                "canonical_claim_type": "amr_virulence",
                "source_path": "/declared_values/value_1",
                "role": "material",
            },
            {
                "claim_id": "Diverse_LIFECYCLE",
                "canonical_claim_type": "lifecycle_behaviour",
                "source_path": "/declared_values/value_2",
                "role": "optional",
            },
            {
                "claim_id": "Diverse_CONDITIONAL",
                "canonical_claim_type": "genomic_lysogeny_markers",
                "source_path": "/declared_values/value_3",
                "role": "conditional",
                "applicability_rule": {
                    "rule_id": "host-is-bacillus",
                    "version": "1",
                    "candidate_fact": "host",
                    "operator": "equals",
                    "value": "Bacillus",
                },
            },
        ]
        contract = claim_spec.extract_material_claim_specs(
            declared_payload(3, candidate="Diverse", children=children, facts={"host": "E. coli"})
        )
        parent = contract["score_parent_claim_specs"][0]
        self.assertEqual(parent["required_leaf_claim_ids"], ["Diverse_AMR"])
        self.assertEqual(parent["not_applicable_child_claim_ids"], ["Diverse_CONDITIONAL"])
        self.assertEqual(parent["child_claim_ids"], [
            "Diverse_AMR", "Diverse_LIFECYCLE", "Diverse_CONDITIONAL",
        ])
        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(
            "Diverse", declared_payload(
                3, candidate="Diverse", children=children, facts={"host": "E. coli"}
            ), [],
        )
        self.assertEqual([row["leaf_claim_id"] for row in requests], ["Diverse_AMR"])

    def test_conditional_applicable_child_enters_declared_denominator(self):
        children = [{
            "claim_id": "Conditional_MARKERS",
            "canonical_claim_type": "genomic_lysogeny_markers",
            "source_path": "/declared_values/value_1",
            "role": "conditional",
            "applicability_rule": {
                "rule_id": "host-is-bacillus",
                "version": "1",
                "candidate_fact": "host",
                "operator": "equals",
                "value": "Bacillus",
            },
        }]
        payload = declared_payload(
            1, candidate="Conditional", children=children,
            facts={"host": "Bacillus"},
        )
        parent = claim_spec.extract_material_claim_specs(payload)[
            "score_parent_claim_specs"
        ][0]
        self.assertEqual(parent["required_leaf_claim_ids"], ["Conditional_MARKERS"])
        self.assertEqual(parent["not_applicable_child_claim_ids"], [])

    def test_registered_composition_without_lifecycle_needs_no_special_case(self):
        children = [
            {
                "claim_id": "NoLifecycle_AMR",
                "canonical_claim_type": "amr_virulence",
                "source_path": "/declared_values/value_1",
                "role": "material",
            },
            {
                "claim_id": "NoLifecycle_MARKERS",
                "canonical_claim_type": "genomic_lysogeny_markers",
                "source_path": "/declared_values/value_2",
                "role": "material",
            },
        ]
        payload = declared_payload(
            2, candidate="NoLifecycle", children=children,
        )
        contract = claim_spec.extract_material_claim_specs(payload)
        self.assertEqual(
            contract["score_parent_claim_specs"][0]["required_leaf_claim_ids"],
            ["NoLifecycle_AMR", "NoLifecycle_MARKERS"],
        )
        self.assertEqual(
            {
                route["applicable_primary_routes"][0]["capability_id"]
                for route in contract["claim_capability_routes"].values()
            },
            {
                "independent_amr_virulence_sequence_screen",
                "independent_phage_annotation_marker_screen",
            },
        )

    def test_unknown_material_claim_is_visible_unrouted_and_fail_closed(self):
        payload = declared_payload(1, children=[{
            "claim_id": "UnseenPhage_NOVEL_PACKAGING_HAZARD",
            "canonical_claim_type": "novel_packaging_hazard",
            "source_path": "/declared_values/value_1",
            "role": "material",
        }])
        contract = claim_spec.extract_material_claim_specs(payload)
        parent = contract["score_parent_claim_specs"][0]
        route = contract["claim_capability_routes"][
            "UnseenPhage_NOVEL_PACKAGING_HAZARD"
        ]
        self.assertEqual(route["route_state"], "unsupported_material_claim")
        self.assertEqual(route["leaf_state"], "unsupported_claim_capability")
        self.assertFalse(route["applicable_primary_routes"])
        self.assertTrue(parent["positive_validation_blocked"])
        self.assertEqual(
            parent["unsupported_material_claim_ids"],
            ["UnseenPhage_NOVEL_PACKAGING_HAZARD"],
        )
        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(
            "UnseenPhage", payload, [],
        )
        self.assertEqual(len(requests), 1)
        self.assertFalse(requests[0]["fetch_allowed"])
        self.assertEqual(requests[0]["suggested_queries"], [])
        errors = []
        verify_audit_integrity.verify_schema_claim_capability_contracts({
            "ranked_phages": [{
                "phage_id": "UnseenPhage",
                "claim_spec_contract": contract,
                "external_evidence_route": {
                    "leaf_routes": {
                        "UnseenPhage_NOVEL_PACKAGING_HAZARD": {
                            "terminal_state": "unsupported_claim_capability",
                            "unsupported_material_claim": True,
                        },
                    },
                },
                "score_vs_literature_verdict": {
                    "score_parent_verdicts": {
                        parent["parent_id"]: {
                            "positive_external_validation_achieved": False,
                        },
                    },
                },
            }],
        }, errors)
        self.assertEqual(errors, [])

    def test_unknown_optional_claim_is_visible_but_not_completion_blocking(self):
        payload = declared_payload(1, children=[{
            "claim_id": "UnseenPhage_OPTIONAL_NOVEL_MEASUREMENT",
            "canonical_claim_type": "novel_optional_measurement",
            "source_path": "/declared_values/value_1",
            "role": "optional",
        }])
        contract = claim_spec.extract_material_claim_specs(payload)
        parent = contract["score_parent_claim_specs"][0]
        self.assertEqual(parent["required_leaf_claim_ids"], [])
        self.assertEqual(parent["unsupported_material_claim_ids"], [])
        self.assertFalse(parent["positive_validation_blocked"])
        self.assertFalse(contract["completion_blocked"])
        self.assertEqual(
            contract["claim_capability_routes"]
            ["UnseenPhage_OPTIONAL_NOVEL_MEASUREMENT"]["route_state"],
            "unsupported_material_claim",
        )
        requests = run_evidence_pipeline.ensure_independent_score_leaf_requests(
            "UnseenPhage", payload, [],
        )
        self.assertEqual(requests, [])

    def test_known_claim_missing_runtime_is_a_technical_blocker(self):
        route = registry.route_claim(
            {
                "claim_id": "X_AMR",
                "candidate_id": "X",
                "canonical_claim_type": "amr_virulence",
                "parent_type": "genomic_safety",
                "required_for_positive_validation": True,
            },
            {"candidate_id": "X"},
            available_runtime_capabilities=set(),
        )
        self.assertEqual(route["route_state"], "technical_blocker")
        self.assertEqual(route["leaf_state"], "technical_blocker")
        self.assertTrue(route["blocked_routes"])

    def test_registered_routes_and_llm_eligibility_are_claim_specific(self):
        amr = registry.route_claim({
            "claim_id": "X_A", "candidate_id": "X",
            "canonical_claim_type": "amr_virulence", "parent_type": "genomic_safety",
        })
        lifecycle = registry.route_claim({
            "claim_id": "X_L", "candidate_id": "X",
            "canonical_claim_type": "lifecycle_behaviour", "parent_type": "genomic_safety",
        })
        self.assertEqual(
            amr["applicable_primary_routes"][0]["capability_id"],
            "independent_amr_virulence_sequence_screen",
        )
        self.assertFalse(any(
            row["capability_id"].startswith("llm_")
            for row in amr["escalation_routes"]
        ))
        self.assertIn(
            "llm_evidence_adjudication",
            {row["capability_id"] for row in lifecycle["escalation_routes"]},
        )

    def test_generic_parent_aggregation_uses_roles_not_child_names(self):
        contract = claim_spec.extract_material_claim_specs(declared_payload(4))
        parent = contract["score_parent_claim_specs"][0]
        rows = [{
            "claim_id": claim_id,
            "state": "resolved_support",
            "directional_confidence": {"supports": 0.95},
        } for claim_id in parent["required_leaf_claim_ids"]]
        aggregate = compare_scores.aggregate_schema_parent(parent, rows)
        self.assertEqual(aggregate["verdict"], "supported")
        self.assertEqual(aggregate["applicable_denominator"], 4)
        rows[-1]["state"] = "unsupported_claim_capability"
        aggregate = compare_scores.aggregate_schema_parent(parent, rows)
        self.assertEqual(aggregate["verdict"], "not_fully_externally_validated")
        self.assertFalse(aggregate["positive_external_validation_achieved"])

    def test_allocator_uses_registered_strategy_provider_for_arbitrary_candidate(self):
        args = Namespace(
            max_queries_per_claim=2, base_max_targeted_iterations=1,
            max_records_per_claim=5, max_fulltext_per_claim=4,
            max_llm_query_replans_per_claim=3, max_llm_calls_per_claim=4,
            max_total_improvement_seconds=900, max_backend_queries_total=100,
            max_live_llm_calls_total=10, max_repeated_backend_failures=3,
            max_stagnant_strategy_rounds=2,
        )
        ledger = allocator.new_ledger(args)
        claim = allocator.ensure_claim(
            ledger, "Unseen_AMR", allocator.initial_soft_allocation(args),
            canonical_claim_type="amr_virulence", material=True,
        )
        strategy = allocator.next_material_strategy(
            claim, {}, capabilities={"independent_amr_virulence_sequence_screen"},
        )
        self.assertEqual(
            strategy["strategy"], "independent_amr_virulence_sequence_screen",
        )
        self.assertEqual(
            claim["strategy_provider_id"], "amr_direct_screen_strategy_provider",
        )
        decision = allocator.decide_extension(
            ledger,
            "Unseen_AMR",
            {"more_fetching_can_help": True},
            usage={},
            capabilities={"independent_amr_virulence_sequence_screen"},
            proposed_strategy=strategy,
        )
        self.assertTrue(decision["granted"])
        exhausted = allocator.decide_extension(
            ledger,
            "Unseen_AMR",
            {"more_fetching_can_help": True},
            usage={},
            capabilities={"independent_amr_virulence_sequence_screen"},
        )
        self.assertFalse(exhausted["granted"])
        self.assertEqual(
            exhausted["stop_classification"], "scientific_stagnation",
        )

    def test_cache_identity_changes_across_claim_or_capability_semantics(self):
        common = {
            "schema_adapter_version": "fixture-adapter/1",
            "candidate_identity": {"candidate_id": "X", "accession": "NC_X.1"},
            "sequence_hash": "a" * 64,
        }
        amr = registry.scientific_cache_identity(
            **common,
            claim_type_id="amr_virulence",
            capability_id="independent_amr_virulence_sequence_screen",
        )
        markers = registry.scientific_cache_identity(
            **common,
            claim_type_id="genomic_lysogeny_markers",
            capability_id="independent_phage_annotation_marker_screen",
        )
        self.assertNotEqual(amr["scientific_cache_key"], markers["scientific_cache_key"])

    def test_disabled_llm_triage_does_not_report_unexecutable_planned_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "evidence_pipeline_run.json").write_text(json.dumps({
                "phases": {
                    "llm_borderline_triage": {
                        "iteration": 1,
                        "llm_triage_enabled": False,
                        "llm_triage_candidates": 1,
                        "llm_triage_calls_planned": 1,
                        "llm_triage_calls_attempted": 0,
                        "llm_triage_skip_reason": "explicitly_disabled_by_cli",
                        "items": [],
                    },
                },
            }), encoding="utf-8")
            trace = compare_scores.build_llm_triage_trace_artifact({
                "outputs_dir": str(outputs),
                "post_fulltext_candidate_trace": {"records": []},
            })

        self.assertEqual(trace["summary"]["llm_triage_candidates"], 1)
        self.assertEqual(trace["summary"]["llm_triage_calls_planned"], 0)
        self.assertEqual(trace["summary"]["evidence_items_planned"], 0)

    def test_production_has_no_named_candidate_scientific_branch(self):
        approved_identity_or_compatibility_modules = {
            "reference_identity.py", "screening_capabilities.py",
        }
        violations = []
        for path in (ROOT / "scripts").glob("*.py"):
            if path.name in approved_identity_or_compatibility_modules:
                continue
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.If, ast.IfExp)):
                    continue
                string_literals = {
                    str(child.value).lower()
                    for child in ast.walk(node.test)
                    if isinstance(child, ast.Constant)
                    and isinstance(child.value, str)
                }
                if string_literals & {"phi29", "t3", "t7"}:
                    violations.append(
                        f"{path.name}:{node.lineno}:{sorted(string_literals)}"
                    )
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
