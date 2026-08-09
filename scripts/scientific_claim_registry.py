"""Versioned scientific claim, capability, routing, and strategy contracts.

The schema adapter owns which claims exist.  This module owns the scientific
meaning of a recognized claim and the registered ways in which that claim may
be investigated.  Candidate names and display labels are deliberately absent
from every registry key.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Callable


CLAIM_REGISTRY_VERSION = "2026-08-09.claim-type-registry-v1"
CAPABILITY_REGISTRY_VERSION = "2026-08-09.evidence-capability-registry-v1"
ROUTER_VERSION = "2026-08-09.claim-capability-router-v1"
STRATEGY_PROVIDER_VERSION = "2026-08-09.strategy-provider-v1"
CACHE_CONTRACT_VERSION = "2026-08-09.scientific-cache-contract-v1"

BASE_LEAF_STATES = (
    "resolved_support",
    "resolved_weakening",
    "resolved_contradiction",
    "terminal_evidence_insufficient",
    "unsupported_claim_capability",
    "technical_blocker",
    "not_applicable",
    "pending_automated_action",
)


@dataclass(frozen=True)
class ClaimTypeContract:
    canonical_type_id: str
    version: str
    scientific_definition: str
    valid_parent_types: tuple[str, ...]
    required_candidate_identity_scope: str
    materiality_behavior: str
    supported_evidence_directions: tuple[str, ...]
    permitted_final_leaf_states: tuple[str, ...]
    fail_closed_consequence: str
    aggregation_semantics: str
    evidence_sufficiency_requirements: tuple[str, ...]
    client_terminology: str
    strict_verifier_requirements: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceCapabilityContract:
    capability_id: str
    capability_version: str
    accepted_claim_types: tuple[str, ...]
    required_inputs: tuple[str, ...]
    candidate_identity_requirements: tuple[str, ...]
    execution_backend: str
    produced_artifact_types: tuple[str, ...]
    applicability_conditions: tuple[str, ...]
    success_states: tuple[str, ...]
    zero_result_semantics: str
    technical_failure_states: tuple[str, ...]
    provenance_requirements: tuple[str, ...]
    cache_contract: tuple[str, ...]
    verifier_contract: tuple[str, ...]
    scientific_limitations: tuple[str, ...]
    route_role: str
    route_priority: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StrategyProviderContract:
    provider_id: str
    provider_version: str
    claim_type_id: str
    capability_id: str
    initial_strategy: str | None
    deterministic_refinement_strategies: tuple[str, ...]
    citation_expansion_eligible: bool
    fulltext_escalation_eligible: bool
    llm_query_replan_eligible: bool
    stop_conditions: tuple[str, ...]

    def strategies(self) -> tuple[str, ...]:
        # Contradiction search is a late deterministic refinement in the
        # accepted lifecycle ladder, after citation/full-text expansion.
        early_refinements = tuple(
            strategy for strategy in self.deterministic_refinement_strategies
            if "contradiction" not in strategy
        )
        late_refinements = tuple(
            strategy for strategy in self.deterministic_refinement_strategies
            if "contradiction" in strategy
        )
        return tuple(dict.fromkeys(filter(None, (
            self.initial_strategy,
            *early_refinements,
            "citation_and_related_record_expansion"
            if self.citation_expansion_eligible else None,
            "alternate_fulltext_route_acquisition"
            if self.fulltext_escalation_eligible else None,
            *late_refinements,
            "llm_materially_distinct_query_proposal"
            if self.llm_query_replan_eligible else None,
            "deterministic_fallback_after_llm_failure"
            if self.llm_query_replan_eligible else None,
        ))))

    def novelty_fingerprint(self, strategy: str, parameters: dict | None = None) -> str:
        payload = {
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "claim_type_id": self.claim_type_id,
            "capability_id": self.capability_id,
            "strategy": strategy,
            "parameters": parameters or {},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:20]

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["strategy_ladder"] = list(self.strategies())
        return row


_RESOLVING_STATES = (
    "resolved_support", "resolved_weakening", "resolved_contradiction",
)

CLAIM_TYPE_REGISTRY: dict[str, ClaimTypeContract] = {
    "amr_virulence": ClaimTypeContract(
        canonical_type_id="amr_virulence",
        version="1.0",
        scientific_definition=(
            "Presence or absence of antimicrobial-resistance, virulence-factor, "
            "or harmful toxin cargo in the candidate genome."
        ),
        valid_parent_types=("genomic_safety",),
        required_candidate_identity_scope=(
            "exact_input_or_traceable_canonical_reference_with_explicit_scope"
        ),
        materiality_behavior="required_material_unless_schema_declares_otherwise",
        supported_evidence_directions=("supports", "weakens", "contradicts"),
        permitted_final_leaf_states=BASE_LEAF_STATES,
        fail_closed_consequence="parent_not_positively_externally_validated",
        aggregation_semantics="material_directional_leaf",
        evidence_sufficiency_requirements=(
            "accepted_registered_capability_artifact",
            "absence_requires_completed_independent_sequence_screen",
            "consumed_evidence_claim_link",
        ),
        client_terminology="AMR, virulence, or toxin cargo",
        strict_verifier_requirements=(
            "screen_identity_and_versions_verified",
            "zero_result_is_not_search_absence",
        ),
    ),
    "genomic_lysogeny_markers": ClaimTypeContract(
        canonical_type_id="genomic_lysogeny_markers",
        version="1.0",
        scientific_definition=(
            "Presence or absence of genomic integration, recombination, "
            "transposition, or other validated lysogeny-marker features."
        ),
        valid_parent_types=("genomic_safety",),
        required_candidate_identity_scope=(
            "exact_input_or_traceable_canonical_reference_with_explicit_scope"
        ),
        materiality_behavior="required_material_unless_schema_declares_otherwise",
        supported_evidence_directions=("supports", "weakens", "contradicts"),
        permitted_final_leaf_states=BASE_LEAF_STATES,
        fail_closed_consequence="parent_not_positively_externally_validated",
        aggregation_semantics="material_directional_leaf",
        evidence_sufficiency_requirements=(
            "accepted_registered_capability_artifact",
            "absence_requires_completed_independent_annotation_marker_screen",
            "consumed_evidence_claim_link",
        ),
        client_terminology="genomic lysogeny markers",
        strict_verifier_requirements=(
            "annotation_screen_identity_and_versions_verified",
            "lifecycle_observation_does_not_imply_marker_absence",
        ),
    ),
    "lifecycle_behaviour": ClaimTypeContract(
        canonical_type_id="lifecycle_behaviour",
        version="1.0",
        scientific_definition=(
            "Observed natural-candidate infection behaviour, including lytic, "
            "temperate, transient, carrier-state, or other explicitly described "
            "lifecycle phenomena without inferring unreported genomic markers."
        ),
        valid_parent_types=("genomic_safety",),
        required_candidate_identity_scope="canonical_reference_entity",
        materiality_behavior="required_material_unless_schema_declares_otherwise",
        supported_evidence_directions=("supports", "weakens", "contradicts"),
        permitted_final_leaf_states=BASE_LEAF_STATES,
        fail_closed_consequence="parent_not_positively_externally_validated",
        aggregation_semantics="material_directional_leaf",
        evidence_sufficiency_requirements=(
            "exact_candidate_claim_addressing_passage",
            "accepted_deterministic_or_llm_judgment",
            "consumed_evidence_claim_link",
        ),
        client_terminology="lifecycle behaviour",
        strict_verifier_requirements=(
            "natural_and_engineered_systems_distinguished",
            "passage_directness_verified",
            "ambiguous_applicability_may_reach_llm",
        ),
    ),
}


def _capability(
    capability_id: str,
    claim_types: tuple[str, ...],
    backend: str,
    artifacts: tuple[str, ...],
    *,
    role: str,
    priority: int,
    zero_result: str,
    limitations: tuple[str, ...] = (),
    required_inputs: tuple[str, ...] = ("candidate_identity", "normalized_claim_contract"),
) -> EvidenceCapabilityContract:
    return EvidenceCapabilityContract(
        capability_id=capability_id,
        capability_version="1.0",
        accepted_claim_types=claim_types,
        required_inputs=required_inputs,
        candidate_identity_requirements=("traceable_candidate_identity",),
        execution_backend=backend,
        produced_artifact_types=artifacts,
        applicability_conditions=("claim_type_registered", "required_inputs_available"),
        success_states=("completed", "successful_zero_result"),
        zero_result_semantics=zero_result,
        technical_failure_states=(
            "runtime_unavailable", "backend_failure", "malformed_output",
            "identity_blocked",
        ),
        provenance_requirements=(
            "capability_id_and_version", "candidate_identity", "input_hashes",
            "backend_or_tool_version", "parameters", "artifact_hash",
        ),
        cache_contract=(
            "schema_adapter_version", "claim_type_and_version",
            "capability_id_and_version", "candidate_reference_identity",
            "sequence_hash", "tool_database_and_parameters",
        ),
        verifier_contract=(
            "route_registered_for_claim_type", "provenance_complete",
            "artifact_semantics_match_claim_type",
        ),
        scientific_limitations=limitations,
        route_role=role,
        route_priority=priority,
    )


CAPABILITY_REGISTRY: dict[str, EvidenceCapabilityContract] = {
    "independent_amr_virulence_sequence_screen": _capability(
        "independent_amr_virulence_sequence_screen", ("amr_virulence",),
        "AMRFinderPlus", ("independent_sequence_screen_result",),
        role="primary", priority=10,
        zero_result="resolving_only_after_successful_bounded_screen",
        limitations=("bounded_to_validated_AMR_and_virulence_output_contract",),
        required_inputs=("candidate_identity", "reference_sequence", "normalized_claim_contract"),
    ),
    "independent_phage_annotation_marker_screen": _capability(
        "independent_phage_annotation_marker_screen",
        ("genomic_lysogeny_markers",), "Pharokka",
        ("independent_genomic_marker_screen_result",),
        role="primary", priority=10,
        zero_result="resolving_only_after_successful_bounded_annotation_screen",
        limitations=("does_not_establish_observed_lifecycle_behaviour",),
        required_inputs=("candidate_identity", "reference_sequence", "normalized_claim_contract"),
    ),
    "authoritative_reference_retrieval": _capability(
        "authoritative_reference_retrieval",
        ("amr_virulence", "genomic_lysogeny_markers"), "NCBI_reference_database",
        ("authoritative_reference_record", "reference_sequence"),
        role="supporting", priority=20,
        zero_result="identity_or_technical_blocker_not_scientific_absence",
        limitations=("reference_entity_may_not_be_exact_DELFI_input",),
    ),
    "literature_search": _capability(
        "literature_search", ("lifecycle_behaviour",),
        "registered_literature_backends", ("canonical_literature_record",),
        role="primary", priority=10,
        zero_result="nonresolving_completed_search_route",
        limitations=("search_absence_never_proves_biological_absence",),
    ),
    "abstract_passage_extraction": _capability(
        "abstract_passage_extraction", ("lifecycle_behaviour",),
        "deterministic_passage_extractor", ("claim_addressing_passage",),
        role="supporting", priority=20,
        zero_result="nonresolving_no_claim_addressing_passage",
    ),
    "fulltext_retrieval": _capability(
        "fulltext_retrieval", ("lifecycle_behaviour",),
        "registered_fulltext_backends", ("fulltext_record", "claim_addressing_passage"),
        role="escalation", priority=30,
        zero_result="nonresolving_fulltext_unavailable",
    ),
    "citation_expansion": _capability(
        "citation_expansion", ("lifecycle_behaviour",),
        "registered_citation_backends", ("related_literature_record",),
        role="escalation", priority=40,
        zero_result="nonresolving_route_exhausted",
    ),
    "related_record_expansion": _capability(
        "related_record_expansion", ("lifecycle_behaviour",),
        "registered_related_record_backends", ("related_literature_record",),
        role="escalation", priority=41,
        zero_result="nonresolving_route_exhausted",
    ),
    "deterministic_evidence_adjudication": _capability(
        "deterministic_evidence_adjudication",
        ("amr_virulence", "genomic_lysogeny_markers", "lifecycle_behaviour"),
        "deterministic_rules", ("evidence_judgment", "evidence_claim_link"),
        role="supporting", priority=50,
        zero_result="nonresolving_no_applicable_deterministic_judgment",
    ),
    "llm_evidence_adjudication": _capability(
        "llm_evidence_adjudication", ("lifecycle_behaviour",),
        "configured_llm_judge", ("evidence_judgment", "evidence_claim_link"),
        role="escalation", priority=60,
        zero_result="nonresolving_llm_not_needed_or_unavailable",
        limitations=("cannot_certify_unknown_claim_type_or_capability",),
    ),
    "llm_query_replanning": _capability(
        "llm_query_replanning", ("lifecycle_behaviour",),
        "configured_llm_query_planner", ("query_strategy_proposal",),
        role="escalation", priority=70,
        zero_result="nonresolving_no_materially_novel_query",
        limitations=("cannot_invent_a_scientific_validation_method",),
    ),
}


STRATEGY_PROVIDER_REGISTRY: dict[str, StrategyProviderContract] = {
    "lifecycle_behaviour": StrategyProviderContract(
        provider_id="lifecycle_literature_strategy_provider",
        provider_version="1.0",
        claim_type_id="lifecycle_behaviour",
        capability_id="literature_search",
        initial_strategy="canonical_name_exact_alias_search",
        deterministic_refinement_strategies=(
            "historical_alias_accession_search",
            "host_plus_phage_lifecycle_search",
            "explicit_lifecycle_terminology_search",
            "candidate_specific_contradiction_search",
        ),
        citation_expansion_eligible=True,
        fulltext_escalation_eligible=True,
        llm_query_replan_eligible=True,
        stop_conditions=(
            "leaf_resolved", "decisive_contradiction", "strategy_exhaustion",
            "scientific_stagnation", "technical_blocker", "global_hard_guard",
        ),
    ),
    "amr_virulence": StrategyProviderContract(
        provider_id="amr_direct_screen_strategy_provider",
        provider_version="1.0",
        claim_type_id="amr_virulence",
        capability_id="independent_amr_virulence_sequence_screen",
        initial_strategy="independent_amr_virulence_sequence_screen",
        deterministic_refinement_strategies=(),
        citation_expansion_eligible=False,
        fulltext_escalation_eligible=False,
        llm_query_replan_eligible=False,
        stop_conditions=("screen_completed", "technical_blocker", "identity_blocked"),
    ),
    "genomic_lysogeny_markers": StrategyProviderContract(
        provider_id="lysogeny_marker_direct_screen_strategy_provider",
        provider_version="1.0",
        claim_type_id="genomic_lysogeny_markers",
        capability_id="independent_phage_annotation_marker_screen",
        initial_strategy="independent_phage_annotation_marker_screen",
        deterministic_refinement_strategies=(),
        citation_expansion_eligible=False,
        fulltext_escalation_eligible=False,
        llm_query_replan_eligible=False,
        stop_conditions=("screen_completed", "technical_blocker", "identity_blocked"),
    ),
}


def get_claim_type(claim_type_id: str | None) -> ClaimTypeContract | None:
    return CLAIM_TYPE_REGISTRY.get(str(claim_type_id or ""))


def get_capability(capability_id: str | None) -> EvidenceCapabilityContract | None:
    return CAPABILITY_REGISTRY.get(str(capability_id or ""))


def get_strategy_provider(claim_type_id: str | None) -> StrategyProviderContract | None:
    return STRATEGY_PROVIDER_REGISTRY.get(str(claim_type_id or ""))


def capabilities_for_claim(claim_type_id: str) -> list[EvidenceCapabilityContract]:
    return sorted(
        (
            capability for capability in CAPABILITY_REGISTRY.values()
            if claim_type_id in capability.accepted_claim_types
        ),
        key=lambda capability: (capability.route_priority, capability.capability_id),
    )


def route_claim(
    normalized_claim: dict,
    candidate_identity: dict | None = None,
    available_runtime_capabilities: set[str] | list[str] | tuple[str, ...] | None = None,
    *,
    selected_run_scope: str | None = None,
    current_evidence_state: dict | None = None,
    adaptive_allocation_state: dict | None = None,
) -> dict[str, Any]:
    """Return the only canonical claim-to-capability routing decision."""
    claim_type_id = str(normalized_claim.get("canonical_claim_type") or "")
    contract = get_claim_type(claim_type_id)
    base = {
        "router_version": ROUTER_VERSION,
        "claim_registry_version": CLAIM_REGISTRY_VERSION,
        "capability_registry_version": CAPABILITY_REGISTRY_VERSION,
        "claim_id": normalized_claim.get("claim_id"),
        "canonical_claim_type": claim_type_id or None,
        "candidate_id": normalized_claim.get("candidate_id"),
        "selected_run_scope": selected_run_scope,
        "current_evidence_state": current_evidence_state or {},
        "adaptive_allocation_state": adaptive_allocation_state or {},
        "applicable_primary_routes": [],
        "supporting_routes": [],
        "escalation_routes": [],
        "blocked_routes": [],
        "inapplicable_routes": [],
        "route_priority": [],
    }
    if contract is None:
        if normalized_claim.get("legacy_schema_compatibility_claim") is True:
            return {
                **base,
                "route_state": "legacy_schema_claim_pending_capability_registration",
                "leaf_state": "pending_automated_action",
                "fail_closed": True,
                "reason": (
                    "legacy_schema_representation_preserved_without_inventing_"
                    "a_scientific_capability"
                ),
            }
        return {
            **base,
            "route_state": "unsupported_material_claim",
            "leaf_state": "unsupported_claim_capability",
            "fail_closed": bool(normalized_claim.get("required_for_positive_validation", True)),
            "reason": "no_registered_claim_type_contract",
        }
    parent_type = normalized_claim.get("parent_type") or normalized_claim.get("score_parent_family")
    if parent_type and parent_type not in contract.valid_parent_types:
        return {
            **base,
            "route_state": "scientifically_inapplicable",
            "leaf_state": "unsupported_claim_capability",
            "fail_closed": bool(normalized_claim.get("required_for_positive_validation", True)),
            "reason": "claim_type_not_valid_for_declared_parent_type",
        }

    available = None if available_runtime_capabilities is None else set(available_runtime_capabilities)
    for capability in capabilities_for_claim(claim_type_id):
        row = capability.to_dict()
        if available is not None and capability.capability_id not in available:
            base["blocked_routes"].append({
                **row,
                "blocker": "registered_capability_runtime_unavailable",
            })
            continue
        key = {
            "primary": "applicable_primary_routes",
            "supporting": "supporting_routes",
            "escalation": "escalation_routes",
        }[capability.route_role]
        base[key].append(row)
        base["route_priority"].append({
            "capability_id": capability.capability_id,
            "route_role": capability.route_role,
            "priority": capability.route_priority,
        })
    if base["applicable_primary_routes"]:
        route_state = "routable"
        leaf_state = "pending_automated_action"
        reason = "registered_primary_capability_available"
    else:
        route_state = "technical_blocker"
        leaf_state = "technical_blocker"
        reason = "known_claim_type_missing_primary_runtime"
    return {
        **base,
        "route_state": route_state,
        "leaf_state": leaf_state,
        "fail_closed": leaf_state != "pending_automated_action",
        "reason": reason,
    }


def applicability_decision(
    claim_declaration: dict,
    candidate_facts: dict | None = None,
    *,
    llm_decider: Callable[[dict, dict], dict] | None = None,
) -> dict[str, Any]:
    """Evaluate explicit applicability rules without treating no evidence as N/A."""
    rule = claim_declaration.get("applicability_rule")
    candidate_facts = candidate_facts or {}
    if not rule:
        return {
            "rule_id": "unconditional_applicability",
            "rule_version": "1.0",
            "decision": "applicable",
            "source": "deterministic",
            "candidate_facts_used": {},
            "provenance": "schema_claim_declaration",
            "verification_result": "verified",
        }
    if not isinstance(rule, dict) or not rule.get("rule_id") or not rule.get("version"):
        return {
            "rule_id": None,
            "rule_version": None,
            "decision": "technical_blocker",
            "source": "deterministic",
            "candidate_facts_used": {},
            "provenance": "invalid_schema_applicability_rule",
            "verification_result": "failed",
        }
    fact = rule.get("candidate_fact")
    operator = rule.get("operator", "equals")
    expected = rule.get("value")
    if fact and fact in candidate_facts and operator in {"equals", "not_equals", "in"}:
        observed = candidate_facts.get(fact)
        applies = (
            observed == expected if operator == "equals" else
            observed != expected if operator == "not_equals" else
            observed in (expected or [])
        )
        return {
            "rule_id": rule["rule_id"],
            "rule_version": str(rule["version"]),
            "decision": "applicable" if applies else "not_applicable",
            "source": "deterministic",
            "candidate_facts_used": {fact: observed},
            "provenance": "candidate_identity_contract",
            "verification_result": "verified",
        }
    if rule.get("llm_allowed") is True and llm_decider is not None:
        result = dict(llm_decider(rule, candidate_facts) or {})
        if result.get("decision") in {"applicable", "not_applicable"}:
            return {
                "rule_id": rule["rule_id"],
                "rule_version": str(rule["version"]),
                "decision": result["decision"],
                "source": "llm",
                "candidate_facts_used": result.get("candidate_facts_used") or {},
                "provenance": result.get("provenance"),
                "verification_result": "pending_strict_verification",
            }
    return {
        "rule_id": rule["rule_id"],
        "rule_version": str(rule["version"]),
        "decision": "pending_automated_action",
        "source": "deterministic",
        "candidate_facts_used": ({fact: candidate_facts.get(fact)} if fact else {}),
        "provenance": "insufficient_candidate_facts_for_declared_rule",
        "verification_result": "unresolved",
    }


def scientific_cache_identity(
    *,
    schema_adapter_version: str,
    claim_type_id: str,
    capability_id: str,
    candidate_identity: dict,
    sequence_hash: str | None = None,
    tool_database_version: dict | None = None,
    parameters: dict | None = None,
    passage_hash: str | None = None,
    deterministic_rules_version: str | None = None,
    llm_contract: dict | None = None,
) -> dict[str, Any]:
    """Build a cache key that cannot silently cross claim/capability meaning."""
    claim = get_claim_type(claim_type_id)
    capability = get_capability(capability_id)
    if claim is None or capability is None or claim_type_id not in capability.accepted_claim_types:
        raise ValueError("cache identity requires a registered compatible claim and capability")
    semantics = {
        "cache_contract_version": CACHE_CONTRACT_VERSION,
        "schema_adapter_version": schema_adapter_version,
        "claim_type_id": claim_type_id,
        "claim_type_version": claim.version,
        "capability_id": capability_id,
        "capability_version": capability.capability_version,
        "candidate_identity": candidate_identity,
        "sequence_hash": sequence_hash,
        "tool_database_version": tool_database_version or {},
        "parameters": parameters or {},
        "passage_hash": passage_hash,
        "deterministic_rules_version": deterministic_rules_version,
        "llm_contract": llm_contract or {},
    }
    digest = hashlib.sha256(
        json.dumps(semantics, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return {**semantics, "scientific_cache_key": digest}


def registry_snapshot() -> dict[str, Any]:
    return {
        "claim_registry_version": CLAIM_REGISTRY_VERSION,
        "capability_registry_version": CAPABILITY_REGISTRY_VERSION,
        "strategy_provider_version": STRATEGY_PROVIDER_VERSION,
        "claims": {
            key: value.to_dict() for key, value in CLAIM_TYPE_REGISTRY.items()
        },
        "capabilities": {
            key: value.to_dict() for key, value in CAPABILITY_REGISTRY.items()
        },
        "strategy_providers": {
            key: value.to_dict()
            for key, value in STRATEGY_PROVIDER_REGISTRY.items()
        },
    }
