"""Schema-driven extraction of material claims from DELFI score payloads.

The pipeline core consumes :class:`ClaimSpec` objects and never needs to know
literal DELFI marker field names.  Versioned adapters own those mappings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import re
from typing import Any

import scientific_claim_registry


CLAIM_SPEC_SCHEMA_VERSION = "2026-07-22.claim-spec-score-parent-v2"
SCHEMA_TOPOLOGY_CONTRACT_VERSION = "2026-08-09.schema-topology-v1"

SCORE_FAMILY_FIELDS = {
    "genomic_safety": "genomic_safety_score",
    "genome_quality": "genome_quality_score",
    "annotation_confidence": "annotation_confidence_score",
    "phage_quality": "phage_quality_score",
}
SCORE_FAMILY_SUFFIXES = {
    "genomic_safety": "GENOMIC_SAFETY_SCORE",
    "genome_quality": "GENOME_QUALITY_SCORE",
    "annotation_confidence": "ANNOTATION_CONFIDENCE_SCORE",
    "phage_quality": "PHAGE_QUALITY_SCORE",
}
SCORE_FAMILY_ALIASES = {
    "genomic_safety": "genomic_safety",
    "genomic_safety_score": "genomic_safety",
    "hard_safety": "genomic_safety",
    "genome_quality": "genome_quality",
    "genome_quality_score": "genome_quality",
    "annotation": "annotation_confidence",
    "annotation_confidence": "annotation_confidence",
    "annotation_confidence_score": "annotation_confidence",
    "overall": "phage_quality",
    "overall_quality": "phage_quality",
    "phage_quality": "phage_quality",
    "phage_quality_score": "phage_quality",
    "reported_score": "phage_quality",
}


def _slug(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_")
    return text.upper() or "UNNAMED"


def _score_value(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("value")
    return value


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _json_pointer_value(payload: dict, path: str, default=None):
    if not str(path or "").startswith("/"):
        return payload.get(str(path), default)
    value: Any = payload
    for part in str(path).split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    return value


@dataclass(frozen=True)
class ClaimSpec:
    claim_id: str
    candidate_id: str
    source_json_path: Any
    reported_value: Any
    claim_text: str
    semantic_domain: str
    claim_direction: str
    score_materiality: str
    reported_score_effect: str
    ranking_materiality: bool
    required_evidence_source_types: list[str]
    resolving_evidence_source_types: list[str]
    synonyms: list[str]
    deterministic_rules: list[str]
    llm_judge_allowed: bool
    parent_claim_id: str | None
    score_parent_family: str | None
    score_component_key: str
    material_to_score_parent: bool
    required_for_positive_validation: bool
    optional_context: bool
    diagnostic_only: bool
    claim_scope: str
    comparison_policy: dict[str, Any]
    identity_scope_required: str
    aggregate_parent_claim_ids: list[str]
    schema_adapter_version: str

    def to_dict(self) -> dict:
        return asdict(self)


DOMAIN_EVIDENCE_POLICY = {
    "amr_virulence": {
        "required": ["authoritative_genome_annotation_database", "peer_reviewed_literature"],
        "resolving": ["authoritative_genome_annotation_database", "independent_sequence_screen", "exact_phage_experimental_characterization"],
        "synonyms": ["antimicrobial resistance", "antibiotic resistance", "virulence factor", "toxin gene"],
        "rules": ["exact_candidate_required", "absence_requires_explicit_genome_screen"],
    },
    "lysogeny_lifestyle": {
        "required": ["peer_reviewed_literature", "authoritative_genome_annotation_database"],
        "resolving": ["exact_phage_experimental_characterization", "peer_reviewed_full_text", "authoritative_genome_annotation_database"],
        "synonyms": ["lysogeny", "temperate lifestyle", "integrase", "prophage", "recombinase"],
        "rules": ["exact_candidate_required", "reject_media_and_reagent_context", "absence_searches_for_contradiction"],
    },
    "transduction_safety": {
        "required": ["peer_reviewed_literature", "authoritative_genome_annotation_database"],
        "resolving": ["exact_phage_experimental_characterization", "peer_reviewed_full_text", "independent_sequence_screen"],
        "synonyms": ["generalized transduction", "horizontal gene transfer", "lateral gene transfer", "packaging"],
        "rules": ["exact_candidate_required", "reject_engineered_packaging_vectors", "absence_searches_for_contradiction"],
    },
    "genome_quality": {
        "required": ["authoritative_external_database_record", "published_genome_annotation"],
        "resolving": ["authoritative_external_database_record", "published_genome_annotation"],
        "synonyms": ["complete genome", "genome assembly", "completeness", "contamination"],
        "rules": ["exact_candidate_required", "reported_score_value_is_not_external_evidence"],
    },
    "annotation": {
        "required": ["published_genome_annotation", "authoritative_external_database_record"],
        "resolving": ["published_genome_annotation", "authoritative_genome_annotation_database"],
        "synonyms": ["genome annotation", "coding sequences", "hypothetical proteins", "core proteins"],
        "rules": ["exact_candidate_required", "reported_annotation_is_not_external_evidence"],
    },
    "score_component": {
        "required": ["peer_reviewed_literature", "authoritative_external_database_record"],
        "resolving": ["peer_reviewed_full_text", "authoritative_external_database_record", "exact_phage_experimental_characterization"],
        "synonyms": ["reported score component"],
        "rules": ["exact_candidate_required", "judge_reported_component_material_claim"],
    },
    "unmapped_material": {
        "required": [],
        "resolving": [],
        "synonyms": [],
        "rules": ["block_completion_until_schema_adapter_maps_field"],
    },
}


class DelfiReportedFieldsV1Adapter:
    schema_id = "delfi.reported-fields"
    version = "DelfiReportedFieldsV1Adapter/1.0"
    schema_version = "1.0"
    raw_field_aliases = {
        "amr": "amr",
        "virulence": "virulence",
        "toxin": "toxin",
        "integrase": "integrase",
        "lysogeny": "lysogeny",
        "recombinase": "recombinase",
        "transposase": "transposase",
        "transduction": "transduction",
        "horizontal_gene_transfer": "horizontal_gene_transfer",
    }
    known_nonmaterial_raw_fields = {
        "cds_count", "hypothetical_pct", "genome_length", "gc_percent", "n_contigs",
        "completeness", "contamination", "checkv_quality", "anti_crispr", "defense",
        "transduction", "horizontal_gene_transfer",
    }
    # These are schema declarations, not inferences from whichever fields happen
    # to be present in a payload. Transduction is intentionally opt-in through
    # material_fields/field_metadata for this adapter version.
    material_raw_fields = {
        "amr", "virulence", "toxin", "integrase", "lysogeny", "recombinase", "transposase",
    }
    marker_lifestyle_fields = ("integrase", "recombinase", "transposase")
    lifecycle_behavior_fields = ("lysogeny",)
    hard_safety_domains = {"amr_virulence", "lysogeny_lifestyle", "transduction_safety"}
    # Scientific normalization is an adapter declaration.  Downstream code
    # must never recover these meanings by guessing from a display label.
    canonical_claim_type_by_component = {
        "amr_virulence": "amr_virulence",
        "genomic_lysogeny_markers": "genomic_lysogeny_markers",
        "lifecycle_behaviour": "lifecycle_behaviour",
    }
    score_parent_contracts = {
        "genomic_safety": {
            "parent_type": "genomic_safety",
            "display_label": "Genomic safety",
            "expected_delfi_direction": "higher_is_safer",
            "confidence_target": 0.90,
            "fail_closed_policy": "all_required_applicable_children_must_resolve",
            "aggregation_role": "material_directional_parent",
        },
        # These parents remain readable historical topology.  This task does
        # not add scientific capabilities for them.
        "genome_quality": {
            "parent_type": "genome_quality",
            "display_label": "Genome quality",
            "expected_delfi_direction": "higher_is_better",
            "confidence_target": 0.90,
            "fail_closed_policy": "all_required_applicable_children_must_resolve",
            "aggregation_role": "material_directional_parent",
        },
        "annotation_confidence": {
            "parent_type": "annotation_confidence",
            "display_label": "Annotation confidence",
            "expected_delfi_direction": "higher_is_better",
            "confidence_target": 0.90,
            "fail_closed_policy": "all_required_applicable_children_must_resolve",
            "aggregation_role": "material_directional_parent",
        },
        "phage_quality": {
            "parent_type": "phage_quality",
            "display_label": "Phage quality",
            "expected_delfi_direction": "higher_is_better",
            "confidence_target": 0.90,
            "fail_closed_policy": "declared_child_parent_policy",
            "aggregation_role": "composite_score_parent",
        },
    }

    @staticmethod
    def score_parent_id(candidate: str, family: str) -> str:
        return f"{candidate}_{SCORE_FAMILY_SUFFIXES.get(family, _slug(family))}"

    @staticmethod
    def hard_safety_parent_id(candidate: str) -> str:
        return f"{candidate}_HARD_SAFETY"

    @staticmethod
    def normalize_score_family(value: Any) -> str | None:
        return SCORE_FAMILY_ALIASES.get(str(value or "").strip().lower())

    def declared_field_roles(self, payload: dict) -> tuple[set[str], set[str], dict]:
        field_metadata = payload.get("field_metadata") or {}
        field_metadata = field_metadata if isinstance(field_metadata, dict) else {}
        declared_material = {
            str(value).rsplit("/", 1)[-1]
            for value in _as_list(payload.get("material_fields"))
        }
        declared_material.update(
            str(name).rsplit("/", 1)[-1]
            for name, metadata in field_metadata.items()
            if isinstance(metadata, dict) and metadata.get("score_materiality") in {True, "material"}
        )
        declared_nonmaterial = {
            str(value).rsplit("/", 1)[-1]
            for value in _as_list(payload.get("nonmaterial_fields"))
        }
        declared_nonmaterial.update(
            str(name).rsplit("/", 1)[-1]
            for name, metadata in field_metadata.items()
            if isinstance(metadata, dict) and metadata.get("score_materiality") in {False, "nonmaterial"}
        )
        return declared_material, declared_nonmaterial, field_metadata

    def technical_comparison_policy(self, payload: dict, metric: str, score_family: str) -> dict:
        """Return an explicit score-effect policy or a diagnostic-only default."""
        _material, _nonmaterial, field_metadata = self.declared_field_roles(payload)
        metadata = field_metadata.get(metric) or field_metadata.get(f"/raw_fields/{metric}") or {}
        metadata = metadata if isinstance(metadata, dict) else {}
        declared_family = self.normalize_score_family(
            metadata.get("score_parent") or metadata.get("score_parent_family") or metadata.get("affects_score")
        )
        raw_policy = metadata.get("comparison_policy")
        identity_scope = metadata.get("identity_scope_required")
        tolerance_supplied = "comparison_tolerance" in metadata or "tolerance" in metadata
        tolerance = metadata.get("comparison_tolerance", metadata.get("tolerance"))
        enabled = bool(
            metadata.get("score_materiality") in {True, "material"}
            and declared_family == score_family
            and raw_policy
            and identity_scope
            and tolerance_supplied
        )
        return {
            "metric": metric,
            "mode": raw_policy if enabled else "diagnostic_reference_only",
            "score_effect_allowed": enabled,
            "score_parent_family": score_family,
            "identity_scope_required": identity_scope if enabled else "exact_delfi_input_for_score_effect",
            "tolerance": tolerance if enabled else None,
            "policy_source": "field_metadata" if enabled else "adapter_diagnostic_default",
        }

    def normalized_raw_fields(self, payload: dict) -> tuple[dict, dict]:
        raw = payload.get("raw_fields") or payload.get("raw_marker_fields") or {}
        raw = raw if isinstance(raw, dict) else {}
        normalized = {}
        paths = {}
        for source_name, canonical_name in self.raw_field_aliases.items():
            if source_name in raw:
                normalized[canonical_name] = raw[source_name]
                paths[canonical_name] = f"/raw_fields/{source_name}"
        return normalized, paths

    def _make_spec(
        self,
        candidate: str,
        suffix: str,
        source_paths: Any,
        reported_value: Any,
        claim_text: str,
        domain: str,
        direction: str,
        score_effect: str,
        score_parent_family: str,
        *,
        component_key: str | None = None,
        claim_scope: str = "external_scientific_consistency",
        comparison_policy: dict[str, Any] | None = None,
        identity_scope_required: str = "canonical_reference_entity",
        hard_safety_relevant: bool = False,
        required_for_positive_validation: bool = True,
        diagnostic_only: bool = False,
        ranking_materiality: bool = True,
        llm_judge_allowed: bool = True,
        required_evidence_source_types: list[str] | None = None,
        resolving_evidence_source_types: list[str] | None = None,
        extra_synonyms: list[str] | None = None,
        extra_rules: list[str] | None = None,
    ) -> ClaimSpec:
        policy = DOMAIN_EVIDENCE_POLICY[domain]
        return ClaimSpec(
            claim_id=f"{candidate}_{_slug(suffix)}",
            candidate_id=candidate,
            source_json_path=source_paths,
            reported_value=reported_value,
            claim_text=claim_text,
            semantic_domain=domain,
            claim_direction=direction,
            score_materiality="material",
            reported_score_effect=score_effect,
            ranking_materiality=ranking_materiality,
            required_evidence_source_types=list(
                policy["required"]
                if required_evidence_source_types is None
                else required_evidence_source_types
            ),
            resolving_evidence_source_types=list(
                policy["resolving"]
                if resolving_evidence_source_types is None
                else resolving_evidence_source_types
            ),
            synonyms=list(dict.fromkeys([*policy["synonyms"], *(extra_synonyms or [])])),
            deterministic_rules=list(dict.fromkeys([*policy["rules"], *(extra_rules or [])])),
            llm_judge_allowed=llm_judge_allowed,
            parent_claim_id=self.score_parent_id(candidate, score_parent_family),
            score_parent_family=score_parent_family,
            score_component_key=component_key or _slug(suffix).lower(),
            material_to_score_parent=True,
            required_for_positive_validation=required_for_positive_validation,
            optional_context=False,
            diagnostic_only=diagnostic_only,
            claim_scope=claim_scope,
            comparison_policy=dict(comparison_policy or {}),
            identity_scope_required=identity_scope_required,
            aggregate_parent_claim_ids=(
                [self.hard_safety_parent_id(candidate)] if hard_safety_relevant else []
            ),
            schema_adapter_version=self.version,
        )

    def _unmapped_spec(
        self,
        candidate: str,
        field: str,
        value: Any,
        *,
        parent_family: str | None = None,
        reason: str = "schema_adapter_has_no_score_parent_mapping",
    ) -> ClaimSpec:
        policy = DOMAIN_EVIDENCE_POLICY["unmapped_material"]
        return ClaimSpec(
            claim_id=f"{candidate}_UNMAPPED_MATERIAL_{_slug(field)}",
            candidate_id=candidate,
            source_json_path=field if str(field).startswith("/") else f"/raw_fields/{field}",
            reported_value=value,
            claim_text=f"Unmapped material DELFI field {field}={value!r} for {candidate}.",
            semantic_domain="unmapped_material",
            claim_direction="unmapped",
            score_materiality="material",
            reported_score_effect="unknown_material_effect",
            ranking_materiality=True,
            required_evidence_source_types=list(policy["required"]),
            resolving_evidence_source_types=list(policy["resolving"]),
            synonyms=[str(field).replace("_", " ")],
            deterministic_rules=list(dict.fromkeys([*policy["rules"], reason])),
            llm_judge_allowed=False,
            parent_claim_id=(self.score_parent_id(candidate, parent_family) if parent_family else None),
            score_parent_family=parent_family,
            score_component_key=str(field).rsplit("/", 1)[-1],
            material_to_score_parent=True,
            required_for_positive_validation=True,
            optional_context=False,
            diagnostic_only=False,
            claim_scope="unmapped_material_component",
            comparison_policy={},
            identity_scope_required="schema_mapping_required",
            aggregate_parent_claim_ids=[],
            schema_adapter_version=self.version,
        )

    def _score_parent_spec(
        self,
        candidate: str,
        family: str,
        payload: dict,
        required_leaf_ids: list[str],
        expected_components: list[str],
        extracted_components: list[str],
        unmapped_components: list[str],
        child_score_parent_ids: list[str] | None = None,
    ) -> dict:
        source_field = SCORE_FAMILY_FIELDS[family]
        parent = ClaimSpec(
            claim_id=self.score_parent_id(candidate, family),
            candidate_id=candidate,
            source_json_path=f"/{source_field}",
            reported_value=_score_value(payload.get(source_field)),
            claim_text=f"The reported {family.replace('_', ' ')} score for {candidate} is consistent with its declared material components.",
            semantic_domain=f"{family}_score_parent",
            claim_direction="aggregate",
            score_materiality="material_parent",
            reported_score_effect="aggregate_of_declared_material_children",
            ranking_materiality=True,
            required_evidence_source_types=[],
            resolving_evidence_source_types=[],
            synonyms=[family.replace("_", " ") + " score"],
            deterministic_rules=["aggregate_only_from_declared_material_children"],
            llm_judge_allowed=False,
            parent_claim_id=None,
            score_parent_family=family,
            score_component_key=family,
            material_to_score_parent=False,
            required_for_positive_validation=False,
            optional_context=False,
            diagnostic_only=False,
            claim_scope="score_parent_aggregate",
            comparison_policy={},
            identity_scope_required="derived_from_child_claims",
            aggregate_parent_claim_ids=[],
            schema_adapter_version=self.version,
        ).to_dict()
        expected = list(dict.fromkeys(expected_components))
        extracted = list(dict.fromkeys(extracted_components))
        unmapped = list(dict.fromkeys(unmapped_components))
        missing = sorted(set(expected) - set(extracted) - set(unmapped))
        parent.update({
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "topology_contract_version": SCHEMA_TOPOLOGY_CONTRACT_VERSION,
            **self.score_parent_contracts[family],
            "parent_id": parent["claim_id"],
            "source_field": source_field,
            "source_path": f"/{source_field}",
            "score_family": family,
            "required_leaf_claim_ids": sorted(required_leaf_ids),
            "child_score_parent_ids": sorted(set(child_score_parent_ids or [])),
            "expected_material_components": expected,
            "extracted_material_components": extracted,
            "explicitly_unmapped_material_components": unmapped,
            "missing_material_components": missing,
            "claim_set_complete": not missing and not unmapped,
            "positive_validation_blocked": bool(missing or unmapped),
        })
        return parent

    def canonical_claim_type(self, spec: ClaimSpec) -> str | None:
        return self.canonical_claim_type_by_component.get(spec.score_component_key)

    def child_claim_declaration(self, spec: ClaimSpec, payload: dict) -> dict:
        """Return the versioned schema-owned declaration for one child."""
        _material, _nonmaterial, field_metadata = self.declared_field_roles(payload)
        metadata = (
            field_metadata.get(spec.score_component_key)
            or field_metadata.get(str(spec.source_json_path))
            or {}
        )
        metadata = metadata if isinstance(metadata, dict) else {}
        role = str(metadata.get("role") or (
            "contextual" if spec.diagnostic_only else
            "optional" if spec.optional_context else
            "material"
        ))
        canonical_type = self.canonical_claim_type(spec)
        claim_contract = scientific_claim_registry.get_claim_type(canonical_type)
        candidate_facts = {
            **(
                payload.get("candidate_facts")
                if isinstance(payload.get("candidate_facts"), dict) else {}
            ),
            **{
                key: payload.get(key) for key in (
                    "host", "reported_host", "taxonomy_id", "taxid",
                    "reported_accession", "accession",
                ) if payload.get(key) is not None
            },
        }
        applicability = scientific_claim_registry.applicability_decision(
            {"applicability_rule": metadata.get("applicability_rule")},
            candidate_facts,
        )
        normalization_status = (
            "registered" if claim_contract is not None else
            "unknown_schema_claim" if spec.semantic_domain == "unmapped_material" else
            "known_schema_claim_missing_validated_claim_contract"
        )
        fail_closed = bool(
            role in {"material", "conditional"}
            and applicability.get("decision") != "not_applicable"
            and spec.required_for_positive_validation
        )
        return {
            "claim_id": spec.claim_id,
            "child_claim_id": spec.claim_id,
            "candidate_id": spec.candidate_id,
            "parent_type": spec.score_parent_family,
            "display_label": str(
                metadata.get("display_label")
                or (claim_contract.client_terminology if claim_contract else spec.score_component_key.replace("_", " "))
            ),
            "canonical_claim_type": canonical_type,
            "claim_type_version": claim_contract.version if claim_contract else None,
            "normalization_status": normalization_status,
            "legacy_schema_compatibility_claim": (
                normalization_status
                == "known_schema_claim_missing_validated_claim_contract"
            ),
            "role": role,
            "material": role in {"material", "conditional"},
            "optional": role == "optional",
            "contextual": role == "contextual",
            "conditional": role == "conditional",
            "applicability_rule": metadata.get("applicability_rule"),
            "applicability_decision": applicability,
            "expected_delfi_direction": spec.claim_direction,
            "confidence_target": float(metadata.get("confidence_target", 0.90)),
            "fail_closed_policy": (
                claim_contract.fail_closed_consequence
                if claim_contract else "unsupported_material_claim_blocks_positive_validation"
            ),
            "fail_closed": fail_closed,
            "aggregation_role": (
                "required_material_child" if role == "material" else
                "conditional_material_child" if role == "conditional" else
                "optional_child" if role == "optional" else "contextual_child"
            ),
            "source_field": spec.score_component_key,
            "source_path": spec.source_json_path,
            "schema_adapter_version": self.version,
        }

    def extract(self, payload: dict) -> dict:
        candidate = str(payload.get("sample") or payload.get("phage_id") or "unknown_candidate")
        raw, raw_paths = self.normalized_raw_fields(payload)
        declared_material, declared_nonmaterial, field_metadata = self.declared_field_roles(payload)
        declared_material = {self.raw_field_aliases.get(name, name) for name in declared_material}
        declared_nonmaterial = {self.raw_field_aliases.get(name, name) for name in declared_nonmaterial}
        leaves: list[ClaimSpec] = []

        amr_values = {name: raw[name] for name in ("amr", "virulence", "toxin") if name in raw}
        if amr_values:
            present = any(value is True for value in amr_values.values())
            leaves.append(self._make_spec(
                candidate, "AMR_VIRULENCE", [raw_paths[name] for name in amr_values], amr_values,
                (
                    f"{candidate} has reported antimicrobial-resistance, virulence, or toxin markers."
                    if present else
                    f"{candidate} has no reported antimicrobial-resistance, virulence, or toxin markers."
                ),
                "amr_virulence", "presence" if present else "absence",
                "lowers_reported_score" if present else "supports_reported_score", "genomic_safety",
                component_key="amr_virulence",
                claim_scope="genomic_marker_screen",
                identity_scope_required="canonical_reference_for_presence_exact_input_or_independent_screen_for_absence",
                hard_safety_relevant=True,
                required_evidence_source_types=[
                    "authoritative_genome_annotation_database",
                    "independent_sequence_screen",
                ],
                resolving_evidence_source_types=[
                    "authoritative_genome_annotation_database",
                    "independent_sequence_screen",
                    "exact_phage_experimental_characterization",
                ],
            ))

        marker_values = {
            name: raw[name] for name in self.marker_lifestyle_fields if name in raw
        }
        if marker_values:
            present = any(value is True for value in marker_values.values())
            leaves.append(self._make_spec(
                candidate, "GENOMIC_LYSOGENY_MARKERS", [raw_paths[name] for name in marker_values], marker_values,
                (
                    f"{candidate} has reported genomic lysogeny or mobile-element markers."
                    if present else
                    f"{candidate} has no reported genomic lysogeny or mobile-element markers."
                ),
                "lysogeny_lifestyle", "presence" if present else "absence",
                "lowers_reported_score" if present else "supports_reported_score", "genomic_safety",
                component_key="genomic_lysogeny_markers",
                claim_scope="genomic_marker_screen",
                identity_scope_required="canonical_reference_for_presence_exact_input_or_independent_screen_for_absence",
                hard_safety_relevant=True,
                required_evidence_source_types=[
                    "authoritative_genome_annotation_database",
                    "independent_genomic_marker_screen",
                    "peer_reviewed_literature",
                ],
                resolving_evidence_source_types=[
                    "authoritative_genome_annotation_database",
                    "independent_genomic_marker_screen",
                    "exact_phage_experimental_characterization",
                    "peer_reviewed_full_text",
                ],
            ))

        lifecycle_values = {
            name: raw[name] for name in self.lifecycle_behavior_fields if name in raw
        }
        if lifecycle_values:
            present = any(value is True for value in lifecycle_values.values())
            leaves.append(self._make_spec(
                candidate, "LIFECYCLE_BEHAVIOUR", [raw_paths[name] for name in lifecycle_values], lifecycle_values,
                (
                    f"{candidate} has a reported temperate or lysogenic lifecycle interpretation."
                    if present else
                    f"{candidate} has a reported lytic/non-lysogenic lifecycle interpretation."
                ),
                "lysogeny_lifestyle", "presence" if present else "absence",
                "lowers_reported_score" if present else "supports_reported_score", "genomic_safety",
                component_key="lifecycle_behaviour",
                claim_scope="observed_lifecycle_behavior",
                identity_scope_required="canonical_reference_entity",
                hard_safety_relevant=True,
                required_evidence_source_types=["peer_reviewed_literature"],
                resolving_evidence_source_types=[
                    "exact_phage_experimental_characterization",
                    "peer_reviewed_full_text",
                ],
            ))

        transduction_values = {
            name: raw[name]
            for name in ("transduction", "horizontal_gene_transfer")
            if name in raw and name in declared_material
        }
        if transduction_values:
            present = any(value is True for value in transduction_values.values())
            leaves.append(self._make_spec(
                candidate, "TRANSDUCTION_SAFETY", [raw_paths[name] for name in transduction_values], transduction_values,
                (
                    f"{candidate} has a reported transduction or horizontal-gene-transfer risk."
                    if present else
                    f"{candidate} has no reported transduction or horizontal-gene-transfer risk."
                ),
                "transduction_safety", "presence" if present else "absence",
                "lowers_reported_score" if present else "supports_reported_score", "genomic_safety",
                component_key="transduction_safety",
                claim_scope="observed_transduction_or_gene_transfer",
                identity_scope_required="canonical_reference_entity",
                hard_safety_relevant=True,
            ))

        if "genome_quality_score" in payload:
            supporting = {
                key: (payload.get("raw_fields") or {}).get(key)
                for key in ("checkv_quality", "completeness", "contamination", "n_contigs", "genome_length")
                if key in (payload.get("raw_fields") or {})
            }
            leaves.append(self._make_spec(
                candidate, "GENOME_QUALITY", "/genome_quality_score",
                {"score": _score_value(payload.get("genome_quality_score")), "reported_inputs": supporting},
                f"{candidate} has the reported genome-quality score {_score_value(payload.get('genome_quality_score'))!r}.",
                "genome_quality", "measured_component", "defines_score_parent", "genome_quality",
                component_key="genome_quality_score",
                claim_scope="technical_input_derived_score",
                comparison_policy={
                    "genome_length": self.technical_comparison_policy(payload, "genome_length", "genome_quality"),
                },
                identity_scope_required="exact_delfi_input_for_score_effect",
            ))

        if "annotation_confidence_score" in payload:
            supporting = {
                "hypothetical_pct": (payload.get("raw_fields") or {}).get("hypothetical_pct"),
                "cds_count": (payload.get("raw_fields") or {}).get("cds_count"),
                "core_proteins_detected": payload.get("core_proteins_detected") or {},
            }
            leaves.append(self._make_spec(
                candidate, "ANNOTATION_CONFIDENCE", "/annotation_confidence_score",
                {"score": _score_value(payload.get("annotation_confidence_score")), "reported_inputs": supporting},
                f"{candidate} has the reported annotation-confidence score {_score_value(payload.get('annotation_confidence_score'))!r}.",
                "annotation", "measured_component", "defines_score_parent", "annotation_confidence",
                component_key="annotation_confidence_score",
                claim_scope="technical_input_derived_score",
                comparison_policy={
                    "cds_count": self.technical_comparison_policy(payload, "cds_count", "annotation_confidence"),
                    "annotation_version": self.technical_comparison_policy(payload, "annotation_version", "annotation_confidence"),
                },
                identity_scope_required="exact_delfi_input_for_score_effect",
            ))

        explicit_components = payload.get("score_components") or {}
        if isinstance(explicit_components, dict):
            known_top_level = {"genome_quality_score", "annotation_confidence_score"}
            for name, value in explicit_components.items():
                if name in known_top_level:
                    continue
                leaves.append(self._make_spec(
                    candidate, f"SCORE_COMPONENT_{name}", f"/score_components/{name}", value,
                    f"{candidate} has reported material score component {name}={value!r}.",
                    "score_component", "measured_component", "contributes_to_reported_score", "phage_quality",
                    component_key=str(name),
                    claim_scope="schema_declared_score_component",
                    identity_scope_required="claim_specific_external_evidence",
                    extra_synonyms=[str(name).replace("_", " ")],
                ))

        reason_sources = []
        for path, value in (
            ("/score_lowering_factors", payload.get("score_lowering_factors")),
            ("/score_reasons", payload.get("score_reasons")),
            ("/reasons", payload.get("reasons")),
            ("/explanations", payload.get("explanations")),
        ):
            for item in _as_list(value):
                if isinstance(item, dict):
                    text = str(item.get("reason") or item.get("explanation") or item.get("label") or "").strip()
                else:
                    text = str(item or "").strip()
                if text:
                    reason_sources.append((path, item, text))
        for path, value, text in reason_sources:
            normalized = text.lower()
            if any(term in normalized for term in ("amr", "antibiotic resistance", "virulence", "toxin")):
                domain = "amr_virulence"
            elif any(term in normalized for term in ("lysogen", "temperate", "integrase", "prophage")):
                domain = "lysogeny_lifestyle"
            elif any(term in normalized for term in ("transduction", "horizontal gene transfer", "packaging")):
                domain = "transduction_safety"
            else:
                domain = "score_component"
            digest = hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:10]
            leaves.append(self._make_spec(
                candidate, f"SCORE_REASON_{digest}", path, value,
                f"DELFI reports this material score reason for {candidate}: {text}",
                domain, "penalty_or_explanation", "reported_score_reason",
                "genomic_safety" if domain in self.hard_safety_domains else "phage_quality",
                component_key=f"score_reason_{digest}",
                claim_scope=(
                    "observed_lifecycle_behavior" if domain == "lysogeny_lifestyle" else
                    "observed_transduction_or_gene_transfer" if domain == "transduction_safety" else
                    "external_scientific_consistency"
                ),
                hard_safety_relevant=domain in self.hard_safety_domains,
                extra_synonyms=[text],
            ))

        raw_payload = payload.get("raw_fields") or payload.get("raw_marker_fields") or {}
        raw_payload = raw_payload if isinstance(raw_payload, dict) else {}
        unmapped = []
        consumed_component_keys = {
            spec.score_component_key for spec in leaves
        }
        technical_policy_metrics = {
            metric
            for spec in leaves
            for metric, policy in (spec.comparison_policy or {}).items()
            if isinstance(policy, dict) and policy.get("score_effect_allowed")
        }
        for field in sorted(declared_material):
            short_name = str(field).rsplit("/", 1)[-1]
            canonical_name = self.raw_field_aliases.get(short_name, short_name)
            if (
                canonical_name in consumed_component_keys
                or canonical_name in technical_policy_metrics
                or canonical_name in explicit_components
                or canonical_name in self.material_raw_fields
                or canonical_name in {"transduction", "horizontal_gene_transfer"}
            ):
                continue
            metadata = field_metadata.get(short_name) or field_metadata.get(field) or {}
            metadata = metadata if isinstance(metadata, dict) else {}
            parent_family = self.normalize_score_family(
                metadata.get("score_parent") or metadata.get("score_parent_family") or metadata.get("affects_score")
            )
            if parent_family is None:
                reported_families = [
                    family for family, source_field in SCORE_FAMILY_FIELDS.items()
                    if source_field in payload
                ]
                # Legacy schemas commonly declare one score parent and list
                # its material raw fields separately.  Attaching an unknown
                # field to that sole declared parent preserves it in the
                # denominator without guessing its scientific meaning.
                if len(reported_families) == 1:
                    parent_family = reported_families[0]
            value = raw_payload.get(short_name, payload.get(short_name))
            if parent_family and metadata:
                # Historical adapters allowed an explicitly parented generic
                # score component. Preserve that representation without
                # inventing a scientific claim type or capability for it.
                leaves.append(self._make_spec(
                    candidate,
                    f"SCORE_COMPONENT_{short_name}",
                    field if str(field).startswith("/") else f"/raw_fields/{field}",
                    value,
                    f"{candidate} has schema-declared material component {short_name}={value!r}.",
                    "score_component",
                    "measured_component",
                    "contributes_to_reported_score",
                    parent_family,
                    component_key=short_name,
                    claim_scope="schema_declared_score_component",
                    identity_scope_required=str(
                        metadata.get("identity_scope_required")
                        or "claim_specific_external_evidence"
                    ),
                    comparison_policy=(
                        metadata.get("comparison_policy")
                        if isinstance(metadata.get("comparison_policy"), dict)
                        else {"mode": metadata.get("comparison_policy")}
                        if metadata.get("comparison_policy") else {}
                    ),
                    extra_synonyms=[short_name.replace("_", " ")],
                ))
            else:
                spec = self._unmapped_spec(
                    candidate, field, value, parent_family=parent_family,
                )
                leaves.append(spec)
                unmapped.append(spec)

        # Stable de-duplication matters when a score reason restates a
        # structured component. Claim identity, not list position, owns it.
        unique = {spec.claim_id: spec for spec in leaves}
        leaves = list(unique.values())
        unmapped = [spec for spec in leaves if spec.semantic_domain == "unmapped_material"]

        families = {
            spec.score_parent_family for spec in leaves if spec.score_parent_family
        } | {
            family for family, source_field in SCORE_FAMILY_FIELDS.items() if source_field in payload
        }
        if explicit_components:
            families.add("phage_quality")
        score_parent_specs = []
        for family in SCORE_FAMILY_FIELDS:
            if family not in families:
                continue
            family_leaves = [spec for spec in leaves if spec.score_parent_family == family]
            child_parent_ids = []
            expected_parent_components = []
            if family == "phage_quality":
                child_families = [
                    child_family for child_family in (
                        "genomic_safety", "genome_quality", "annotation_confidence"
                    )
                    if SCORE_FAMILY_FIELDS[child_family] in payload
                ]
                child_parent_ids = [self.score_parent_id(candidate, child) for child in child_families]
                expected_parent_components = [f"score_parent:{child}" for child in child_families]
            extracted_components = [spec.score_component_key for spec in family_leaves]
            expected_components = [*expected_parent_components, *extracted_components]
            unmapped_components = [
                spec.score_component_key for spec in family_leaves
                if spec.semantic_domain == "unmapped_material"
            ]
            score_parent_specs.append(self._score_parent_spec(
                candidate,
                family,
                payload,
                [spec.claim_id for spec in family_leaves],
                expected_components,
                expected_components,
                unmapped_components,
                child_score_parent_ids=child_parent_ids,
            ))

        # A reported parent with neither schema-declared child parents nor
        # material leaves has an unknown material basis and cannot silently
        # become positively validated.
        for parent in score_parent_specs:
            if parent["expected_material_components"]:
                continue
            family = parent["score_family"]
            if SCORE_FAMILY_FIELDS[family] not in payload:
                continue
            missing_key = f"{family}_score_basis"
            spec = self._unmapped_spec(
                candidate,
                missing_key,
                parent.get("reported_value"),
                parent_family=family,
                reason="reported_score_parent_has_no_declared_material_basis",
            )
            leaves.append(spec)
            unmapped.append(spec)
            parent["required_leaf_claim_ids"] = [spec.claim_id]
            parent["expected_material_components"] = [missing_key]
            parent["extracted_material_components"] = []
            parent["explicitly_unmapped_material_components"] = [missing_key]
            parent["claim_set_complete"] = False
            parent["positive_validation_blocked"] = True

        hard_safety_child_ids = sorted({
            spec.claim_id for spec in leaves
            if self.hard_safety_parent_id(candidate) in spec.aggregate_parent_claim_ids
        })
        hard_safety_parent = {
            "claim_id": self.hard_safety_parent_id(candidate),
            "candidate_id": candidate,
            "semantic_domain": "hard_safety_parent",
            "aggregation_role": "hard_safety_parent",
            "required_leaf_claim_ids": hard_safety_child_ids,
            "child_score_parent_ids": [self.score_parent_id(candidate, "genomic_safety")]
            if "genomic_safety" in families else [],
            "schema_adapter_version": self.version,
        }

        primary_parent = next(
            (
                parent for family in ("phage_quality", "genomic_safety", "genome_quality", "annotation_confidence")
                for parent in score_parent_specs if parent.get("score_family") == family
            ),
            {},
        )
        known_raw_names = set(self.raw_field_aliases.values()) | set(self.known_nonmaterial_raw_fields)
        ignored_nonmaterial = sorted(
            set(declared_nonmaterial)
            | ({self.raw_field_aliases.get(str(name), str(name)) for name in raw_payload} - known_raw_names - declared_material)
            | ({"transduction", "horizontal_gene_transfer"} & set(raw) - declared_material)
        )
        expected_all = sorted({
            component
            for parent in score_parent_specs
            for component in parent.get("expected_material_components") or []
        })
        extracted_all = sorted({
            component
            for parent in score_parent_specs
            for component in parent.get("extracted_material_components") or []
        })
        unmapped_all = sorted({spec.score_component_key for spec in unmapped})
        expected_all = sorted(set(expected_all) | set(unmapped_all))
        child_declarations = {
            spec.claim_id: self.child_claim_declaration(spec, payload)
            for spec in leaves
        }
        parent_declarations = []
        for parent in score_parent_specs:
            declared_children = [
                child_declarations[claim_id]
                for claim_id in parent.get("required_leaf_claim_ids") or []
                if claim_id in child_declarations
            ]
            parent["child_claim_declarations"] = declared_children
            parent["child_claim_ids"] = [
                child["claim_id"] for child in declared_children
            ]
            parent["required_leaf_claim_ids"] = [
                child["claim_id"] for child in declared_children
                if child["material"]
                and child["applicability_decision"].get("decision") != "not_applicable"
            ]
            parent["declared_material_child_count"] = sum(
                child["material"] for child in declared_children
            )
            parent["applicable_material_child_count"] = len(
                parent["required_leaf_claim_ids"]
            )
            parent["not_applicable_child_claim_ids"] = [
                child["claim_id"] for child in declared_children
                if child["applicability_decision"].get("decision")
                == "not_applicable"
            ]
            parent["unsupported_material_claim_ids"] = [
                child["claim_id"] for child in declared_children
                if (
                    child["material"]
                    and child["normalization_status"] != "registered"
                    and child.get("legacy_schema_compatibility_claim") is not True
                )
            ]
            if parent["unsupported_material_claim_ids"]:
                parent["positive_validation_blocked"] = True
                parent["claim_set_complete"] = False
            parent_declarations.append(parent)
        route_contracts = {
            claim_id: scientific_claim_registry.route_claim(
                declaration,
                {"candidate_id": candidate},
            )
            for claim_id, declaration in child_declarations.items()
        }
        return {
            "claim_spec_schema_version": CLAIM_SPEC_SCHEMA_VERSION,
            "schema_adapter_version": self.version,
            "candidate_id": candidate,
            "schema_topology_contract": {
                "topology_contract_version": SCHEMA_TOPOLOGY_CONTRACT_VERSION,
                "schema_id": self.schema_id,
                "schema_version": self.schema_version,
                "schema_adapter_version": self.version,
                "candidate_id": candidate,
                "score_parents": parent_declarations,
            },
            "claim_type_registry_version": scientific_claim_registry.CLAIM_REGISTRY_VERSION,
            "capability_registry_version": scientific_claim_registry.CAPABILITY_REGISTRY_VERSION,
            "claim_type_contracts": {
                claim_id: (
                    scientific_claim_registry.get_claim_type(
                        declaration["canonical_claim_type"]
                    ).to_dict()
                    if scientific_claim_registry.get_claim_type(
                        declaration["canonical_claim_type"]
                    ) else None
                )
                for claim_id, declaration in child_declarations.items()
            },
            "claim_capability_routes": route_contracts,
            # Backward-compatible pointer only; consumers must use the full map.
            "parent_claim_spec": primary_parent,
            "score_parent_claim_specs": parent_declarations,
            "score_parent_map": {
                parent["claim_id"]: {
                    "score_family": parent["score_family"],
                    "required_leaf_claim_ids": parent["required_leaf_claim_ids"],
                    "child_score_parent_ids": parent["child_score_parent_ids"],
                    "expected_material_components": parent["expected_material_components"],
                    "extracted_material_components": parent["extracted_material_components"],
                    "explicitly_unmapped_material_components": parent["explicitly_unmapped_material_components"],
                    "claim_set_complete": parent["claim_set_complete"],
                    "positive_validation_blocked": parent["positive_validation_blocked"],
                }
                for parent in score_parent_specs
            },
            "hard_safety_parent_claim_spec": hard_safety_parent,
            "material_claim_specs": [spec.to_dict() for spec in leaves],
            "unmapped_material_claims": [spec.to_dict() for spec in unmapped],
            "ignored_nonmaterial_fields": ignored_nonmaterial,
            "material_claim_count": len(leaves),
            "expected_material_components": expected_all,
            "extracted_material_components": extracted_all,
            "explicitly_unmapped_material_components": unmapped_all,
            "claim_set_reconciles": set(expected_all) == set(extracted_all) | set(unmapped_all),
            "completion_blocked": bool(unmapped) or any(
                parent.get("positive_validation_blocked") for parent in score_parent_specs
            ),
            "completion_block_reasons": (
                ["unmapped_material_claim"] if unmapped else []
            ) + (
                ["score_parent_claim_set_incomplete"]
                if any(parent.get("positive_validation_blocked") for parent in score_parent_specs) else []
            ),
        }


class DeclaredScoreTopologyAdapter(DelfiReportedFieldsV1Adapter):
    """Adapter for a DELFI payload that carries an explicit topology contract."""

    schema_id = "delfi.declared-score-topology"
    version = "DeclaredScoreTopologyAdapter/1.0"
    schema_version = "declared-1.0"
    known_claim_shapes = {
        "amr_virulence": {
            "suffix": "AMR_VIRULENCE",
            "domain": "amr_virulence",
            "component_key": "amr_virulence",
            "scope": "genomic_marker_screen",
        },
        "genomic_lysogeny_markers": {
            "suffix": "GENOMIC_LYSOGENY_MARKERS",
            "domain": "lysogeny_lifestyle",
            "component_key": "genomic_lysogeny_markers",
            "scope": "genomic_marker_screen",
        },
        "lifecycle_behaviour": {
            "suffix": "LIFECYCLE_BEHAVIOUR",
            "domain": "lysogeny_lifestyle",
            "component_key": "lifecycle_behaviour",
            "scope": "observed_lifecycle_behavior",
        },
    }

    def _topology(self, payload):
        value = payload.get("declared_score_topology") or payload.get("score_schema")
        return value if isinstance(value, dict) else {}

    def extract(self, payload: dict) -> dict:
        topology = self._topology(payload)
        candidate = str(payload.get("sample") or payload.get("phage_id") or "unknown_candidate")
        self.schema_id = str(topology.get("schema_id") or self.schema_id)
        self.schema_version = str(topology.get("schema_version") or self.schema_version)
        parents_raw = topology.get("parents") or topology.get("score_parents") or []
        leaves: list[ClaimSpec] = []
        child_declarations: dict[str, dict] = {}
        score_parents = []
        unmapped = []

        for parent_raw in parents_raw:
            if not isinstance(parent_raw, dict):
                continue
            parent_type = str(
                parent_raw.get("parent_type") or parent_raw.get("score_family") or ""
            )
            parent_id = str(
                parent_raw.get("parent_id")
                or parent_raw.get("claim_id")
                or f"{candidate}_{_slug(parent_type)}"
            )
            source_path = str(
                parent_raw.get("source_path") or parent_raw.get("source_json_path")
                or f"/{parent_type}"
            )
            parent_children = []
            for position, raw_child in enumerate(
                parent_raw.get("children") or parent_raw.get("child_claim_declarations") or [],
                start=1,
            ):
                if not isinstance(raw_child, dict):
                    continue
                canonical_type = raw_child.get("canonical_claim_type")
                shape = self.known_claim_shapes.get(str(canonical_type or ""))
                child_path = str(
                    raw_child.get("source_path") or raw_child.get("source_json_path")
                    or f"{source_path}/children/{position - 1}"
                )
                value = _json_pointer_value(
                    payload, child_path, raw_child.get("reported_value")
                )
                direction = str(raw_child.get("claim_direction") or (
                    "presence" if value is True else "absence" if value is False else "measured_component"
                ))
                child_id = str(
                    raw_child.get("claim_id") or raw_child.get("child_claim_id")
                    or f"{candidate}_{_slug(raw_child.get('component_key') or canonical_type or position)}"
                )
                if shape:
                    spec = self._make_spec(
                        candidate,
                        shape["suffix"],
                        child_path,
                        value,
                        str(raw_child.get("claim_text") or f"{candidate}: {raw_child.get('display_label') or canonical_type}."),
                        shape["domain"],
                        direction,
                        str(raw_child.get("reported_score_effect") or (
                            "lowers_reported_score" if direction == "presence" else "supports_reported_score"
                        )),
                        parent_type,
                        component_key=shape["component_key"],
                        claim_scope=shape["scope"],
                        identity_scope_required=str(
                            raw_child.get("required_candidate_identity_scope")
                            or "canonical_reference_entity"
                        ),
                        required_for_positive_validation=(
                            raw_child.get("role", "material") in {"material", "conditional"}
                        ),
                    )
                    spec = replace(
                        spec,
                        claim_id=child_id,
                        parent_claim_id=parent_id,
                        score_parent_family=parent_type,
                        score_component_key=str(
                            raw_child.get("component_key") or shape["component_key"]
                        ),
                    )
                else:
                    spec = self._unmapped_spec(
                        candidate,
                        str(raw_child.get("component_key") or child_id),
                        value,
                        parent_family=None,
                        reason="declared_schema_claim_has_no_registered_claim_type",
                    )
                    spec = replace(
                        spec,
                        claim_id=child_id,
                        parent_claim_id=parent_id,
                        score_parent_family=parent_type,
                        source_json_path=child_path,
                    )
                    unmapped.append(spec)
                leaves.append(spec)
                base_declaration = self.child_claim_declaration(spec, payload)
                role = str(raw_child.get("role") or "material")
                applicability = scientific_claim_registry.applicability_decision(
                    {"applicability_rule": raw_child.get("applicability_rule")},
                    payload.get("candidate_facts") if isinstance(payload.get("candidate_facts"), dict) else {},
                )
                claim_contract = scientific_claim_registry.get_claim_type(canonical_type)
                declaration = {
                    **base_declaration,
                    "display_label": str(raw_child.get("display_label") or base_declaration["display_label"]),
                    "canonical_claim_type": canonical_type if claim_contract else None,
                    "claim_type_version": claim_contract.version if claim_contract else None,
                    "normalization_status": "registered" if claim_contract else "unknown_schema_claim",
                    "role": role,
                    "material": role in {"material", "conditional"},
                    "optional": role == "optional",
                    "contextual": role == "contextual",
                    "conditional": role == "conditional",
                    "applicability_rule": raw_child.get("applicability_rule"),
                    "applicability_decision": applicability,
                    "expected_delfi_direction": raw_child.get("expected_delfi_direction") or direction,
                    "confidence_target": float(raw_child.get("confidence_target") or parent_raw.get("confidence_target") or 0.90),
                    "fail_closed": bool(
                        role in {"material", "conditional"}
                        and applicability.get("decision") != "not_applicable"
                    ),
                    "aggregation_role": (
                        "required_material_child" if role == "material" else
                        "conditional_material_child" if role == "conditional" else
                        "optional_child" if role == "optional" else "contextual_child"
                    ),
                    "source_field": (
                        raw_child.get("source_field")
                        or raw_child.get("component_key")
                        or child_path.rsplit("/", 1)[-1]
                    ),
                    "source_path": child_path,
                }
                child_declarations[child_id] = declaration
                parent_children.append(declaration)

            required_ids = [
                child["claim_id"] for child in parent_children
                if child["material"]
                and child["applicability_decision"].get("decision") != "not_applicable"
            ]
            unsupported_ids = [
                child["claim_id"] for child in parent_children
                if (
                    child["material"]
                    and child["applicability_decision"].get("decision") != "not_applicable"
                    and child["normalization_status"] != "registered"
                )
            ]
            parent = {
                "claim_id": parent_id,
                "parent_id": parent_id,
                "candidate_id": candidate,
                "schema_id": self.schema_id,
                "schema_version": self.schema_version,
                "schema_adapter_version": self.version,
                "topology_contract_version": SCHEMA_TOPOLOGY_CONTRACT_VERSION,
                "parent_type": parent_type,
                "score_family": parent_type,
                "score_parent_family": parent_type,
                "display_label": str(parent_raw.get("display_label") or parent_type.replace("_", " ")),
                "source_field": parent_raw.get("source_field"),
                "source_path": source_path,
                "source_json_path": source_path,
                "reported_value": _json_pointer_value(payload, source_path),
                "semantic_domain": f"{parent_type}_score_parent",
                "claim_direction": "aggregate",
                "score_materiality": "material_parent",
                "aggregation_role": "compound_parent",
                "expected_delfi_direction": parent_raw.get("expected_delfi_direction"),
                "confidence_target": float(parent_raw.get("confidence_target") or 0.90),
                "fail_closed_policy": str(parent_raw.get("fail_closed_policy") or "all_required_applicable_children_must_resolve"),
                "required_leaf_claim_ids": required_ids,
                "child_claim_ids": [child["claim_id"] for child in parent_children],
                "child_claim_declarations": parent_children,
                "child_score_parent_ids": list(parent_raw.get("child_score_parent_ids") or []),
                "expected_material_components": [child["source_field"] for child in parent_children if child["material"]],
                "extracted_material_components": [child["source_field"] for child in parent_children],
                "explicitly_unmapped_material_components": unsupported_ids,
                "missing_material_components": [],
                "unsupported_material_claim_ids": unsupported_ids,
                "not_applicable_child_claim_ids": [
                    child["claim_id"] for child in parent_children
                    if child["applicability_decision"].get("decision") == "not_applicable"
                ],
                "declared_material_child_count": sum(child["material"] for child in parent_children),
                "applicable_material_child_count": len(required_ids),
                "claim_set_complete": not unsupported_ids,
                "positive_validation_blocked": bool(unsupported_ids),
            }
            score_parents.append(parent)

        routes = {
            claim_id: scientific_claim_registry.route_claim(declaration, {"candidate_id": candidate})
            for claim_id, declaration in child_declarations.items()
        }
        expected = sorted({
            str(child.get("source_field"))
            for parent in score_parents
            for child in parent.get("child_claim_declarations") or []
            if child.get("material") and child.get("source_field")
        })
        unsupported_ids = sorted({
            claim_id
            for parent in score_parents
            for claim_id in parent.get("unsupported_material_claim_ids") or []
        })
        primary_parent = score_parents[0] if score_parents else {}
        return {
            "claim_spec_schema_version": CLAIM_SPEC_SCHEMA_VERSION,
            "schema_adapter_version": self.version,
            "candidate_id": candidate,
            "schema_topology_contract": {
                "topology_contract_version": SCHEMA_TOPOLOGY_CONTRACT_VERSION,
                "schema_id": self.schema_id,
                "schema_version": self.schema_version,
                "schema_adapter_version": self.version,
                "candidate_id": candidate,
                "score_parents": score_parents,
            },
            "claim_type_registry_version": scientific_claim_registry.CLAIM_REGISTRY_VERSION,
            "capability_registry_version": scientific_claim_registry.CAPABILITY_REGISTRY_VERSION,
            "claim_type_contracts": {
                claim_id: (
                    scientific_claim_registry.get_claim_type(declaration["canonical_claim_type"]).to_dict()
                    if scientific_claim_registry.get_claim_type(declaration["canonical_claim_type"]) else None
                )
                for claim_id, declaration in child_declarations.items()
            },
            "claim_capability_routes": routes,
            "parent_claim_spec": primary_parent,
            "score_parent_claim_specs": score_parents,
            "score_parent_map": {
                parent["claim_id"]: {
                    key: parent.get(key) for key in (
                        "score_family", "required_leaf_claim_ids",
                        "child_score_parent_ids", "expected_material_components",
                        "extracted_material_components",
                        "explicitly_unmapped_material_components",
                        "claim_set_complete", "positive_validation_blocked",
                    )
                } for parent in score_parents
            },
            "hard_safety_parent_claim_spec": {
                "claim_id": f"{candidate}_HARD_SAFETY",
                "candidate_id": candidate,
                "semantic_domain": "hard_safety_parent",
                "aggregation_role": "hard_safety_parent",
                "required_leaf_claim_ids": sorted({
                    child["claim_id"] for parent in score_parents
                    if parent.get("parent_type") == "genomic_safety"
                    for child in parent.get("child_claim_declarations") or []
                    if (
                        child.get("material")
                        and (child.get("applicability_decision") or {}).get("decision")
                        != "not_applicable"
                    )
                }),
                "child_score_parent_ids": [
                    parent["claim_id"] for parent in score_parents
                    if parent.get("parent_type") == "genomic_safety"
                ],
                "schema_adapter_version": self.version,
            },
            "material_claim_specs": [spec.to_dict() for spec in leaves],
            "unmapped_material_claims": [spec.to_dict() for spec in unmapped],
            "ignored_nonmaterial_fields": [],
            "material_claim_count": sum(
                declaration.get("material") is True
                for declaration in child_declarations.values()
            ),
            "expected_material_components": expected,
            "extracted_material_components": expected,
            "explicitly_unmapped_material_components": unsupported_ids,
            "claim_set_reconciles": True,
            "completion_blocked": bool(unsupported_ids),
            "completion_block_reasons": ["unsupported_material_claim"] if unsupported_ids else [],
        }


class DelfiReportedFieldsV2Adapter(DelfiReportedFieldsV1Adapter):
    version = "DelfiReportedFieldsV2Adapter/2.0"
    schema_version = "2.0"
    raw_field_aliases = {
        **DelfiReportedFieldsV1Adapter.raw_field_aliases,
        "antimicrobial_resistance": "amr",
        "virulence_factors": "virulence",
        "toxin_genes": "toxin",
        "integration_marker": "integrase",
        "temperate_lifestyle": "lysogeny",
        "site_specific_recombinase": "recombinase",
        "mobile_element_transposase": "transposase",
        "gene_transfer_risk": "horizontal_gene_transfer",
    }


def active_adapter_for_payload(payload: dict):
    declared = payload.get("declared_score_topology") or payload.get("score_schema")
    if isinstance(declared, dict) and (
        declared.get("parents") or declared.get("score_parents")
    ):
        return DeclaredScoreTopologyAdapter()
    version = str(
        payload.get("delfi_schema_version")
        or payload.get("score_schema_version")
        or payload.get("schema_adapter_version")
        or "1"
    ).lower()
    if version.startswith("2") or "v2" in version:
        return DelfiReportedFieldsV2Adapter()
    return DelfiReportedFieldsV1Adapter()


def extract_material_claim_specs(payload: dict) -> dict:
    return active_adapter_for_payload(payload or {}).extract(payload or {})


def leaf_claim_specs(payload: dict) -> list[dict]:
    return list(extract_material_claim_specs(payload).get("material_claim_specs") or [])


def required_leaf_claim_ids(payload: dict) -> list[str]:
    contract = extract_material_claim_specs(payload)
    return list(dict.fromkeys(
        claim_id
        for parent in contract.get("score_parent_claim_specs") or []
        for claim_id in parent.get("required_leaf_claim_ids") or []
    ))


def score_parent_required_leaf_ids(payload: dict, score_family: str) -> list[str]:
    """Return only the active schema's declared children for one score parent."""
    requested_family = str(score_family or "").strip()
    normalized_family = SCORE_FAMILY_ALIASES.get(
        requested_family.lower(), requested_family
    )
    contract = extract_material_claim_specs(payload)
    for parent in contract.get("score_parent_claim_specs") or []:
        if parent.get("score_family") == normalized_family:
            return sorted(set(parent.get("required_leaf_claim_ids") or []))
    return []


def claim_spec_inventory(payloads: list[dict]) -> dict:
    contracts = [extract_material_claim_specs(payload) for payload in payloads]
    required = [
        spec
        for contract in contracts
        for spec in contract.get("material_claim_specs") or []
    ]
    unmapped = [
        spec
        for contract in contracts
        for spec in contract.get("unmapped_material_claims") or []
    ]
    return {
        "claim_spec_schema_version": CLAIM_SPEC_SCHEMA_VERSION,
        "candidate_count": len(contracts),
        "required_material_claim_count": len(required),
        "required_material_claim_ids": [spec["claim_id"] for spec in required],
        "unmapped_material_claim_count": len(unmapped),
        "unmapped_material_claim_ids": [spec["claim_id"] for spec in unmapped],
        "completion_blocked": any(
            contract.get("completion_blocked") for contract in contracts
        ),
        "candidates": contracts,
    }
