"""Schema-driven extraction of material claims from DELFI score payloads.

The pipeline core consumes :class:`ClaimSpec` objects and never needs to know
literal DELFI marker field names.  Versioned adapters own those mappings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any


CLAIM_SPEC_SCHEMA_VERSION = "2026-07-21.claim-spec-v1"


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
    version = "DelfiReportedFieldsV1Adapter/1.0"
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
        parent_claim_id: str,
        *,
        ranking_materiality: bool = True,
        llm_judge_allowed: bool = True,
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
            required_evidence_source_types=list(policy["required"]),
            resolving_evidence_source_types=list(policy["resolving"]),
            synonyms=list(dict.fromkeys([*policy["synonyms"], *(extra_synonyms or [])])),
            deterministic_rules=list(dict.fromkeys([*policy["rules"], *(extra_rules or [])])),
            llm_judge_allowed=llm_judge_allowed,
            parent_claim_id=parent_claim_id,
            schema_adapter_version=self.version,
        )

    def extract(self, payload: dict) -> dict:
        candidate = str(payload.get("sample") or payload.get("phage_id") or "unknown_candidate")
        parent_id = f"{candidate}_REPORTED_SCORE"
        raw, raw_paths = self.normalized_raw_fields(payload)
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
                "lowers_reported_score" if present else "supports_reported_score", parent_id,
            ))

        lifestyle_values = {
            name: raw[name]
            for name in ("integrase", "lysogeny", "recombinase", "transposase")
            if name in raw
        }
        if lifestyle_values:
            present = any(value is True for value in lifestyle_values.values())
            leaves.append(self._make_spec(
                candidate, "LYSOGENY_MARKERS", [raw_paths[name] for name in lifestyle_values], lifestyle_values,
                (
                    f"{candidate} has reported temperate-lifestyle or mobile-element markers."
                    if present else
                    f"{candidate} has no reported temperate-lifestyle or mobile-element markers."
                ),
                "lysogeny_lifestyle", "presence" if present else "absence",
                "lowers_reported_score" if present else "supports_reported_score", parent_id,
            ))

        transduction_values = {
            name: raw[name]
            for name in ("transduction", "horizontal_gene_transfer")
            if name in raw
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
                "lowers_reported_score" if present else "supports_reported_score", parent_id,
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
                "genome_quality", "measured_component", "contributes_to_reported_score", parent_id,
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
                "annotation", "measured_component", "contributes_to_reported_score", parent_id,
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
                    "score_component", "measured_component", "contributes_to_reported_score", parent_id,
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
                domain, "penalty_or_explanation", "reported_score_reason", parent_id,
                extra_synonyms=[text],
            ))

        declared_material = set(_as_list(payload.get("material_fields")))
        field_metadata = payload.get("field_metadata") or {}
        if isinstance(field_metadata, dict):
            declared_material.update(
                name for name, metadata in field_metadata.items()
                if isinstance(metadata, dict) and metadata.get("score_materiality") in {True, "material"}
            )
        declared_nonmaterial = set(_as_list(payload.get("nonmaterial_fields")))
        if isinstance(field_metadata, dict):
            declared_nonmaterial.update(
                name for name, metadata in field_metadata.items()
                if isinstance(metadata, dict) and metadata.get("score_materiality") in {False, "nonmaterial"}
            )
        known_raw_names = set(self.raw_field_aliases)
        raw_payload = payload.get("raw_fields") or payload.get("raw_marker_fields") or {}
        unmapped = []
        for field in sorted(declared_material):
            short_name = str(field).rsplit("/", 1)[-1]
            if short_name in known_raw_names or short_name in explicit_components:
                continue
            value = raw_payload.get(short_name) if isinstance(raw_payload, dict) else None
            policy = DOMAIN_EVIDENCE_POLICY["unmapped_material"]
            spec = ClaimSpec(
                claim_id=f"{candidate}_UNMAPPED_MATERIAL_{_slug(short_name)}",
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
                deterministic_rules=list(policy["rules"]),
                llm_judge_allowed=False,
                parent_claim_id=parent_id,
                schema_adapter_version=self.version,
            )
            leaves.append(spec)
            unmapped.append(spec)

        if not leaves and (
            "genomic_safety_score" in payload or "phage_quality_score" in payload
        ):
            policy = DOMAIN_EVIDENCE_POLICY["unmapped_material"]
            spec = ClaimSpec(
                claim_id=f"{candidate}_UNMAPPED_MATERIAL_SCORE_BASIS",
                candidate_id=candidate,
                source_json_path="/genomic_safety_score" if "genomic_safety_score" in payload else "/phage_quality_score",
                reported_value=_score_value(payload.get("genomic_safety_score", payload.get("phage_quality_score"))),
                claim_text=f"The material basis of the reported DELFI score for {candidate} is not mapped.",
                semantic_domain="unmapped_material",
                claim_direction="unmapped",
                score_materiality="material",
                reported_score_effect="unknown_material_effect",
                ranking_materiality=True,
                required_evidence_source_types=list(policy["required"]),
                resolving_evidence_source_types=list(policy["resolving"]),
                synonyms=["reported score basis"],
                deterministic_rules=list(policy["rules"]),
                llm_judge_allowed=False,
                parent_claim_id=parent_id,
                schema_adapter_version=self.version,
            )
            leaves.append(spec)
            unmapped.append(spec)

        # Stable de-duplication matters when a score reason restates a
        # structured component. Claim identity, not list position, owns it.
        unique = {spec.claim_id: spec for spec in leaves}
        leaves = list(unique.values())
        parent_value = _score_value(payload.get("genomic_safety_score"))
        if parent_value is None:
            parent_value = _score_value(payload.get("phage_quality_score"))
        parent = ClaimSpec(
            claim_id=parent_id,
            candidate_id=candidate,
            source_json_path="/genomic_safety_score" if "genomic_safety_score" in payload else "/phage_quality_score",
            reported_value=parent_value,
            claim_text=f"The reported DELFI score for {candidate} is consistent with its material component claims.",
            semantic_domain="reported_score_consistency",
            claim_direction="aggregate",
            score_materiality="material_parent",
            reported_score_effect="aggregate_of_material_children",
            ranking_materiality=True,
            required_evidence_source_types=[],
            resolving_evidence_source_types=[],
            synonyms=["reported DELFI score", "score consistency"],
            deterministic_rules=["aggregate_only_from_material_child_verdicts"],
            llm_judge_allowed=False,
            parent_claim_id=None,
            schema_adapter_version=self.version,
        )
        ignored_nonmaterial = sorted(
            set(declared_nonmaterial)
            | ({str(name) for name in raw_payload} - known_raw_names - declared_material)
        ) if isinstance(raw_payload, dict) else sorted(declared_nonmaterial)
        return {
            "claim_spec_schema_version": CLAIM_SPEC_SCHEMA_VERSION,
            "schema_adapter_version": self.version,
            "candidate_id": candidate,
            "parent_claim_spec": parent.to_dict(),
            "material_claim_specs": [spec.to_dict() for spec in leaves],
            "unmapped_material_claims": [spec.to_dict() for spec in unmapped],
            "ignored_nonmaterial_fields": ignored_nonmaterial,
            "material_claim_count": len(leaves),
            "completion_blocked": bool(unmapped),
            "completion_block_reasons": ["unmapped_material_claim"] if unmapped else [],
        }


class DelfiReportedFieldsV2Adapter(DelfiReportedFieldsV1Adapter):
    version = "DelfiReportedFieldsV2Adapter/2.0"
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
    return [spec["claim_id"] for spec in leaf_claim_specs(payload)]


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
        "completion_blocked": bool(unmapped),
        "candidates": contracts,
    }
