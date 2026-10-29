"""Audit the DELFI score claim without rerunning genome screening.

The score JSON is the reported-claim layer.  This module reconstructs the
known score arithmetic from fields already present in that JSON.  It does not
download a genome, run a marker tool, or turn a missing FASTA into a failed
audit.  Literature and Ollama validation belong to a separate external layer.
"""

import hashlib
import json
from pathlib import Path


SCORE_FORMULA_VERSION = "delfi_reported_fields_v1"
SCORE_TOLERANCE = 0.011

# These are the penalty fields used by the current DELFI score arithmetic.
# Other reported fields are still retained in the contract, but do not acquire
# an invented numeric effect here.
PENALTIES = {
    "integrase": 0.30,
    "lysogeny": 0.25,
    "recombinase": 0.15,
    "transposase": 0.10,
    "amr": 0.35,
    "virulence": 0.35,
}

COMPONENT_FIELDS = (
    "amr",
    "virulence",
    "toxin",
    "integrase",
    "lysogeny",
    "recombinase",
    "transposase",
)
HARD_FLAG_FIELDS = COMPONENT_FIELDS


def _value(value):
    return value.get("value") if isinstance(value, dict) else value


def _bool_value(raw, field):
    value = raw.get(field)
    if field == "toxin" and value is None:
        value = raw.get("toxins")
    if field == "lysogeny" and value is None:
        value = raw.get("temperate_lifestyle")
    return value if isinstance(value, bool) else None


def _reported_score(score):
    return _value(score.get("genomic_safety_score"))


def _score_explanation(score, raw):
    score_field = score.get("genomic_safety_score")
    reasons = score_field.get("reasons") if isinstance(score_field, dict) else None
    if reasons:
        return list(reasons) if isinstance(reasons, list) else [str(reasons)]
    return [f"{field} reported true" for field in HARD_FLAG_FIELDS if _bool_value(raw, field) is True]


def _reconstruct(raw):
    missing = []
    score = 1.0
    lowering_factors = []
    for field, penalty in PENALTIES.items():
        value = _bool_value(raw, field)
        if value is None:
            missing.append(field)
        elif value:
            score -= penalty
            lowering_factors.append({"field": field, "effect": round(-penalty, 3), "penalty": penalty})
    return round(max(0.0, min(1.0, score)), 3), missing, lowering_factors


def _component_rows(raw, reported_score, reconstructed_score, missing):
    rows = []
    score_delta = None
    if reported_score is not None and reconstructed_score is not None:
        score_delta = round(reconstructed_score - reported_score, 3)
    for field in COMPONENT_FIELDS:
        value = _bool_value(raw, field)
        expected = round(-PENALTIES[field], 3) if field in PENALTIES and value is True else 0.0
        if value is None:
            observed = None
            consistent = False
            reason = "reported DELFI JSON field is missing"
        elif reported_score is None:
            observed = None
            consistent = False
            reason = "reported genomic safety score is missing"
        elif score_delta is not None and abs(score_delta) <= SCORE_TOLERANCE:
            observed = expected
            consistent = True
            reason = None
        else:
            # A final score mismatch cannot be assigned to one component from
            # JSON alone, so preserve that uncertainty instead of fabricating
            # an independently observed per-marker effect.
            observed = None
            consistent = False
            reason = "reported score does not match the DELFI field reconstruction"
        rows.append({
            "component": field,
            "reported_field": field,
            "reported_value": value,
            "expected_score_effect": expected,
            "observed_score_effect": observed,
            "internally_consistent": consistent,
            "inconsistency_reason": reason,
        })
    return rows


def _candidate_identity(candidate, score):
    return {
        "candidate": candidate,
        "identity_state": "score_json_candidate_identity",
        "candidate_label": score.get("sample") or candidate,
        "accession": score.get("accession") or score.get("genome_accession"),
        "input_fasta": None,
        "independent_screening_required": False,
        "independent_screening_not_performed": True,
        "note": "This audit consumes the existing DELFI score JSON; genome identity is not independently re-resolved.",
    }


def _external_validation_layer():
    return {
        "status": "unresolved",
        "confidence": 0.0,
        "confidence_field": "external_claim_validation_confidence",
        "note": "Literature/Ollama evidence is recorded separately by the evidence audit and is not inferred from score arithmetic.",
    }


def _score_logic_verdict(reported, reconstructed, missing):
    if reported is None or reconstructed is None:
        return "partially_reconstructable"
    if missing:
        return "partially_reconstructable"
    return "consistent" if abs(float(reported) - float(reconstructed)) <= SCORE_TOLERANCE else "inconsistent"


def _score_input_binding(score_path):
    score_path = Path(score_path).resolve()
    exists = score_path.is_file()
    return {
        "score_input_source_path": str(score_path),
        "score_input_sha256": (
            hashlib.sha256(score_path.read_bytes()).hexdigest()
            if exists else None
        ),
        "score_input_binding_status": (
            "bound_existing_score_json" if exists else "missing_score_json"
        ),
    }


def build_score_audit(reports_dir, outputs_dir, candidates):
    del outputs_dir  # Kept in the public signature for pipeline compatibility.
    contracts = []
    identities = []
    screenings = []
    comparisons = []
    recalculations = []
    traces = []
    score_rows = {}

    for candidate in candidates:
        score_path = Path(reports_dir) / f"{candidate}_score.json"
        input_binding = _score_input_binding(score_path)
        score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {}
        raw = score.get("raw_fields") or {}
        reported = _reported_score(score)
        reconstructed, missing, lowering_factors = _reconstruct(raw)
        logic_verdict = _score_logic_verdict(reported, reconstructed, missing)
        score_delta = round(reconstructed - reported, 3) if reported is not None else None
        hard_flags = [field for field in HARD_FLAG_FIELDS if _bool_value(raw, field) is True]
        component_rows = _component_rows(raw, reported, reconstructed, missing)
        external = _external_validation_layer()
        explanation = _score_explanation(score, raw)
        recalculation = {
            "candidate": candidate,
            **input_binding,
            "reported_score": reported,
            "score_reconstructed_from_json": reconstructed,
            "score_delta": score_delta,
            "score_logic_verdict": logic_verdict,
            "reported_hard_tier": score.get("hard_safety_tier") or score.get("safety_gate") or score.get("genomic_safety_label"),
            "hard_flags": hard_flags,
            "penalties": lowering_factors,
            "score_lowering_factors": lowering_factors,
            "score_explanation": explanation,
            "missing_reported_fields": missing,
            "external_claim_validation_status": external["status"],
            "external_claim_validation_confidence": external["confidence"],
            "score_json_consistency_confidence": 1.0 if logic_verdict == "consistent" else 0.0,
            "score_reliability": "diagnostic_only_reported_claim_consistency",
            "score_reliability_effect": "none_diagnostic_only_external_validation_required",
            "ranking_reliability_effect": (
                "diagnostic_only_external_ranking_validation_required"
                if logic_verdict == "consistent"
                else "diagnostic_inconsistency_requires_external_review"
            ),
        }
        contract = {
            "candidate": candidate,
            **input_binding,
            "reported_score": reported,
            "reported_hard_tier": recalculation["reported_hard_tier"],
            "hard_flags": hard_flags,
            "penalties": lowering_factors,
            "score_lowering_factors": lowering_factors,
            "score_explanation": explanation,
            "score_formula_version": SCORE_FORMULA_VERSION,
            "score_components": list(COMPONENT_FIELDS),
            "source_fields": sorted(raw),
            "external_validation_separate": True,
            "diagnostic_only": True,
            "counts_as_evidence": False,
            "affects_score_reliability": False,
            "affects_ranking_reliability": False,
            "audit_route_terminal_state": "completed_score_json_consistency",
            "succeeded": logic_verdict == "consistent",
        }
        contracts.append(contract)
        identities.append(_candidate_identity(candidate, score))
        screenings.append({
            "candidate": candidate,
            "status": "not_performed_by_policy",
            "source": "reported DELFI score JSON",
            "reason": "Issue #54 requires JSON score-field auditing without an independent FASTA marker rerun.",
        })
        comparisons.append({"candidate": candidate, "components": component_rows})
        recalculations.append(recalculation)
        traces.append({
            "candidate": candidate,
            **input_binding,
            "terminal_state": contract["audit_route_terminal_state"],
            "score_logic_verdict": logic_verdict,
            "external_validation_status": external["status"],
            "stop_reason": "score_json_arithmetic_complete_external_validation_separate",
        })
        score_rows[candidate] = recalculation

    reported_ranking = list(candidates)
    uncertain = [
        row["candidate"] for row in recalculations
        if row["score_logic_verdict"] != "consistent"
    ]
    ranking = {
        "reported_ranking": reported_ranking,
        "audited_ranking": reported_ranking,
        "ranking_changes": [],
        "ranking_reliability": (
            "diagnostic_inconsistency_requires_external_review"
            if uncertain else
            "diagnostic_only_external_ranking_validation_required"
        ),
        "score_logic_uncertain_candidates": uncertain,
        "note": "This preserves DELFI's reported order for display only. It is diagnostic and cannot validate or increase ranking reliability.",
    }
    return {
        "diagnostic_only": True,
        "counts_as_evidence": False,
        "affects_score_reliability": False,
        "affects_ranking_reliability": False,
        "external_validation_source": "literature_and_database_evidence_only",
        "score_audit_contract": {"candidates": contracts},
        "genome_identity_resolution": {"candidates": identities},
        "independent_marker_screening": {"candidates": screenings},
        "score_component_comparison": {"candidates": comparisons},
        "audited_score_recalculation": {"candidates": recalculations},
        "reported_vs_audited_ranking": ranking,
        "score_audit_execution_trace": {"candidates": traces},
    }
