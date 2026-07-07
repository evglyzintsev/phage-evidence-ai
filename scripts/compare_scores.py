import argparse
import json
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path.home() / "phage-evidence-ai"
OUTPUTS_DIR = BASE_DIR / "outputs"


# ============================================================
# Helpers
# ============================================================

def get_score_value(obj):
    if isinstance(obj, dict):
        return obj.get("value")
    return obj


def fmt_score(value):
    if value is None:
        return "NA"
    if isinstance(value, (int, float)):
        return round(value, 3)
    return value


def score_reliability_sort_value(label: str):
    order = {
        "internally_verified": 3,
        "partial": 2,
        "needs_manual_review": 1,
        "score_mismatch": 0,
        "unknown": 0,
        None: 0,
    }
    return order.get(label, 0)


def literature_consistency_sort_value(status: str):
    order = {
        "supported": 3,
        "supports": 3,
        "not_contradicted": 3,
        "supports_risk_penalty": 3,
        "partially_supports": 2,
        "requires_full_text": 2,
        "partially_supported": 2,
        "does_not_address": 1,
        "not_addressed": 1,
        "missing": 0,
        "contradicts": -1,
        "contradicted": -1,
        "contradicted_or_needs_review": -1,
        None: 0,
    }
    return order.get(status, 0)


def schema_number(schema_version):
    try:
        parts = str(schema_version).split(".")
        return tuple(int(p) for p in parts[:3])
    except Exception:
        return (0, 0, 0)


def load_audits(outputs_dir: Path):
    files = sorted(outputs_dir.glob("*_evidence_audit_backend.json"))
    audits = []

    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)
            data["_source_file"] = str(file)
            audits.append(data)

    return audits


def verdict_counts(claims):
    counts = {}

    for claim in claims:
        verdict = claim.get("verdict", "UNKNOWN")
        counts[verdict] = counts.get(verdict, 0) + 1

    return counts


def extract_validation_profile(audit):
    """
    Supports both new schema >=0.7 and older backend files.

    New schema:
      evidence_validation.validation_profile.pipeline_confidence
      evidence_validation.validation_profile.literature_confidence
      evidence_validation.validation_profile.therapeutic_readiness
      evidence_validation.validation_profile.evidence_confidence

    Old schema:
      evidence_validation.evidence_confidence only
    """

    evidence_validation = audit.get("evidence_validation", {})
    profile = evidence_validation.get("validation_profile")

    if profile:
        return {
            "pipeline_confidence": profile.get("pipeline_confidence", {
                "score": None,
                "label": "unknown"
            }),
            "literature_confidence": profile.get("literature_confidence", {
                "score": None,
                "label": "unknown"
            }),
            "therapeutic_readiness": profile.get("therapeutic_readiness", {
                "score": None,
                "status": "unknown"
            }),
            "evidence_confidence": profile.get("evidence_confidence", {
                "score": None,
                "label": "unknown"
            }),
            "evidence_status": profile.get("evidence_status", {})
        }

    # Legacy fallback.
    legacy_evidence = evidence_validation.get("evidence_confidence", {})
    evidence_refs = evidence_validation.get("evidence_references", [])

    paper_refs = [
        r for r in evidence_refs
        if r.get("source") != "score.json"
    ]

    if paper_refs:
        literature_score = 0.35
        literature_label = "low"
    else:
        literature_score = 0.0
        literature_label = "none"

    return {
        "pipeline_confidence": {
            "score": None,
            "label": "legacy_unknown"
        },
        "literature_confidence": {
            "score": literature_score,
            "label": literature_label
        },
        "therapeutic_readiness": {
            "score": None,
            "status": "legacy_unknown"
        },
        "evidence_confidence": {
            "score": legacy_evidence.get("score"),
            "label": legacy_evidence.get("label", "legacy_unknown")
        },
        "evidence_status": {}
    }


def count_warning_types(warnings):
    counts = {}

    for warning in warnings:
        wtype = warning.get("warning_type", "unknown")
        counts[wtype] = counts.get(wtype, 0) + 1

    return counts


def summarize_phage(audit):
    genomic = audit.get("genomic_prediction", {})
    classification = audit.get("classification", {})
    warnings = audit.get("internal_consistency_warnings", [])
    claims = audit.get("claim_audits", [])
    validation = extract_validation_profile(audit)
    score_audit_root = audit.get("score_audit", {})
    score_audit = score_audit_root.get("score_audit", {})
    score_reliability = audit.get("score_reliability") or score_audit_root.get("score_reliability", {})
    evidence_adjusted = score_audit_root.get("evidence_adjusted_interpretation", {})

    genomic_safety = get_score_value(genomic.get("genomic_safety_score"))
    genome_quality = get_score_value(genomic.get("genome_quality_score"))
    annotation_confidence = get_score_value(genomic.get("annotation_confidence_score"))

    phage_quality = genomic.get("phage_quality_score")
    safety_gate = get_score_value(genomic.get("safety_gate"))

    red_flags = []
    uncertainty_warnings = []

    for warning in warnings:
        wtype = warning.get("warning_type")

        if wtype in {"temperate_phage_risk", "safety_red_flag"}:
            red_flags.append(warning)
        else:
            uncertainty_warnings.append(warning)

    schema = audit.get("schema_version", "unknown")
    stale_schema = schema_number(schema) < (0, 7, 0)

    evidence_status = validation.get("evidence_status", {})

    return {
        "phage_id": audit.get("phage_id"),
        "schema_version": schema,
        "stale_schema": stale_schema,
        "source_file": audit.get("_source_file"),

        "score_reliability_label": score_audit.get("reliability_label", "unknown"),
        "score_arithmetic_status": score_reliability.get("score_arithmetic_status", score_audit.get("arithmetic_status", "unknown")),
        "recomputed_genomic_safety_score": score_reliability.get("recomputed_score", score_audit.get("recomputed_genomic_safety_score")),
        "pipeline_input_status": score_reliability.get("input_support_status", score_audit.get("pipeline_input_status", "unknown")),
        "literature_consistency": score_reliability.get("literature_consistency", score_audit.get("literature_consistency", "unknown")),
        "score_interpretation": score_reliability.get("interpretation", score_audit.get("score_interpretation", "")),
        "score_reliability": score_reliability,
        "evidence_adjusted_interpretation": evidence_adjusted,

        "phage_quality_score": phage_quality,
        "safety_gate_value": safety_gate,
        "genomic_safety_score": genomic_safety,
        "genome_quality_score": genome_quality,
        "annotation_confidence_score": annotation_confidence,

        "pipeline_confidence_score": validation["pipeline_confidence"].get("score"),
        "pipeline_confidence_label": validation["pipeline_confidence"].get("label"),

        "literature_confidence_score": validation["literature_confidence"].get("score"),
        "literature_confidence_label": validation["literature_confidence"].get("label"),

        "therapeutic_readiness_score": validation["therapeutic_readiness"].get("score"),
        "therapeutic_readiness_status": validation["therapeutic_readiness"].get("status"),

        "combined_evidence_score": validation["evidence_confidence"].get("score"),
        "combined_evidence_label": validation["evidence_confidence"].get("label"),

        "full_text_pdf_count": evidence_status.get("full_text_pdf_count", 0),
        "abstract_text_count": evidence_status.get("abstract_text_count", 0),
        "sample_specific_abstract_count": evidence_status.get("sample_specific_abstract_count", 0),
        "shared_general_abstract_count": evidence_status.get("shared_general_abstract_count", 0),

        "validated_priority_class": classification.get("validated_priority_class"),
        "genomic_safety_label": classification.get("genomic_safety_label"),

        "red_flag_count": len(red_flags),
        "uncertainty_warning_count": len(uncertainty_warnings),
        "red_flags": red_flags,
        "uncertainty_warnings": uncertainty_warnings,
        "warning_type_counts": count_warning_types(warnings),

        "claim_verdict_counts": verdict_counts(claims),
        "text_description": audit.get("human_readable", {}).get("text_description", "")
    }


# ============================================================
# Ranking logic
# ============================================================

def safety_tier(phage):
    """
    Higher tier = safer prioritisation.

    Hard penalty:
    - Any temperate/safety red flag puts the phage in tier 0.
    - Literature/evidence confidence cannot rescue hard red flags.
    """

    if phage["red_flag_count"] > 0:
        return 0

    genomic_safety = phage.get("genomic_safety_score")

    if genomic_safety is None:
        return 1

    if genomic_safety < 0.5:
        return 1

    if genomic_safety < 0.75:
        return 2

    return 3


def therapeutic_sort_score(phage):
    status = phage.get("therapeutic_readiness_status")

    if status == "partially_supported":
        return 2
    if status == "insufficient_evidence":
        return 1
    if status == "contradicted_or_manual_review":
        return 0
    if status == "manual_review":
        return 0.5

    return 0


def classify_ranking_reason(phage):
    tier = safety_tier(phage)

    if phage["red_flag_count"] > 0:
        red_flag_types = [w.get("warning_type") for w in phage["red_flags"]]
        return {
            "reason_class": "lower_rank_due_to_hard_safety_red_flags",
            "explanation": (
                "Hard-penalized because safety/temperate markers were detected: "
                + ", ".join(red_flag_types)
            )
        }

    if phage.get("score_arithmetic_status") == "mismatch":
        return {
            "reason_class": "score_mismatch_requires_manual_review",
            "explanation": (
                "The reported genomic safety score does not match the recomputed score under the known prototype formula."
            )
        }

    if phage.get("literature_consistency") in {"contradicted", "contradicts"}:
        return {
            "reason_class": "literature_contradicts_pipeline_assumption",
            "explanation": (
                "Loaded literature appears to contradict a key pipeline assumption. Manual review is required before ranking."
            )
        }

    if tier == 1:
        return {
            "reason_class": "lower_rank_due_to_low_or_unknown_genomic_safety",
            "explanation": (
                "Low or unknown genomic safety prevents high prioritisation."
            )
        }

    lit_score = phage.get("literature_confidence_score")

    if lit_score is None or lit_score == 0:
        return {
            "reason_class": "genomically_promising_but_no_literature_support",
            "explanation": (
                "No hard safety red flags and good genomic safety, but no useful paper-based support "
                "was used in the audit."
            )
        }

    if lit_score < 0.45:
        return {
            "reason_class": "genomically_promising_but_weak_literature_support",
            "explanation": (
                "No hard safety red flags and good genomic safety, but literature support is weak."
            )
        }

    if phage["uncertainty_warning_count"] > 0:
        warning_types = [w.get("warning_type") for w in phage["uncertainty_warnings"]]
        return {
            "reason_class": "promising_but_requires_manual_review",
            "explanation": (
                "No hard safety red flags, but uncertainty warnings require review: "
                + ", ".join(warning_types)
            )
        }

    return {
        "reason_class": "ranking_reasonably_supported",
        "explanation": (
            "No hard safety red flags and acceptable genomic/literature support."
        )
    }


def sort_phages(phages):
    """
    Main ranking:
      1. hard safety tier
      2. genomic safety score
      3. therapeutic readiness status
      4. literature confidence
      5. pipeline confidence
      6. fewer uncertainty warnings

    Important:
      Literature confidence never outranks hard safety red flags.
    """

    return sorted(
        phages,
        key=lambda p: (
            safety_tier(p),
            p["genomic_safety_score"] if p["genomic_safety_score"] is not None else -1,
            score_reliability_sort_value(p.get("score_reliability_label")),
            literature_consistency_sort_value(p.get("literature_consistency")),
            therapeutic_sort_score(p),
            p["literature_confidence_score"] if p["literature_confidence_score"] is not None else -1,
            p["pipeline_confidence_score"] if p["pipeline_confidence_score"] is not None else -1,
            -p["uncertainty_warning_count"]
        ),
        reverse=True
    )


# ============================================================
# Pairwise comparison
# ============================================================

def almost_equal(a, b, tolerance=1e-6):
    if a is None or b is None:
        return False
    return abs(a - b) <= tolerance


def compare_pair(higher, lower):
    higher_tier = safety_tier(higher)
    lower_tier = safety_tier(lower)

    higher_genomic = higher.get("genomic_safety_score")
    lower_genomic = lower.get("genomic_safety_score")

    higher_lit = higher.get("literature_confidence_score") or 0
    lower_lit = lower.get("literature_confidence_score") or 0

    if higher_tier > lower_tier:
        conclusion = "ranking_supported_by_hard_safety_tier"

        if lower["red_flag_count"] > 0:
            explanation = (
                f"{higher['phage_id']} ranks above {lower['phage_id']} because "
                f"{higher['phage_id']} has no hard safety red flags, while "
                f"{lower['phage_id']} is hard-penalized by detected safety/temperate-phage markers."
            )
        else:
            explanation = (
                f"{higher['phage_id']} ranks above {lower['phage_id']} because it has a higher "
                f"safety tier based on genomic safety and hard-warning status."
            )

    elif higher_tier == lower_tier and almost_equal(higher_genomic, lower_genomic):
        if higher_lit > lower_lit:
            conclusion = "soft_tie_break_by_literature_confidence"
            explanation = (
                f"{higher['phage_id']} and {lower['phage_id']} are in the same hard safety tier "
                f"and have the same genomic safety score. {higher['phage_id']} is placed higher only "
                f"as a soft tie-break because it has stronger literature confidence "
                f"({fmt_score(higher_lit)} vs {fmt_score(lower_lit)}). This is not a strong biological "
                f"ranking unless the literature is sample-specific and relevant."
            )
        else:
            conclusion = "ranking_effectively_tied"
            explanation = (
                f"{higher['phage_id']} and {lower['phage_id']} are effectively tied by hard safety tier "
                f"and genomic safety. Their order should be treated as provisional."
            )

    elif (
        higher_genomic is not None
        and lower_genomic is not None
        and higher_genomic > lower_genomic
    ):
        conclusion = "ranking_supported_by_genomic_safety_difference"
        explanation = (
            f"{higher['phage_id']} has a higher genomic safety score than {lower['phage_id']}."
        )

    elif higher_lit > lower_lit:
        conclusion = "soft_ranking_by_literature_confidence"
        explanation = (
            f"{higher['phage_id']} ranks higher mainly because of stronger literature confidence. "
            "This should be treated as a soft tie-break, not proof of therapeutic superiority."
        )

    else:
        conclusion = "ranking_needs_manual_review"
        explanation = (
            f"The ranking between {higher['phage_id']} and {lower['phage_id']} is not strongly "
            "explained by current safety/evidence fields."
        )

    if higher.get("score_arithmetic_status") == "mismatch" or lower.get("score_arithmetic_status") == "mismatch":
        ranking_reliability = {
            "ranking_status": "weak",
            "main_reason": "At least one phage has a score arithmetic mismatch.",
            "limits": ["Rerun evidence_audit.py and inspect score_audit before trusting this ranking."]
        }
    elif higher.get("literature_consistency") in {"contradicted", "contradicts"} or lower.get("literature_consistency") in {"contradicted", "contradicts"}:
        ranking_reliability = {
            "ranking_status": "contradicted",
            "main_reason": "Loaded literature contradicts at least one pipeline assumption.",
            "limits": ["Manual paper review is required before relying on the ordering."]
        }
    elif higher_tier > lower_tier:
        ranking_reliability = {
            "ranking_status": "strongly_supported",
            "main_reason": "Different hard safety tiers.",
            "limits": ["This supports prioritisation for review, not final therapeutic approval."]
        }
    elif higher_tier == lower_tier and almost_equal(higher_genomic, lower_genomic):
        ranking_reliability = {
            "ranking_status": "soft_tie",
            "main_reason": "Same hard safety tier and same genomic safety score.",
            "limits": ["Secondary evidence can order them provisionally, but this is not a strong biological separation."]
        }
    else:
        ranking_reliability = {
            "ranking_status": "moderately_supported",
            "main_reason": "Ranking follows genomic safety and secondary evidence fields.",
            "limits": ["Manual review is still required for therapeutic interpretation."]
        }

    return {
        "ranking_reliability": ranking_reliability,
        "higher_ranked_phage": higher["phage_id"],
        "lower_ranked_phage": lower["phage_id"],
        "comparison_conclusion": conclusion,
        "explanation": explanation,
        "higher_summary": {
            "safety_tier": higher_tier,
            "genomic_safety_score": higher["genomic_safety_score"],
            "pipeline_confidence_score": higher["pipeline_confidence_score"],
            "literature_confidence_score": higher["literature_confidence_score"],
            "therapeutic_readiness_status": higher["therapeutic_readiness_status"],
            "score_reliability_label": higher.get("score_reliability_label"),
            "literature_consistency": higher.get("literature_consistency"),
            "red_flag_count": higher["red_flag_count"],
            "uncertainty_warning_count": higher["uncertainty_warning_count"],
            "ranking_reason": higher["ranking_reason"]
        },
        "lower_summary": {
            "safety_tier": lower_tier,
            "genomic_safety_score": lower["genomic_safety_score"],
            "pipeline_confidence_score": lower["pipeline_confidence_score"],
            "literature_confidence_score": lower["literature_confidence_score"],
            "therapeutic_readiness_status": lower["therapeutic_readiness_status"],
            "score_reliability_label": lower.get("score_reliability_label"),
            "literature_consistency": lower.get("literature_consistency"),
            "red_flag_count": lower["red_flag_count"],
            "uncertainty_warning_count": lower["uncertainty_warning_count"],
            "ranking_reason": lower["ranking_reason"]
        }
    }


def compare_pairwise(sorted_phages):
    comparisons = []

    for i in range(len(sorted_phages)):
        for j in range(i + 1, len(sorted_phages)):
            higher = sorted_phages[i]
            lower = sorted_phages[j]
            comparisons.append(compare_pair(higher, lower))

    return comparisons


def overall_ranking_reliability(sorted_phages, pairwise):
    if not sorted_phages:
        return {
            "ranking_status": "weak",
            "main_reason": "No phages were available for ranking.",
            "limits": ["Generate evidence audits before interpreting ranking reliability."]
        }

    if any(p.get("score_arithmetic_status") == "mismatch" for p in sorted_phages):
        return {
            "ranking_status": "weak",
            "main_reason": "At least one phage has a score arithmetic mismatch.",
            "limits": ["Inspect score_reliability before trusting the ordering."]
        }

    if any(p.get("literature_consistency") in {"contradicted", "contradicts"} for p in sorted_phages):
        return {
            "ranking_status": "contradicted",
            "main_reason": "Loaded literature contradicts at least one pipeline assumption.",
            "limits": ["Manual review is required before relying on the ranking."]
        }

    if any(comp.get("ranking_reliability", {}).get("ranking_status") == "soft_tie" for comp in pairwise):
        top = sorted_phages[0]
        tied_with_top = [
            p for p in sorted_phages[1:]
            if safety_tier(top) == safety_tier(p)
            and almost_equal(top.get("genomic_safety_score"), p.get("genomic_safety_score"))
            and top.get("red_flag_count") == p.get("red_flag_count")
        ]
        if tied_with_top:
            return {
                "ranking_status": "soft_tie",
                "main_reason": "The top candidates share the same hard safety tier and genomic safety score.",
                "limits": [
                    "Secondary evidence may order candidates provisionally.",
                    "Do not present same-tier/same-score candidates as clearly separated."
                ]
            }

    if len(sorted_phages) >= 2 and safety_tier(sorted_phages[0]) > safety_tier(sorted_phages[1]):
        return {
            "ranking_status": "strongly_supported",
            "main_reason": "The top candidate is separated by a hard safety tier difference.",
            "limits": ["This supports review prioritisation, not final therapeutic approval."]
        }

    return {
        "ranking_status": "moderately_supported",
        "main_reason": "Ranking follows hard safety tier, genomic safety, and secondary evidence fields.",
        "limits": ["Manual review is still required for therapeutic interpretation."]
    }


# ============================================================
# Bias checks
# ============================================================

def detect_interpretation_warnings(phages):
    warnings = []

    for phage in phages:
        genomic_score = phage.get("genomic_safety_score")
        lit_score = phage.get("literature_confidence_score")
        pipeline_score = phage.get("pipeline_confidence_score")

        if phage.get("stale_schema"):
            warnings.append({
                "phage_id": phage["phage_id"],
                "warning_type": "stale_audit_schema",
                "message": (
                    f"This audit JSON uses old schema {phage.get('schema_version')}. "
                    "Rerun evidence_audit.py before trusting the comparison."
                )
            })

        if phage.get("score_arithmetic_status") == "mismatch":
            warnings.append({
                "phage_id": phage["phage_id"],
                "warning_type": "score_arithmetic_mismatch",
                "message": (
                    "The reported genomic safety score does not match the recomputed score under the known prototype formula."
                )
            })

        if phage.get("literature_consistency") in {"contradicted", "contradicts"}:
            warnings.append({
                "phage_id": phage["phage_id"],
                "warning_type": "paper_json_contradiction",
                "message": (
                    "Loaded literature appears to contradict a key score.json assumption. Ranking reliability is reduced."
                )
            })

        if phage["red_flag_count"] > 0 and pipeline_score and pipeline_score >= 0.7:
            warnings.append({
                "phage_id": phage["phage_id"],
                "warning_type": "evidence_supports_risk_not_priority",
                "message": (
                    "High pipeline confidence may mean the risky features are confidently detected, "
                    "not that the phage is a better therapeutic candidate."
                )
            })

        if (
            genomic_score is not None
            and genomic_score >= 0.75
            and (lit_score is None or lit_score < 0.45)
            and phage["red_flag_count"] == 0
        ):
            warnings.append({
                "phage_id": phage["phage_id"],
                "warning_type": "high_genomic_safety_low_literature_confidence",
                "message": (
                    "This phage has high genomic safety but weak/no literature support in the current audit. "
                    "Classify as promising but under-validated, not fully validated."
                )
            })

    # Same-tier tie warnings.
    for i in range(len(phages)):
        for j in range(i + 1, len(phages)):
            a = phages[i]
            b = phages[j]

            if (
                safety_tier(a) == safety_tier(b)
                and almost_equal(a.get("genomic_safety_score"), b.get("genomic_safety_score"))
                and a["red_flag_count"] == b["red_flag_count"]
            ):
                warnings.append({
                    "phage_id": f"{a['phage_id']} / {b['phage_id']}",
                    "warning_type": "soft_tie_between_candidates",
                    "message": (
                        f"{a['phage_id']} and {b['phage_id']} have the same hard safety tier and genomic safety score. "
                        "Their order should be treated as a soft tie-break, not a strong biological ranking."
                    )
                })

    return warnings


# ============================================================
# Report writing
# ============================================================

def write_markdown_report(path: Path, final: dict):
    ranked = final["ranked_phages"]
    pairwise = final["pairwise_comparisons"]
    warnings = final["interpretation_warnings"]
    ranking_reliability = final.get("ranking_reliability", {})

    with open(path, "w", encoding="utf-8") as f:
        f.write("# Ranking Validation Report\n\n")

        f.write("## Ranking Method\n\n")
        f.write("- Primary: hard safety tier and genomic safety score.\n")
        f.write("- Secondary: therapeutic-readiness status and literature confidence.\n")
        f.write("- Hard penalty: safety red flags and temperate-phage risk.\n")
        f.write("- Important rule: literature confidence cannot rescue a phage with hard genomic safety red flags.\n")
        f.write("- Important rule: candidates with the same hard safety tier and genomic safety should be treated as soft ties unless strong sample-specific evidence separates them.\n\n")

        f.write("## Overall Interpretation\n\n")
        f.write(
            f"Ranking reliability: **{ranking_reliability.get('ranking_status')}** — "
            f"{ranking_reliability.get('main_reason')}\n\n"
        )

        if len(ranked) >= 2:
            top = ranked[0]
            second = ranked[1]

            if safety_tier(top) == safety_tier(second) and almost_equal(
                top.get("genomic_safety_score"),
                second.get("genomic_safety_score")
            ):
                f.write(
                    f"{top['phage_id']} and {second['phage_id']} are in the same hard safety tier "
                    f"and have the same genomic safety score. {top['phage_id']} is listed first only "
                    f"because of secondary tie-breakers such as literature confidence or therapeutic-readiness status. "
                    "This should be interpreted as a provisional ordering, not a strong biological difference.\n\n"
                )
            else:
                f.write(
                    f"{top['phage_id']} ranks first because it has the strongest combination of hard safety tier, "
                    f"genomic safety, therapeutic-readiness status, and literature support. "
                    "This ranking supports prioritisation for review, not final therapeutic approval.\n\n"
                )

            hard_penalized = [p for p in ranked if p["red_flag_count"] > 0]
            if hard_penalized:
                names = ", ".join(p["phage_id"] for p in hard_penalized)
                f.write(
                    f"Hard-penalized phages: {names}. These are ranked lower because safety/temperate-phage "
                    "markers were detected, not necessarily because their assemblies are low quality.\n\n"
                )

        elif len(ranked) == 1:
            f.write(
                f"Only one phage was available: {ranked[0]['phage_id']}. No pairwise ranking comparison could be made.\n\n"
            )
        else:
            f.write("No phages were available for comparison.\n\n")

        f.write("## Ranked Phages\n\n")
        f.write("| Rank | Phage | Safety tier | Genomic safety | Score reliability | Literature consistency | Pipeline conf. | Literature conf. | Therapeutic status | Hard flags | Reason |\n")
        f.write("|---:|---|---:|---:|---|---|---:|---:|---|---:|---|\n")

        for idx, phage in enumerate(ranked, start=1):
            reason = phage["ranking_reason"]["reason_class"]

            f.write(
                f"| {idx} | {phage['phage_id']} | "
                f"{phage['safety_tier']} | "
                f"{fmt_score(phage['genomic_safety_score'])} | "
                f"{phage.get('score_reliability_label')} | "
                f"{phage.get('literature_consistency')} | "
                f"{fmt_score(phage['pipeline_confidence_score'])} | "
                f"{fmt_score(phage['literature_confidence_score'])} | "
                f"{phage['therapeutic_readiness_status']} | "
                f"{phage['red_flag_count']} | "
                f"{reason} |\n"
            )

        f.write("\n## Interpretation Warnings\n\n")
        if warnings:
            for warning in warnings:
                f.write(
                    f"- **{warning['phage_id']}** — {warning['warning_type']}: "
                    f"{warning['message']}\n"
                )
        else:
            f.write("- No major interpretation warnings generated.\n")

        f.write("\n## Pairwise Comparisons\n\n")
        for comp in pairwise:
            reliability = comp.get("ranking_reliability", {})
            f.write(
                f"- **{comp['higher_ranked_phage']} vs {comp['lower_ranked_phage']}**: "
                f"{comp['comparison_conclusion']}. {comp['explanation']} "
                f"Reliability: **{reliability.get('ranking_status')}** — {reliability.get('main_reason')}\n"
            )


# ============================================================
# Main
# ============================================================

def generate_report(outputs_dir: Path):
    audits = load_audits(outputs_dir)

    if not audits:
        print(f"No backend audit JSON files found in {outputs_dir}")
        return

    phages = [summarize_phage(audit) for audit in audits]

    for phage in phages:
        phage["safety_tier"] = safety_tier(phage)
        phage["ranking_reason"] = classify_ranking_reason(phage)

    sorted_phages = sort_phages(phages)
    pairwise = compare_pairwise(sorted_phages)
    ranking_reliability = overall_ranking_reliability(sorted_phages, pairwise)
    interpretation_warnings = detect_interpretation_warnings(sorted_phages)

    final = {
        "schema_version": "0.9.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),

        "ranking_method": {
            "primary": "hard_safety_tier_then_genomic_safety",
            "secondary": "therapeutic_readiness_status_then_literature_confidence",
            "tertiary": "pipeline_confidence",
            "penalties": [
                "temperate_phage_risk",
                "safety_red_flag"
            ],
            "important_rules": [
                "Literature confidence cannot rescue hard genomic safety red flags.",
                "Pipeline confidence and literature confidence are separate.",
                "Candidates with the same hard safety tier and genomic safety should be treated as soft ties unless strong sample-specific evidence separates them.",
                "Ranking supports review prioritisation, not final therapeutic approval."
            ]
        },

        "ranking_reliability": ranking_reliability,
        "ranked_phages": sorted_phages,
        "pairwise_comparisons": pairwise,
        "interpretation_warnings": interpretation_warnings,

        "backend_notes": {
            "recommended_frontend_fields": [
                "ranked_phages",
                "pairwise_comparisons",
                "interpretation_warnings"
            ],
            "recommended_database_tables": [
                "phage_ranking_validation_reports",
                "phage_pairwise_ranking_comparisons",
                "phage_ranking_interpretation_warnings"
            ]
        }
    }

    json_path = outputs_dir / "ranking_validation_report.json"
    md_path = outputs_dir / "ranking_validation_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    write_markdown_report(md_path, final)

    print("Saved:")
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare phage evidence audit scores.")
    parser.add_argument("--outputs-dir", default=str(OUTPUTS_DIR))

    args = parser.parse_args()
    generate_report(Path(args.outputs_dir))
