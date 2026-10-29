POLICY_VERSION = "2026-07-07.layered-v1"

PIPELINE_SCORE_EVIDENCE = "pipeline_score_evidence"
DIRECT_LITERATURE_EVIDENCE = "direct_literature_evidence"
REFERENCE_RULE_EVIDENCE = "reference_rule_evidence"
RANKING_LOGIC = "ranking_logic"

CLAIM_POLICIES = {
    "genome_quality": {
        "canonical_claim_type": "pipeline_quality_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": False,
        "missing_evidence_should_trigger_online_fetch": False,
        "affects_ranking": True,
    },
    "lifestyle_safety": {
        "canonical_claim_type": "pipeline_marker_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "amr_virulence": {
        "canonical_claim_type": "pipeline_marker_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "transduction_safety": {
        "canonical_claim_type": "external_safety_claim",
        "primary_evidence_layer": DIRECT_LITERATURE_EVIDENCE,
        "literature_required_for_raw_claim": True,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "annotation_completeness": {
        "canonical_claim_type": "pipeline_annotation_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": False,
        "missing_evidence_should_trigger_online_fetch": False,
        "affects_ranking": True,
    },
    "core_phage_biology": {
        "canonical_claim_type": "pipeline_annotation_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": False,
        "missing_evidence_should_trigger_online_fetch": False,
        "affects_ranking": True,
    },
    "host_evidence": {
        "canonical_claim_type": "host_metadata_claim",
        "primary_evidence_layer": PIPELINE_SCORE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "therapeutic_interpretation": {
        "canonical_claim_type": "therapeutic_readiness_claim",
        "primary_evidence_layer": DIRECT_LITERATURE_EVIDENCE,
        "literature_required_for_raw_claim": True,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "ranking_claim": {
        "canonical_claim_type": "ranking_claim",
        "primary_evidence_layer": RANKING_LOGIC,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": False,
        "affects_ranking": True,
    },
    "material_score_component": {
        "canonical_claim_type": "material_score_component",
        "primary_evidence_layer": DIRECT_LITERATURE_EVIDENCE,
        "literature_required_for_raw_claim": True,
        "llm_judge_useful": True,
        "missing_evidence_should_trigger_online_fetch": True,
        "affects_ranking": True,
    },
    "unmapped_material_claim": {
        "canonical_claim_type": "unmapped_material_claim",
        "primary_evidence_layer": REFERENCE_RULE_EVIDENCE,
        "literature_required_for_raw_claim": False,
        "llm_judge_useful": False,
        "missing_evidence_should_trigger_online_fetch": False,
        "affects_ranking": True,
    },
}

PIPELINE_PROVENANCE_REQUESTS = [
    "database names",
    "database versions",
    "search thresholds",
    "annotation tool versions",
    "automated adjudication of borderline or hypothetical hits",
]

HOST_EVIDENCE_REQUESTS = [
    "host_metadata.json entry",
    "target host strain",
    "strain-level host-range table",
    "phenotypic killing assay",
    "host specificity or receptor evidence",
]

THERAPEUTIC_EVIDENCE_REQUESTS = [
    "host_range",
    "EOP",
    "time_kill",
    "CFU_reduction",
    "biofilm_reduction",
    "in_vivo",
    "safety_purity",
    "direct therapeutic validation",
    "preclinical or clinical evidence",
    "phenotypic killing assay",
    "transduction-risk assessment",
    "production or purity evidence",
]


def get_claim_policy(claim_type: str) -> dict:
    policy = CLAIM_POLICIES.get(claim_type, {})
    return {
        "canonical_claim_type": policy.get("canonical_claim_type", claim_type or "unknown_claim"),
        "primary_evidence_layer": policy.get("primary_evidence_layer", DIRECT_LITERATURE_EVIDENCE),
        "literature_required_for_raw_claim": bool(policy.get("literature_required_for_raw_claim", True)),
        "llm_judge_useful": bool(policy.get("llm_judge_useful", True)),
        "missing_evidence_should_trigger_online_fetch": bool(policy.get("missing_evidence_should_trigger_online_fetch", True)),
        "affects_ranking": bool(policy.get("affects_ranking", False)),
    }


def is_pipeline_claim(claim_type: str) -> bool:
    return get_claim_policy(claim_type)["primary_evidence_layer"] == PIPELINE_SCORE_EVIDENCE


def should_skip_llm_judge(claim_type: str) -> bool:
    return not get_claim_policy(claim_type)["llm_judge_useful"]


def should_trigger_online_fetch(claim_type: str) -> bool:
    return get_claim_policy(claim_type)["missing_evidence_should_trigger_online_fetch"]


def needed_evidence_types(claim_type: str, report_values=None) -> list:
    values = report_values or {}
    if claim_type == "amr_virulence":
        return [
            "exact_candidate_amr_absence_or_presence",
            "exact_candidate_virulence_absence_or_presence",
            "exact_candidate_toxin_screening",
            "pipeline_marker_provenance",
        ]
    if claim_type == "transduction_safety":
        return [
            "exact-candidate generalized-transduction evidence",
            "exact-candidate horizontal-gene-transfer evidence",
            "exact-candidate DNA-packaging evidence with natural-infection scope",
        ]
    if claim_type in {"lifestyle_safety", "genome_quality", "annotation_completeness", "core_phage_biology"}:
        if claim_type == "lifestyle_safety":
            return list(PIPELINE_PROVENANCE_REQUESTS) + [
                "exact-candidate lifecycle/lysogeny literature",
                "exact-candidate transduction or horizontal-gene-transfer evidence",
            ]
        return list(PIPELINE_PROVENANCE_REQUESTS)
    if claim_type == "host_evidence":
        return list(HOST_EVIDENCE_REQUESTS)
    if claim_type == "therapeutic_interpretation":
        if values.get("safety_gate") or values.get("genomic_safety_score"):
            return list(THERAPEUTIC_EVIDENCE_REQUESTS)
        return list(THERAPEUTIC_EVIDENCE_REQUESTS)
    if claim_type == "material_score_component":
        return ["exact-candidate evidence addressing the reported material score component"]
    if claim_type == "unmapped_material_claim":
        return ["schema adapter mapping for the material field"]
    return ["claim-specific direct evidence"]


def missing_request_reason(claim_type: str) -> str:
    if claim_type in {"lifestyle_safety", "amr_virulence"}:
        return (
            "Raw marker status is pipeline-reported and remains a diagnostic claim. "
            "External literature/database searches are still required to look for contradictions, "
            "transduction/lifestyle risk, and exact-candidate safety evidence; absence of a paper is not proof."
        )
    if claim_type == "transduction_safety":
        return (
            "Transduction safety is a score-material external claim. Exact-phage natural-infection "
            "evidence may weaken or contradict it; engineered vectors, mutants, and in-vitro packaging "
            "systems must not be generalized to the named natural phage."
        )
    if claim_type in {"genome_quality", "annotation_completeness", "core_phage_biology"}:
        return (
            "Assembly/annotation status is pipeline-reported. Missing items are technical "
            "provenance or manual annotation review, not literature validation."
        )
    if claim_type == "host_evidence":
        return "Structured host metadata or direct host/strain-level evidence is missing."
    if claim_type == "therapeutic_interpretation":
        return "Therapeutic readiness requires direct host, killing, in vivo, safety, or production evidence."
    if claim_type == "material_score_component":
        return "A material DELFI component requires exact-candidate external evidence in its declared semantic domain."
    if claim_type == "unmapped_material_claim":
        return "A material field is not mapped by the active versioned DELFI adapter and blocks completion."
    return "Additional direct claim-specific evidence is needed."
