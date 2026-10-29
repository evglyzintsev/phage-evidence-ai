#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path


RESEARCH_GRADE_THRESHOLD = 0.75
CUSTOMER_GRADE_THRESHOLD = 0.90
CANONICAL_EVIDENCE_ACTION_TYPES = {
    "keyword_literature_search",
    "exact_identifier_or_title_lookup",
    "alias_accession_resolution",
    "fulltext_retrieval",
    "backward_citation_chain",
    "forward_citation_chain",
    "authoritative_database_lookup",
    "independent_sequence_screen",
    "independent_genomic_marker_screen",
    "experimental_assay_required",
    "structured_provenance_read",
    "manual_review_required",
}
CANONICAL_EVIDENCE_ACTION_EXECUTORS = {
    "keyword_literature_search": "literature_query_backend",
    "exact_identifier_or_title_lookup": "literature_query_backend",
    "alias_accession_resolution": "identifier_resolution_backend",
    "fulltext_retrieval": "fulltext_fetcher",
    "backward_citation_chain": "citation_chain_backend",
    "forward_citation_chain": "citation_chain_backend",
    "authoritative_database_lookup": "authoritative_genome_database_executor",
    "independent_sequence_screen": "ncbi_amrfinderplus_executor",
    "independent_genomic_marker_screen": "pharokka_phrogs_marker_executor",
    "experimental_assay_required": "experimental_validation_required",
    "structured_provenance_read": "local_provenance_reader",
    "manual_review_required": "manual_review_queue",
}
CANONICAL_ACTION_FINAL_STATES = {
    "successful_with_results",
    "successful_zero_result",
    "skipped",
    "skipped_semantic_duplicate",
    "cancelled_with_parent_slot",
    "superseded",
    "superseded_after_resolving_evidence",
    "technical_failure",
    "terminal_not_applicable",
}
LITERATURE_ACTION_TYPES = {
    "keyword_literature_search",
    "exact_identifier_or_title_lookup",
}
LITERATURE_BACKENDS = {"pubmed", "europe pmc", "europe_pmc", "epmc"}

VERIFIER_CLAIM_CAPABILITIES = {
    "amr_virulence": {
        "independent_amr_virulence_sequence_screen",
        "authoritative_reference_retrieval",
        "deterministic_evidence_adjudication",
    },
    "genomic_lysogeny_markers": {
        "independent_phage_annotation_marker_screen",
        "authoritative_reference_retrieval",
        "deterministic_evidence_adjudication",
    },
    "lifecycle_behaviour": {
        "literature_search", "abstract_passage_extraction",
        "fulltext_retrieval", "citation_expansion",
        "related_record_expansion", "deterministic_evidence_adjudication",
        "llm_evidence_adjudication", "llm_query_replanning",
    },
}

AUDIT_CONFIDENCE_SUMMARY_VERSION = (
    "2026-08-09.candidate-evidence-confidence-summary-v1"
)
VERIFIER_DIRECT_SCREEN_SOURCES = {
    "independent_sequence_screen": {
        "capability_id": "independent_amr_virulence_sequence_screen",
        "capability_version": "1.0",
        "tool_name": "AMRFinderPlus",
    },
    "independent_genomic_marker_screen": {
        "capability_id": "independent_phage_annotation_marker_screen",
        "capability_version": "1.0",
        "tool_name": "Pharokka",
    },
}


def normalize_query_text(query):
    text = str(query or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([,;:])\1+", r"\1", text)
    text = re.sub(r"([!?])\1+", r"\1", text)
    return re.sub(r"\.{2,}", ".", text)


def action_backend_contract_mismatch(query, action) -> bool:
    """Return whether a claimed executed action contradicts its real backend."""
    backend = str(
        query.get("source")
        or query.get("database")
        or query.get("backend")
        or ""
    ).strip().lower()
    if backend not in LITERATURE_BACKENDS or not query.get("executed", True):
        return False
    if query.get("action_type") not in LITERATURE_ACTION_TYPES:
        return True
    return bool(
        action.get("executed") is True
        and action.get("action_type") not in LITERATURE_ACTION_TYPES
    )
CANONICAL_LEAF_SOURCE_REGISTRY = {
    "amr_virulence": [
        "authoritative_genome_annotation_database",
        "independent_sequence_screen",
    ],
    "lysogeny_lifestyle": [
        "authoritative_genome_annotation_database",
        "independent_genomic_marker_screen",
        "exact_natural_lifecycle_literature",
    ],
    "transduction_safety": [
        "authoritative_genome_annotation_database",
        "exact_transduction_safety_literature",
    ],
}
CANONICAL_RUN_STATE_SCHEMA_VERSION = "2026-07-12.canonical-run-state-v1"
CANONICAL_RUN_STATE_FIELDS = (
    "run_input_manifest",
    "claim_execution_states",
    "query_budget_accounting",
    "evidence_improvement_ledger",
    "ranking_relation_evidence_ledger",
    "literature_database_proof_rows",
    "evidence_claim_links",
    "post_fulltext_candidate_trace",
    "llm_triage_trace",
    "llm_usage",
    "llm_event_ledger",
    "score_provenance",
    "score_reliability_by_candidate",
    "ranking_reliability",
    "overall_ranking_reliability",
    "evidence_improvement_run_summary",
    "product_validation_summary",
    "ranked_phages",
    "soft_tie_groups",
    "external_validation",
    "adaptive_evidence_allocation",
    "evidence_gain_by_round",
)
CANONICAL_METADATA_FIELDS = {
    "run_id",
    "canonical_state_hash",
    "canonical_state_schema_version",
    "finalized_at_utc",
    "canonical_state_path",
}
VALID_IMPROVEMENT_STATUSES = {
    "not_attempted",
    "attempted_improved",
    "attempted_no_gain",
    "skipped_low_expected_gain",
    "skipped_requires_structured_provenance",
    "skipped_non_ranking_critical",
    "skipped_soft_tie_exact_order_not_targeted",
    "skipped_cached_report_mode",
    "attempted_exhausted",
    "attempted_optional_separator_exhausted",
    "attempted_literature_90_exhausted",
    "already_research_grade",
    "already_customer_grade",
    "newly_reached_research_grade",
    "newly_reached_customer_grade",
    "manual_review_required",
}
ATTEMPTED_EXHAUSTED_STATUSES = {
    "attempted_exhausted",
    "attempted_optional_separator_exhausted",
    "attempted_literature_90_exhausted",
}
VALID_STOP_STATUSES = {
    "customer_grade_validated",
    "research_grade_provisional",
    "research_needed_missing_structured_provenance",
    "research_needed_no_direct_separator",
    "research_needed_no_direct_therapeutic_evidence",
    "research_needed_exhausted",
    "soft_tie_bounded_no_validated_separator",
    "manual_review_required",
    "disproven",
    "excluded_from_scope",
    "skipped_non_ranking_critical",
    "skipped_low_expected_gain",
}
HOST_THERAPY_CLAIM_TYPES = {"host_evidence", "therapeutic_interpretation", "ranking_claim"}
HOST_THERAPY_DOMAINS = {"host_range", "therapeutic_efficacy", "production_purity", "ranking_separator"}
GENOME_ONLY_DOMAINS = {"genome_quality", "annotation", "lysogeny_lifestyle", "amr_virulence"}
HOST_THERAPY_FORBIDDEN_TERMS = (
    "integrase",
    "lysogeny",
    "lysogenic",
    "recombinase",
    "transposase",
    "temperate",
    "amr marker",
    "virulence marker",
    "toxin marker",
    "genomic safety",
    "genome quality",
    "annotation completeness",
)
WEAK_IDENTITY_TIERS = {
    "close_relative", "family_background", "tool_component_only",
    "engineered_or_recombinant_derivative",
}
DIRECT_RELEVANCE = {"direct", "partial"}
SUPPORTING_VERDICTS = {"supports", "partially_supported", "weakly_supported"}
FULL_SUPPORT_VERDICT = "supports"
PARTIAL_OR_WEAK_SUPPORT_VERDICTS = {"partially_supported", "weakly_supported"}
ABSENCE_TERMS = ("amr", "virulence", "integrase", "lysogeny", "lysogenic", "temperate")
CONTEXT_OR_WEAK_REASON_CODES = {
    "supports_context_only",
    "supports_therapeutic_context_only",
    "supports_external_context_not_score_field",
    "external_host_context_only",
    "does_not_address_score_claim",
    "rejected_for_this_claim",
}
CLAIM_DOMAIN_ALLOWLIST = {
    "host_evidence": {"host_range"},
    "therapeutic_interpretation": {"therapeutic_efficacy", "production_purity", "host_range"},
    "ranking_claim": {"ranking_separator", "therapeutic_efficacy", "host_range", "production_purity"},
    "amr_virulence": {"amr_virulence"},
    "amr_virulence_absence": {"amr_virulence"},
    "temperate_lifestyle_risk": {"lysogeny_lifestyle"},
    "temperate_lifestyle_risk_absence": {"lysogeny_lifestyle"},
    "transduction_safety": {"transduction_safety"},
    "transduction_safety_absence": {"transduction_safety"},
    "genome_quality": {"genome_quality", "annotation"},
}


def claim_sample_hint(claim_id):
    """Extract the candidate prefix used by canonical claim identifiers."""
    text = str(claim_id or "")
    if " / " in text:
        return text.split(" / ", 1)[0]
    if " " in text:
        return text.split(" ", 1)[0]
    if "_" in text:
        return text.split("_", 1)[0]
    return text or None
SECTION_DOMAIN_ALLOWLIST = {
    "score_reliability": {"structured_marker_provenance", "score_provenance", "amr_virulence", "lysogeny_lifestyle", "genome_quality", "annotation"},
    "host_evidence": {"host_range"},
    "therapeutic_readiness": {"therapeutic_efficacy", "production_purity"},
    "pairwise_separator": {"ranking_separator", "therapeutic_efficacy", "production_purity", "host_range"},
}
NEAR_ZERO_RUNTIME_SECONDS = 0.10
SOURCE_QUALITY_TIERS = {
    "primary_exact_paper_with_pmid_or_doi",
    "primary_exact_database_accession",
    "structured_pipeline_provenance",
    "local_pdf_traceable",
    "secondary_review",
    "context_only",
    "tool_component_only",
    "family_background",
    "untraceable",
}
NON_DIRECT_SOURCE_QUALITY_TIERS = {"context_only", "tool_component_only", "family_background", "untraceable"}
TRACEABLE_DIRECT_SOURCE_QUALITY_TIERS = {
    "primary_exact_paper_with_pmid_or_doi",
    "primary_exact_database_accession",
    "structured_pipeline_provenance",
    "local_pdf_traceable",
}
SNIPPET_SOURCE_TYPES = {"title", "abstract", "full_text", "metadata", "local_pdf", "database_record"}
DIRECT_VALIDATION_SNIPPET_SOURCE_TYPES = {"abstract", "full_text", "local_pdf", "database_record"}
PROOF_STRENGTHS = {"strong", "moderate", "weak", "context_only", "manual_review_only"}


class AuditIntegrityError(AssertionError):
    pass


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AuditIntegrityError(f"{path.name}:{line_no}: invalid JSONL row: {exc}") from exc
    return rows


def add_error(errors, message):
    errors.append(message)


def genomic_safety_only_report(report):
    return (
        report.get("audit_scope")
        == "genomic_safety_schema_parent_only"
    )


def norm(value):
    return " ".join(str(value or "").lower().split())


def is_packaging_rna_or_nanoparticle_tool_text(value):
    text = norm(value)
    terms = (
        "prna",
        "packaging rna",
        "motor rna",
        "motor prna",
        "rna nanoparticle",
        "rna nanoparticles",
        "nanoparticle",
        "nanoparticles",
        "stat5b",
        "asthma",
        "silence",
        "silencing",
        "bottom-up assembly",
    )
    return any(term in text for term in terms)


def norm_token(value):
    return str(value or "").strip().lower()


def normalized_domain(value):
    return str(value or "").strip().lower()


def exact_identity(identity):
    # External scientific-consistency validation is about the named phage.
    # A resolved canonical reference accession identifies that entity even
    # when it does not prove the byte-identical DELFI input genome.  The
    # latter remains a separate diagnostic field and must not gate candidate
    # literature/database evidence.
    return identity in {
        "exact_candidate_accession",
        "exact_candidate_name_only",
        "exact_candidate",
        "canonical_reference_entity",
    }


def accession_bound_named_candidate_identity(link):
    """Whether a direct result is tied to the named phage by an accession.

    This deliberately admits a resolved canonical reference entity, but not a
    family member, engineered derivative, or an accession-free alias.  It
    therefore preserves the sample-specific safety check without silently
    reintroducing an exact-DELFI-input requirement.
    """
    identity = link.get("identity_tier")
    if identity == "exact_candidate_accession":
        return True
    return bool(
        identity == "canonical_reference_entity"
        and link.get("evidence_identity_scope") == "canonical_reference_entity"
        and link.get("canonical_reference_accession")
    )


def claim_domain_matches(claim_type, domain):
    allowed = CLAIM_DOMAIN_ALLOWLIST.get(claim_type)
    if not allowed:
        return True
    return normalized_domain(domain) in allowed


def record_dedupe_key(record):
    for field in ("pmid", "doi", "accession", "url", "source_hash"):
        value = record.get(field) or record.get(field.upper())
        if value:
            return field, norm(value)
    title = norm(record.get("title"))
    if title:
        return "normalized_title", title
    return "record_id", str(record.get("record_id"))


def unique_record_count(records, predicate):
    seen = set()
    for record in records:
        if not predicate(record):
            continue
        seen.add(record_dedupe_key(record))
    return len(seen)


def as_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def summary(report):
    return report.get("evidence_improvement_run_summary") or {}


def ledger(report):
    return report.get("evidence_improvement_ledger") or []


def relation_ledger(report):
    return report.get("ranking_relation_evidence_ledger") or []


def query_count_from_report(report):
    return int(summary(report).get("queries_attempted") or 0)


def markdown_tables(markdown_text):
    tables = []
    lines = markdown_text.splitlines()
    idx = 0
    while idx < len(lines):
        if not lines[idx].lstrip().startswith("|"):
            idx += 1
            continue
        block = []
        while idx < len(lines) and lines[idx].lstrip().startswith("|"):
            block.append(lines[idx])
            idx += 1
        if len(block) >= 2:
            headers = [cell.strip() for cell in block[0].strip().strip("|").split("|")]
            if all(set(cell.strip()) <= {"-", ":"} and "-" in cell for cell in block[1].strip().strip("|").split("|")):
                rows = []
                for row_line in block[2:]:
                    cells = [cell.strip() for cell in row_line.strip().strip("|").split("|")]
                    if len(cells) < len(headers):
                        cells.extend([""] * (len(headers) - len(cells)))
                    rows.append(dict(zip(headers, cells)))
                tables.append({"headers": headers, "rows": rows})
    return tables


def build_metric_source(report):
    run_summary = summary(report)
    return {
        "Mode": run_summary.get("mode"),
        "Run evidence mode": run_summary.get("run_evidence_mode"),
        "Fresh queries": run_summary.get("fresh_query_count"),
        "Reused queries": run_summary.get("reused_query_count"),
        "Fresh records": run_summary.get("fresh_record_count"),
        "Reused records": run_summary.get("reused_record_count"),
        "Fresh raw records found": run_summary.get("fresh_raw_records_found"),
        "Fresh records after dedup": run_summary.get("fresh_records_after_dedup"),
        "Fresh records after filter": run_summary.get("fresh_records_after_filter"),
        "Reused records loaded": run_summary.get("reused_records_loaded"),
        "Total records evaluated": run_summary.get("total_records_evaluated"),
        "Total context or rejected records": run_summary.get("total_context_or_rejected_records"),
        "Total direct records": run_summary.get("total_direct_records"),
        "Records after metadata identity filter": run_summary.get("records_after_metadata_identity_filter"),
        "Records after identity filter": run_summary.get("records_after_identity_filter"),
        "Records after domain filter": run_summary.get("records_after_domain_filter"),
        "Records after directness prefilter": run_summary.get("records_after_directness_prefilter"),
        "Records selected for PDF": run_summary.get("records_selected_for_pdf"),
        "PDFs downloaded": run_summary.get("pdfs_downloaded"),
        "Fulltexts downloaded": run_summary.get("fulltexts_downloaded"),
        "PDFs skipped no directness": run_summary.get("pdfs_skipped_no_directness"),
        "PDFs skipped context only": run_summary.get("pdfs_skipped_context_only"),
        "PDFs skipped wrong domain": run_summary.get("pdfs_skipped_wrong_domain"),
        "PDFs skipped identity not exact": run_summary.get("pdfs_skipped_identity_not_exact"),
        "PDFs skipped tool component": run_summary.get("pdfs_skipped_tool_component"),
        "Fresh records rejected metadata": run_summary.get("fresh_records_rejected_metadata"),
        "Fresh records context only": run_summary.get("fresh_records_context_only"),
        "Fresh records wrong domain": run_summary.get("fresh_records_wrong_domain"),
        "Fresh records direct candidates": run_summary.get("fresh_records_direct_candidates"),
        "Fresh records wrong identity": run_summary.get("fresh_records_wrong_identity"),
        "Fresh records tool component": run_summary.get("fresh_records_tool_component"),
        "Fresh records family background": run_summary.get("fresh_records_family_background"),
        "Fresh records duplicate": run_summary.get("fresh_records_duplicate"),
        "Fresh records low expected gain": run_summary.get("fresh_records_low_expected_gain"),
        "Fresh records selected for PDF": run_summary.get("fresh_records_selected_for_pdf"),
        "Fresh records finalists": run_summary.get("fresh_records_finalists"),
        "Fresh record fate counts": json.dumps(run_summary.get("fresh_record_fate_counts") or {}, sort_keys=True),
        "Reused records revalidated": run_summary.get("reused_records_revalidated"),
        "Fresh LLM judge calls": run_summary.get("fresh_llm_judge_calls"),
        "Reused LLM judgments": run_summary.get("reused_llm_judgments"),
        "LLM budget enabled": run_summary.get("llm_budget_enabled"),
        "LLM budget max calls": run_summary.get("llm_budget_max_calls"),
        "LLM max calls per claim/category": run_summary.get("llm_max_calls_per_claim_or_category", run_summary.get("llm_budget_max_calls")),
        "LLM budget scope": run_summary.get("llm_budget_scope"),
        "LLM live-call budget total": run_summary.get("llm_live_call_budget_total"),
        "LLM total live-call budget": run_summary.get("llm_total_live_call_budget", run_summary.get("llm_live_call_budget_total")),
        "LLM live-call budget unused": run_summary.get("llm_live_call_budget_unused"),
        "LLM live calls planned": run_summary.get("llm_live_calls_planned"),
        "LLM live calls attempted": run_summary.get("llm_live_calls_attempted"),
        "LLM live calls succeeded": run_summary.get("llm_live_calls_succeeded"),
        "LLM live calls failed": run_summary.get("llm_live_calls_failed"),
        "LLM timeout count": run_summary.get("llm_timeout_count"),
        "LLM judge cache hits": run_summary.get("llm_judge_cache_hits"),
        "LLM judge cache misses": run_summary.get("llm_judge_cache_misses"),
        "LLM judgments reused": run_summary.get("llm_judgments_reused"),
        "LLM judgments created": run_summary.get("llm_judgments_created"),
        "LLM judgments total used": run_summary.get("llm_judgments_total_used"),
        "LLM live calls skipped": run_summary.get("llm_calls_skipped"),
        "LLM planned live calls skipped": run_summary.get("llm_live_calls_skipped", run_summary.get("llm_calls_skipped")),
        "LLM no-live-call reason": run_summary.get("llm_no_live_call_reason"),
        "LLM skip reasons": ", ".join(run_summary.get("llm_skip_reasons") or []),
        "LLM skip reason counts": json.dumps(run_summary.get("llm_skip_reason_counts") or {}, sort_keys=True),
        "Evidence revalidation mode": run_summary.get("evidence_revalidation_mode"),
        "New evidence improvement attempted": run_summary.get("new_evidence_improvement_attempted"),
        "Fetch missing ranking-critical requested": run_summary.get("fetch_missing_ranking_critical_requested"),
        "Cached report-only requested": run_summary.get("cached_report_only_requested"),
        "Full-clean rebuild requested": run_summary.get("full_clean_rebuild_requested"),
        "Full-clean rebuild effective": run_summary.get("full_clean_rebuild_effective"),
        "Full-clean rebuild downgraded": run_summary.get("full_clean_rebuild_downgraded"),
        "Full-clean rebuild downgrade reason": run_summary.get("full_clean_rebuild_downgrade_reason"),
        "Full-clean scope": run_summary.get("full_clean_scope"),
        "Cache refresh requested": run_summary.get("cache_refresh_requested"),
        "Literature cache refresh requested": run_summary.get("literature_cache_refresh_requested"),
        "Judge cache refresh requested": run_summary.get("judge_cache_refresh_requested"),
        "Fresh fetch requested": run_summary.get("fresh_fetch_requested"),
        "Fresh fetch requested by CLI": run_summary.get("fresh_fetch_requested_by_cli"),
        "Ranking-critical fetch requested": run_summary.get("ranking_critical_fetch_requested"),
        "Optional separator fetch requested": run_summary.get("optional_separator_fetch_requested"),
        "Include optional separator evidence": run_summary.get("include_optional_separator_evidence"),
        "Full-clean fetch requested": run_summary.get("full_clean_fetch_requested"),
        "Fresh fetch effective": run_summary.get("fresh_fetch_effective"),
        "Requested precision profile": run_summary.get("requested_precision_profile", run_summary.get("precision_profile")),
        "Effective precision profile": run_summary.get("effective_precision_profile", run_summary.get("precision_profile")),
        "Literature attempt source": run_summary.get("literature_attempt_source"),
        "Iterative fetch enabled": run_summary.get("iterative_fetch_enabled", run_summary.get("enable_iterative_fetch")),
        "Iterative fetch disabled reason": run_summary.get("iterative_fetch_disabled_reason"),
        "Force literature fetch": run_summary.get("force_literature_fetch"),
        "Max fetch iterations per claim": run_summary.get("max_fetch_iterations_per_claim"),
        "Max queries per iteration": run_summary.get("max_queries_per_iteration"),
        "Query budget definition": run_summary.get("query_budget_definition"),
        "Query iterations": run_summary.get("query_iterations"),
        "Total logical queries": run_summary.get("total_logical_queries"),
        "Total backend calls": run_summary.get("total_backend_calls"),
        "Max records per iteration": run_summary.get("max_records_per_iteration"),
        "Max fulltexts per claim": run_summary.get("max_fulltexts_per_claim"),
        "Max live LLM per claim": run_summary.get("max_live_llm_per_claim"),
        "LLM triage enabled": run_summary.get("llm_triage_enabled"),
        "LLM triage candidates": run_summary.get("llm_triage_candidates"),
        "LLM triage calls planned": run_summary.get("llm_triage_calls_planned"),
        "LLM triage calls attempted": run_summary.get("llm_triage_calls_attempted"),
        "LLM triage live calls attempted": run_summary.get("llm_triage_live_calls_attempted"),
        "LLM final-judge live calls attempted": run_summary.get("llm_final_judge_live_calls_attempted"),
        "LLM total live calls attempted": run_summary.get("llm_total_live_calls_attempted"),
        "LLM triage to finalist route": run_summary.get("llm_triage_to_finalist"),
        "LLM triage to automated ambiguity adjudication": run_summary.get("llm_triage_to_manual_review"),
        "LLM triage to rejected": run_summary.get("llm_triage_to_rejected"),
        "LLM triage skip reason": run_summary.get("llm_triage_skip_reason"),
        "Attempt literature-90 for targetable claims": run_summary.get("attempt_literature_90_for_targetable_claims"),
        "Literature target confidence": run_summary.get("literature_target_confidence"),
        "Literature target attempted": run_summary.get("literature_target_attempted"),
        "Literature target skip reason": run_summary.get("literature_target_skip_reason"),
        "Optional host/therapy literature target requires": run_summary.get("optional_host_therapy_literature_target_requires"),
        "0.90 literature attempted claims": run_summary.get("literature_90_attempted_claims"),
        "0.90 literature achieved claims": run_summary.get("literature_90_achieved_claims"),
        "0.90 literature failed claims": run_summary.get("literature_90_failed_claims"),
        "0.90 literature skipped provenance-only claims": run_summary.get("literature_90_skipped_provenance_only_claims"),
        "0.90 literature skipped fast-mode claims": run_summary.get("literature_90_skipped_fast_mode_claims"),
        "RAG requested by CLI": run_summary.get("rag_requested_by_cli"),
        "RAG effective": run_summary.get("rag_enabled_effective"),
        "RAG used this run": run_summary.get("rag_used_this_run"),
        "RAG skip reason": run_summary.get("rag_skip_reason"),
        "Judge finalists-only requested": run_summary.get("judge_finalists_only_requested"),
        "Fresh fetch skipped reason": run_summary.get("fresh_fetch_skipped_reason"),
        "Ranking-critical gaps detected": run_summary.get("ranking_critical_gaps_detected"),
        "Ranking-critical gaps targeted": run_summary.get("ranking_critical_gaps_targeted"),
        "Ranking-critical gaps skipped": run_summary.get("ranking_critical_gaps_skipped"),
        "LLM judge requested": run_summary.get("llm_judge_requested"),
        "LLM judge enabled": run_summary.get("llm_judge_enabled"),
        "LLM rejudge ranking finalists requested": run_summary.get("llm_rejudge_ranking_finalists_requested"),
        "LLM rejudge ranking finalists effective": run_summary.get("llm_rejudge_ranking_finalists_effective"),
        "LLM rejudge skip reason": run_summary.get("llm_rejudge_skip_reason"),
        "LLM judge cache bypassed due to rejudge": run_summary.get("llm_judge_cache_bypassed_due_to_rejudge"),
        "LLM category budgets": json.dumps(run_summary.get("llm_category_budgets") or {}, sort_keys=True),
        "LLM category candidates selected": json.dumps(run_summary.get("llm_category_candidates_selected") or {}, sort_keys=True),
        "LLM category candidates judged": json.dumps(run_summary.get("llm_category_candidates_judged") or {}, sort_keys=True),
        "LLM live calls allowed": run_summary.get("llm_live_calls_allowed"),
        "LLM live calls used": run_summary.get("llm_live_calls_used"),
        "LLM judgment target type": run_summary.get("llm_judgment_target_type"),
        "LLM judged finalist count": run_summary.get("llm_judged_finalist_count"),
        "LLM judged non-finalist count": run_summary.get("llm_judged_non_finalist_count"),
        "LLM judged automated-ambiguity count": run_summary.get("llm_judged_manual_review_count"),
        "Unique finalist evidence count": run_summary.get("unique_finalist_evidence_count"),
        "Finalist evidence items with judgment": run_summary.get("finalist_evidence_items_with_judgment"),
        "Finalist evidence not judged reason": run_summary.get("finalist_evidence_not_judged_reason"),
        "Claim-evidence judgment links": run_summary.get("claim_evidence_judgment_link_count"),
        "Wall-clock runtime": run_summary.get("wall_clock_runtime_seconds", run_summary.get("total_runtime_seconds")),
        "Pipeline runtime": run_summary.get("pipeline_runtime_seconds"),
        "Report generation runtime": run_summary.get("report_generation_runtime_seconds"),
        "Verifier runtime": run_summary.get("verifier_runtime_seconds"),
        "Total runtime": run_summary.get("total_runtime_seconds"),
        "Evidence-improvement runtime": run_summary.get("evidence_improvement_runtime_seconds"),
        "Claims targeted": run_summary.get("claims_targeted"),
        "Claims skipped": run_summary.get("claims_skipped"),
        "Claims already above research target": run_summary.get("claims_already_above_research_target"),
        "Claims newly improved to research target": run_summary.get("claims_newly_improved_to_research_target"),
        "Claims newly improved to customer target": run_summary.get("claims_newly_improved_to_customer_target"),
        "Claims exhausted": run_summary.get("claims_exhausted"),
        "Queries attempted": run_summary.get("queries_attempted"),
        "Queries loaded/reused": run_summary.get("queries_loaded_or_reused"),
        "Records found": run_summary.get("records_found"),
        "Records loaded/reused": run_summary.get("records_loaded_reused"),
        "Records revalidated": run_summary.get("records_revalidated"),
        "Records renderable in main tables": run_summary.get("records_renderable_main"),
        "Records rejected or context-only": run_summary.get("records_rejected_or_context"),
        "Evidence-to-claim links total": run_summary.get("claim_links_total"),
        "Evidence-to-claim links renderable": run_summary.get("claim_links_renderable_main"),
        "Evidence-to-claim links rejected/context": run_summary.get("claim_links_rejected_or_context"),
        "Main proof rows rendered": run_summary.get("main_proof_rows_rendered"),
        "Appendix rows rendered": run_summary.get("appendix_rows_rendered"),
        "Missing evidence request rows rendered": run_summary.get("missing_evidence_request_rows_rendered"),
    }


def report_proof_rows(report):
    rows = []
    rows.extend(report.get("literature_database_proof_rows") or [])
    for item in ledger(report):
        rows.extend(item.get("proof_rows") or [])
    return rows


def report_claim_link_attached_proof_rows(report):
    """Return EvidenceRecords that have a declared canonical claim consumer."""
    links = report.get("evidence_claim_links") or []
    if not links:
        return []
    attached_keys = {
        (
            str(link.get("evidence_id") or link.get("canonical_evidence_id") or ""),
            str(link.get("target_leaf_claim_id") or ""),
        )
        for link in links
        if link.get("evidence_id") or link.get("canonical_evidence_id")
    }
    return [
        row for row in report_proof_rows(report)
        if (
            str(
                row.get("canonical_evidence_id")
                or row.get("evidence_id")
                or row.get("record_id")
                or ""
            ),
            str(row.get("leaf_claim_id") or row.get("claim_id") or ""),
        ) in attached_keys
    ]


def proof_candidate(row):
    for field in ("candidate_name", "candidate"):
        value = row.get(field)
        if value:
            return str(value)
    claim_id = str(row.get("claim_id") or "")
    if "_" in claim_id:
        return claim_id.split("_", 1)[0]
    if " " in claim_id:
        return claim_id.split(" ", 1)[0]
    return claim_id or None


def proof_record_key(row):
    for field in ("pmid", "doi", "pmcid", "source_url", "source_hash", "local_file_hash"):
        value = row.get(field)
        if value:
            return field, norm(value)
    title = norm(row.get("source_title") or row.get("source"))
    if title and title not in {"unknown", "missing evidence request"}:
        return "normalized_title", title
    return "row", hashlib.sha256(json.dumps({
        "source": row.get("source_title") or row.get("source"),
        "snippet": row.get("snippet_or_finding"),
    }, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def proof_direct_exact(row):
    identity_basis = row.get("identity_basis")
    identity_tier = row.get("identity_tier") or row.get("identity_precision")
    return identity_basis in {
        "exact_candidate_accession", "exact_candidate_genome_hash", "canonical_reference_accession", "exact_candidate_name_only",
    } or identity_tier in {
        "exact_candidate_accession",
        "canonical_reference_entity",
        "exact_candidate_name_only",
        "exact_candidate",
    }


def proof_rejected_or_wrong_domain(row):
    claim_type = row.get("claim_type")
    if not claim_type:
        claim_id = norm(row.get("claim_id"))
        if "host" in claim_id:
            claim_type = "host_evidence"
        elif "therapeutic" in claim_id:
            claim_type = "therapeutic_interpretation"
        elif "amr" in claim_id or "virulence" in claim_id:
            claim_type = "amr_virulence_absence" if "absence" in claim_id or "lacks" in norm(row.get("claim")) else "amr_virulence"
        elif "lysogen" in claim_id or "temperate" in claim_id:
            claim_type = "temperate_lifestyle_risk_absence" if "absence" in claim_id or "lacks" in norm(row.get("claim")) else "temperate_lifestyle_risk"
        elif "ranking" in claim_id or "separator" in claim_id:
            claim_type = "ranking_claim"
        else:
            claim_type = "genome_quality"
    return bool(
        row.get("evidence_rejection_reasons")
        or row.get("verdict") == "not_validated"
        or row.get("source_quality_tier") in {"untraceable", "tool_component_only"}
        or not claim_domain_matches(claim_type, row.get("evidence_domain"))
    )


def proof_context_only(row):
    return (
        row.get("verdict") == "context_only"
        or row.get("claim_relevance") in {"context_only", "does_not_address"}
        or row.get("source_quality_tier") in {"context_only", "family_background"}
    )


def proof_direct_support(row):
    return (
        proof_direct_exact(row)
        and not proof_rejected_or_wrong_domain(row)
        and not row.get("manual_review_triggered")
        and row.get("effect_direction") == "supports"
        and row.get("verdict") in {"supported", "partially_supported", "weakly_supported"}
        and row.get("claim_relevance") in {"direct", "partial"}
    )


def proof_direct_weakening(row):
    return proof_direct_exact(row) and row.get("verdict") == "weakened" and row.get("claim_relevance") in {"direct", "weakens"}


def proof_direct_contradicting(row):
    return proof_direct_exact(row) and row.get("verdict") == "contradicted" and row.get("claim_relevance") in {"direct", "contradicts"}


def useful_proof_row(row):
    return (
        row.get("source") != "missing evidence request"
        and row.get("source_title") != "missing evidence request"
        and any(row.get(field) for field in ("pmid", "doi", "pmcid", "source_title", "source"))
    )


def proof_unique_count(rows, predicate):
    return len({proof_record_key(row) for row in rows if useful_proof_row(row) and predicate(row)})


def proof_claim_count(rows, predicate):
    return len({row.get("claim_id") for row in rows if row.get("claim_id") and predicate(row)})


def proof_counts(rows):
    return {
        "direct_exact_candidate_supporting_sources": proof_unique_count(rows, proof_direct_support),
        "direct_exact_candidate_weakening_sources": proof_unique_count(rows, proof_direct_weakening),
        "direct_exact_candidate_contradicting_sources": proof_unique_count(rows, proof_direct_contradicting),
        "direct_exact_candidate_manual_review_sources": proof_unique_count(rows, lambda row: proof_direct_exact(row) and bool(row.get("manual_review_triggered"))),
        "context_only_sources": proof_unique_count(rows, proof_context_only),
        "rejected_wrong_domain_sources": proof_unique_count(rows, proof_rejected_or_wrong_domain),
        "supported_direct_claims": proof_claim_count(rows, lambda row: proof_direct_support(row) and row.get("verdict") == "supported" and row.get("proof_strength") == "strong"),
        "partially_supported_claims": proof_claim_count(rows, lambda row: proof_direct_support(row) and row.get("verdict") in {"partially_supported", "weakly_supported"}),
        "weakened_claims": proof_claim_count(rows, proof_direct_weakening),
        "contradicted_claims": proof_claim_count(rows, proof_direct_contradicting),
        "manual_review_claims": proof_claim_count(rows, lambda row: bool(row.get("manual_review_triggered"))),
        "context_only_claims": proof_claim_count(rows, proof_context_only),
        "not_validated_claims": proof_claim_count(rows, lambda row: row.get("verdict") == "not_validated" or proof_rejected_or_wrong_domain(row)),
    }


def proof_coverage_domain(row):
    text = norm(" ".join(str(row.get(field) or "") for field in ("claim_id", "claim", "claim_type", "evidence_domain")))
    if "exact order" in text:
        return "exact order"
    if " / " in str(row.get("claim_id") or "") or " vs " in text or "ranking" in text or "separator" in text:
        return "pairwise separator"
    if "host" in text:
        return "host evidence"
    if "therapeutic" in text or "readiness" in text or "efficacy" in text or "production" in text or "purity" in text:
        return "therapeutic readiness"
    if "amr" in text or "virulence" in text or "toxin" in text:
        return "AMR/virulence"
    if "lysogen" in text or "temperate" in text or "integrase" in text or "prophage" in text:
        return "lysogeny/lifestyle"
    return "score reliability"


def md_value(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return "NA"
    text = str(value).strip()
    return text if text else "NA"


def without_canonical_metadata(value):
    if isinstance(value, dict):
        return {
            key: without_canonical_metadata(item)
            for key, item in value.items()
            if key not in CANONICAL_METADATA_FIELDS
        }
    if isinstance(value, list):
        return [without_canonical_metadata(item) for item in value]
    return value


def verify_required_artifacts(artifacts_dir, errors):
    required = {
        "audit_manifest.json": "json",
        "search_log.jsonl": "jsonl",
        "raw_records.jsonl": "jsonl",
        "evidence_links.jsonl": "jsonl",
        "revalidated_evidence_links.jsonl": "jsonl",
        "rejected_evidence_links.jsonl": "jsonl",
        "confidence_trace.json": "json",
        "confidence_component_trace.json": "json",
        "claim_execution_states.json": "json",
        "query_budget_accounting.json": "json",
        "operation_execution_ledger.json": "json",
        "ranking_claim_graph.json": "json",
        "pairwise_relation_audit.json": "json",
        "score_provenance_audit.json": "json",
        "ranking_evidence_plan.json": "json",
        "claim_reachability.json": "json",
        "ranking_iteration_log.jsonl": "jsonl",
        "evidence_need_plan.json": "json",
        "runtime_profile.json": "json",
        "ranking_quality_metrics.json": "json",
        "text_extraction_cache.json": "json",
        "document_hash_index.json": "json",
        "confidence_calibration.json": "json",
        "identity_resolution.json": "json",
        "candidate_identity_contract.json": "json",
        "soft_tie_confidence_trace.json": "json",
        "pairwise_schedule.json": "json",
        "llm_judge_accounting.json": "json",
        "llm_judge_plan.json": "json",
        "iterative_fetch_trace.json": "json",
        "post_fulltext_candidate_trace.json": "json",
        "candidate_evidence_flow.json": "json",
        "llm_triage_trace.json": "json",
        "planner_decision_trace.json": "json",
        "literature_target_trace.json": "json",
        "manual_review_decision_trace.json": "json",
        "claim_measurement_contract.json": "json",
        "confidence_delta_trace.json": "json",
        "agent_self_assessment_trace.json": "json",
    }
    for filename in required:
        if not (artifacts_dir / filename).exists():
            add_error(errors, f"missing required artifact: {filename}")


def verify_manifest(
    manifest,
    report,
    report_json_path,
    markdown_path,
    artifacts_dir,
    errors,
):
    expected_json = manifest.get("report_json_hash")
    expected_md = manifest.get("markdown_hash")
    if expected_json and expected_json != sha256_file(report_json_path):
        add_error(errors, "audit_manifest.json report_json_hash does not match --report-json")
    accepted_markdown_hashes = {
        value
        for value in (
            expected_md,
            manifest.get("concise_markdown_hash"),
            manifest.get("full_markdown_hash"),
        )
        if value
    }
    if accepted_markdown_hashes and sha256_file(markdown_path) not in accepted_markdown_hashes:
        add_error(errors, "audit_manifest.json markdown_hash does not match --markdown")
    for field in ("git_commit_sha", "command_executed", "start_timestamp", "end_timestamp", "mode", "cache_mode"):
        if not manifest.get(field):
            add_error(errors, f"audit_manifest.json missing {field}")
    if manifest.get("timing_owner") == "pipeline_wall_clock":
        pipeline_paths = (
            artifacts_dir.parent / "evidence_pipeline_run.json",
            artifacts_dir.parent.parent / "logs" / "evidence_pipeline_run.json",
        )
        timing_paths = (
            artifacts_dir.parent / "pipeline_timing_report.json",
            artifacts_dir.parent.parent / "logs" / "pipeline_timing_report.json",
        )
        pipeline_run = next(
            (read_json(path) for path in pipeline_paths if path.exists()),
            {},
        )
        timing_report = next(
            (read_json(path) for path in timing_paths if path.exists()),
            {},
        )
        runtime_seconds = float(
            pipeline_run.get("pipeline_runtime_seconds")
            or pipeline_run.get("wall_clock_runtime_seconds")
            or pipeline_run.get("elapsed_seconds")
            or timing_report.get("pipeline_elapsed_seconds")
            or 0.0
        )
        if manifest.get("start_timestamp") != pipeline_run.get("started_at_utc"):
            add_error(errors, "audit manifest start does not match pipeline start")
        if abs(float(manifest.get("pipeline_runtime_seconds") or 0.0) - runtime_seconds) > 0.01:
            add_error(errors, "audit manifest pipeline runtime disagrees with terminal summary")
        if abs(float(timing_report.get("pipeline_elapsed_seconds") or 0.0) - runtime_seconds) > 0.01:
            add_error(errors, "pipeline timing report disagrees with terminal runtime")
        try:
            started_dt = datetime.fromisoformat(
                str(manifest.get("start_timestamp")).replace("Z", "+00:00")
            )
            ended_dt = datetime.fromisoformat(
                str(manifest.get("end_timestamp")).replace("Z", "+00:00")
            )
            duration = max(0.0, (ended_dt - started_dt).total_seconds())
            if abs(duration - float(manifest.get("duration_seconds") or 0.0)) > 0.01:
                add_error(errors, "audit manifest duration is not derived from its timestamps")
            if abs(duration - runtime_seconds) > max(1.0, runtime_seconds * 0.01):
                add_error(errors, "audit manifest duration contradicts pipeline runtime")
        except (TypeError, ValueError):
            add_error(errors, "audit manifest pipeline timing timestamps are invalid")
    if not isinstance(manifest.get("input_files"), list) or not manifest.get("input_files"):
        add_error(errors, "audit_manifest.json missing input_files with SHA256 hashes")
    if not manifest.get("score_json_hash"):
        add_error(errors, "audit_manifest.json missing score_json_hash")
    input_files = manifest.get("input_files") or []
    required_input_fields = {
        "candidate_id", "source_identity", "sha256",
        "schema_adapter", "schema_adapter_version",
    }
    for row in input_files:
        missing = sorted(
            field
            for field in required_input_fields
            if not row.get(field)
        )
        if missing:
            add_error(
                errors,
                "audit input manifest row missing "
                + ", ".join(missing),
            )
    aggregate_payload = {
        "schema_version": (
            "2026-07-30.multi-input-score-manifest-v1"
        ),
        "ordered_inputs": [
            {
                key: row.get(key)
                for key in (
                    "candidate_id", "source_identity", "sha256",
                    "schema_adapter", "schema_adapter_version",
                )
            }
            for row in input_files
        ],
    }
    recomputed_aggregate = (
        hashlib.sha256(
            json.dumps(
                aggregate_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        if input_files
        else None
    )
    if (
        manifest.get("score_json_hash")
        and manifest.get("score_json_hash")
        != recomputed_aggregate
    ):
        add_error(
            errors,
            "audit input manifest aggregate score hash is invalid",
        )
    report_input_manifest = report.get("run_input_manifest") or {}
    if report_input_manifest and (
        report_input_manifest.get("input_files") != input_files
        or report_input_manifest.get("score_json_hash")
        != manifest.get("score_json_hash")
    ):
        add_error(
            errors,
            "report and audit artifact use different run input "
            "manifests",
        )
    context_paths = (
        artifacts_dir.parent / "pipeline_execution_context.json",
        artifacts_dir.parent.parent / "logs"
        / "pipeline_execution_context.json",
    )
    context = next(
        (
            read_json(path)
            for path in context_paths
            if path.exists()
        ),
        {},
    )
    registry = {
        str(row.get("candidate_id") or ""): row
        for row in (
            (context.get("scientific_run_context") or {}).get(
                "candidate_registry"
            )
            or []
        )
    }
    for row in input_files:
        registry_row = registry.get(str(row.get("candidate_id") or ""))
        if not registry_row:
            continue
        source_path = Path(
            str(registry_row.get("score_input_path") or "")
        )
        if source_path.exists() and (
            sha256_file(source_path) != row.get("sha256")
        ):
            add_error(
                errors,
                f"{row.get('candidate_id')}: score input SHA256 "
                "does not match discovered DELFI score file",
            )


def verify_metrics(report, search_rows, raw_records, evidence_links, errors):
    run_summary = summary(report)
    if report.get("canonical_state_hash") and "backend_requests_executed" in run_summary:
        reported_queries = int(run_summary.get("backend_requests_executed") or 0)
        metric_name = "backend_requests_executed"
    else:
        reported_queries = query_count_from_report(report)
        metric_name = "queries_attempted"
    if reported_queries != len(search_rows):
        add_error(errors, f"{metric_name} mismatch: report={reported_queries} search_log_rows={len(search_rows)}")

    records_found = sum(int(row.get("returned_record_count") or row.get("records_found") or 0) for row in search_rows)
    canonical_links = any(
        row.get("evidence_link_id")
        and row.get("evidence_link_verdict")
        for row in evidence_links
    )
    attached_record_ids = {
        str(row.get("evidence_id") or row.get("record_id"))
        for row in evidence_links
        if (
            (row.get("evidence_id") or row.get("record_id"))
            and (
                verifier_consumed_resolving_link(row)
                if canonical_links
                else (
                    row.get("claim_relevance") in DIRECT_RELEVANCE
                    and row.get("verdict") != "not_relevant"
                )
            )
        )
    }
    records_accepted = len(attached_record_ids)
    reported_found = int(run_summary.get("records_found") or 0)
    reported_accepted = int(run_summary.get("records_accepted") or 0)
    reported_attached = int(run_summary.get("records_attached_to_claims") or 0)
    if reported_found != records_found:
        add_error(errors, f"records_found mismatch: report={reported_found} search_log_sum={records_found}")
    if reported_accepted != records_accepted:
        add_error(errors, f"records_accepted mismatch: report={reported_accepted} usable_attached_records={records_accepted}")
    if reported_attached != len(attached_record_ids):
        add_error(errors, f"records_attached_to_claims mismatch: report={reported_attached} linked_unique_records={len(attached_record_ids)}")

    if as_float(run_summary.get("evidence_improvement_runtime_seconds")) == 0.0:
        non_cache = [row for row in search_rows if row.get("cache_hit") is False]
        if non_cache:
            add_error(errors, "evidence_improvement_runtime_seconds is 0 while search_log contains non-cache queries")
    total_runtime = as_float(run_summary.get("total_runtime_seconds"))
    cache_hits = int(run_summary.get("cache_hits") or 0)
    executed_ledger_queries = [
        query
        for ledger_row in report.get("evidence_improvement_ledger") or []
        for query in ledger_row.get("queries_attempted") or []
        if query.get("executed", True)
    ]
    saved_fixture_actions_only = bool(executed_ledger_queries) and all(
        any(
            "saved ncbi" in str(action.get("authoritative_source") or "").lower()
            for action in row.get("action_result_trace") or []
            if isinstance(action, dict)
        )
        for row in executed_ledger_queries
    )
    if (
        total_runtime <= NEAR_ZERO_RUNTIME_SECONDS
        and query_count_from_report(report) > 0
        and cache_hits == 0
        and not saved_fixture_actions_only
        and not report.get("offline_screening_only")
    ):
        add_error(errors, "near-zero total_runtime_seconds with nonzero queries_attempted and zero cache_hits is not plausible current-run accounting")


def verify_short_descriptions(report, outputs_dir, errors):
    strict_valid_report = report.get("report_validated_by_strict_verifier") is True
    publication_blocked = report.get("client_publishable") is False
    if strict_valid_report and not publication_blocked and report.get("publication_state") != "customer_ready":
        add_error(errors, "strict-valid report is not marked customer_ready")
    if strict_valid_report and publication_blocked and report.get("publication_state") != "structurally_valid_draft":
        add_error(errors, "structurally valid report with nonterminal score leaves is not marked structurally_valid_draft")
    if not strict_valid_report and report.get("publication_state") not in {None, "pending_verification", "invalid_draft"}:
        add_error(errors, "invalid report is not isolated as invalid_draft")
    by_candidate = {}
    for row in report.get("literature_evidence_coverage_matrix") or []:
        candidate = row.get("candidate")
        if not candidate:
            continue
        by_candidate[candidate] = by_candidate.get(candidate, 0) + int(row.get("direct_exact_candidate_supporting_sources") or 0)
    for candidate, expected_direct in by_candidate.items():
        descriptor = (report.get("final_short_descriptions") or {}).get(candidate) or {}
        if strict_valid_report and not publication_blocked:
            if descriptor.get("publication_state") != "customer_ready":
                add_error(errors, f"{candidate}: strict-valid report still references a non-customer-ready description")
            if descriptor.get("source_report_valid") is not True:
                add_error(errors, f"{candidate}: customer-ready description does not identify a strict-valid source report")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(candidate)).strip("_") or "candidate"
        descriptor_value = str(descriptor.get("path") or "")
        run_root = (
            outputs_dir.parent
            if outputs_dir.name in {
                "reports", "candidates", "evidence", "traces",
                "verification", "logs",
            }
            else (
                outputs_dir.parent.parent
                if (
                    outputs_dir.name == "execution_workspace"
                    and outputs_dir.parent.name == "evidence"
                )
                else outputs_dir
            )
        )
        candidates = []
        if descriptor_value.startswith("artifact://run/"):
            relative = Path(
                descriptor_value.removeprefix("artifact://run/")
            )
            candidates.append(run_root / relative)
            if (
                outputs_dir.name == "execution_workspace"
                and outputs_dir.parent.name == "evidence"
            ):
                candidates.append(outputs_dir / relative)
            if relative.parts[:1] == ("temporary",):
                candidates.append(
                    run_root
                    / "evidence"
                    / "execution_workspace"
                    / Path(*relative.parts[1:])
                )
        elif descriptor_value:
            candidates.append(Path(descriptor_value))
        candidates.extend([
            outputs_dir / f"{safe}_short_description.txt",
            run_root / "candidates" / safe / "short_description.txt",
        ])
        if descriptor.get("publication_state") == "invalid_draft":
            draft_path = next(
                (
                    candidate_path
                    for candidate_path in candidates
                    if candidate_path.exists()
                ),
                candidates[0],
            )
            if not draft_path.exists():
                add_error(errors, f"{candidate}: invalid short-description draft is missing")
                continue
            draft_text = draft_path.read_text(encoding="utf-8")
            if not draft_text.startswith("Invalid draft: source report failed strict verification"):
                add_error(errors, f"{candidate}: invalid short-description draft lacks strict-verification warning")
            if descriptor.get("source_report_valid") is not False:
                add_error(errors, f"{candidate}: invalid short-description draft is marked valid")
            continue
        path = next((candidate_path for candidate_path in candidates if candidate_path.exists()), candidates[-1])
        if not path.exists():
            if strict_valid_report and not publication_blocked:
                add_error(errors, f"{candidate}: strict-valid report is missing its published short description")
            continue
        text = path.read_text(encoding="utf-8")
        match = re.search(r"Evidence signature:\s*(\d+)\s+strict direct exact support source", text)
        if not match:
            add_error(errors, f"{candidate}: short description missing final coverage-matrix evidence signature")
            continue
        reported_direct = int(match.group(1))
        if reported_direct != expected_direct:
            add_error(errors, f"{candidate}: short description direct support count {reported_direct} contradicts coverage matrix {expected_direct}")
        strongest_match = re.search(r"Strongest supported (?:literature )?domain:\s*([^.;]+)", text)
        strongest_domain = strongest_match.group(1).strip().lower() if strongest_match else ""
        if expected_direct == 0 and strongest_domain and strongest_domain != "none":
            add_error(errors, f"{candidate}: short description names strongest supported domain despite zero matrix direct support")
        lower = norm(text)
        if "structured provenance blocker:" not in lower:
            add_error(errors, f"{candidate}: short description missing structured_provenance_blocker")
        if "literature separator blocker:" not in lower:
            add_error(errors, f"{candidate}: short description missing literature_separator_blocker")
        if "weakest literature domain: amr/virulence" in lower or "weakest or missing domain: amr/virulence" in lower:
            add_error(errors, f"{candidate}: short description mislabels structured AMR provenance as a literature-domain blocker")


def verify_candidate_evidence_flow(candidate_flow, report, markdown_text, errors):
    """Require a reconciled acquisition-to-verdict chain for every candidate."""
    if not isinstance(candidate_flow, list):
        add_error(errors, "candidate_evidence_flow.json must be a list")
        return
    report_rows = report.get("candidate_evidence_flow") or []
    if candidate_flow != report_rows:
        add_error(errors, "candidate_evidence_flow.json disagrees with the report")
    expected_candidates = {
        str(phage.get("phage_id"))
        for phage in report.get("ranked_phages") or []
        if phage.get("phage_id")
    }
    actual_candidates = {str(row.get("candidate_id")) for row in candidate_flow if row.get("candidate_id")}
    if actual_candidates != expected_candidates:
        add_error(errors, "candidate evidence flow does not cover exactly the ranked candidates")
    if (
        expected_candidates
        and not genomic_safety_only_report(report)
        and "## Candidate Evidence Flow" not in markdown_text
    ):
        add_error(errors, "candidate evidence-flow Markdown section is missing")
    required = (
        "records_returned", "identity_survivors", "fulltext_attempts", "fulltexts_obtained",
        "claim_addressing_passages", "deterministic_judgments", "llm_judgments",
        "llm_judgments_consumed", "consumed_evidence_links",
        "external_validation_confidence_before", "external_validation_confidence_after",
        "confidence_change", "logical_queries_executed", "fetched_record_count",
        "pre_fulltext_rejections_with_reason", "fulltext_eligible_without_attempt",
        "unreconciled_pre_fulltext_records", "fulltext_escalation_reconciled",
    )
    routes_by_candidate = {
        str(phage.get("phage_id")): phage.get("external_evidence_route") or {}
        for phage in report.get("ranked_phages") or []
        if phage.get("phage_id")
    }
    for row in candidate_flow:
        candidate = str(row.get("candidate_id") or "unknown_candidate")
        missing = [field for field in required if field not in row]
        if missing:
            add_error(errors, f"{candidate}: candidate evidence flow missing {', '.join(missing)}")
            continue
        if int(row.get("fulltexts_obtained") or 0) > int(row.get("fulltext_attempts") or 0):
            add_error(errors, f"{candidate}: full texts obtained exceeds recorded full-text attempts")
        if int(row.get("fulltext_eligible_without_attempt") or 0) > 0:
            add_error(errors, f"{candidate}: full-text-eligible records were not attempted")
        if (
            int(row.get("logical_queries_executed") or 0) >= 51
            and int(row.get("fulltext_attempts") or 0) == 0
            and row.get("fulltext_escalation_reconciled") is not True
        ):
            add_error(errors, f"{candidate}: 51+ queries with zero full-text attempts lacks reconciled pre-fulltext rejections")
        route = routes_by_candidate.get(candidate) or {}
        link_ids = {
            link.get("evidence_link_id")
            for leaf in (route.get("leaf_routes") or {}).values()
            for link in leaf.get("evidence_claim_links") or []
            if link.get("evidence_link_id") and link.get("consumed") is True
        }
        if int(row.get("consumed_evidence_links") or 0) != len(link_ids):
            add_error(errors, f"{candidate}: consumed evidence-link count does not reconcile to canonical leaf links")


def verify_consumed_evidence_judgments(report, errors):
    """Enforce the passage -> judgment -> consumed-link chain.

    A query result, a routing label, and an EvidenceClaimLink are three
    different things.  Only a complete deterministic/LLM judgment can make a
    link resolving or contribute to external-validation confidence.
    """
    resolving = {"supports", "weakens", "contradicts"}
    methods = {"deterministic", "llm"}
    allowed = resolving | {"does_not_address", "wrong_identity", "wrong_domain", "context_only", "manual_review", "insufficient_directness"}
    for phage in report.get("ranked_phages") or []:
        candidate = str(phage.get("phage_id") or "unknown_candidate")
        route = phage.get("external_evidence_route") or {}
        links = [
            link
            for leaf in (route.get("leaf_routes") or {}).values()
            for link in leaf.get("evidence_claim_links") or []
        ]
        valid_consumed_ids = set()
        deterministic_events = set()
        llm_events = set()
        for link in links:
            link_id = link.get("evidence_link_id") or "unknown-link"
            verdict = link.get("evidence_link_verdict")
            if verdict not in allowed:
                add_error(errors, f"{candidate}/{link_id}: evidence link uses an invalid evidence verdict")
            consumed = link.get("consumed") is True
            if verdict == "does_not_address" and consumed:
                add_error(errors, f"{candidate}/{link_id}: does_not_address evidence is illegally consumed")
            if link.get("evidence_effect_applied") is True and not consumed:
                add_error(errors, f"{candidate}/{link_id}: evidence effect is applied without a consumed judgment")
            if not consumed:
                continue
            final_route = str(link.get("final_route") or "").strip().lower()
            if final_route in {
                "reject", "rejected", "rejected_after_fulltext", "context",
                "context_only", "manual_review", "manual_review_required",
            }:
                add_error(
                    errors,
                    f"{candidate}/{link_id}: consumed link originates from "
                    f"final_route={final_route}",
                )
            if (
                link.get("exact_rejection_reason")
                or link.get("final_rejection_reason")
            ):
                add_error(
                    errors,
                    f"{candidate}/{link_id}: consumed link retains a final "
                    "scientific rejection reason",
                )
            if not verifier_consumed_resolving_link(link):
                add_error(
                    errors,
                    f"{candidate}/{link_id}: consumed link fails the final "
                    "scientific acceptance contract",
                )
            required = (
                "evidence_link_id", "canonical_evidence_id", "candidate_id", "claim_id",
                "passage_ids", "verdict_confidence", "judgment_method",
                "judgment_event_id", "judgment_contract_version", "reason",
            )
            missing = [field for field in required if link.get(field) in (None, "", [])]
            if missing:
                add_error(errors, f"{candidate}/{link_id}: consumed EvidenceClaimLink missing {', '.join(missing)}")
            if verdict not in resolving:
                add_error(errors, f"{candidate}/{link_id}: consumed link does not have a resolving verdict")
            if link.get("judgment_method") not in methods:
                add_error(errors, f"{candidate}/{link_id}: consumed link lacks deterministic or LLM judgment method")
            durable_consumer = link.get("durable_consumer") or {}
            if (
                durable_consumer.get("consumer_type") != "material_leaf"
                or durable_consumer.get("consumer_id")
                != link.get("target_leaf_claim_id")
            ):
                add_error(
                    errors,
                    f"{candidate}/{link_id}: consumed judgment lacks its durable material-leaf consumer",
                )
            if link.get("scientific_work_completed") is not True:
                add_error(
                    errors,
                    f"{candidate}/{link_id}: consumed judgment is not recorded as completed scientific work",
                )
            if float(link.get("verdict_confidence") or 0.0) <= 0.0:
                add_error(errors, f"{candidate}/{link_id}: consumed link has no evidence-backed verdict confidence")
            valid_consumed_ids.add(str(link_id))
            if link.get("judgment_method") == "deterministic":
                deterministic_events.add(str(link.get("judgment_event_id")))
            if link.get("judgment_method") == "llm":
                llm_events.add(str(link.get("judgment_event_id")))
        flow = next(
            (row for row in report.get("candidate_evidence_flow") or [] if str(row.get("candidate_id")) == candidate),
            {},
        )
        if flow:
            if int(flow.get("consumed_evidence_links") or 0) != len(valid_consumed_ids):
                add_error(errors, f"{candidate}: candidate flow consumed-link count is not derived from valid judgment events")
            if int(flow.get("deterministic_judgments") or 0) != len(deterministic_events):
                add_error(errors, f"{candidate}: deterministic-judgment count is not derived from consumed links")
            if int(flow.get("llm_judgments_consumed") or 0) != len(llm_events):
                add_error(errors, f"{candidate}: LLM-judgment count is not derived from consumed links")


VERIFIER_MATERIAL_LEAF_STATES = (
    "resolved_support",
    "resolved_weakening",
    "resolved_contradiction",
    "terminal_evidence_insufficient",
    "pending_automated_action",
    "technical_blocker",
    "unsupported_claim_capability",
    "not_applicable",
)

AUTOMATED_RECORD_FATES = {
    "accepted_resolving_evidence",
    "accepted_context_only",
    "rejected_wrong_identity",
    "rejected_wrong_domain",
    "rejected_insufficient_claim_relevance",
    "rejected_unreliable_or_low_quality",
    "terminal_unavailable_fulltext",
    "terminal_automated_adjudication_failure",
}


def verifier_consumed_resolving_link(link):
    final_route = str(link.get("final_route") or "").strip().lower()
    rejection_reason = (
        link.get("exact_rejection_reason")
        or link.get("final_rejection_reason")
    )
    applicability_status = str(
        link.get("applicability_judgment_status") or ""
    ).strip().lower()
    return bool(
        link.get("consumed") is True
        and link.get("evidence_effect_applied") is True
        and link.get("evidence_link_verdict") in {"supports", "weakens", "contradicts"}
        and link.get("judgment_method") in {"deterministic", "llm"}
        and link.get("judgment_event_id")
        and link.get("passage_ids")
        and final_route not in {
            "reject", "rejected", "rejected_after_fulltext", "context",
            "context_only", "manual_review", "manual_review_required",
        }
        and not rejection_reason
        and link.get("strict_evidence_validated") is not False
        and link.get("proof_quality_sufficient") is not False
        and applicability_status not in {
            "pending", "does_not_apply", "incompatible", "rejected",
            "wrong_scope",
        }
        and link.get("manual_review_required") is not True
        and link.get("manual_review_triggered") is not True
        and link.get("judgment_pending") is not True
        and link.get("ambiguous_material_applicability") is not True
        and not (
            link.get("claim_scope") == "technical_input_derived_score"
            and link.get("technical_comparison_applicable") is not True
        )
    )


def verify_canonical_evidence_link_reconciliation(
    report, evidence_links, errors
):
    """Require one exact, leaf-owned consumed-link collection."""
    report_links = list(report.get("evidence_claim_links") or [])

    def normalized(rows):
        return sorted(
            (without_canonical_metadata(row) for row in rows),
            key=lambda row: str(row.get("evidence_link_id") or ""),
        )

    if normalized(evidence_links) != normalized(report_links):
        add_error(
            errors,
            "evidence_links.jsonl is not identical to report "
            "evidence_claim_links",
        )

    report_by_id = {}
    for link in report_links:
        link_id = link.get("evidence_link_id")
        if not link_id:
            add_error(errors, "canonical EvidenceClaimLink missing evidence_link_id")
            continue
        if link_id in report_by_id:
            add_error(errors, f"duplicate canonical EvidenceClaimLink {link_id}")
        report_by_id[link_id] = link
        if not verifier_consumed_resolving_link(link):
            add_error(
                errors,
                f"{link_id}: canonical collection contains a non-consumable "
                "or scientifically rejected link",
            )
        consumer = link.get("durable_consumer") or {}
        if consumer.get("consumer_id") != link.get("target_leaf_claim_id"):
            add_error(
                errors,
                f"{link_id}: durable consumer does not equal target claim",
            )

    route_by_id = {}
    for phage in report.get("ranked_phages") or []:
        route = phage.get("external_evidence_route") or {}
        leaf_routes = route.get("leaf_routes") or {}
        for leaf_id, leaf_route in leaf_routes.items():
            for link in leaf_route.get("evidence_claim_links") or []:
                if not verifier_consumed_resolving_link(link):
                    continue
                link_id = link.get("evidence_link_id")
                if link.get("target_leaf_claim_id") != leaf_id:
                    add_error(
                        errors,
                        f"{link_id}: leaf-route owner and target claim differ",
                    )
                if link_id in route_by_id and (
                    without_canonical_metadata(route_by_id[link_id])
                    != without_canonical_metadata(link)
                ):
                    add_error(
                        errors,
                        f"{link_id}: conflicting leaf-route link projections",
                    )
                route_by_id[link_id] = link
        expected_candidate_ids = {
            link_id
            for link_id, link in route_by_id.items()
            if link.get("candidate_id") == phage.get("phage_id")
        }
        route_ids = set(route.get("evidence_link_ids") or [])
        if route_ids != expected_candidate_ids:
            add_error(
                errors,
                f"{phage.get('phage_id')}: route evidence-link IDs do not "
                "exactly reconcile to canonical consumed links",
            )

    if set(route_by_id) != set(report_by_id):
        add_error(
            errors,
            "report canonical link IDs do not exactly reconcile to leaf routes",
        )
    for link_id in sorted(set(route_by_id) & set(report_by_id)):
        if (
            without_canonical_metadata(route_by_id[link_id])
            != without_canonical_metadata(report_by_id[link_id])
        ):
            add_error(
                errors,
                f"{link_id}: report and leaf-route link fields disagree",
            )


def verify_genomic_safety_scope(report, markdown_text, errors):
    if not genomic_safety_only_report(report):
        return
    projection = report.get("primary_score_parent_assessment")
    if not isinstance(projection, dict):
        add_error(errors, "genomic-safety-only report lacks its parent projection")
        return
    assessments = projection.get("candidate_assessments") or []
    by_candidate = {
        str(row.get("candidate_id")): row for row in assessments
    }
    expected_candidates = {
        str(row.get("phage_id"))
        for row in report.get("ranked_phages") or []
        if row.get("phage_id")
    }
    if set(by_candidate) != expected_candidates:
        add_error(
            errors,
            "genomic-safety parent projection does not cover exactly the candidates",
        )
    for phage in report.get("ranked_phages") or []:
        candidate = str(phage.get("phage_id") or "")
        parent_verdicts = (
            (phage.get("score_vs_literature_verdict") or {})
            .get("score_parent_verdicts") or {}
        )
        contract = phage.get("claim_spec_contract") or {}
        declarations = (
            (contract.get("schema_topology_contract") or {}).get("score_parents")
            or contract.get("score_parent_claim_specs") or []
        )
        declared_parent = next((
            parent for parent in declarations
            if (parent.get("parent_type") or parent.get("score_family"))
            == "genomic_safety"
        ), {})
        parent_id = str(
            declared_parent.get("parent_id")
            or declared_parent.get("claim_id")
            or (by_candidate.get(candidate) or {}).get("score_parent_id")
            or ""
        )
        parent = parent_verdicts.get(parent_id) or {}
        row = by_candidate.get(candidate) or {}
        children = list(parent.get("direct_leaf_claim_ids") or [])
        if not children:
            add_error(errors, f"{candidate}: genomic-safety parent has no children")
            continue
        if row.get("score_parent_id") != parent_id:
            add_error(errors, f"{candidate}: primary parent ID is not genomic safety")
        if list(row.get("direct_leaf_claim_ids") or []) != children:
            add_error(errors, f"{candidate}: scoped child IDs disagree with schema parent")
        if int(row.get("material_claims_total") or 0) != len(children):
            add_error(errors, f"{candidate}: scoped denominator is not the parent child count")
        for field in (
            "positive_external_validation_achieved",
            "external_assessment_complete",
            "scientific_validation_complete",
            "execution_complete",
        ):
            if bool(row.get(field)) is not bool(parent.get(field)):
                add_error(errors, f"{candidate}: scoped {field} disagrees with parent")
        if round(
            as_float(row.get("directional_assessment_confidence")), 6
        ) != round(
            as_float(parent.get("directional_assessment_confidence")), 6
        ):
            add_error(
                errors,
                f"{candidate}: scoped directional confidence disagrees with parent",
            )
        if row.get("external_assessment_complete") is True:
            if (
                row.get("weakened_claim_ids")
                and as_float(row.get("directional_assessment_confidence")) <= 0
            ):
                add_error(
                    errors,
                    f"{candidate}: completed weakening has zero directional confidence",
                )
        for leaf in row.get("canonical_material_leaf_ledger") or parent.get(
            "canonical_material_leaf_ledger"
        ) or []:
            state = leaf.get("state")
            if state not in VERIFIER_MATERIAL_LEAF_STATES:
                add_error(
                    errors,
                    f"{candidate}: production leaf has invalid state {state}",
                )
            if state == "pending_automated_action" and row.get(
                "execution_complete"
            ) is True:
                add_error(
                    errors,
                    f"{candidate}: completed assessment retains automated work",
                )
            if state == "terminal_evidence_insufficient":
                terminal_trace = leaf.get("terminal_evidence_trace") or {}
                if terminal_trace.get("configured_routes_completed") is not True:
                    add_error(
                        errors,
                        f"{candidate}: evidence-insufficient leaf lacks completed routes",
                    )
                if terminal_trace.get(
                    "further_automated_action_available"
                ) is not False:
                    add_error(
                        errors,
                        f"{candidate}: terminal leaf retains an automated action",
                    )
                for field in (
                    "searches_executed", "databases_queried",
                    "records_processed", "fulltext_attempts",
                    "llm_adjudications", "citation_attempts",
                    "query_replan_attempts", "external_limitation",
                    "why_further_work_is_unlikely_to_help",
                ):
                    if field not in terminal_trace:
                        add_error(
                            errors,
                            f"{candidate}: terminal evidence trace lacks {field}",
                        )
    ranking = report.get("ranking_reliability") or {}
    if (
        report.get("ranking_assessment_executed") is not False
        or report.get("ranking_status") != "not_assessed"
        or ranking.get("ranking_status") != "not_assessed"
    ):
        add_error(errors, "unaudited ranking is not labelled not_assessed")
    for field in (
        "pairwise_comparisons", "pairwise_ranking_audit",
        "pairwise_ranking_matrix", "soft_tie_groups",
        "reported_score_ranking", "evidence_adjusted_ranking",
    ):
        if report.get(field):
            add_error(errors, f"genomic-safety-only report populated {field}")
    if projection.get("whole_delfi_output_validation_claimed") is not False:
        add_error(errors, "scoped report claims whole DELFI validation")
    required_markdown = (
        "# Genomic-Safety Score Consistency Audit",
        "## Candidate Score Consistency",
        "ranking_status = not_assessed",
        "## Not Audited in This Run",
    )
    for text in required_markdown:
        if text not in markdown_text:
            add_error(errors, f"scoped Markdown missing {text}")
    if "3/5" in markdown_text:
        add_error(errors, "scoped Markdown uses the five-child denominator")
    forbidden_customer_requests = re.compile(
        r"\b(?:manually review|manual review|required human|human judgment"
        r"|inspect (?:this|the) paper|provide a decision|customer review)\b",
        re.IGNORECASE,
    )
    if forbidden_customer_requests.search(markdown_text):
        add_error(errors, "client Markdown requests human evidence adjudication")
    for record in (
        (report.get("post_fulltext_candidate_trace") or {}).get("records") or []
    ):
        if record.get("terminal_fate") not in AUTOMATED_RECORD_FATES:
            add_error(
                errors,
                f"{record.get('evidence_id')}: production evidence record lacks an automated fate",
            )
    for operation in (
        (report.get("llm_event_ledger") or {}).get(
            "planned_operations"
        )
        or []
    ):
        if operation.get("target_type") in {
            "manual_review", "human_review", "customer_review",
        }:
            add_error(
                errors,
                "production LLM ledger retains a manual-review "
                "target",
            )


def verify_client_path_sanitization(report, markdown_text, errors):
    if report.get("requested_report_audience") != "client":
        return
    forbidden = re.compile(
        r"(?:/Users/|/home/|/private/tmp/|/private/var/|"
        r"/var/folders/|/tmp/)"
    )
    for value in iter_strings(report):
        if forbidden.search(value):
            add_error(errors, "client JSON contains a local absolute path")
            break
        if value.startswith("/") and not value.startswith("//"):
            add_error(errors, "client JSON contains an absolute filesystem path")
            break
    if forbidden.search(markdown_text):
        add_error(errors, "client Markdown contains a local absolute path")
    forbidden_human_action = re.compile(
        r"\b(?:manually review|manual[- ]review required|required human"
        r"|human judgment|manual(?:ly)?[- ]download(?:ing|s|ed)?"
        r"|customer review)\b",
        re.IGNORECASE,
    )
    if any(forbidden_human_action.search(value) for value in iter_strings(report)):
        add_error(errors, "client JSON requests human evidence adjudication")
    if forbidden_human_action.search(markdown_text):
        add_error(errors, "client Markdown requests human evidence adjudication")
    canonical_marker = next(
        (
            line for line in markdown_text.splitlines()
            if line.startswith("<!-- canonical_run_state:")
        ),
        "",
    )
    if canonical_marker and "artifact://run/" not in canonical_marker:
        add_error(
            errors,
            "client Markdown canonical-state header lacks a run-relative URI",
        )


def verify_screen_cache_contract(report, errors):
    seen = set()
    strict_semantic_cache = any(
        (phage.get("claim_spec_contract") or {}).get("schema_topology_contract")
        for phage in report.get("ranked_phages") or []
    )

    def visit(value):
        if isinstance(value, dict):
            if "cache_hit" in value and (
                value.get("tool") in {
                    "NCBI AMRFinderPlus", "Pharokka/PHROGs",
                }
                or value.get("execution_mode") in {
                    "fresh_execution", "cache_reuse",
                }
            ):
                identity = id(value)
                if identity not in seen:
                    seen.add(identity)
                    cache_hit = value.get("cache_hit") is True
                    if cache_hit:
                        if value.get("subprocess_executed") is not False:
                            add_error(
                                errors,
                                "screen cache hit claims subprocess execution",
                            )
                        if as_float(value.get("runtime_seconds")) != 0.0:
                            add_error(
                                errors,
                                "screen cache hit has nonzero execution runtime",
                            )
                        if value.get("cache_key"):
                            for field in (
                                "output_sha256", "summary",
                                "cache_artifact_materialized",
                            ):
                                if not value.get(field):
                                    add_error(
                                        errors,
                                        f"screen cache hit lacks {field}",
                                    )
                    elif value.get("execution_mode") == "fresh_execution":
                        if value.get("subprocess_executed") is not True:
                            add_error(
                                errors,
                                "fresh screen lacks subprocess execution proof",
                            )
                    cache_contract = (
                        (value.get("cache_key") or {}).get("contract") or {}
                    )
                    if strict_semantic_cache and cache_contract:
                        for field in (
                            "schema_adapter_version", "canonical_claim_type",
                            "claim_type_version", "capability_id",
                            "capability_version", "candidate_identity",
                        ):
                            if not cache_contract.get(field):
                                add_error(
                                    errors,
                                    f"screen cache identity lacks {field}",
                                )
                        allowed = VERIFIER_CLAIM_CAPABILITIES.get(
                            cache_contract.get("canonical_claim_type")
                        ) or set()
                        if cache_contract.get("capability_id") not in allowed:
                            add_error(
                                errors,
                                "screen cache claim/capability versions are incompatible",
                            )
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(report)


def verifier_decisive_score_contradiction(route, link, target):
    claim_scope = link.get("claim_scope") or route.get("claim_scope")
    return bool(
        verifier_consumed_resolving_link(link)
        and link.get("evidence_link_verdict") == "contradicts"
        and link.get("candidate_identity_exact") is True
        and link.get("exact_claim_domain_match") is True
        and link.get("source_target_leaf_identity_exact") is True
        and link.get("compatibility_result") == "compatible"
        and (link.get("material_to_score_parent") is True or route.get("material_to_score_parent") is True)
        and bool(link.get("parent_claim_id") or route.get("parent_claim_id"))
        and bool(link.get("reported_score_effect") or route.get("reported_score_effect"))
        and (
            claim_scope != "technical_input_derived_score"
            or link.get("technical_comparison_applicable") is True
        )
        and float(link.get("verdict_confidence") or 0.0) >= float(target)
    )


def reconstruct_leaf_state_for_verification(candidate, leaf_id, route, target):
    route = route or {}
    links = [
        link for link in route.get("evidence_claim_links") or []
        if verifier_consumed_resolving_link(link)
    ]
    directions = {
        direction: [
            link for link in links if link.get("evidence_link_verdict") == direction
        ]
        for direction in ("supports", "weakens", "contradicts")
    }
    decisive = [
        link for link in directions["contradicts"]
        if verifier_decisive_score_contradiction(route, link, target)
    ]
    planned = set(route.get("planned_slot_ids") or [])
    completed = (
        set(route.get("executed_slot_ids") or [])
        | set(route.get("terminal_slot_ids") or [])
        | set(route.get("suppressed_slot_ids") or [])
    )
    outstanding = sorted(planned - completed)
    terminal_state = str(route.get("terminal_state") or "pending_replan")
    technical = bool(
        route.get("execution_blocked_reason")
        or terminal_state.startswith("blocked_")
        or terminal_state in {
            "hard_global_budget_reached", "hard_global_budget_exhausted",
            "persistent_source_failure",
        }
        or route.get("literature_source_failures")
    )
    pending = bool(
        outstanding
        or route.get("pending_material_review_items")
        or route.get("leaf_audits_terminal") is not True
        or route.get("more_fetching_can_help") is True
        or terminal_state in {
            "pending_replan", "judgment_pending", "manual_review",
            "manual_review_required", "not_attempted",
        }
    )
    if route.get("unsupported_material_claim") is True or terminal_state in {
        "unsupported_claim_capability", "unsupported_material_claim",
    }:
        state = "unsupported_claim_capability"
    elif terminal_state == "not_applicable" and (
        (route.get("applicability_decision") or {}).get("verification_result")
        == "verified"
    ):
        state = "not_applicable"
    elif decisive:
        state = "resolved_contradiction"
    elif technical:
        state = "technical_blocker"
    elif pending:
        state = "pending_automated_action"
    elif directions["contradicts"]:
        state = "resolved_contradiction"
    elif directions["weakens"]:
        state = "resolved_weakening"
    elif directions["supports"]:
        state = "resolved_support"
    else:
        state = "terminal_evidence_insufficient"
    return {
        "candidate_id": candidate,
        "leaf_claim_id": leaf_id,
        "state": state,
        "directional_confidence": {
            direction: max([
                float(link.get("verdict_confidence") or 0.0)
                for link in rows
            ] or [0.0])
            for direction, rows in directions.items()
        },
        "decisive_contradiction_link_ids": [
            link.get("evidence_link_id") for link in decisive
            if link.get("evidence_link_id")
        ],
        "execution_terminal": state != "pending_automated_action",
    }


def reconstruct_publication_from_raw_routes(report):
    candidate_rows = []
    ledger = []
    for phage in report.get("ranked_phages") or []:
        candidate = str(phage.get("phage_id") or "unknown_candidate")
        external_route = phage.get("external_evidence_route") or {}
        verdict = external_route.get("score_vs_literature_verdict") or {}
        target = float(verdict.get("classification_target") or CUSTOMER_GRADE_THRESHOLD)
        leaf_routes = external_route.get("leaf_routes") or {}
        rows = [
            reconstruct_leaf_state_for_verification(candidate, leaf_id, route, target)
            for leaf_id, route in sorted(leaf_routes.items())
        ]
        ledger.extend(rows)
        all_support = bool(rows) and all(row["state"] == "resolved_support" for row in rows)
        whole_score_confidence = min([
            row["directional_confidence"]["supports"] for row in rows
        ] or [0.0]) if all_support else 0.0
        decisive_rows = [row for row in rows if row["decisive_contradiction_link_ids"]]
        invalidation_confidence = max([
            row["directional_confidence"]["contradicts"] for row in decisive_rows
        ] or [0.0])
        positive = bool(all_support and whole_score_confidence >= target)
        invalidated = bool(decisive_rows and invalidation_confidence >= target)
        candidate_rows.append({
            "candidate_id": candidate,
            "positive_external_validation_achieved": positive,
            "score_invalidation_achieved": invalidated,
            "scientific_validation_complete": positive or invalidated,
            "execution_complete": bool(rows) and all(row["execution_terminal"] for row in rows),
            "whole_score_validation_confidence": round(whole_score_confidence, 6),
            "score_invalidation_confidence": round(invalidation_confidence, 6),
            "states": rows,
        })
    counts = {
        state: sum(row["state"] == state for row in ledger)
        for state in VERIFIER_MATERIAL_LEAF_STATES
    }
    counts["total"] = len(ledger)
    counts["reconciles"] = len(ledger) == sum(
        counts[state] for state in VERIFIER_MATERIAL_LEAF_STATES
    )
    scientific_complete = bool(candidate_rows) and all(
        row["scientific_validation_complete"] for row in candidate_rows
    )
    return {
        "candidate_rows": candidate_rows,
        "ledger": ledger,
        "counts": counts,
        "scientific_validation_complete": scientific_complete,
        "execution_complete": bool(candidate_rows) and all(
            row["execution_complete"] for row in candidate_rows
        ),
        "external_validation_achieved": bool(candidate_rows) and all(
            row["positive_external_validation_achieved"] for row in candidate_rows
        ),
        "score_invalidation_achieved": any(
            row["score_invalidation_achieved"] for row in candidate_rows
        ),
    }


def verify_candidate_score_consistency(report, errors):
    """Check the single public score-consistency verdict for every candidate."""
    if report.get("audit_scope") == "genomic_safety_schema_parent_only":
        if report.get("candidate_score_consistency") is not None:
            add_error(
                errors,
                "genomic-safety client report retains competing whole-DELFI candidate consistency rows",
            )
        return
    rows = report.get("candidate_score_consistency") or []
    ranked = report.get("ranked_phages") or []
    expected_candidates = {
        str(phage.get("phage_id")) for phage in ranked if phage.get("phage_id")
    }
    actual_candidates = {
        str(row.get("candidate_id")) for row in rows if row.get("candidate_id")
    }
    if expected_candidates != actual_candidates:
        add_error(errors, "candidate_score_consistency does not cover exactly the ranked candidates")
        return
    valid_verdicts = {
        "consistent_with_external_evidence",
        "partially_consistent_with_external_evidence",
        "potentially_inconsistent_with_external_evidence",
        "conflicts_with_external_evidence",
        "not_enough_external_evidence",
        # Archived reports may retain the superseded label, but the current
        # pipeline must emit not_enough_external_evidence.
        "not_externally_verified",
    }
    required_fields = (
        "reported_delfi_score", "material_json_score_claims",
        "material_claims_addressed", "material_claims_total",
        "supporting_evidence_ids", "weakening_evidence_ids",
        "contradicting_evidence_ids", "consumed_resolving_evidence_link_ids",
        "fulltexts_obtained", "judgments_consumed", "llm_judgments_consumed",
        "score_impact", "external_validation_confidence",
        "search_coverage_confidence", "calculation_trace", "final_stop_reason",
        "validation_mode", "candidate_identity_confidence",
        "canonical_reference_accessions", "exact_delfi_input_identity_proven",
        "exact_delfi_input_hash",
    )
    route_by_candidate = {
        str(phage.get("phage_id")): phage.get("external_evidence_route") or {}
        for phage in ranked if phage.get("phage_id")
    }
    reconstructed = reconstruct_publication_from_raw_routes(report)
    reconstructed_by_candidate = {
        row["candidate_id"]: row for row in reconstructed["candidate_rows"]
    }
    for row in rows:
        candidate = str(row.get("candidate_id") or "unknown_candidate")
        missing = [field for field in required_fields if field not in row]
        # Preserve the primary integrity failure even when a deliberately
        # malformed legacy fixture also lacks newer identity metadata.
        external_confidence = float(row.get("external_validation_confidence") or 0.0)
        resolving_ids = row.get("consumed_resolving_evidence_link_ids") or []
        if external_confidence > 0 and not resolving_ids:
            add_error(errors, f"{candidate}: external-validation confidence rises without consumed resolving evidence")
        if (
            row.get("score_consistency_verdict") in {"not_enough_external_evidence", "not_externally_verified"}
            and external_confidence != 0.0
        ):
            add_error(errors, f"{candidate}: insufficient-evidence verdict must retain zero external-validation confidence")
        if missing:
            add_error(errors, f"{candidate}: candidate score consistency missing {', '.join(missing)}")
            continue
        verdict = row.get("score_consistency_verdict")
        if verdict not in valid_verdicts:
            add_error(errors, f"{candidate}: invalid candidate score-consistency verdict")
        direction_sets = {
            "support": set(row.get("supporting_evidence_ids") or []),
            "weakening": set(row.get("weakening_evidence_ids") or []),
            "contradiction": set(row.get("contradicting_evidence_ids") or []),
        }
        for left, right in (("support", "weakening"), ("support", "contradiction"), ("weakening", "contradiction")):
            overlap = direction_sets[left] & direction_sets[right]
            if overlap:
                add_error(errors, f"{candidate}: {left} and {right} evidence-ID collections overlap")
        if verdict in {"consistent_with_external_evidence", "partially_consistent_with_external_evidence"} and direction_sets["weakening"]:
            add_error(errors, f"{candidate}: weakening evidence is reported as consistency")
        if row.get("confidence_contract_version"):
            separated_fields = (
                "evidence_link_strength", "leaf_direction_confidence",
                "material_claim_coverage", "whole_score_validation_confidence",
                "ranking_reliability_confidence", "confidence_semantics",
            )
            absent = [field for field in separated_fields if field not in row]
            if absent:
                add_error(errors, f"{candidate}: separated confidence contract missing {', '.join(absent)}")
            if float(row.get("whole_score_validation_confidence") or 0.0) != external_confidence:
                add_error(errors, f"{candidate}: whole-score confidence disagrees with external-validation confidence alias")
        if row.get("confidence_contract_version") == "2026-07-22.scientific-completion-v2":
            completion_fields = (
                "positive_external_validation_achieved", "partial_external_assessment",
                "partial_external_assessment_confidence", "score_invalidation_achieved",
                "score_invalidation_confidence", "score_invalidation_evidence_link_ids",
                "score_impact_trace", "scientific_validation_complete", "execution_complete",
                "canonical_material_leaf_ledger", "canonical_material_leaf_state_counts",
            )
            absent = [field for field in completion_fields if field not in row]
            if absent:
                add_error(errors, f"{candidate}: scientific completion contract missing {', '.join(absent)}")
        if verdict in {"not_enough_external_evidence", "not_externally_verified"} and external_confidence != 0.0:
            add_error(errors, f"{candidate}: insufficient-evidence verdict must retain zero external-validation confidence")
        if row.get("validation_mode") != "external_scientific_consistency":
            add_error(errors, f"{candidate}: candidate score consistency is not in external scientific-consistency mode")
        identity_confidence = float(row.get("candidate_identity_confidence") or 0.0)
        if not 0.0 <= identity_confidence <= 1.0:
            add_error(errors, f"{candidate}: candidate identity confidence is outside [0, 1]")
        if not isinstance(row.get("canonical_reference_accessions"), list):
            add_error(errors, f"{candidate}: canonical reference accessions must be a list")
        if not isinstance(row.get("exact_delfi_input_identity_proven"), bool):
            add_error(errors, f"{candidate}: exact DELFI input identity proof flag must be boolean")
        if row.get("exact_delfi_input_identity_proven") is False and row.get("exact_delfi_input_hash"):
            add_error(errors, f"{candidate}: an exact DELFI input hash requires exact input identity proof")
        route_verdict = (route_by_candidate.get(candidate, {}).get("score_vs_literature_verdict") or {})
        if route_verdict.get("score_consistency_verdict") != verdict:
            add_error(errors, f"{candidate}: candidate score consistency disagrees with the canonical score verdict")
        if external_confidence != float(route_verdict.get("external_validation_confidence") or 0.0):
            add_error(errors, f"{candidate}: candidate score consistency external-validation confidence disagrees with canonical verdict")
        if row.get("confidence_contract_version") == "2026-07-22.scientific-completion-v2":
            independent = reconstructed_by_candidate.get(candidate, {})
            if bool(row.get("positive_external_validation_achieved")) is not bool(
                independent.get("positive_external_validation_achieved")
            ):
                add_error(errors, f"{candidate}: positive external validation does not reconstruct from raw leaf routes")
            if bool(row.get("score_invalidation_achieved")) is not bool(
                independent.get("score_invalidation_achieved")
            ):
                add_error(errors, f"{candidate}: score invalidation does not reconstruct from a decisive material contradiction")
            if bool(row.get("scientific_validation_complete")) is not bool(
                independent.get("scientific_validation_complete")
            ):
                add_error(errors, f"{candidate}: scientific validation completion does not reconstruct from raw leaf states")
            if round(float(row.get("whole_score_validation_confidence") or 0.0), 6) != round(
                float(independent.get("whole_score_validation_confidence") or 0.0), 6
            ):
                add_error(errors, f"{candidate}: whole-score confidence does not match the independently aggregated material leaves")
            if round(float(row.get("score_invalidation_confidence") or 0.0), 6) != round(
                float(independent.get("score_invalidation_confidence") or 0.0), 6
            ):
                add_error(errors, f"{candidate}: score-invalidation confidence does not match decisive contradiction evidence")
    if (
        report.get("audit_scope")
        != "genomic_safety_schema_parent_only"
        and report.get("client_publishable") is True
        and any(
        row.get("score_consistency_verdict") in {
            "not_enough_external_evidence", "not_externally_verified",
            "partially_consistent_with_external_evidence",
        }
        for row in rows
        )
    ):
        add_error(errors, "client-publishable report includes a non-final candidate score-consistency verdict")


def verify_final_leaf_projection_consistency(report, errors):
    """Compare selected final projections to the canonical material ledger."""
    canonical_rows = (
        (report.get("primary_score_parent_assessment") or {}).get(
            "canonical_material_leaf_ledger"
        )
        or (report.get("score_leaf_publication_gate") or {}).get(
            "canonical_material_leaf_ledger"
        )
        or []
    )
    canonical = {
        str(row.get("leaf_claim_id")): row.get("state")
        for row in canonical_rows
        if row.get("leaf_claim_id")
    }
    if not canonical:
        return
    roots = {
        "ranked_phages": report.get("ranked_phages") or [],
        "score_reliability_by_candidate": report.get("score_reliability_by_candidate") or {},
        "claim_level_score_validation": report.get("claim_level_score_validation") or {},
        "external_validation": report.get("external_validation") or {},
        "technical_reliability": report.get("technical_reliability") or {},
        "evidence_improvement_ledger": report.get("evidence_improvement_ledger") or [],
        "candidate_score_consistency": report.get("candidate_score_consistency") or [],
    }

    def walk(value, path):
        if isinstance(value, dict):
            if value.get("diagnostic_only") is True or value.get("selected_audit_scope") is False:
                return
            leaf_id = str(value.get("leaf_claim_id") or "")
            if leaf_id in canonical:
                is_leaf_state_projection = bool(
                    "terminal_state" in value
                    or "assessment_state" in value
                    or "leaf_audits_terminal" in value
                )
                if not is_leaf_state_projection:
                    for key, child in value.items():
                        walk(child, f"{path}.{key}")
                    return
                terminal = str(value.get("terminal_state") or "").lower()
                state = str(
                    value.get("assessment_state")
                    or value.get("state")
                    or ""
                ).lower()
                status = str(
                    value.get("external_verdict")
                    or value.get("external_validation")
                    or value.get("status")
                    or ""
                ).lower()
                # Scientific uncertainty is not the same thing as scheduler
                # work remaining.  A terminal technical blocker legitimately
                # carries an unresolved external verdict, so use that verdict
                # only when the projection has no explicit execution state.
                projection_pending = bool(
                    terminal == "pending_replan"
                    or state == "pending_automated_action"
                    or (
                        not terminal
                        and not state
                        and status in {"unresolved", "not_attempted"}
                    )
                )
                canonical_pending = canonical[leaf_id] == "pending_automated_action"
                if projection_pending != canonical_pending:
                    add_error(
                        errors,
                        f"{leaf_id}: final projection {path} disagrees with canonical material-leaf state",
                    )
                return
            for key, child in value.items():
                if any(token in str(key).lower() for token in (
                    "iteration_trace", "history", "prior_state",
                    "planner_trace", "diagnostic_projection",
                )):
                    continue
                walk(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    for root_name, root in roots.items():
        walk(root, root_name)

    if report.get("execution_complete") is True:
        for phage in report.get("ranked_phages") or []:
            for leaf_id, route in (
                (phage.get("external_evidence_route") or {}).get("leaf_routes") or {}
            ).items():
                if leaf_id in canonical and route.get("next_action"):
                    add_error(
                        errors,
                        f"{leaf_id}: report says follow-up completed while a next action remains",
                    )


def verify_evidence_reason_scope(report, errors):
    """Reject scientific rationales that outrun their recorded passage."""
    for row in report.get("literature_database_proof_rows") or []:
        if "LIFECYCLE_BEHAVIOUR" not in str(row.get("claim_id") or ""):
            continue
        passage = norm(
            row.get("judgment_passage")
            or row.get("snippet_or_finding")
            or row.get("snippet")
            or ""
        )
        reason = norm(
            row.get("route_reason")
            or row.get("why_it_supports_weakens_or_contradicts")
            or ""
        )
        assertions = {
            "no integrase": ("no integrase", "lacks integrase", "lack integrase"),
            "no lysogeny": (
                "no lysogeny", "no known lysogenic cycle",
                "no lysogenic cycle", "does not form lysogens",
                "strictly lytic", "obligately lytic", "obligate lytic",
            ),
        }
        for assertion, passage_terms in assertions.items():
            if assertion in reason and not any(term in passage for term in passage_terms):
                add_error(
                    errors,
                    f"{row.get('claim_id')}: evidence reason claims {assertion} absent from its passage",
                )
        if (
            row.get("score_effect_scope") == "observed_lifecycle_behavior_claim"
            and row.get("genomic_marker_implication") is True
        ):
            add_error(
                errors,
                f"{row.get('claim_id')}: lifecycle evidence improperly claims genomic-marker scope",
            )


def verify_score_leaf_publication_gate(report, errors):
    gate = report.get("score_leaf_publication_gate")
    if not isinstance(gate, dict):
        return
    if report.get("audit_scope") == "genomic_safety_schema_parent_only":
        projection = report.get("primary_score_parent_assessment") or {}
        projection_rows = (
            projection.get("canonical_material_leaf_ledger") or []
        )
        gate_rows = gate.get("canonical_material_leaf_ledger") or []
        if gate_rows != projection_rows:
            add_error(
                errors,
                "scoped publication gate does not use the canonical "
                "genomic-safety leaf ledger",
            )
        counts = {
            state: sum(
                row.get("state") == state for row in projection_rows
            )
            for state in VERIFIER_MATERIAL_LEAF_STATES
        }
        counts["total"] = len(projection_rows)
        reported_counts = gate.get("required_leaf_counts") or {}
        for state, count in counts.items():
            if int(reported_counts.get(state) or 0) != count:
                add_error(
                    errors,
                    f"scoped publication gate {state} count does not "
                    "reconstruct from genomic-safety children",
                )
        if reported_counts.get("reconciles") is not True:
            add_error(
                errors,
                "scoped publication gate leaf states do not reconcile",
            )
        pending = counts.get("pending_automated_action", 0)
        execution_complete = bool(
            projection.get("all_execution_complete")
        )
        scientific_complete = bool(
            projection.get("all_external_assessments_complete")
        )
        target_confidence_achieved = bool(
            projection.get(
                "all_required_leaf_confidence_targets_achieved"
            )
        )
        publication_eligible = execution_complete and pending == 0
        expected = {
            "audit_complete": execution_complete,
            "execution_complete": execution_complete,
            "scientific_validation_complete": scientific_complete,
            "target_confidence_achieved": target_confidence_achieved,
        }
        for field, value in expected.items():
            if report.get(field) is not value:
                add_error(
                    errors,
                    f"scoped report {field} does not reconstruct from "
                    "the genomic-safety parent",
                )
            if gate.get(field) is not value:
                add_error(
                    errors,
                    f"scoped publication gate {field} does not "
                    "reconstruct from the genomic-safety parent",
                )
        separate_scoped_fields = {
            "selected_scope_execution_complete": execution_complete,
            "selected_scope_assessment_complete": scientific_complete,
            "selected_scope_positive_validation_achieved": bool(
                report.get("external_validation_achieved")
            ),
            "selected_scope_target_confidence_achieved": (
                target_confidence_achieved
            ),
            "client_report_valid": publication_eligible,
            "whole_delfi_assessment_complete": False,
        }
        for field, expected_value in separate_scoped_fields.items():
            if report.get(field) is not expected_value:
                add_error(
                    errors,
                    f"scoped report {field} does not reconstruct from the "
                    "selected genomic-safety parent",
                )
        eligibility_fields = {
            "scientifically_eligible_for_client_report": (
                publication_eligible
            ),
            "publication_eligible_pending_strict_verification": (
                publication_eligible
            ),
        }
        for field, expected_value in eligibility_fields.items():
            if report.get(field) is not expected_value:
                add_error(
                    errors,
                    f"scoped report {field} does not reconstruct from the selected scope",
                )
            if gate.get(field) is not expected_value:
                add_error(
                    errors,
                    f"scoped publication gate {field} disagrees with report",
                )
        if "client_publishable" in gate:
            add_error(
                errors,
                "scoped publication gate competes with the authoritative final publication field",
            )
        expected_final_publication = bool(
            publication_eligible
            and report.get("strict_verification_passed") is True
            and report.get("report_valid") is True
        )
        if report.get("client_publishable") is not expected_final_publication:
            add_error(
                errors,
                "final client publication does not reconstruct from eligibility and strict verification",
            )
            if gate.get(field) is not expected_value:
                add_error(
                    errors,
                    f"scoped publication gate {field} disagrees with report",
                )
        if (report.get("external_validation") or {}).get("score_claims") is not None:
            add_error(
                errors,
                "selected-scope client report exposes a competing legacy "
                "score_claims projection",
            )
        developer_projection = report.get(
            "developer_only_whole_delfi_projection"
        ) or {}
        for competing_field in (
            "claim_level_score_validation",
            "candidate_score_consistency",
        ):
            if report.get(competing_field) is not None:
                add_error(
                    errors,
                    f"selected-scope client report exposes competing {competing_field}",
                )
        if developer_projection and (
            developer_projection.get("scope") != "whole_delfi_not_audited"
            or developer_projection.get("authoritative_for_selected_scope")
            is not False
        ):
            add_error(
                errors,
                "developer whole-DELFI projection is not isolated from the "
                "selected scope",
            )
        if target_confidence_achieved and any(
            row.get("state") == "terminal_evidence_insufficient"
            or max(
                (as_float(value) for value in
                 (row.get("directional_confidence") or {}).values()),
                default=0.0,
            ) < CUSTOMER_GRADE_THRESHOLD
            for row in projection_rows
        ):
            add_error(
                errors,
                "selected-scope target confidence is true while a required "
                "leaf is below target or terminally evidence-insufficient",
            )
        if execution_complete and pending:
            add_error(
                errors,
                "scoped audit is complete while an automated action remains",
            )
        child_ids = {
            child_id
            for row in projection.get("candidate_assessments") or []
            for child_id in row.get("direct_leaf_claim_ids") or []
        }
        if child_ids != {
            row.get("leaf_claim_id") for row in projection_rows
        }:
            add_error(
                errors,
                "scoped publication ledger contains hidden or missing "
                "genomic-safety children",
            )
        return
    blockers = gate.get("publication_blockers") or []
    audit_complete = report.get("audit_complete")
    client_publishable = report.get("client_publishable")
    external_validation_achieved = report.get("external_validation_achieved")
    target_confidence_achieved = report.get("target_confidence_achieved")
    reconstructed = reconstruct_publication_from_raw_routes(report)
    reconstructed_by_candidate = {
        row["candidate_id"]: row for row in reconstructed["candidate_rows"]
    }
    if audit_complete is not reconstructed["scientific_validation_complete"]:
        add_error(errors, "report audit_complete does not reconstruct from canonical material leaf states")
    if external_validation_achieved is not reconstructed["external_validation_achieved"]:
        add_error(errors, "report external_validation_achieved does not reconstruct from positive support across every material leaf")
    if report.get("score_invalidation_achieved", False) is not reconstructed["score_invalidation_achieved"]:
        add_error(errors, "report score_invalidation_achieved does not reconstruct from decisive material contradiction evidence")
    if audit_complete is not gate.get("audit_complete"):
        add_error(errors, "report audit_complete disagrees with score-leaf publication gate")
    if external_validation_achieved is not gate.get("external_validation_achieved"):
        add_error(errors, "report external_validation_achieved disagrees with score-leaf publication gate")
    if target_confidence_achieved is not gate.get("target_confidence_achieved"):
        add_error(errors, "report target_confidence_achieved disagrees with score-leaf publication gate")
    if gate.get("scientific_validation_complete") is not reconstructed["scientific_validation_complete"]:
        add_error(errors, "score-leaf publication gate scientific completion does not reconstruct from raw routes")
    if gate.get("execution_complete") is not reconstructed["execution_complete"]:
        add_error(errors, "score-leaf publication gate execution completion does not reconstruct from raw routes")
    if gate.get("score_invalidation_achieved") is not reconstructed["score_invalidation_achieved"]:
        add_error(errors, "score-leaf publication gate invalidation does not reconstruct from raw routes")
    if client_publishable is not gate.get("client_publishable"):
        add_error(errors, "report client_publishable disagrees with score-leaf publication gate")
    if client_publishable is True and (
        audit_complete is not True
        or target_confidence_achieved is not True
        or blockers
    ):
        add_error(errors, "client-publishable report lacks complete target-confidence validation or decisive invalidation")
    if client_publishable is True and gate.get("evidence_validation_invariants_satisfied") is not True:
        add_error(errors, "client-publishable report lacks evidence-backed score-validation invariants")
    why_not = report.get("why_not_customer_grade") or {}
    if client_publishable is True and (
        why_not.get("status") == "not_customer_grade"
        or bool(why_not.get("reasons"))
    ):
        add_error(errors, "client-publishable report retains report-level customer-grade blockers")
    if client_publishable is False and report.get("report_audience") == "client":
        add_error(errors, "non-publishable report must be emitted as a diagnostic/developer artifact")
    candidate_rows = gate.get("candidate_score_vs_literature_rows") or []
    canonical_verdicts = {
        "matches_literature", "partially_matches_literature",
        "potentially_inconsistent_with_literature",
        "conflicts_with_literature", "literature_insufficient",
    }
    score_consistency_verdicts = {
        "consistent_with_external_evidence",
        "partially_consistent_with_external_evidence",
        "potentially_inconsistent_with_external_evidence",
        "conflicts_with_external_evidence",
        "not_enough_external_evidence",
        "not_externally_verified",
    }
    ranked_phages = report.get("ranked_phages") or []
    if ranked_phages and len(candidate_rows) != len(ranked_phages):
        add_error(errors, "score-leaf publication gate is missing candidate score-vs-literature classifications")
    if gate.get("evidence_validation_invariants_satisfied") is not reconstructed["scientific_validation_complete"]:
        add_error(errors, "score-leaf publication gate does not reconcile external-validation evidence invariants")
    reported_counts = gate.get("required_leaf_counts") or {}
    for state in VERIFIER_MATERIAL_LEAF_STATES:
        if int(reported_counts.get(state) or 0) != reconstructed["counts"][state]:
            add_error(errors, f"score-leaf publication gate {state} count does not reconstruct from raw routes")
    if reported_counts and int(reported_counts.get("total") or 0) != reconstructed["counts"]["total"]:
        add_error(errors, "score-leaf publication gate total required-leaf count does not reconstruct")
    if reported_counts and reported_counts.get("reconciles") is not True:
        add_error(errors, "score-leaf publication gate required-leaf states do not reconcile")
    for row in candidate_rows:
        candidate = str(row.get("candidate_id") or "unknown_candidate")
        independent = reconstructed_by_candidate.get(candidate, {})
        if row.get("verdict") not in canonical_verdicts:
            add_error(errors, f"{row.get('candidate_id')}: invalid canonical score-vs-literature verdict")
        if row.get("score_consistency_verdict") not in score_consistency_verdicts:
            add_error(errors, f"{row.get('candidate_id')}: invalid final candidate score-consistency verdict")
        completion_confidence = max(
            float(row.get("external_validation_confidence") or 0.0),
            float(row.get("score_invalidation_confidence") or 0.0),
        )
        if row.get("classification_target_achieved") is True and completion_confidence < float(
            row.get("classification_target") or 0.90
        ):
            add_error(errors, f"{row.get('candidate_id')}: candidate verdict marked target-achieved below target confidence")
        material_claims_addressed = row.get("material_claims_addressed") or []
        resolving_link_ids = row.get("consumed_resolving_evidence_link_ids") or []
        fulltext_ids = row.get("fulltext_reviewed_evidence_ids") or []
        llm_judgment_ids = row.get("llm_judgment_consumed_evidence_ids") or []
        resolved_leaf_ids = row.get("externally_resolved_leaf_claim_ids") or []
        claims_validation = row.get("classification_target_achieved") is True
        external_confidence = float(
            row.get("external_validation_confidence")
            if row.get("external_validation_confidence") is not None
            else row.get("verdict_confidence") or 0.0
        )
        target = float(row.get("classification_target") or 0.90)
        if external_confidence >= target and not resolving_link_ids:
            add_error(errors, f"{row.get('candidate_id')}: target external-validation confidence has zero resolving evidence links")
        if row.get("verdict") == "literature_insufficient" and claims_validation:
            add_error(errors, f"{row.get('candidate_id')}: literature_insufficient cannot claim external validation")
        if claims_validation and not material_claims_addressed:
            add_error(errors, f"{row.get('candidate_id')}: zero material claims addressed cannot meet external validation target")
        if claims_validation and not resolving_link_ids:
            add_error(errors, f"{row.get('candidate_id')}: zero resolving evidence links cannot meet external validation target")
        if claims_validation and not (
            fulltext_ids or llm_judgment_ids or row.get("evidence_link_strength")
        ):
            add_error(errors, f"{row.get('candidate_id')}: score validation has no consumed external-evidence judgment")
        if claims_validation and not resolved_leaf_ids:
            add_error(errors, f"{row.get('candidate_id')}: zero externally resolved leaves cannot meet external validation target")
        if row.get("score_consistency_verdict") in {"not_enough_external_evidence", "not_externally_verified"} and claims_validation:
            add_error(errors, f"{row.get('candidate_id')}: insufficient-evidence candidate is marked target-achieved")
        if (
            claims_validation
            and independent.get("score_invalidation_achieved") is not True
            and row.get("material_claim_coverage_sufficient") is not True
        ):
            add_error(errors, f"{row.get('candidate_id')}: incomplete material score-claim coverage is marked target-achieved")
        for field in (
            "positive_external_validation_achieved",
            "score_invalidation_achieved",
            "scientific_validation_complete",
            "execution_complete",
        ):
            if bool(row.get(field)) is not bool(independent.get(field)):
                add_error(errors, f"{candidate}: publication-gate {field} does not reconstruct from raw leaf routes")
        if round(float(row.get("whole_score_validation_confidence") or 0.0), 6) != round(
            float(independent.get("whole_score_validation_confidence") or 0.0), 6
        ):
            add_error(errors, f"{candidate}: publication-gate whole-score confidence is not independently aggregated")
        if round(float(row.get("score_invalidation_confidence") or 0.0), 6) != round(
            float(independent.get("score_invalidation_confidence") or 0.0), 6
        ):
            add_error(errors, f"{candidate}: publication-gate score-invalidation confidence is not independently reconstructed")
        if client_publishable is True and row.get("score_consistency_verdict") in {
            "not_enough_external_evidence", "not_externally_verified",
            "partially_consistent_with_external_evidence",
        }:
            add_error(errors, f"{row.get('candidate_id')}: client publication requires a fully resolving candidate score-consistency verdict")
    if audit_complete is True and not reconstructed["scientific_validation_complete"]:
        add_error(errors, "audit_complete requires every candidate's target-confidence canonical score-vs-literature verdict")
    for phage in ranked_phages:
        route = phage.get("external_evidence_route") or {}
        for leaf_id, leaf in (route.get("leaf_routes") or {}).items():
            pending_current = (
                set(leaf.get("planned_slot_ids") or [])
                - set(leaf.get("executed_slot_ids") or [])
                - set(leaf.get("terminal_slot_ids") or [])
                - set(leaf.get("suppressed_slot_ids") or [])
            )
            if pending_current and not any(
                blocker.get("candidate_id") == phage.get("phage_id")
                and blocker.get("leaf_claim_id") == leaf_id
                and blocker.get("reason") == "current_run_external_slots_pending"
                for blocker in blockers
            ):
                add_error(errors, f"{phage.get('phage_id')}/{leaf_id}: publication gate omitted pending current-run slots")


def verify_status_and_trace(report, confidence_trace, errors):
    trace_by_claim = {item.get("claim_id"): item for item in confidence_trace.get("confidence_values", [])}
    for row in ledger(report):
        claim_id = row.get("claim_id")
        status = row.get("improvement_status")
        before = as_float(row.get("confidence_before_improvement"))
        after = as_float(row.get("confidence_after_improvement"))
        gain = as_float(row.get("confidence_gain"))
        if status not in VALID_IMPROVEMENT_STATUSES:
            add_error(errors, f"{claim_id}: invalid improvement_status {status}")
        if status in {"newly_reached_research_grade", "newly_reached_customer_grade"} and (after <= before or gain <= 0):
            add_error(errors, f"{claim_id}: {status} requires before < after and confidence_gain > 0")
        if status in ATTEMPTED_EXHAUSTED_STATUSES and any("not_attempted" in norm(reason) for reason in row.get("why_target_not_reached") or []):
            add_error(errors, f"{claim_id}: {status} contradicts not_attempted reason")
        if "attempted" in str(status or "") and any(norm(reason).startswith("skipped") or "skipped_non_ranking_critical" in norm(reason) for reason in row.get("why_target_not_reached") or []):
            add_error(errors, f"{claim_id}: {status} contradicts skipped reason")
        if status == "newly_reached_research_grade" and after < RESEARCH_GRADE_THRESHOLD:
            add_error(errors, f"{claim_id}: newly_reached_research_grade below {RESEARCH_GRADE_THRESHOLD}")
        if status == "newly_reached_customer_grade" and after < CUSTOMER_GRADE_THRESHOLD:
            add_error(errors, f"{claim_id}: newly_reached_customer_grade below {CUSTOMER_GRADE_THRESHOLD}")
        if claim_id not in trace_by_claim:
            add_error(errors, f"{claim_id}: missing confidence_trace entry")
            continue
        trace = trace_by_claim[claim_id]
        inputs = trace.get("inputs_used") or {}
        contributions = sum(as_float(item.get("confidence_delta")) for item in inputs.get("evidence_contributions") or [])
        cap = as_float(trace.get("caps_applied", {}).get("max_confidence"), 1.0)
        recomputed = round(min(cap, as_float(trace.get("before_value"), before) + contributions), 3)
        trace_after = round(as_float(trace.get("after_value")), 3)
        if recomputed != trace_after:
            add_error(errors, f"{claim_id}: confidence_trace formula recomputes {recomputed}, trace after_value is {trace_after}")
        improved_flag = bool(trace.get("newly_improved"))
        if improved_flag != (trace_after > round(as_float(trace.get("before_value")), 3)):
            add_error(errors, f"{claim_id}: confidence_trace newly_improved flag contradicts before/after")


def verify_evidence_links(evidence_links, confidence_trace, errors):
    provenance = confidence_trace.get("genome_screening_provenance") or {}
    supported_records = {}
    for link in evidence_links:
        if link.get("evidence_link_id") and link.get(
            "evidence_link_verdict"
        ):
            required = (
                "evidence_link_id", "evidence_id", "candidate_id",
                "target_leaf_claim_id", "evidence_link_verdict",
                "consumed", "evidence_effect_applied",
                "judgment_event_id", "durable_consumer",
                "verdict_confidence",
            )
            missing = [field for field in required if field not in link]
            if missing:
                add_error(
                    errors,
                    f"{link.get('evidence_link_id')}: canonical consumed "
                    f"link missing {', '.join(missing)}",
                )
            if not verifier_consumed_resolving_link(link):
                add_error(
                    errors,
                    f"{link.get('evidence_link_id')}: canonical collection "
                    "contains a rejected or non-consumable link",
                )
            consumer = link.get("durable_consumer") or {}
            if consumer.get("consumer_id") != link.get(
                "target_leaf_claim_id"
            ):
                add_error(
                    errors,
                    f"{link.get('evidence_link_id')}: canonical link "
                    "consumer differs from its target leaf",
                )
            continue
        for field in ("identity_match", "domain_match", "claim_directness", "proof_strength"):
            if field not in link:
                add_error(errors, f"{link.get('claim_id')}: evidence link missing {field}")
        if "evidence_id" in link or "linked_claim_ids" in link:
            for field in (
                "evidence_id", "source_leaf_claim_id", "target_leaf_claim_id",
                "propagation_reason", "compatibility_checks", "linked_claim_ids",
                "evidence_link_ids",
            ):
                if field not in link:
                    add_error(errors, f"{link.get('claim_id')}: canonical evidence link missing {field}")
            linked = list(link.get("linked_claim_ids") or [])
            link_ids = list(link.get("evidence_link_ids") or [])
            if linked and link.get("verdict") not in SUPPORTING_VERDICTS:
                add_error(errors, f"{link.get('claim_id')}: linked_claim_ids exists without a supporting verdict")
            if linked and not link_ids:
                add_error(errors, f"{link.get('claim_id')}: supporting claim link has no evidence_link_ids")
            checks = link.get("compatibility_checks") or {}
            if linked and not all(checks.get(field) is True for field in (
                "candidate_identity", "required_domain", "claim_directness", "explicit_finding"
            )):
                add_error(errors, f"{link.get('claim_id')}: supporting evidence link failed strict compatibility checks")
        claim_id = str(link.get("claim_id") or "")
        claim_type = link.get("claim_type")
        domain = link.get("evidence_domain")
        relevance = link.get("claim_relevance")
        identity = link.get("identity_tier")
        verdict = link.get("verdict")
        literature_confidence = as_float(link.get("confidence_in_literature_verdict"), None)
        evidence_text = " ".join(str(link.get(field) or "") for field in (
            "exact_evidence_text",
            "source_title",
            "reason_code",
            "claim_id",
        ))
        if identity == "tool_component_only" and claim_type in HOST_THERAPY_CLAIM_TYPES and verdict in SUPPORTING_VERDICTS:
            add_error(errors, f"{claim_id}: tool_component_only source supports a ranking-critical claim")
        if is_packaging_rna_or_nanoparticle_tool_text(evidence_text) and claim_type in {"therapeutic_interpretation", "host_evidence", "ranking_claim"} and verdict in SUPPORTING_VERDICTS:
            add_error(errors, f"{claim_id}: phi29 pRNA/nanoparticle or equivalent packaging-RNA tool paper is used as direct therapeutic/host/ranking evidence")
        if re.search(r"\b(weaken|weakens|weakened|contradict|contradicts|contradicted)\b", evidence_text, flags=re.I) and verdict in {"supports", "partially_supported"}:
            add_error(errors, f"{claim_id}: rationale says weakens/contradicts but verdict is {verdict}")
        if verdict == FULL_SUPPORT_VERDICT:
            # A single directly judged paper can be real resolving evidence
            # without by itself delivering customer-grade (0.90) confidence.
            # Reserve that threshold for claims explicitly published as
            # customer-grade; score aggregation combines only the measured
            # consumed-link confidences.
            if (
                link.get("customer_grade_claim") is True
                and (literature_confidence is None or literature_confidence < CUSTOMER_GRADE_THRESHOLD)
            ):
                add_error(errors, f"{claim_id}: supported verdict requires confidence_in_literature_verdict >= {CUSTOMER_GRADE_THRESHOLD}")
            if not exact_identity(identity):
                add_error(errors, f"{claim_id}: supported verdict requires exact-candidate or exact-accession identity")
            if not claim_domain_matches(claim_type, domain):
                add_error(errors, f"{claim_id}: supported verdict evidence domain {domain} does not match claim domain for {claim_type}")
            if relevance != "direct":
                add_error(errors, f"{claim_id}: supported verdict requires direct claim relevance, not {relevance}")
            if identity in WEAK_IDENTITY_TIERS or norm_token(link.get("reason_code")) in CONTEXT_OR_WEAK_REASON_CODES:
                add_error(errors, f"{claim_id}: supported verdict cannot use context-only, family-level, tool/component-only, or weakly related evidence")
            record_id = str(link.get("record_id") or "")
            if record_id:
                supported_records.setdefault((claim_id, record_id), 0)
                supported_records[(claim_id, record_id)] += 1
        if claim_type in HOST_THERAPY_CLAIM_TYPES and relevance in DIRECT_RELEVANCE and domain in GENOME_ONLY_DOMAINS:
            add_error(errors, f"{claim_id}: host/therapeutic direct evidence cannot use genome-only domain {domain}")
        if link.get("sample_specific") and relevance in DIRECT_RELEVANCE and not accession_bound_named_candidate_identity(link):
            add_error(errors, f"{claim_id}: sample-specific evidence lacks exact candidate accession identity proof")
        if identity in WEAK_IDENTITY_TIERS and relevance == "direct" and verdict in SUPPORTING_VERDICTS:
            add_error(errors, f"{claim_id}: {identity} source treated as direct exact-candidate evidence")
        if any(term in norm(claim_id) for term in ABSENCE_TERMS) and link.get("customer_grade_claim"):
            screen = provenance.get(claim_id) or link.get("genome_screening_provenance") or {}
            required = ("tool_version", "database_version", "thresholds", "raw_hit_table", "input_genome_hash")
            missing = [field for field in required if not screen.get(field)]
            if missing:
                add_error(errors, f"{claim_id}: customer-grade absence claim missing genome screening provenance: {', '.join(missing)}")
    for (claim_id, record_id), count in supported_records.items():
        if count > 1:
            add_error(errors, f"{claim_id}: supported verdict uses duplicate evidence record {record_id}")


def verify_rejected_evidence_links(rejected_links, errors):
    for link in rejected_links:
        claim_id = str(link.get("claim_id") or "")
        text = " ".join(str(link.get(field) or "") for field in (
            "exact_evidence_text",
            "source_title",
            "rejection_reason",
            "claim_id",
        ))
        if is_packaging_rna_or_nanoparticle_tool_text(text):
            if link.get("identity_tier") not in {"tool_component_only", "family_background"}:
                add_error(errors, f"{claim_id}: packaging-RNA/nanoparticle rejected source must be classified as tool_component_only or family_background")
            if link.get("confidence_contribution") not in {0, 0.0, None}:
                add_error(errors, f"{claim_id}: rejected packaging-RNA/nanoparticle source has nonzero confidence contribution")
            if "tool" not in norm(link.get("rejection_reason")) and "component" not in norm(link.get("rejection_reason")):
                add_error(errors, f"{claim_id}: rejected packaging-RNA/nanoparticle source lacks tool/component rejection reason")


def verify_revalidated_evidence_links(revalidated_links, errors):
    required = {
        "evidence_id",
        "source_id",
        "candidate",
        "claim_id",
        "claim_type",
        "claim_domain",
        "evidence_domain",
        "section_domain",
        "identity_tier",
        "identity_match",
        "claim_relevance",
        "claim_directness",
        "domain_match",
        "proof_strength",
        "evidence_role",
        "verdict",
        "confidence_effect",
        "is_ranking_critical",
        "is_direct_separator",
        "is_context_only",
        "is_tool_component",
        "renderable_in_main_table",
        "rejection_reason",
        "created_by_stage",
        "validated_by_stage",
    }
    if not revalidated_links:
        # A successful zero-result acquisition has no evidence row to
        # revalidate. Its typed backend/action outcome is verified elsewhere.
        return
    for link in revalidated_links:
        missing = [field for field in required if field not in link]
        if missing:
            add_error(errors, f"{link.get('claim_id')}: revalidated evidence link missing {', '.join(missing)}")
        section = norm_token(link.get("section_domain"))
        domain = norm_token(link.get("evidence_domain"))
        renderable = bool(link.get("renderable_in_main_table"))
        rejection_reason = norm(link.get("rejection_reason"))
        allowed_domains = SECTION_DOMAIN_ALLOWLIST.get(section, set())
        if section == "score_reliability" and domain in {"host_range", "therapeutic_efficacy", "production_purity", "tool_component"}:
            add_error(errors, f"{link.get('claim_id')}: score-provenance claim is polluted by {domain} literature link")
        if domain in allowed_domains and (
            "wrong_claim_domain" in rejection_reason
            or f"domain_mismatch:{domain}" in rejection_reason
        ):
            add_error(
                errors,
                f"{link.get('claim_id')}: evidence domain {domain} matches section {section} but is rejected as a domain mismatch",
            )
        if renderable and rejection_reason and rejection_reason != "none":
            add_error(errors, f"{link.get('claim_id')}: renderable revalidated evidence still has rejection_reason")
        if not renderable and not rejection_reason:
            add_error(errors, f"{link.get('claim_id')}: non-renderable revalidated evidence lacks rejection_reason")
        if not renderable and as_float(link.get("confidence_effect")) > 0:
            add_error(errors, f"{link.get('claim_id')}: rejected evidence has positive confidence_effect")
        if renderable and section in {"host_evidence", "therapeutic_readiness"} and domain in GENOME_ONLY_DOMAINS:
            add_error(errors, f"{link.get('claim_id')}: host/therapeutic revalidated link is renderable with genome-only domain {domain}")
        if renderable and section == "pairwise_separator" and not link.get("is_direct_separator"):
            add_error(errors, f"{link.get('claim_id')}: pairwise/exact-order revalidated link is renderable without direct separator status")
        if renderable and link.get("is_context_only"):
            add_error(errors, f"{link.get('claim_id')}: context-only evidence is renderable in main table")
        if renderable and link.get("is_tool_component"):
            add_error(errors, f"{link.get('claim_id')}: tool/component evidence is renderable in main table")


def verify_candidate_identity_contract(contract, report, errors):
    required_tiers = {
        "exact_natural_candidate",
        "exact_engineered_derivative",
        "validated_alias",
        "related_phage",
        "host_bacterium",
        "tool_or_component",
        "unresolved_identity",
    }
    if set(contract.get("identity_tiers") or []) != required_tiers:
        add_error(errors, "candidate_identity_contract.json has incomplete identity tier taxonomy")
    candidates = contract.get("candidates")
    if not isinstance(candidates, list):
        add_error(errors, "candidate_identity_contract.json missing candidates")
        return
    by_candidate = {str(row.get("candidate")): row for row in candidates if row.get("candidate")}
    expected = {
        str(row.get("phage_id"))
        for row in report.get("ranked_phages") or []
        if row.get("phage_id")
    }
    missing = sorted(expected - set(by_candidate))
    if missing:
        add_error(errors, f"candidate identity contract missing ranked candidates: {', '.join(missing)}")
    unexpected = sorted(set(by_candidate) - expected)
    if unexpected:
        add_error(
            errors,
            "candidate identity contract contains non-audited candidates: "
            + ", ".join(unexpected),
        )
    for candidate, row in by_candidate.items():
        for field in (
            "input_name", "canonical_name", "aliases", "accessions",
            "host_metadata", "input_identity_precision", "input_identity_tier",
            "identity_evidence_available", "accession_required_for_every_paper",
            "exact_canonical_name_route", "exact_canonical_name_confidence_cap",
            "engineered_or_recombinant_route", "engineered_or_recombinant_confidence_cap",
            "candidate_identity_confidence", "canonical_reference_accessions",
            "exact_delfi_input_identity_proven", "exact_delfi_input_hash", "validation_mode",
        ):
            if field not in row:
                add_error(errors, f"{candidate}: candidate identity contract missing {field}")
        if not row.get("accessions") and row.get("accession_required_for_every_paper") is not False:
            add_error(errors, f"{candidate}: accession-free input still requires accession proof for every paper")
        expected_precision = "exact_accession" if row.get("accessions") else "exact_canonical_name"
        if row.get("input_identity_precision") != expected_precision:
            add_error(errors, f"{candidate}: input identity precision contradicts available accession data")
        expected_tier = "exact_natural_candidate" if row.get("accessions") else "validated_alias"
        if row.get("input_identity_tier") != expected_tier:
            add_error(errors, f"{candidate}: canonical input identity tier contradicts available accession data")
        if row.get("validation_mode") != "external_scientific_consistency":
            add_error(errors, f"{candidate}: identity contract is not in external scientific-consistency mode")
        identity_confidence = as_float(row.get("candidate_identity_confidence"))
        if identity_confidence < 0 or identity_confidence > 1:
            add_error(errors, f"{candidate}: candidate identity confidence is outside [0, 1]")
        if not isinstance(row.get("canonical_reference_accessions"), list):
            add_error(errors, f"{candidate}: canonical reference accessions must be a list")
        if not isinstance(row.get("exact_delfi_input_identity_proven"), bool):
            add_error(errors, f"{candidate}: exact DELFI input identity proof flag must be boolean")
        if row.get("exact_delfi_input_identity_proven") is False and row.get("exact_delfi_input_hash"):
            add_error(errors, f"{candidate}: input hash is present while exact DELFI input identity is unproven")
        if row.get("exact_delfi_input_identity_proven") is True and not (
            row.get("accessions") or row.get("exact_delfi_input_hash")
        ):
            add_error(errors, f"{candidate}: exact DELFI input proof lacks an input accession or hash")
        if row.get("exact_canonical_name_route") not in {
            "direct_candidate_or_manual_review",
            "manual_review",
            "canonical_reference_database_retrieval_with_isolate_scope_limit",
        }:
            add_error(errors, f"{candidate}: canonical-name evidence has no valid direct/manual-review route")
        cap = as_float(row.get("exact_canonical_name_confidence_cap"))
        if cap <= 0 or cap > 0.75:
            add_error(errors, f"{candidate}: canonical-name confidence cap must be positive and no greater than 0.75")
        if "derivative" not in norm(row.get("engineered_or_recombinant_route")):
            add_error(errors, f"{candidate}: engineered/recombinant evidence is not routed as derivative evidence")
    if without_canonical_metadata(report.get("candidate_identity_contract")) != without_canonical_metadata(contract):
        add_error(errors, "report candidate_identity_contract contradicts candidate_identity_contract.json")


def independent_sequence_screen_capability_boundary(ledger_row):
    """Return true only for the explicit no-inference sequence-screen stop.

    An annotation lookup is not evidence that a safety marker is absent.  It
    may, however, establish that the next required capability is an
    independently configured sequence screen.  The strict verifier may accept
    that as a terminal *unresolved* route, never as validation of the score.
    """
    for query in ledger_row.get("queries_attempted") or []:
        if query.get("action_type") != "authoritative_database_lookup":
            continue
        for item in query.get("action_result_trace") or []:
            if not isinstance(item, dict):
                continue
            if (
                item.get("action_type") == "independent_sequence_screen"
                and item.get("result_status") == "capability_blocker"
                and item.get("terminal_reason")
                == "blocked_missing_sequence_screen_capability"
                and item.get("safety_conclusion")
                == "not_inferred_without_completed_independent_screen"
            ):
                return True
            if (
                item.get("action_type")
                == "independent_genomic_marker_screen"
                and item.get("result_status") == "capability_blocker"
                and item.get("terminal_reason")
                == "blocked_missing_lysogeny_screen_capability"
                and item.get("safety_conclusion")
                == "not_inferred_without_completed_independent_lysogeny_screen"
            ):
                return True
            # Compatibility with runs saved before the capability blocker was
            # given its own explicit terminal class.
            if (
                item.get("terminal_reason") == "terminal_evidence_insufficient"
                and item.get("terminal_detail") == "independent_sequence_screen_executor_not_configured"
                and item.get("safety_conclusion") == "not_inferred_from_annotation_absence"
            ):
                return True
    return False


def verify_claim_execution_states(state_artifact, report, markdown_text, errors):
    allowed = {
        "not_planned", "planned", "attempted", "succeeded", "exhausted",
        "skipped", "failed", "pending_replan", "deferred",
    }
    attempted_states = {"attempted", "succeeded", "exhausted", "failed"}
    route_fields = ("literature_state", "provenance_state", "pairwise_state")
    route_names = ("literature", "provenance", "pairwise")
    required_route_object_fields = {
        "route_name", "requested", "planned", "executed", "succeeded",
        "target_achieved", "terminal_state", "stop_reason", "evidence_ids",
    }
    # A pending required route keeps the aggregate claim open even when a
    # supplemental route has already reached a below-target terminal state.
    aggregate_precedence = (
        "failed", "pending_replan", "deferred", "planned", "attempted",
        "succeeded", "exhausted", "skipped", "not_planned",
    )
    rows = state_artifact.get("claims")
    if not isinstance(rows, list):
        add_error(errors, "claim_execution_states.json missing claims")
        return
    by_claim = {}
    for row in rows:
        claim_id = row.get("claim_id")
        state = row.get("claim_execution_state")
        if not claim_id or state not in allowed:
            add_error(errors, f"{claim_id}: invalid canonical claim_execution_state {state}")
            continue
        if claim_id in by_claim:
            add_error(errors, f"{claim_id}: duplicate canonical claim_execution_state")
        by_claim[claim_id] = row
        route_states = row.get("claim_route_state")
        if not isinstance(route_states, dict):
            add_error(errors, f"{claim_id}: missing canonical claim_route_state")
            route_states = {}
        for field in route_fields:
            if route_states.get(field) not in allowed:
                add_error(errors, f"{claim_id}: invalid {field} {route_states.get(field)}")
        canonical_routes = row.get("routes")
        if not isinstance(canonical_routes, dict):
            add_error(errors, f"{claim_id}: missing authoritative claim x route objects")
            canonical_routes = {}
        for route_name, state_field in zip(route_names, route_fields):
            route_object = canonical_routes.get(route_name)
            if not isinstance(route_object, dict):
                add_error(errors, f"{claim_id}: missing canonical {route_name} route object")
                continue
            missing_fields = required_route_object_fields - set(route_object)
            if missing_fields:
                add_error(errors, f"{claim_id}: {route_name} route missing {', '.join(sorted(missing_fields))}")
            for field in ("requested", "planned", "executed", "succeeded", "target_achieved"):
                if not isinstance(route_object.get(field), bool):
                    add_error(errors, f"{claim_id}: {route_name} route {field} is not boolean")
            if route_object.get("route_name") != route_name:
                add_error(errors, f"{claim_id}: canonical route name mismatch for {route_name}")
            if route_object.get("terminal_state") not in allowed:
                add_error(errors, f"{claim_id}: {route_name} route has invalid terminal_state")
            if route_states.get(state_field) != route_object.get("terminal_state"):
                add_error(errors, f"{claim_id}: compatibility {state_field} contradicts canonical route object")
            if route_object.get("executed") and route_object.get("terminal_state") == "skipped":
                add_error(errors, f"{claim_id}: {route_name} route is both skipped and executed")
            if route_object.get("succeeded") and not route_object.get("executed"):
                add_error(errors, f"{claim_id}: {route_name} route succeeded without execution")
            if route_object.get("target_achieved") and not route_object.get("succeeded"):
                add_error(errors, f"{claim_id}: {route_name} route achieved target without success")
            if not isinstance(route_object.get("evidence_ids"), list):
                add_error(errors, f"{claim_id}: {route_name} route evidence_ids is not a list")
        expected_aggregate = next(
            (candidate for candidate in aggregate_precedence if candidate in set(route_states.values())),
            "not_planned",
        )
        if state != expected_aggregate:
            add_error(errors, f"{claim_id}: aggregate claim_execution_state contradicts claim_route_state")
        attempted = bool(row.get("execution_attempted"))
        skipped = bool(row.get("skipped"))
        if attempted and skipped:
            add_error(errors, f"{claim_id}: claim is both attempted and skipped")
        any_route_attempted = any(
            (canonical_routes.get(route_name) or {}).get("executed") is True
            for route_name in route_names
        )
        if attempted != any_route_attempted:
            add_error(errors, f"{claim_id}: execution_attempted contradicts canonical state {state}")
        if skipped != (state in {"skipped", "deferred"}):
            add_error(errors, f"{claim_id}: skipped flag contradicts canonical state {state}")

    ledger_by_claim = {row.get("claim_id"): row for row in ledger(report) if row.get("claim_id")}
    route_by_claim = {row.get("claim_id"): row for row in report.get("unsupported_claim_routes") or [] if row.get("claim_id")}
    for claim_id, ledger_row in ledger_by_claim.items():
        state_row = by_claim.get(claim_id)
        if not state_row:
            add_error(errors, f"{claim_id}: ledger claim missing canonical claim_execution_state")
            continue
        if ledger_row.get("claim_execution_state") != state_row.get("claim_execution_state"):
            add_error(errors, f"{claim_id}: ledger contradicts canonical claim_execution_state")
        if ledger_row.get("claim_route_state") != state_row.get("claim_route_state"):
            add_error(errors, f"{claim_id}: ledger contradicts canonical claim_route_state")
        if ledger_row.get("routes") != state_row.get("routes"):
            add_error(errors, f"{claim_id}: ledger contradicts authoritative claim x route objects")
        if str(ledger_row.get("improvement_status") or "").startswith("skipped_") and state_row.get("execution_attempted"):
            add_error(errors, f"{claim_id}: improvement_status is skipped while canonical state is attempted")
        if (
            "exact order" in norm(claim_id)
            and str(ledger_row.get("improvement_status") or "").startswith("skipped_")
            and (state_row.get("claim_route_state") or {}).get("pairwise_state") in attempted_states
        ):
            add_error(errors, f"{claim_id}: exact-order pairwise route is both skipped_not_targeted and attempted/exhausted")
        route = route_by_claim.get(claim_id)
        if route and route.get("claim_execution_state") != state_row.get("claim_execution_state"):
            add_error(errors, f"{claim_id}: Active Evidence Route contradicts canonical claim_execution_state")
        if route and route.get("claim_route_state") != state_row.get("claim_route_state"):
            add_error(errors, f"{claim_id}: Active Evidence Route contradicts canonical claim_route_state")
        if route and route.get("routes") != state_row.get("routes"):
            add_error(errors, f"{claim_id}: Active Evidence Route contradicts authoritative claim x route objects")

    seen_plan_tasks = set()
    for plan_row in report.get("product_evidence_acquisition_plan") or []:
        claim_id = plan_row.get("claim_id")
        route_name = plan_row.get("route_name")
        plan_key = (
            plan_row.get("candidate_id"),
            plan_row.get("leaf_claim_id"),
            plan_row.get("action"),
            plan_row.get("normalized_query"),
        )
        if plan_key in seen_plan_tasks:
            add_error(errors, f"{claim_id}: duplicate acquisition plan task {plan_key}")
        seen_plan_tasks.add(plan_key)
        claim_text = norm(claim_id)
        if "score reliability" in claim_text:
            if route_name == "literature":
                external_types = {
                    "external_lifestyle_lysogeny_transduction_audit",
                    "external_transduction_safety_audit",
                    "external_amr_virulence_toxin_audit",
                }
                planned_types = {
                    item.get("evidence_type")
                    for item in plan_row.get("next_evidence_needed") or []
                    if isinstance(item, dict)
                }
                if not planned_types.intersection(external_types):
                    add_error(errors, f"{claim_id}: score-reliability literature plan lacks explicit external claim route")
            elif route_name != "provenance":
                add_error(errors, f"{claim_id}: score-reliability plan has invalid route {route_name}")
        if (
            ("host evidence" in claim_text or "therapeutic readiness" in claim_text)
            and route_name == "literature"
            and plan_row.get("ranking_critical") is not True
            and plan_row.get("optional_separator") is not True
        ):
            add_error(errors, f"{claim_id}: optional host/therapeutic route is mislabeled ranking-critical")
        state_row = by_claim.get(claim_id)
        if not state_row:
            add_error(errors, f"{claim_id}: acquisition plan lacks canonical claim x route state")
            continue
        if state_row and route_name in route_names:
            if plan_row.get("canonical_route_state") != (state_row.get("routes") or {}).get(route_name):
                add_error(errors, f"{claim_id}: acquisition plan contradicts canonical {route_name} route")

    attempted_ids = sorted(
        claim_id for claim_id, row in by_claim.items()
        if any(
            (row.get("routes") or {}).get(route_name, {}).get("executed") is True
            for route_name in ("literature", "provenance")
        )
    )
    if int(summary(report).get("claims_targeted") or 0) != len(attempted_ids):
        add_error(errors, "claims_targeted does not equal unique attempted claim IDs")
    if sorted(summary(report).get("attempted_claim_ids") or []) != attempted_ids:
        add_error(errors, "attempted_claim_ids contradict canonical claim execution states")
    if sorted(state_artifact.get("unique_attempted_claim_ids") or []) != attempted_ids:
        add_error(errors, "claim_execution_states unique_attempted_claim_ids contradict route states")
    recomputed_counts = {state: 0 for state in sorted(allowed)}
    recomputed_route_counts = {
        field: {state: 0 for state in sorted(allowed)}
        for field in route_fields
    }
    for row in by_claim.values():
        recomputed_counts[row.get("claim_execution_state")] += 1
        for route_name, state_field in zip(route_names, route_fields):
            terminal_state = (row.get("routes") or {}).get(route_name, {}).get("terminal_state")
            if terminal_state in allowed:
                recomputed_route_counts[state_field][terminal_state] += 1
    if state_artifact.get("counts") != recomputed_counts:
        add_error(errors, "claim_execution_states counts do not reconstruct from terminal route records")
    if state_artifact.get("route_state_counts") != recomputed_route_counts:
        add_error(errors, "claim_execution_states route_state_counts do not reconstruct from terminal route records")
    for summary_field, state_name in (
        ("claims_skipped", "skipped"), ("claims_exhausted", "exhausted"), ("claims_failed", "failed"),
    ):
        if int(summary(report).get(summary_field) or 0) != recomputed_counts[state_name]:
            add_error(errors, f"report {summary_field} does not reconstruct from canonical terminal records")
    if without_canonical_metadata(report.get("claim_execution_states")) != without_canonical_metadata(state_artifact):
        add_error(errors, "report claim_execution_states contradicts claim_execution_states.json")
    if rows and not genomic_safety_only_report(report):
        for label in ("Execution state", "Literature state", "Provenance state", "Pairwise state"):
            if label not in markdown_text:
                add_error(errors, f"Markdown Active Evidence Routes does not render canonical {label}")


def _budget_actual_ids(record):
    logical_ids = {record.get("logical_query_id")} if record.get("executed") and record.get("logical_query_id") else set()
    backend_ids = set()
    if record.get("executed"):
        for request in record.get("backend_requests") or []:
            backend_id = request.get("backend_request_id") or request.get("backend_call_id")
            if backend_id:
                backend_ids.add(backend_id)
    return logical_ids, backend_ids


def _budget_base_or_extension(base_slots, extension_slots):
    if base_slots and extension_slots:
        return "base_and_extension"
    if extension_slots:
        return "extension"
    if base_slots:
        return "base"
    return "none"


def _expected_budget_entry(
    claim_or_leaf_id,
    parent_claim_id,
    budget_scope,
    base_slots,
    extension_slots,
    logical_ids,
    backend_ids,
    max_fanout,
):
    base_slots = int(base_slots or 0)
    extension_slots = int(extension_slots or 0)
    max_logical = base_slots + extension_slots
    max_backend = max_logical * max_fanout
    logical_ids = sorted(set(item for item in logical_ids if item))
    backend_ids = sorted(set(item for item in backend_ids if item))
    reasons = []
    if len(logical_ids) > max_logical:
        reasons.append("logical_queries_exceed_granted_slots")
    if len(backend_ids) > max_backend:
        reasons.append("backend_requests_exceed_granted_capacity")
    if len(backend_ids) > len(logical_ids) * max_fanout:
        reasons.append("backend_fanout_exceeds_per_logical_query")
    return {
        "claim_or_leaf_id": claim_or_leaf_id,
        "parent_claim_id": parent_claim_id,
        "budget_scope": budget_scope,
        "base_slots_granted": base_slots,
        "extension_slots_granted": extension_slots,
        "base_or_extension": _budget_base_or_extension(base_slots, extension_slots),
        "logical_queries_executed": len(logical_ids),
        "backend_requests_executed": len(backend_ids),
        "max_logical_queries": max_logical,
        "max_backend_fanout_per_logical_query": max_fanout,
        "max_backend_requests": max_backend,
        "maximum_backend_requests": max_backend,
        "within_budget": not reasons,
        "violation_reasons": reasons,
        "logical_query_ids": logical_ids,
        "backend_request_ids": backend_ids,
    }


def verify_canonical_budget_ledger(accounting, report, errors):
    """Reconstruct budget scope/capacity from canonical slots and typed IDs."""
    strict_typed_contract = bool(report.get("canonical_state_hash"))
    ledger = accounting.get("budget_ledger")
    if ledger is None and not strict_typed_contract:
        return None
    if not isinstance(ledger, list):
        add_error(errors, "query accounting missing canonical budget_ledger")
        return None
    max_fanout = int(accounting.get("max_backend_calls_per_logical_query") or 0)
    if max_fanout != 2:
        add_error(errors, "canonical budget ledger must use max_backend_fanout_per_logical_query=2")
    records = accounting.get("logical_query_records") or []
    slots = accounting.get("query_slot_records") or []
    leaves = {}
    for record in records:
        leaf_id = record.get("leaf_claim_id") or record.get("primary_leaf_claim_id") or record.get("claim_id")
        if not leaf_id:
            continue
        metadata = leaves.setdefault(leaf_id, {
            "parent_claim_id": record.get("claim_id") or leaf_id,
            "candidate_id": record.get("candidate_id") or record.get("claim_id") or leaf_id,
            "base_slots": 0,
            "extension_slots": 0,
            "logical_ids": set(),
            "backend_ids": set(),
        })
        if record.get("state") in {"skipped", "failed"}:
            continue
        logical_ids, backend_ids = _budget_actual_ids(record)
        metadata["logical_ids"].update(logical_ids)
        metadata["backend_ids"].update(backend_ids)
    materialized_slot_leaves = set()
    for slot in slots:
        leaf_id = slot.get("leaf_claim_id") or slot.get("primary_leaf_claim_id") or slot.get("claim_id")
        if not leaf_id:
            continue
        materialized_slot_leaves.add(leaf_id)
        metadata = leaves.setdefault(leaf_id, {
            "parent_claim_id": slot.get("claim_id") or leaf_id,
            "candidate_id": slot.get("candidate_id") or slot.get("claim_id") or leaf_id,
            "base_slots": 0,
            "extension_slots": 0,
            "logical_ids": set(),
            "backend_ids": set(),
        })
        if slot.get("state") in {"generated", "executed"}:
            if slot.get("budget_source") == "adaptive_extension":
                metadata["extension_slots"] += 1
            else:
                metadata["base_slots"] += 1
    for metadata in leaves.values():
        if not metadata["base_slots"] and not metadata["extension_slots"]:
            # Compatibility for typed fixture records that predate slot materialization.
            metadata["base_slots"] = len(metadata["logical_ids"])

    # A skipped planner slot is a visible zero-capacity route entry, not a
    # granted budget. Keep it only when the canonical slot writer materialized
    # the leaf, so the verifier can distinguish an explicit block from a
    # missing/legacy budget row.
    leaves = {
        leaf_id: metadata
        for leaf_id, metadata in leaves.items()
        if metadata["base_slots"]
        or metadata["extension_slots"]
        or metadata["logical_ids"]
        or metadata["backend_ids"]
        or leaf_id in materialized_slot_leaves
    }

    expected = {}
    aggregate_children = {}
    for leaf_id, metadata in sorted(leaves.items()):
        entry = _expected_budget_entry(
            leaf_id,
            metadata["parent_claim_id"],
            "leaf_claim",
            metadata["base_slots"],
            metadata["extension_slots"],
            metadata["logical_ids"],
            metadata["backend_ids"],
            max_fanout,
        )
        entry["candidate_id"] = metadata["candidate_id"]
        expected[("leaf_claim", leaf_id)] = entry
        aggregate_children.setdefault((metadata["candidate_id"], metadata["parent_claim_id"]), []).append(entry)
    for (candidate_id, parent_claim_id), children in sorted(aggregate_children.items()):
        if len(children) < 2:
            continue
        entry = _expected_budget_entry(
            parent_claim_id,
            parent_claim_id,
            "candidate_aggregate",
            sum(child["base_slots_granted"] for child in children),
            sum(child["extension_slots_granted"] for child in children),
            [item for child in children for item in child["logical_query_ids"]],
            [item for child in children for item in child["backend_request_ids"]],
            max_fanout,
        )
        entry["candidate_id"] = candidate_id
        entry["child_leaf_claim_ids"] = [child["claim_or_leaf_id"] for child in children]
        expected[("candidate_aggregate", parent_claim_id)] = entry

    actual = {}
    required_fields = (
        "claim_or_leaf_id", "parent_claim_id", "budget_scope",
        "base_slots_granted", "extension_slots_granted", "base_or_extension",
        "logical_queries_executed", "backend_requests_executed",
        "max_logical_queries", "max_backend_fanout_per_logical_query",
        "max_backend_requests", "maximum_backend_requests", "within_budget",
        "violation_reasons",
    )
    for entry in ledger:
        key = (entry.get("budget_scope"), entry.get("claim_or_leaf_id"))
        if key in actual:
            add_error(errors, f"duplicate canonical budget ledger entry {key}")
        actual[key] = entry
        for field in required_fields:
            if field not in entry:
                add_error(errors, f"canonical budget ledger entry {key} is missing {field}")
    for key in sorted(set(expected) | set(actual), key=str):
        expected_entry = expected.get(key)
        actual_entry = actual.get(key)
        if expected_entry is None:
            add_error(errors, f"canonical budget ledger contains unexpected entry {key}")
            continue
        if actual_entry is None:
            add_error(errors, f"canonical budget ledger is missing entry {key}")
            continue
        for field in required_fields + ("logical_query_ids", "backend_request_ids"):
            if field in expected_entry and actual_entry.get(field) != expected_entry[field]:
                add_error(errors, f"canonical budget ledger entry {key} has stale {field}")
        if actual_entry.get("candidate_id") != expected_entry.get("candidate_id"):
            add_error(errors, f"canonical budget entry {key} has stale candidate_id")
        if key[0] == "candidate_aggregate":
            if actual_entry.get("child_leaf_claim_ids") != expected_entry.get("child_leaf_claim_ids"):
                add_error(errors, f"candidate aggregate {key[1]} does not list its canonical child leaves")
    expected_violations = sum(1 for entry in expected.values() if entry.get("within_budget") is False)
    actual_violations = sum(1 for entry in ledger if entry.get("within_budget") is False)
    if actual_violations != expected_violations:
        add_error(errors, "canonical budget ledger within_budget values do not reconstruct violation count")
    reported_violations = accounting.get("query_budget_violation_count")
    if reported_violations is None:
        add_error(errors, "query accounting missing query_budget_violation_count")
    elif int(reported_violations) != actual_violations:
        add_error(errors, "query_budget_violation_count does not equal false canonical ledger entries")
    if "budget_violation_count" in accounting and int(accounting.get("budget_violation_count") or 0) != actual_violations:
        add_error(errors, "legacy budget_violation_count is not an exact canonical-ledger alias")
    return actual_violations


def verify_query_budget_accounting(accounting, report, errors):
    strict_typed_contract = bool(report.get("canonical_state_hash"))
    canonical_violation_count = verify_canonical_budget_ledger(accounting, report, errors)
    max_logical = int(accounting.get("max_logical_queries_per_claim_per_iteration") or 0)
    max_backends_per_logical = int(accounting.get("max_backend_calls_per_logical_query") or 0)
    if max_backends_per_logical != 2:
        add_error(errors, "query budget must define at most two backend calls per logical query")
    logical_ids = set()
    backend_ids = set()
    canonical_records = accounting.get("logical_query_records")
    if not isinstance(canonical_records, list):
        add_error(errors, "query accounting missing canonical logical_query_records")
        canonical_records = []
    record_by_key = {}
    backend_binding_by_id = {}
    for record in canonical_records:
        required = (
            "logical_query_id", "claim_id", "iteration", "query_text",
            "normalized_query_text", "planned", "executed", "backend_requests",
        )
        if any(field not in record for field in required):
            add_error(errors, "canonical logical-query record is missing required fields")
            continue
        if strict_typed_contract:
            if not record.get("run_id"):
                add_error(errors, "canonical logical-query record is missing run_id")
            if record.get("scope") not in {"current_run", "reused_history"}:
                add_error(errors, "canonical logical-query record has invalid scope")
            if record.get("state") not in {"planned", "generated", "executed", "skipped", "failed"}:
                add_error(errors, "canonical logical-query record has invalid state")
        key = (
            record.get("claim_id"),
            int(record.get("iteration") or 0),
            record.get("logical_query_id"),
            record.get("scope"),
            record.get("run_id"),
        )
        if key in record_by_key:
            add_error(errors, "duplicate canonical logical-query record")
        record_by_key[key] = record
        if record.get("executed") and not record.get("planned"):
            add_error(errors, "executed logical query is not marked planned")
        if norm(record.get("query_text")) != norm(record.get("normalized_query_text")):
            add_error(errors, "canonical logical-query normalized text does not reconcile")
        if not isinstance(record.get("backend_requests"), list):
            add_error(errors, "canonical logical-query backend requests must be a list")
        if strict_typed_contract:
            if not record.get("slot_id"):
                add_error(errors, "canonical logical-query record is missing typed slot_id")
            if not record.get("leaf_claim_id"):
                add_error(errors, "canonical logical-query record is missing leaf_claim_id")
            for field in (
                "primary_leaf_claim_id", "candidate_id", "required_domain", "strategy_class",
                "normalized_query_hash", "leaf_registry_key", "required_evidence_source_types",
                "source_types_attempted", "target_reachable_under_current_plan",
            ):
                if not record.get(field):
                    add_error(errors, f"canonical logical-query record is missing {field}")
            for field in (
                "action_type", "proposal_source", "state", "backend_request_ids",
                "action_result_trace", "route_type",
            ):
                if field not in record or record.get(field) in (None, ""):
                    add_error(errors, f"canonical logical-query record is missing {field}")
            if (
                record.get("state") in {"generated", "executed"}
                and record.get("normalized_query") in (None, "")
            ):
                add_error(errors, "canonical logical-query record is missing normalized_query")
            if not isinstance(record.get("backend_request_ids"), list):
                add_error(errors, "canonical logical-query backend_request_ids must be a list")
            if not isinstance(record.get("action_result_trace"), list) or not record.get("action_result_trace"):
                add_error(errors, "canonical logical-query action_result_trace must be a non-empty list")
            if record.get("route_type") not in {
                "external_literature_route", "external_database_route",
                "external_experimental_route", "internal_provenance_route",
                "manual_review_route",
            }:
                add_error(errors, "canonical logical-query record has invalid route_type")
            if record.get("state") in {"skipped", "failed"} and not record.get("state_reason_trace"):
                add_error(errors, "skipped/failed canonical logical-query record lacks state_reason_trace")
            for request in record.get("backend_requests") or []:
                backend_id = request.get("backend_request_id")
                if not backend_id:
                    add_error(errors, "canonical backend request is missing backend_request_id")
                    continue
                binding = (
                    request.get("logical_query_id"),
                    request.get("slot_id") or record.get("slot_id"),
                    request.get("leaf_claim_id") or record.get("leaf_claim_id"),
                )
                previous = backend_binding_by_id.setdefault(backend_id, binding)
                if previous != binding:
                    add_error(errors, f"backend request {backend_id} belongs to multiple logical queries, slots, or leaves")
    seen_claim_iterations = set()
    violations = 0
    query_variants = set()
    rows_by_claim_iteration = {}
    lineage = accounting.get("canonical_record_ledger")
    if strict_typed_contract:
        if not isinstance(lineage, list):
            add_error(errors, "query accounting missing canonical_record_ledger")
            lineage = []
        raw_count = len(lineage)
        unique_count = len({
            (
                row.get("candidate_id"),
                row.get("leaf_claim_id") or row.get("claim_id"),
                row.get("canonical_record_id"),
            )
            for row in lineage
            if row.get("canonical_record_id")
        })
        duplicate_count = sum(1 for row in lineage if row.get("is_duplicate_occurrence") is True)
        if int(accounting.get("raw_records_returned") or 0) != raw_count:
            add_error(errors, "canonical raw record count does not reconcile to canonical_record_ledger")
        if int(accounting.get("canonical_unique_records") or 0) != unique_count:
            add_error(errors, "canonical unique record count does not reconcile to canonical_record_ledger")
        if int(accounting.get("duplicate_occurrences") or 0) != duplicate_count:
            add_error(errors, "canonical duplicate occurrence count does not reconcile to canonical_record_ledger")
        for row in lineage:
            for field in ("run_id", "origin", "logical_query_id", "backend_request_id", "canonical_record_id"):
                if not row.get(field):
                    add_error(errors, f"canonical record occurrence missing {field}")
            if row.get("origin") not in {"current_fetch", "reused_history"}:
                add_error(errors, "canonical record occurrence has invalid origin")
        if abs(float(accounting.get("duplicate_rate") or 0.0) - (duplicate_count / raw_count if raw_count else 0.0)) > 1e-9:
            add_error(errors, "canonical duplicate rate does not reconcile to canonical_record_ledger")
    for row in accounting.get("iterations") or []:
        key = (row.get("claim_id"), int(row.get("iteration_number") or 0))
        if key in seen_claim_iterations:
            add_error(errors, f"{row.get('claim_id')}: duplicate query-budget iteration row")
        seen_claim_iterations.add(key)
        logical_count = int(row.get("logical_query_count") or 0)
        backend_count = int(row.get("backend_call_count") or 0)
        row_max_logical = int(row.get("max_logical_queries_per_claim_per_iteration") or max_logical)
        row_max_backend = int(row.get("max_backend_calls_per_claim_per_iteration") or row_max_logical * max_backends_per_logical)
        row_logical_ids = row.get("logical_query_ids") or []
        row_backend_ids = row.get("backend_call_ids") or []
        typed_backend_ids = row.get("backend_request_ids") or row_backend_ids
        backend_requests = row.get("backend_requests")
        if not isinstance(backend_requests, list):
            add_error(errors, f"{row.get('claim_id')}: query accounting missing backend-to-logical mapping")
            backend_requests = []
        if logical_count != len(set(row_logical_ids)):
            add_error(errors, f"{row.get('claim_id')}: logical query count does not reconcile to logical query IDs")
        if backend_count != len(set(row_backend_ids)):
            add_error(errors, f"{row.get('claim_id')}: backend call count does not reconcile to backend call IDs")
        if {item.get("backend_call_id") for item in backend_requests} != set(row_backend_ids):
            add_error(errors, f"{row.get('claim_id')}: backend request mapping does not reconcile to backend IDs")
        if strict_typed_contract:
            if not isinstance(row.get("query_slot_ids"), list):
                add_error(errors, f"{row.get('claim_id')}: typed query accounting missing query_slot_ids")
            if not isinstance(row.get("logical_query_ids"), list):
                add_error(errors, f"{row.get('claim_id')}: typed query accounting missing logical_query_ids")
            if not isinstance(row.get("backend_request_ids"), list):
                add_error(errors, f"{row.get('claim_id')}: typed query accounting missing backend_request_ids")
            if set(typed_backend_ids) != set(row_backend_ids):
                add_error(errors, f"{row.get('claim_id')}: backend_request_ids do not reconcile to backend IDs")
            record_slot_ids = {
                record.get("slot_id") for record in canonical_records
                if record.get("claim_id") == row.get("claim_id")
                and int(record.get("iteration") or 0) == int(row.get("iteration_number") or 0)
                and record.get("executed")
            }
            if set(row.get("query_slot_ids") or []) != record_slot_ids:
                add_error(errors, f"{row.get('claim_id')}: query_slot_ids do not reconcile to logical-query records")
        if any(item.get("logical_query_id") not in set(row_logical_ids) for item in backend_requests):
            add_error(errors, f"{row.get('claim_id')}: backend request is not linked to a logical query")
        backend_strategy_pairs = [
            (item.get("logical_query_id"), norm(item.get("backend")))
            for item in backend_requests
        ]
        if len(backend_strategy_pairs) != len(set(backend_strategy_pairs)):
            add_error(errors, f"{row.get('claim_id')}: duplicate backend request counted for one logical strategy")
        if row_max_logical and logical_count > row_max_logical:
            add_error(errors, f"{row.get('claim_id')}: claim query count exceeds max_queries_per_iteration")
        if backend_count > logical_count * max_backends_per_logical or backend_count > row_max_backend:
            add_error(errors, f"{row.get('claim_id')}: backend calls exceed logical-query fan-out budget")
        within = (not row_max_logical or logical_count <= row_max_logical) and backend_count <= logical_count * max_backends_per_logical and backend_count <= row_max_backend
        if row.get("within_budget") is not within:
            add_error(errors, f"{row.get('claim_id')}: within_budget flag is incorrect")
        violations += int(not within)
        query_variants.update(norm(query) for query in row.get("logical_queries") or [] if query)
        rows_by_claim_iteration[key] = row
        logical_ids.update(f"{key}|{value}" for value in row_logical_ids)
        backend_ids.update(row_backend_ids)
        row_record_ids = {
            record.get("logical_query_id")
            for record in record_by_key.values()
            if record.get("claim_id") == key[0]
            and int(record.get("iteration") or 0) == key[1]
            and record.get("scope") == "current_run"
            and record.get("executed")
        }
        if set(row_logical_ids) != row_record_ids:
            add_error(errors, f"{row.get('claim_id')}: iteration row contradicts canonical logical-query records")
    for (claim_id, iteration), row in rows_by_claim_iteration.items():
        if iteration <= 1:
            continue
        prior = rows_by_claim_iteration.get((claim_id, iteration - 1))
        if not row.get("query_diff_reason") or not row.get("refinement_trigger"):
            add_error(errors, f"{claim_id}: iteration {iteration} lacks query_diff_reason/refinement_trigger")
        if prior and {
            norm(query) for query in row.get("logical_queries") or []
        } == {
            norm(query) for query in prior.get("logical_queries") or []
        }:
            add_error(errors, f"{claim_id}: iteration {iteration} does not materially differ from iteration {iteration - 1}")
    if int(accounting.get("total_iterations") or 0) != len(seen_claim_iterations):
        add_error(errors, "query budget total_iterations does not reconcile")
    if int(accounting.get("total_logical_queries") or 0) != len(logical_ids):
        add_error(errors, "query budget total_logical_queries does not reconcile")
    if int(accounting.get("total_backend_calls") or 0) != len(backend_ids):
        add_error(errors, "query budget total_backend_calls does not reconcile")
    current_records = [record for record in record_by_key.values() if record.get("scope") == "current_run"]
    reused_records = [record for record in record_by_key.values() if record.get("scope") == "reused_history"]
    planned_records = [
        record for record in current_records
        if record.get("state") in {"generated", "executed"} and record.get("planned")
    ]
    executed_records = [record for record in current_records if record.get("executed")]
    slot_records = accounting.get("query_slot_records")
    if slot_records is not None:
        if not isinstance(slot_records, list):
            add_error(errors, "query_slot_records must be a list")
            slot_records = []
        slot_ids = [row.get("slot_id") for row in slot_records]
        if any(not slot_id for slot_id in slot_ids) or len(slot_ids) != len(set(slot_ids)):
            add_error(errors, "query_slot_records must contain unique non-empty slot_id values")
        allowed_slot_states = {"planned", "generated", "executed", "skipped", "failed"}
        if any(row.get("state") not in allowed_slot_states for row in slot_records):
            add_error(errors, "query_slot_records contains an invalid state")
        if strict_typed_contract:
            for slot in slot_records:
                for field in ("route", "route_type", "iteration", "position", "budget_source", "normalized_query", "backend_requests", "stop_reason", "run_id", "scope"):
                    if field not in slot:
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} is missing {field}")
                for field in ("candidate_id", "primary_leaf_claim_id", "required_domain", "strategy_class", "normalized_query_hash"):
                    if not slot.get(field):
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} is missing {field}")
                if slot.get("scope") not in {"current_run", "reused_history"}:
                    add_error(errors, f"canonical query slot {slot.get('slot_id')} has invalid scope")
                if not slot.get("run_id"):
                    add_error(errors, f"canonical query slot {slot.get('slot_id')} is missing run_id")
                if slot.get("state") in {"skipped", "failed"} and not slot.get("state_reason_trace"):
                    add_error(errors, f"canonical query slot {slot.get('slot_id')} lacks state_reason_trace")
                if slot.get("state") in {"generated", "executed"}:
                    for field in (
                        "logical_query_id", "action_type", "proposal_source",
                        "normalized_query", "backend_request_ids", "action_result_trace",
                    ):
                        if field not in slot or slot.get(field) in (None, ""):
                            add_error(errors, f"canonical query slot {slot.get('slot_id')} is missing {field}")
                    if not isinstance(slot.get("backend_request_ids"), list):
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} backend_request_ids must be a list")
                    if not isinstance(slot.get("action_result_trace"), list) or not slot.get("action_result_trace"):
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} action_result_trace must be a non-empty list")
                if not isinstance(slot.get("backend_requests"), list):
                    add_error(errors, f"canonical query slot {slot.get('slot_id')} backend_requests must be a list")
                for backend_request in slot.get("backend_requests") or []:
                    if not backend_request.get("backend_request_id"):
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} has an untyped backend request")
                    if int(backend_request.get("attempt_count") or 0) < 1:
                        add_error(errors, f"canonical query slot {slot.get('slot_id')} has an invalid attempt_count")
        planned_slot_count = int(accounting.get("planned_query_slots") or 0)
        if len(slot_records) != planned_slot_count:
            add_error(errors, "query_slot_records do not reconcile to planned_query_slots")
        generated_slot_ids = {
            row.get("logical_query_id") for row in slot_records
            if row.get("state") in {"generated", "executed"} and row.get("logical_query_id")
        }
        executed_slot_ids = set(accounting.get("executed_slot_ids") or [])
        record_slot_ids = {
            record.get("slot_id") for record in executed_records if record.get("slot_id")
        }
        if executed_slot_ids != record_slot_ids:
            add_error(errors, "executed_slot_ids do not reconcile to canonical query records")
        if not executed_slot_ids.issubset({row.get("slot_id") for row in slot_records}):
            add_error(errors, "an executed query references a slot absent from query_slot_records")
        if any(record.get("logical_query_id") not in generated_slot_ids for record in executed_records):
            add_error(errors, "an executed query is absent from the generated canonical slots")
        if any(
            record.get("slot_id") and not any(
                slot.get("slot_id") == record.get("slot_id") and slot.get("state") == "executed"
                for slot in slot_records
            )
            for record in executed_records
        ):
            add_error(errors, "an executed query is not represented by an executed canonical slot state")
    logical_generated = int(accounting.get("logical_queries_generated") or 0)
    if logical_generated != len(planned_records):
        add_error(errors, "logical_queries_generated does not reconstruct from canonical logical-query records")
    planned_slots = accounting.get("planned_query_slots")
    if planned_slots is not None:
        planned_slots = int(planned_slots or 0)
        ungenerated = int(accounting.get("ungenerated_query_slots") or 0)
        ungenerated_records = accounting.get("ungenerated_slot_records") or []
        if logical_generated > planned_slots:
            add_error(errors, "generated logical queries exceed planned query slots")
        if planned_slots - logical_generated != ungenerated:
            add_error(errors, "planned query slots do not reconcile generated plus ungenerated slots")
        if len(ungenerated_records) != ungenerated:
            add_error(errors, "every ungenerated query slot must have one explicit reason record")
        if any(not item.get("reason") for item in ungenerated_records):
            add_error(errors, "an ungenerated query slot is missing an explicit reason")
    if int(accounting.get("logical_queries_executed") or 0) != len(executed_records):
        add_error(errors, "logical_queries_executed does not reconstruct from canonical logical-query records")
    if len(logical_ids) != len(executed_records):
        add_error(errors, "iteration rows do not reconstruct executed logical queries")
    if int(accounting.get("backend_requests_executed") or 0) != len(backend_ids):
        add_error(errors, "backend_requests_executed does not reconcile")
    backend_by_claim = accounting.get("backend_requests_by_claim") or {}
    if int(accounting.get("backend_requests_sum_by_claim") or 0) != sum(int(value or 0) for value in backend_by_claim.values()):
        add_error(errors, "backend_requests_sum_by_claim does not reconcile to per-claim backend counts")
    if int(accounting.get("backend_requests_sum_by_claim") or 0) != len(backend_ids):
        add_error(errors, "global backend requests do not reconcile to the sum of actual per-claim requests")
    unique_generated = int(accounting.get("unique_query_variants") or 0)
    duplicate_generated = int(accounting.get("duplicate_query_variants") or 0)
    expected_variants = {record.get("normalized_query_text") for record in planned_records if record.get("normalized_query_text")}
    if unique_generated != len(expected_variants):
        add_error(errors, "unique_query_variants does not reconstruct from canonical logical-query records")
    if unique_generated + duplicate_generated != len(planned_records):
        add_error(errors, "duplicate_query_variants does not reconcile")
    unique_executed = int(accounting.get("unique_executed_variants") or 0)
    expected_executed_variants = {
        record.get("normalized_query_text")
        for record in executed_records
        if record.get("normalized_query_text")
    }
    if unique_executed != len(expected_executed_variants):
        add_error(errors, "unique_executed_variants does not reconstruct from executed logical-query records")
    expected_duplicate_or_skipped = max(0, len(planned_records) - len(expected_executed_variants))
    if int(accounting.get("duplicate_or_skipped_variants") or 0) != expected_duplicate_or_skipped:
        add_error(errors, "duplicate_or_skipped_variants does not reconcile generated and executed variants")
    definitions = accounting.get("metric_definitions") or {}
    for field in (
        "logical_queries_generated", "logical_queries_executed",
        "unique_executed_variants", "duplicate_or_skipped_variants",
        "backend_requests_executed",
    ):
        if not definitions.get(field):
            add_error(errors, f"query metric definitions missing {field}")
    if canonical_violation_count is None:
        if int(accounting.get("budget_violation_count") or 0) != violations:
            add_error(errors, "query budget violation count does not reconcile")
    executed_trace_ids = set(accounting.get("executed_logical_query_ids") or [])
    expected_executed_trace_ids = {
        record.get("logical_query_id")
        for record in executed_records
        if record.get("logical_query_id")
    }
    if executed_trace_ids and executed_trace_ids != expected_executed_trace_ids:
        add_error(errors, "executed logical-query trace IDs do not reconcile with iteration rows")
    run_summary = summary(report)
    for source_name, source in (
        ("query accounting", accounting),
        ("evidence-improvement run summary", run_summary),
    ):
        if "fresh_queries" in source:
            add_error(errors, f"{source_name} exposes ambiguous fresh_queries; use logical_queries_executed")
        if "logical_queries_executed" in source and "backend_requests_executed" in source:
            if int(source.get("logical_queries_executed") or 0) > int(source.get("backend_requests_executed") or 0):
                add_error(errors, f"{source_name} reports more logical queries than backend requests")
    for report_field, accounting_field in (
        ("query_iterations", "total_iterations"),
        ("total_logical_queries", "total_logical_queries"),
        ("total_backend_calls", "total_backend_calls"),
    ):
        if int(run_summary.get(report_field) or 0) != int(accounting.get(accounting_field) or 0):
            add_error(errors, f"report {report_field} contradicts query_budget_accounting.json")
    if "query_budget_violation_count" in run_summary and canonical_violation_count is not None:
        if int(run_summary.get("query_budget_violation_count") or 0) != canonical_violation_count:
            add_error(errors, "report query_budget_violation_count contradicts canonical budget ledger")
    if run_summary.get("query_metric_definitions"):
        for field in (
            "logical_queries_generated", "logical_queries_executed",
            "backend_requests_executed", "unique_executed_variants",
            "duplicate_or_skipped_variants",
        ):
            if int(run_summary.get(field) or 0) != int(accounting.get(field) or 0):
                add_error(errors, f"report {field} contradicts query_budget_accounting.json")
    if without_canonical_metadata(report.get("query_budget_accounting")) != without_canonical_metadata(accounting):
        add_error(errors, "report query_budget_accounting contradicts query_budget_accounting.json")
    warning = accounting.get("poor_recall_warning") or {}
    expected_warning = bool(
        int(accounting.get("backend_requests_executed") or 0) >= 20
        and int(warning.get("unique_records") or 0) <= 5
        and int(warning.get("identity_survivors") or 0) == 0
    )
    if warning.get("triggered") is not expected_warning:
        add_error(errors, "poor-recall warning does not match backend/record/identity threshold")
    if expected_warning and not warning.get("inspection_targets"):
        add_error(errors, "poor-recall warning omits required query-recall inspection targets")
    duplicate_rate = float(accounting.get("duplicate_rate") or 0.0)
    if duplicate_rate >= 0.70 and not accounting.get("novelty_stop"):
        # A high duplicate rate is acceptable only when the fetch loop records
        # an explicit saturation stop; otherwise it is unbounded duplicate work.
        add_error(errors, "extreme duplicate rate lacks an explicit novelty/saturation stop")


def verify_evidence_need_plan(plan, errors, query_accounting=None):
    planner_timing = plan.get("planner_timing")
    if planner_timing is not None:
        for field in (
            "total_seconds", "request_loading_seconds", "refinement_seconds",
            "attempt_manifest_filter_seconds", "query_generation_seconds",
            "query_slot_materialization_seconds", "state_reconciliation_seconds",
            "full_audit_calls", "network_calls", "side_effects", "per_sample",
        ):
            if field not in planner_timing:
                add_error(errors, f"evidence_need_plan planner timing missing {field}")
        if int(planner_timing.get("full_audit_calls") or 0) != 0:
            add_error(errors, "evidence_need_plan planner performed a full audit")
        if int(planner_timing.get("network_calls") or 0) != 0:
            add_error(errors, "evidence_need_plan planner performed network work")
        if planner_timing.get("side_effects"):
            add_error(errors, "evidence_need_plan planner reports unexpected side effects")
        if not isinstance(planner_timing.get("per_sample"), list):
            add_error(errors, "evidence_need_plan planner timing per_sample is not a list")
        for sample_timing in planner_timing.get("per_sample") or []:
            if float(sample_timing.get("total_seconds") or 0.0) < 0.0:
                add_error(errors, f"planner timing for {sample_timing.get('sample')} is negative")

    query_counts = plan.get("query_deduplication") or {}
    for field in (
        "logical_queries_generated",
        "backend_requests_planned",
        "unique_query_variants",
        "duplicate_query_variants",
    ):
        if field not in query_counts:
            add_error(errors, f"evidence_need_plan query accounting missing {field}")
    planned_slots = query_counts.get("planned_query_slots")
    if planned_slots is None:
        if int(query_counts.get("logical_queries_generated") or 0) != int(query_counts.get("planned_query_pairs") or 0):
            add_error(errors, "evidence_need_plan logical query count contradicts planned query pairs")
    else:
        planned_slots = int(planned_slots or 0)
        generated = int(query_counts.get("logical_queries_generated") or 0)
        ungenerated = int(query_counts.get("ungenerated_query_slots") or 0)
        reasons = query_counts.get("ungenerated_slot_records") or []
        if generated > planned_slots:
            add_error(errors, "evidence_need_plan generated queries exceed planned slots")
        if planned_slots - generated != ungenerated:
            add_error(errors, "evidence_need_plan planned/generated/ungenerated slots do not reconcile")
        if len(reasons) != ungenerated or any(not row.get("reason") for row in reasons):
            add_error(errors, "evidence_need_plan has ungenerated slots without explicit reasons")
        slot_records = query_counts.get("query_slot_records")
        if not isinstance(slot_records, list):
            add_error(errors, "evidence_need_plan is missing canonical query_slot_records")
        else:
            slot_ids = [row.get("slot_id") for row in slot_records]
            if len(slot_records) != planned_slots or any(not slot_id for slot_id in slot_ids) or len(slot_ids) != len(set(slot_ids)):
                add_error(errors, "evidence_need_plan query_slot_records do not reconcile to planned slots")
            valid_states = {"planned", "generated", "executed", "skipped"}
            if any(row.get("state") not in valid_states for row in slot_records):
                add_error(errors, "evidence_need_plan query_slot_records contain an invalid state")
            for slot in slot_records:
                for field in ("claim_id", "route", "iteration", "position", "budget_source", "state", "normalized_query", "backend_requests", "stop_reason", "run_id", "scope"):
                    if field not in slot:
                        add_error(errors, f"query slot {slot.get('slot_id')} is missing {field}")
                if slot.get("scope") not in {"current_run", "reused_history"}:
                    add_error(errors, f"query slot {slot.get('slot_id')} has invalid scope")
                if not slot.get("run_id"):
                    add_error(errors, f"query slot {slot.get('slot_id')} is missing run_id")
                if slot.get("suppression_reason") == "retry_manifest_suppressed" and slot.get("budget_state") in {
                    "base_budget_exhausted", "adaptive_budget_denied", "hard_global_budget_reached",
                }:
                    add_error(errors, f"query slot {slot.get('slot_id')} conflates retry suppression with budget exhaustion")
                if slot.get("state") in {"generated", "executed"} and not slot.get("logical_query_id"):
                    add_error(errors, f"query slot {slot.get('slot_id')} is generated without a logical_query_id")
                if slot.get("budget_source") not in {"base", "adaptive_extension"}:
                    add_error(errors, f"query slot {slot.get('slot_id')} is missing a canonical budget_source")
                if slot.get("budget_source") == "adaptive_extension" and not slot.get("extension_reason"):
                    add_error(errors, f"adaptive query slot {slot.get('slot_id')} is missing extension_reason")
            generated_slot_ids = {
                row.get("logical_query_id") for row in slot_records
                if row.get("state") in {"generated", "executed"} and row.get("logical_query_id")
            }
            if not set(query_counts.get("logical_query_ids") or []).issubset(generated_slot_ids):
                add_error(errors, "evidence_need_plan logical query IDs are absent from canonical query slots")
    if int(query_counts.get("backend_requests_planned") or 0) != int(query_counts.get("planned_queries") or 0):
        add_error(errors, "evidence_need_plan backend request count contradicts planned backend queries")
    if int(query_counts.get("unique_query_variants") or 0) + int(query_counts.get("duplicate_query_variants") or 0) != int(query_counts.get("logical_queries_generated") or 0):
        add_error(errors, "evidence_need_plan unique/duplicate query variants do not reconcile")
    if query_accounting:
        # compare_scores may cancel plan-generated, unexecuted slots after this
        # plan was written (e.g. the leaf was resolved by evidence consumed in
        # the same run). Each such slot leaves the final generated count and
        # can remove at most one variant; any other difference is still drift.
        plan_generated_slot_ids = {
            slot.get("slot_id")
            for slot in query_counts.get("query_slot_records") or []
            if slot.get("slot_id") and slot.get("state") == "generated"
        }
        cancelled_after_plan = sum(
            1 for slot in query_accounting.get("query_slot_records") or []
            if slot.get("slot_id") in plan_generated_slot_ids
            and slot.get("state") == "skipped"
            and slot.get("terminal") is True
            and not slot.get("executed")
        )
        if (
            int(query_accounting.get("logical_queries_generated") or 0)
            != int(query_counts.get("logical_queries_generated") or 0) - cancelled_after_plan
        ):
            add_error(errors, "query_budget_accounting logical_queries_generated contradicts evidence_need_plan")
        for field in ("unique_query_variants", "duplicate_query_variants"):
            final_value = int(query_accounting.get(field) or 0)
            plan_value = int(query_counts.get(field) or 0)
            if not plan_value - cancelled_after_plan <= final_value <= plan_value:
                add_error(errors, f"query_budget_accounting {field} contradicts evidence_need_plan")
        if query_counts.get("planned_query_slots") is not None and int(query_accounting.get("planned_query_slots") or 0) != int(query_counts.get("planned_query_slots") or 0):
            add_error(errors, "query_budget_accounting planned_query_slots contradicts evidence_need_plan")
        plan_ids = set(query_counts.get("logical_query_ids") or [])
        accounting_ids = set(query_accounting.get("executed_logical_query_ids") or [])
        if plan_ids and not accounting_ids.issubset(plan_ids):
            add_error(errors, "query accounting executed an ID absent from evidence_need_plan canonical query slots")
        plan_slot_ids = {
            slot.get("slot_id") for slot in (query_counts.get("query_slot_records") or []) if slot.get("slot_id")
        }
        executed_slot_ids = set(query_accounting.get("executed_slot_ids") or [])
        if executed_slot_ids and not executed_slot_ids.issubset(plan_slot_ids):
            add_error(errors, "query accounting executed a slot absent from evidence_need_plan canonical query slots")

    direct_precedence = plan.get("direct_route_precedence") or {}
    cancellations = direct_precedence.get("cancellations") or []
    if cancellations:
        if direct_precedence.get("canonical_owner") != "run_evidence_pipeline.run_targeted_fetch_phase":
            add_error(errors, "direct-route cancellation has a noncanonical owner")
        action_ids = [row.get("action_id") for row in cancellations]
        if any(not action_id for action_id in action_ids) or len(action_ids) != len(set(action_ids)):
            add_error(errors, "direct-route cancellation action IDs are missing or duplicated")
        cancelled_claims = set()
        for row in cancellations:
            for field in (
                "candidate_id", "leaf_claim_id", "leaf_registry_key",
                "primary_route", "direct_terminal_reason", "terminal_state",
                "scientific_reason", "superseded_routes",
            ):
                if not row.get(field):
                    add_error(errors, f"direct-route cancellation missing {field}")
            if row.get("leaf_registry_key") not in {"amr_virulence", "lysogeny_lifestyle"}:
                add_error(errors, "direct-route cancellation applied outside objective genomic screens")
            summary = row.get("direct_screen_summary") or {}
            suspicious = bool(
                summary.get("marker_detected")
                or int(summary.get("marker_count") or 0) > 0
                or int(summary.get("amr_hit_count") or 0) > 0
                or int(summary.get("virulence_hit_count") or 0) > 0
            )
            if suspicious:
                add_error(errors, f"{row.get('leaf_claim_id')}: suspicious direct screen incorrectly cancelled interpretation routes")
            cancelled_claims.add((row.get("candidate_id"), row.get("leaf_claim_id")))
        for query in (query_accounting or {}).get("logical_query_records") or []:
            key = (
                query.get("candidate_id"),
                query.get("leaf_claim_id") or query.get("claim_id"),
            )
            if (
                key in cancelled_claims
                and query.get("executed") is True
                and query.get("route_type") != "external_database_route"
                and query.get("required_route") != "external_database_route"
            ):
                add_error(errors, f"{key[1]}: literature continued after terminal direct-screen cancellation")

    replanner = plan.get("llm_query_replanner")
    if not isinstance(replanner, dict):
        add_error(errors, "evidence_need_plan missing bounded llm_query_replanner trace")
        return
    if replanner.get("confidence_effect_allowed") is not False:
        add_error(errors, "llm_query_replanner is allowed to change confidence")
    replanner_contract = replanner.get("execution_contract") or {}
    if replanner_contract:
        planned_count = int(replanner_contract.get("planned_count") or 0)
        executed_count = int(replanner_contract.get("executed_count") or 0)
        deferred_count = int(replanner_contract.get("deferred_count") or 0)
        materialized_count = int(replanner_contract.get("materialized_variant_count") or 0)
        if planned_count < executed_count:
            add_error(errors, "llm_query_replanner execution count exceeds planned count")
        if planned_count > executed_count + deferred_count:
            add_error(errors, "llm_query_replanner planned work was neither executed nor explicitly deferred")
        if planned_count and materialized_count == 0:
            add_error(errors, "llm_query_replanner planned work produced no canonical query variants")
        if replanner_contract.get("planned_before_deterministic_extensions") is not True:
            add_error(errors, "llm_query_replanner ordering contract is missing")
    per_claim_limit = int(replanner.get("max_calls_per_claim") or 0)
    total_limit = int(replanner.get("max_calls_total") or 0)
    calls_by_claim = {}
    calls_total = 0
    for item in replanner.get("items") or []:
        for field in ("refined_query_variants", "reason", "terms_added", "terms_removed", "confidence_effect"):
            if field not in item:
                add_error(errors, f"llm_query_replanner item {item.get('claim_id')} missing {field}")
        if as_float(item.get("confidence_effect")) != 0.0:
            add_error(errors, f"llm_query_replanner item {item.get('claim_id')} changes confidence")
        for field in (
            "replanner_requested", "replanner_executed", "replanner_type",
            "proposals_generated", "proposals_accepted",
            "logical_queries_executed", "backend_requests_executed",
            "skip_or_failure_reason",
        ):
            if field not in item:
                add_error(errors, f"query replanner item {item.get('claim_id')} missing {field}")
        replanner_type = item.get("replanner_type")
        if replanner_type not in {
            None, "deterministic_query_refinement",
            "deterministic_fallback_after_llm_failure",
            "cached_llm_query_replanner", "live_llm_query_replanner",
        }:
            add_error(errors, f"query replanner item {item.get('claim_id')} has invalid replanner_type")
        if replanner_type == "live_llm_query_replanner" and item.get("live_call_attempted") is not True:
            add_error(errors, f"query replanner item {item.get('claim_id')} labels a non-live call as live LLM")
        if (
            item.get("live_call_attempted") is True
            and replanner_type not in {
                "live_llm_query_replanner",
                "deterministic_fallback_after_llm_failure",
            }
        ):
            add_error(errors, f"query replanner item {item.get('claim_id')} has a live call without live_llm_query_replanner type")
        if replanner_type == "deterministic_query_refinement" and item.get("live_call_attempted") is True:
            add_error(errors, f"deterministic query refinement item {item.get('claim_id')} incorrectly records a live LLM call")
        if replanner_type == "deterministic_fallback_after_llm_failure" and not item.get(
            "triggering_failed_llm_call_ids"
        ):
            add_error(
                errors,
                f"query replanner item {item.get('claim_id')} fallback lacks failed-call history",
            )
        if item.get("triggered") and not item.get("refined_query_variants"):
            add_error(errors, f"llm_query_replanner item {item.get('claim_id')} triggered without refined variants")
        used = bool(item.get("live_call_attempted") or item.get("cache_hit"))
        if cancellations and used and any(
            item.get("claim_id") == row.get("leaf_claim_id")
            for row in cancellations
        ):
            add_error(errors, f"{item.get('claim_id')}: query replanner ran after terminal direct-screen cancellation")
        if used:
            claim_id = item.get("claim_id")
            calls_total += 1
            calls_by_claim[claim_id] = calls_by_claim.get(claim_id, 0) + 1
    core_pending = {
        item.get("claim_id")
        for item in replanner.get("items") or []
        if item.get("replanner_requested")
        and not item.get("replanner_executed")
        and item.get("triggered_by_core_score_claim") is True
    }
    optional_executed_while_core_pending = [
        item.get("claim_id") for item in replanner.get("items") or []
        if item.get("replanner_executed")
        and any(token in str(item.get("claim_id") or "").upper() for token in ("HOST_EVIDENCE", "THERAPEUTIC_READINESS"))
        and core_pending
    ]
    if optional_executed_while_core_pending:
        add_error(errors, "optional host/therapy replanner work consumed budget while score-critical replans remained pending")
    if calls_total > total_limit:
        add_error(errors, "llm_query_replanner exceeded total-call budget")
    if any(count > per_claim_limit for count in calls_by_claim.values()):
        add_error(errors, "llm_query_replanner exceeded per-claim budget")

    if query_accounting:
        warning = query_accounting.get("poor_recall_warning") or {}
        duplicate_rate = float(query_accounting.get("duplicate_rate") or 0.0)
        if warning.get("triggered") or duplicate_rate >= 0.70:
            triggered_items = [
                item for item in replanner.get("items") or []
                if item.get("triggered") and item.get("refined_query_variants")
            ]
            if not triggered_items:
                add_error(errors, "poor recall or extreme duplication occurred without an actual bounded replan")
            else:
                slot_records = query_counts.get("query_slot_records") or []
                for item in triggered_items:
                    claim_id = item.get("claim_id")
                    if not any(
                        slot.get("claim_id") == claim_id
                        and int(slot.get("iteration") or 1) > 1
                        and slot.get("query_text") in item.get("refined_query_variants")
                        for slot in slot_records
                    ):
                        add_error(errors, f"{claim_id}: replan variants were not registered in a later canonical query slot")

    for sample in plan.get("samples") or []:
        for request in sample.get("requests") or []:
            if int(request.get("query_iteration") or plan.get("iteration") or 1) <= 1:
                continue
            if not request.get("query_diff_reason") or not request.get("refinement_trigger"):
                add_error(errors, f"{request.get('claim_id')}: refined request lacks query diff/trigger")
            for query in request.get("suggested_queries") or []:
                if not isinstance(query, dict) or not query.get("query_diff_reason") or not query.get("refinement_trigger"):
                    add_error(errors, f"{request.get('claim_id')}: iteration-two query lacks material-difference metadata")


def verify_operation_execution_ledger(ledger_artifact, report, markdown_text, errors):
    required_operations = {
        "ranking_critical_fetch",
        "literature_90",
        "structured_provenance_audit",
        "pairwise_audit",
        "llm_finalist_judge",
        "llm_borderline_triage",
        "llm_query_replanner",
        "rag_retrieval",
        "strict_verification",
        "report_generation",
    }
    rows = ledger_artifact.get("operations")
    if not isinstance(rows, list):
        add_error(errors, "operation_execution_ledger.json missing operations")
        return
    by_id = {}
    for row in rows:
        operation_id = row.get("operation_id")
        if not operation_id or operation_id in by_id:
            add_error(errors, f"duplicate or missing operation execution ID: {operation_id}")
            continue
        by_id[operation_id] = row
        for field in (
            "requested", "planned", "executed", "succeeded", "achieved_target",
            "execution_completed", "execution_error", "objective_achieved", "usable_output_created",
            "skipped_reason", "failure_reason", "actuals",
        ):
            if field not in row:
                add_error(errors, f"{operation_id}: operation ledger missing {field}")
        for field in (
            "requested", "planned", "executed", "succeeded", "achieved_target",
            "execution_completed", "execution_error", "objective_achieved", "usable_output_created",
        ):
            if not isinstance(row.get(field), bool):
                add_error(errors, f"{operation_id}: operation {field} is not boolean")
        if row.get("succeeded") and not row.get("executed"):
            add_error(errors, f"{operation_id}: success is inferred without execution")
        if row.get("achieved_target") and not row.get("succeeded"):
            add_error(errors, f"{operation_id}: target achievement is inferred without success")
        if row.get("execution_completed") != row.get("executed"):
            add_error(errors, f"{operation_id}: execution_completed is not the observed execution state")
        if row.get("execution_error") != (row.get("executed") and not row.get("succeeded")):
            add_error(errors, f"{operation_id}: execution_error is not derived from execution and success")
        if row.get("objective_achieved") != row.get("achieved_target"):
            add_error(errors, f"{operation_id}: objective_achieved aliases ambiguous succeeded/target state")
        if not row.get("executed") and not row.get("skipped_reason"):
            add_error(errors, f"{operation_id}: non-executed operation lacks skipped_reason")
        if row.get("executed") and not row.get("succeeded") and not row.get("failure_reason"):
            add_error(errors, f"{operation_id}: failed execution lacks failure_reason")
    missing = sorted(required_operations - set(by_id))
    if missing:
        add_error(errors, f"operation execution ledger missing required operations: {', '.join(missing)}")
    scientific_actions = ledger_artifact.get("scientific_actions")
    if not isinstance(scientific_actions, list):
        add_error(errors, "operation execution ledger missing canonical scientific_actions")
    else:
        scientific_action_ids = set()
        terminal_slots = {
            slot_id
            for phage in report.get("ranked_phages") or []
            for leaf in (
                (phage.get("external_evidence_route") or {}).get(
                    "leaf_routes"
                ) or {}
            ).values()
            for slot_id in (
                list(leaf.get("terminal_slot_ids") or [])
                + list(leaf.get("suppressed_slot_ids") or [])
                + list(leaf.get("executed_slot_ids") or [])
            )
        }
        accounting_slots = {
            row.get("slot_id"): row
            for row in (
                report.get("query_budget_accounting") or {}
            ).get("query_slot_records") or []
            if row.get("slot_id")
        }
        selected_leaf_ids = {
            child_id
            for row in (
                report.get("primary_score_parent_assessment") or {}
            ).get("candidate_assessments") or []
            for child_id in row.get("direct_leaf_claim_ids") or []
        }
        for action in scientific_actions:
            action_id = action.get("action_id")
            if not action_id or action_id in scientific_action_ids:
                add_error(errors, f"duplicate or missing scientific action ID: {action_id}")
                continue
            scientific_action_ids.add(action_id)
            if (
                report.get("execution_complete") is True
                and (
                    not selected_leaf_ids
                    or action.get("consumer_claim_id") in selected_leaf_ids
                )
                and action.get("action_type") != "evidence_judgment"
                and (
                    action.get("terminal") is not True
                    or action.get("terminal_state") in {None, "", "planned"}
                )
            ):
                add_error(
                    errors,
                    f"{action_id}: completed selected-scope run retains a "
                    "nonterminal planned scientific action",
                )
            parent_slot_id = action.get("parent_slot_id")
            if parent_slot_id in terminal_slots and action.get("terminal") is not True:
                add_error(
                    errors,
                    f"{action_id}: terminal parent query slot has a "
                    "nonterminal child action",
                )
            parent_slot = accounting_slots.get(parent_slot_id) or {}
            if parent_slot.get("terminal") is True and action.get("terminal") is not True:
                add_error(
                    errors,
                    f"{action_id}: action terminality disagrees with its "
                    "canonical query slot",
                )
            if action.get("action_type") == "evidence_judgment":
                if not action.get("consumer_claim_id"):
                    add_error(
                        errors,
                        f"{action_id}: evidence judgment has no declared durable consumer",
                    )
                if (
                    action.get("terminal_state") == "consumed_resolving"
                    and not action.get("evidence_link_id")
                ):
                    add_error(
                        errors,
                        f"{action_id}: resolving judgment has no durable EvidenceClaimLink",
                    )

    run_summary = summary(report)
    llm = by_id.get("llm_finalist_judge") or {}
    triage = by_id.get("llm_borderline_triage") or {}
    if llm.get("requested") != bool(run_summary.get("llm_judge_requested")):
        add_error(errors, "LLM requested state contradicts runtime summary")
    if llm.get("executed") != (int(run_summary.get("llm_live_calls_attempted") or 0) > 0):
        add_error(errors, "LLM executed state contradicts live-call count")
    if llm.get("achieved_target") != (
        int((llm.get("actuals") or {}).get("decisions_used") or 0) > 0
    ):
        add_error(errors, "LLM decision-used state contradicts judgment links")
    provenance = by_id.get("structured_provenance_audit") or {}
    attempted_provenance = sum(
        1 for row in (report.get("claim_execution_states") or {}).get("claims") or []
        if (row.get("routes") or {}).get("provenance", {}).get("executed") is True
    )
    if provenance.get("executed") != (attempted_provenance > 0):
        add_error(errors, "structured provenance operation contradicts canonical route states")
    report_generation = by_id.get("report_generation") or {}
    if report_generation.get("achieved_target") is not True:
        add_error(
            errors,
            "successful report generation must achieve its artifact target",
        )
    if report_generation.get("intended_artifact_produced") is not True:
        add_error(errors, "report generation did not record its intended artifact")
    if report_generation.get("scientific_target_achieved") != bool(
        report.get("scientific_validation_complete")
    ):
        add_error(
            errors,
            "report-generation scientific outcome contradicts report state",
        )
    if bool(report.get("report_valid")) != bool(report.get("report_validated_by_strict_verifier")):
        add_error(errors, "report_valid contradicts strict verifier validity marker")
    if without_canonical_metadata(report.get("operation_execution_ledger")) != without_canonical_metadata(ledger_artifact):
        add_error(errors, "report operation_execution_ledger contradicts operation_execution_ledger.json")
    if genomic_safety_only_report(report):
        return
    if "## Honesty-First Status" not in markdown_text:
        add_error(errors, "Markdown first page is missing Honesty-First Status")
    for label in (
        "Known", "Inferred", "Unknown", "Executed", "Requested but not executed",
        "Failed operations", "Requested targets not achieved", "Missing evidence/actions", "Could more literature searching help",
        "Requires external assay or raw provenance",
    ):
        if f"**{label}:**" not in markdown_text:
            add_error(errors, f"Markdown Honesty-First Status missing {label}")
    operation_ids = set(by_id)
    for label, expected in (
        ("Executed", {operation_id for operation_id, row in by_id.items() if row.get("executed")}),
        ("Requested but not executed", {operation_id for operation_id, row in by_id.items() if row.get("requested") and not row.get("executed")}),
        ("Failed operations", {operation_id for operation_id, row in by_id.items() if row.get("failure_reason")}),
        (
            "Requested targets not achieved",
            {
                operation_id
                for operation_id, row in by_id.items()
                if (
                    row.get("requested")
                    and row.get("target_kind", "scientific") == "scientific"
                    and not row.get(
                        "scientific_target_achieved",
                        row.get("achieved_target"),
                    )
                )
            },
        ),
    ):
        match = re.search(rf"^- \*\*{re.escape(label)}:\*\*(.*)$", markdown_text, flags=re.MULTILINE)
        if match:
            line = match.group(1)
            rendered = {operation_id for operation_id in operation_ids if operation_id in line}
            if rendered != expected:
                add_error(errors, f"Markdown {label} contradicts operation execution ledger")
    if (
        llm.get("requested")
        and not llm.get("executed")
        and llm.get("actuals", {}).get("enabled")
        and llm.get("skipped_reason") in {"no_valid_finalists", "no_finalist_evidence"}
        and (
            "finalist judging was unused because no finalist existed" not in markdown_text
            and "LLM was enabled but not used because no valid finalist existed." not in markdown_text
        )
    ):
        add_error(errors, "Markdown omits explicit enabled-but-unused LLM finalist disclosure")
    if int(run_summary.get("llm_live_calls_attempted") or 0) == 0:
        lower_markdown = norm(markdown_text)
        for phrase in ("agent verified the evidence", "agent reasoning verified", "llm verified the evidence"):
            if phrase in lower_markdown:
                add_error(errors, "Markdown implies LLM/agent verification while live calls are zero")


def confidence_paths(value, path="$", rows=None):
    rows = rows if rows is not None else []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = norm_token(key)
            # Count and threshold metrics can contain the word "confidence"
            # without being confidence values (for example,
            # ``confidence_at_or_above_target: 3``).  Arithmetic traces apply
            # only to the scalar confidence fields themselves.
            is_confidence_value = (
                "confidence" in normalized_key
                and ".backend_requests_by_claim." not in child_path
                and not any(token in normalized_key for token in (
                    "count", "counts", "at_or_above", "above_target",
                    "below_target", "target_achieved",
                ))
            )
            if is_confidence_value and isinstance(child, (int, float)) and not isinstance(child, bool):
                rows.append((child_path, float(child)))
            confidence_paths(child, child_path, rows)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            confidence_paths(child, f"{path}[{index}]", rows)
    return rows


def verify_confidence_component_trace(component_trace, report, errors):
    trace_rows = component_trace.get("confidence_values")
    if not isinstance(trace_rows, list):
        add_error(errors, "confidence_component_trace.json missing confidence_values")
        return
    by_path = {row.get("json_path"): row for row in trace_rows if row.get("json_path")}
    report_values = confidence_paths(report)
    for path, value in report_values:
        row = by_path.get(path)
        if not row:
            add_error(errors, f"{path}: numeric confidence value lacks component calculation trace")
            continue
        for field in (
            "input_components", "evidence_inputs", "provenance_inputs", "weights", "caps",
            "penalties", "uncertainty", "formula", "final_value", "explicit_reason",
            "reason_for_final_value",
        ):
            if field not in row or row.get(field) in (None, "", {}):
                add_error(errors, f"{path}: confidence component trace missing {field}")
        if round(as_float(row.get("final_value")), 6) != round(value, 6):
            add_error(errors, f"{path}: confidence component final value does not match report")
        if value > 0.75:
            arithmetic = row.get("arithmetic_trace")
            required_arithmetic = {
                "uncapped_value", "penalty_total", "cap_minimum", "cap_maximum",
                "reconstructed_final_value", "reconstruction_rule",
            }
            if not isinstance(arithmetic, dict) or not required_arithmetic.issubset(arithmetic):
                add_error(errors, f"{path}: confidence above 0.75 lacks reconstructable arithmetic trace")
                continue
            reconstructed = min(
                as_float(arithmetic.get("cap_maximum"), 1.0),
                max(
                    as_float(arithmetic.get("cap_minimum"), 0.0),
                    as_float(arithmetic.get("uncapped_value")) - as_float(arithmetic.get("penalty_total")),
                ),
            )
            if round(reconstructed, 6) != round(value, 6):
                add_error(errors, f"{path}: confidence above 0.75 arithmetic trace does not reconstruct final value")
            if round(as_float(arithmetic.get("reconstructed_final_value")), 6) != round(value, 6):
                add_error(errors, f"{path}: reported arithmetic reconstruction contradicts confidence value")
    if int(component_trace.get("traced_confidence_value_count") or 0) != len(trace_rows):
        add_error(errors, "confidence component trace count does not reconcile")


def verify_pairwise_schedule(pairwise_schedule, relation_ledger, errors):
    relation_by_pair = {
        frozenset(str(item).strip() for item in str(row.get("relation") or "").split(" vs ")): row
        for row in relation_ledger or []
    }
    for row in pairwise_schedule.get("pairs") or []:
        pair = frozenset(str(item) for item in row.get("pair") or [])
        relation = relation_by_pair.get(pair, {})
        typed_query_ids = row.get("logical_query_ids") or row.get("query_slot_ids") or []
        query_ids = typed_query_ids or row.get("query_trace_ids") or []
        query_trace = row.get("separator_query_lineage") or row.get("separator_query_trace") or []
        search_attempted = row.get("pairwise_search_attempted") is True
        if search_attempted and not query_ids:
            add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise search attempted=true without query trace IDs")
        if not search_attempted and query_ids:
            add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise query trace IDs exist while search_attempted=false")
        if search_attempted and any(not (item.get("logical_query_id") or item.get("query_id")) for item in query_trace):
            add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise separator query trace has missing query IDs")
        max_queries = int((row.get("budget_assigned") or {}).get("max_queries_per_pair") or 0)
        if max_queries and len(query_ids) > max_queries:
            add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise query trace exceeds assigned query budget")
        if relation:
            for field in ("pairwise_search_attempted", "pairwise_audit_attempted"):
                if row.get(field) != relation.get(field):
                    add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise schedule {field} contradicts relation ledger")
            relation_ids = relation.get("logical_query_ids") or relation.get("query_slot_ids") or relation.get("query_trace_ids") or []
            if query_ids != relation_ids:
                add_error(errors, f"{' vs '.join(row.get('pair') or [])}: pairwise schedule typed query IDs contradict relation ledger")
        if not query_ids:
            if row.get("pairwise_audit_attempted") is True or row.get("audited") is True:
                add_error(errors, f"{' vs '.join(row.get('pair') or [])}: zero-query pairwise route cannot be audited/attempted")
            if row.get("pairwise_route_state") not in {"deferred", "not_attempted"}:
                add_error(errors, f"{' vs '.join(row.get('pair') or [])}: zero-query pairwise route lacks deferred/not_attempted state")


def verify_routing_integrity(report, post_trace, contract, errors):
    integrity = report.get("routing_integrity") or {}
    contradictions = []
    for row in report.get("section_rejected_context_evidence_rows") or []:
        actual = norm_token(row.get("actual_evidence_domain"))
        required = {
            norm_token(token)
            for token in str(row.get("required_section_domain") or "").split(",")
            if token.strip()
        }
        reason = norm(row.get("rejection_reason"))
        if actual in required and (
            "wrong_claim_domain" in reason or f"domain_mismatch:{actual}" in reason
        ):
            contradictions.append(row)
    if contradictions:
        add_error(errors, "routing integrity: matching evidence/section domain was rejected as wrong_claim_domain/domain_mismatch")
    selected = int(summary(report).get("records_selected_for_pdf") or 0)
    terminal_rows = post_trace.get("records") or []
    terminal_complete = selected <= len(terminal_rows) and all(
        row.get("final_route")
        and (
            row.get("terminal_fate") == "accepted_resolving_evidence"
            or row.get("exact_rejection_reason")
        )
        and row.get("automated_actions_complete") is True
        and row.get("automated_action_pending") is False
        for row in terminal_rows
    )
    expected_candidates = {
        str(row.get("phage_id"))
        for row in report.get("ranked_phages") or []
        if row.get("phage_id")
    }
    contracted_candidates = {
        str(row.get("candidate"))
        for row in contract.get("candidates") or []
        if row.get("candidate")
    }
    contract_complete = expected_candidates <= contracted_candidates
    expected_pass = not contradictions and terminal_complete and contract_complete
    if integrity.get("passed") is not expected_pass:
        add_error(errors, "routing_integrity status does not match independently recomputed invariants")
    if not expected_pass:
        if report.get("report_validated_by_strict_verifier") is True:
            add_error(errors, "routing integrity failed while report_validated_by_strict_verifier=true")
        for row in report.get("pairwise_ranking_matrix") or []:
            if as_float(row.get("confidence_in_soft_tie")) > 0.60:
                add_error(errors, "routing integrity failed but soft-tie confidence exceeds 0.60")
    elif as_float(integrity.get("soft_tie_confidence_cap")) != 0.60:
        add_error(errors, "routing integrity passed but did not preserve the canonical 0.60 soft-tie confidence cap")


def verify_planner_decision_trace(planner_trace, run_summary, errors, report=None):
    required = {
        "fetch_missing_ranking_critical_requested",
        "ranking_critical_fetch_requested",
        "optional_separator_fetch_requested",
        "fresh_fetch_requested_by_cli",
        "cached_report_only_requested",
        "llm_judge_requested",
        "judge_finalists_only_requested",
        "ranking_critical_gaps_detected",
        "targetable_gaps",
        "non_targetable_gaps",
        "gap_skip_reasons",
        "fresh_fetch_planned",
        "fresh_fetch_executed",
        "fresh_fetch_skipped_reason",
        "finalist_evidence_count",
        "llm_calls_planned",
        "llm_calls_executed",
        "llm_skip_reasons",
    }
    for field in sorted(required):
        if field not in planner_trace:
            add_error(errors, f"planner_decision_trace.json missing {field}")
    for field in (
        "fetch_missing_ranking_critical_requested",
        "ranking_critical_fetch_requested",
        "optional_separator_fetch_requested",
        "fresh_fetch_requested_by_cli",
        "cached_report_only_requested",
        "llm_judge_requested",
        "judge_finalists_only_requested",
        "ranking_critical_gaps_detected",
        "fresh_fetch_skipped_reason",
        "finalist_evidence_count",
    ):
        if field in planner_trace and field in run_summary and planner_trace.get(field) != run_summary.get(field):
            add_error(errors, f"planner_decision_trace {field} contradicts report summary")
    score_targeted = sum(
        1 for row in (report or {}).get("evidence_improvement_ledger") or []
        if "score reliability" in norm(row.get("claim_id"))
        and row.get("literature_target_attempted")
        and any(query.get("executed", True) for query in row.get("queries_attempted") or [])
    )
    if score_targeted and int(run_summary.get("ranking_critical_gaps_targeted") or 0) < score_targeted:
        add_error(errors, "executed external score searches are missing from ranking-critical targeted count")
    if planner_trace.get("fetch_missing_ranking_critical_requested") and not planner_trace.get("fresh_fetch_executed"):
        if not planner_trace.get("fresh_fetch_skipped_reason"):
            add_error(errors, "active fetch requested but planner trace lacks fresh_fetch_skipped_reason")
        if not planner_trace.get("targetable_gaps") and not planner_trace.get("non_targetable_gaps"):
            add_error(errors, "active fetch requested but planner trace has no targetable/non-targetable gap accounting")
        if (
            int(planner_trace.get("ranking_critical_gaps_detected") or 0) > 0
            and not int(run_summary.get("ranking_critical_gaps_targeted") or 0)
        ):
            valid_reasons = {
                "requires_structured_provenance_not_literature",
                "optional_separator_gap_not_targeted",
                "same_tier_soft_tie_policy",
                "no_direct_separator_candidate",
                "cached_evidence_sufficient_for_research_grade_soft_tie",
                "manual_review_required",
                "non_ranking_critical",
                "budget_limit",
                "no_finalist_after_filtering",
            }
            gaps = planner_trace.get("gaps") or planner_trace.get("non_targetable_gaps") or []
            if not gaps:
                add_error(errors, "active fetch skipped all gaps but planner trace lacks per-gap rows")
            for gap in gaps:
                reason = gap.get("skip_reason") or planner_trace.get("gap_skip_reasons", {}).get(gap.get("claim_id"))
                if reason not in valid_reasons:
                    add_error(errors, f"planner gap {gap.get('gap_id') or gap.get('claim_id')} has missing/generic skip reason {reason}")
                for field in (
                    "gap_id",
                    "claim_type",
                    "ranking_critical",
                    "optional_separator_gap",
                    "fetched",
                    "why_fetched",
                    "explicit_user_requested",
                    "targetable_by_literature",
                    "targetable_by_structured_provenance",
                    "targetable_by_llm_judge",
                    "targeted",
                    "required_next_action",
                    "why_not_fetched",
                    "why_not_judged",
                    "could_change_ranking",
                ):
                    if field not in gap:
                        add_error(errors, f"planner gap {gap.get('gap_id') or gap.get('claim_id')} missing {field}")
    optional_requested = bool(planner_trace.get("optional_separator_fetch_requested"))
    for gap in planner_trace.get("gaps") or []:
        if (
            gap.get("optional_separator_gap") is True
            and gap.get("fetched") is True
            and gap.get("claim_type") in {"host_evidence", "therapeutic_readiness"}
            and not optional_requested
            and gap.get("explicit_user_requested") is not True
        ):
            add_error(errors, f"optional host/therapy gap {gap.get('claim_id')} was fetched without --include-optional-separator-evidence")
        if (
            gap.get("ranking_critical") is True
            and gap.get("fetched") is True
            and planner_trace.get("ranking_critical_fetch_requested") is not True
            and not gap.get("why_fetched")
        ):
            add_error(errors, f"ranking-critical gap {gap.get('claim_id')} was fetched without request/explanation")
    if planner_trace.get("llm_judge_requested") and as_float(planner_trace.get("llm_calls_executed")) == 0:
        if not planner_trace.get("llm_skip_reasons") and not as_float(planner_trace.get("llm_cached_judgments_reused")):
            add_error(errors, "LLM judge requested but planner trace lacks skip reasons or cached judgment reuse")


def verify_llm_judge_accounting(llm_accounting, run_summary, errors):
    live = llm_accounting.get("live_call_counts") or {}
    cache = llm_accounting.get("cache_counts") or {}
    finalists = llm_accounting.get("finalist_counts") or {}
    budget = llm_accounting.get("budget_state") or {}
    policy = llm_accounting.get("policy") or {}
    attempted = int(live.get("llm_live_calls_attempted") or 0)
    succeeded = int(live.get("llm_live_calls_succeeded") or 0)
    failed = int(live.get("llm_live_calls_failed") or 0)
    transport_succeeded = int(live.get("llm_transport_succeeded") or 0)
    structured_output_parsed = int(live.get("llm_structured_output_parsed") or 0)
    scientific_accepted = int(live.get("llm_scientific_judgments_accepted") or 0)
    durable_consumers = int(live.get("llm_durable_consumers") or 0)
    scientific_work_completed = int(live.get("llm_scientific_work_completed") or 0)
    cache_hits = int(cache.get("llm_judge_cache_hits") or 0)
    reused = int(cache.get("llm_judgments_reused") or 0)
    created = int(cache.get("llm_judgments_created") or 0)
    total = int(cache.get("llm_judgments_total_used") or 0)
    unique_finalists = int(finalists.get("unique_finalist_evidence_count") or 0)
    items_with_judgment = int(finalists.get("finalist_evidence_items_with_judgment") or 0)
    judgment_links = int(finalists.get("claim_evidence_judgment_link_count") or 0)
    judged_finalists = int(finalists.get("llm_judged_finalist_count") or items_with_judgment or 0)
    judged_non_finalists = int(finalists.get("llm_judged_non_finalist_count") or 0)
    judged_automated_ambiguity = int(
        finalists.get("llm_judged_automated_ambiguity_count")
        or finalists.get("llm_judged_manual_review_count")
        or 0
    )
    judge_finalists_only = bool(run_summary.get("judge_finalists_only_requested") or policy.get("judge_finalists_only_requested"))
    allow_non_finalist_debug = bool(run_summary.get("allow_non_finalist_llm_debug_judging") or policy.get("allow_non_finalist_llm_debug_judging"))
    # A configured local judge can be unavailable.  Failed calls are a
    # diagnostic acquisition outcome, not a judgment and must not be made to
    # look like illicit non-finalist evidence consumption.
    failed_only = attempted > 0 and succeeded == 0 and total == 0
    if attempted != int(run_summary.get("llm_live_calls_attempted") or 0):
        add_error(errors, "llm_judge_accounting live attempts contradict report summary")
    if cache_hits != int(run_summary.get("llm_judge_cache_hits") or 0):
        add_error(errors, "llm_judge_accounting cache hits contradict report summary")
    if attempted != transport_succeeded + failed:
        add_error(errors, "LLM live calls attempted do not equal transport successes plus technical failures")
    if structured_output_parsed > transport_succeeded:
        add_error(errors, "parsed LLM outputs exceed successful transports")
    if scientific_accepted > structured_output_parsed:
        add_error(errors, "scientifically accepted LLM judgments exceed parsed outputs")
    if durable_consumers != scientific_work_completed or scientific_work_completed > scientific_accepted:
        add_error(errors, "LLM durable-consumer accounting does not reconcile with scientific work completed")
    if succeeded != scientific_work_completed:
        add_error(errors, "LLM scientific success count does not equal durable scientific work completed")
    # Generic LLM totals include routing-only query replanning and borderline
    # triage.  Only the typed final-judge count can establish whether cached
    # scientific judgments were incorrectly reported as live judge calls.
    if (
        cache_hits
        and attempted == 0
        and int(
            run_summary.get(
                "llm_final_judge_live_calls_attempted",
                run_summary.get("llm_live_calls_attempted"),
            )
            or 0
        ) != 0
    ):
        add_error(errors, "cached judge hits are counted as live LLM calls attempted")
    successful_cache_hits = int(
        run_summary.get("llm_successful_judge_cache_hits", cache_hits) or 0
    )
    if reused != successful_cache_hits:
        add_error(errors, "reused LLM judgments must equal successful judge cache hits")
    if total != reused + created:
        add_error(errors, "total LLM judgments used must equal reused plus created")
    if items_with_judgment > unique_finalists:
        add_error(errors, "finalist evidence items with judgment exceeds unique finalist evidence count")
    if judgment_links < items_with_judgment:
        add_error(errors, "claim-evidence judgment links are fewer than judged finalist evidence items")
    if judgment_links != total:
        add_error(errors, "claim-evidence judgment link count must equal total judgments used")
    if not failed_only and unique_finalists == 0 and attempted > 0 and judged_non_finalists == 0 and judged_automated_ambiguity == 0:
        add_error(errors, "judge-finalists-only live LLM calls occurred with zero finalist evidence and no automated-ambiguity target category")
    if (
        not failed_only
        and judge_finalists_only
        and unique_finalists == 0
        and attempted > 0
        and judged_automated_ambiguity == 0
    ):
        add_error(errors, "judge-finalists-only live LLM calls occurred with zero finalist or automated-ambiguity evidence")
    if (judged_non_finalists > 0 or finalists.get("llm_judgment_target_type") == "non_finalist_or_rejected_evidence") and not allow_non_finalist_debug:
        add_error(errors, "non-finalist/rejected evidence was LLM judged without --allow-non-finalist-llm-debug-judging")
    if run_summary.get("llm_rejudge_ranking_finalists_effective") is True and judged_finalists == 0:
        add_error(errors, "llm_rejudge_ranking_finalists_effective is true without any judged finalist evidence")
    if attempted > 0 and as_float(run_summary.get("evidence_improvement_runtime_seconds")) == 0.0:
        add_error(errors, "live LLM calls occurred but evidence_improvement_runtime_seconds is 0")
    if judged_finalists > unique_finalists:
        add_error(errors, "LLM judged finalist count exceeds unique finalist evidence count")
    if judged_finalists + judged_non_finalists + judged_automated_ambiguity > max(total, attempted + cache_hits):
        add_error(errors, "LLM judgment target counts exceed total available judgments")
    if int(budget.get("llm_live_calls_budget_used") or 0) > int(budget.get("llm_live_calls_budget_total") or 0):
        add_error(errors, "LLM live-call budget used exceeds total")
    if (
        int(budget.get("llm_live_calls_skipped") or 0) > 0
        and int(budget.get("llm_live_calls_planned") or 0) == 0
        and unique_finalists == 0
    ):
        add_error(errors, "llm_judge_accounting counts unused live-call budget as skipped with zero planned finalist calls")
    if (
        int(budget.get("llm_live_call_budget_unused") or 0) > 0
        and attempted == 0
        and not budget.get("llm_no_live_call_reason")
    ):
        add_error(errors, "llm_judge_accounting unused live-call budget requires llm_no_live_call_reason")


def verify_llm_judge_plan(llm_plan, run_summary, errors):
    items = llm_plan.get("plan_items") or []
    live_records = llm_plan.get("live_call_records") or []
    plan_summary = llm_plan.get("summary") or {}
    policy = llm_plan.get("policy") or {}
    # The judge plan owns only evidence-judgment calls. Query-replanner and
    # triage calls remain in the generic LLM totals and must not be compared
    # against this finalist-only plan.
    attempted = int(
        run_summary.get(
            "llm_final_judge_live_calls_attempted",
            run_summary.get("llm_live_calls_attempted"),
        )
        or 0
    )
    planned = int(
        run_summary.get(
            "llm_final_judge_live_calls_planned",
            run_summary.get("llm_live_calls_planned"),
        )
        or 0
    )
    should_judge_items = [item for item in items if item.get("should_judge") is True]
    required_fields = {
        "plan_item_id",
        "evidence_id",
        "claim_id",
        "target_type",
        "allowed_by_judge_finalists_only",
        "identity_tier",
        "evidence_domain",
        "claim_domain",
        "directness",
        "rejection_status",
        "should_judge",
        "skip_reason",
    }
    for item in items:
        for field in required_fields:
            if field not in item:
                add_error(errors, f"llm_judge_plan item missing {field}")
        if item.get("should_judge") is True and item.get("target_type") not in {"finalist", "ranking", "contradiction", "automated_ambiguity"}:
            add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} has invalid should_judge target_type")
        if item.get("should_judge") is False and not item.get("skip_reason"):
            add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} missing skip_reason")
        if item.get("should_judge") is True and item.get("allowed_by_judge_finalists_only") is not True:
            add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} judges evidence blocked by finalist policy")
        eligibility = item.get("eligibility") or {}
        if item.get("eligibility_schema_version"):
            for field in (
                "candidate_identity_exact", "scientific_domain_correct",
                "passage_present", "material_to_selected_leaf",
                "could_change_leaf_or_parent",
                "stable_judgment_eligibility_key",
            ):
                if field not in eligibility:
                    add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} eligibility missing {field}")
            if not item.get("canonical_record_id") or not item.get("passage_sha256") or not item.get("judgment_schema_version"):
                add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} lacks stable judgment dedup identity")
            if item.get("should_judge") is True and eligibility.get("eligible") is not True:
                add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} judged an ineligible passage")
            if item.get("should_judge") is False and eligibility.get("eligible") is True:
                add_error(errors, f"llm_judge_plan item {item.get('plan_item_id')} skipped an LLM-eligible ambiguous passage")
    if should_judge_items and run_summary.get("llm_judge_enabled") is False:
        add_error(errors, "production LLM judge is disabled while scientifically eligible evidence exists")
    if int(plan_summary.get("llm_live_calls_attempted") or 0) != attempted:
        add_error(errors, "llm_judge_plan live attempts contradict report summary")
    if int(plan_summary.get("llm_live_calls_planned") or 0) != planned:
        add_error(errors, "llm_judge_plan planned calls contradict report summary")
    failed_only = (
        attempted > 0
        and int(run_summary.get("llm_live_calls_succeeded") or 0) == 0
        and int(run_summary.get("llm_judgments_total_used") or 0) == 0
    )
    if not failed_only and attempted > len(should_judge_items):
        add_error(errors, "live LLM calls exceeded llm_judge_plan should_judge items")
    if not failed_only and attempted > 0 and len(live_records) < attempted:
        add_error(errors, "live LLM calls lack matching llm_judge_plan live_call_records")
    plan_ids = {item.get("plan_item_id") for item in should_judge_items}
    allow_non_finalist_debug = bool(
        run_summary.get("allow_non_finalist_llm_debug_judging")
        or policy.get("allow_non_finalist_llm_debug_judging")
    )
    for record in live_records:
        if not record.get("plan_item_id"):
            add_error(errors, "llm_judge_plan live_call_record missing plan_item_id")
        if record.get("allowed_by_plan") is not True:
            add_error(errors, "llm_judge_plan live_call_record missing allowed_by_plan=true")
        if record.get("plan_item_id") not in plan_ids:
            add_error(errors, "llm_judge_plan live_call_record references non-judgeable plan item")
        if record.get("target_type") not in {"finalist", "ranking", "contradiction", "automated_ambiguity"} and not allow_non_finalist_debug:
            add_error(errors, "llm_judge_plan live_call_record targets non-finalist evidence without debug opt-in")


def claim_trace_token(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")


def verify_iterative_fetch_trace(iterative_trace, run_summary, report, errors):
    enabled = bool(iterative_trace.get("enabled"))
    precision = run_summary.get("effective_precision_profile", run_summary.get("precision_profile", "standard"))
    disabled_reason = iterative_trace.get("iterative_fetch_disabled_reason") or run_summary.get("iterative_fetch_disabled_reason")
    literature_attempted = bool(run_summary.get("literature_target_attempted"))
    if precision == "standard" and enabled and not run_summary.get("enable_iterative_fetch"):
        add_error(errors, "iterative_fetch_trace enabled in standard mode without --enable-iterative-fetch")
    if precision == "literature-90" and literature_attempted and iterative_trace.get("enabled") is not True:
        if disabled_reason != "explicitly_disabled_by_cli":
            add_error(errors, "literature-90 attempted claims require iterative_fetch_trace enabled or an explicit disable reason")
    for field in ("max_fetch_iterations_per_claim", "max_queries_per_iteration", "max_records_per_iteration", "max_fulltexts_per_claim", "max_live_llm_per_claim"):
        if enabled and field not in (iterative_trace.get("bounds") or {}):
            add_error(errors, f"iterative_fetch_trace bounds missing {field}")
    if enabled and precision == "literature-90":
        bounds = iterative_trace.get("bounds") or {}
        for field, default in (
            ("max_fetch_iterations_per_claim", 2),
            ("max_queries_per_iteration", 2),
            ("max_records_per_iteration", 5),
        ):
            if int(bounds.get(field) or 0) <= 0:
                add_error(errors, f"literature-90 iterative_fetch_trace has no positive {field} bound (default {default})")

    required_iteration_fields = (
        "claim_id", "query_id", "iteration_number", "query", "query_reason", "records_found",
        "records_after_identity_filter", "records_after_domain_filter",
        "records_after_directness_filter", "rejection_reason_counts",
        "refined_next_query", "refinement_trigger", "query_diff_reason",
        "confidence_before", "confidence_after", "stop_reason",
    )
    iterations = iterative_trace.get("iterations") or []
    by_claim = {}
    for trace in iterations:
        for field in required_iteration_fields:
            if field not in trace or trace.get(field) is None:
                add_error(errors, f"iterative_fetch_trace row for {trace.get('claim_id')} missing {field}")
        token = claim_trace_token(trace.get("claim_id"))
        by_claim.setdefault(token, []).append(trace)
        if int(trace.get("records_after_domain_filter") or 0) > int(trace.get("records_after_identity_filter") or 0):
            add_error(errors, f"{trace.get('claim_id')}: iterative domain-filter count exceeds identity-filter count")
        if int(trace.get("records_after_directness_filter") or 0) > int(trace.get("records_after_domain_filter") or 0):
            add_error(errors, f"{trace.get('claim_id')}: iterative directness-filter count exceeds domain-filter count")
        if int(trace.get("iteration_number") or 0) > 1 and (
            not trace.get("refinement_trigger") or not trace.get("query_diff_reason")
        ):
            add_error(errors, f"{trace.get('claim_id')}: refined iteration lacks trigger/diff reason")

    leaf_iteration_traces = iterative_trace.get("leaf_iteration_traces")
    if enabled and precision == "literature-90" and literature_attempted and not isinstance(leaf_iteration_traces, list):
        add_error(errors, "literature-90 execution is missing canonical leaf_iteration_traces")
        leaf_iteration_traces = []
    if leaf_iteration_traces is not None and not isinstance(leaf_iteration_traces, list):
        add_error(errors, "iterative_fetch_trace leaf_iteration_traces must be a list")
        leaf_iteration_traces = []
    seen_leaf_trace_ids = set()
    leaf_traces_by_id = {}
    required_leaf_trace_fields = (
        "trace_id", "leaf_claim_id", "iteration", "query_slot_ids", "logical_query_ids",
        "backend_request_ids", "records_returned", "identity_survivors", "domain_survivors",
        "directness_survivors", "confidence_before", "confidence_after", "next_action",
        "iteration_outcome",
    )
    for trace in leaf_iteration_traces or []:
        for field in required_leaf_trace_fields:
            if field not in trace or trace.get(field) is None:
                add_error(errors, f"leaf iteration trace {trace.get('trace_id')} missing {field}")
        trace_id = trace.get("trace_id")
        if trace_id in seen_leaf_trace_ids:
            add_error(errors, f"duplicate leaf iteration trace {trace_id}")
        seen_leaf_trace_ids.add(trace_id)
        leaf_traces_by_id.setdefault(trace.get("leaf_claim_id"), []).append(trace)
        if not isinstance(trace.get("query_slot_ids"), list) or not isinstance(trace.get("logical_query_ids"), list) or not isinstance(trace.get("backend_request_ids"), list):
            add_error(errors, f"leaf iteration trace {trace_id} has non-list canonical ID fields")
        survivors = [
            int(trace.get("identity_survivors") or 0),
            int(trace.get("domain_survivors") or 0),
            int(trace.get("directness_survivors") or 0),
        ]
        if any(later > earlier for earlier, later in zip(survivors, survivors[1:])):
            add_error(errors, f"leaf iteration trace {trace_id} has non-monotonic survivor counts")
        if trace.get("iteration_outcome") == "pending_replan" and trace.get("next_action") != "run_bounded_query_replanner":
            add_error(errors, f"leaf iteration trace {trace_id} pending outcome lacks executable replanner action")

    # Every externally executed score leaf must have a leaf-scoped trace. This
    # prevents a parent-level terminal state from hiding an unfinished child.
    if enabled and precision == "literature-90":
        for phage in report.get("ranked_phages") or []:
            external_route = phage.get("external_evidence_route") or {}
            for leaf_id, leaf_route in (external_route.get("leaf_routes") or {}).items():
                attempted_leaf = bool(
                    leaf_route.get("route_state") == "attempted"
                    or int(leaf_route.get("logical_queries_executed") or 0) > 0
                    or int(leaf_route.get("backend_requests_executed") or 0) > 0
                )
                if attempted_leaf and not leaf_traces_by_id.get(leaf_id):
                    add_error(errors, f"{phage.get('phage_id')}/{leaf_id}: executed score leaf has no leaf iteration trace")

    allowed_exhaustion_stops = {
        "zero_records_after_retry",
        "no_direct_candidates_after_retry",
        "query_budget_exhausted",
        "structured_provenance_required",
        "external_assay_required",
        "direct_candidate_found",
        "scope_policy_ended",
        "duplicate_saturation_zero_novelty",
        "query_rejected_before_execution",
        "no_materially_novel_strategy_after_replanner_execution",
        "hard_global_runtime_budget_reached",
        "hard_global_API_budget_reached",
        "literature_cannot_resolve_claim",
        "automated_routes_exhausted_after_stagnation",
        "global_hard_guard_reached",
        "technical_capability_blocker",
        "backend_unavailable",
        "evidence_found_but_not_claim_resolving",
    }
    post_records = (report.get("post_fulltext_candidate_trace") or {}).get("records") or []
    for phage in report.get("ranked_phages") or []:
        reliability = phage.get("score_reliability_external") or {}
        maturity = phage.get("score_reliability_maturity") or {}
        for field in (
            "confidence_in_external_score_verdict",
            "confidence_that_customer_grade_is_not_established",
            "confidence_in_product_maturity_classification",
        ):
            if field not in reliability or field not in maturity:
                add_error(errors, f"{phage.get('phage_id')}: maturity contract is missing {field}")
        candidate = str(phage.get("phage_id") or "")
        material_leaf_ids = {
            str(spec.get("claim_id"))
            for spec in (phage.get("claim_spec_contract") or {}).get("material_claim_specs") or []
            if spec.get("claim_id")
        }
        manual_ids = sorted({
            str(record.get("evidence_id"))
            for record in post_records
            if record.get("terminal_fate") == "manual_review"
            and str(record.get("claim_id") or "").startswith(f"{candidate}_")
            and str(
                record.get("primary_leaf_claim_id")
                or record.get("leaf_claim_id")
                or record.get("claim_id")
                or ""
            ) in material_leaf_ids
            and record.get("evidence_id")
        })
        if manual_ids:
            reported_ids = sorted(str(item) for item in reliability.get("manual_review_evidence_ids") or [])
            if reliability.get("manual_review_required") is not True or reported_ids != manual_ids:
                add_error(errors, f"{candidate}: candidate manual-review state is not derived from canonical post-fulltext records")

    for ledger_row in report.get("evidence_improvement_ledger") or []:
        if not ledger_row.get("literature_target_attempted"):
            continue
        token = claim_trace_token(ledger_row.get("claim_id"))
        claim_iterations = sorted(by_claim.get(token, []), key=lambda row: int(row.get("iteration_number") or 0))
        if ledger_row.get("improvement_status") in ATTEMPTED_EXHAUSTED_STATUSES and not claim_iterations:
            add_error(errors, f"{ledger_row.get('claim_id')}: exhausted literature claim has no iteration trace")
            continue
        first_iteration = [row for row in claim_iterations if int(row.get("iteration_number") or 0) == 1]
        first_zero = bool(first_iteration) and sum(int(row.get("records_found") or 0) for row in first_iteration) == 0
        retried = any(int(row.get("iteration_number") or 0) >= 2 for row in claim_iterations)
        if (
            first_zero
            and not retried
            and disabled_reason != "explicitly_disabled_by_cli"
            and not report.get("offline_screening_only")
        ):
            add_error(errors, f"{ledger_row.get('claim_id')}: zero-record literature search was exhausted without a refined retry")
        if ledger_row.get("improvement_status") in ATTEMPTED_EXHAUSTED_STATUSES and claim_iterations:
            final_stop = claim_iterations[-1].get("stop_reason")
            independent_screen_boundary = independent_sequence_screen_capability_boundary(ledger_row)
            if final_stop not in allowed_exhaustion_stops and not (
                final_stop == "terminal_evidence_insufficient" and independent_screen_boundary
            ):
                add_error(errors, f"{ledger_row.get('claim_id')}: exhausted iterative search has invalid final stop reason {final_stop}")
            configured_iterations = int((iterative_trace.get("bounds") or {}).get("max_fetch_iterations_per_claim") or 0)
            actual_iteration_count = len({int(row.get("iteration_number") or 0) for row in claim_iterations})
            explicit_early_terminal_stops = {
                "zero_records_after_retry", "no_direct_candidates_after_retry",
                "structured_provenance_required", "external_assay_required",
                "direct_candidate_found", "scope_policy_ended",
            }
            if independent_screen_boundary:
                explicit_early_terminal_stops.add("terminal_evidence_insufficient")
            bounded_budget_terminal = bool(
                final_stop == "query_budget_exhausted"
                and ledger_row.get("more_fetching_allowed_by_current_budget") is False
                and ledger_row.get("evidence_exhaustion_reason") == "bounded_search_exhausted"
            )
            if (
                configured_iterations
                and actual_iteration_count < configured_iterations
                and final_stop not in explicit_early_terminal_stops
                and not bounded_budget_terminal
            ):
                add_error(errors, f"{ledger_row.get('claim_id')}: search called exhausted before configured iterations without explicit terminal rule")
        if claim_iterations:
            final_iteration = claim_iterations[-1]
            confidence_after = as_float(ledger_row.get("confidence_after_improvement"))
            target = as_float(ledger_row.get("target_confidence") or CUSTOMER_GRADE_THRESHOLD)
            if (
                confidence_after < target
                and final_iteration.get("refined_next_query") is True
                and not any(int(row.get("iteration_number") or 0) > int(final_iteration.get("iteration_number") or 0) for row in claim_iterations)
            ):
                add_error(errors, f"{ledger_row.get('claim_id')}: refinement was scheduled but no changed next iteration ran")


def verify_adaptive_evidence_allocation(
    allocation,
    gain_artifact,
    iterative_trace,
    post_fulltext_trace,
    report,
    errors,
):
    expected_schema = "2026-08-02.adaptive-evidence-allocation-v1"
    expected_owner = "AdaptiveEvidenceAllocationOwner"
    if allocation.get("schema_version") != expected_schema:
        add_error(errors, "adaptive evidence allocation has an unknown schema version")
    if allocation.get("decision_owner") != expected_owner:
        add_error(errors, "adaptive evidence allocation lacks its canonical decision owner")
    if gain_artifact.get("schema_version") != expected_schema:
        add_error(errors, "evidence-gain artifact schema contradicts adaptive allocation")
    if gain_artifact.get("decision_owner") != expected_owner:
        add_error(errors, "evidence-gain artifact lacks canonical allocation ownership")
    allocation_rounds = allocation.get("evidence_gain_rounds") or []
    if without_canonical_metadata(gain_artifact.get("rounds") or []) != without_canonical_metadata(allocation_rounds):
        add_error(errors, "evidence-gain artifact contradicts canonical allocation ledger")

    claims = allocation.get("claims") or {}
    for claim_id, claim in claims.items():
        initial = claim.get("initial_soft_allocation") or {}
        current = claim.get("current_soft_allocation") or {}
        for field in (
            "logical_queries", "backend_calls", "retrieved_records",
            "fulltext_attempts", "query_replans", "llm_adjudications",
            "elapsed_seconds",
        ):
            if field not in initial or field not in current:
                add_error(errors, f"{claim_id}: adaptive allocation is missing {field}")
            elif int(current.get(field) or 0) < int(initial.get(field) or 0):
                add_error(errors, f"{claim_id}: extended allocation is below its initial allocation")

    seen_ids = set()
    granted_strategy_by_claim = set()
    for decision in allocation.get("extension_decisions") or []:
        decision_id = decision.get("extension_decision_id")
        if not decision_id or decision_id in seen_ids:
            add_error(errors, "adaptive allocation contains a duplicate or missing extension decision ID")
        seen_ids.add(decision_id)
        for field in (
            "candidate_id", "claim_id", "previous_allocation", "new_allocation",
            "extension_reason", "strategy_being_funded", "evidence_gain_signals",
            "remaining_hard_guard_capacity", "decision_owner", "schema_version",
        ):
            if field not in decision or decision.get(field) is None:
                add_error(errors, f"{decision.get('claim_id')}: extension decision missing {field}")
        if decision.get("decision_owner") != expected_owner or decision.get("schema_version") != expected_schema:
            add_error(errors, f"{decision.get('claim_id')}: extension decision ownership/schema mismatch")
        strategy = decision.get("strategy_being_funded") or {}
        signature = strategy.get("strategy_signature")
        if decision.get("granted"):
            key = (decision.get("claim_id"), signature)
            if not signature or key in granted_strategy_by_claim:
                add_error(errors, f"{decision.get('claim_id')}: repeated equivalent strategy counted as novelty")
            granted_strategy_by_claim.add(key)
            previous = decision.get("previous_allocation") or {}
            new = decision.get("new_allocation") or {}
            if not any(int(new.get(field) or 0) > int(previous.get(field) or 0) for field in previous):
                add_error(errors, f"{decision.get('claim_id')}: granted extension did not extend a soft allocation")
            if not decision.get("evidence_gain_signals"):
                add_error(errors, f"{decision.get('claim_id')}: extension lacks evidence-gain provenance")
        elif decision.get("extension_reason") == "duplicate_strategy_not_materially_novel" and decision.get("new_allocation") != decision.get("previous_allocation"):
            add_error(errors, f"{decision.get('claim_id')}: duplicate strategy changed allocation")

    controller_stop = str(
        (iterative_trace.get("controller") or {}).get("stop_reason")
        or iterative_trace.get("stop_reason")
        or ""
    )
    legacy_soft_stops = {
        "query_budget_exhausted", "no_direct_candidates_after_retry",
        "zero_records_after_retry",
    }
    if controller_stop in legacy_soft_stops and any(
        row.get("granted") for row in allocation.get("extension_decisions") or []
    ):
        add_error(errors, "claim stopped on a soft allocation after adaptive extension became applicable")
    if controller_stop == "global_hard_guard_reached" and not any(
        row.get("exhausted_hard_guards")
        for row in allocation.get("extension_decisions") or []
    ):
        add_error(errors, "global hard-guard stop has no exhausted hard capacity")
    if controller_stop == "automated_routes_exhausted_after_stagnation" and any(
        claim.get("consecutive_stagnant_rounds", 0) < int(allocation.get("stagnation_round_limit") or 2)
        and claim.get("final_stop_reason") == "automated_routes_exhausted_after_stagnation"
        for claim in claims.values()
    ):
        add_error(errors, "scientific stagnation stop lacks the configured stagnant rounds")

    for record in (post_fulltext_trace.get("records") or []):
        attempts = record.get("canonical_fulltext_route_attempts") or []
        keys = [
            (str(row.get("source") or "").lower(), str(row.get("stable_source_identifier") or "").lower())
            for row in attempts
        ]
        if len(keys) != len(set(keys)):
            add_error(errors, f"{record.get('evidence_id')}: duplicate full-text retry used the same source route")
        for index, attempt in enumerate(attempts):
            for field in (
                "source", "stable_source_identifier", "access_result",
                "content_type", "failure_category", "another_supported_route_remains",
            ):
                if field not in attempt:
                    add_error(errors, f"{record.get('evidence_id')}: full-text attempt missing {field}")
            if attempt.get("another_supported_route_remains") and index + 1 >= len(attempts):
                add_error(errors, f"{record.get('evidence_id')}: full-text route claims an unavailable next route")


def verify_post_fulltext_candidate_trace(trace, report, errors):
    if not isinstance(trace.get("records"), list):
        add_error(errors, "post_fulltext_candidate_trace.json missing records")
        return
    trace_summary = trace.get("summary") or {}
    records = trace.get("records") or []
    retrieval_occurrences = trace.get("retrieval_occurrences") or []
    canonical_report = bool(report.get("canonical_state_hash"))
    consumed_resolving_link_ids = {
        str(link.get("evidence_link_id"))
        for link in report.get("evidence_claim_links") or []
        if (
            link.get("evidence_link_id")
            and link.get("consumed")
            and link.get("evidence_link_verdict") in {
                "supports", "weakens", "contradicts",
            }
        )
    }
    required = (
        "claim_id", "evidence_id", "title", "source", "prefilter_pass_reason",
        "pdf_or_fulltext_checked", "final_status", "final_rejection_reason",
        "failed_identity", "failed_domain", "failed_directness",
        "failed_proof_strength", "failed_fulltext", "fulltext_checked",
        "llm_triage_used", "automated_actions_complete",
        "automated_action_pending", "automated_adjudication",
        "identity_result", "domain_result", "directness_result", "fulltext_result",
        "final_route", "exact_rejection_reason",
        "identity_match", "domain_match", "claim_directness", "proof_strength",
    )
    if canonical_report:
        required += (
            "raw_occurrence_id", "raw_occurrence_count", "canonical_record_id",
            "prefilter_record_id", "triage_record_id", "terminal_fate",
            "evidence_terminal_fate", "exact_identity_terminal_fate",
            "terminal_fate_count", "prefilter_stage", "fulltext_stage",
            "triage_stage", "terminal_stage", "lineage", "leaf_claim_id",
            "metadata_validation", "metadata_conflict", "metadata_conflict_fields",
            "run_id", "origin", "logical_query_id", "backend_request_id",
        )
    canonical_fate_keys = set()
    terminal_fate_counts = {}
    for row in records:
        for field in required:
            if field not in row:
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} missing {field}")
        resolving = row.get("terminal_fate") == "accepted_resolving_evidence"
        if not resolving and not row.get("final_rejection_reason"):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} lacks a final disposition reason")
        if resolving and row.get("final_rejection_reason"):
            add_error(errors, f"post-fulltext resolving record {row.get('evidence_id')} has a rejection reason")
        if resolving and (
            not row.get("consumed_evidence_link_ids")
            or not row.get("durable_consumers")
        ):
            add_error(
                errors,
                f"post-fulltext resolving record {row.get('evidence_id')} "
                "has no durable consumed EvidenceClaimLink",
            )
        if resolving and not set(map(
            str, row.get("consumed_evidence_link_ids") or []
        )).issubset(consumed_resolving_link_ids):
            add_error(
                errors,
                f"post-fulltext resolving record {row.get('evidence_id')} "
                "names a link that is not consumed resolving evidence",
            )
        if resolving:
            for link_id in row.get(
                "consumed_evidence_link_ids"
            ) or []:
                link = next((
                    item
                    for item in report.get(
                        "evidence_claim_links"
                    )
                    or []
                    if str(item.get("evidence_link_id"))
                    == str(link_id)
                ), None)
                if (
                    not link
                    or str(
                        link.get("target_leaf_claim_id") or ""
                    )
                    != str(row.get("claim_id") or "")
                    or str(
                        link.get("candidate_id")
                        or str(
                            link.get(
                                "target_leaf_claim_id"
                            )
                            or ""
                        ).split("_", 1)[0]
                    )
                    != str(row.get("candidate_id") or "")
                ):
                    add_error(
                        errors,
                        "consumed EvidenceClaimLink does not match "
                        "its exact candidate/claim fate",
                    )
            if (
                row.get("projection_origin")
                == "current_run_cross_claim_revalidation"
            ):
                lineage = row.get(
                    "acquisition_revalidation_lineage"
                ) or {}
                for field in (
                    "original_acquisition_run_id",
                    "current_revalidation_run_id",
                    "original_query_leaf_claim_id",
                    "current_target_leaf_claim_id",
                    "applicability_judgment",
                    "final_current_run_fate",
                    "current_evidence_link_id",
                    "durable_consumer",
                ):
                    if not lineage.get(field):
                        add_error(
                            errors,
                            "cross-claim resolving projection lacks "
                            f"{field}",
                        )
        if not resolving and not row.get("exact_rejection_reason"):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} lacks an exact terminal disposition reason")
        if row.get("final_route") not in {
            "resolving_evidence", "context_only", "rejected",
            "terminal_limitation",
        }:
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has invalid final_route {row.get('final_route')}")
        if not resolving and not any(
            row.get(field)
            for field in (
                "failed_identity", "failed_domain", "failed_directness",
                "failed_proof_strength", "failed_fulltext",
            )
        ):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has no classified failure")
        if row.get("final_status") != row.get("terminal_fate"):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} final status and fate disagree")
        if row.get("automated_actions_complete") is not True:
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has incomplete automated adjudication")
        if row.get("automated_action_pending") is not False:
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} retains pending automated work")
        adjudication = row.get("automated_adjudication") or {}
        if (
            adjudication.get("state") != "completed"
            or adjudication.get("final_fate") != row.get("terminal_fate")
            or adjudication.get("further_automated_action_available") is not False
        ):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has an incomplete adjudication trace")
        if (
            row.get("terminal_fate") == "terminal_unavailable_fulltext"
            and (adjudication.get("fulltext_retrieval") or {}).get("attempted") is not True
        ):
            add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} terminalized without a full-text attempt")
        if canonical_report:
            canonical_record_id = row.get("canonical_record_id")
            canonical_fate_key = (
                row.get("candidate_id"),
                row.get("claim_id"),
                canonical_record_id,
            )
            terminal_fate = row.get("terminal_fate")
            if canonical_fate_key in canonical_fate_keys:
                add_error(
                    errors,
                    f"post-fulltext candidate {row.get('evidence_id')} "
                    "repeats a candidate/claim canonical fate",
                )
            canonical_fate_keys.add(canonical_fate_key)
            if terminal_fate not in AUTOMATED_RECORD_FATES:
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has invalid terminal_fate")
            if row.get("evidence_terminal_fate") not in AUTOMATED_RECORD_FATES:
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} has invalid evidence terminal fate")
            if row.get("exact_identity_terminal_fate") != row.get("evidence_terminal_fate"):
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} exact-identity terminal fate is inconsistent")
            if row.get("terminal_fate_count") != 1:
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} does not have exactly one terminal fate")
            terminal_fate_counts[terminal_fate] = terminal_fate_counts.get(terminal_fate, 0) + 1
            lineage = row.get("lineage") or {}
            for field in ("raw_occurrence_id", "canonical_record_id", "prefilter_record_id", "fulltext_record_id", "triage_record_id", "terminal_fate"):
                if lineage.get(field) != row.get(field if field != "fulltext_record_id" else "canonical_record_id"):
                    add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} lineage {field} is inconsistent")
            if row.get("metadata_conflict") is True and resolving:
                add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} uses metadata-conflicted evidence")
            for field in ("run_id", "origin", "logical_query_id", "backend_request_id", "canonical_record_id"):
                if not row.get(field):
                    add_error(errors, f"post-fulltext candidate {row.get('evidence_id')} missing occurrence field {field}")

    run_summary = summary(report)
    selected = int(run_summary.get("records_selected_for_pdf") or 0)
    reported_checked = int(
        trace_summary.get(
            "retrieved_records_checked",
            trace_summary.get("directness_candidates_checked"),
        )
        or 0
    )
    reported_finalists = int(trace_summary.get("finalist_records") or 0)
    if reported_checked != len(records):
        add_error(errors, "post-fulltext candidate summary count does not match trace rows")
    if reported_finalists != sum(
        1 for row in records
        if row.get("terminal_fate") == "accepted_resolving_evidence"
    ):
        add_error(errors, "post-fulltext finalist summary count does not match trace rows")
    if canonical_report:
        if not isinstance(
            trace.get("retrieval_occurrences"), list
        ):
            add_error(
                errors,
                "post-fulltext trace lacks the canonical retrieval "
                "occurrence ledger",
            )
        occurrence_ids = [
            occurrence.get("raw_occurrence_id")
            for occurrence in retrieval_occurrences
        ]
        if (
            len(occurrence_ids)
            != len(set(occurrence_ids))
            or any(not occurrence_id for occurrence_id in occurrence_ids)
        ):
            add_error(
                errors,
                "retrieval occurrence ledger has missing or duplicate "
                "raw occurrence IDs",
            )
        if int(trace_summary.get("raw_occurrences_checked") or 0) != len(
            retrieval_occurrences
        ):
            add_error(
                errors,
                "post-fulltext summary does not reconcile the "
                "retrieval occurrence ledger",
            )
        projection_ids = {
            row.get("candidate_claim_projection_id")
            or row.get("canonical_fate_id")
            for row in records
        }
        for occurrence in retrieval_occurrences:
            occurrence_projection_ids = set(
                occurrence.get(
                    "candidate_claim_projection_ids"
                )
                or []
            )
            if not occurrence.get("canonical_paper_record_id"):
                add_error(
                    errors,
                    "retrieval occurrence lacks a canonical paper "
                    "record",
                )
            if not occurrence_projection_ids:
                add_error(
                    errors,
                    "retrieval occurrence has no candidate/claim "
                    "projection",
                )
            elif not occurrence_projection_ids.issubset(
                projection_ids
            ):
                add_error(
                    errors,
                    "retrieval occurrence references an unknown "
                    "candidate/claim projection",
                )
        if int(trace_summary.get("canonical_records") or 0) != len(canonical_fate_keys):
            add_error(errors, "post-fulltext canonical record count does not match trace rows")
        if trace_summary.get("fresh_terminal_fates") != terminal_fate_counts:
            add_error(errors, "post-fulltext fresh terminal fates do not match trace rows")
        reused_fates = trace_summary.get("reused_terminal_fates")
        all_fates = trace_summary.get("all_terminal_fates")
        if not isinstance(reused_fates, dict) or not isinstance(all_fates, dict):
            add_error(errors, "post-fulltext trace must expose fresh_terminal_fates, reused_terminal_fates, and all_terminal_fates")
        else:
            expected_all = dict(terminal_fate_counts)
            for fate, count in reused_fates.items():
                expected_all[fate] = expected_all.get(fate, 0) + int(count or 0)
            if all_fates != expected_all or trace_summary.get("terminal_fate_counts") != all_fates:
                add_error(errors, "post-fulltext all terminal fate counts do not reconcile fresh plus reused records")
        if trace_summary.get("one_terminal_fate_per_canonical_record") is not True:
            add_error(errors, "post-fulltext trace does not assert one terminal fate per canonical record")
        current_occurrences = [
            row
            for row in (
                (report.get("query_budget_accounting") or {}).get(
                    "canonical_record_ledger"
                )
                or []
            )
            if row.get("origin") == "current_fetch"
        ]
        occurrence_ids_from_query_ledger = {
            row.get("raw_occurrence_id")
            for row in current_occurrences
        }
        occurrence_projection_keys = {
            (
                projection.get("candidate_id"),
                projection.get("claim_id"),
                row.get("canonical_record_id"),
            )
            for row in current_occurrences
            for projection in (
                row.get("candidate_claim_final_fates") or []
            )
        }
        if current_occurrences and set(occurrence_ids) != (
            occurrence_ids_from_query_ledger
        ):
            add_error(
                errors,
                "post-fulltext fate trace does not exactly reconcile "
                "the canonical retrieval occurrence ledger",
            )
        if (
            occurrence_projection_keys
            and canonical_fate_keys != occurrence_projection_keys
        ):
            add_error(
                errors,
                "post-fulltext candidate/claim projections do not "
                "match the canonical retrieval ledger",
            )
    if selected > 0 and reported_checked == 0:
        add_error(errors, "directness candidates with zero finalists require post-fulltext failure trace")
    if selected > reported_checked:
        add_error(errors, "post-fulltext trace omits selected directness candidates")
    if reported_checked > 0 and reported_finalists == 0:
        if any(not row.get("final_rejection_reason") for row in records):
            add_error(errors, "zero-finalist post-fulltext trace lacks per-record failure reasons")
        if not trace_summary.get("plain_language_summary"):
            add_error(errors, "zero-finalist post-fulltext trace lacks report summary wording")
    report_summary = report.get("post_fulltext_candidate_summary") or {}
    if report_summary and report_summary != trace_summary:
        add_error(errors, "post-fulltext report summary contradicts post_fulltext_candidate_trace.json")

    effective = run_summary.get("effective_precision_profile", run_summary.get("precision_profile"))
    attempted = int(run_summary.get("literature_90_attempted_claims") or 0)
    skipped_standard = int(
        run_summary.get("skipped_by_standard_policy")
        or run_summary.get("literature_90_skipped_fast_mode_claims")
        or 0
    )
    if effective == "literature-90" and attempted > 0 and skipped_standard != 0:
        add_error(errors, "attempted literature-90 run reports nonzero skipped_by_standard_policy")


def verify_llm_triage_trace(trace, report, markdown_text, errors):
    if trace.get("stage_name") != "llm_borderline_triage":
        add_error(errors, "llm_triage_trace.json has the wrong stage name")
    triage_summary = trace.get("summary") or {}
    items = trace.get("items")
    if not isinstance(items, list):
        add_error(errors, "llm_triage_trace.json missing items")
        return
    required_summary = (
        "llm_triage_enabled", "llm_triage_candidates", "llm_triage_calls_planned",
        "llm_triage_calls_attempted", "llm_triage_live_calls_attempted",
        "llm_final_judge_live_calls_attempted", "llm_total_live_calls_attempted", "llm_triage_to_finalist",
        "llm_triage_to_automated_terminal", "llm_triage_to_rejected",
        "llm_triage_skip_reason", "max_llm_triage_calls_per_claim",
        "max_llm_triage_calls_total", "triage_wording", "final_judge_wording",
        "confidence_delta_allowed",
    )
    for field in required_summary:
        if field not in triage_summary:
            add_error(errors, f"llm_triage_trace summary missing {field}")
    if triage_summary.get("confidence_delta_allowed") is not False:
        add_error(errors, "LLM triage summary allows direct confidence changes")
    allowed_decisions = AUTOMATED_RECORD_FATES
    required_item = (
        "claim_id", "evidence_id", "title", "source", "deterministic_prefilter_reason",
        "ambiguity_type", "excerpt_used", "llm_triage_decision", "llm_triage_reason",
        "route_after_triage", "terminal_result", "terminal_reason", "final_route",
        "requires_deterministic_reaudit",
        "confidence_delta_allowed",
    )
    allowed_ambiguities = {
        "exact_canonical_name_ambiguity",
        "derivative_versus_exact_ambiguity",
        "fulltext_directness_ambiguity",
    }
    allowed_routes_after_triage = {
        "candidate_for_reaudit", "context_only", "rejected",
        "terminal_limitation", "technical_failure",
        "deterministic_route_preserved",
    }
    terminal_results = {
        "accepted_resolving_evidence", "accepted_context_only",
        "context_only", "rejected", "terminal_limitation",
        "technical_failure", "terminal_automated_adjudication_failure",
        "deterministic_route_preserved",
        "rejected_wrong_identity", "rejected_wrong_domain",
        "rejected_insufficient_claim_relevance",
        "rejected_unreliable_or_low_quality",
        "terminal_unavailable_fulltext",
    }
    by_claim = {}
    for item in items:
        for field in required_item:
            if field not in item:
                add_error(errors, f"LLM triage item {item.get('evidence_id')} missing {field}")
        decision = item.get("llm_triage_decision")
        if decision is not None and decision not in allowed_decisions:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} has invalid decision {decision}")
        if item.get("ambiguity_type") not in allowed_ambiguities:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} is outside allowed ambiguity classes")
        if item.get("route_after_triage") == "finalist_reaudit_candidate" or item.get("final_route") == "finalist_reaudit_candidate":
            add_error(errors, f"LLM triage item {item.get('evidence_id')} uses removed finalist_reaudit_candidate state")
        if item.get("route_after_triage") not in allowed_routes_after_triage:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} has invalid post-triage route")
        if item.get("llm_status") == "ok" and item.get("terminal_result") not in terminal_results:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} lacks a terminal re-audit result")
        if item.get("llm_status") != "ok" and not (
            item.get("skip_reason")
            or item.get("llm_skip_reason")
            or triage_summary.get("llm_triage_skip_reason")
            or item.get("terminal_result")
        ):
            add_error(errors, f"LLM triage item {item.get('evidence_id')} lacks an executed verdict or explicit skip reason")
        if item.get("terminal_result") in terminal_results and item.get("final_route") != item.get("terminal_result"):
            add_error(errors, f"LLM triage item {item.get('evidence_id')} final_route contradicts terminal_result")
        if item.get("confidence_delta_allowed") is not False:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} allows confidence delta")
        if as_float(item.get("confidence_delta")) != 0.0:
            add_error(errors, f"LLM triage item {item.get('evidence_id')} directly raises confidence")
        if decision == "accepted_resolving_evidence" and (
            item.get("route_after_triage") != "candidate_for_reaudit"
            or item.get("requires_deterministic_reaudit") is not True
        ):
            add_error(errors, f"LLM triage direct candidate {item.get('evidence_id')} bypasses finalist re-audit")
        if (
            decision == "accepted_resolving_evidence"
            and not item.get("deterministic_reaudit_evidence_id")
        ):
            add_error(errors, f"LLM triage direct candidate {item.get('evidence_id')} lacks deterministic re-audit trace")
        structured = item.get("structured_adjudication") or {}
        if decision == "accepted_resolving_evidence" and (
            structured.get("candidate_identity_applicability") != "exact_candidate"
            or structured.get("target_claim_applicability") != "direct"
            or structured.get("passage_sufficiency") != "sufficient"
            or structured.get("experimental_system_relevance") != "natural_candidate"
            or structured.get("evidence_direction") not in {
                "supports", "weakens", "contradicts",
            }
            or structured.get("confidence_strength") == "low"
        ):
            add_error(
                errors,
                f"LLM triage item {item.get('evidence_id')} has mutually "
                "incompatible accepted-resolving fields",
            )
        deterministic_fate = item.get("deterministic_terminal_fate")
        if deterministic_fate:
            judgment = item.get("llm_judgment") or {}
            if (
                judgment.get("scientifically_appropriate") is not False
                or judgment.get("executed") is not False
                or item.get("live_call_attempted") is not False
                or item.get("attempt_ids")
                or item.get("live_call_id")
                or item.get("route_after_triage") == "technical_failure"
            ):
                add_error(
                    errors,
                    f"LLM triage item {item.get('evidence_id')} retains an "
                    "active LLM route after deterministic terminal rejection",
                )
        by_claim[item.get("claim_id")] = by_claim.get(item.get("claim_id"), 0) + int(item.get("llm_status") == "ok")

    candidates = int(triage_summary.get("llm_triage_candidates") or 0)
    planned = int(triage_summary.get("llm_triage_calls_planned") or 0)
    attempted = int(triage_summary.get("llm_triage_calls_attempted") or 0)
    enabled = bool(triage_summary.get("llm_triage_enabled"))
    per_claim_limit = int(triage_summary.get("max_llm_triage_calls_per_claim") or 0)
    total_limit = int(triage_summary.get("max_llm_triage_calls_total") or 0)
    if int(triage_summary.get("evidence_items_planned") or 0) != planned:
        add_error(errors, "triage evidence-item plan count does not reconcile")
    if int(triage_summary.get("http_attempts_including_retries") or 0) != attempted:
        add_error(errors, "triage HTTP-attempt count does not reconcile")
    reconciled_attempts = sum(
        int(triage_summary.get(field) or 0)
        for field in (
            "routing_decisions_accepted", "technical_failures",
            "superseded_http_attempts",
        )
    )
    if reconciled_attempts != attempted:
        add_error(
            errors,
            "triage routing, active technical failure, and superseded-attempt "
            "counts do not reconcile to HTTP attempts",
        )
    event_totals = (report.get("llm_event_ledger") or {}).get("totals") or {}
    for summary_field, event_field in (
        ("routing_decisions_accepted", "routing_decisions_accepted"),
        ("records_ultimately_resolved_deterministically", "records_resolved_deterministically"),
    ):
        if int(triage_summary.get(summary_field) or 0) != int(
            event_totals.get(event_field) or 0
        ):
            add_error(
                errors,
                f"triage {summary_field} contradicts the canonical LLM event ledger",
            )
    # The configured triage budget limits scientific operations. A malformed
    # response may consume a retry HTTP attempt under the same operation, so
    # raw attempts remain governed by the canonical event/global transport
    # ledgers rather than the operation limit.
    if planned > total_limit:
        add_error(errors, "LLM triage exceeded total-call budget")
    if any(count > per_claim_limit for count in by_claim.values()):
        add_error(errors, "LLM triage exceeded per-claim budget")
    # Retries are actual HTTP attempts under one planned scientific
    # operation, so attempt count may exceed the operation-plan count.
    terminal_finalists = sum(
        1 for item in items
        if item.get("llm_status") == "ok"
        and item.get("terminal_result") == "accepted_resolving_evidence"
    )
    if int(triage_summary.get("llm_triage_to_finalist") or 0) != terminal_finalists:
        add_error(errors, "llm_triage_to_finalist conflicts with terminal finalist count")
    if int(triage_summary.get("llm_triage_live_calls_attempted") or 0) != attempted:
        add_error(errors, "LLM triage live-call count contradicts triage attempts")
    if int(triage_summary.get("llm_total_live_calls_attempted") or 0) != (
        int(triage_summary.get("llm_triage_live_calls_attempted") or 0)
        + int(triage_summary.get("llm_final_judge_live_calls_attempted") or 0)
    ):
        add_error(errors, "LLM total live-call count does not reconcile triage and final judge")
    run_summary = summary(report)
    if attempted > 0 and int(run_summary.get("llm_calls") or 0) == 0:
        add_error(errors, "LLM triage ran while the generic report summary says LLM was unused")
    expected_total_llm_calls = (
        int(triage_summary.get("llm_total_live_calls_attempted") or 0)
        + int(run_summary.get("llm_query_replanner_live_calls_attempted") or 0)
    )
    if int(run_summary.get("llm_calls") or 0) != expected_total_llm_calls:
        add_error(errors, "generic LLM call summary contradicts triage/final-judge total")
    for field in (
        "post_fulltext_candidate_count", "post_fulltext_rejected_count",
    ):
        if field in triage_summary and int(run_summary.get(field) or 0) != int(triage_summary.get(field) or 0):
            add_error(errors, f"LLM triage {field} contradicts report summary")
    if candidates > 0 and not enabled and not triage_summary.get("llm_triage_skip_reason"):
        add_error(errors, "borderline directness candidates exist but LLM triage is disabled without explicit reason")
    if candidates > 0 and not enabled:
        expected = "LLM triage was not enabled; borderline records were routed deterministically."
        if triage_summary.get("triage_wording") != expected or expected not in markdown_text:
            add_error(errors, "disabled borderline LLM triage lacks required deterministic-routing wording")
    if candidates > 0 and enabled and planned == 0 and triage_summary.get("llm_triage_skip_reason") != "llm_triage_budget_exhausted":
        add_error(errors, "enabled LLM triage has borderline candidates but no plan or budget skip reason")
    if attempted > 0 and triage_summary.get("llm_triage_skip_reason") in {
        "no_borderline_directness_candidates", "no_triage_candidates", "no_candidates",
    }:
        add_error(errors, "LLM triage calls occurred while skip_reason says no triage candidates")
    if attempted > 0:
        if triage_summary.get("llm_triage_skip_reason") is not None:
            add_error(errors, "LLM triage calls occurred but llm_triage_skip_reason is not null")
        successful_items = [item for item in items if item.get("llm_status") == "ok"]
        terminal_routes = {item.get("terminal_result") for item in items}
        if not successful_items and not terminal_routes.intersection({"deterministic_route_preserved"}):
            add_error(errors, "LLM triage call result was not consumed into a terminal route")
        elif successful_items and not terminal_routes.intersection(
            terminal_results
        ):
            add_error(errors, "LLM triage call result was not consumed into a terminal route")
        triage_result = triage_summary.get("llm_triage_result")
        if triage_result is not None and triage_result not in {
            "accepted_resolving_evidence", "accepted_context_only",
            "context_only", "rejected", "terminal_limitation",
            "technical_failure", "deterministic_route_preserved",
        }:
            add_error(errors, "LLM triage result is not a terminal route")

    run_summary = summary(report)
    finalists = int(run_summary.get("unique_finalist_evidence_count") or run_summary.get("finalist_evidence_count") or 0)
    final_calls = int(
        (
            ((report.get("llm_usage") or {}).get("stages") or {})
            .get("final_judge", {})
            .get("live_calls_attempted")
        )
        or 0
    )
    final_calls_failed_only = (
        final_calls > 0
        and int(run_summary.get("llm_live_calls_succeeded") or 0) == 0
        and int(run_summary.get("llm_judgments_total_used") or 0) == 0
    )
    if int(triage_summary.get("llm_final_judge_live_calls_attempted") or 0) != final_calls:
        add_error(errors, "LLM final-judge live-call count contradicts runtime summary")
    automated_ambiguity_judgments = int(
        run_summary.get("llm_judged_automated_ambiguity_count")
        or run_summary.get("llm_judged_manual_review_count")
        or 0
    )
    if finalists == 0:
        expected = (
            "LLM final judging evaluated automated ambiguity evidence; no finalist evidence existed."
            if automated_ambiguity_judgments > 0 else
            "LLM final judging was skipped because no finalist evidence existed."
        )
        if final_calls > 0 and not final_calls_failed_only and automated_ambiguity_judgments == 0:
            add_error(errors, "LLM final judge ran with zero finalist or automated-ambiguity evidence")
        if (
            triage_summary.get("final_judge_wording") != expected
            or (
                not genomic_safety_only_report(report)
                and expected not in markdown_text
            )
        ):
            add_error(errors, "zero-finalist run lacks required final-judge skip wording")
    elif final_calls == 0:
        explicit_skip = (
            run_summary.get("finalist_evidence_not_judged_reason")
            or run_summary.get("llm_no_live_call_reason")
            or run_summary.get("llm_rejudge_skip_reason")
        )
        if not explicit_skip:
            add_error(errors, "deterministic finalist exists without final judge execution or explicit skip reason")

    report_triage = report.get("llm_triage_summary") or {}
    for field in required_summary:
        if field in report_triage and report_triage.get(field) != triage_summary.get(field):
            add_error(errors, f"report LLM triage {field} contradicts llm_triage_trace.json")


UNSUPPORTED_CLAIM_ROUTES = {
    "structured_provenance_search",
    "literature_iterative_fetch",
    "database_record_fetch",
    "local_artifact_search",
    "manual_review_fulltext",
    "assay_required_external",
    "external_source_required",
    "exhausted_bounded",
    "search_budget_ended",
}

EXTERNAL_SCORE_VERDICTS = {"supported", "weakened", "contradicted", "unresolved"}
SCORE_LEAF_AGGREGATION_STATES = {
    "provisional_pending_leaf_audits",
    "final_from_resolved_leaf_verdicts",
    "final_from_candidate_score_vs_literature_verdict",
    "terminal_inconclusive_leaf_audits",
}


def terminal_inconclusive_score_aggregate(route):
    """Return whether a completed aggregate correctly declines a final verdict."""
    return (
        route.get("aggregation_state") == "terminal_inconclusive_leaf_audits"
        and route.get("terminal_state") != "pending_replan"
        and route.get("leaf_verdicts_resolved") is not True
        and route.get("external_validation_achieved") is not True
        and route.get("verdict_consumed") is not True
    )


def final_candidate_score_verdict_aggregate(route):
    """Return whether a terminal aggregate consumed a canonical candidate verdict."""
    verdict = route.get("score_vs_literature_verdict") or {}
    return (
        route.get("aggregation_state") == "final_from_candidate_score_vs_literature_verdict"
        and route.get("terminal_state") != "pending_replan"
        and route.get("external_validation_achieved") is True
        and route.get("target_confidence_achieved") is True
        and route.get("verdict_consumed") is True
        and verdict.get("verdict") in {
            "matches_literature", "potentially_inconsistent_with_literature",
            "conflicts_with_literature",
        }
        and verdict.get("classification_target_achieved") is True
        and verdict.get("external_validation_achieved") is True
        and verdict.get("score_consistency_verdict") in {
            "consistent_with_external_evidence",
            "potentially_inconsistent_with_external_evidence",
            "conflicts_with_external_evidence",
            # Accept archived reports written before the public candidate
            # verdict vocabulary was renamed.
            "matches_literature", "conflicts_with_literature",
        }
        and (
            verdict.get("score_consistency_verdict") in {
                "potentially_inconsistent_with_external_evidence",
                "conflicts_with_external_evidence",
            }
            or verdict.get("material_claim_coverage_sufficient", True) is True
        )
        and bool(verdict.get("material_score_claims_addressed"))
        and bool(verdict.get("consumed_resolving_evidence_link_ids"))
        and bool(verdict.get("evidence_link_strength") or verdict.get("consumed_resolving_evidence_link_ids"))
        and bool(verdict.get("externally_resolved_leaf_claim_ids"))
    )


def verify_live_query_proposal_lineage(report, errors):
    """Reconcile both directions of the live proposal/event contract."""
    current_run_id = report.get("current_run_id") or report.get("run_id")
    events = [
        event
        for event in (report.get("llm_event_ledger") or {}).get("events") or []
        if event.get("stage") == "query_replanner"
        and event.get("run_id") == current_run_id
        and event.get("attempted") is True
    ]
    accounting = report.get("query_budget_accounting") or {}
    # Executed slots are canonically represented by logical_query_records;
    # query_slot_records owns generated/skipped capacity.  Reconcile both so
    # final-plan compaction cannot make an executed historical iteration look
    # unassigned.
    slots = list(accounting.get("query_slot_records") or []) + list(
        accounting.get("logical_query_records") or []
    )
    events_by_id = {
        str(event.get("event_id")): event
        for event in events
        if event.get("event_id")
    }
    canonical_slots = {}
    for slot in slots:
        slot_id = str(slot.get("slot_id") or "")
        if not slot_id:
            continue
        existing = canonical_slots.get(slot_id)
        if existing is None or (
            existing.get("state") != "executed"
            and slot.get("state") == "executed"
        ):
            canonical_slots[slot_id] = slot
    for slot in canonical_slots.values():
        source = slot.get("proposal_source")
        lineage = slot.get("proposal_lineage") or {}
        if source in {
            "live_llm", "cached_llm", "deterministic_refinement",
            "deterministic_fallback_after_llm_failure",
        }:
            if not lineage.get("proposal_id"):
                add_error(errors, "query slot is missing stable proposal_id")
                continue
            if lineage.get("proposal_source") != source:
                add_error(errors, "query proposal source disagrees with lineage")
            compiled = str(
                lineage.get("compiled_identity_expanded_text") or ""
            )
            normalized = str(lineage.get("normalized_logical_query") or "")
            if not compiled or normalized != normalize_query_text(
                compiled
            ):
                add_error(
                    errors,
                    "query proposal lineage lost compiled-to-normalized mapping",
                )
            backend_queries = lineage.get("backend_queries") or {}
            if not backend_queries.get("PubMed") or not backend_queries.get(
                "Europe PMC"
            ):
                add_error(errors, "query proposal lineage lacks backend queries")
            compiled_id = lineage.get("compiled_query_id")
            for request in slot.get("backend_requests") or []:
                if request.get("proposal_id") != lineage.get("proposal_id"):
                    add_error(
                        errors,
                        "backend request does not reference its proposal",
                    )
                if request.get("compiled_query_id") != compiled_id:
                    add_error(
                        errors,
                        "backend request does not reference its compiled query",
                    )
        if source == "deterministic_fallback_after_llm_failure":
            if slot.get("live_call_id") or lineage.get("proposal_event_id"):
                add_error(
                    errors,
                    "deterministic fallback is owned by a live LLM event",
                )
            trigger_ids = list(
                lineage.get("triggering_failed_llm_call_ids") or []
            )
            if not trigger_ids or not lineage.get("fallback_reason"):
                add_error(
                    errors,
                    "deterministic fallback lacks failed-call history or reason",
                )
            if not lineage.get("deterministic_strategy") or not lineage.get(
                "deterministic_strategy_version"
            ):
                add_error(
                    errors,
                    "deterministic fallback lacks strategy provenance",
                )
            for event_id in trigger_ids:
                event = events_by_id.get(str(event_id))
                if not event or event.get("structured_output_parsed") is True:
                    add_error(
                        errors,
                        "deterministic fallback trigger is not a failed LLM parse",
                    )
    slots_by_event = {}
    for slot in slots:
        live_call_id = slot.get("live_call_id")
        if live_call_id:
            bucket = slots_by_event.setdefault(str(live_call_id), {})
            slot_id = str(slot.get("slot_id"))
            existing = bucket.get(slot_id)
            if existing is None or (
                existing.get("state") != "executed"
                and slot.get("state") == "executed"
            ):
                bucket[slot_id] = slot

    for event in events:
        event_id = str(event.get("event_id") or "")
        referenced = list((slots_by_event.get(event_id) or {}).values())
        assigned_count = int(event.get("durably_assigned_query_slots") or 0)
        accepted_count = int(event.get("proposals_accepted") or 0)
        executed_count = int(event.get("query_slots_executed") or 0)
        if assigned_count != len(referenced):
            add_error(
                errors,
                f"{event_id}: query-replanner durable-slot count does not reconcile "
                f"to canonical query accounting ({assigned_count} != {len(referenced)})",
            )
        accepted_ids = {
            str(slot.get("accepted_query_or_action_id"))
            for slot in referenced
            if slot.get("accepted_query_or_action_id")
        }
        if accepted_count != len(accepted_ids):
            add_error(
                errors,
                f"{event_id}: query-replanner accepted-proposal count does not "
                f"reconcile to canonical query accounting ({accepted_count} != "
                f"{len(accepted_ids)})",
            )
        canonical_executed = sum(
            1 for slot in referenced if slot.get("state") == "executed"
        )
        if executed_count != canonical_executed:
            add_error(
                errors,
                f"{event_id}: query-replanner executed-slot count does not "
                f"reconcile to canonical query accounting ({executed_count} != "
                f"{canonical_executed})",
            )
        produced_queries = {
            str(query) for query in event.get("proposed_queries") or [] if query
        }
        for slot in referenced:
            if slot.get("proposal_source") not in {
                "live_llm", "live_llm_query_replanner",
            }:
                add_error(
                    errors,
                    f"{event_id}: referenced query slot lost live proposal source",
                )
            lineage = slot.get("proposal_lineage") or {}
            proposal_text = (
                lineage.get("raw_proposal_text")
                or slot.get("proposal_query_text")
            )
            if not proposal_text:
                add_error(
                    errors,
                    f"{event_id}: referenced query slot lost exact proposal text",
                )
            elif str(proposal_text) not in produced_queries:
                add_error(
                    errors,
                    f"{event_id}: canonical query slot proposal text was not "
                    "produced by its referenced event",
                )
            if lineage.get("proposal_event_id") != event_id:
                add_error(
                    errors,
                    f"{event_id}: compiled query lost its proposal event parent",
                )


def verify_typed_score_leaf_lineage(report, errors):
    """Enforce typed external lineage only for newly finalized canonical runs."""
    if not report.get("canonical_state_hash"):
        return

    def contains_legacy_query_trace(value):
        if isinstance(value, dict):
            if "query_trace_ids" in value or "separator_query_trace" in value:
                return True
            return any(contains_legacy_query_trace(item) for item in value.values())
        if isinstance(value, list):
            return any(contains_legacy_query_trace(item) for item in value)
        return False

    if contains_legacy_query_trace(report):
        add_error(errors, "canonical report contains legacy generic query_trace_ids/separator_query_trace")

    typed_id_fields = ("query_slot_ids", "logical_query_ids", "backend_request_ids")
    current_run_id = report.get("current_run_id") or report.get("run_id")
    llm_events_by_id = {
        str(event.get("event_id")): event
        for event in (report.get("llm_event_ledger") or {}).get("events") or []
        if event.get("event_id")
    }
    verify_live_query_proposal_lineage(report, errors)
    material_specs_by_leaf = {}
    reported_claims_by_leaf = {}
    for candidate in report.get("ranked_phages") or []:
        for spec in (candidate.get("claim_spec_contract") or {}).get("material_claim_specs") or []:
            material_specs_by_leaf[spec.get("claim_id")] = spec
        for claim in candidate.get("reported_score_claims") or []:
            if claim.get("leaf_claim_id"):
                reported_claims_by_leaf[claim["leaf_claim_id"]] = claim

    def expected_leaf_type(leaf_claim_id):
        if leaf_claim_id in reported_claims_by_leaf:
            return reported_claims_by_leaf[leaf_claim_id].get("claim_type")
        return "score_reliability"

    def expected_domain(leaf_claim_id):
        if leaf_claim_id in material_specs_by_leaf:
            return material_specs_by_leaf[leaf_claim_id].get("semantic_domain")
        return "score_provenance"

    def expected_registry_key(leaf_claim_id):
        if leaf_claim_id in material_specs_by_leaf:
            return material_specs_by_leaf[leaf_claim_id].get("semantic_domain")
        return "score_provenance"

    canonical_evidence_map = report.get("canonical_evidence_record_map") or {}
    if not isinstance(canonical_evidence_map, dict):
        add_error(errors, "canonical_evidence_record_map must be an object keyed by evidence_id")
    usage_totals = (report.get("llm_usage") or {}).get("totals") or {}
    run_summary = report.get("evidence_improvement_run_summary") or {}
    if usage_totals:
        expected_live_calls = int(usage_totals.get("live_calls_attempted") or 0)
        for field in ("llm_total_live_calls_attempted", "llm_calls_attempted", "llm_calls"):
            if int(run_summary.get(field) or 0) != expected_live_calls:
                add_error(errors, f"evidence improvement summary {field} is not derived from llm_usage.totals")
        finalist_live_calls = int(
            ((report.get("llm_usage") or {}).get("stages") or {})
            .get("finalist_judge", {})
            .get("live_calls_attempted") or 0
        )
        for field in ("llm_live_calls", "llm_live_calls_attempted"):
            if int(run_summary.get(field) or 0) != finalist_live_calls:
                add_error(
                    errors,
                    f"evidence improvement summary {field} is not "
                    "derived from the final-judge LLM event stage",
                )
        if (
            int(
                run_summary.get(
                    "llm_final_judge_live_calls_attempted"
                )
                or 0
            )
            != finalist_live_calls
        ):
            add_error(
                errors,
                "final-judge call summary is not derived from the "
                "final_judge ledger stage",
            )

    for phage in report.get("ranked_phages") or []:
        sample = phage.get("phage_id")
        score_leaf_rows = phage.get("claim_level_score_validation") or []
        claim_contract = phage.get("claim_spec_contract") or {}
        expected_parent_leaves = {
            spec.get("claim_id"): sorted(spec.get("required_leaf_claim_ids") or [])
            for spec in claim_contract.get("score_parent_claim_specs") or []
            if spec.get("claim_id")
        }
        hard_safety_leaves = sorted(
            (claim_contract.get("hard_safety_parent_claim_spec") or {})
            .get("required_leaf_claim_ids") or []
        )
        expected_leaf_ids = {
            spec.get("claim_id")
            for spec in claim_contract.get("material_claim_specs") or []
            if spec.get("claim_id")
        }
        if not expected_leaf_ids:
            expected_leaf_ids = {
                claim.get("leaf_claim_id")
                for claim in phage.get("reported_score_claims") or []
                if claim.get("leaf_claim_id") and claim.get("score_materiality") == "material"
            }
        actual_leaf_ids = {row.get("leaf_claim_id") for row in score_leaf_rows}
        if not expected_leaf_ids <= actual_leaf_ids:
            add_error(errors, f"{sample}: score validation is missing an adapter-declared material leaf route")
        for claim_row in score_leaf_rows:
            leaf_claim_id = claim_row.get("leaf_claim_id")
            if not leaf_claim_id:
                add_error(errors, f"{sample}: score claim validation row is missing leaf_claim_id")
                continue
            is_parent = claim_row.get("aggregation_role") == "compound_parent" or claim_row.get("claim_type") == "hard_safety"
            if claim_row.get("external_verdict_family") not in EXTERNAL_SCORE_VERDICTS:
                add_error(errors, f"{sample}/{leaf_claim_id}: score claim lacks canonical external verdict family")
            route = claim_row.get("external_evidence_route") or {}
            if is_parent:
                parent_id = claim_row.get("claim_id") or leaf_claim_id
                declared_parent_leaves = (
                    hard_safety_leaves
                    if claim_row.get("claim_type") == "hard_safety"
                    else expected_parent_leaves.get(parent_id)
                )
                if declared_parent_leaves is None:
                    add_error(errors, f"{sample}/{leaf_claim_id}: compound parent is absent from the adapter contract")
                elif claim_row.get("required_leaf_claim_ids") != declared_parent_leaves:
                    add_error(errors, f"{sample}/{leaf_claim_id}: compound parent does not enumerate its adapter-declared material leaves")
                elif not set(declared_parent_leaves) <= expected_leaf_ids:
                    add_error(errors, f"{sample}/{leaf_claim_id}: compound parent references a non-material leaf")
                if route.get("aggregation_state") not in SCORE_LEAF_AGGREGATION_STATES:
                    add_error(errors, f"{sample}/{leaf_claim_id}: compound parent lacks explicit aggregation state")
                elif route.get("aggregation_state") == "terminal_inconclusive_leaf_audits" and not terminal_inconclusive_score_aggregate(route):
                    add_error(errors, f"{sample}/{leaf_claim_id}: terminal inconclusive parent claims a resolved verdict")
                elif route.get("aggregation_state") == "final_from_candidate_score_vs_literature_verdict" and not final_candidate_score_verdict_aggregate(route):
                    add_error(errors, f"{sample}/{leaf_claim_id}: final candidate score verdict lacks a complete canonical aggregation")
                continue
            expected_type = expected_leaf_type(leaf_claim_id)
            if route.get("required_domain") != expected_domain(leaf_claim_id):
                add_error(errors, f"{sample}/{leaf_claim_id}: external leaf route has the wrong required domain")
            registry_key = expected_registry_key(leaf_claim_id)
            if route.get("leaf_registry_key") != registry_key:
                add_error(errors, f"{sample}/{leaf_claim_id}: external leaf route has the wrong source-registry key")
            expected_sources = (
                (material_specs_by_leaf.get(leaf_claim_id) or {}).get("required_evidence_source_types")
                or CANONICAL_LEAF_SOURCE_REGISTRY.get(registry_key)
            )
            if route.get("required_evidence_source_types") != expected_sources:
                add_error(errors, f"{sample}/{leaf_claim_id}: required evidence source contract differs from its ClaimSpec")
            if not isinstance(route.get("source_types_attempted"), list) or not isinstance(route.get("target_reachable_under_current_plan"), bool):
                add_error(errors, f"{sample}/{leaf_claim_id}: source reachability fields are missing or untyped")
            ceiling = as_float(route.get("confidence_ceiling_under_current_evidence"), -1.0)
            if ceiling < 0.0 or ceiling > 1.0:
                add_error(errors, f"{sample}/{leaf_claim_id}: confidence ceiling is outside [0,1]")
            if not route.get("target_reachable_under_current_plan") and not route.get("next_required_source_type"):
                add_error(errors, f"{sample}/{leaf_claim_id}: unreachable source plan lacks next required source type")
            internal_route = route.get("internal_provenance_route") or {}
            if internal_route.get("route_name") != "internal_provenance_route":
                add_error(errors, f"{sample}/{leaf_claim_id}: internal provenance route is not explicit")
            if as_float(internal_route.get("external_confidence_effect")) != 0.0 or as_float(internal_route.get("ranking_effect")) != 0.0:
                add_error(errors, f"{sample}/{leaf_claim_id}: internal provenance route changes external confidence or ranking")
            if route.get("leaf_claim_type") != expected_type:
                add_error(errors, f"{sample}/{leaf_claim_id}: external leaf route has the wrong claim type")
            if claim_row.get("claim_type") != expected_type:
                add_error(errors, f"{sample}/{leaf_claim_id}: rendered leaf row has the wrong claim type")
            if route.get("leaf_claim_id") != leaf_claim_id:
                add_error(errors, f"{sample}/{leaf_claim_id}: score claim route is attached to a different leaf")
            if route.get("verdict_source") != "independent_leaf_route":
                add_error(errors, f"{sample}/{leaf_claim_id}: score claim verdict is not sourced from its independent leaf route")
            if route.get("route_state") == "not_attempted":
                if int(route.get("evidence_link_count") or 0) != 0 or as_float(route.get("confidence")) != 0.0:
                    add_error(errors, f"{sample}/{leaf_claim_id}: unaudited leaf has candidate-level evidence/confidence fallback")
            for field in typed_id_fields:
                if not isinstance(route.get(field), list):
                    add_error(errors, f"{sample}/{leaf_claim_id}: external leaf route missing {field}")
                if not isinstance(claim_row.get(field), list):
                    add_error(errors, f"{sample}/{leaf_claim_id}: score claim row missing {field}")
            for field in ("planned_slot_ids", "generated_slot_ids", "executed_slot_ids", "reused_slot_ids"):
                if not isinstance(route.get(field), list):
                    add_error(errors, f"{sample}/{leaf_claim_id}: external leaf route missing scoped {field}")
            planned_ids = set(route.get("planned_slot_ids") or [])
            generated_ids = set(route.get("generated_slot_ids") or [])
            executed_ids = set(route.get("executed_slot_ids") or [])
            reused_ids = set(route.get("reused_slot_ids") or [])
            if not generated_ids.issubset(planned_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: generated slots are absent from planned current-run slots")
            if not executed_ids.issubset(generated_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: executed slots are absent from generated current-run slots")
            if planned_ids & reused_ids or generated_ids & reused_ids or executed_ids & reused_ids:
                add_error(errors, f"{sample}/{leaf_claim_id}: reused history slots are mixed with current-run slots")
            if not set(route.get("query_slot_ids") or []).issubset(executed_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: generic query_slot_ids expose non-executed or historical slots")
            if route.get("current_run_id") is None and (planned_ids or generated_ids or executed_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: current scoped slots lack current_run_id")
            if route.get("primary_leaf_claim_id") != leaf_claim_id:
                add_error(errors, f"{sample}/{leaf_claim_id}: leaf route primary ownership changed")
            for field in ("evidence_link_ids", "linked_claim_ids", "evidence_claim_links"):
                if not isinstance(route.get(field), list) or not isinstance(claim_row.get(field), list):
                    add_error(errors, f"{sample}/{leaf_claim_id}: canonical leaf route missing {field}")
            for field in ("leaf_objects_materialized", "leaf_audits_terminal", "leaf_verdicts_resolved", "execution_completed", "target_achieved", "more_fetching_can_help"):
                if field not in route:
                    add_error(errors, f"{sample}/{leaf_claim_id}: canonical leaf route missing {field}")
            if route.get("terminal_state") == "pending_replan" and route.get("more_fetching_can_help") is not True:
                add_error(errors, f"{sample}/{leaf_claim_id}: pending replan is not searchable")
            if route.get("terminal_state") == "pending_replan":
                if route.get("verdict_consumed") is True:
                    add_error(errors, f"{sample}/{leaf_claim_id}: pending leaf consumed a final verdict")
                if not route.get("provisional_verdict"):
                    add_error(errors, f"{sample}/{leaf_claim_id}: pending leaf lacks provisional_verdict")
                if "provisional_confidence" not in route:
                    add_error(errors, f"{sample}/{leaf_claim_id}: pending leaf lacks provisional_confidence")
            link_ids = {
                link.get("evidence_link_id") for link in route.get("evidence_claim_links") or []
                if link.get("evidence_link_id")
            }
            if int(route.get("evidence_link_count") or 0) != len(link_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: evidence_link_count does not equal unique canonical links")
            if int(route.get("records_consumed") or 0) != len(link_ids):
                add_error(errors, f"{sample}/{leaf_claim_id}: records_consumed has no one-to-one canonical link basis")
            for link in route.get("evidence_claim_links") or []:
                for field in (
                    "evidence_link_id", "evidence_id", "source_query_leaf_id",
                    "target_leaf_claim_id", "compatibility_result", "verdict",
                    "confidence_effect", "terminal_state",
                ):
                    if field not in link:
                        add_error(errors, f"{sample}/{leaf_claim_id}: canonical EvidenceClaimLink missing {field}")
                if link.get("evidence_id") not in canonical_evidence_map:
                    add_error(errors, f"{sample}/{leaf_claim_id}: EvidenceClaimLink points to a missing canonical evidence record")
                if link.get("compatibility_result") in {"compatible", True}:
                    compatibility = link.get("compatibility_evidence") or {}
                    if not compatibility.get("evidence_id") or not compatibility.get("passage_or_finding"):
                        add_error(errors, f"{sample}/{leaf_claim_id}: compatible EvidenceClaimLink lacks recorded passage evidence")
                if link.get("target_leaf_claim_id") != leaf_claim_id:
                    add_error(errors, f"{sample}/{leaf_claim_id}: evidence link targets a different leaf")
                if link.get("source_type") not in {
                    "authoritative_genome_annotation_database",
                    "independent_sequence_screen",
                    "independent_genomic_marker_screen",
                    "exact_natural_lifecycle_literature",
                    "exact_transduction_safety_literature",
                    "exact_candidate_contradiction_literature",
                    "exact_candidate_literature",
                    "external_assay",
                    "authoritative_external_database_record",
                    "published_genome_annotation",
                    "peer_reviewed_literature",
                    "peer_reviewed_full_text",
                    "exact_phage_experimental_characterization",
                }:
                    add_error(errors, f"{sample}/{leaf_claim_id}: evidence link lacks canonical source type")
                if link.get("terminal_state") == "pending_replan" or link.get("terminal_fate") == "pending_replan":
                    add_error(errors, f"{sample}/{leaf_claim_id}: evidence link incorrectly stores claim-route pending_replan state")
                if "evidence_link_classified" in link and link.get("evidence_link_classified") is not True:
                    add_error(errors, f"{sample}/{leaf_claim_id}: evidence link is not classified")
                if link.get("evidence_link_verdict") not in {
                    "supports", "weakens", "contradicts", "does_not_address", "context_only",
                    "wrong_identity", "wrong_domain", "insufficient_directness", "manual_review",
                }:
                    add_error(errors, f"{sample}/{leaf_claim_id}: evidence link has no precise evidence-link verdict")
            traces = route.get("iteration_traces") or []
            if traces:
                last_trace = traces[-1]
                if route.get("terminal_state") == "pending_replan" and (
                    last_trace.get("iteration_outcome") != "pending_replan"
                    or last_trace.get("next_action") != "run_bounded_query_replanner"
                ):
                    add_error(errors, f"{sample}/{leaf_claim_id}: pending terminal route disagrees with its last iteration trace")
                if route.get("terminal_state") != "pending_replan" and last_trace.get("iteration_outcome") == "pending_replan" and not last_trace.get("terminal"):
                    controller_trace = (
                        route.get("controller_terminalization_trace") or {}
                    )
                    if not (
                        controller_trace.get("terminal") is True
                        and controller_trace.get("prior_iteration_outcome")
                        == "pending_replan"
                        and controller_trace.get(
                            "scientific_exhaustion_claimed"
                        )
                        is False
                        and controller_trace.get("controller_stop_reason")
                        == route.get("controller_stop_reason")
                    ):
                        add_error(errors, f"{sample}/{leaf_claim_id}: terminal route overwrote a nonterminal pending iteration trace")
            if route.get("terminal_state") == "no_materially_new_strategy":
                final_trace = route.get("final_iteration_trace")
                if not isinstance(final_trace, dict) or final_trace.get("terminal") is not True:
                    add_error(errors, f"{sample}/{leaf_claim_id}: no-materially-new terminal lacks an explicit terminal trace")
                elif not final_trace.get("strategies_attempted"):
                    add_error(errors, f"{sample}/{leaf_claim_id}: terminal trace does not record strategies tried")
            if route.get("terminal_state") != "pending_replan" and route.get("more_fetching_can_help") is True:
                add_error(errors, f"{sample}/{leaf_claim_id}: terminal leaf still claims more fetching can help")

    for ledger_row in report.get("evidence_improvement_ledger") or []:
        if "score reliability" not in str(ledger_row.get("claim_id") or "").lower():
            continue
        for query in ledger_row.get("queries_attempted") or []:
            if query.get("executed", True) and not query.get("leaf_claim_id"):
                add_error(errors, f"{ledger_row.get('claim_id')}: executed external query missing leaf_claim_id")
            if query.get("executed", True) and not query.get("claim_type"):
                add_error(errors, f"{ledger_row.get('claim_id')}: executed external query missing claim_type")
            if query.get("executed", True) and not query.get("evidence_domain"):
                add_error(errors, f"{ledger_row.get('claim_id')}: executed external query missing evidence_domain")
            if query.get("executed", True):
                for field in ("candidate_id", "primary_leaf_claim_id", "required_domain", "strategy_class", "normalized_query_hash", "action_type", "proposal_source"):
                    if not query.get(field):
                        add_error(errors, f"{ledger_row.get('claim_id')}: executed query missing immutable slot field {field}")
            if query.get("primary_leaf_claim_id") != query.get("leaf_claim_id"):
                add_error(errors, f"{ledger_row.get('claim_id')}: executed query leaf ownership was reassigned")
            action_type = query.get("action_type")
            if query.get("executed", True) and action_type not in CANONICAL_EVIDENCE_ACTION_TYPES:
                add_error(errors, f"{ledger_row.get('claim_id')}: executed query has invalid action_type {action_type}")
            action_trace = query.get("action_result_trace") or []
            if query.get("executed", True) and not action_trace:
                add_error(errors, f"{ledger_row.get('claim_id')}: executed query has no action result trace")
            action_ids = []
            for action in action_trace:
                if not action.get("action_id"):
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: action trace missing action_id",
                    )
                else:
                    action_ids.append(action.get("action_id"))
                if action.get("action_type") not in CANONICAL_EVIDENCE_ACTION_TYPES:
                    add_error(errors, f"{ledger_row.get('claim_id')}: action trace has invalid action type")
                elif action.get("executor") != CANONICAL_EVIDENCE_ACTION_EXECUTORS[action.get("action_type")]:
                    add_error(errors, f"{ledger_row.get('claim_id')}: action trace executor does not match action type")
                result_status = action.get("result_status")
                if (
                    query.get("executed", True)
                    and result_status not in CANONICAL_ACTION_FINAL_STATES
                ):
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: action trace has noncanonical final state {result_status}",
                    )
                if query.get("executed", True) and result_status == "planned":
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: executed action retained a planned result state",
                    )
                if (
                    result_status == "successful_zero_result"
                    and int(action.get("records_found") or 0) != 0
                ):
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: successful zero-result action reports records",
                    )
                if result_status in {
                    "timeout", "http_failure", "backend_failure",
                    "malformed_payload", "rate_limited",
                } and action.get("zero_result") is True:
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: backend failure is reported as zero scientific evidence",
                    )
            if len(action_ids) != len(set(action_ids)):
                add_error(
                    errors,
                    f"{ledger_row.get('claim_id')}: completed action chain contains duplicate action IDs",
                )
            backend = str(
                query.get("source")
                or query.get("database")
                or query.get("backend")
                or ""
            ).strip().lower()
            if query.get("executed", True) and backend in LITERATURE_BACKENDS:
                if action_type not in LITERATURE_ACTION_TYPES:
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: literature backend executed a non-literature action type",
                    )
                for action in action_trace:
                    if action_backend_contract_mismatch(query, action):
                        add_error(
                            errors,
                            f"{ledger_row.get('claim_id')}: action type/executor/backend mismatch",
                        )
            if query.get("proposal_source") in {"live_llm", "live_llm_query_replanner"}:
                lineage = query.get("proposal_lineage") or {}
                live_call_id = (
                    lineage.get("proposal_event_id")
                    or query.get("live_call_id")
                )
                if not live_call_id:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query proposal has no live_call_id")
                    continue
                event = llm_events_by_id.get(str(live_call_id))
                if not event:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query proposal references a missing event")
                    continue
                if event.get("run_id") != current_run_id:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query proposal references a different run")
                if event.get("stage") != "query_replanner":
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query proposal references a non-replanner event")
                if event.get("candidate_id") != query.get("candidate_id"):
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query event candidate mismatch")
                if event.get("claim_id") != query.get("leaf_claim_id"):
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query event claim mismatch")
                if event.get("attempted") is not True:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query event was not attempted")
                if event.get("structured_output_parsed") is not True:
                    add_error(errors, f"{ledger_row.get('claim_id')}: failed LLM parse owns a live proposal")
                proposed = {
                    str(item)
                    for item in event.get("proposed_queries") or []
                    if item
                }
                query_text = (
                    lineage.get("raw_proposal_text")
                    or query.get("proposal_query_text")
                    or query.get("query")
                    or query.get("query_text")
                )
                if query_text not in proposed:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM query text is absent from its proposal event")
                if int(event.get("durably_assigned_query_slots") or 0) < 1:
                    add_error(errors, f"{ledger_row.get('claim_id')}: live LLM proposal event has no durable query slot")
            elif query.get("proposal_source") == (
                "deterministic_fallback_after_llm_failure"
            ):
                lineage = query.get("proposal_lineage") or {}
                if query.get("live_call_id") or lineage.get(
                    "proposal_event_id"
                ):
                    add_error(
                        errors,
                        f"{ledger_row.get('claim_id')}: deterministic fallback retains live LLM ownership",
                    )
                for event_id in lineage.get(
                    "triggering_failed_llm_call_ids"
                ) or []:
                    event = llm_events_by_id.get(str(event_id))
                    if not event or event.get("structured_output_parsed") is True:
                        add_error(
                            errors,
                            f"{ledger_row.get('claim_id')}: fallback trigger is not a failed replanner event",
                        )
        route = ledger_row.get("external_evidence_route") or {}
        if route.get("active"):
            for field in typed_id_fields:
                if not isinstance(route.get(field), list):
                    add_error(errors, f"{ledger_row.get('claim_id')}: aggregate external route missing {field}")
            for field in ("planned_slot_ids", "generated_slot_ids", "executed_slot_ids", "reused_slot_ids"):
                if not isinstance(route.get(field), list):
                    add_error(errors, f"{ledger_row.get('claim_id')}: aggregate external route missing scoped {field}")
            aggregate_planned = set(route.get("planned_slot_ids") or [])
            aggregate_generated = set(route.get("generated_slot_ids") or [])
            aggregate_executed = set(route.get("executed_slot_ids") or [])
            aggregate_reused = set(route.get("reused_slot_ids") or [])
            if not aggregate_generated.issubset(aggregate_planned):
                add_error(errors, f"{ledger_row.get('claim_id')}: aggregate generated slots are not planned")
            if not aggregate_executed.issubset(aggregate_generated):
                add_error(errors, f"{ledger_row.get('claim_id')}: aggregate executed slots are not generated")
            if aggregate_planned & aggregate_reused:
                add_error(errors, f"{ledger_row.get('claim_id')}: aggregate route mixes current and reused slot IDs")
            for leaf_id, leaf_route in (route.get("leaf_routes") or {}).items():
                if leaf_route.get("leaf_claim_id") != leaf_id:
                    add_error(errors, f"{ledger_row.get('claim_id')}: leaf route key does not match leaf_claim_id")
                if leaf_route.get("verdict_source") != "independent_leaf_route":
                    add_error(errors, f"{ledger_row.get('claim_id')}/{leaf_id}: leaf verdict is not independent")
                if leaf_route.get("leaf_claim_type") != expected_leaf_type(leaf_id):
                    add_error(errors, f"{ledger_row.get('claim_id')}/{leaf_id}: leaf route type is not keyed by leaf_claim_id")
                if leaf_route.get("route_state") == "not_attempted" and (
                    int(leaf_route.get("evidence_link_count") or 0) != 0
                    or as_float(leaf_route.get("confidence")) != 0.0
                ):
                    add_error(errors, f"{ledger_row.get('claim_id')}/{leaf_id}: unaudited leaf has candidate-level fallback")
            if route.get("aggregation_basis") != "independent_external_leaf_routes":
                add_error(errors, f"{ledger_row.get('claim_id')}: score aggregate lacks independent-leaf aggregation basis")
            if as_float(route.get("provenance_confidence_effect")) != 0.0 or as_float(route.get("provenance_ranking_effect")) != 0.0:
                add_error(errors, f"{ledger_row.get('claim_id')}: DELFI provenance affects external score/ranking route")
            if "leaf_verdicts_complete" in route:
                add_error(errors, f"{ledger_row.get('claim_id')}: ambiguous leaf_verdicts_complete must be removed")
            if route.get("aggregation_state") not in SCORE_LEAF_AGGREGATION_STATES:
                add_error(errors, f"{ledger_row.get('claim_id')}: aggregate route lacks explicit aggregation state")
            elif route.get("aggregation_state") == "terminal_inconclusive_leaf_audits" and not terminal_inconclusive_score_aggregate(route):
                add_error(errors, f"{ledger_row.get('claim_id')}: terminal inconclusive aggregate claims a resolved verdict")
            elif route.get("aggregation_state") == "final_from_candidate_score_vs_literature_verdict" and not final_candidate_score_verdict_aggregate(route):
                add_error(errors, f"{ledger_row.get('claim_id')}: final candidate score verdict lacks a complete canonical aggregation")
            if route.get("terminal_state") != "pending_replan" and route.get("more_fetching_can_help") is True:
                add_error(errors, f"{ledger_row.get('claim_id')}: aggregate terminal route still claims more fetching can help")
            pending_leaf_ids = [
                leaf_id for leaf_id, leaf_route in (route.get("leaf_routes") or {}).items()
                if leaf_route.get("terminal_state") == "pending_replan"
                or leaf_route.get("more_fetching_can_help") is True
            ]
            candidate_verdict_final = (
                route.get("aggregation_state") == "final_from_candidate_score_vs_literature_verdict"
                and final_candidate_score_verdict_aggregate(route)
            )
            if pending_leaf_ids and not candidate_verdict_final and route.get("terminal_state") != "pending_replan":
                add_error(errors, f"{ledger_row.get('claim_id')}: score aggregate is terminal while leaf routes remain pending: {', '.join(sorted(pending_leaf_ids))}")
            if pending_leaf_ids and not candidate_verdict_final and route.get("next_action") != "run_bounded_query_replanner":
                add_error(errors, f"{ledger_row.get('claim_id')}: pending score leaves lack aggregate replanner action")
            if pending_leaf_ids and not candidate_verdict_final and route.get("verdict_consumed") is True:
                add_error(errors, f"{ledger_row.get('claim_id')}: pending aggregate consumed a final verdict")
            if int(route.get("records_consumed") or 0) > int(route.get("evidence_link_count") or 0):
                add_error(errors, f"{ledger_row.get('claim_id')}: records_consumed exceeds canonical evidence links")
            reconciliation = route.get("reused_record_fate_reconciliation") or {}
            if reconciliation:
                if reconciliation.get("reconciles") is not True:
                    add_error(errors, f"{ledger_row.get('claim_id')}: reused record fate accounting does not reconcile")
                if int(reconciliation.get("loaded") or 0) != (
                    int(reconciliation.get("identity_domain_directness_rejected") or 0)
                    + int(reconciliation.get("considered_for_verdict") or 0)
                ):
                    add_error(errors, f"{ledger_row.get('claim_id')}: reused loaded records do not equal filtered plus considered records")

        forbidden_score_terms = (
            "host range", "efficiency of plating", " eop", "phage therapy",
            "time-kill", "time kill", "biofilm", "in vivo", "cfu reduction",
        )
        for query in ledger_row.get("queries_attempted") or []:
            query_text = str(query.get("query") or query.get("logical_query_text") or "").lower()
            if any(term in query_text for term in forbidden_score_terms):
                add_error(errors, f"{ledger_row.get('claim_id')}: score route contains host/therapy query {query_text}")

    for route in report.get("unsupported_claim_routes") or []:
        if "score reliability" not in str(route.get("claim_id") or "").lower():
            continue
        for field in typed_id_fields + ("leaf_claim_ids",):
            if not isinstance(route.get(field), list):
                add_error(errors, f"{route.get('claim_id')}: unsupported score route missing {field}")


def verify_external_validation_separation(report, errors):
    """DELFI consistency/provenance is traceability only, never external reliability."""
    if not report.get("canonical_state_hash"):
        return
    ranking = report.get("ranking_reliability") or {}
    if genomic_safety_only_report(report):
        if (
            ranking.get("ranking_status") != "not_assessed"
            or ranking.get("calculation_stage") != "not_executed"
        ):
            add_error(
                errors,
                "genomic-safety-only run must record ranking as not assessed",
            )
    elif ranking.get("calculation_stage") != "post_external_leaf_validation":
        add_error(errors, "ranking reliability was not calculated after external score-leaf validation")
    for phage in report.get("ranked_phages") or []:
        reliability = phage.get("score_reliability_external") or {}
        external = phage.get("external_literature_validation") or {}
        if reliability.get("final_score_reliability") == "externally_supported_but_provenance_limited":
            add_error(errors, f"{phage.get('phage_id')}: DELFI provenance changed external score reliability status")
        if any("missing_provenance" in str(reason) for reason in reliability.get("confidence_cap_reasons") or []):
            add_error(errors, f"{phage.get('phage_id')}: DELFI provenance was used as an external confidence cap")
        if external.get("status") and reliability.get("external_validation_status") != external.get("status"):
            add_error(errors, f"{phage.get('phage_id')}: external score status is not sourced from external evidence")
        route = phage.get("external_evidence_route") or {}
        if as_float(route.get("provenance_confidence_effect")) != 0.0 or as_float(route.get("provenance_ranking_effect")) != 0.0:
            add_error(errors, f"{phage.get('phage_id')}: DELFI provenance has a non-zero external route effect")

    summary_row = report.get("evidence_improvement_run_summary") or {}
    if "fresh_queries" in summary_row:
        add_error(errors, "evidence summary exposes ambiguous fresh_queries metric; use logical/backend metrics")
    for field in ("logical_queries_executed", "backend_requests_executed"):
        if field not in summary_row:
            add_error(errors, f"evidence summary missing canonical metric {field}")
    logical = int(summary_row.get("logical_queries_executed") or 0)
    backend = int(summary_row.get("backend_requests_executed") or 0)
    if backend > logical * 2:
        add_error(errors, "backend requests exceed the two-backend fan-out for logical queries")

    for row in (report.get("product_validation_summary") or []) + (report.get("product_evidence_acquisition_plan") or []):
        claim_text = norm(row.get("claim_or_relation") or row.get("claim_id"))
        if "therapeutic readiness" in claim_text:
            if row.get("claim_type") != "therapeutic_interpretation":
                add_error(errors, f"{row.get('claim_or_relation') or row.get('claim_id')}: therapeutic route has the wrong claim type")
            if row.get("claim_domain") not in {"therapeutic_readiness", "therapeutic_efficacy"}:
                add_error(errors, f"{row.get('claim_or_relation') or row.get('claim_id')}: therapeutic route has the wrong claim domain")
            if row.get("evidence_domain") not in {"therapeutic_efficacy", "therapeutic_pharmacokinetics", "production_purity"}:
                add_error(errors, f"{row.get('claim_or_relation') or row.get('claim_id')}: therapeutic route lacks therapeutic evidence domain")
            if row.get("claim_domain") == "genomic_score" or row.get("evidence_domain") == "genomic_score":
                add_error(errors, f"{row.get('claim_or_relation') or row.get('claim_id')}: therapeutic readiness was routed through genomic_score")


def verify_semantic_claim_contracts(report, errors):
    """Fail closed on semantic layer drift, not just malformed rendering."""
    if not report.get("canonical_state_hash"):
        return
    diagnostic = report.get("reported_claim_consistency_layer") or {}
    for field in (
        "diagnostic_only",
        "counts_as_evidence",
        "score_reliability_effect",
        "ranking_reliability_effect",
        "evidence_improvement_budget_effect",
    ):
        expected = False if field in {"counts_as_evidence"} else 0.0 if field.endswith("effect") else True
        if diagnostic.get(field) != expected:
            add_error(errors, f"reported-claim consistency contract violates diagnostic-only field {field}")
    if diagnostic.get("validation_source_of_truth") != "external_literature_and_database_evidence":
        add_error(errors, "reported-claim consistency contract does not name external evidence as the validation source")

    contract = report.get("semantic_claim_priority_contract") or {}
    if contract.get("required_score_leaf_claim_types") != "dynamic_from_active_claim_specs":
        add_error(errors, "claim priority registry does not delegate required leaves to active ClaimSpecs")
    if contract.get("required_score_leaf_policy") != "actual_material_claim_specs_for_each_included_candidate":
        add_error(errors, "claim priority registry does not use the actual material ClaimSpec denominator")
    if contract.get("required_score_leaf_claim_types_equal_ranking_critical_blockers") is not True:
        add_error(errors, "claim priority registry has a score-leaf/ranking-blocker mismatch")
    hard_safety = contract.get("hard_safety") or {}
    if hard_safety.get("independent_external_route") is not False:
        add_error(errors, "hard_safety parent exposes an independent external route")
    if hard_safety.get("child_claim_types") != "adapter_declared_material_claims":
        add_error(errors, "hard_safety parent does not aggregate adapter-declared material children")

    all_links = list(report.get("evidence_claim_links") or [])
    for phage in report.get("ranked_phages") or []:
        reliability = phage.get("score_reliability_external") or {}
        trace = reliability.get("confidence_trace") or {}
        for field in (
            "improvement_loop_confidence",
            "external_verdict_confidence",
            "reported_score_reliability_confidence",
            "maturity_decision_confidence",
        ):
            if field not in trace:
                add_error(errors, f"{phage.get('phage_id')}: missing separate confidence field {field}")
        if reliability.get("reported_claim_consistency_effect") != "none_diagnostic_only":
            add_error(errors, f"{phage.get('phage_id')}: reported-claim consistency has a reliability effect")
        route = phage.get("external_evidence_route") or {}
        links = list(route.get("evidence_claim_links") or [])
        for leaf_route in (route.get("leaf_routes") or {}).values():
            links.extend(leaf_route.get("evidence_claim_links") or [])
        all_links.extend(links)
        for link in links:
            target = str(link.get("target_leaf_claim_id") or "")
            source = str(link.get("source_query_leaf_id") or "")
            if source != target:
                add_error(errors, f"{phage.get('phage_id')}: EvidenceClaimLink crosses score-leaf identity")
            if "NO_HARD_SAFETY_MARKERS" in target.upper():
                add_error(errors, f"{phage.get('phage_id')}: hard_safety parent has an independent EvidenceClaimLink")

    link_ids = {link.get("evidence_link_id") for link in all_links if link.get("evidence_link_id")}
    for row in report.get("literature_evidence_coverage_matrix") or []:
        if row.get("source_of_truth") != "canonical_EvidenceClaimLinks":
            add_error(errors, "coverage matrix is not sourced from canonical EvidenceClaimLinks")
        if not set(row.get("evidence_link_ids") or []).issubset(link_ids):
            add_error(errors, f"coverage row {row.get('candidate')}/{row.get('domain')} references an unknown evidence link")
    for row in ((report.get("user_test_summary") or {}).get("candidate_literature_summary") or []):
        if row.get("source_of_truth") != "canonical_EvidenceClaimLinks":
            add_error(errors, f"candidate literature summary for {row.get('candidate')} is not link-derived")
        if not set(row.get("evidence_link_ids") or []).issubset(link_ids):
            add_error(errors, f"candidate literature summary for {row.get('candidate')} references an unknown evidence link")


def verify_schema_claim_capability_contracts(report, errors):
    """Independently reconstruct topology and reject guessed scientific routes."""
    for phage in report.get("ranked_phages") or []:
        candidate = str(phage.get("phage_id") or "")
        contract = phage.get("claim_spec_contract") or {}
        topology = contract.get("schema_topology_contract") or {}
        # Historical accepted artifacts are verified by their recorded v1/v2
        # adapter rules elsewhere.  New topology contracts must satisfy this
        # stronger independent reconstruction.
        if not topology:
            continue
        if not all(topology.get(field) for field in (
            "schema_id", "schema_version", "schema_adapter_version",
            "topology_contract_version",
        )):
            add_error(errors, f"{candidate}: schema topology lacks versioned identity")
        leaf_routes = (
            (phage.get("external_evidence_route") or {}).get("leaf_routes")
            or {}
        )
        parent_verdicts = (
            (phage.get("score_vs_literature_verdict") or {})
            .get("score_parent_verdicts") or {}
        )
        seen_children = set()
        for parent in topology.get("score_parents") or []:
            parent_id = str(parent.get("parent_id") or parent.get("claim_id") or "")
            declarations = parent.get("child_claim_declarations") or []
            declared_ids = [str(row.get("claim_id")) for row in declarations if row.get("claim_id")]
            if list(parent.get("child_claim_ids") or []) != declared_ids:
                add_error(errors, f"{parent_id}: child IDs do not reconstruct from declarations")
            required_ids = [
                str(row.get("claim_id")) for row in declarations
                if row.get("material") is True
                and (row.get("applicability_decision") or {}).get("decision")
                != "not_applicable"
            ]
            if list(parent.get("required_leaf_claim_ids") or []) != required_ids:
                add_error(errors, f"{parent_id}: required denominator differs from schema roles")
            if len(declared_ids) != len(set(declared_ids)):
                add_error(errors, f"{parent_id}: duplicate schema child declaration")
            seen_children.update(declared_ids)
            unsupported_ids = []
            unsupported_material_ids = []
            for child in declarations:
                claim_id = str(child.get("claim_id") or "")
                claim_type = child.get("canonical_claim_type")
                route = (contract.get("claim_capability_routes") or {}).get(claim_id) or {}
                registered_capabilities = VERIFIER_CLAIM_CAPABILITIES.get(claim_type)
                if registered_capabilities is None:
                    unsupported_ids.append(claim_id)
                    if (
                        child.get("material") is True
                        and (child.get("applicability_decision") or {}).get("decision")
                        != "not_applicable"
                        and child.get("legacy_schema_compatibility_claim") is not True
                    ):
                        unsupported_material_ids.append(claim_id)
                    legacy_pending = bool(
                        child.get("legacy_schema_compatibility_claim") is True
                        and route.get("route_state")
                        == "legacy_schema_claim_pending_capability_registration"
                        and route.get("leaf_state") == "pending_automated_action"
                        and route.get("fail_closed") is True
                    )
                    if (
                        route.get("route_state") != "unsupported_material_claim"
                        and not legacy_pending
                    ):
                        add_error(errors, f"{claim_id}: unknown claim received a guessed route")
                    if any(route.get(field) for field in (
                        "applicable_primary_routes", "supporting_routes", "escalation_routes",
                    )):
                        add_error(errors, f"{claim_id}: unsupported claim exposes a scientific capability")
                else:
                    routed_ids = {
                        row.get("capability_id")
                        for field in (
                            "applicable_primary_routes", "supporting_routes", "escalation_routes",
                        )
                        for row in route.get(field) or []
                    }
                    if not routed_ids <= registered_capabilities:
                        add_error(errors, f"{claim_id}: claim executes an unregistered capability")
                    if not route.get("applicable_primary_routes") and route.get("route_state") != "technical_blocker":
                        add_error(errors, f"{claim_id}: known claim has neither primary route nor technical blocker")
                applicability = child.get("applicability_decision") or {}
                if applicability.get("decision") == "not_applicable":
                    for field in (
                        "rule_id", "rule_version", "source", "provenance",
                        "verification_result",
                    ):
                        if not applicability.get(field):
                            add_error(errors, f"{claim_id}: not-applicable claim lacks {field}")
                    if applicability.get("verification_result") != "verified":
                        add_error(errors, f"{claim_id}: not-applicable decision is unverified")
            if sorted(parent.get("unsupported_material_claim_ids") or []) != sorted(
                unsupported_material_ids
            ):
                add_error(errors, f"{parent_id}: unsupported material children do not reconcile")
            if unsupported_material_ids and parent.get("positive_validation_blocked") is not True:
                add_error(errors, f"{parent_id}: unsupported material child did not fail closed")
            verdict = parent_verdicts.get(parent_id) or {}
            if unsupported_material_ids and verdict.get("positive_external_validation_achieved") is True:
                add_error(errors, f"{parent_id}: unsupported material child disappeared from aggregation")
        material_ids = {
            str(spec.get("claim_id"))
            for spec in contract.get("material_claim_specs") or []
            if spec.get("claim_id")
        }
        if seen_children != material_ids:
            add_error(errors, f"{candidate}: schema parents do not own every material child exactly once")
        for leaf_id, route in leaf_routes.items():
            if leaf_id not in seen_children:
                add_error(errors, f"{candidate}/{leaf_id}: undeclared child affects parent execution")

def verify_unsupported_claim_routes(report, markdown_text, errors):
    routes = report.get("unsupported_claim_routes") or []
    strict_typed_contract = bool(report.get("canonical_state_hash"))
    replanner_unexecuted_claims = set()
    outputs_dir = report.get("outputs_dir")
    plan = {}
    if outputs_dir:
        try:
            plan_path = Path(outputs_dir) / "evidence_need_plan.json"
            plan = read_json(plan_path) if plan_path.exists() else {}
        except (OSError, ValueError, TypeError):
            plan = {}
        for item in ((plan.get("llm_query_replanner") or {}).get("items") or []):
            if item.get("replanner_requested", item.get("triggered")) and not item.get("replanner_executed", item.get("live_call_attempted") or item.get("cache_hit")):
                replanner_unexecuted_claims.add(item.get("claim_id"))
    routes_by_claim = {row.get("claim_id"): row for row in routes if row.get("claim_id")}
    # Claim-level recall failures require an executed bounded replan before a
    # score route may report that no materially new strategy remains.
    replanner = plan.get("llm_query_replanner") or {}
    replanner_items = replanner.get("items") or []
    for ledger_row in report.get("evidence_improvement_ledger") or []:
        claim_id = str(ledger_row.get("claim_id") or "")
        if "score reliability" not in claim_id.lower():
            continue
        if independent_sequence_screen_capability_boundary(ledger_row):
            # This is a terminal capability boundary, not a conclusion from
            # literature silence, so it must not demand a futile replan.
            continue
        queries = [query for query in ledger_row.get("queries_attempted") or [] if query.get("executed", True)]
        if not queries:
            continue
        unique = sum(int(query.get("new_unique_records") or 0) for query in queries)
        identity = max([int(query.get("records_after_identity_filter") or 0) for query in queries] or [0])
        domain = max([int(query.get("records_after_domain_filter") or 0) for query in queries] or [0])
        duplicate = sum(int((query.get("rejection_reason_counts") or {}).get("duplicate") or 0) for query in queries)
        returned = sum(int(query.get("records_found") or 0) for query in queries)
        recall_failure = (
            unique == 0
            or identity == 0
            or domain == 0
            or (returned > 0 and duplicate / returned >= 0.70)
        )
        if not recall_failure:
            continue
        candidate = claim_id.split(" score reliability", 1)[0].strip()
        candidate_items = [
            item for item in replanner_items
            if str(item.get("claim_id") or "").split("_", 1)[0].lower() == candidate.lower()
            and item.get("replan_required")
        ]
        executed_replan = any(
            item.get("replanner_executed", item.get("live_call_attempted") or item.get("cache_hit"))
            for item in candidate_items
        )
        pending_replan = any(
            not item.get("replanner_executed", item.get("live_call_attempted") or item.get("cache_hit"))
            for item in candidate_items
        )
        route_row = routes_by_claim.get(claim_id) or {}
        if (not candidate_items or pending_replan or not executed_replan) and route_row.get("next_search_action") == "no_materially_new_external_strategy":
            add_error(errors, f"{claim_id}: zero-yield claim terminated before its bounded replanner executed")
    below_target = [
        row for row in report.get("evidence_improvement_ledger") or []
        if as_float(row.get("confidence_after_improvement")) < as_float(row.get("target_confidence") or CUSTOMER_GRADE_THRESHOLD)
    ]
    scoped = genomic_safety_only_report(report)
    if below_target and not scoped and "## Active Evidence Routes" not in markdown_text:
        add_error(errors, "below-target claims are missing the Active Evidence Routes Markdown section")
    if below_target and not scoped and "## Claim Search Execution" not in markdown_text:
        add_error(errors, "below-target claims are missing the Claim Search Execution Markdown section")
    required = (
        "current_confidence",
        "target_confidence",
        "missing_evidence_route",
        "search_or_audit_attempted",
        "search_attempted",
        "structured_provenance_audit_attempted",
        "pairwise_audit_attempted",
        "audit_attempted",
        "why_not_supported",
        "next_search_action",
        "stopping_reason",
        "more_fetching_can_help",
        "more_fetching_allowed_by_current_budget",
        "can_confidence_be_improved_by_more_fetching",
        "logical_queries_generated",
        "logical_queries_executed",
        "backend_requests_executed",
        "records_returned",
        "unique_records",
        "identity_survivors",
        "domain_survivors",
        "directness_survivors",
        "finalists",
        "query_refinements",
    )
    if strict_typed_contract:
        required += (
            "query_slot_ids", "logical_query_ids", "backend_request_ids", "leaf_claim_ids",
            "terminal_reason", "final_confidence", "gap_remaining", "strategies_attempted",
            "further_search_unlikely_reason", "experimental_evidence_required",
        )
    allowed_final_states = {
        "bounded_literature_exhausted",
        "no_materially_new_strategy",
        "search_budget_ended_unresolved",
        "structured_provenance_missing_after_artifact_search",
        "full_text_manual_review_required",
        "external_assay_required",
        "external_source_pending",
        "direct_evidence_found",
        "pending_replan",
        "deferred",
    }
    for ledger_row in below_target:
        claim_id = ledger_row.get("claim_id")
        route_row = routes_by_claim.get(claim_id)
        if not route_row:
            add_error(errors, f"{claim_id}: passive unsupported claim has no active evidence route")
            continue
        if "## Claim Search Execution" in markdown_text and str(claim_id) not in markdown_text:
            add_error(errors, f"{claim_id}: claim is missing from Claim Search Execution Markdown")
        for field in required:
            if field not in route_row or route_row.get(field) is None or route_row.get(field) == "":
                add_error(errors, f"{claim_id}: unsupported claim route missing {field}")
        if route_row.get("target_status") not in {"complete", "incomplete"}:
            add_error(errors, f"{claim_id}: unsupported claim route has invalid target_status")
        execution_state = route_row.get("execution_state")
        if (
            route_row.get("bounded_search_completed") is False
            and route_row.get("more_fetching_can_help") is True
            and route_row.get("next_search_action")
            and route_row.get("missing_evidence_route") != "external_source_required"
        ):
            if route_row.get("execution_state") != "pending_replan" or route_row.get("literature_state") != "pending_replan" or route_row.get("target_status") != "incomplete":
                add_error(errors, f"{claim_id}: incomplete searchable route was not propagated to pending_replan")
        if execution_state == "pending_replan":
            if route_row.get("literature_state") != "pending_replan" or route_row.get("target_status") != "incomplete":
                add_error(errors, f"{claim_id}: pending replan does not propagate to literature_state and target_status")
            if route_row.get("final_state") in {"search_budget_ended_unresolved", "bounded_literature_exhausted"}:
                add_error(errors, f"{claim_id}: pending replan is incorrectly reported as literature-exhausted")
            if route_row.get("next_search_action") != "run_bounded_query_replanner":
                add_error(errors, f"{claim_id}: pending replan lacks the executable replanner action")
            if route_row.get("more_fetching_can_help") is not True:
                add_error(errors, f"{claim_id}: pending replan incorrectly says more fetching cannot help")
        if execution_state == "deferred" and route_row.get("pairwise_state") != "deferred":
            add_error(errors, f"{claim_id}: deferred zero-query pairwise route lacks pairwise_state=deferred")
        route = route_row.get("missing_evidence_route")
        if route not in UNSUPPORTED_CLAIM_ROUTES:
            add_error(errors, f"{claim_id}: unsupported claim has invalid evidence route {route}")
        if route == "external_source_required":
            if route_row.get("execution_state") != "planned":
                add_error(errors, f"{claim_id}: pending external source is not planned")
            if route_row.get("final_state") != "external_source_pending":
                add_error(errors, f"{claim_id}: pending external source has the wrong final state")
            if route_row.get("search_attempted") or route_row.get("bounded_search_completed"):
                add_error(errors, f"{claim_id}: unexecuted external source is presented as a completed search")
            if not route_row.get("required_evidence_source_types"):
                add_error(errors, f"{claim_id}: pending external source omits its source contract")
            if not route_row.get("next_search_action"):
                add_error(errors, f"{claim_id}: pending external source omits its executable next action")
        expected_audit_attempted = bool(
            route_row.get("structured_provenance_audit_attempted")
            or route_row.get("pairwise_audit_attempted")
        )
        if route_row.get("audit_attempted") is not expected_audit_attempted:
            add_error(errors, f"{claim_id}: audit_attempted is not derived from canonical audit operations")
        operation_fields = (
            "search_attempted", "structured_provenance_audit_attempted",
            "pairwise_audit_attempted", "audit_attempted",
        )
        if any(ledger_row.get(field) != route_row.get(field) for field in operation_fields):
            add_error(errors, f"{claim_id}: ledger and unsupported route operation states contradict")
        if route not in {"exhausted_bounded", "search_budget_ended", "assay_required_external", "external_source_required", "literature_iterative_fetch"} and route_row.get("search_or_audit_attempted") is not True:
            add_error(errors, f"{claim_id}: active evidence route was reported without a search/audit attempt")
        if route_row.get("search_or_audit_attempted") and route_row.get("final_state") not in allowed_final_states:
            add_error(errors, f"{claim_id}: attempted unsupported route lacks a valid final evidence state")
        if route_row.get("target_status") == "incomplete" and route_row.get("execution_state") == "exhausted":
            if route_row.get("final_state") not in {"no_materially_new_strategy", "external_assay_required", "direct_evidence_found", "full_text_manual_review_required", "structured_provenance_missing_after_artifact_search"}:
                add_error(errors, f"{claim_id}: incomplete claim is marked exhausted without a valid terminal state")
        if route_row.get("final_state") == "no_materially_new_strategy":
            candidate = claim_sample_hint(claim_id)
            candidate_replans = [
                item for item in replanner_items
                if claim_sample_hint(item.get("claim_id")) == candidate and item.get("replan_required")
            ]
            if not any(item.get("replanner_executed") is True for item in candidate_replans):
                add_error(errors, f"{claim_id}: no_materially_new_strategy was emitted before a bounded replan executed")
        if route == "literature_iterative_fetch" or route == "search_budget_ended":
            if route_row.get("stopping_reason") == "iteration_completed_refinement_pending":
                add_error(errors, f"{claim_id}: pending iteration was finalized instead of executed or explicitly budget-ended")
            if not route_row.get("next_search_action"):
                add_error(errors, f"{claim_id}: unresolved search route lacks an executable next action")
        if route == "structured_provenance_search":
            if route_row.get("structured_provenance_search_attempted") is not True:
                add_error(errors, f"{claim_id}: structured provenance route lacks attempted=true")
            if not isinstance(route_row.get("searched_locations"), list) or not route_row.get("searched_locations"):
                add_error(errors, f"{claim_id}: structured provenance route lacks searched_locations")
            if not isinstance(route_row.get("missing_items"), list):
                add_error(errors, f"{claim_id}: structured provenance route lacks missing_items")
            if route_row.get("missing_items") and route_row.get("next_action") != "provide_raw_DELFI_or_annotation_artifacts":
                add_error(errors, f"{claim_id}: missing structured provenance has the wrong next action")
            if route_row.get("queries_used"):
                add_error(errors, f"{claim_id}: structured marker/score provenance was incorrectly routed to literature search")
        if route in {"exhausted_bounded", "search_budget_ended"} and execution_state != "pending_replan":
            if not route_row.get("queries_used"):
                add_error(errors, f"{claim_id}: bounded exhausted claim has no searched queries")
            if not route_row.get("stopping_reason"):
                add_error(errors, f"{claim_id}: bounded exhausted claim has no stop reason")
            if route_row.get("final_state") not in {"bounded_literature_exhausted", "no_materially_new_strategy", "search_budget_ended_unresolved", "direct_evidence_found"}:
                add_error(errors, f"{claim_id}: bounded exhausted route has the wrong final state")
            if route == "exhausted_bounded" and route_row.get("bounded_search_completed") is not True:
                add_error(errors, f"{claim_id}: legacy exhausted route lacks a completed bounded trace")
            if int(route_row.get("records_returned") or 0) == 0 and "Evidence was not found by this bounded search; the claim remains unresolved" not in str(route_row.get("why_not_supported") or ""):
                add_error(errors, f"{claim_id}: zero-result search is presented as evidence absence instead of bounded-search non-retrieval")
        logical = int(route_row.get("logical_queries_generated") or 0)
        backend = int(route_row.get("backend_requests_executed") or 0)
        returned = int(route_row.get("records_returned") or 0)
        unique = int(route_row.get("unique_records") or 0)
        if backend > logical * 2:
            add_error(errors, f"{claim_id}: per-claim backend requests exceed logical-query fan-out")
        if unique > returned:
            add_error(errors, f"{claim_id}: current-search unique records exceed records returned")
        survivors = [
            int(route_row.get("unique_records") or 0),
            int(route_row.get("identity_survivors") or 0),
            int(route_row.get("domain_survivors") or 0),
            int(route_row.get("directness_survivors") or 0),
            int(route_row.get("finalists") or 0),
        ]
        if any(later > earlier for earlier, later in zip(survivors, survivors[1:])):
            add_error(errors, f"{claim_id}: per-claim search funnel survivor counts are non-monotonic")
        claim_text = norm(claim_id)
        is_pairwise = (
            " / " in str(claim_id or "")
            or "exact order" in claim_text
            or "row order" in claim_text
            or "soft tie" in claim_text
            or "soft-tie" in claim_text
        )
        if is_pairwise:
            query_ids = route_row.get("logical_query_ids") or route_row.get("query_slot_ids") or route_row.get("query_trace_ids") or []
            if route_row.get("search_attempted") is True and not query_ids:
                add_error(errors, f"{claim_id}: pairwise search attempted=true without actual query IDs")
            if route_row.get("search_attempted") is not True and query_ids:
                add_error(errors, f"{claim_id}: pairwise query IDs exist while search_attempted=false")
            if route_row.get("missing_evidence_route") in {"exhausted_bounded", "search_budget_ended"} and not query_ids:
                add_error(errors, f"{claim_id}: pairwise bounded search has no typed query IDs")
            if not query_ids:
                if route_row.get("search_or_audit_attempted") is True:
                    if route_row.get("pairwise_audit_attempted") is not True:
                        add_error(errors, f"{claim_id}: zero-query pairwise route cannot be attempted")
                if route_row.get("final_state") not in {"deferred", "not_attempted"}:
                    if route_row.get("pairwise_audit_attempted") is not True:
                        add_error(errors, f"{claim_id}: zero-query pairwise route must be deferred or not_attempted")
                if route_row.get("missing_evidence_route") == "assay_required_external":
                    if route_row.get("pairwise_audit_attempted") is not True:
                        add_error(errors, f"{claim_id}: zero-query pairwise route cannot be external_assay_required")
                if route_row.get("pairwise_audit_attempted") is not True and (
                    route_row.get("execution_state") != "deferred" or route_row.get("pairwise_state") != "deferred"
                ):
                    add_error(errors, f"{claim_id}: zero-query pairwise route must expose execution_state=deferred and pairwise_state=deferred")
                if route_row.get("pairwise_audit_attempted") is not True and "no validated separator exists in audited evidence; dedicated pairwise search was not executed." not in str(route_row.get("why_not_supported") or ""):
                    add_error(errors, f"{claim_id}: zero-query pairwise wording overstates the audit state")
        if int(route_row.get("pdfs_downloaded") or 0) > 0 and int(route_row.get("records_after_directness_filter") or 0) == 0:
            add_error(errors, f"{claim_id}: PDF download occurred before any directness candidate")
        next_action = norm(route_row.get("next_search_action"))
        if next_action in {
            "context_only", "zero_confidence_effect", "wrong_claim_domain",
            "wrong_domain", "wrong_identity", "no_direct_candidates", "not_supported",
        }:
            add_error(errors, f"{claim_id}: next_search_action is only a rejection label, not an action")
        if "search" in next_action and route_row.get("more_fetching_can_help") is not True:
            add_error(errors, f"{claim_id}: refined search next action contradicts more_fetching_can_help=false")
        if strict_typed_contract:
            if route_row.get("final_confidence") != route_row.get("current_confidence"):
                add_error(errors, f"{claim_id}: final_confidence contradicts current_confidence")
            expected_gap = max(
                0.0,
                as_float(route_row.get("target_confidence")) - as_float(route_row.get("current_confidence")),
            )
            if abs(as_float(route_row.get("gap_remaining")) - expected_gap) > 1e-6:
                add_error(errors, f"{claim_id}: gap_remaining is not derived from current and target confidence")
            if not isinstance(route_row.get("strategies_attempted"), list):
                add_error(errors, f"{claim_id}: strategies_attempted is not a list")
            if route_row.get("search_attempted") is True and route_row.get("more_fetching_can_help") is True and route_row.get("more_fetching_allowed_by_current_budget") is False:
                terminal_reason = route_row.get("terminal_reason") or route_row.get("stopping_reason")
                allowed_terminal_reasons = {
                    "no_materially_new_external_strategy",
                    "no_materially_novel_strategy_after_replanner_execution",
                    "query_replanner_budget_exhausted",
                    "literature_or_database_evidence_cannot_resolve_claim",
                    "literature_cannot_resolve_claim",
                    "direct_experimental_evidence_required",
                    "hard_global_runtime_or_API_budget_reached",
                    "hard_global_runtime_budget_reached",
                    "hard_global_API_budget_reached",
                    "direct_external_genomic_evidence_required",
                    "independent_sequence_screen_required",
                    "exact_accession_required",
                    "blocked_missing_database_executor",
                    "experimental_evidence_required",
                    "blocked_missing_provenance_executor",
                    "external_assay_required",
                    "reused_evidence_no_fresh_search",
                    "strong_contradiction_already_resolves_claim",
                    "full_text_manual_review_required",
                }
                if terminal_reason not in allowed_terminal_reasons:
                    add_error(errors, f"{claim_id}: more_fetching_can_help=true has no valid terminal reason for the denied action")
            if route_row.get("experimental_evidence_required") is True and route_row.get("more_fetching_can_help") is False:
                if route_row.get("terminal_reason") not in {
                    "direct_experimental_evidence_required",
                    "literature_or_database_evidence_cannot_resolve_claim",
                    "external_assay_required",
                    "strong_contradiction_already_resolves_claim",
                }:
                    add_error(errors, f"{claim_id}: experimental evidence requirement has no matching terminal reason")
        if route_row.get("more_fetching_allowed_by_current_budget") is True and route_row.get("more_fetching_can_help") is not True:
            add_error(errors, f"{claim_id}: current budget allows fetching that cannot help")
        if (
            route_row.get("next_search_action") == "no_materially_new_external_strategy"
            or route_row.get("stopping_reason") == "no_materially_new_external_strategy"
        ) and claim_id in replanner_unexecuted_claims:
            add_error(errors, f"{claim_id}: no_materially_new terminal was emitted before the planned query replan executed")
        if (
            route_row.get("more_fetching_allowed_by_current_budget") is True
            and route_row.get("stopping_reason") in {"query_budget_exhausted", "zero_records_after_retry", "no_direct_candidates_after_retry"}
        ):
            add_error(errors, f"{claim_id}: exhausted claim still says more fetching is allowed by current budget")
        if route_row.get("can_confidence_be_improved_by_more_fetching") != route_row.get("more_fetching_can_help"):
            add_error(errors, f"{claim_id}: legacy fetching-help field contradicts more_fetching_can_help")
        if "score reliability" in norm(claim_id):
            external_route = route_row.get("external_evidence_route") or {}
            if route_row.get("external_verdict") not in EXTERNAL_SCORE_VERDICTS:
                add_error(errors, f"{claim_id}: external score route lacks a consumed supported/weakened/contradicted/unresolved verdict")
            terminal_inconclusive = terminal_inconclusive_score_aggregate(external_route)
            if terminal_inconclusive and route_row.get("external_verdict_consumed") is True:
                add_error(errors, f"{claim_id}: terminal inconclusive score route consumed a final verdict")
            elif (
                not terminal_inconclusive
                and route_row.get("external_verdict_consumed") is not True
                and external_route.get("terminal_state") != "pending_replan"
            ):
                add_error(errors, f"{claim_id}: external score verdict was not consumed")
            provenance_route = route_row.get("provenance_route") or {}
            if provenance_route.get("terminates_external_validation") is True:
                add_error(errors, f"{claim_id}: provenance failure terminated the external score route")
            if route_row.get("search_attempted") is True and external_route.get("active") is not True:
                add_error(errors, f"{claim_id}: executed score searches lack an active external evidence route")
            if route_row.get("more_fetching_can_help") is False and external_route.get("terminal_state") not in {
                "no_materially_new_external_strategy",
                "no_materially_new_strategy",
                "duplicate_saturation_zero_novelty",
                "query_budget_exhausted",
                "direct_evidence_found",
                "candidate_verdict_resolved",
                "blocked_missing_database_executor",
                "experimental_evidence_required",
            }:
                add_error(errors, f"{claim_id}: score route stopped without an explicit terminal reason")
        for field in required:
            if field in ledger_row and ledger_row.get(field) != route_row.get(field):
                add_error(errors, f"{claim_id}: ledger {field} contradicts unsupported claim route")


def verify_proof_row_effect_fields(report, markdown_text, errors):
    for row in report_proof_rows(report):
        has_confidence_effect = "confidence_effect" in row or "confidence_delta" in row
        if has_confidence_effect:
            if row.get("effect_direction") not in {"supports", "weakens", "contradicts", "neutral"}:
                add_error(errors, f"{row.get('claim_id')}: proof row with confidence effect missing effect_direction")
            if row.get("status_effect") is None or row.get("status_effect") == "":
                add_error(errors, f"{row.get('claim_id')}: proof row with confidence effect missing status_effect")
            if "manual_review_triggered" not in row:
                add_error(errors, f"{row.get('claim_id')}: proof row with confidence effect missing manual_review_triggered")
        verdict = row.get("verdict")
        manual_review = row.get("manual_review_triggered") is True or row.get("status_effect") == "manual_review_required"
        if verdict in {"weakened", "contradicted"} or manual_review:
            if "confidence_delta" not in row:
                add_error(errors, f"{row.get('claim_id')}: weakened/manual-review proof row missing confidence_delta")
            allowed_effects = {"weakens", "contradicts"} if verdict in {"weakened", "contradicted"} else {"supports", "weakens", "contradicts"}
            if row.get("effect_direction") not in allowed_effects:
                add_error(errors, f"{row.get('claim_id')}: weakened/manual-review proof row missing effect_direction")
            if not row.get("status_effect"):
                add_error(errors, f"{row.get('claim_id')}: weakened/manual-review proof row missing status_effect")
            if row.get("status_effect") == "manual_review_required" and row.get("manual_review_triggered") is not True:
                add_error(errors, f"{row.get('claim_id')}: manual-review status effect lacks manual_review_triggered=true")
    if "Confidence delta" in markdown_text and (
        "Status effect" not in markdown_text
        or "Effect direction" not in markdown_text
        or (
            "Manual review triggered" not in markdown_text
            and "Automated ambiguity adjudication triggered"
            not in markdown_text
        )
    ):
        add_error(errors, "Markdown proof table shows confidence effect without status/effect explanation")


def verify_literature_proof_quality(report, markdown_text, errors):
    rows = report_proof_rows(report)
    if (
        rows
        and not genomic_safety_only_report(report)
        and "## Literature / Evidence Coverage Matrix" not in markdown_text
    ):
        add_error(errors, "Markdown missing ## Literature / Evidence Coverage Matrix")
    for row in rows:
        claim_id = row.get("claim_id")
        if row.get("metadata_conflict") is True:
            if row.get("final_route") == "finalist" or row.get("verdict") in {"supported", "partially_supported", "weakly_supported"}:
                add_error(errors, f"{claim_id}: metadata-conflicted record was used as external evidence")
            if row.get("manual_review_triggered") is not True and row.get("status_effect") != "manual_review_required":
                add_error(errors, f"{claim_id}: metadata conflict was not preserved for manual review")
            if "metadata" not in norm(row.get("exact_rejection_reason")):
                add_error(errors, f"{claim_id}: metadata-conflicted record lacks an explicit metadata rejection reason")
        for field in (
            "why_retrieved", "claim_tested_against", "identity_result", "domain_result",
            "directness_result", "proof_strength_result", "final_route", "exact_rejection_reason",
        ):
            if field not in row:
                add_error(errors, f"{claim_id}: proof record missing honesty-first field {field}")
        canonical_identity_tiers = {
            "exact_natural_candidate", "exact_engineered_derivative", "validated_alias",
            "related_phage", "host_bacterium", "tool_or_component", "unresolved_identity",
        }
        if row.get("candidate_identity_tier") not in canonical_identity_tiers:
            add_error(errors, f"{claim_id}: proof record uses non-canonical identity tier")
        if row.get("final_route") not in {"finalist", "manual_review", "context", "reject"}:
            add_error(errors, f"{claim_id}: proof record has invalid final_route")
        if row.get("final_route") != "finalist" and not row.get("exact_rejection_reason"):
            add_error(errors, f"{claim_id}: non-finalist proof record lacks exact rejection reason")
        if (
            row.get("candidate_identity_tier") == "validated_alias"
            and "wrong_identity" in norm(row.get("exact_rejection_reason"))
        ):
            add_error(errors, f"{claim_id}: accession-free canonical-name evidence is mislabeled wrong identity")
        tier = row.get("source_quality_tier")
        snippet_type = row.get("snippet_source_type")
        strength = row.get("proof_strength")
        direct_or_manual = row.get("claim_relevance") in {"direct", "partial", "weakens", "contradicts"} or row.get("manual_review_triggered") is True
        if tier not in SOURCE_QUALITY_TIERS:
            add_error(errors, f"{claim_id}: proof row missing or invalid source_quality_tier")
        if snippet_type not in SNIPPET_SOURCE_TYPES:
            add_error(errors, f"{claim_id}: proof row missing or invalid snippet_source_type")
        if strength not in PROOF_STRENGTHS:
            add_error(errors, f"{claim_id}: proof row missing or invalid proof_strength")
        if direct_or_manual:
            for field in (
                "candidate_name",
                "source_candidate_name",
                "accession_match",
                "genome_hash_match",
                "identity_basis",
                "identity_confidence",
                "identity_confidence_cap",
                "candidate_identity_tier",
                "identity_limitations",
                "identity_match",
                "domain_match",
                "claim_directness",
                "proof_strength",
            ):
                if field not in row:
                    add_error(errors, f"{claim_id}: direct/manual-review proof row missing {field}")
            if tier in NON_DIRECT_SOURCE_QUALITY_TIERS and row.get("identity_basis") != "engineered_or_recombinant_derivative":
                add_error(errors, f"{claim_id}: direct proof cannot use source_quality_tier={tier}")
        if row.get("identity_basis") == "exact_candidate_name_only" and direct_or_manual and row.get("manual_review_triggered") is not True:
            add_error(errors, f"{claim_id}: exact_candidate_name_only direct proof requires manual_review_triggered=true")
        if row.get("identity_basis") == "engineered_or_recombinant_derivative" and direct_or_manual:
            if row.get("manual_review_triggered") is not True:
                add_error(errors, f"{claim_id}: engineered/recombinant derivative requires manual review")
            if row.get("evidence_domain") == "tool_component":
                add_error(errors, f"{claim_id}: engineered/recombinant derivative was misclassified as tool/component domain")
            if "host" in norm(claim_id) and row.get("final_route") == "finalist":
                add_error(errors, f"{claim_id}: engineered derivative was used to validate natural-candidate host range")
        source_text = norm(f"{row.get('source_title')} {row.get('source')}")
        if "blood persistence" in source_text:
            if row.get("therapeutic_dimension") != "blood_persistence_pharmacokinetics":
                add_error(errors, f"{claim_id}: blood-persistence evidence lacks its bounded therapeutic dimension")
            if row.get("evidence_domain") != "therapeutic_pharmacokinetics":
                add_error(errors, f"{claim_id}: blood-persistence evidence escaped the pharmacokinetics domain")
            if "therapeutic" not in norm(claim_id) and row.get("final_route") == "finalist":
                add_error(errors, f"{claim_id}: blood-persistence evidence validates a non-therapeutic claim")
        if strength == "strong" and snippet_type in {"title", "metadata"}:
            add_error(errors, f"{claim_id}: strong proof cannot be title/metadata-only")
        if row.get("verdict") == "supported":
            if as_float(row.get("confidence_in_literature_verdict")) < CUSTOMER_GRADE_THRESHOLD:
                add_error(errors, f"{claim_id}: supported proof row below {CUSTOMER_GRADE_THRESHOLD}")
            if tier not in TRACEABLE_DIRECT_SOURCE_QUALITY_TIERS:
                add_error(errors, f"{claim_id}: supported proof row lacks traceable source quality tier")
            if snippet_type not in DIRECT_VALIDATION_SNIPPET_SOURCE_TYPES:
                add_error(errors, f"{claim_id}: supported proof row uses non-direct snippet source {snippet_type}")
            if row.get("identity_basis") not in {
                "exact_candidate_accession", "exact_candidate_genome_hash", "canonical_reference_accession",
            }:
                add_error(errors, f"{claim_id}: supported proof row lacks accession/genome-hash/canonical-reference identity basis")
            if row.get("identity_basis") == "canonical_reference_accession":
                if row.get("evidence_scope") != "canonical_reference_entity":
                    add_error(errors, f"{claim_id}: canonical-reference proof lacks canonical-reference evidence scope")
                if not row.get("canonical_reference_accession"):
                    add_error(errors, f"{claim_id}: canonical-reference proof lacks its accession")
                if row.get("exact_delfi_input_identity_proven") is True:
                    add_error(errors, f"{claim_id}: canonical reference was incorrectly claimed as exact DELFI input proof")
            if row.get("exact_claim_domain_match") is not True:
                add_error(errors, f"{claim_id}: supported proof row lacks exact claim-domain match")
            if strength != "strong":
                add_error(errors, f"{claim_id}: supported proof row must have proof_strength=strong")
            if not any(row.get(field) for field in ("pmid", "doi", "pmcid", "accession", "local_file_hash", "source_url")):
                add_error(errors, f"{claim_id}: supported proof row lacks PMID/DOI/accession/local hash/source URL")
        if row.get("effect_direction") == "supports" and row.get("verdict") in {"weakened", "contradicted"}:
            add_error(errors, f"{claim_id}: support effect_direction is mixed with negative verdict")
        if row.get("effect_direction") in {"weakens", "contradicts"} and row.get("verdict") in {"supported", "partially_supported", "weakly_supported"}:
            add_error(errors, f"{claim_id}: negative effect_direction is mixed with support verdict")
        if proof_rejected_or_wrong_domain(row) or proof_context_only(row):
            confidence_effect = as_float(row.get("confidence_effect", row.get("confidence_contribution")))
            if confidence_effect > 0:
                add_error(errors, f"{claim_id}: rejected/context evidence contributes positive confidence")

    # Summary and coverage counts describe scientific evidence attached to a
    # durable claim consumer. Raw retrieval/context rows remain auditable
    # above, but cannot enter these scientific counts merely by existing.
    count_rows = report_claim_link_attached_proof_rows(report)
    by_candidate = {}
    by_candidate_domain = {}
    for row in count_rows:
        candidate = proof_candidate(row)
        by_candidate.setdefault(candidate, []).append(row)
        by_candidate_domain.setdefault((candidate, proof_coverage_domain(row)), []).append(row)

    user_summary = report.get("user_test_summary") or {}
    for summary_row in user_summary.get("candidate_literature_summary") or []:
        candidate = summary_row.get("candidate")
        expected = proof_counts(by_candidate.get(candidate, []))
        for field in (
            "direct_exact_candidate_supporting_sources",
            "direct_exact_candidate_weakening_sources",
            "direct_exact_candidate_contradicting_sources",
            "direct_exact_candidate_manual_review_sources",
            "context_only_sources",
            "rejected_wrong_domain_sources",
            "supported_direct_claims",
            "partially_supported_claims",
            "weakened_claims",
            "contradicted_claims",
            "manual_review_claims",
            "context_only_claims",
            "not_validated_claims",
        ):
            if field in summary_row and int(summary_row.get(field) or 0) != int(expected.get(field) or 0):
                add_error(errors, f"{candidate}: candidate_literature_summary {field} contradicts proof rows")
        if int(summary_row.get("direct_exact_candidate_sources_used") or 0) != int(expected.get("direct_exact_candidate_supporting_sources") or 0):
            add_error(errors, f"{candidate}: direct_exact_candidate_sources_used must count support only")

    coverage_rows = report.get("literature_evidence_coverage_matrix")
    if rows and not isinstance(coverage_rows, list):
        add_error(errors, "report missing literature_evidence_coverage_matrix")
        return
    for coverage in coverage_rows or []:
        candidate = coverage.get("candidate")
        domain = coverage.get("domain")
        expected = proof_counts(by_candidate_domain.get((candidate, domain), []))
        for field in (
            "direct_exact_candidate_supporting_sources",
            "direct_exact_candidate_weakening_sources",
            "direct_exact_candidate_contradicting_sources",
            "direct_exact_candidate_manual_review_sources",
            "context_only_sources",
            "rejected_wrong_domain_sources",
        ):
            if int(coverage.get(field) or 0) != int(expected.get(field) or 0):
                add_error(errors, f"{candidate}/{domain}: coverage matrix {field} contradicts proof rows")


def is_ranking_reliability_runtime_profile(runtime_profile):
    """Accept ranking-first profiles while keeping unknown profiles strict."""
    return (
        runtime_profile.get("run_profile") in {
            "ranking-reliability",
            "full-phage-literature-profile",
        }
        and runtime_profile.get("ranking_first") is True
    )


def verify_execution_policy(report_json_path: Path, report, runtime_profile, errors):
    """Require scheduler, report, and runtime metadata to share one policy."""
    context_path = Path(report_json_path).parent / "pipeline_execution_context.json"
    if not context_path.exists():
        # Standalone audit fixtures and legacy artifacts predate the policy.
        return
    context = read_json(context_path)
    policy = context.get("execution_policy")
    if not isinstance(policy, dict):
        add_error(errors, "pipeline_execution_context.json missing immutable execution_policy")
        return
    if policy.get("required_leaf_first") is not True:
        add_error(errors, "execution_policy must require required-leaf-first scheduling")
    if policy.get("embedding_cache_reuse_policy") not in {
        "reuse_valid_keyed_vectors",
        "recompute_without_embedding_cache_reuse",
    }:
        add_error(errors, "execution_policy has an unsupported embedding cache policy")
    for field, actual in (
        ("run_profile", report.get("run_profile")),
        ("run_profile", runtime_profile.get("run_profile")),
        ("ranking_first", runtime_profile.get("ranking_first")),
    ):
        if policy.get(field) != actual:
            add_error(errors, f"execution_policy {field} disagrees with generated report/runtime artifact")
    if policy.get("report_audience") != report.get("requested_report_audience", report.get("report_audience")):
        add_error(errors, "execution_policy report_audience disagrees with requested report audience")
    if runtime_profile.get("report_audience") != report.get("report_audience"):
        add_error(errors, "runtime_profile report_audience disagrees with effective report audience")


def verify_runtime_profile(runtime_profile, run_summary, errors):
    total = as_float(runtime_profile.get("total_runtime_seconds"))
    wall_clock = as_float(runtime_profile.get("wall_clock_runtime_seconds"), total)
    pipeline_runtime = as_float(runtime_profile.get("pipeline_runtime_seconds"), total)
    evidence_runtime = as_float(runtime_profile.get("evidence_improvement_runtime_seconds"))
    live_llm_calls = int(runtime_profile.get("live_llm_calls") or run_summary.get("llm_live_calls_attempted") or 0)
    finalist_records = int((runtime_profile.get("counters") or {}).get("finalist_records") or runtime_profile.get("finalist_records") or 0)
    judge_finalists_only = bool(run_summary.get("judge_finalists_only_requested") or runtime_profile.get("judge_finalists_only_requested"))
    unaccounted = as_float(runtime_profile.get("unaccounted_runtime_seconds"))
    unaccounted_fraction = as_float(runtime_profile.get("unaccounted_runtime_fraction"))
    explained = sum(as_float(runtime_profile.get(field)) for field in (
        "cached_evidence_loading_runtime_seconds",
        "targeted_fetch_runtime_seconds",
        "rag_runtime_seconds",
        "llm_judge_runtime_seconds",
        "report_generation_runtime_seconds",
        "verifier_runtime_seconds",
        "unaccounted_runtime_seconds",
    ))
    if total > 10.0 and evidence_runtime == 0.0 and explained <= 0.0:
        add_error(errors, "runtime_profile does not explain a long run with zero evidence-improvement runtime")
    speed_debug = bool(runtime_profile.get("speed_debug_profile"))
    speed_unaccounted_violation = total > 0 and (unaccounted_fraction > 0.05 or unaccounted > 10.0)
    if speed_debug and speed_unaccounted_violation:
        add_error(errors, "speed-debug runtime profile leaves more than 5% or 10 seconds unaccounted")
    if as_float(run_summary.get("total_runtime_seconds")) != total:
        add_error(errors, "runtime_profile total_runtime_seconds contradicts report summary")
    reported_wall = as_float(run_summary.get("wall_clock_runtime_seconds"), total)
    if wall_clock > 0 and abs(wall_clock - reported_wall) > max(0.05 * wall_clock, 0.05):
        add_error(errors, "runtime_profile wall_clock_runtime_seconds contradicts report wall-clock runtime by more than 5%")
    if pipeline_runtime > wall_clock * 1.05:
        add_error(errors, "pipeline_runtime_seconds exceeds wall_clock_runtime_seconds by more than 5%")
    if int(run_summary.get("llm_timeout_count") or 0) > 0 and as_float(runtime_profile.get("llm_timeout_runtime_seconds")) == 0.0:
        add_error(errors, "runtime_profile reports LLM timeouts but llm_timeout_runtime_seconds is 0")
    failed_only_llm = (
        live_llm_calls > 0
        and "llm_live_calls_succeeded" in run_summary
        and int(run_summary.get("llm_live_calls_succeeded") or 0) == 0
        and int(run_summary.get("llm_live_calls_failed") or 0) >= live_llm_calls
        and as_float(runtime_profile.get("llm_success_runtime_seconds")) == 0.0
        and int(run_summary.get("llm_judgments_total_used") or 0) == 0
    )
    if live_llm_calls > 0 and evidence_runtime == 0.0:
        add_error(errors, "runtime_profile live LLM calls are not included in evidence_improvement_runtime_seconds")
    manual_review_screens = int(run_summary.get("llm_manual_review_screen_count") or 0)
    if (
        live_llm_calls > 0
        and finalist_records == 0
        and judge_finalists_only
        and not failed_only_llm
        and manual_review_screens == 0
    ):
        add_error(errors, "runtime_profile has live LLM calls with zero finalist or manual-review records under judge_finalists_only")
    evidence_links_after_filter = int((runtime_profile.get("counters") or {}).get("evidence_links_after_filter") or runtime_profile.get("evidence_links_after_filter") or 0)
    claim_links_after_filter = int((runtime_profile.get("counters") or {}).get("claim_links_after_filter") or runtime_profile.get("claim_links_after_filter") or 0)
    if (
        live_llm_calls > 0
        and evidence_links_after_filter == 0
        and claim_links_after_filter == 0
        and runtime_profile.get("allow_non_finalist_llm_debug_judging") is not True
        and not failed_only_llm
        and manual_review_screens == 0
    ):
        add_error(errors, "live LLM judging occurred with zero filtered evidence/claim links without debug opt-in")
    if as_float(runtime_profile.get("live_llm_calls_runtime_seconds")) > 0.0 and evidence_runtime == 0.0:
        add_error(errors, "runtime_profile has live_llm_calls_runtime_seconds but zero evidence-improvement runtime")
    for field in (
        "llm_success_runtime_seconds",
        "llm_failed_runtime_seconds",
        "llm_timeout_runtime_seconds",
        "average_llm_call_seconds",
        "timeout_stop_triggered",
    ):
        if field not in runtime_profile:
            add_error(errors, f"runtime_profile missing {field}")
    if total > 60.0:
        per_claim = runtime_profile.get("per_claim_runtime") or {}
        if per_claim and all(as_float(row.get("runtime_seconds")) == 0.0 for row in per_claim.values()):
            add_error(errors, "runtime_profile total runtime >60s but all per-claim runtimes are 0")
        if any(
            "evenly_allocated" in str(row.get("runtime_allocation_basis") or "")
            or "coarse" in str(row.get("runtime_allocation_basis") or "")
            for row in per_claim.values()
        ):
            add_error(errors, "runtime_profile uses fake coarse/evenly allocated per-claim runtime for a long run")
        if (
            not per_claim
            and int(run_summary.get("claims_targeted") or 0) > 0
            and runtime_profile.get("per_claim_runtime_omitted_reason") != "omitted_no_real_per_claim_timer"
        ):
            add_error(errors, "runtime_profile omits per-claim runtime without an explicit no-real-timer reason")
    counters = runtime_profile.get("counters") or {}
    if counters:
        after_directness = int(counters.get("records_after_directness_prefilter") or 0)
        pdfs_downloaded = int(counters.get("pdfs_downloaded") or 0)
        fulltexts_downloaded = int(counters.get("fulltexts_downloaded") or 0)
        if after_directness == 0 and (pdfs_downloaded > 0 or fulltexts_downloaded > 0):
            add_error(errors, "runtime_profile records PDF/fulltext downloads with zero directness candidates")
        for field in (
            "live_llm_calls",
            "finalist_records",
            "evidence_links_after_filter",
            "claim_links_after_filter",
            "logical_queries_generated",
            "logical_queries_executed",
            "backend_requests_executed",
            "unique_query_variants",
            "duplicate_query_variants",
            "unique_executed_variants",
            "duplicate_or_skipped_variants",
            "backend_queries_executed",
            "fresh_records_loaded",
        ):
            if field in runtime_profile and field in counters and int(runtime_profile.get(field) or 0) != int(counters.get(field) or 0):
                add_error(errors, f"runtime_profile top-level {field} contradicts nested counters.{field}")
        logical = int(counters.get("logical_queries_generated") or 0)
        logical_executed = int(counters.get("logical_queries_executed") or 0)
        backend = int(counters.get("backend_requests_executed") or counters.get("backend_queries_executed") or 0)
        unique_variants = int(counters.get("unique_query_variants") or 0)
        duplicate_variants = int(counters.get("duplicate_query_variants") or 0)
        if unique_variants + duplicate_variants != logical:
            add_error(errors, "runtime query variants do not reconcile to logical_queries_generated")
        unique_executed = int(counters.get("unique_executed_variants") or 0)
        duplicate_or_skipped = int(counters.get("duplicate_or_skipped_variants") or 0)
        if unique_executed + duplicate_or_skipped != logical:
            add_error(errors, "runtime canonical query variants do not reconcile to logical_queries_generated")
        if logical_executed > logical:
            add_error(errors, "runtime logical_queries_executed exceeds logical_queries_generated")
        if int(counters.get("backend_queries_executed") or 0) != backend:
            add_error(errors, "runtime backend request aliases contradict")
        pubmed = int(counters.get("pubmed_queries_executed") or 0)
        epmc = int(counters.get("europe_pmc_queries_executed") or 0)
        _ = (backend, pubmed, epmc)
        _ = logical
        warning = runtime_profile.get("poor_recall_warning") or {}
        expected_warning = bool(
            backend >= 20
            and int(counters.get("unique_records_after_dedup") or 0) <= 5
            and int(counters.get("records_after_identity_filter") or 0) == 0
        )
        if warning.get("triggered") is not expected_warning:
            add_error(errors, "runtime poor-recall warning does not match required threshold")
        if expected_warning and not warning.get("inspect"):
            add_error(errors, "runtime poor-recall warning omits inspection checklist")
    profile_steps = runtime_profile.get("profile_steps") or []
    if run_summary.get("include_optional_separator_evidence") is True:
        expected_step = "fetch ranking-critical and opted-in optional separator evidence"
        if expected_step not in profile_steps:
            add_error(errors, "runtime_profile profile_steps omits opted-in optional separator evidence")
        if "fetch missing ranking-critical evidence only" in profile_steps:
            add_error(errors, "runtime_profile profile_steps incorrectly says ranking-critical evidence only")
    if run_summary.get("full_clean_rebuild_requested") is True:
        if not run_summary.get("full_clean_scope"):
            add_error(errors, "report summary missing full_clean_scope")
        if not runtime_profile.get("full_clean_scope"):
            add_error(errors, "runtime_profile missing full_clean_scope")
        if not runtime_profile.get("full_clean_effective_scope"):
            add_error(errors, "runtime_profile missing full_clean_effective_scope")
        if runtime_profile.get("full_clean_rebuild_requested") is not True:
            add_error(errors, "runtime_profile omits full_clean_rebuild_requested=true")
        if run_summary.get("run_evidence_mode") == "reused" and not run_summary.get("full_clean_rebuild_downgrade_reason"):
            add_error(errors, "--full-clean-rebuild requested but report hides it as reused mode")
        if run_summary.get("fresh_fetch_requested") is not True and not run_summary.get("full_clean_rebuild_downgrade_reason"):
            add_error(errors, "--full-clean-rebuild requested but fresh_fetch_requested is false without downgrade reason")
        if run_summary.get("fresh_fetch_skipped_reason") == "fresh_fetch_not_requested":
            add_error(errors, "--full-clean-rebuild requested but report says fresh_fetch_not_requested")
        if run_summary.get("full_clean_rebuild_effective") is True and runtime_profile.get("full_clean_rebuild_effective") is not True:
            add_error(errors, "runtime_profile says full-clean was not effective while report says it was effective")
        stage_timings = runtime_profile.get("full_clean_stage_timings") or {}
        for field in ("cache_cleanup_rebuild", "literature_cache_refresh", "query_refresh", "raw_record_reload", "evidence_revalidation", "llm_judge_cache_refresh", "live_llm_rejudge", "rag_rebuild_retrieval", "verifier", "report_rendering"):
            if field not in stage_timings:
                add_error(errors, f"runtime_profile full_clean_stage_timings missing {field}")
    if run_summary.get("llm_rejudge_ranking_finalists_requested") is True and int(run_summary.get("llm_live_calls_attempted") or 0) == 0:
        allowed = {
            "no_finalist_evidence",
            "all_finalists_rejected_by_deterministic_filter",
            "full_clean_rebuild_downgraded",
            "llm_disabled_by_profile",
            "qwen_unavailable",
            "budget_zero",
            "manual_review_required_without_llm",
        }
        if run_summary.get("llm_rejudge_skip_reason") not in allowed:
            add_error(errors, "--llm-rejudge-ranking-finalists requested but no live calls occurred without an allowed skip reason")
    timeout_budget = int(runtime_profile.get("llm_timeout_budget") or 0)
    timeout_count = int(run_summary.get("llm_timeout_count") or 0)
    if timeout_budget > 0 and timeout_count > timeout_budget and not failed_only_llm:
        add_error(errors, "LLM timeout count exceeded the configured timeout hard stop")
    if timeout_budget > 0 and timeout_count >= timeout_budget and runtime_profile.get("timeout_stop_triggered") is not True and not failed_only_llm:
        add_error(errors, "LLM timeout hard stop was reached but timeout_stop_triggered is false")


def verify_runtime_route_ledger(report_json_path: Path, errors):
    path = Path(report_json_path).parent / "runtime_route_ledger.json"
    if not path.exists():
        # Archived runs and standalone fixtures predate the canonical ledger.
        return
    ledger = read_json(path)
    if ledger.get("canonical_owner") != "evidence_pipeline_runtime_route_ledger":
        add_error(errors, "runtime_route_ledger has a noncanonical timing owner")
    reconciliation = ledger.get("reconciliation") or {}
    wall = as_float(ledger.get("wall_clock_runtime_seconds"))
    reconciled = as_float(reconciliation.get("reconciled_seconds"))
    tolerance = as_float(reconciliation.get("tolerance_seconds"), max(0.05, wall * 0.01))
    if reconciliation.get("within_tolerance") is not True:
        add_error(errors, "runtime_route_ledger does not reconcile within its documented tolerance")
    if abs(wall - reconciled) > tolerance:
        add_error(errors, "runtime_route_ledger reconciled runtime contradicts wall clock")
    routes = ledger.get("routes") or {}
    for backend, row in (routes.get("literature_backends") or {}).items():
        if int(row.get("call_count") or 0) > 0 and as_float(row.get("elapsed_seconds")) <= 0.0:
            add_error(errors, f"runtime_route_ledger reports executed {backend} calls with zero runtime")
    for tool, row in (routes.get("direct_genome_screens") or {}).items():
        if int(row.get("fresh_subprocess_executions") or 0) > 0 and as_float(row.get("elapsed_seconds")) <= 0.0:
            add_error(errors, f"runtime_route_ledger reports executed {tool} subprocesses with zero runtime")
    for stage, row in (routes.get("llm_by_stage") or {}).items():
        if int(row.get("call_count") or 0) > 0 and as_float(row.get("elapsed_seconds")) <= 0.0:
            add_error(errors, f"runtime_route_ledger reports executed {stage} LLM calls with zero runtime")
    if (ledger.get("cache") or {}).get("final_reports_recomputed") is not True:
        add_error(errors, "runtime_route_ledger cache policy permits final-report reuse")


def verify_literature_target_trace(trace, report, errors):
    if not isinstance(trace.get("claims"), list):
        add_error(errors, "literature_target_trace.json missing claims")
        return
    run_summary = report.get("evidence_improvement_run_summary") or {}
    any_attempted = any(bool(row.get("literature_target_attempted")) for row in trace.get("claims") or [])
    if any_attempted:
        attempt_source = run_summary.get("literature_attempt_source") or run_summary.get("literature_90_attempt_source")
        effective_precision = run_summary.get("effective_precision_profile")
        if effective_precision in {None, "", "standard"}:
            add_error(errors, "literature target was attempted while effective_precision_profile is plain standard")
        if not attempt_source:
            add_error(errors, "literature target was attempted without literature_attempt_source")
        if (
            run_summary.get("attempt_literature_90_for_targetable_claims") is not True
            and not attempt_source
        ):
            add_error(errors, "literature target was attempted while attempt_literature_90_for_targetable_claims is false without an explicit attempt source")
    if not any_attempted:
        if trace.get("literature_target_attempted") is not False:
            add_error(errors, "literature_target_trace.json must report literature_target_attempted=false when no claims were attempted")
        targetable_claims = [
            row for row in trace.get("claims") or []
            if row.get("literature_targetable") is True
        ]
        expected_reason = (
            "targetable_literature_action_pending"
            if targetable_claims else
            "no_literature_targetable_ranking_critical_gap"
        )
        if trace.get("reason") != expected_reason and trace.get("literature_target_skip_reason") != expected_reason:
            add_error(errors, "literature_target_trace.json missing no_literature_targetable_ranking_critical_gap reason")
        if run_summary.get("literature_target_skip_reason") != expected_reason:
            add_error(errors, "run summary missing no_literature_targetable_ranking_critical_gap literature target skip reason")
        if trace.get("optional_host_therapy_literature_target_requires") != "--include-optional-separator-evidence":
            add_error(errors, "literature_target_trace.json missing optional host/therapy literature opt-in flag")
    by_claim = {row.get("claim_id"): row for row in trace.get("claims") or []}
    for row in ledger(report):
        claim_id = row.get("claim_id")
        target_row = by_claim.get(claim_id)
        if not target_row:
            add_error(errors, f"{claim_id}: missing literature_target_trace entry")
            continue
        attempted = bool(target_row.get("literature_target_attempted"))
        achieved = bool(target_row.get("literature_target_achieved"))
        confidence = as_float(target_row.get("achieved_literature_confidence"))
        reasons = target_row.get("why_90_not_reached") or []
        if achieved and confidence < CUSTOMER_GRADE_THRESHOLD:
            add_error(errors, f"{claim_id}: literature_target_achieved below {CUSTOMER_GRADE_THRESHOLD}")
        if attempted and not achieved and not reasons:
            add_error(errors, f"{claim_id}: 90% literature target was attempted but why_90_not_reached is empty")
        if attempted:
            for field in ("records_found", "after_identity_filter", "after_domain_filter", "after_directness_filter", "finalist_records"):
                if field not in target_row:
                    add_error(errors, f"{claim_id}: literature_target_trace attempted claim missing {field}")
        if row.get("improvement_status") == "skipped_requires_structured_provenance" and attempted:
            add_error(errors, f"{claim_id}: structured-provenance claim attempted literature 90% search")
        if confidence >= CUSTOMER_GRADE_THRESHOLD:
            proof_rows = row.get("proof_rows") or []
            direct_sources = [
                proof for proof in proof_rows
                if proof_direct_support(proof) and proof.get("proof_strength") in {"strong", "moderate"}
            ]
            if not direct_sources:
                add_error(errors, f"{claim_id}: >=0.90 literature confidence lacks direct traceable proof source")


def verify_fresh_record_fate(report, errors):
    run_summary = report.get("evidence_improvement_run_summary") or {}
    fresh_records = int(run_summary.get("fresh_record_count") or 0)
    if fresh_records <= 0:
        return
    required = (
        "fresh_raw_records_found",
        "fresh_records_after_dedup",
        "fresh_records_after_filter",
        "reused_records_loaded",
        "total_records_evaluated",
        "total_context_or_rejected_records",
        "total_direct_records",
        "fresh_records_rejected_metadata",
        "fresh_records_context_only",
        "fresh_records_wrong_domain",
        "fresh_records_direct_candidates",
        "fresh_records_finalists",
        "reused_records_revalidated",
        "fresh_records_wrong_identity",
        "fresh_records_tool_component",
        "fresh_records_family_background",
        "fresh_records_duplicate",
        "fresh_records_low_expected_gain",
        "fresh_records_selected_for_pdf",
        "fresh_record_fate_counts",
        "records_after_metadata_identity_filter",
        "records_after_domain_filter",
        "records_after_directness_prefilter",
        "records_selected_for_pdf",
        "pdfs_downloaded",
        "fulltexts_downloaded",
        "pdfs_skipped_no_directness",
        "pdfs_skipped_wrong_domain",
        "pdfs_skipped_identity_not_exact",
    )
    missing = [field for field in required if field not in run_summary]
    if missing:
        add_error(errors, "fresh records exist but fresh record fate fields are missing: " + ", ".join(missing))
        return
    raw = int(run_summary.get("fresh_raw_records_found") or 0)
    dedup = int(run_summary.get("fresh_records_after_dedup") or 0)
    filtered = int(run_summary.get("fresh_records_after_filter") or 0)
    reused = int(run_summary.get("reused_records_loaded") or 0)
    total = int(run_summary.get("total_records_evaluated") or 0)
    rejected = int(run_summary.get("total_context_or_rejected_records") or 0)
    direct = int(run_summary.get("total_direct_records") or 0)
    if not (raw >= dedup >= filtered >= 0):
        add_error(errors, "fresh record fate funnel is inconsistent")
    if raw > 0 and dedup == 0:
        add_error(errors, "fresh raw records were reported but none have a current-run deduplicated fate")
    if total != dedup + reused:
        add_error(errors, "total_records_evaluated does not equal fresh_records_after_dedup + reused_records_loaded")
    current_returned = int(run_summary.get("current_records_returned") or raw)
    current_unique = int(run_summary.get("unique_current_records") or dedup)
    if current_unique > current_returned:
        add_error(errors, "unique_current_records exceeds current_records_returned")
    # Older report summaries predate the explicit current-run fields and use
    # the fresh-record funnel above. Once a report declares any current-run
    # field, require the materialized invariant rather than accepting a
    # silently inferred value.
    has_explicit_current_scope = any(
        field in run_summary
        for field in (
            "current_records_returned",
            "unique_current_records",
            "current_unique_records_leq_returned",
        )
    )
    if has_explicit_current_scope and run_summary.get("current_unique_records_leq_returned") is not True:
        add_error(errors, "current unique-record invariant is not explicitly recorded")
    if run_summary.get("deterministic_revalidation_retained") is True:
        if run_summary.get("reused_records_loaded_scope") != "deterministic_revalidation":
            add_error(errors, "retained deterministic evidence lacks an explicit reused-record scope")
        if (
            run_summary.get("full_clean_rebuild_effective") is True
            and run_summary.get("full_clean_scope") != "fresh_execution_with_deterministic_revalidation_retained"
        ):
            add_error(errors, "full-clean deterministic revalidation retention lacks its explicit safe-reuse scope")
    if rejected + direct != total:
        add_error(errors, "fresh/reused record fate does not account for all evaluated records")
    rejected_metadata = int(run_summary.get("fresh_records_rejected_metadata") or 0)
    context_only = int(run_summary.get("fresh_records_context_only") or 0)
    wrong_domain = int(run_summary.get("fresh_records_wrong_domain") or 0)
    direct_candidates = int(run_summary.get("fresh_records_direct_candidates") or 0)
    fresh_finalists = int(run_summary.get("fresh_records_finalists") or 0)
    if rejected_metadata + context_only + wrong_domain + direct_candidates != dedup:
        add_error(errors, "fresh record fate counters do not sum to fresh_records_after_dedup")
    if rejected_metadata != sum(
        int(run_summary.get(field) or 0)
        for field in (
            "fresh_records_wrong_identity",
            "fresh_records_tool_component",
            "fresh_records_family_background",
            "fresh_records_low_expected_gain",
        )
    ):
        add_error(errors, "fresh_records_rejected_metadata does not reconcile its detailed rejection buckets")
    if fresh_finalists > direct_candidates:
        add_error(errors, "fresh_records_finalists exceeds fresh_records_direct_candidates")
    fate_counts = run_summary.get("fresh_record_fate_counts") or {}
    canonical_fate_fields = AUTOMATED_RECORD_FATES
    legacy_fate_fields = {
        "direct_candidate", "context_only", "wrong_domain", "wrong_identity",
        "tool_component", "family_background", "duplicate", "low_expected_gain", "finalist",
    }
    if "selected_for_pdf" in fate_counts:
        add_error(errors, "selected_for_pdf is a process counter and cannot appear as a terminal fresh-record fate")
    if set(fate_counts) == canonical_fate_fields:
        fate_total = sum(int(fate_counts.get(field) or 0) for field in canonical_fate_fields)
        if fate_total != dedup:
            add_error(
                errors,
                "automated terminal fates do not reconcile to current-run canonical records",
            )
    elif set(fate_counts) != legacy_fate_fields:
        add_error(errors, "fresh_record_fate_counts does not expose a complete terminal fate taxonomy")
    else:
        fate_fields = legacy_fate_fields
        fate_total = sum(int(fate_counts.get(field) or 0) for field in fate_fields)
        if fate_total != raw:
            add_error(errors, "fresh_record_fate_counts do not reconcile to fresh_raw_records_found")
        if fate_total - int(fate_counts.get("duplicate") or 0) != dedup:
            add_error(errors, "fresh_record_fate_counts duplicate bucket does not reconcile raw records to deduplicated records")
        if (
            int(fate_counts.get("direct_candidate") or 0)
            + int(fate_counts.get("finalist") or 0)
            != direct_candidates
        ):
            add_error(errors, "fresh direct-candidate stages do not reconcile with terminal fate buckets")
    after_identity = int(run_summary.get("records_after_metadata_identity_filter") or 0)
    after_domain = int(run_summary.get("records_after_domain_filter") or 0)
    after_directness = int(run_summary.get("records_after_directness_prefilter") or 0)
    selected_for_pdf = int(run_summary.get("records_selected_for_pdf") or 0)
    pdfs_downloaded = int(run_summary.get("pdfs_downloaded") or 0)
    fulltexts_downloaded = int(run_summary.get("fulltexts_downloaded") or 0)
    if not (dedup >= after_identity >= after_domain >= after_directness >= selected_for_pdf >= 0):
        add_error(errors, "pre-PDF record funnel is inconsistent")
    if pdfs_downloaded > selected_for_pdf or fulltexts_downloaded > selected_for_pdf:
        add_error(errors, "downloaded PDF/fulltext count exceeds records selected for expensive full-text work")
    if after_directness == 0 and (pdfs_downloaded > 0 or fulltexts_downloaded > 0):
        add_error(errors, "PDF/fulltext downloads occurred with zero records after directness prefilter")


def claim_measurement_contracts_by_id(contract):
    return {
        item.get("claim_id"): item
        for item in contract.get("claims") or []
        if item.get("claim_id")
    }


def verify_claim_measurement_contracts(contract, report, errors):
    contracts = claim_measurement_contracts_by_id(contract)
    required_fields = {
        "claim_id",
        "claim_text",
        "claim_type",
        "required_validation_route",
        "required_evidence_fields",
        "confidence_target",
        "what_counts_as_support",
        "what_counts_as_weakening",
        "what_counts_as_contradiction",
        "what_does_not_count",
        "next_action_if_low_confidence",
    }
    for row in ledger(report):
        claim_id = row.get("claim_id")
        if not claim_id:
            continue
        item = contracts.get(claim_id)
        if not item:
            add_error(errors, f"{claim_id}: missing claim_measurement_contract entry")
            continue
        for field in required_fields:
            if item.get(field) in (None, "", []):
                add_error(errors, f"{claim_id}: claim_measurement_contract missing {field}")
        claim_type = str(item.get("claim_type") or "")
        route = item.get("required_validation_route")
        if route == "external_literature_database" and claim_type != "score_reliability":
            add_error(errors, f"{claim_id}: external_literature_database route is reserved for the aggregate score-reliability claim")
        if route == "literature_direct" and (
            claim_type in {
                "score_reliability",
                "amr_virulence",
                "amr_virulence_absence",
                "temperate_lifestyle_risk",
                "temperate_lifestyle_risk_absence",
                "lifestyle_safety",
                "genome_quality",
                "annotation_completeness",
                "hard_safety",
            }
            or any(token in norm(claim_id) for token in ("score reliability", "amr", "virulence", "temperate", "lysogen", "integrase"))
        ):
            add_error(errors, f"{claim_id}: structured marker/score claim cannot require literature_direct measurement")


def verify_confidence_delta_trace(delta_trace, report, errors):
    traces = {
        item.get("claim_id"): item
        for item in delta_trace.get("claims") or []
        if item.get("claim_id")
    }
    for row in ledger(report):
        claim_id = row.get("claim_id")
        if not claim_id:
            continue
        gain = as_float(row.get("confidence_gain"))
        trace = traces.get(claim_id)
        if trace is None:
            add_error(errors, f"{claim_id}: missing confidence_delta_trace entry")
            continue
        delta = as_float(trace.get("confidence_delta"))
        if gain > 0 and delta <= 0:
            add_error(errors, f"{claim_id}: positive confidence_gain lacks positive confidence_delta_trace")
        if gain > 0 and not trace.get("evidence_id"):
            add_error(errors, f"{claim_id}: positive confidence gain lacks attributable evidence_id")
        failed_checks = trace.get("failed_checks") or []
        if gain > 0 and failed_checks:
            add_error(errors, f"{claim_id}: confidence delta has failed checks: {', '.join(str(item) for item in failed_checks)}")
        for item in trace.get("evidence_items_responsible_for_confidence_gain") or []:
            text = norm(" ".join(str(item.get(field) or "") for field in ("claim_relevance", "verdict", "evidence_role", "rejection_reason", "source_quality_tier")))
            if gain > 0 and any(token in text for token in ("context", "reject", "wrong-domain", "tool_component", "not_relevant", "family_background")):
                add_error(errors, f"{claim_id}: context/rejected evidence raises confidence")


def verify_agent_self_assessment_trace(trace, report, errors):
    traces = {
        item.get("claim_id"): item
        for item in trace.get("claims") or []
        if item.get("claim_id")
    }
    run_summary = summary(report)
    zero_finalist_live_llm = (
        run_summary.get("judge_finalists_only_requested") is True
        and int(run_summary.get("llm_live_calls_attempted") or 0) > 0
        and int(run_summary.get("unique_finalist_evidence_count") or run_summary.get("finalist_evidence_count") or 0) == 0
    )
    for row in ledger(report):
        claim_id = row.get("claim_id")
        if not claim_id:
            continue
        item = traces.get(claim_id)
        if item is None:
            add_error(errors, f"{claim_id}: missing agent_self_assessment_trace entry")
            continue
        confidence = item.get("confidence_in_my_own_process")
        if confidence not in {"low", "medium", "high"}:
            add_error(errors, f"{claim_id}: invalid confidence_in_my_own_process")
        if item.get("what_checks_failed") and confidence == "high":
            add_error(errors, f"{claim_id}: high process confidence despite failed self-checks")
        if zero_finalist_live_llm and confidence == "high":
            add_error(errors, f"{claim_id}: high process confidence despite zero-finalist live LLM contradiction")


def verify_manual_review_decision_trace(trace, report, errors):
    if not isinstance(trace.get("candidates"), list):
        add_error(errors, "manual_review_decision_trace.json missing candidates")
        return
    user_summary = report.get("user_test_summary") or {}
    summary_candidates = {
        row.get("candidate")
        for row in user_summary.get("manual_review_summary") or []
        if row.get("candidate")
    }
    trace_by_candidate = {row.get("candidate"): row for row in trace.get("candidates") or []}
    for candidate in summary_candidates:
        row = trace_by_candidate.get(candidate)
        if not row:
            add_error(errors, f"{candidate}: manual review summary lacks decision trace")
            continue
    for candidate, row in trace_by_candidate.items():
        had_review_trigger = bool(
            row.get("canonical_manual_review_records")
            or row.get("reported_triggers")
            or row.get("proof_row_triggers")
            or row.get("removed_or_downgraded_triggers")
        )
        if (
            had_review_trigger
            and row.get("manual_review_required") is not True
            and not row.get("downgrade_reasons")
        ):
            add_error(errors, f"{candidate}: manual-review trigger downgraded without explicit reason")
        if row.get("manual_review_required") is not True and row.get("downgrade_reasons") and not row.get("removed_or_downgraded_triggers"):
            add_error(errors, f"{candidate}: manual-review trigger disappeared without source-level decision trace")
        downgrade_reasons = set(row.get("downgrade_reasons") or [])
        if row.get("manual_review_required") is not True and downgrade_reasons == {"full_text_required"}:
            add_error(errors, f"{candidate}: manual-review trigger removed only because full_text_required")
        for removed in row.get("removed_or_downgraded_triggers") or []:
            required_fields = [
                "previous_status",
                "current_status",
                "primary_downgrade_reason",
                "secondary_notes",
                "reason_removed_or_downgraded",
                "rejected_wrong_domain",
                "identity_not_exact",
                "context_only",
                "full_text_required",
                "no_longer_loaded",
            ]
            for field in required_fields:
                if field not in removed:
                    add_error(errors, f"{candidate}: manual-review decision trace row missing {field}")
            primary_reason = removed.get("primary_downgrade_reason")
            if primary_reason == "full_text_required":
                add_error(errors, f"{candidate}: full_text_required cannot be the primary manual-review downgrade reason")
            if (
                removed.get("current_status") != "manual_review_required"
                and primary_reason not in {"rejected_wrong_domain", "identity_not_exact", "context_only", "no_longer_loaded"}
            ):
                add_error(errors, f"{candidate}: manual-review downgrade lacks a substantive primary_downgrade_reason")
            if removed.get("full_text_required") is True and "full_text_required" not in (removed.get("secondary_notes") or []):
                add_error(errors, f"{candidate}: full_text_required must be recorded as a secondary note")
            if (
                removed.get("current_status") != "manual_review_required"
                and removed.get("full_text_required") is True
                and not (
                    removed.get("rejected_wrong_domain") is True
                    or removed.get("identity_not_exact") is True
                    or removed.get("no_longer_loaded") is True
                )
            ):
                add_error(errors, f"{candidate}: full_text_required alone cannot remove manual-review requirement")


def verify_duplicates(report, raw_records, evidence_links, errors):
    duplicate_keys = []
    seen = set()
    for record in raw_records:
        key = record_dedupe_key(record)
        if key in seen:
            duplicate_keys.append(key)
        seen.add(key)
    if duplicate_keys:
        add_error(errors, f"duplicate raw records found after DOI/PMID/accession/title/source-hash dedupe: {len(duplicate_keys)}")
    canonical_links = any(
        row.get("evidence_link_id") and row.get("evidence_link_verdict")
        for row in evidence_links
    )
    attached_count = len({
        str(row.get("evidence_id") or row.get("record_id"))
        for row in evidence_links
        if (
            (row.get("evidence_id") or row.get("record_id"))
            and (
                verifier_consumed_resolving_link(row)
                if canonical_links
                else (
                    row.get("claim_relevance") in DIRECT_RELEVANCE
                    and row.get("verdict") != "not_relevant"
                )
            )
        )
    })
    if (
        not canonical_links
        and attached_count > len({record_dedupe_key(row) for row in raw_records})
    ):
        add_error(errors, "evidence links attach more records than unique raw records after dedupe")


def markdown_heading_sections(markdown_text, level="###"):
    heading_level = len(level)
    pattern = re.compile(rf"^{re.escape(level)}\s+(?P<title>.+?)\s*$", re.M)
    matches = list(pattern.finditer(markdown_text))
    boundary_pattern = re.compile(rf"^#{{1,{heading_level}}}\s+", re.M)
    for match in matches:
        start = match.end()
        next_boundary = boundary_pattern.search(markdown_text, start)
        end = next_boundary.start() if next_boundary else len(markdown_text)
        yield match.group("title").strip(), markdown_text[start:end]


def verify_markdown_section_routing(markdown_text, errors, scoped=False):
    lower = norm(markdown_text)
    if "claim-attached direct evidence" in lower:
        add_error(errors, "Markdown uses misleading claim-attached direct evidence count wording")
    if "### high-priority unresolved ranking blockers" in lower:
        add_error(errors, "Markdown uses deprecated high-priority unresolved ranking blockers heading")
    if (
        not scoped
        and "## appendix: rejected or context-only evidence" not in lower
    ):
        add_error(errors, "Markdown missing Appendix: Rejected or Context-Only Evidence")
    for title, body in markdown_heading_sections(markdown_text, "##"):
        if norm(title) == "appendix: rejected or context-only evidence" and "missing evidence request" in norm(body):
            add_error(errors, "Markdown rejected/context appendix renders missing evidence request as a source row")
    for title, body in markdown_heading_sections(markdown_text, "###"):
        title_lower = norm(title)
        body_lower = norm(body)
        if "host evidence" in title_lower or "therapeutic readiness" in title_lower:
            for term in HOST_THERAPY_FORBIDDEN_TERMS:
                if term in body_lower:
                    add_error(errors, f"Markdown section {title!r} contains wrong-domain term {term!r}")
                    break
        if "exact order" in title_lower:
            for term in ("integrase", "lysogeny", "recombinase", "transposase", "genomic safety", "genome quality"):
                if term in body_lower:
                    add_error(errors, f"Markdown exact-order section {title!r} contains unrelated per-phage safety evidence")
                    break


def verify_markdown(report, markdown_text, errors):
    verify_markdown_section_routing(
        markdown_text,
        errors,
        scoped=genomic_safety_only_report(report),
    )
    metric_source = build_metric_source(report)
    proof_rows = report_proof_rows(report)
    proof_by_claim_text = {}
    for proof in proof_rows:
        keys = {
            norm(proof.get("claim_id")),
            norm(proof.get("claim")),
        }
        for key in keys:
            if key:
                proof_by_claim_text.setdefault(key, []).append(proof)
    for table in markdown_tables(markdown_text):
        headers = table["headers"]
        if headers[:2] == ["Metric", "Value"]:
            for row in table["rows"]:
                metric = row.get("Metric")
                if metric not in metric_source:
                    add_error(errors, f"Markdown metric {metric!r} is not present in JSON source of truth")
                    continue
                expected = md_value(metric_source[metric])
                actual = row.get("Value")
                if actual != expected:
                    add_error(errors, f"Markdown metric {metric!r} value {actual!r} does not match JSON {expected!r}")
        if "Status" in headers and "Claim" in headers:
            by_claim = {str(row.get("claim_id")): row for row in ledger(report)}
            for md_row in table["rows"]:
                claim = md_row.get("Claim")
                match = by_claim.get(claim)
                if not match:
                    continue
                if md_row.get("Status") != str(match.get("improvement_status")):
                    add_error(errors, f"Markdown status for {claim!r} does not match JSON")
        if "Verdict" in headers and "Claim" in headers:
            for md_row in table["rows"]:
                md_verdict = norm_token(md_row.get("Verdict"))
                if md_verdict != "supported":
                    continue
                claim_key = norm(md_row.get("Claim"))
                json_rows = proof_by_claim_text.get(claim_key, [])
                if not json_rows:
                    continue
                json_verdicts = {norm_token(row.get("verdict")) for row in json_rows}
                if "supported" not in json_verdicts:
                    add_error(
                        errors,
                        f"Markdown says supported for {md_row.get('Claim')!r} while JSON verdict is {', '.join(sorted(json_verdicts)) or 'missing'}",
                    )
    if "Additional proof rows omitted from Markdown" in markdown_text and not (
        report.get("literature_database_proof_rows") or any(row.get("proof_rows") for row in ledger(report))
    ):
        add_error(errors, "Markdown says proof rows omitted; see JSON, but JSON lacks proof rows")
    if any(row.get("improvement_status") in ATTEMPTED_EXHAUSTED_STATUSES for row in ledger(report)) and "bounded evidence improvement was not attempted" in norm(markdown_text):
        add_error(errors, "attempted exhausted status appears together with Markdown saying bounded evidence improvement was not attempted")


def iter_strings(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from iter_strings(value)
    elif isinstance(obj, str):
        yield obj


def verify_llm_provenance(report, evidence_links, errors):
    llm_calls = int(summary(report).get("llm_calls") or 0)
    if llm_calls != 0:
        return
    for link in evidence_links:
        if norm(link.get("verdict_source")) == "llm_judge" and not link.get("deterministic_rule_provenance"):
            add_error(errors, f"{link.get('claim_id')}: LLM-style judgment label used while llm_calls=0 and deterministic provenance is missing")
    for text in iter_strings(report):
        if re.search(r"\bllm_(supported|contradicted|weakened|validated|judg(e)?d)\b", text, flags=re.I):
            add_error(errors, "LLM-style judgment label appears in JSON while llm_calls=0")
            break


def verify_soft_ties(relations, errors):
    for relation in relations:
        confidence = as_float(relation.get("confidence_in_soft_tie"))
        query_ids = relation.get("logical_query_ids") or relation.get("query_slot_ids") or relation.get("query_trace_ids") or []
        search_attempted = relation.get("pairwise_search_attempted") is True
        if search_attempted and not query_ids:
            add_error(errors, f"{relation.get('relation')}: pairwise search attempted=true without actual query IDs")
        if not search_attempted and (query_ids or relation.get("separator_query_set")):
            add_error(errors, f"{relation.get('relation')}: pairwise query trace exists while search_attempted=false")
        if not query_ids and relation.get("pairwise_audit_attempted") is True:
            add_error(errors, f"{relation.get('relation')}: zero-query pairwise route cannot be audit_attempted")
        if not query_ids and relation.get("pairwise_route_state") not in {"deferred", "not_attempted"}:
            add_error(errors, f"{relation.get('relation')}: zero-query pairwise route lacks deferred/not_attempted state")
        if confidence <= RESEARCH_GRADE_THRESHOLD:
            continue
        query_or_audit_documented = (
            bool(query_ids and relation.get("separator_query_set"))
            if search_attempted else
            relation.get("pairwise_audit_attempted") is True
        )
        documented = all([
            relation.get("separator_sources_checked"),
            query_or_audit_documented,
            relation.get("separator_claims_checked"),
            relation.get("negative_result_evidence"),
        ])
        if not documented:
            add_error(errors, f"{relation.get('relation')}: soft-tie confidence above {RESEARCH_GRADE_THRESHOLD:.2f} lacks documented bounded separator search/audit")


def verify_pairwise_matrix(report, errors):
    for row in report.get("pairwise_ranking_matrix", []) or []:
        pair = " vs ".join(row.get("pair", []))
        direct_found = bool(row.get("direct_separator_found"))
        external_status = row.get("external_separator_status")
        reasoning_mode = row.get("reasoning_mode")
        validated_relation = row.get("validated_relation")
        if row.get("pairwise_search_attempted") is not True and not direct_found:
            expected_status = "not_evaluated_in_dedicated_search"
            if external_status != expected_status:
                add_error(errors, f"{pair}: external_separator_status must be {expected_status} when pairwise search was not evaluated")
            plan = row.get("pair_specific_evidence_plan") or {}
            if plan.get("separator_search_status") != expected_status:
                add_error(errors, f"{pair}: separator_search_status must mirror the unevaluated pairwise state")
        if direct_found and external_status == "not_found":
            add_error(errors, f"{pair}: direct_separator_found true while external_separator_status is not_found")
        if direct_found and reasoning_mode == "absence_of_separator":
            add_error(errors, f"{pair}: reasoning_mode absence_of_separator while direct_separator_found is true")
        operational_tie = validated_relation == "unresolved_order_operational_soft_tie"
        if validated_relation == "soft_tie":
            add_error(errors, f"{pair}: legacy validated_relation=soft_tie implies equivalence; use unresolved_order_operational_soft_tie")
        if operational_tie and direct_found and external_status not in {"rejected", "invalid", "not_found"}:
            add_error(errors, f"{pair}: soft_tie reports an unrejected direct separator")
        if operational_tie and direct_found:
            add_error(errors, f"{pair}: soft_tie cannot have direct_separator_found true unless the separator is rejected")
        if operational_tie:
            no_order = as_float(row.get("confidence_no_order_is_justified"), -1.0)
            equality = as_float(row.get("confidence_candidates_are_biologically_equal"), -1.0)
            canonical_no_order = as_float(row.get("confidence_no_exact_order_is_justified"), -1.0)
            canonical_equality = as_float(row.get("confidence_candidates_are_biologically_equivalent"), -1.0)
            if no_order < 0 or equality < 0:
                add_error(errors, f"{pair}: unresolved-order relation lacks separate ordering/equality confidences")
            if canonical_no_order != no_order or canonical_equality != equality:
                add_error(errors, f"{pair}: canonical exact-order/equivalence confidences contradict compatibility aliases")
            if as_float(row.get("confidence_in_soft_tie")) != no_order:
                add_error(errors, f"{pair}: legacy soft-tie confidence must alias confidence_no_order_is_justified")
            if row.get("biological_equivalence_evidence_found") is not True and equality > 0.40:
                add_error(errors, f"{pair}: biological-equality confidence is too high without direct equivalence evidence")
            if equality >= no_order:
                add_error(errors, f"{pair}: unresolved order is incorrectly presented as biological equality")
            if round(no_order, 3) != 0.60 or round(canonical_no_order, 3) != 0.60:
                add_error(errors, f"{pair}: unresolved-order confidence must use canonical 0.60")
            if round(as_float(row.get("confidence_in_exact_order")), 3) != 0.25:
                add_error(errors, f"{pair}: unresolved exact-order confidence must use canonical 0.25")
            if round(as_float(row.get("confidence_in_external_separator")), 3) != 0.30:
                add_error(errors, f"{pair}: external-separator confidence must use canonical 0.30")
            if round(as_float(row.get("ranking_relation_confidence")), 3) != 0.60:
                add_error(errors, f"{pair}: ranking relation confidence must not use a stale technical alias")
            plan = row.get("pair_specific_evidence_plan") or {}
            if (
                row.get("pairwise_search_attempted") is not True
                and not direct_found
                and plan.get("separator_search_status") == "sufficient_for_research_grade"
            ):
                add_error(errors, f"{pair}: research-grade separator search status claimed without pairwise queries or a separator")
            if "incomplete_shared_score_tier_provenance" in (row.get("confidence_cap_reasons") or []) and no_order > 0.60:
                add_error(errors, f"{pair}: no-order confidence exceeds 0.60 with incomplete shared score/tier provenance")
            if not row.get("no_order_confidence_reason") or not row.get("biological_equality_confidence_reason"):
                add_error(errors, f"{pair}: repeated confidence defaults lack explicit reasons")
        if reasoning_mode == "absence_of_separator" and external_status not in {
            "not_found", "bounded_search_no_validated_separator",
            "not_evaluated_in_dedicated_search", None,
        }:
            add_error(errors, f"{pair}: absence_of_separator conflicts with external_separator_status {external_status}")


def trace_by_claim_id(confidence_trace):
    return {
        item.get("claim_id"): item
        for item in confidence_trace.get("confidence_values", []) or []
    }


def recomputed_trace_after(trace):
    inputs = trace.get("inputs_used") or {}
    before = as_float(trace.get("before_value"), as_float(inputs.get("before_value")))
    contributions = sum(as_float(item.get("confidence_delta")) for item in inputs.get("evidence_contributions") or [])
    cap = as_float((trace.get("caps_applied") or {}).get("max_confidence"), 1.0)
    return round(min(cap, before + contributions), 3)


def verify_pairwise_relation_audit(pairwise_audit, confidence_trace, errors):
    traces = trace_by_claim_id(confidence_trace)
    valid_statuses = {
        "validated_order",
        "weakly_supported_order",
        "soft_tie",
        "unresolved_order_operational_soft_tie",
        "reversed_or_contradicted",
        "unvalidated_order",
        "manual_review_required",
        "excluded_from_scope",
    }
    for relation in pairwise_audit.get("relations", []) or []:
        claim_id = relation.get("claim_id") or relation.get("reported_relation")
        status = relation.get("relation_status")
        if status not in valid_statuses:
            add_error(errors, f"{claim_id}: invalid pairwise relation status {status}")
        trace_ref = relation.get("confidence_trace_ref")
        trace = traces.get(trace_ref)
        if not trace:
            add_error(errors, f"{claim_id}: pairwise ranking confidence is not reconstructable; missing confidence_trace {trace_ref}")
        else:
            recomputed = recomputed_trace_after(trace)
            reported = round(as_float(relation.get("confidence")), 3)
            if recomputed != reported:
                add_error(errors, f"{claim_id}: pairwise confidence trace recomputes {recomputed}, relation confidence is {reported}")

        score_basis = relation.get("score_basis") or {}
        evidence_basis = relation.get("evidence_basis") or {}
        same_tier = score_basis.get("hard_safety_comparison") == "equal"
        same_score = score_basis.get("genomic_safety_comparison") == "equal"
        if same_tier and same_score and status not in {"soft_tie", "unresolved_order_operational_soft_tie", "manual_review_required"} and not evidence_basis.get("direct_separator_found"):
            add_error(errors, f"{claim_id}: same-tier/same-score candidates ordered without direct separator evidence")

        actual_basis_text = norm({
            "separator_basis": evidence_basis.get("separator_basis"),
            "bounded_search_result": evidence_basis.get("bounded_search_result"),
        })
        if status in {"validated_order", "weakly_supported_order"}:
            if "literature_confidence_alone" in actual_basis_text or "paper_count_alone" in actual_basis_text:
                add_error(errors, f"{claim_id}: pair ordered by literature confidence or paper count alone")
            if "context_only" in actual_basis_text or "family_level" in actual_basis_text or "tool_component" in actual_basis_text:
                add_error(errors, f"{claim_id}: context-only, family-level, or tool/component evidence used as direct ranking separator")


def verify_absence_trace_policy(confidence_trace, errors):
    provenance = confidence_trace.get("genome_screening_provenance") or {}
    for trace in confidence_trace.get("confidence_values", []) or []:
        claim_id = str(trace.get("claim_id") or "")
        if not any(term in norm(claim_id) for term in ABSENCE_TERMS):
            continue
        if as_float(trace.get("after_value")) < CUSTOMER_GRADE_THRESHOLD:
            continue
        screen = provenance.get(claim_id) or {}
        required = ("tool_version", "database_version", "thresholds", "raw_hit_table", "input_genome_hash")
        missing = [field for field in required if not screen.get(field)]
        if missing:
            add_error(errors, f"{claim_id}: absence claim reaches customer grade without structured genome/database provenance")


def verify_ranking_evidence_plan(ranking_plan, errors):
    for task in ranking_plan.get("tasks", []) or []:
        claim_id = task.get("claim_id")
        if task.get("should_fetch") and not task.get("ranking_critical"):
            add_error(errors, f"{claim_id}: non-ranking-critical claim triggers broad evidence fetching")
        if task.get("fetch_policy") not in {None, "ranking_critical_only"}:
            add_error(errors, f"{claim_id}: fetch policy is not ranking-critical-only")
        if task.get("same_hard_tier_and_same_genomic_score") and task.get("direct_separator_status") not in {"validated", "bounded_search_no_validated_separator"}:
            add_error(errors, f"{claim_id}: same-tier/same-score pair lacks bounded separator-search outcome")
        for field in ("target_claim_or_pair", "why_this_evidence_could_affect_ranking", "evidence_route", "expected_confidence_gain", "max_query_budget", "max_record_budget", "max_judge_budget", "stop_condition"):
            if field not in task:
                add_error(errors, f"{claim_id}: ranking evidence plan missing {field}")


def verify_claim_reachability(claim_reachability, confidence_trace, errors):
    rows = claim_reachability.get("claims") or []
    by_claim = {row.get("claim_id"): row for row in rows}
    if not rows:
        add_error(errors, "claim_reachability.json has no claim reachability rows")
        return
    for row in rows:
        claim_id = row.get("claim_id")
        stop_status = row.get("stop_status") or row.get("early_stop_reason")
        if stop_status not in VALID_STOP_STATUSES:
            add_error(errors, f"{claim_id}: stopped claim has invalid stop reason {stop_status}")
        if as_float(row.get("current_confidence")) < RESEARCH_GRADE_THRESHOLD and not (
            row.get("customer_grade_blockers") or row.get("research_grade_blockers") or row.get("recommended_next_action")
        ):
            add_error(errors, f"{claim_id}: low-confidence claim lacks reachability explanation")
        if row.get("ranking_critical") is False and row.get("recommended_next_action") not in {"skip", "skipped_non_ranking_critical", "none"}:
            add_error(errors, f"{claim_id}: non-ranking-critical claim is not stopped")
        if row.get("claim_type") in {"amr_virulence_absence", "temperate_lifestyle_risk_absence"}:
            if row.get("can_reach_customer_grade") and "structured_marker_provenance" not in row.get("required_evidence_routes", []):
                add_error(errors, f"{claim_id}: absence claim can reach customer grade without structured provenance route")
    for trace in confidence_trace.get("confidence_values", []) or []:
        claim_id = trace.get("claim_id")
        if as_float(trace.get("after_value")) < RESEARCH_GRADE_THRESHOLD and claim_id not in by_claim and not str(claim_id or "").endswith(("confidence_in_soft_tie", "confidence_in_exact_order", "ranking_relation_confidence")):
            add_error(errors, f"{claim_id}: low-confidence claim has no reachability explanation")


def verify_score_provenance_policy(score_provenance_audit, errors):
    policy = score_provenance_audit.get("confidence_target_policy") or {}
    if policy.get("does_not_apply_to_every_atomic_per_phage_attribute") is False:
        add_error(errors, "confidence target is applied to every per-phage attribute instead of ranking-critical claims")
    for claim in score_provenance_audit.get("score_provenance_claims", []) or []:
        missing = claim.get("missing_provenance") or []
        confidence = as_float(claim.get("confidence"))
        if claim.get("ranking_critical") and missing and confidence >= CUSTOMER_GRADE_THRESHOLD:
            add_error(errors, f"{claim.get('claim_id')}: ranking-critical provenance gap reaches customer grade")
        components = claim.get("traceable_components")
        if components is not None and (
            not isinstance(components, list)
            or not components
            or any(item in (None, "") for item in components)
        ):
            add_error(errors, f"{claim.get('claim_id')}: finalized traceable_components contains null or empty values")


def verify_proposed_score_audit(audit, artifacts_dir, errors):
    if not audit:
        return
    for field, expected in (
        ("diagnostic_only", True),
        ("counts_as_evidence", False),
        ("affects_score_reliability", False),
        ("affects_ranking_reliability", False),
    ):
        if audit.get(field) is not expected:
            add_error(errors, f"proposed score audit {field} violates diagnostic-only policy")
    if audit.get("external_validation_source") != "literature_and_database_evidence_only":
        add_error(errors, "proposed score audit does not identify external evidence as the only validation source")
    required = (
        "score_audit_contract", "genome_identity_resolution", "independent_marker_screening",
        "score_component_comparison", "audited_score_recalculation",
        "reported_vs_audited_ranking", "score_audit_execution_trace",
    )
    for name in required:
        path = artifacts_dir / f"{name}.json"
        if not path.exists():
            add_error(errors, f"proposed score audit artifact missing {name}.json")
        elif without_canonical_metadata(read_json(path)) != without_canonical_metadata(audit.get(name)):
            add_error(errors, f"report proposed_score_audit contradicts {name}.json")
    recalculations = {
        row.get("candidate"): row
        for row in (audit.get("audited_score_recalculation") or {}).get("candidates") or []
    }
    comparisons = {
        row.get("candidate"): row
        for row in (audit.get("score_component_comparison") or {}).get("candidates") or []
    }
    screenings = {
        row.get("candidate"): row
        for row in (audit.get("independent_marker_screening") or {}).get("candidates") or []
    }
    allowed_verdicts = {"consistent", "inconsistent", "partially_reconstructable"}
    for contract in (audit.get("score_audit_contract") or {}).get("candidates") or []:
        candidate = contract.get("candidate")
        row = recalculations.get(candidate) or {}
        score_input_value = str(
            contract.get("score_input_source_path") or ""
        )
        score_input_path = Path(score_input_value)
        if contract.get("score_input_binding_status") != "bound_existing_score_json":
            add_error(errors, f"{candidate}: proposed score audit is not bound to an existing score JSON")
        elif score_input_value.startswith(
            (
                "input://",
                "score-input://",
                "artifact://external/",
            )
        ):
            if not contract.get("score_input_sha256"):
                add_error(
                    errors,
                    f"{candidate}: sanitized score input lacks its SHA256 binding",
                )
        elif not score_input_path.is_file():
            add_error(errors, f"{candidate}: proposed score audit input path does not exist")
        elif contract.get("score_input_sha256") != sha256_file(score_input_path):
            add_error(errors, f"{candidate}: proposed score audit input hash does not match its score JSON")
        for field in (
            "score_input_source_path",
            "score_input_sha256",
            "score_input_binding_status",
        ):
            if row.get(field) != contract.get(field):
                add_error(errors, f"{candidate}: proposed score recalculation input binding disagrees with its contract")
        verdict = row.get("score_logic_verdict")
        if verdict not in allowed_verdicts:
            add_error(errors, f"{candidate}: invalid or missing score_logic_verdict")
        if contract.get("audit_route_terminal_state") != "completed_score_json_consistency":
            add_error(errors, f"{candidate}: score audit does not terminate in JSON consistency state")
        for field, expected in (
            ("diagnostic_only", True),
            ("counts_as_evidence", False),
            ("affects_score_reliability", False),
            ("affects_ranking_reliability", False),
        ):
            if contract.get(field) is not expected:
                add_error(errors, f"{candidate}: score diagnostic contract violates {field}={expected}")
        if bool(contract.get("succeeded")) != (verdict == "consistent"):
            add_error(errors, f"{candidate}: score audit success flag contradicts score_logic_verdict")
        if row.get("external_claim_validation_confidence") not in {0, 0.0}:
            add_error(errors, f"{candidate}: diagnostic score arithmetic raised external validation confidence")
        if row.get("score_reliability") != "diagnostic_only_reported_claim_consistency":
            add_error(errors, f"{candidate}: diagnostic score arithmetic is exposed as reliability")
        if "diagnostic_only" not in str(row.get("score_reliability_effect") or ""):
            add_error(errors, f"{candidate}: score diagnostic lacks an explicit no-effect boundary")
        for field in (
            "reported_score", "score_reconstructed_from_json", "score_delta",
            "external_claim_validation_status", "external_claim_validation_confidence",
            "score_json_consistency_confidence", "score_reliability",
            "ranking_reliability_effect",
        ):
            if field not in row:
                add_error(errors, f"{candidate}: score audit missing {field}")
        if row.get("score_logic_verdict") == "consistent" and not isinstance(
            row.get("score_reconstructed_from_json"), (int, float)
        ):
            add_error(errors, f"{candidate}: consistent score audit has no JSON reconstruction")
        component_rows = (comparisons.get(candidate) or {}).get("components") or []
        for component in component_rows:
            for field in (
                "reported_field", "reported_value", "expected_score_effect",
                "observed_score_effect", "internally_consistent", "inconsistency_reason",
            ):
                if field not in component:
                    add_error(errors, f"{candidate}: component comparison missing {field}")
        screening = screenings.get(candidate) or {}
        if screening.get("status") != "not_performed_by_policy":
            add_error(errors, f"{candidate}: proposed audit performed an unapproved independent marker screen")
    ranking = audit.get("reported_vs_audited_ranking") or {}
    if any(row.get("score_logic_verdict") != "consistent" for row in recalculations.values()):
        if ranking.get("ranking_reliability") != "diagnostic_inconsistency_requires_external_review":
            add_error(errors, "incomplete or inconsistent JSON scores do not create an external ranking verdict")
    elif ranking.get("ranking_reliability") != "diagnostic_only_external_ranking_validation_required":
        add_error(errors, "consistent JSON score fields are incorrectly presented as ranking validation")
    if ranking.get("audited_ranking") != ranking.get("reported_ranking"):
        add_error(errors, "proposed score audit invents an alternate ranking instead of preserving reported order")


def verify_llm_evidence_consumption(report_dir: Path, errors):
    """Verify that parsed Ollama evidence has a durable, actionable consumer."""
    backend_paths = sorted(report_dir.glob("*_evidence_audit_backend.json"))
    for path in backend_paths:
        try:
            backend = read_json(path)
        except Exception as exc:
            add_error(errors, f"could not read backend audit {path.name}: {exc}")
            continue
        counters = ((backend.get("performance_counters") or {}).get("llm_judge") or {})
        score_audit = backend.get("score_audit") or {}
        score_reliability = score_audit.get("score_reliability") or {}
        consumption = (
            score_reliability.get("llm_evidence_consumption")
            or (score_audit.get("score_audit") or {}).get("llm_evidence_consumption")
            or {}
        )
        parsed = int(counters.get("llm_judge_responses_parsed") or consumption.get("responses_parsed") or 0)
        consumed = int(counters.get("llm_judge_verdicts_consumed") or consumption.get("verdicts_consumed") or 0)
        unconsumed = int(counters.get("llm_judge_verdicts_unconsumed") or consumption.get("verdicts_unconsumed") or 0)
        calls = int(counters.get("llm_judge_calls") or consumption.get("live_calls_attempted") or 0)
        errors_count = int(counters.get("llm_judge_errors") or 0)
        timeouts = int(counters.get("llm_judge_timeouts") or 0)
        rows = consumption.get("claim_verdicts") or []
        for claim in backend.get("claim_audits") or []:
            directions = set()
            for evidence in claim.get("paper_evidence_used") or []:
                route = evidence.get("paper_json_route")
                if route in {"supports_score_claim", "partially_supports_score_claim"}:
                    directions.add("supports")
                elif route in {"supports_risk_penalty", "weakens_score_claim"}:
                    directions.add("weakens")
                elif route == "contradicts_score_claim":
                    directions.add("contradicts")
            synthesis = claim.get("conflicting_evidence_synthesis") or {}
            if len(directions) > 1:
                if synthesis.get("required") is not True:
                    add_error(errors, f"{path.name}: {claim.get('claim_id')} conflicting accepted evidence lacks required synthesis")
                if synthesis.get("executed") is not True or synthesis.get("status") != "completed":
                    add_error(errors, f"{path.name}: {claim.get('claim_id')} conflicting accepted evidence was not synthesized by the LLM")
                if not (synthesis.get("result") or {}).get("reason"):
                    add_error(errors, f"{path.name}: {claim.get('claim_id')} conflict synthesis lacks scientific reasoning")
        if parsed != consumed + unconsumed:
            add_error(errors, f"{path.name}: parsed Ollama responses do not partition into consumed/unconsumed verdicts")
        # A parsed screen may establish that a record is wrong-domain,
        # wrong-identity, or does not address the material claim.  It must be
        # retained as an explicit unconsumed result rather than promoted into
        # score evidence merely to satisfy an accounting counter.
        if calls > 0 and parsed == 0 and errors_count == 0 and timeouts == 0:
            add_error(errors, f"{path.name}: Ollama calls occurred without parsed responses or recorded failures")
        for row in rows:
            verdict = row.get("evidence_verdict")
            if row.get("verdict_consumed"):
                if not row.get("claim_id") or not row.get("evidence_spans"):
                    add_error(errors, f"{path.name}: consumed Ollama verdict is not linked to a claim and exact span")
                if verdict not in {
                    "supports_reported_claim", "weakens_reported_claim", "contradicts_reported_claim",
                    "does_not_validate_reported_claim", "insufficient_text", "wrong_candidate", "wrong_domain",
                }:
                    add_error(errors, f"{path.name}: consumed Ollama verdict is not canonical")
                effect = row.get("expected_effect") or {}
                if verdict == "does_not_validate_reported_claim" and "increase" in str(effect.get("score_reliability", "")).lower():
                    add_error(errors, f"{path.name}: context-only Ollama evidence raises score reliability")
                if verdict == "contradicts_reported_claim" and "decrease" not in str(effect.get("score_reliability", "")).lower():
                    add_error(errors, f"{path.name}: contradiction does not lower score reliability")
                if verdict in {"does_not_validate_reported_claim", "insufficient_text", "wrong_candidate", "wrong_domain"}:
                    if not row.get("more_fetching_needed") and not row.get("suggested_next_query") and "unresolved" not in str(effect.get("ranking_reliability", "")).lower() and "manual" not in str(effect.get("ranking_reliability", "")).lower():
                        add_error(errors, f"{path.name}: unresolved Ollama verdict lacks a stop or next action")
            elif row.get("evidence_verdict") and not row.get("consumption_status"):
                add_error(errors, f"{path.name}: Ollama verdict row is unconsumed without a terminal status")


def verify_markdown_ranking_strength(report, markdown_text, pairwise_audit, errors):
    if genomic_safety_only_report(report):
        lower = norm(markdown_text)
        if "ranking_status = not_assessed" not in lower:
            add_error(
                errors,
                "genomic-safety-only Markdown does not label ranking not assessed",
            )
        for forbidden in ("soft tie", "equally ranked", "validated ranking"):
            if forbidden in lower:
                add_error(
                    errors,
                    f"genomic-safety-only Markdown infers unaudited ranking: {forbidden}",
                )
        return
    ranking_validation = report.get("ranking_validation") or {}
    exact_validated = ranking_validation.get("exact_reported_ranking_validated") is True
    soft_groups = ranking_validation.get("soft_tie_groups") or []
    if soft_groups:
        for owner, payload in (("ranking_validation", ranking_validation), ("report", report)):
            if payload.get("validated_group_ranking") or payload.get("validated_group_ranking_groups"):
                add_error(errors, f"{owner} claims validated group ranking for unresolved-order groups")
    lower_markdown = norm(markdown_text)
    if not exact_validated and (
        "exact reported row order: validated" in lower_markdown
        or "exact row order validated" in lower_markdown
        or "exact order is validated" in lower_markdown
    ):
        add_error(errors, "Markdown reports a stronger exact ranking than pairwise audit JSON supports")
    if exact_validated:
        for relation in pairwise_audit.get("relations", []) or []:
            if relation.get("relation_status") not in {"validated_order", "weakly_supported_order", "excluded_from_scope"}:
                add_error(errors, "exact row order is validated without direct pairwise evidence for every relation")
                break
    if not exact_validated:
        forbidden = (
            "**validated ranking:**",
            "candidates should be treated as equally ranked",
            "candidates are equally ranked",
            "validated as equal",
            "ranking supported",
            "## validated group ranking",
            "| validated relation |",
            "| reported relation | validated relation |",
        )
        for phrase in forbidden:
            if phrase in lower_markdown:
                add_error(errors, f"Markdown uses overconfident ranking language without validated exact order: {phrase}")
        if "No justified exact ordering was established" not in markdown_text:
            add_error(errors, "Markdown first-page verdict omits honesty-first unresolved-order language")


def verify_user_test_summary(report, markdown_text, errors):
    if genomic_safety_only_report(report):
        return
    required = {
        "exact_ranking_trust_level",
        "exact_order_trust_level",
        "corrected_interpretation_trust_level",
        "manual_review_present",
        "manual_review_scope",
        "pairwise_relation_contradicted",
        "direct_contradiction_found",
        "direct_contradiction_status",
        "plain_language_verdict",
        "corrected_ranking_interpretation",
        "whole_ranking_reliability",
        "exact_order_validated",
        "soft_tie_groups",
        "pairwise_user_conclusions",
        "candidate_literature_summary",
        "candidate_score_validity_summary",
        "excluded_candidate_summary",
        "manual_review_summary",
        "ranking_critical_next_evidence",
        "tester_action_checklist",
        "red_flags",
        "confidence_legend",
    }
    user_summary = report.get("user_test_summary")
    if not isinstance(user_summary, dict):
        add_error(errors, "report missing top-level user_test_summary")
        return
    why_not_customer_grade = report.get("why_not_customer_grade")
    if not isinstance(why_not_customer_grade, dict):
        add_error(errors, "report missing top-level why_not_customer_grade")
    elif (
        user_summary.get("exact_order_validated") is False
        and not why_not_customer_grade.get("reasons")
    ):
        add_error(errors, "why_not_customer_grade is empty while exact row order is not validated")
    if "## Why this is not customer-grade" not in markdown_text:
        add_error(errors, "Markdown missing ## Why this is not customer-grade")
    for field in sorted(required):
        if field not in user_summary:
            add_error(errors, f"user_test_summary missing {field}")

    executive_idx = markdown_text.find("## Executive Ranking Verdict")
    user_idx = markdown_text.find("## User/Test Summary")
    proof_idx = markdown_text.find("## Evidence Improvement Run Summary")
    if user_idx < 0:
        add_error(errors, "Markdown missing ## User/Test Summary")
    elif executive_idx >= 0 and user_idx < executive_idx:
        add_error(errors, "Markdown User/Test Summary appears before Executive Ranking Verdict")
    elif proof_idx >= 0 and user_idx > proof_idx:
        add_error(errors, "Markdown User/Test Summary appears after detailed proof tables")

    ranking_validation = report.get("ranking_validation") or {}
    exact_validated = ranking_validation.get("exact_reported_ranking_validated") is True
    if bool(user_summary.get("exact_order_validated")) != exact_validated:
        add_error(errors, "user_test_summary exact_order_validated contradicts ranking_validation")

    pairwise_rows = report.get("pairwise_ranking_matrix") or []
    pairwise_summary = user_summary.get("pairwise_user_conclusions") or []
    if len(pairwise_summary) != len(pairwise_rows):
        add_error(errors, "user_test_summary pairwise_user_conclusions count contradicts pairwise_ranking_matrix")
    by_pair = {"\0".join(row.get("pair") or []): row for row in pairwise_rows}
    for row in pairwise_summary:
        pair_key = "\0".join(row.get("pair") or [])
        source = by_pair.get(pair_key)
        if not source:
            add_error(errors, f"user_test_summary pair {row.get('pair')} is not present in pairwise_ranking_matrix")
            continue
        if row.get("validated_relation") != source.get("validated_relation"):
            add_error(errors, f"user_test_summary pair {row.get('pair')} validated_relation contradicts pairwise matrix")
        if bool(row.get("direct_separator_found")) != bool(source.get("direct_separator_found")):
            add_error(errors, f"user_test_summary pair {row.get('pair')} direct_separator_found contradicts pairwise matrix")
        if round(as_float(row.get("confidence_in_exact_order")), 3) != round(as_float(source.get("confidence_in_exact_order")), 3):
            add_error(errors, f"user_test_summary pair {row.get('pair')} exact-order confidence contradicts pairwise matrix")

    trust_level = user_summary.get("exact_ranking_trust_level")
    manual_reviews = user_summary.get("manual_review_summary") or []
    exact_confidences = [as_float(row.get("confidence_in_exact_order")) for row in pairwise_summary]
    if trust_level == "customer_grade_trusted":
        if not exact_validated:
            add_error(errors, "user_test_summary says exact ranking is customer-grade trusted while ranking_validation does not validate exact order")
        if exact_confidences and min(exact_confidences) < CUSTOMER_GRADE_THRESHOLD:
            add_error(errors, "user_test_summary says exact ranking is customer-grade trusted while pairwise exact-order confidence is low")
    if trust_level == "research_grade_provisional" and not exact_validated:
        add_error(errors, "user_test_summary says research-grade exact ranking while exact order is not validated")
    if manual_reviews and user_summary.get("manual_review_present") is not True:
        add_error(errors, "user_test_summary has manual-review rows but manual_review_present is not true")
    if manual_reviews and not user_summary.get("manual_review_scope"):
        add_error(errors, "user_test_summary has manual-review rows but manual_review_scope is empty")
    post_summary = report.get("post_fulltext_candidate_summary") or {}
    fresh_fates = post_summary.get("fresh_terminal_fates") or {}
    reused_fates = post_summary.get("reused_terminal_fates") or {}
    post_fates = post_summary.get("all_terminal_fates") or post_summary.get("terminal_fate_counts") or {}
    if post_summary.get("terminal_fate_counts") != post_fates:
        add_error(errors, "post-fulltext terminal_fate_counts must be the all-record fate accounting")
    expected_all_fates = dict(fresh_fates)
    for fate, count in reused_fates.items():
        expected_all_fates[fate] = expected_all_fates.get(fate, 0) + int(count or 0)
    if post_summary.get("all_terminal_fates") != expected_all_fates:
        add_error(errors, "post-fulltext all_terminal_fates does not reconcile fresh plus reused records")
    post_records = (report.get("post_fulltext_candidate_trace") or {}).get("records") or []
    terminal_manual_records = [row for row in post_records if row.get("terminal_fate") == "manual_review"]
    terminal_rejected_records = [row for row in post_records if row.get("terminal_fate") == "rejected"]
    expected_post_count = int(post_summary.get("canonical_records") or len(post_records))
    if int(user_summary.get("post_fulltext_candidate_count") or 0) != expected_post_count:
        add_error(errors, "user_test_summary post-fulltext candidate count contradicts terminal trace")
    if int(user_summary.get("post_fulltext_manual_review_count") or 0) != len(terminal_manual_records):
        add_error(errors, "user_test_summary manual-review count contradicts terminal evidence records")
    if int(user_summary.get("post_fulltext_rejected_count") or 0) != len(terminal_rejected_records):
        add_error(errors, "user_test_summary rejected count contradicts terminal evidence records")
    if int(fresh_fates.get("manual_review") or 0) != len(terminal_manual_records) or int(fresh_fates.get("rejected") or 0) != len(terminal_rejected_records):
        add_error(errors, "post-fulltext fresh fate counts do not reconcile to fresh terminal evidence records")
    if int(user_summary.get("post_fulltext_manual_review_count") or 0) != int(post_fates.get("manual_review") or 0):
        add_error(errors, "user_test_summary manual-review count does not use all terminal fates")
    if int(user_summary.get("post_fulltext_rejected_count") or 0) != int(post_fates.get("rejected") or 0):
        add_error(errors, "user_test_summary rejected count does not use all terminal fates")
    evidence_summary_rows = user_summary.get("manual_review_evidence_records") or []
    expected_evidence_ids = {
        row.get("evidence_id") for row in terminal_manual_records if row.get("evidence_id")
    }
    actual_evidence_ids = {
        row.get("evidence_id") for row in evidence_summary_rows if row.get("evidence_id")
    }
    if actual_evidence_ids != expected_evidence_ids:
        add_error(errors, "user_test_summary manual-review evidence rows do not reconcile to terminal evidence records")
    run_summary = summary(report)
    triage_summary = ((report.get("llm_triage_trace") or {}).get("summary") or {})
    for source_name, source in (("run summary", run_summary), ("LLM summary", triage_summary)):
        if int(source.get("post_fulltext_candidate_count") or 0) != expected_post_count:
            add_error(errors, f"{source_name} post-fulltext candidate count contradicts terminal trace")
        if int(source.get("post_fulltext_manual_review_count") or 0) != len(terminal_manual_records):
            add_error(errors, f"{source_name} manual-review count contradicts terminal trace")
        if int(source.get("post_fulltext_rejected_count") or 0) != len(terminal_rejected_records):
            add_error(errors, f"{source_name} rejected count contradicts terminal trace")
    expected_direct_status = (
        "direct_contradiction_found"
        if user_summary.get("pairwise_relation_contradicted") is True else
        "no_direct_contradiction_found"
    )
    if user_summary.get("direct_contradiction_status") != expected_direct_status:
        add_error(errors, "user_test_summary direct contradiction status contradicts pairwise evidence")
    if bool(user_summary.get("direct_contradiction_found")) != (expected_direct_status == "direct_contradiction_found"):
        add_error(errors, "user_test_summary direct contradiction boolean contradicts scoped status")
    if expected_direct_status == "no_direct_contradiction_found" and "No direct contradiction found" not in markdown_text:
        add_error(errors, "Markdown does not render scoped no-direct-contradiction status")
    if (
        manual_reviews
        and trust_level == "contradicted_or_manual_review_required"
        and user_summary.get("pairwise_relation_contradicted") is not True
    ):
        add_error(errors, "user_test_summary overstates scoped manual review as a contradicted ranking")

    red_flags = user_summary.get("red_flags") or []
    red_flag_names = {row.get("flag") for row in red_flags}
    if not exact_validated and "exact_order_not_validated" not in red_flag_names:
        add_error(errors, "user_test_summary omits red flag for unvalidated exact order")
    if manual_reviews and "manual_review_trigger" not in red_flag_names:
        add_error(errors, "user_test_summary omits red flag for manual-review trigger")

    score_rows = user_summary.get("candidate_score_validity_summary") or []
    if any(row.get("missing_provenance") for row in score_rows) and "missing_score_provenance" not in red_flag_names:
        add_error(errors, "user_test_summary omits red flag for missing score provenance")
    for row in score_rows:
        provenance = row.get("score_provenance_status")
        label = norm(row.get("score_validity_label"))
        if provenance in {"weakly_traceable", "provenance_missing"} and ("customer" in label or label == "score basis traceable"):
            add_error(errors, f"user_test_summary overstates score validity for {row.get('candidate')}")

    maturity_objects = []
    for phage in report.get("ranked_phages") or []:
        maturity_objects.extend([
            phage.get("score_reliability_maturity") or {},
            phage.get("therapeutic_readiness_maturity") or {},
            phage.get("host_evidence_maturity") or {},
        ])
    for pair in report.get("pairwise_ranking_matrix") or []:
        maturity_objects.extend([
            pair.get("soft_tie_maturity") or {},
            pair.get("exact_order_maturity") or {},
        ])
    maturity_objects.extend(
        row for row in report.get("product_validation_summary") or []
        if isinstance(row, dict)
    )
    for maturity in maturity_objects:
        policy = maturity.get("threshold_policy") or {}
        research_threshold = as_float(policy.get("research_grade_threshold"), RESEARCH_GRADE_THRESHOLD)
        customer_threshold = as_float(policy.get("customer_grade_threshold"), CUSTOMER_GRADE_THRESHOLD)
        confidence = as_float(maturity.get("validation_confidence", maturity.get("achieved_confidence")), 0.0)
        if round(research_threshold, 6) != round(RESEARCH_GRADE_THRESHOLD, 6) or round(customer_threshold, 6) != round(CUSTOMER_GRADE_THRESHOLD, 6):
            add_error(errors, "maturity threshold policy is inconsistent with the configured report thresholds")
        if maturity.get("research_grade") is True and confidence < research_threshold:
            add_error(errors, "maturity label research_grade=true is below its configured threshold")
        if maturity.get("customer_grade") is True and confidence < customer_threshold:
            add_error(errors, "maturity label customer_grade=true is below its configured threshold")
        if maturity.get("confidence_source") == "policy_default_or_cap" and confidence > research_threshold and maturity.get("research_grade") is True:
            add_error(errors, "policy-default confidence is incorrectly presented as research-grade")

    run_summary = summary(report)
    new_improvement_attempted = run_summary.get("new_evidence_improvement_attempted")
    if new_improvement_attempted is None:
        new_improvement_attempted = bool(int(run_summary.get("queries_attempted") or 0) or int(run_summary.get("llm_calls") or 0))
    if (
        (not new_improvement_attempted or int(run_summary.get("queries_attempted") or 0) == 0)
        and "no_fresh_evidence_improvement_attempted" not in red_flag_names
    ):
        add_error(errors, "user_test_summary omits red flag for no fresh evidence improvement")
    if run_summary.get("run_evidence_mode") == "reused" and "reused_cached_evidence_only" not in red_flag_names:
        add_error(errors, "user_test_summary omits red flag for reused-only evidence")
    if run_summary.get("run_evidence_mode") == "mixed":
        if "mixed_fresh_and_reused_evidence" not in red_flag_names:
            add_error(errors, "user_test_summary omits mixed fresh + reused evidence disclosure")
        if "reused_cached_evidence_only" in red_flag_names:
            add_error(errors, "user_test_summary uses reused-only wording for mixed fresh + reused evidence")
        user_section = next(
            (body for title, body in markdown_heading_sections(markdown_text, "##") if norm(title) == "user/test summary"),
            "",
        )
        if "mixed fresh + reused evidence artifacts" not in norm(user_section):
            add_error(errors, "Markdown User/Test Summary omits mixed fresh + reused evidence wording")
        if "reused/cached evidence artifacts only" in norm(user_section):
            add_error(errors, "Markdown User/Test Summary claims reused-only evidence despite fresh queries")
    if not new_improvement_attempted and "No fresh evidence-improvement search" not in markdown_text:
        add_error(errors, "Markdown omits no-fresh-evidence disclosure for reused/cached report")
    reused_proof_rows = [
        row for row in ledger(report)
        if row.get("proof_rows") and row.get("improvement_status") == "not_attempted"
    ]
    for row in reused_proof_rows:
        if row.get("evidence_source_mode") not in {"reused", "mixed"}:
            add_error(errors, f"{row.get('claim_id')}: not_attempted proof rows require evidence_source_mode reused or mixed")
    if any(row.get("evidence_source_mode") in {"reused", "mixed"} and row.get("proof_rows") for row in ledger(report)):
        if "Reused evidence context; not newly fetched in this run." not in markdown_text:
            add_error(errors, "Markdown proof tables omit reused evidence context label")
    if (
        run_summary.get("run_evidence_mode") in {"reused", "mixed"}
        and run_summary.get("cached_evidence_deterministically_revalidated") is not True
    ):
        add_error(errors, "cached evidence must be deterministically revalidated before rendering")
    lower_markdown = norm(markdown_text)
    if "high-priority therapeutic" in lower_markdown:
        add_error(errors, "Markdown contains banned high-priority therapeutic wording")
    if int(run_summary.get("llm_live_calls") or run_summary.get("llm_calls") or 0) == 0:
        if "fresh llm-assisted validation" in lower_markdown or "llm-assisted ranking validation" in lower_markdown:
            add_error(errors, "Markdown claims fresh LLM-assisted validation while LLM live calls are 0")
    if (
        run_summary.get("rag_requested_by_cli") is True
        and run_summary.get("rag_requested") is not True
    ):
        add_error(errors, "RAG was requested by CLI but report rag_requested is false")
    if (
        run_summary.get("rag_requested_by_cli") is True
        and run_summary.get("rag_used_this_run") is not True
        and not run_summary.get("rag_skip_reason")
    ):
        add_error(errors, "RAG was requested by CLI but unused without rag_skip_reason")
    if (
        run_summary.get("fetch_missing_ranking_critical_requested") is True
        and run_summary.get("run_evidence_mode") == "reused"
        and not run_summary.get("fresh_fetch_skipped_reason")
    ):
        add_error(errors, "--fetch-missing-ranking-critical produced reused-only report without fresh_fetch_skipped_reason")
    if (
        run_summary.get("llm_judge_requested") is True
        and int(run_summary.get("llm_calls_attempted") or 0) == 0
        and not run_summary.get("llm_skip_reasons")
    ):
        add_error(errors, "LLM judge requested but no calls occurred and llm_skip_reasons is empty")
    if (
        run_summary.get("llm_judge_enabled") is True
        and int(run_summary.get("llm_live_calls_allowed") or 0) > 0
        and int(run_summary.get("llm_live_calls_used") or 0) > int(run_summary.get("llm_live_calls_allowed") or 0)
    ):
        add_error(errors, "LLM live calls used exceeds reported live-call allowance")
    if int(run_summary.get("llm_calls_skipped") or 0) > 0 and not run_summary.get("llm_skip_reasons"):
        add_error(errors, "LLM calls were skipped but llm_skip_reasons is empty")
    if (
        int(run_summary.get("llm_calls_skipped") or run_summary.get("llm_live_calls_skipped") or 0) > 0
        and int(run_summary.get("llm_live_calls_planned") or 0) == 0
        and int(run_summary.get("finalist_evidence_count") or run_summary.get("unique_finalist_evidence_count") or 0) == 0
    ):
        add_error(errors, "unused LLM live-call budget is counted as skipped calls despite zero planned finalist calls")
    if (
        int(run_summary.get("llm_live_call_budget_unused") or 0) > 0
        and int(run_summary.get("llm_live_calls_attempted") or 0) == 0
        and not run_summary.get("llm_no_live_call_reason")
    ):
        add_error(errors, "unused LLM live-call budget without live attempts requires llm_no_live_call_reason")
    if (
        int(run_summary.get("llm_judge_cache_hits") or 0) > 0
        and int(run_summary.get("llm_live_calls_attempted") or 0) == 0
        and int(run_summary.get("llm_calls_attempted") or 0) != 0
    ):
        add_error(errors, "cached judge hits are displayed as live LLM calls attempted")
    if (
        run_summary.get("new_evidence_improvement_attempted") is True
        and int(run_summary.get("fresh_query_count") or 0) == 0
        and int(run_summary.get("llm_live_calls") or 0) == 0
    ):
        add_error(errors, "report claims active evidence improvement but fresh query and live LLM counts are zero")

    for row in user_summary.get("candidate_literature_summary") or []:
        confidence = as_float(row.get("literature_verdict_confidence"))
        label = row.get("visible_label")
        if label == "Strong literature support" and confidence < CUSTOMER_GRADE_THRESHOLD:
            add_error(errors, f"user_test_summary says strong literature support below {CUSTOMER_GRADE_THRESHOLD} for {row.get('candidate')}")

    caution = norm((user_summary.get("confidence_legend") or {}).get("caution"))
    if "literature-verdict confidence" not in caution or "product readiness" not in caution:
        add_error(errors, "user_test_summary confidence legend omits literature-confidence caution")


def verify_canonical_run_state(report, report_json_path, markdown_path, artifacts_dir, errors):
    canonical_path = artifacts_dir / "canonical_run_state.json"
    if not report.get("canonical_state_hash") and not canonical_path.exists():
        return
    required_metadata = (
        "run_id",
        "canonical_state_hash",
        "canonical_state_schema_version",
        "finalized_at_utc",
    )
    for field in required_metadata:
        if not report.get(field):
            add_error(errors, f"ranking_validation_report.json missing canonical metadata: {field}")
    if not canonical_path.exists():
        add_error(errors, "canonical_run_state.json is missing for a canonicalized report")
        return
    markdown_text = markdown_path.read_text(encoding="utf-8")
    canonical = read_json(canonical_path)
    if canonical.get("frozen") is not True:
        add_error(errors, "canonical_run_state.json is not marked frozen")
    if canonical.get("canonical_state_schema_version") != CANONICAL_RUN_STATE_SCHEMA_VERSION:
        add_error(errors, "canonical_run_state.json has an unexpected schema version")
    state_payload = {
        "schema_version": canonical.get("schema_version"),
        "state": canonical.get("state") or {},
    }
    actual_hash = hashlib.sha256(
        json.dumps(
            state_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    if canonical.get("canonical_state_hash") != actual_hash:
        add_error(errors, "canonical_run_state.json hash does not match its frozen state")
    for field in required_metadata:
        if canonical.get(field) != report.get(field):
            add_error(errors, f"canonical metadata mismatch for {field}")
    expected_state = {field: report.get(field) for field in CANONICAL_RUN_STATE_FIELDS}
    if (canonical.get("state") or {}) != expected_state:
        add_error(errors, "canonical_run_state.json state differs from ranking_validation_report.json")

    metadata = {field: report.get(field) for field in required_metadata}
    structured_paths = list(artifacts_dir.rglob("*.json")) + list(report_json_path.parent.glob("*.json"))
    for path in sorted(set(structured_paths)):
        if path == canonical_path:
            continue
        try:
            payload = read_json(path)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        for field, expected in metadata.items():
            if payload.get(field) != expected:
                add_error(errors, f"{path.name} canonical metadata mismatch for {field}")
    for path in sorted(set(artifacts_dir.rglob("*.jsonl"))):
        try:
            rows = read_jsonl(path)
        except Exception:
            continue
        for index, row in enumerate(rows, start=1):
            for field, expected in metadata.items():
                if row.get(field) != expected:
                    add_error(errors, f"{path.name} row {index} canonical metadata mismatch for {field}")
                    break

    markdown_marker = f'"canonical_state_hash": "{report.get("canonical_state_hash")}"'
    if "<!-- canonical_run_state:" not in markdown_text or markdown_marker not in markdown_text:
        add_error(errors, "ranking_validation_report.md missing canonical run-state metadata")

    manifest = read_json(artifacts_dir / "audit_manifest.json")
    for field, expected in metadata.items():
        if manifest.get(field) != expected:
            add_error(errors, f"audit_manifest.json canonical metadata mismatch for {field}")


FINALIZATION_SEMANTIC_FIELDS = (
    "run_id",
    "execution_complete",
    "scientific_validation_complete",
    "audit_complete",
    "external_validation_achieved",
    "client_publishable",
    "target_confidence_achieved",
    "strict_verification_requested",
    "strict_verification_executed",
    "strict_verification_passed",
    "exit_status",
    "runtime_seconds",
)


def markdown_artifact_semantics(markdown_path: Path):
    text = Path(markdown_path).read_text(encoding="utf-8")
    match = re.search(r"<!-- artifact_semantics: (\{.*?\}) -->", text)
    if not match:
        return None, text
    try:
        return json.loads(match.group(1)), text
    except json.JSONDecodeError:
        return None, text


def verify_terminal_summary_artifact(
    report: dict,
    completion: dict,
    terminal_summary: dict,
    errors: list,
):
    """Reconcile the terminal owner against selected-scope canonical ledgers."""
    if not isinstance(terminal_summary, dict) or not terminal_summary:
        add_error(errors, "terminal summary artifact is missing or invalid")
        return
    if completion.get("terminal_summary") != terminal_summary:
        add_error(errors, "run completion terminal summary does not match artifact")
    if terminal_summary.get("owner") != "canonical_terminal_summary":
        add_error(errors, "terminal summary has no canonical owner")
    for field in ("run_id", "audit_scope", "ranking_status"):
        if terminal_summary.get(field) != report.get(field):
            add_error(errors, f"terminal summary mismatch for {field}")

    publication = terminal_summary.get("publication") or {}
    expected_client_valid = bool(
        report.get("client_report_valid")
        if report.get("client_report_valid") is not None
        else report.get("report_valid")
    )
    publication_expectations = {
        "state": report.get("publication_state"),
        "valid_client_report_produced": expected_client_valid,
        "client_publishable": bool(report.get("client_publishable")),
        "strict_verification_passed": bool(
            report.get("strict_verification_passed")
        ),
    }
    for field, expected in publication_expectations.items():
        if publication.get(field) != expected:
            add_error(
                errors, f"terminal summary publication mismatch for {field}"
            )
    if completion.get("client_publishable") != publication.get(
        "client_publishable"
    ):
        add_error(errors, "run completion publication differs from terminal summary")
    if completion.get("publication_state") != publication.get("state"):
        add_error(errors, "run completion publication state differs from terminal summary")
    if completion.get("strict_verification_passed") != publication.get(
        "strict_verification_passed"
    ):
        add_error(errors, "run completion strict result differs from terminal summary")

    selected = terminal_summary.get("selected_scope") or {}
    selected_expectations = {
        "execution_complete": bool(
            report.get("selected_scope_execution_complete")
        ),
        "automated_assessment_complete": bool(
            report.get("selected_scope_assessment_complete")
        ),
        "positive_validation_achieved": bool(
            report.get("selected_scope_positive_validation_achieved")
        ),
        "confidence_target_achieved": bool(
            report.get("selected_scope_target_confidence_achieved")
        ),
    }
    for field, expected in selected_expectations.items():
        if selected.get(field) != expected:
            add_error(errors, f"terminal summary selected-scope mismatch for {field}")
    completion_selected_fields = {
        "selected_scope_execution_complete": "execution_complete",
        "selected_scope_assessment_complete": "automated_assessment_complete",
        "selected_scope_positive_validation_achieved": (
            "positive_validation_achieved"
        ),
        "selected_scope_target_confidence_achieved": (
            "confidence_target_achieved"
        ),
    }
    for completion_field, summary_field in completion_selected_fields.items():
        if completion.get(completion_field) != selected.get(summary_field):
            add_error(
                errors,
                f"run completion mismatch for {completion_field}",
            )

    whole_delfi = terminal_summary.get("whole_delfi") or {}
    expected_whole_delfi = bool(report.get("whole_delfi_assessment_complete"))
    if whole_delfi.get("assessment_complete") != expected_whole_delfi:
        add_error(errors, "terminal summary whole-DELFI completion mismatch")
    if completion.get("whole_delfi_assessment_complete") != expected_whole_delfi:
        add_error(errors, "run completion whole-DELFI completion mismatch")

    consumed_links = [
        link for link in report.get("evidence_claim_links") or []
        if link.get("consumed") is True and link.get("evidence_link_id")
    ]
    expected_link_ids = sorted({
        str(link.get("evidence_link_id")) for link in consumed_links
    })
    expected_llm_link_ids = sorted({
        str(link.get("evidence_link_id")) for link in consumed_links
        if "llm" in str(link.get("judgment_method") or "").lower()
    })
    consumed_summary = terminal_summary.get(
        "canonical_consumed_evidence_links"
    ) or {}
    if consumed_summary.get("evidence_link_ids") != expected_link_ids:
        add_error(errors, "terminal summary consumed evidence-link IDs mismatch")
    if int(consumed_summary.get("count") or 0) != len(expected_link_ids):
        add_error(errors, "terminal summary consumed evidence-link count mismatch")
    if int(terminal_summary.get("evidence_judgments_consumed") or 0) != len(
        expected_link_ids
    ):
        add_error(errors, "terminal summary reports zero or stale consumed judgments")
    if int(terminal_summary.get("llm_judgments_consumed") or 0) != len(
        expected_llm_link_ids
    ):
        add_error(errors, "terminal summary LLM judgment count mismatch")
    if terminal_summary.get("llm_consumed_evidence_link_ids") != expected_llm_link_ids:
        add_error(errors, "terminal summary LLM evidence-link IDs mismatch")
    if completion.get("canonical_consumed_evidence_link_count") != len(
        expected_link_ids
    ):
        add_error(errors, "run completion consumed evidence-link count mismatch")

    primary = report.get("primary_score_parent_assessment") or {}
    assessments = list(primary.get("candidate_assessments") or [])
    leaf_ledger = list(primary.get("canonical_material_leaf_ledger") or [])
    leaves_by_candidate = {}
    for leaf in leaf_ledger:
        leaves_by_candidate.setdefault(
            str(leaf.get("candidate_id") or ""), []
        ).append(leaf)
    terminal_candidates = terminal_summary.get("candidates") or []
    terminal_by_candidate = {
        str(row.get("candidate_id") or ""): row
        for row in terminal_candidates
    }
    expected_ids = [str(row.get("candidate_id") or "") for row in assessments]
    if [str(row.get("candidate_id") or "") for row in terminal_candidates] != expected_ids:
        add_error(errors, "terminal summary candidate scope/order mismatch")
    terminal_insufficient = 0
    for assessment in assessments:
        candidate_id = str(assessment.get("candidate_id") or "")
        terminal_row = terminal_by_candidate.get(candidate_id) or {}
        children = leaves_by_candidate.get(candidate_id) or []
        states = [str(child.get("state") or "") for child in children]
        expected_counts = {
            "supported": states.count("resolved_support"),
            "weakened": states.count("resolved_weakening"),
            "contradicted": states.count("resolved_contradiction"),
            "terminal_evidence_insufficient": states.count(
                "terminal_evidence_insufficient"
            ),
            "pending_automated_action": states.count(
                "pending_automated_action"
            ),
            "technical_blocker": states.count("technical_blocker"),
            "unsupported_claim_capability": states.count(
                "unsupported_claim_capability"
            ),
            "not_applicable": states.count("not_applicable"),
            "total": len(states),
        }
        expected_counts["unresolved"] = sum(
            state not in {
                "resolved_support", "resolved_weakening",
                "resolved_contradiction", "not_applicable",
            }
            for state in states
        )
        terminal_insufficient += expected_counts[
            "terminal_evidence_insufficient"
        ]
        expected_addressed = (
            expected_counts["supported"]
            + expected_counts["weakened"]
            + expected_counts["contradicted"]
        )
        if terminal_row.get("verdict") != assessment.get(
            "score_consistency_verdict"
        ):
            add_error(errors, f"terminal summary verdict mismatch for {candidate_id}")
        if terminal_row.get("score_parent_id") != assessment.get(
            "score_parent_id"
        ):
            add_error(errors, f"terminal summary parent mismatch for {candidate_id}")
        if int(terminal_row.get("addressed_children") or 0) != expected_addressed:
            add_error(errors, f"terminal summary addressed count mismatch for {candidate_id}")
        if int(terminal_row.get("total_children") or 0) != len(children):
            add_error(errors, f"terminal summary child denominator mismatch for {candidate_id}")
        if int(terminal_row.get("applicable_children") or 0) != (
            len(children) - expected_counts["not_applicable"]
        ):
            add_error(errors, f"terminal summary applicable-child denominator mismatch for {candidate_id}")
        if terminal_row.get("child_counts") != expected_counts:
            add_error(errors, f"terminal summary child-state counts mismatch for {candidate_id}")
    if terminal_summary.get("candidate_count") != len(assessments):
        add_error(errors, "terminal summary candidate count mismatch")
    if terminal_insufficient and selected.get("confidence_target_achieved"):
        add_error(
            errors,
            "terminal summary claims target confidence with an insufficient leaf",
        )
    expected_all_target = bool(
        selected.get("confidence_target_achieved")
        and not any(
            str(leaf.get("state") or "") not in {
                "resolved_support", "resolved_weakening",
                "resolved_contradiction",
            }
            for leaf in leaf_ledger
        )
    )
    if selected.get(
        "all_required_leaves_resolved_at_target_confidence"
    ) != expected_all_target:
        add_error(errors, "terminal summary target-confidence completion mismatch")


def verify_finalization_artifacts(
    report_json_path: Path,
    concise_markdown_path: Path,
    full_markdown_path: Path,
    completion_path: Path,
    sidecar_path: Path,
    *,
    strict=False,
):
    """Verify final projections after the scientific verifier has executed."""
    errors = []
    report = read_json(Path(report_json_path))
    completion = read_json(Path(completion_path))
    sidecar = read_json(Path(sidecar_path))
    terminal_summary_path = Path(completion_path).parent / "terminal_summary.json"
    terminal_summary = (
        read_json(terminal_summary_path)
        if terminal_summary_path.exists() else {}
    )
    concise_semantics, concise_text = markdown_artifact_semantics(concise_markdown_path)
    full_semantics, full_text = markdown_artifact_semantics(full_markdown_path)
    if concise_semantics is None:
        add_error(errors, "concise Markdown missing valid artifact_semantics")
    if full_semantics is None:
        add_error(errors, "full Markdown missing valid artifact_semantics")

    report_semantics = {
        field: report.get(field)
        for field in FINALIZATION_SEMANTIC_FIELDS
    }
    completion_semantics = {
        field: completion.get(field)
        for field in FINALIZATION_SEMANTIC_FIELDS
    }
    for field in FINALIZATION_SEMANTIC_FIELDS:
        expected = report_semantics.get(field)
        if completion_semantics.get(field) != expected:
            add_error(errors, f"completion mismatch for {field}")
        if concise_semantics is not None and concise_semantics.get(field) != expected:
            add_error(errors, f"concise Markdown mismatch for {field}")
        if full_semantics is not None and full_semantics.get(field) != expected:
            add_error(errors, f"full Markdown mismatch for {field}")

    strict_expected = bool(report.get("strict_verification_requested"))
    if sidecar.get("strict_requested") != strict_expected:
        add_error(errors, "verification sidecar strict_requested mismatch")
    if sidecar.get("strict_executed") != bool(report.get("strict_verification_executed")):
        add_error(errors, "verification sidecar strict_executed mismatch")
    if sidecar.get("strict_passed") != bool(report.get("strict_verification_passed")):
        add_error(errors, "verification sidecar strict_passed mismatch")
    stored_errors = list(sidecar.get("errors") or [])
    if int(sidecar.get("error_count") or 0) != len(stored_errors):
        add_error(errors, "verification sidecar error_count does not equal stored errors")
    categorized_errors = list(dict.fromkeys([
        *list(sidecar.get("scientific_verifier_errors") or []),
        *list(sidecar.get("finalization_verifier_errors") or []),
    ]))
    if categorized_errors and categorized_errors != stored_errors:
        add_error(errors, "verification sidecar lost scientific or finalization errors")
    if strict_expected and sidecar.get("strict_executed") is not True:
        add_error(errors, "strict verification was requested but not executed")
    if report.get("client_publishable") and not sidecar.get("strict_passed"):
        add_error(errors, "client publication is true without a strict verification pass")
    if (
        "target not achieved" in concise_text.lower()
        or "more research needed" in concise_text.lower()
    ) and report.get("external_validation_achieved"):
        add_error(errors, "concise Markdown says more research is needed while external validation is achieved")
    if report.get("client_publishable") and "not client-publishable" in concise_text.lower():
        add_error(errors, "concise Markdown publication wording contradicts JSON")
    if concise_semantics != full_semantics:
        add_error(errors, "concise and full Markdown semantic envelopes differ")
    if report.get("audit_scope") == "genomic_safety_schema_parent_only":
        verify_terminal_summary_artifact(
            report, completion, terminal_summary, errors
        )
    layout_path = Path(report_json_path).parent.parent / "run_layout.json"
    if layout_path.exists():
        layout = read_json(layout_path)
        duplicate_measurement = layout.get(
            "staging_duplicate_measurement"
        ) or {}
        if (
            report.get("strict_verification_passed") is True
            and int(duplicate_measurement.get("redundant_physical_bytes") or 0)
            > 0
        ):
            add_error(
                errors,
                "successful finalization retained redundant byte-identical staging data",
            )
    if report.get("audit_scope") == "genomic_safety_schema_parent_only":
        if "## Developer/Audit Detail" in concise_text:
            add_error(
                errors,
                "concise genomic-safety Markdown contains developer "
                "accounting",
            )
        if "## Developer/Audit Detail" not in full_text:
            add_error(
                errors,
                "full genomic-safety Markdown lacks developer/audit "
                "detail",
            )
        if concise_text == full_text or len(full_text) <= len(concise_text):
            add_error(
                errors,
                "concise and full genomic-safety Markdown do not have "
                "distinct report semantics",
            )
    transient_reference = re.compile(r"/runs/[^/\s]+/temporary/")
    if any(
        transient_reference.search(text)
        for text in (
            json.dumps(report, ensure_ascii=False),
            json.dumps(completion, ensure_ascii=False),
            json.dumps(sidecar, ensure_ascii=False),
            json.dumps(terminal_summary, ensure_ascii=False),
            concise_text,
            full_text,
        )
    ):
        add_error(errors, "final artifacts reference transient staging paths")

    actual_hashes = {
        "report_json": sha256_file(Path(report_json_path)),
        "concise_markdown": sha256_file(Path(concise_markdown_path)),
        "full_markdown": sha256_file(Path(full_markdown_path)),
    }
    completion_hashes = completion.get("artifact_hashes") or {}
    for field, actual in actual_hashes.items():
        if not completion_hashes.get(field):
            add_error(errors, f"run completion missing {field} artifact hash")
        elif completion_hashes.get(field) != actual:
            add_error(errors, f"run completion {field} artifact hash mismatch")
    if completion_hashes.get("markdown") != actual_hashes["full_markdown"]:
        add_error(errors, "run completion markdown artifact hash mismatch")
    if report.get("audit_scope") == "genomic_safety_schema_parent_only":
        actual_terminal_hash = (
            sha256_file(terminal_summary_path)
            if terminal_summary_path.exists() else None
        )
        if not completion_hashes.get("terminal_summary"):
            add_error(errors, "run completion missing terminal summary artifact hash")
        elif completion_hashes.get("terminal_summary") != actual_terminal_hash:
            add_error(errors, "run completion terminal summary artifact hash mismatch")

    sidecar_hashes = {
        "report_json_sha256": actual_hashes["report_json"],
        "report_markdown_sha256": actual_hashes["concise_markdown"],
        "report_full_markdown_sha256": actual_hashes["full_markdown"],
    }
    for field, actual in sidecar_hashes.items():
        if not sidecar.get(field):
            add_error(errors, f"verification sidecar missing {field}")
        elif sidecar.get(field) != actual:
            add_error(errors, f"verification sidecar {field} mismatch")
    if errors and strict:
        raise AuditIntegrityError("\n".join(errors))
    return errors


def verify(report_json_path: Path, markdown_path: Path, artifacts_dir: Path, strict=False):
    errors = []
    report = read_json(report_json_path)
    markdown_text = markdown_path.read_text(encoding="utf-8")
    verify_required_artifacts(artifacts_dir, errors)
    if errors:
        if strict:
            raise AuditIntegrityError("\n".join(errors))
        return errors

    manifest = read_json(artifacts_dir / "audit_manifest.json")
    search_rows = read_jsonl(artifacts_dir / "search_log.jsonl")
    raw_records = read_jsonl(artifacts_dir / "raw_records.jsonl")
    evidence_links = read_jsonl(artifacts_dir / "evidence_links.jsonl")
    revalidated_evidence_links = read_jsonl(artifacts_dir / "revalidated_evidence_links.jsonl")
    rejected_evidence_links = read_jsonl(artifacts_dir / "rejected_evidence_links.jsonl")
    confidence_trace = read_json(artifacts_dir / "confidence_trace.json")
    confidence_component_trace = read_json(artifacts_dir / "confidence_component_trace.json")
    claim_execution_states = read_json(artifacts_dir / "claim_execution_states.json")
    query_budget_accounting = read_json(artifacts_dir / "query_budget_accounting.json")
    operation_execution_ledger = read_json(artifacts_dir / "operation_execution_ledger.json")
    adaptive_path = artifacts_dir / "adaptive_evidence_allocation.json"
    gain_path = artifacts_dir / "evidence_gain_by_round.json"
    adaptive_evidence_allocation = read_json(adaptive_path) if adaptive_path.exists() else {}
    evidence_gain_by_round = read_json(gain_path) if gain_path.exists() else {}
    ranking_claim_graph = read_json(artifacts_dir / "ranking_claim_graph.json")
    pairwise_relation_audit = read_json(artifacts_dir / "pairwise_relation_audit.json")
    score_provenance_audit = read_json(artifacts_dir / "score_provenance_audit.json")
    ranking_evidence_plan = read_json(artifacts_dir / "ranking_evidence_plan.json")
    claim_reachability = read_json(artifacts_dir / "claim_reachability.json")
    read_jsonl(artifacts_dir / "ranking_iteration_log.jsonl")
    evidence_need_plan = read_json(artifacts_dir / "evidence_need_plan.json")
    runtime_profile = read_json(artifacts_dir / "runtime_profile.json")
    llm_judge_accounting = read_json(artifacts_dir / "llm_judge_accounting.json")
    llm_judge_plan = read_json(artifacts_dir / "llm_judge_plan.json")
    iterative_fetch_trace = read_json(artifacts_dir / "iterative_fetch_trace.json")
    post_fulltext_candidate_trace = read_json(artifacts_dir / "post_fulltext_candidate_trace.json")
    candidate_evidence_flow = read_json(artifacts_dir / "candidate_evidence_flow.json")
    llm_triage_trace = read_json(artifacts_dir / "llm_triage_trace.json")
    planner_decision_trace = read_json(artifacts_dir / "planner_decision_trace.json")
    literature_target_trace = read_json(artifacts_dir / "literature_target_trace.json")
    manual_review_decision_trace = read_json(artifacts_dir / "manual_review_decision_trace.json")
    claim_measurement_contract = read_json(artifacts_dir / "claim_measurement_contract.json")
    confidence_delta_trace = read_json(artifacts_dir / "confidence_delta_trace.json")
    agent_self_assessment_trace = read_json(artifacts_dir / "agent_self_assessment_trace.json")
    candidate_identity_contract = read_json(artifacts_dir / "candidate_identity_contract.json")
    pairwise_schedule = read_json(artifacts_dir / "pairwise_schedule.json")

    verify_manifest(
        manifest,
        report,
        report_json_path,
        markdown_path,
        artifacts_dir,
        errors,
    )
    verify_canonical_run_state(report, report_json_path, markdown_path, artifacts_dir, errors)
    verify_metrics(report, search_rows, raw_records, evidence_links, errors)
    verify_short_descriptions(report, report_json_path.parent, errors)
    verify_candidate_evidence_flow(candidate_evidence_flow, report, markdown_text, errors)
    verify_consumed_evidence_judgments(report, errors)
    verify_canonical_evidence_link_reconciliation(
        report, evidence_links, errors
    )
    verify_genomic_safety_scope(report, markdown_text, errors)
    verify_client_path_sanitization(report, markdown_text, errors)
    verify_screen_cache_contract(report, errors)
    verify_candidate_score_consistency(report, errors)
    verify_score_leaf_publication_gate(report, errors)
    verify_final_leaf_projection_consistency(report, errors)
    verify_evidence_reason_scope(report, errors)
    verify_status_and_trace(report, confidence_trace, errors)
    verify_confidence_component_trace(confidence_component_trace, report, errors)
    verify_claim_execution_states(claim_execution_states, report, markdown_text, errors)
    verify_query_budget_accounting(query_budget_accounting, report, errors)
    verify_typed_score_leaf_lineage(report, errors)
    verify_external_validation_separation(report, errors)
    verify_semantic_claim_contracts(report, errors)
    verify_schema_claim_capability_contracts(report, errors)
    verify_evidence_need_plan(evidence_need_plan, errors, query_budget_accounting)
    verify_operation_execution_ledger(operation_execution_ledger, report, markdown_text, errors)
    verify_evidence_links(evidence_links, confidence_trace, errors)
    verify_revalidated_evidence_links(revalidated_evidence_links, errors)
    verify_rejected_evidence_links(rejected_evidence_links, errors)
    verify_absence_trace_policy(confidence_trace, errors)
    verify_duplicates(report, raw_records, evidence_links, errors)
    verify_markdown(report, markdown_text, errors)
    verify_llm_provenance(report, evidence_links, errors)
    verify_proof_row_effect_fields(report, markdown_text, errors)
    verify_literature_proof_quality(report, markdown_text, errors)
    verify_soft_ties(relation_ledger(report), errors)
    verify_pairwise_matrix(report, errors)
    verify_candidate_identity_contract(candidate_identity_contract, report, errors)
    verify_pairwise_schedule(pairwise_schedule, relation_ledger(report), errors)
    if "PairwiseRelationClaim" not in set(ranking_claim_graph.get("main_objects", [])):
        add_error(errors, "ranking_claim_graph.json missing PairwiseRelationClaim object model")
    if not is_ranking_reliability_runtime_profile(runtime_profile):
        add_error(errors, "runtime_profile.json does not describe the ranking-reliability profile")
    verify_execution_policy(report_json_path, report, runtime_profile, errors)
    verify_pairwise_relation_audit(pairwise_relation_audit, confidence_trace, errors)
    verify_ranking_evidence_plan(ranking_evidence_plan, errors)
    verify_claim_reachability(claim_reachability, confidence_trace, errors)
    verify_score_provenance_policy(score_provenance_audit, errors)
    verify_proposed_score_audit(report.get("proposed_score_audit"), artifacts_dir, errors)
    verify_llm_evidence_consumption(report_json_path.parent, errors)
    verify_runtime_profile(runtime_profile, summary(report), errors)
    verify_runtime_route_ledger(report_json_path, errors)
    verify_llm_judge_accounting(llm_judge_accounting, summary(report), errors)
    verify_llm_judge_plan(llm_judge_plan, summary(report), errors)
    verify_iterative_fetch_trace(iterative_fetch_trace, summary(report), report, errors)
    if adaptive_evidence_allocation or report.get("adaptive_evidence_allocation"):
        verify_adaptive_evidence_allocation(
            adaptive_evidence_allocation,
            evidence_gain_by_round,
            iterative_fetch_trace,
            post_fulltext_candidate_trace,
            report,
            errors,
        )
    verify_post_fulltext_candidate_trace(post_fulltext_candidate_trace, report, errors)
    verify_routing_integrity(report, post_fulltext_candidate_trace, candidate_identity_contract, errors)
    verify_llm_triage_trace(llm_triage_trace, report, markdown_text, errors)
    verify_unsupported_claim_routes(report, markdown_text, errors)
    verify_planner_decision_trace(planner_decision_trace, summary(report), errors, report=report)
    verify_literature_target_trace(literature_target_trace, report, errors)
    verify_fresh_record_fate(report, errors)
    verify_claim_measurement_contracts(claim_measurement_contract, report, errors)
    verify_confidence_delta_trace(confidence_delta_trace, report, errors)
    verify_agent_self_assessment_trace(agent_self_assessment_trace, report, errors)
    verify_manual_review_decision_trace(manual_review_decision_trace, report, errors)
    verify_markdown_ranking_strength(report, markdown_text, pairwise_relation_audit, errors)
    verify_user_test_summary(report, markdown_text, errors)

    if errors and strict:
        raise AuditIntegrityError("\n".join(errors))
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Strictly verify ranking/evidence-audit report integrity from machine-readable artifacts.")
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--markdown", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    report_json_path = Path(args.report_json)
    markdown_path = Path(args.markdown)
    artifacts_dir = Path(args.artifacts_dir)
    runtime_profile_path = artifacts_dir / "runtime_profile.json"

    def print_verified_paths(stream=sys.stdout):
        print(f"report_json: {report_json_path}", file=stream)
        print(f"markdown: {markdown_path}", file=stream)
        print(f"runtime_profile: {runtime_profile_path}", file=stream)
        print(f"artifacts_dir: {artifacts_dir}", file=stream)

    try:
        errors = verify(report_json_path, markdown_path, artifacts_dir, strict=args.strict)
        report_dir = report_json_path.parent
        completion_path = report_dir / "run_completion.json"
        terminal_summary_path = report_dir / "terminal_summary.json"
        full_markdown_path = report_dir / "ranking_validation_report_full.md"
        sidecar_candidates = [
            report_dir / "audit_integrity_verification.json",
            report_dir.parent / "verification" / "audit_integrity_verification.json",
        ]
        sidecar_path = next(
            (path for path in sidecar_candidates if path.exists()), None
        )
        if (
            terminal_summary_path.exists()
            and completion_path.exists()
            and full_markdown_path.exists()
            and sidecar_path is not None
        ):
            errors.extend(verify_finalization_artifacts(
                report_json_path,
                report_dir / "ranking_validation_report.md",
                full_markdown_path,
                completion_path,
                sidecar_path,
                strict=False,
            ))
        errors = list(dict.fromkeys(errors))
        if errors and args.strict:
            raise AuditIntegrityError("\n".join(errors))
    except AuditIntegrityError as exc:
        print("AUDIT INTEGRITY FAILED", file=sys.stderr)
        print_verified_paths(stream=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 1
    if errors:
        print("AUDIT INTEGRITY FAILED")
        print_verified_paths()
        for error in errors:
            print(f"- {error}")
        return 1
    print("AUDIT INTEGRITY PASSED")
    print_verified_paths()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
