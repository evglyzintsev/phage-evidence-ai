import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_confidence_component_trace(report):
    rows = []

    def visit(value, path="$"):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if "confidence" in str(key).lower() and isinstance(child, (int, float)) and not isinstance(child, bool):
                    rows.append({
                        "json_path": child_path,
                        "confidence_field": key,
                        "input_components": {"source_value": child},
                        "evidence_inputs": {"evidence_ids": [], "direct_evidence_present": False},
                        "provenance_inputs": {"source_artifact": "report.json", "json_path": child_path},
                        "weights": {"source_value": 1.0},
                        "caps": {"minimum": 0.0, "maximum": 1.0},
                        "penalties": [],
                        "uncertainty": {"unknown_inputs_remain_unknown": True},
                        "formula": "final = min(maximum_cap, max(minimum_cap, source_value))",
                        "final_value": float(child),
                        "explicit_reason": "test fixture confidence field",
                        "reason_for_final_value": "test fixture confidence field",
                        "arithmetic_trace": {
                            "uncapped_value": float(child),
                            "penalty_total": 0.0,
                            "cap_minimum": 0.0,
                            "cap_maximum": 1.0,
                            "reconstructed_final_value": float(child),
                            "reconstruction_rule": "min(cap_maximum, max(cap_minimum, uncapped_value - penalty_total))",
                        },
                    })
                visit(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(report)
    return {
        "artifact_version": "test",
        "policy": "test",
        "confidence_values": rows,
        "traced_confidence_value_count": len(rows),
    }


def base_operation_execution_ledger():
    def row(operation_id, requested=False, planned=False, executed=False, succeeded=False, achieved=False, skipped_reason="not_requested", actuals=None):
        return {
            "operation_id": operation_id,
            "requested": requested,
            "planned": planned,
            "executed": executed,
            "succeeded": succeeded,
            "achieved_target": achieved,
            "skipped_reason": None if executed else skipped_reason,
            "failure_reason": None,
            "actuals": actuals or {},
        }

    return {
        "artifact_version": "test",
        "policy": "requested, planned, executed, succeeded, and achieved_target are independent observed states",
        "operations": [
            row("ranking_critical_fetch"),
            row("literature_90"),
            row("structured_provenance_audit", requested=True, skipped_reason="no_provenance_claims"),
            row("pairwise_audit", requested=True, skipped_reason="no_pairwise_relations"),
            row("llm_finalist_judge"),
            row("llm_borderline_triage"),
            row("llm_query_replanner"),
            row("rag_retrieval"),
            row("strict_verification"),
            row("report_generation", requested=True, planned=True, executed=True, succeeded=True, achieved=False, actuals={"report_valid": False, "client_ready": False}),
        ],
    }


def base_claim_route_objects():
    return {
        "literature": {
            "route_name": "literature",
            "requested": True,
            "planned": True,
            "executed": True,
            "succeeded": True,
            "target_achieved": False,
            "terminal_state": "exhausted",
            "stop_reason": "research_grade_reached_customer_grade_pending",
            "evidence_ids": ["r1"],
        },
        "provenance": {
            "route_name": "provenance",
            "requested": False,
            "planned": False,
            "executed": False,
            "succeeded": False,
            "target_achieved": False,
            "terminal_state": "not_planned",
            "stop_reason": None,
            "evidence_ids": [],
        },
        "pairwise": {
            "route_name": "pairwise",
            "requested": False,
            "planned": False,
            "executed": False,
            "succeeded": False,
            "target_achieved": False,
            "terminal_state": "not_planned",
            "stop_reason": None,
            "evidence_ids": [],
        },
    }


def base_report():
    return {
        # The production report always carries a candidate-level acquisition
        # flow.  This fixture has no ranked candidates, so its valid baseline
        # is an empty, report/artifact-consistent flow.
        "candidate_evidence_flow": [],
        "evidence_improvement_run_summary": {
            "mode": "research",
            "total_runtime_seconds": 2.0,
            "evidence_improvement_runtime_seconds": 1.0,
            "claims_targeted": 1,
            "claims_skipped": 0,
            "claims_already_above_research_target": 1,
            "claims_newly_improved_to_research_target": 0,
            "claims_newly_improved_to_customer_target": 0,
            "claims_exhausted": 1,
            "claims_failed": 0,
            "queries_attempted": 1,
            "max_queries_per_iteration": 2,
            "query_budget_definition": "max_queries_per_iteration is the total number of logical query pairs per claim per iteration. Each logical query may make at most one Europe PMC call and one PubMed call.",
            "query_iterations": 1,
            "total_logical_queries": 1,
            "total_backend_calls": 1,
            "logical_queries_generated": 1,
            "backend_requests_executed": 1,
            "unique_query_variants": 1,
            "duplicate_query_variants": 0,
            "poor_recall_warning": {"triggered": False, "backend_requests_executed": 1, "unique_records": 1, "identity_survivors": 1, "inspection_targets": []},
            "claim_execution_state_counts": {"attempted": 0, "exhausted": 1, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
            "claim_route_state_counts": {
                "literature_state": {"attempted": 0, "exhausted": 1, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
                "provenance_state": {"attempted": 0, "exhausted": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
                "pairwise_state": {"attempted": 0, "exhausted": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
            },
            "attempted_claim_ids": ["T7_HOST_EVIDENCE"],
            "queries_loaded_or_reused": 0,
            "records_found": 1,
            "records_accepted": 1,
            "records_loaded_reused": 1,
            "records_revalidated": 1,
            "records_renderable_main": 1,
            "records_rejected_or_context": 0,
            "records_attached_to_claims": 1,
            "claim_links_total": 1,
            "claim_links_renderable_main": 1,
            "claim_links_rejected_or_context": 0,
            "main_proof_rows_rendered": 1,
            "appendix_rows_rendered": 0,
            "missing_evidence_request_rows_rendered": 0,
            "llm_calls": 0,
            "cache_hits": 0,
            "llm_live_call_budget_total": 0,
            "llm_live_calls_planned": 0,
            "llm_live_calls_attempted": 0,
            "llm_live_calls_succeeded": 0,
            "llm_live_calls_failed": 0,
            "llm_live_calls_skipped": 0,
            "llm_live_call_budget_unused": 0,
            "llm_no_live_call_reason": None,
            "llm_timeout_count": 0,
            "llm_judge_cache_hits": 0,
            "llm_judge_cache_misses": 0,
            "llm_judgments_reused": 0,
            "llm_judgments_created": 0,
            "llm_judgments_total_used": 0,
            "llm_skip_reasons": [],
            "llm_skip_reason_counts": {},
            "finalist_evidence_not_judged_reason": None,
            "llm_calls_attempted": 0,
            "llm_calls_skipped": 0,
            "literature_target_confidence": 0.9,
            "literature_target_attempted": False,
            "literature_target_skip_reason": "no_literature_targetable_ranking_critical_gap",
            "optional_host_therapy_literature_target_requires": "--include-optional-separator-evidence",
            "literature_90_attempted_claims": 0,
            "literature_90_achieved_claims": 0,
            "literature_90_failed_claims": 0,
            "literature_90_skipped_provenance_only_claims": 0,
            "literature_90_skipped_fast_mode_claims": 1,
            "rag_requested_by_cli": False,
            "rag_requested": False,
            "rag_enabled_effective": False,
            "rag_used_this_run": False,
            "rag_skip_reason": "not_requested",
            "unique_finalist_evidence_count": 0,
            "finalist_evidence_items_with_judgment": 0,
            "claim_evidence_judgment_link_count": 0,
        },
        "evidence_improvement_ledger": [
            {
                "claim_id": "T7_HOST_EVIDENCE",
                "target_confidence": 0.9,
                "confidence_before_improvement": 0.75,
                "confidence_after_improvement": 0.75,
                "confidence_gain": 0.0,
                "improvement_status": "attempted_exhausted",
                "queries_attempted": [{
                    "query_id": "q1",
                    "query": "T7 host range",
                    "source": "PubMed",
                    "query_hash": "logical-q1",
                    "query_iteration": 1,
                }],
                "why_target_not_reached": [],
                "current_confidence": 0.75,
                "missing_evidence_route": "literature_iterative_fetch",
                "search_or_audit_attempted": True,
                "search_attempted": True,
                "audit_attempted": True,
                "query_trace_ids": ["query-t7-host"],
                "claim_execution_state": "exhausted",
                "claim_route_state": {"literature_state": "exhausted", "provenance_state": "not_planned", "pairwise_state": "not_planned"},
                "routes": base_claim_route_objects(),
                "execution_attempted": True,
                "skipped": False,
                "why_not_supported": "direct exact evidence is below the customer-grade target",
                "next_search_action": "run_refined_exact_candidate_domain_search",
                "stopping_reason": "research_grade_reached_customer_grade_pending",
                "final_state": "direct_evidence_found",
                "more_fetching_can_help": True,
                "more_fetching_allowed_by_current_budget": True,
                "can_confidence_be_improved_by_more_fetching": True,
                "logical_queries_generated": 1,
                "backend_requests_executed": 1,
                "records_returned": 1,
                "unique_records": 1,
                "identity_survivors": 1,
                "domain_survivors": 1,
                "directness_survivors": 1,
                "finalists": 1,
                "query_refinements": 0,
            }
        ],
        "unsupported_claim_routes": [
            {
                "claim_id": "T7_HOST_EVIDENCE",
                "current_confidence": 0.75,
                "target_confidence": 0.9,
                "missing_evidence_route": "literature_iterative_fetch",
                "search_or_audit_attempted": True,
                "search_attempted": True,
                "audit_attempted": True,
                "query_trace_ids": ["query-t7-host"],
                "claim_execution_state": "exhausted",
                "claim_route_state": {"literature_state": "exhausted", "provenance_state": "not_planned", "pairwise_state": "not_planned"},
                "routes": base_claim_route_objects(),
                "execution_attempted": True,
                "skipped": False,
                "why_not_supported": "direct exact evidence is below the customer-grade target",
                "next_search_action": "run_refined_exact_candidate_domain_search",
                "stopping_reason": "research_grade_reached_customer_grade_pending",
                "final_state": "direct_evidence_found",
                "more_fetching_can_help": True,
                "more_fetching_allowed_by_current_budget": True,
                "can_confidence_be_improved_by_more_fetching": True,
                "logical_queries_generated": 1,
                "backend_requests_executed": 1,
                "records_returned": 1,
                "unique_records": 1,
                "identity_survivors": 1,
                "domain_survivors": 1,
                "directness_survivors": 1,
                "finalists": 1,
                "query_refinements": 0,
            }
        ],
        "ranking_relation_evidence_ledger": [
            {
                "relation": "T7 vs Phi29",
                "confidence_in_soft_tie": 0.7,
                "separator_sources_checked": ["score_json"],
                "separator_query_set": ["T7 Phi29 host range"],
                "pairwise_search_attempted": True,
                "pairwise_audit_attempted": True,
                "query_trace_ids": ["query-t7-phi29"],
                "separator_query_trace": [{"query_id": "query-t7-phi29", "query": "T7 Phi29 host range"}],
                "separator_claims_checked": ["host_relevance"],
                "negative_result_evidence": ["bounded search found no validated separator"],
            }
        ],
        "literature_database_proof_rows": [
            {
                "claim_id": "T7_HOST_EVIDENCE",
                "claim": "T7 host evidence",
                "claim_tested_against": "T7 host evidence",
                "why_retrieved": "targeted host-range evidence request",
                "claim_type": "host_evidence",
                "candidate_name": "T7",
                "source_candidate_name": "T7",
                "validated_alias": "T7",
                "verdict": "supported",
                "source": "T7 host range evidence",
                "source_title": "T7 host range evidence",
                "pmid": "1",
                "doi": "10.1/t7",
                "pmid_or_doi": "1",
                "accession": "NC_001604",
                "publication_year": "2020",
                "year": "2020",
                "evidence_type": "sample-specific evidence",
                "source_type": "abstract_or_metadata_text",
                "source_quality_tier": "primary_exact_database_accession",
                "snippet_source_type": "database_record",
                "proof_strength": "strong",
                "full_text_review_required": False,
                "snippet_or_finding": "T7 exact host range evidence.",
                "why_it_supports_weakens_or_contradicts": "Direct exact-candidate host evidence supports the checked claim.",
                "confidence_in_literature_verdict": 0.9,
                "confidence_effect": 0.0,
                "confidence_delta": 0.0,
                "effect_direction": "supports",
                "status_effect": "none",
                "manual_review_triggered": False,
                "accession_match": True,
                "genome_hash_match": False,
                "host_match": True,
                "identity_basis": "exact_candidate_accession",
                "identity_confidence": 0.95,
                "identity_confidence_cap": 0.95,
                "candidate_identity_tier": "exact_natural_candidate",
                "identity_match": "exact_natural_candidate",
                "identity_result": "confirmed_accession_or_genome",
                "identity_limitations": "Matched by candidate accession; still requires claim-domain review.",
                "identity_precision": "exact_candidate",
                "claim_relevance": "direct",
                "claim_directness": "direct",
                "directness_result": "direct",
                "paper_json_route": "supports_score_claim",
                "evidence_domain": "host_range",
                "exact_claim_domain_match": True,
                "domain_match": True,
                "domain_result": "matched_required_domain",
                "proof_strength_result": "strong",
                "final_route": "finalist",
                "exact_rejection_reason": None,
                "strict_evidence_validated": True,
                "evidence_rejection_reasons": [],
            }
        ],
        "literature_evidence_coverage_matrix": [
            {
                "candidate": "T7",
                "domain": "host evidence",
                "direct_exact_candidate_supporting_sources": 1,
                "direct_exact_candidate_weakening_sources": 0,
                "direct_exact_candidate_contradicting_sources": 0,
                "direct_exact_candidate_manual_review_sources": 0,
                "context_only_sources": 0,
                "rejected_wrong_domain_sources": 0,
                "supported_direct_claims": 1,
                "partially_supported_claims": 0,
                "weakened_claims": 0,
                "contradicted_claims": 0,
                "manual_review_claims": 0,
                "context_only_claims": 0,
                "not_validated_claims": 0,
                "strongest_source_quality_tier": "primary_exact_database_accession",
                "proof_strength": "strong",
                "remaining_gap": "none",
            }
        ],
        "ranking_validation": {
            "exact_reported_ranking_validated": False,
            "soft_tie_groups": [],
        },
        "pairwise_ranking_matrix": [],
        "claim_execution_states": {
            "state_version": "test",
            "allowed_states": ["attempted", "exhausted", "not_planned", "planned", "skipped", "succeeded"],
            "attempted_state_set": ["attempted", "succeeded", "exhausted"],
            "route_state_fields": ["literature_state", "provenance_state", "pairwise_state"],
            "claims": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_execution_state": "exhausted",
                "claim_route_state": {"literature_state": "exhausted", "provenance_state": "not_planned", "pairwise_state": "not_planned"},
                "routes": base_claim_route_objects(),
                "execution_attempted": True,
                "search_attempted": True,
                "audit_attempted": True,
                "skipped": False,
                "reason": "research_grade_reached_customer_grade_pending",
                "stopping_reason": "research_grade_reached_customer_grade_pending",
                "current_confidence": 0.75,
                "target_confidence": 0.9,
            }],
            "counts": {"attempted": 0, "exhausted": 1, "failed": 0, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
            "route_state_counts": {
                "literature_state": {"attempted": 0, "exhausted": 1, "failed": 0, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
                "provenance_state": {"attempted": 0, "exhausted": 0, "failed": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
                "pairwise_state": {"attempted": 0, "exhausted": 0, "failed": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
            },
            "unique_attempted_claim_ids": ["T7_HOST_EVIDENCE"],
            "unique_attempted_pairwise_claim_ids": [],
        },
        "query_budget_accounting": {
            "artifact_version": "test",
            "budget_definition": "max_queries_per_iteration is the total number of logical query pairs per claim per iteration. Each logical query may make at most one Europe PMC call and one PubMed call.",
            "max_logical_queries_per_claim_per_iteration": 2,
            "max_backend_calls_per_logical_query": 2,
            "iterations": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "iteration_number": 1,
                "logical_query_ids": ["logical-q1"],
                "logical_queries": ["T7 host range"],
                "logical_query_count": 1,
                "backend_call_ids": ["q1"],
                "backend_call_count": 1,
                "backend_requests": [{"backend_call_id": "q1", "logical_query_id": "logical-q1", "backend": "PubMed"}],
                "max_logical_queries_per_claim_per_iteration": 2,
                "max_backend_calls_per_claim_per_iteration": 4,
                "within_budget": True,
            }],
            "total_iterations": 1,
            "total_logical_queries": 1,
            "total_backend_calls": 1,
            "logical_queries_generated": 1,
            "backend_requests_executed": 1,
            "unique_query_variants": 1,
            "duplicate_query_variants": 0,
            "poor_recall_warning": {"triggered": False, "backend_requests_executed": 1, "unique_records": 1, "identity_survivors": 1, "inspection_targets": []},
            "budget_violation_count": 0,
        },
        "operation_execution_ledger": base_operation_execution_ledger(),
        "candidate_identity_contract": {
            "artifact_version": "test",
            "identity_tiers": [
                "exact_natural_candidate",
                "exact_engineered_derivative",
                "validated_alias",
                "related_phage",
                "host_bacterium",
                "tool_or_component",
                "unresolved_identity",
            ],
            "policy": "test",
            "candidates": [{
                "candidate": "T7",
                "input_name": "T7",
                "canonical_name": "T7",
                "aliases": ["T7", "bacteriophage T7"],
                "accession": None,
                "accessions": [],
                "canonical_strain": None,
                "canonical_host": None,
                "host_metadata": {"hosts": [], "strains": [], "canonical_host": None, "canonical_strain": None},
                "input_identity_precision": "exact_canonical_name",
                "input_identity_tier": "validated_alias",
                "identity_evidence_available": {"input_name": True, "accession": False},
                "accession_required_for_every_paper": False,
                "exact_canonical_name_route": "direct_candidate_or_manual_review",
                "exact_canonical_name_confidence_cap": 0.72,
                "engineered_or_recombinant_route": "derivative_evidence_manual_review",
                "engineered_or_recombinant_confidence_cap": 0.60,
            }],
        },
        "routing_integrity": {
            "status": "passed",
            "passed": True,
            "domain_identity_invariants_passed": True,
            "selected_candidate_terminal_trace_complete": True,
            "domain_contradictions": [],
            "missing_candidate_contracts": [],
            "selected_for_pdf_count": 0,
            "terminal_trace_count": 0,
            "incomplete_terminal_trace_ids": [],
            "failures": [],
            "soft_tie_confidence_cap": 0.85,
        },
        "user_test_summary": {
            "exact_ranking_trust_level": "not_trusted_exact_order",
            "exact_order_trust_level": "not_trusted_exact_order",
            "corrected_interpretation_trust_level": "research_grade_provisional",
            "manual_review_present": False,
            "manual_review_scope": "none",
            "pairwise_relation_contradicted": False,
            "direct_contradiction_found": False,
            "direct_contradiction_status": "no_direct_contradiction_found",
            "plain_language_verdict": "The exact DELFI row order is not validated by the current artifacts.",
            "corrected_ranking_interpretation": "No justified exact ordering was established.",
            "whole_ranking_reliability": {},
            "exact_order_validated": False,
            "soft_tie_groups": [],
            "pairwise_user_conclusions": [],
            "candidate_literature_summary": [],
            "candidate_score_validity_summary": [],
            "excluded_candidate_summary": [],
            "manual_review_summary": [],
            "ranking_critical_next_evidence": [],
            "tester_action_checklist": ["Do not rely on exact row order inside a soft-tie group."],
            "red_flags": [
                {
                    "flag": "exact_order_not_validated",
                    "message": "DELFI's exact row order should not be interpreted as a biological ranking.",
                }
            ],
            "confidence_legend": {
                ">=0.90": "customer-grade / strong",
                "0.75-0.89": "research-grade provisional",
                "0.50-0.74": "weak/partial",
                "<0.50": "not reliable / insufficient",
                "caution": "A high literature-verdict confidence does not automatically mean the DELFI score or product readiness is customer-grade.",
            },
        },
        "why_not_customer_grade": {
            "status": "not_customer_grade",
            "reason_count": 1,
            "reasons": [
                {
                    "reason_code": "exact_order_not_validated",
                    "explanation": "The exact DELFI row order is not validated for the audited ranking-critical pairs.",
                    "next_action": "Treat same-tier candidates without direct separator evidence as a soft tie.",
                }
            ],
        },
    }


def base_markdown():
    return """# Ranking Validation Report

## Executive Ranking Verdict

- **Operational ranking interpretation:** unresolved-order group.
- **Customer-facing interpretation:** No justified exact ordering was established. Treat the candidates as an unresolved-order operational group; this does not establish biological equivalence.

## Honesty-First Status

- **Known:** reported score fields and artifact hashes.
- **Inferred:** unresolved-order operational grouping, not biological equivalence.
- **Unknown:** exact order and biological equivalence.
- **Executed:** report_generation.
- **Requested but not executed:** structured_provenance_audit (no_provenance_claims).
- **Failed operations:** none.
- **Requested targets not achieved:** structured_provenance_audit, report_generation.
- **Missing evidence/actions:** provide raw provenance.
- **Could more literature searching help:** no under the current route policy/budget.
- **Requires external assay or raw provenance:** T7_HOST_EVIDENCE.

## User/Test Summary

> Warning: DELFI's exact row order should not be interpreted as a biological ranking.

- **Exact DELFI row order:** not_trusted_exact_order. The exact DELFI row order is not validated by the current artifacts.
- **Corrected interpretation trust:** research_grade_provisional
- **Manual review:** none - none
- **Direct contradiction status:** No direct contradiction found
- **Pairwise relation contradicted:** false

## Why this is not customer-grade

| Reason | Explanation | Next action |
|---|---|---|
| exact_order_not_validated | The exact DELFI row order is not validated for the audited ranking-critical pairs. | Treat same-tier candidates without direct separator evidence as a soft tie. |

## Literature / Evidence Coverage Matrix

| Candidate | Domain | Direct support | Direct weakening | Direct contradiction | Manual review | Context-only | Rejected/wrong-domain | Strongest source tier | Proof strength | Remaining gap |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| T7 | host evidence | 1 | 0 | 0 | 0 | 0 | 0 | primary_exact_database_accession | strong | none |

## Evidence Improvement Run Summary

| Metric | Value |
|---|---:|
| Mode | research |
| Total runtime | 2.000 |
| Evidence-improvement runtime | 1.000 |
| Claims targeted | 1 |
| Claims skipped | 0 |
| Claims already above research target | 1 |
| Claims newly improved to research target | 0 |
| Claims newly improved to customer target | 0 |
| Claims exhausted | 1 |
| Queries attempted | 1 |
| LLM skip reasons |  |
| LLM skip reason counts | {} |
| Finalist evidence not judged reason | None |
| Records found | 1 |
| Records loaded/reused | 1 |
| Records revalidated | 1 |
| Records renderable in main tables | 1 |
| Records rejected or context-only | 0 |
| Evidence-to-claim links total | 1 |
| Evidence-to-claim links renderable | 1 |
| Evidence-to-claim links rejected/context | 0 |
| Main proof rows rendered | 1 |
| Appendix rows rendered | 0 |

LLM final judging was skipped because no finalist evidence existed.

No borderline directness candidates required LLM triage.

## Active Evidence Routes

| Claim | Execution state | Literature state | Provenance state | Pairwise state | Current | Target | Route | Search attempted | Audit attempted | Why target not reached | Next action | Stopping reason | More fetching can help |
|---|---|---|---|---|---:|---:|---|---|---|---|---|---|---|
| T7_HOST_EVIDENCE | exhausted | exhausted | not_planned | not_planned | 0.75 | 0.90 | literature_iterative_fetch | true | true | direct exact evidence is below the customer-grade target | run_refined_exact_candidate_domain_search | research_grade_reached_customer_grade_pending | true |

## Claim Search Execution

| Claim | Logical queries generated | Backend requests executed | Records returned | Unique current-search records | Loaded records audited | Identity survivors | Domain survivors | Directness survivors | Finalists | Query refinements | Bounded search completed | Stopping reason |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| T7_HOST_EVIDENCE | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | false | research_grade_reached_customer_grade_pending |

## Appendix: Rejected or Context-Only Evidence

- No section-level rejected or context-only evidence rows were generated.

    """


def base_artifacts():
    return {
        "search_log": [
            {
                "query_id": "q1",
                "claim_id": "T7_HOST_EVIDENCE",
                "query": "T7 host range",
                "database": "PubMed",
                "timestamp": "2026-07-08T00:00:00+00:00",
                "elapsed_seconds": 1.0,
                "cache_hit": False,
                "returned_record_count": 1,
                "status": "resolved",
            }
        ],
        "raw_records": [
            {
                "record_id": "r1",
                "query_id": "q1",
                "source_database": "PubMed",
                "title": "T7 host range evidence",
                "pmid": "1",
                "doi": "10.1/t7",
                "accession": "NC_001604",
                "url": "https://example.test/t7",
                "publication_year": "2020",
                "raw_abstract_or_fulltext_snippet": "T7 exact host range evidence.",
                "source_hash": "h1",
                "fetch_status": "attached",
            }
        ],
        "evidence_links": [
            {
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_type": "host_evidence",
                "record_id": "r1",
                "candidate": "T7",
                "exact_evidence_text": "T7 exact host range evidence.",
                "character_offsets": [0, 29],
                "identity_tier": "exact_candidate_accession",
                "identity_match": "exact_natural_candidate",
                "claim_relevance": "direct",
                "claim_directness": "direct",
                "evidence_domain": "host_range",
                "domain_match": True,
                "proof_strength": "strong",
                "verdict": "supports",
                "confidence_in_literature_verdict": 0.9,
                "confidence_contribution": 0.0,
                "reason_code": "deterministic_host_rule",
                "sample_specific": True,
                "customer_grade_claim": False,
                "deterministic_rule_provenance": "test_rule",
                "verdict_source": "deterministic_rule",
            }
        ],
        "revalidated_evidence_links": [
            {
                "evidence_id": "rv1",
                "source_id": "r1",
                "candidate": "T7",
                "pair": None,
                "claim_id": "T7_HOST_EVIDENCE",
                "attempted_section": "T7 host evidence",
                "claim_type": "host_evidence",
                "claim_domain": "host_evidence",
                "evidence_domain": "host_range",
                "section_domain": "host_evidence",
                "identity_tier": "exact_candidate_accession",
                "identity_match": "exact_natural_candidate",
                "claim_relevance": "direct",
                "claim_directness": "direct",
                "domain_match": True,
                "proof_strength": "strong",
                "evidence_role": "claim_evidence",
                "verdict": "supports",
                "confidence_effect": 0.0,
                "confidence_delta": 0.0,
                "effect_direction": "supports",
                "status_effect": "none",
                "manual_review_triggered": False,
                "is_ranking_critical": False,
                "is_direct_separator": False,
                "is_context_only": False,
                "is_tool_component": False,
                "renderable_in_main_table": True,
                "rejection_reason": None,
                "created_by_stage": "test",
                "validated_by_stage": "test",
            }
        ],
        "rejected_evidence_links": [],
        "confidence_trace": {
            "trace_version": "test",
            "confidence_values": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "formula": "after = min(cap, before + contributions)",
                    "inputs_used": {"evidence_contributions": []},
                    "caps_applied": {"max_confidence": 1.0},
                    "cap_reasons": [],
                    "before_value": 0.75,
                    "after_value": 0.75,
                    "already_above_threshold": True,
                    "newly_improved": False,
                }
            ],
            "genome_screening_provenance": {},
        },
        "claim_execution_states": {
            "state_version": "test",
            "allowed_states": ["attempted", "exhausted", "not_planned", "planned", "skipped", "succeeded"],
            "attempted_state_set": ["attempted", "succeeded", "exhausted"],
            "route_state_fields": ["literature_state", "provenance_state", "pairwise_state"],
            "claims": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "claim_execution_state": "exhausted",
                "claim_route_state": {"literature_state": "exhausted", "provenance_state": "not_planned", "pairwise_state": "not_planned"},
                "routes": base_claim_route_objects(),
                "execution_attempted": True,
                "search_attempted": True,
                "audit_attempted": True,
                "skipped": False,
                "reason": "research_grade_reached_customer_grade_pending",
                "stopping_reason": "research_grade_reached_customer_grade_pending",
                "current_confidence": 0.75,
                "target_confidence": 0.9,
            }],
            "counts": {"attempted": 0, "exhausted": 1, "failed": 0, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
            "route_state_counts": {
                "literature_state": {"attempted": 0, "exhausted": 1, "failed": 0, "not_planned": 0, "planned": 0, "skipped": 0, "succeeded": 0},
                "provenance_state": {"attempted": 0, "exhausted": 0, "failed": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
                "pairwise_state": {"attempted": 0, "exhausted": 0, "failed": 0, "not_planned": 1, "planned": 0, "skipped": 0, "succeeded": 0},
            },
            "unique_attempted_claim_ids": ["T7_HOST_EVIDENCE"],
            "unique_attempted_pairwise_claim_ids": [],
        },
        "query_budget_accounting": {
            "artifact_version": "test",
            "budget_definition": "max_queries_per_iteration is the total number of logical query pairs per claim per iteration. Each logical query may make at most one Europe PMC call and one PubMed call.",
            "max_logical_queries_per_claim_per_iteration": 2,
            "max_backend_calls_per_logical_query": 2,
            "iterations": [{
                "claim_id": "T7_HOST_EVIDENCE",
                "iteration_number": 1,
                "logical_query_ids": ["logical-q1"],
                "logical_queries": ["T7 host range"],
                "logical_query_count": 1,
                "backend_call_ids": ["q1"],
                "backend_call_count": 1,
                "backend_requests": [{"backend_call_id": "q1", "logical_query_id": "logical-q1", "backend": "PubMed"}],
                "max_logical_queries_per_claim_per_iteration": 2,
                "max_backend_calls_per_claim_per_iteration": 4,
                "within_budget": True,
            }],
            "total_iterations": 1,
            "total_logical_queries": 1,
            "total_backend_calls": 1,
            "logical_queries_generated": 1,
            "backend_requests_executed": 1,
            "unique_query_variants": 1,
            "duplicate_query_variants": 0,
            "poor_recall_warning": {"triggered": False, "backend_requests_executed": 1, "unique_records": 1, "identity_survivors": 1, "inspection_targets": []},
            "budget_violation_count": 0,
        },
        "operation_execution_ledger": base_operation_execution_ledger(),
        "ranking_claim_graph": {
            "artifact_version": "test",
            "main_objects": [
                "RankingClaim",
                "PairwiseRelationClaim",
                "ScoreProvenanceClaim",
                "ExclusionClaim",
                "SeparatorClaim",
            ],
            "claims": [],
            "pairwise_relation_claims": [],
        },
        "pairwise_relation_audit": {
            "artifact_version": "test",
            "relations": [],
        },
        "score_provenance_audit": {
            "artifact_version": "test",
            "confidence_target_policy": {
                "does_not_apply_to_every_atomic_per_phage_attribute": True,
            },
            "score_provenance_claims": [],
        },
        "ranking_evidence_plan": {
            "artifact_version": "test",
            "planner_policy": "fetch_only_ranking_critical_evidence",
            "confidence_target_policy": {
                "customer_grade_applies_to_ranking_critical_claims_only": True,
                "non_ranking_critical_claims_do_not_trigger_broad_fetch": True,
            },
            "tasks": [],
        },
        "claim_reachability": {
            "artifact_version": "test",
            "claims": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "claim_type": "host_evidence",
                    "candidate": "T7",
                    "pair": None,
                    "current_confidence": 0.75,
                    "customer_target_confidence": 0.9,
                    "research_min_confidence": 0.7,
                    "required_evidence_routes": ["direct_exact_candidate_evidence"],
                    "allowed_evidence_routes": ["host_range_EOP"],
                    "disallowed_evidence_routes": ["genome_quality_only"],
                    "can_reach_customer_grade": True,
                    "can_reach_research_grade": True,
                    "customer_grade_blockers": [],
                    "research_grade_blockers": [],
                    "recommended_next_action": "stop_or_validate_pairwise_relation",
                    "early_stop_allowed": True,
                    "early_stop_reason": "research_grade_provisional",
                    "stop_status": "research_grade_provisional",
                    "ranking_critical": True,
                }
            ],
        },
        "ranking_iteration_log": [],
        "evidence_need_plan": {
            "plan_version": "test",
            "iteration": 1,
            "samples": [],
            "targeted_fetch_required_count": 0,
            "query_deduplication": {
                "planned_queries": 2,
                "unique_queries": 2,
                "deduplicated_queries": 0,
                "planned_query_pairs": 1,
                "unique_query_pairs": 1,
                "deduplicated_query_pairs": 0,
                "logical_queries_generated": 1,
                "backend_requests_planned": 2,
                "unique_query_variants": 1,
                "duplicate_query_variants": 0,
            },
            "llm_query_replanner": {
                "enabled": False,
                "max_calls_per_claim": 1,
                "max_calls_total": 4,
                "items": [],
                "confidence_effect_allowed": False,
            },
        },
        "runtime_profile": {
            "artifact_version": "test",
            "run_profile": "ranking-reliability",
            "ranking_first": True,
            "total_runtime_seconds": 2.0,
            "evidence_improvement_runtime_seconds": 1.0,
            "cached_evidence_loading_runtime_seconds": 0.0,
            "targeted_fetch_runtime_seconds": 1.0,
            "rag_runtime_seconds": 0.0,
            "llm_judge_runtime_seconds": 0.0,
            "report_generation_runtime_seconds": 0.0,
            "verifier_runtime_seconds": 0.0,
            "unaccounted_runtime_seconds": 1.0,
        },
        "ranking_quality_metrics": {
            "artifact_version": "test",
            "whole_ranking_reliability": {},
            "pairwise_relation_count": 0,
            "validated_order_count": 0,
            "soft_tie_count": 0,
            "unvalidated_order_count": 0,
            "manual_review_count": 0,
            "excluded_candidate_count": 0,
            "direct_separator_count": 0,
            "false_or_rejected_separator_candidate_count": 0,
            "context_only_evidence_count": 0,
            "wrong_domain_rejected_count": 0,
            "wrong_identity_rejected_count": 0,
            "tool_component_rejected_count": 0,
            "supported_claim_count": 0,
            "partially_supported_claim_count": 0,
            "weakly_supported_claim_count": 0,
            "weakened_claim_count": 0,
            "contradicted_claim_count": 0,
            "average_confidence_per_pair": 0.0,
            "average_runtime_per_pair": 0.0,
            "queries_per_pair": 0.0,
            "llm_calls_per_pair": 0.0,
        },
        "text_extraction_cache": {
            "artifact_version": "test",
            "documents": [],
            "document_count": 0,
        },
        "document_hash_index": {
            "artifact_version": "test",
            "documents": [],
            "document_count": 0,
        },
        "confidence_calibration": {
            "artifact_version": "test",
            "confidence_types": {},
        },
        "identity_resolution": {
            "artifact_version": "test",
            "identity_resolution_version": "test",
            "classifications": [],
        },
        "candidate_identity_contract": {
            "artifact_version": "test",
            "identity_tiers": [
                "exact_natural_candidate",
                "exact_engineered_derivative",
                "validated_alias",
                "related_phage",
                "host_bacterium",
                "tool_or_component",
                "unresolved_identity",
            ],
            "policy": "test",
            "candidates": [{
                "candidate": "T7",
                "input_name": "T7",
                "canonical_name": "T7",
                "aliases": ["T7", "bacteriophage T7"],
                "accession": None,
                "accessions": [],
                "canonical_strain": None,
                "canonical_host": None,
                "host_metadata": {"hosts": [], "strains": [], "canonical_host": None, "canonical_strain": None},
                "input_identity_precision": "exact_canonical_name",
                "input_identity_tier": "validated_alias",
                "identity_evidence_available": {"input_name": True, "accession": False},
                "accession_required_for_every_paper": False,
                "exact_canonical_name_route": "direct_candidate_or_manual_review",
                "exact_canonical_name_confidence_cap": 0.72,
                "engineered_or_recombinant_route": "derivative_evidence_manual_review",
                "engineered_or_recombinant_confidence_cap": 0.60,
            }],
        },
        "soft_tie_confidence_trace": {
            "artifact_version": "test",
            "soft_tie_policy": "test",
            "traces": [],
        },
        "pairwise_schedule": {
            "artifact_version": "test",
            "schedule_policy": "test",
            "pairs": [],
        },
        "llm_judge_accounting": {
            "artifact_version": "test",
            "live_call_counts": {
                "llm_live_calls_attempted": 0,
                "llm_live_calls_succeeded": 0,
                "llm_live_calls_failed": 0,
                "llm_timeout_count": 0,
                "llm_error_count": 0,
            },
            "cache_counts": {
                "llm_judge_cache_hits": 0,
                "llm_judge_cache_misses": 0,
                "llm_judgments_reused": 0,
                "llm_judgments_created": 0,
                "llm_judgments_total_used": 0,
            },
            "finalist_counts": {
                "unique_finalist_evidence_count": 0,
                "finalist_evidence_items_with_judgment": 0,
                "finalist_evidence_not_judged_reason": None,
                "claim_evidence_judgment_link_count": 0,
                "finalist_judgment_count": 0,
            },
            "budget_state": {
                "llm_budget_enabled": False,
                "llm_live_calls_budget_total": 0,
                "llm_live_calls_budget_used": 0,
                "llm_live_calls_planned": 0,
                "llm_live_calls_skipped": 0,
                "llm_live_call_budget_unused": 0,
                "llm_no_live_call_reason": None,
                "llm_budget_scope": "per_pair",
            },
            "skip_reasons": [],
            "skip_reason_counts": {},
        },
        "llm_judge_plan": {
            "artifact_version": "test",
            "policy": {
                "judge_finalists_only_requested": False,
                "allow_non_finalist_llm_debug_judging": False,
                "single_source_of_truth": "llm_judge_plan.json plan_items with should_judge=true",
            },
            "summary": {
                "plan_item_count": 0,
                "should_judge_count": 0,
                "llm_live_calls_planned": 0,
                "llm_live_calls_attempted": 0,
                "no_live_call_reason": None,
            },
            "plan_items": [],
            "live_call_records": [],
        },
        "iterative_fetch_trace": {
            "artifact_version": "test",
            "enabled": False,
            "precision_profile": "standard",
            "enable_iterative_fetch": False,
            "reason": "not_enabled_standard_mode",
            "bounds": {
                "max_fetch_iterations_per_claim": None,
                "max_queries_per_iteration": None,
                "max_records_per_iteration": None,
                "max_fulltexts_per_claim": None,
                "max_live_llm_per_claim": None,
            },
            "iterations": [],
            "claims": [],
        },
        "post_fulltext_candidate_trace": {
            "artifact_version": "test",
            "summary": {
                "directness_candidates_checked": 0,
                "finalist_records": 0,
                "post_fulltext_rejection_reason_counts": {},
                "plain_language_summary": "0 directness candidates checked; 0 became finalists.",
            },
            "records": [],
        },
        "llm_triage_trace": {
            "artifact_version": "test",
            "stage_name": "llm_borderline_triage",
            "summary": {
                "llm_triage_enabled": False,
                "llm_triage_candidates": 0,
                "llm_triage_calls_planned": 0,
                "llm_triage_calls_attempted": 0,
                "llm_triage_live_calls_attempted": 0,
                "llm_final_judge_live_calls_attempted": 0,
                "llm_total_live_calls_attempted": 0,
                "llm_triage_to_finalist": 0,
                "llm_triage_to_manual_review": 0,
                "llm_triage_to_rejected": 0,
                "llm_triage_skip_reason": "no_borderline_directness_candidates",
                "max_llm_triage_calls_per_claim": 1,
                "max_llm_triage_calls_total": 6,
                "triage_wording": "No borderline directness candidates required LLM triage.",
                "final_judge_wording": "LLM final judging was skipped because no finalist evidence existed.",
                "confidence_delta_allowed": False,
            },
            "items": [],
        },
        "planner_decision_trace": {
            "trace_version": "test",
            "fetch_missing_ranking_critical_requested": False,
            "ranking_critical_fetch_requested": False,
            "optional_separator_fetch_requested": False,
            "fresh_fetch_requested_by_cli": False,
            "cached_report_only_requested": False,
            "llm_judge_requested": False,
            "judge_finalists_only_requested": False,
            "ranking_critical_gaps_detected": 0,
            "targetable_gaps": [],
            "non_targetable_gaps": [],
            "gap_skip_reasons": {},
            "fresh_fetch_planned": False,
            "fresh_fetch_executed": False,
            "fresh_fetch_skipped_reason": "fresh_fetch_not_requested",
            "finalist_evidence_count": 0,
            "llm_calls_planned": 0,
            "llm_calls_executed": 0,
            "llm_cached_judgments_reused": 0,
            "llm_skip_reasons": [],
        },
        "literature_target_trace": {
            "trace_version": "test",
            "target_confidence": 0.9,
            "literature_target_confidence": 0.9,
            "literature_target_attempted": False,
            "reason": "no_literature_targetable_ranking_critical_gap",
            "literature_target_skip_reason": "no_literature_targetable_ranking_critical_gap",
            "optional_host_therapy_literature_target_requires": "--include-optional-separator-evidence",
            "claims": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "target_confidence": 0.9,
                    "literature_target_attempted": False,
                    "literature_target_achieved": False,
                    "achieved_literature_confidence": 0.75,
                    "why_90_not_reached": ["reached research-grade confidence but not the 0.90 customer-grade target"],
                }
            ],
        },
        "manual_review_decision_trace": {
            "trace_version": "test",
            "candidates": [],
        },
        "claim_measurement_contract": {
            "artifact_version": "test",
            "claims": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "claim_text": "T7 host evidence",
                    "claim_type": "host_evidence",
                    "ranking_critical": True,
                    "optional_separator": False,
                    "product_interpretation_relevant": True,
                    "required_validation_route": "literature_direct",
                    "required_evidence_fields": ["exact candidate identity", "direct domain match"],
                    "confidence_target": 0.9,
                    "confidence_cap_reason": [],
                    "what_counts_as_support": "direct exact-candidate literature in the claim domain",
                    "what_counts_as_weakening": "partial, weak, context-only, or metadata-warning evidence",
                    "what_counts_as_contradiction": "direct exact-candidate literature that weakens or contradicts the claim",
                    "what_does_not_count": "paper count alone or context-only evidence",
                    "next_action_if_low_confidence": "fetch direct exact-candidate literature only if targetable",
                }
            ],
        },
        "confidence_delta_trace": {
            "artifact_version": "test",
            "claims": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "required_validation_route": "literature_direct",
                    "confidence_before": 0.75,
                    "confidence_after": 0.75,
                    "confidence_delta": 0.0,
                    "evidence_id": None,
                    "evidence_items_responsible_for_confidence_gain": [],
                    "passed_checks": ["route_selected", "delta_consistent_with_claim_state"],
                    "failed_checks": [],
                    "reason": "already_research_grade",
                    "cap_applied": [],
                    "remaining_gap": [],
                }
            ],
        },
        "agent_self_assessment_trace": {
            "artifact_version": "test",
            "claims": [
                {
                    "claim_id": "T7_HOST_EVIDENCE",
                    "what_am_i_measuring": "host_evidence",
                    "why_this_claim_matters": "ranking/report reliability",
                    "what_evidence_would_confirm_it": "direct exact-candidate literature in the claim domain",
                    "what_evidence_would_disprove_it": "direct exact-candidate literature that weakens or contradicts the claim",
                    "what_evidence_was_found": [],
                    "what_checks_passed": ["required_route_selected", "confidence_delta_policy_checked"],
                    "what_checks_failed": [],
                    "am_i_allowed_to_fetch": False,
                    "am_i_allowed_to_use_llm": False,
                    "am_i_allowed_to_raise_confidence": True,
                    "chosen_next_action": "already_research_grade",
                    "confidence_in_my_own_process": "high",
                }
            ],
        },
    }


def write_case(tmp_path, report_mutator=None, artifact_mutator=None, markdown_mutator=None):
    report = base_report()
    artifacts = base_artifacts()
    markdown = base_markdown()
    if report_mutator:
        report_mutator(report)
    artifacts["confidence_component_trace"] = build_confidence_component_trace(report)
    if artifact_mutator:
        artifact_mutator(artifacts)
    if markdown_mutator:
        markdown = markdown_mutator(markdown)

    report_json = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    write_json(report_json, report)
    markdown_path.write_text(markdown, encoding="utf-8")
    write_jsonl(artifacts_dir / "search_log.jsonl", artifacts["search_log"])
    write_jsonl(artifacts_dir / "raw_records.jsonl", artifacts["raw_records"])
    write_jsonl(artifacts_dir / "evidence_links.jsonl", artifacts["evidence_links"])
    write_jsonl(artifacts_dir / "revalidated_evidence_links.jsonl", artifacts["revalidated_evidence_links"])
    write_jsonl(artifacts_dir / "rejected_evidence_links.jsonl", artifacts["rejected_evidence_links"])
    write_json(artifacts_dir / "confidence_trace.json", artifacts["confidence_trace"])
    write_json(artifacts_dir / "confidence_component_trace.json", artifacts["confidence_component_trace"])
    write_json(artifacts_dir / "claim_execution_states.json", artifacts["claim_execution_states"])
    write_json(artifacts_dir / "query_budget_accounting.json", artifacts["query_budget_accounting"])
    write_json(artifacts_dir / "operation_execution_ledger.json", artifacts["operation_execution_ledger"])
    write_json(artifacts_dir / "ranking_claim_graph.json", artifacts["ranking_claim_graph"])
    write_json(artifacts_dir / "pairwise_relation_audit.json", artifacts["pairwise_relation_audit"])
    write_json(artifacts_dir / "score_provenance_audit.json", artifacts["score_provenance_audit"])
    write_json(artifacts_dir / "ranking_evidence_plan.json", artifacts["ranking_evidence_plan"])
    write_json(artifacts_dir / "claim_reachability.json", artifacts["claim_reachability"])
    write_jsonl(artifacts_dir / "ranking_iteration_log.jsonl", artifacts["ranking_iteration_log"])
    write_json(artifacts_dir / "evidence_need_plan.json", artifacts["evidence_need_plan"])
    write_json(artifacts_dir / "runtime_profile.json", artifacts["runtime_profile"])
    write_json(artifacts_dir / "ranking_quality_metrics.json", artifacts["ranking_quality_metrics"])
    write_json(artifacts_dir / "text_extraction_cache.json", artifacts["text_extraction_cache"])
    write_json(artifacts_dir / "document_hash_index.json", artifacts["document_hash_index"])
    write_json(artifacts_dir / "confidence_calibration.json", artifacts["confidence_calibration"])
    write_json(artifacts_dir / "identity_resolution.json", artifacts["identity_resolution"])
    write_json(artifacts_dir / "candidate_identity_contract.json", artifacts["candidate_identity_contract"])
    write_json(artifacts_dir / "soft_tie_confidence_trace.json", artifacts["soft_tie_confidence_trace"])
    write_json(artifacts_dir / "pairwise_schedule.json", artifacts["pairwise_schedule"])
    write_json(artifacts_dir / "llm_judge_accounting.json", artifacts["llm_judge_accounting"])
    write_json(artifacts_dir / "llm_judge_plan.json", artifacts["llm_judge_plan"])
    write_json(artifacts_dir / "iterative_fetch_trace.json", artifacts["iterative_fetch_trace"])
    write_json(artifacts_dir / "post_fulltext_candidate_trace.json", artifacts["post_fulltext_candidate_trace"])
    write_json(artifacts_dir / "candidate_evidence_flow.json", report["candidate_evidence_flow"])
    write_json(artifacts_dir / "llm_triage_trace.json", artifacts["llm_triage_trace"])
    write_json(artifacts_dir / "planner_decision_trace.json", artifacts["planner_decision_trace"])
    write_json(artifacts_dir / "literature_target_trace.json", artifacts["literature_target_trace"])
    write_json(artifacts_dir / "manual_review_decision_trace.json", artifacts["manual_review_decision_trace"])
    write_json(artifacts_dir / "claim_measurement_contract.json", artifacts["claim_measurement_contract"])
    write_json(artifacts_dir / "confidence_delta_trace.json", artifacts["confidence_delta_trace"])
    write_json(artifacts_dir / "agent_self_assessment_trace.json", artifacts["agent_self_assessment_trace"])
    write_json(
        artifacts_dir / "audit_manifest.json",
        {
            "git_commit_sha": "abc123",
            "command_executed": "compare_scores.py --report-mode research",
            "start_timestamp": "2026-07-08T00:00:00+00:00",
            "end_timestamp": "2026-07-08T00:00:02+00:00",
            "mode": "research",
            "cache_mode": "none",
            "input_files": [{"path": "reports/T7_score.json", "sha256": "scorehash"}],
            "score_json_hash": "combined",
            "report_json_hash": sha256_file(report_json),
            "markdown_hash": sha256_file(markdown_path),
        },
    )
    return report_json, markdown_path, artifacts_dir
