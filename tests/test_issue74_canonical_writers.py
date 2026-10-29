import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import compare_scores
import run_evidence_pipeline


def test_leaf_domains_are_canonical_and_not_generic_report_metadata():
    assert run_evidence_pipeline.canonical_evidence_domain_for_request({
        "claim_type": "amr_virulence",
        "required_domain": "genomic_score",
    }) == "amr_virulence"
    assert run_evidence_pipeline.canonical_evidence_domain_for_request({
        "claim_id": "Phi29_LYSOGENY_MARKERS",
        "claim_type": "score_reliability",
    }) == "lysogeny_lifestyle"
    assert run_evidence_pipeline.canonical_evidence_domain_for_request({
        "claim_type": "transduction_safety",
    }) == "transduction_safety"


def test_query_words_do_not_infer_retrieval_action_or_live_llm_provenance():
    request = {"claim_id": "Phi29_AMR_VIRULENCE", "claim_type": "amr_virulence"}
    query = {
        "europe_pmc_query": '"Phi29" full text citation chaining',
        "query_diff_reason": "the LLM wording changed the query",
        "refinement_reason": "deterministic refinement",
    }
    metadata = run_evidence_pipeline.canonical_query_metadata(
        query, request, query["europe_pmc_query"]
    )
    assert metadata["required_domain"] == "amr_virulence"
    assert metadata["strategy_class"] == "deterministic_refinement"
    assert metadata["action_type"] == "keyword_literature_search"
    assert metadata["action_result_trace"][0]["executor"] == "literature_query_backend"


def test_explicit_refinement_actions_get_individual_executor_traces():
    request = {"claim_id": "Phi29_AMR_VIRULENCE", "claim_type": "amr_virulence"}
    query = {
        "europe_pmc_query": '"Phi29"',
        "action_type": "exact_identifier_or_title_lookup",
        "action_sequence": [
            {"action_type": "exact_identifier_or_title_lookup"},
            {"action_type": "fulltext_retrieval"},
        ],
        "proposal_source": "live_llm",
        "live_call_id": "llm-query-replan:test",
    }
    metadata = run_evidence_pipeline.canonical_query_metadata(query, request, '"Phi29"')
    assert [item["action_type"] for item in metadata["action_result_trace"]] == [
        "exact_identifier_or_title_lookup",
        "fulltext_retrieval",
    ]
    assert metadata["strategy_class"] == "live_llm_replanner"
    assert metadata["live_call_id"] == "llm-query-replan:test"


def test_pending_leaf_trace_cannot_become_terminal_without_new_execution():
    traces = [{
        "iteration": 2,
        "iteration_outcome": "pending_replan",
        "next_action": "run_bounded_query_replanner",
        "refined": True,
        "directness_survivors": 0,
    }]
    assert compare_scores.score_leaf_more_fetching_can_help("unresolved", traces, []) is True


def test_llm_summary_uses_canonical_usage_totals_and_keeps_finalist_stage_zero():
    final = {
        "llm_usage": {
            "totals": {
                "planned": 16,
                "executed": 16,
                "succeeded": 16,
                "live_calls_attempted": 2,
                "cached_calls_used": 0,
                "failed_calls": 0,
                "timeout_calls": 0,
            },
            "stages": {
                "finalist_judge": {"live_calls_attempted": 0},
            },
        },
        "evidence_improvement_run_summary": {},
        "llm_triage_trace": {"summary": {"llm_final_judge_live_calls_attempted": 0}},
    }
    summary = compare_scores.reconcile_llm_usage_with_triage(final)
    # Since f4b5cd1 the unqualified llm_live_calls* counters count only the
    # scientific final-judge stage; every live call stays in the totals.
    assert summary["llm_calls_attempted"] == 2
    assert summary["llm_total_live_calls_attempted"] == 2
    assert summary["llm_live_calls"] == 0
    assert summary["llm_live_calls_attempted"] == 0
    assert summary["llm_final_judge_live_calls_attempted"] == 0


def test_maturity_fields_have_distinct_customer_grade_semantics():
    phage = {
        "phage_id": "Phi29",
        "external_literature_validation": {"status": "unresolved", "confidence": 0.3},
        "delfi_database_traceability": {"confidence": 0.9, "status": "reported"},
        "score_reliability_external": {
            "final_score_reliability": "traceable_but_externally_under_validated",
            "final_score_reliability_confidence": 0.3,
            "confidence_in_external_verdict": 0.3,
            "confidence_in_external_score_verdict": 0.3,
            "confidence_that_more_research_is_needed": 0.95,
            "confidence_in_customer_grade_decision": 0.8,
            "confidence_that_customer_grade_is_not_established": 0.95,
            "confidence_in_product_maturity_classification": 0.8,
            "confidence_in_reported_score": 0.8,
        },
    }
    maturity = compare_scores.maturity_for_score_reliability(phage)
    assert maturity["confidence_in_external_score_verdict"] == 0.3
    assert maturity["confidence_that_customer_grade_is_not_established"] == 0.95
    assert maturity["confidence_in_product_maturity_classification"] == 0.8
