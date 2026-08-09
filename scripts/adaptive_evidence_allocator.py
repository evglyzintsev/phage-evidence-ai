"""Canonical soft-allocation owner for material evidence acquisition.

This module owns resource extensions only.  It does not judge evidence, derive
leaf states, or aggregate scores.  Keeping those responsibilities separate
prevents a search-budget decision from becoming a scientific conclusion.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy

import scientific_claim_registry


SCHEMA_VERSION = "2026-08-02.adaptive-evidence-allocation-v1"
DECISION_OWNER = "AdaptiveEvidenceAllocationOwner"
RESOURCE_FIELDS = (
    "logical_queries",
    "backend_calls",
    "retrieved_records",
    "fulltext_attempts",
    "query_replans",
    "llm_adjudications",
    "elapsed_seconds",
)
GAIN_FIELDS = (
    "new_backend_occurrences",
    "new_canonical_records",
    "new_exact_identity_survivors",
    "new_directness_survivors",
    "new_fulltexts_obtained",
    "new_claim_addressing_passages",
    "new_accepted_judgments",
    "new_consumed_evidence_links",
    "new_directional_information",
)


DEFAULT_STRATEGY_LADDER = (
    "canonical_name_exact_alias_search",
    "historical_alias_accession_search",
    "host_plus_phage_lifecycle_search",
    "explicit_lifecycle_terminology_search",
    "citation_and_related_record_expansion",
    "alternate_fulltext_route_acquisition",
    "candidate_specific_contradiction_search",
    "llm_materially_distinct_query_proposal",
    "deterministic_fallback_after_llm_failure",
)


LEGACY_CLAIM_TYPE_SUFFIXES = {
    "_AMR_VIRULENCE": "amr_virulence",
    "_GENOMIC_LYSOGENY_MARKERS": "genomic_lysogeny_markers",
    "_LIFECYCLE_BEHAVIOUR": "lifecycle_behaviour",
    "_LIFECYCLE_BEHAVIOR": "lifecycle_behaviour",
}


def legacy_claim_type(claim_id):
    """Migration-only normalization for historical artifacts without contracts."""
    text = str(claim_id or "").upper()
    return next(
        (claim_type for suffix, claim_type in LEGACY_CLAIM_TYPE_SUFFIXES.items()
         if text.endswith(suffix)),
        None,
    )


def strategy_name_from_trace(trace):
    """Map historical planner wording onto the canonical novelty registry."""
    proposal_source = normalize_query(trace.get("proposal_source"))
    if proposal_source in {"live llm", "cached llm"}:
        return "llm_materially_distinct_query_proposal"
    if proposal_source == "deterministic fallback after llm failure":
        return "deterministic_fallback_after_llm_failure"
    text = normalize_query(" ".join(str(trace.get(field) or "") for field in (
        "query_reason", "strategy_class", "query_diff_reason", "strategy_change",
    )))
    iteration = _int(trace.get("iteration_number", trace.get("iteration")), 1)
    if "citation" in text or "related record" in text:
        return "citation_and_related_record_expansion"
    if "fulltext" in text or "full text" in text or "repository" in text:
        return "alternate_fulltext_route_acquisition"
    if "contradiction" in text or "negative evidence" in text:
        return "candidate_specific_contradiction_search"
    if "llm" in text and "fallback" not in text:
        return "llm_materially_distinct_query_proposal"
    if "fallback" in text:
        return "deterministic_fallback_after_llm_failure"
    if "historical" in text or "accession" in text:
        return "historical_alias_accession_search"
    if "isolation host" in text or "host plus" in text:
        return "host_plus_phage_lifecycle_search"
    if "lifecycle" in text or "lysogen" in text or "lytic" in text:
        return "explicit_lifecycle_terminology_search"
    if iteration <= 1:
        return "canonical_name_exact_alias_search"
    # The old ladder used cosmetic labels for iterations two through four.
    return {
        2: "historical_alias_accession_search",
        3: "host_plus_phage_lifecycle_search",
        4: "explicit_lifecycle_terminology_search",
    }.get(iteration, "canonical_name_exact_alias_search")


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def claim_candidate(claim_id):
    text = str(claim_id or "")
    return text.split("_", 1)[0] if "_" in text else text


def initial_soft_allocation(args):
    queries = max(1, _int(getattr(args, "max_queries_per_claim", 2), 2))
    iterations = max(1, _int(getattr(args, "base_max_targeted_iterations", 1), 1))
    return {
        "logical_queries": queries * iterations,
        "backend_calls": queries * iterations * 2,
        "retrieved_records": max(1, _int(getattr(args, "max_records_per_claim", 5), 5)),
        "fulltext_attempts": max(1, _int(
            getattr(args, "max_fulltext_per_claim", getattr(args, "max_fulltexts_per_claim", 4)), 4
        )),
        "query_replans": max(0, _int(getattr(args, "max_llm_query_replans_per_claim", 3), 3)),
        "llm_adjudications": max(0, _int(getattr(args, "max_llm_calls_per_claim", 4), 4)),
        "elapsed_seconds": max(60, min(
            900,
            _int(getattr(args, "max_total_improvement_seconds", 2700), 2700) // max(1, iterations),
        )),
    }


def hard_guard_contract(args):
    llm_limit = getattr(args, "max_live_llm_calls_total", 60)
    return {
        "runtime_seconds": max(1, _int(getattr(args, "max_total_improvement_seconds", 2700), 2700)),
        "backend_requests": max(1, _int(getattr(args, "max_backend_queries_total", 600), 600)),
        "live_llm_calls": max(0, _int(60 if llm_limit is None else llm_limit, 60)),
        "repeated_technical_failures": max(1, _int(
            getattr(args, "max_repeated_backend_failures", 3), 3
        )),
        "rate_limit_policy": "backend_specific_bounded_retry",
    }


def new_ledger(args):
    return {
        "schema_version": SCHEMA_VERSION,
        "decision_owner": DECISION_OWNER,
        "soft_allocation_policy": "per_candidate_per_material_leaf_extendable",
        "hard_guard_policy": "global_absolute_safety_ceiling_not_scientific_exhaustion",
        "hard_guards": hard_guard_contract(args),
        "stagnation_round_limit": max(1, _int(
            getattr(args, "max_stagnant_strategy_rounds", 2), 2
        )),
        "claims": {},
        "extension_decisions": [],
        "evidence_gain_rounds": [],
        "fair_schedule": [],
    }


def ensure_claim(
    ledger,
    claim_id,
    initial_allocation,
    *,
    material=True,
    canonical_claim_type=None,
    capability_route=None,
):
    claims = ledger.setdefault("claims", {})
    if claim_id not in claims:
        allocation = {field: _int((initial_allocation or {}).get(field)) for field in RESOURCE_FIELDS}
        claim_type_id = canonical_claim_type or legacy_claim_type(claim_id)
        provider = scientific_claim_registry.get_strategy_provider(claim_type_id)
        claims[claim_id] = {
            "candidate_id": claim_candidate(claim_id),
            "claim_id": claim_id,
            "material": bool(material),
            "canonical_claim_type": claim_type_id,
            "claim_type_registry_version": scientific_claim_registry.CLAIM_REGISTRY_VERSION,
            "strategy_provider_id": provider.provider_id if provider else None,
            "strategy_provider_version": provider.provider_version if provider else None,
            "capability_route": deepcopy(capability_route or {}),
            "initial_soft_allocation": deepcopy(allocation),
            "current_soft_allocation": deepcopy(allocation),
            "released_unused_allocation": {},
            "executed_strategy_signatures": [],
            "consecutive_stagnant_rounds": 0,
            "final_stop_classification": None,
            "final_stop_reason": None,
        }
    return claims[claim_id]


def normalize_query(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def query_equivalent(left, right):
    left_tokens = set(normalize_query(left).split())
    right_tokens = set(normalize_query(right).split())
    if not left_tokens or not right_tokens:
        return normalize_query(left) == normalize_query(right)
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens) >= 0.90


def strategy_signature(strategy):
    if isinstance(strategy, str):
        name, query = strategy, ""
    else:
        name = strategy.get("strategy") or strategy.get("strategy_class") or strategy.get("name")
        query = strategy.get("query") or strategy.get("query_text") or ""
    payload = {"name": normalize_query(name), "query": normalize_query(query)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def materially_novel_strategy(strategy, executed_strategies, prior_queries=None):
    name = normalize_query(
        strategy if isinstance(strategy, str) else
        strategy.get("strategy") or strategy.get("strategy_class") or strategy.get("name")
    )
    query = "" if isinstance(strategy, str) else strategy.get("query") or strategy.get("query_text") or ""
    for prior in executed_strategies or []:
        prior_name = normalize_query(
            prior if isinstance(prior, str) else
            prior.get("strategy") or prior.get("strategy_class") or prior.get("name")
        )
        if name and name == prior_name:
            return False
    if query and any(query_equivalent(query, prior) for prior in (prior_queries or [])):
        return False
    return bool(name)


def strategy_applicable(strategy, outcome, capabilities=None):
    capabilities = set(capabilities or {
        "keyword_search", "citation_expansion", "related_records",
        "alternate_fulltext", "llm_query_replan",
    })
    identity = _int((outcome or {}).get("records_after_identity_filter"))
    context = _int((outcome or {}).get("context_seed_count"))
    name = str(strategy)
    if name == "independent_amr_virulence_sequence_screen":
        return bool({
            name, "independent_sequence_screen",
        } & capabilities)
    if name == "independent_phage_annotation_marker_screen":
        return bool({
            name, "independent_genomic_marker_screen",
        } & capabilities)
    if name == "citation_and_related_record_expansion":
        return bool(identity or context) and bool({"citation_expansion", "related_records"} & capabilities)
    if name == "alternate_fulltext_route_acquisition":
        return identity > 0 and "alternate_fulltext" in capabilities
    if name == "llm_materially_distinct_query_proposal":
        return "llm_query_replan" in capabilities
    if name == "deterministic_fallback_after_llm_failure":
        return bool((outcome or {}).get("failed_llm_replan"))
    return "keyword_search" in capabilities


def next_material_strategy(claim, outcome, capabilities=None, ladder=None):
    executed = claim.get("executed_strategy_signatures") or []
    provider = scientific_claim_registry.get_strategy_provider(
        claim.get("canonical_claim_type")
    )
    registered_ladder = provider.strategies() if provider else ()
    for strategy in ladder or registered_ladder or DEFAULT_STRATEGY_LADDER:
        signature = strategy_signature(strategy)
        if signature in executed:
            continue
        if strategy_applicable(strategy, outcome, capabilities):
            return {
                "strategy": strategy,
                "strategy_signature": signature,
                "scientific_applicability": "applicable_to_unresolved_material_claim",
                "strategy_provider_id": provider.provider_id if provider else "historical_default_strategy_provider",
                "strategy_provider_version": provider.provider_version if provider else "migration-v1",
            }
    return None


def evidence_gain_from_round(claim_id, iteration, traces=None, outcome=None, extra=None):
    traces = [
        row for row in (traces or [])
        if (row.get("claim_id") or row.get("leaf_claim_id")) == claim_id
    ]
    outcome = outcome or {}
    extra = extra or {}
    records_returned = sum(_int(row.get("records_returned", row.get("records_found"))) for row in traces)
    duplicate_records = sum(_int(row.get("duplicate_records")) for row in traces)
    identity = _int(outcome.get("new_identity_survivors"), sum(_int(row.get("new_identity_survivors")) for row in traces))
    direct = _int(outcome.get("new_directness_survivors"), sum(_int(row.get("new_directness_survivors")) for row in traces))
    gain = {
        "schema_version": SCHEMA_VERSION,
        "decision_owner": DECISION_OWNER,
        "candidate_id": claim_candidate(claim_id),
        "claim_id": claim_id,
        "round": _int(iteration),
        "new_backend_occurrences": sum(_int(row.get("backend_requests_executed")) for row in traces),
        "new_canonical_records": _int(outcome.get("new_unique_records"), sum(_int(row.get("new_unique_records")) for row in traces)),
        "new_exact_identity_survivors": identity,
        "new_directness_survivors": direct,
        "new_fulltexts_obtained": _int(extra.get("new_fulltexts_obtained", outcome.get("new_fulltexts_obtained"))),
        "new_claim_addressing_passages": _int(extra.get("new_claim_addressing_passages", outcome.get("new_claim_addressing_passages"))),
        "new_accepted_judgments": _int(extra.get("new_accepted_judgments", outcome.get("new_accepted_judgments"))),
        "new_consumed_evidence_links": _int(extra.get("new_consumed_evidence_links", outcome.get("evidence_link_count"))),
        "new_directional_information": _int(extra.get("new_directional_information", outcome.get("new_directional_information"))),
        "duplicate_rate": (duplicate_records / records_returned) if records_returned else 0.0,
        "wrong_identity_rate": (
            _int((outcome.get("rejection_reason_counts") or {}).get("identity_not_exact")) / records_returned
            if records_returned else 0.0
        ),
        "wrong_domain_rate": (
            _int((outcome.get("rejection_reason_counts") or {}).get("wrong_domain")) / records_returned
            if records_returned else 0.0
        ),
    }
    # Raw volume or backend calls alone are deliberately not meaningful gain.
    gain["meaningful_gain"] = any(gain[field] > 0 for field in GAIN_FIELDS[2:])
    return gain


def record_evidence_gain(ledger, claim_id, gain, strategy=None):
    claim = ledger["claims"][claim_id]
    row = {**gain, "strategy": strategy}
    ledger.setdefault("evidence_gain_rounds", []).append(row)
    if strategy is None:
        # A duplicate/skipped proposal is rejected as non-novel; it is not a
        # materially distinct executed strategy round and cannot establish
        # scientific stagnation.
        return row
    if row.get("meaningful_gain"):
        claim["consecutive_stagnant_rounds"] = 0
    else:
        claim["consecutive_stagnant_rounds"] = _int(claim.get("consecutive_stagnant_rounds")) + 1
    return row


def remaining_hard_capacity(ledger, usage):
    hard = ledger.get("hard_guards") or {}
    usage = usage or {}
    return {
        "runtime_seconds": max(0, _int(hard.get("runtime_seconds")) - _int(usage.get("runtime_seconds"))),
        "backend_requests": max(0, _int(hard.get("backend_requests")) - _int(usage.get("backend_requests"))),
        "live_llm_calls": max(0, _int(hard.get("live_llm_calls")) - _int(usage.get("live_llm_calls"))),
        "repeated_technical_failures": max(
            0,
            _int(hard.get("repeated_technical_failures")) - _int(usage.get("repeated_technical_failures")),
        ),
    }


def exhausted_hard_guards_for_strategy(remaining, strategy):
    """Return only exhausted guards that can block the proposed strategy.

    Runtime, backend requests, and repeated technical failures constrain every
    acquisition route.  The live-LLM ceiling constrains only an LLM-funded
    strategy; setting that ceiling to zero must not disable deterministic
    keyword, citation, or full-text escalation.
    """
    name = str((strategy or {}).get("strategy") or "")
    required = {
        "runtime_seconds", "backend_requests", "repeated_technical_failures",
    }
    if name == "llm_materially_distinct_query_proposal":
        required.add("live_llm_calls")
    return sorted(
        field for field in required
        if _int((remaining or {}).get(field)) <= 0
    )


def _extension_delta(strategy):
    delta = {
        "logical_queries": 2,
        "backend_calls": 4,
        "retrieved_records": 8,
        "fulltext_attempts": 0,
        "query_replans": 0,
        "llm_adjudications": 0,
        "elapsed_seconds": 300,
    }
    name = strategy.get("strategy")
    if name == "alternate_fulltext_route_acquisition":
        delta.update({"logical_queries": 0, "backend_calls": 2, "retrieved_records": 0, "fulltext_attempts": 3})
    elif name in {"citation_and_related_record_expansion"}:
        delta.update({"backend_calls": 3, "retrieved_records": 12, "fulltext_attempts": 2})
    elif name == "llm_materially_distinct_query_proposal":
        delta.update({"query_replans": 1, "llm_adjudications": 1})
    elif name == "deterministic_fallback_after_llm_failure":
        delta.update({"query_replans": 1})
    return delta


def decide_extension(
    ledger,
    claim_id,
    outcome,
    *,
    usage=None,
    material=True,
    resolved=False,
    contradicted=False,
    superseded=False,
    technical_blocker=None,
    capabilities=None,
    proposed_strategy=None,
    evidence_gain=None,
):
    claim = ledger["claims"][claim_id]
    remaining = remaining_hard_capacity(ledger, usage)
    strategy = proposed_strategy or next_material_strategy(claim, outcome, capabilities)
    exhausted_hard_guards = exhausted_hard_guards_for_strategy(remaining, strategy)
    refusal = None
    stop_classification = None
    claim_type = scientific_claim_registry.get_claim_type(
        claim.get("canonical_claim_type")
    )
    if not material or not claim.get("material"):
        refusal = "claim_not_material_to_selected_parent"
    elif (
        claim_type is None
        and (claim.get("capability_route") or {}).get("route_state")
        == "unsupported_material_claim"
    ):
        refusal = "unsupported_material_claim"
        stop_classification = "unsupported_claim_capability"
    elif resolved or contradicted or superseded:
        refusal = "claim_already_terminal_or_superseded"
    elif technical_blocker:
        refusal = "technical_capability_blocker"
        stop_classification = "technical_capability_blocker"
    elif exhausted_hard_guards:
        refusal = "global_hard_guard_reached"
        stop_classification = "global_hard_guard_reached"
    elif _int(claim.get("consecutive_stagnant_rounds")) >= _int(ledger.get("stagnation_round_limit"), 2):
        refusal = "automated_routes_exhausted_after_stagnation"
        stop_classification = "scientific_stagnation"
    elif not strategy:
        refusal = "automated_routes_exhausted_after_stagnation"
        stop_classification = "scientific_stagnation"
    elif strategy.get("strategy_signature") in (claim.get("executed_strategy_signatures") or []):
        refusal = "duplicate_strategy_not_materially_novel"

    previous = deepcopy(claim.get("current_soft_allocation") or {})
    new = deepcopy(previous)
    granted = refusal is None
    if granted:
        for field, amount in _extension_delta(strategy).items():
            new[field] = _int(new.get(field)) + _int(amount)
        claim["current_soft_allocation"] = new
        claim.setdefault("executed_strategy_signatures", []).append(strategy["strategy_signature"])
    if stop_classification:
        claim["final_stop_classification"] = stop_classification
        claim["final_stop_reason"] = refusal

    decision_payload = {
        "candidate_id": claim.get("candidate_id"),
        "claim_id": claim_id,
        "previous_allocation": previous,
        "new_allocation": new,
        "extension_reason": (
            "unresolved_material_claim_has_novel_applicable_automated_route"
            if granted else refusal
        ),
        "strategy_being_funded": strategy or {
            "strategy": "no_applicable_materially_novel_strategy",
            "strategy_signature": strategy_signature(
                "no_applicable_materially_novel_strategy"
            ),
            "scientific_applicability": "no_automated_strategy_remains_applicable",
        },
        "evidence_gain_signals": evidence_gain or {},
        "remaining_hard_guard_capacity": remaining,
        "exhausted_hard_guards": exhausted_hard_guards,
        "granted": granted,
        "stop_classification": stop_classification,
        "decision_owner": DECISION_OWNER,
        "schema_version": SCHEMA_VERSION,
    }
    decision_key = {
        "claim_id": claim_id,
        "previous_allocation": previous,
        "strategy": (strategy or {}).get("strategy_signature"),
    }
    decision_payload["extension_decision_id"] = "adaptive-extension-" + hashlib.sha256(
        json.dumps(decision_key, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    if any(
        row.get("extension_decision_id") == decision_payload["extension_decision_id"]
        for row in ledger.get("extension_decisions") or []
    ):
        decision_payload["granted"] = False
        decision_payload["extension_reason"] = "duplicate_extension_decision"
        decision_payload["new_allocation"] = previous
        claim["current_soft_allocation"] = previous
        # A repeated controller observation is useful to the caller, but it is
        # not a new allocation decision.  Keeping it out of the canonical
        # ledger preserves one durable row per decision identity.
        return decision_payload
    ledger.setdefault("extension_decisions", []).append(decision_payload)
    return decision_payload


def fair_unresolved_schedule(claims, reserved_backend_capacity=2):
    rows = []
    for position, claim in enumerate(sorted(
        (row for row in claims if row.get("material") and not row.get("resolved")),
        key=lambda row: (str(row.get("candidate_id")), str(row.get("claim_id"))),
    ), start=1):
        rows.append({
            "position": position,
            "candidate_id": claim.get("candidate_id"),
            "claim_id": claim.get("claim_id"),
            "reserved_backend_capacity": max(1, _int(reserved_backend_capacity, 2)),
            "scheduling_policy": "round_robin_one_strategy_per_material_leaf",
        })
    return rows


def release_unused_allocation(ledger, claim_id, usage):
    claim = ledger["claims"][claim_id]
    current = claim.get("current_soft_allocation") or {}
    released = {
        field: max(0, _int(current.get(field)) - _int((usage or {}).get(field)))
        for field in RESOURCE_FIELDS
    }
    claim["released_unused_allocation"] = released
    return released
