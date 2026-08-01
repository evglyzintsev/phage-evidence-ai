import hashlib
import json
import re
from dataclasses import dataclass


QUERY_UTILS_VERSION = "2026-07-11.normalized-query-v2"
CANONICAL_QUERY_RECORD_SCHEMA_VERSION = "2026-07-17.canonical-query-record-v1"
CANONICAL_QUERY_SCOPES = {"current_run", "reused_history"}
CANONICAL_QUERY_STATES = {"planned", "generated", "executed", "skipped", "failed"}
CANONICAL_QUERY_ROUTE_TYPES = {
    "external_literature_route",
    "external_database_route",
    "external_experimental_route",
    "internal_provenance_route",
    "manual_review_route",
}
CANONICAL_QUERY_RECORD_REQUIRED_FIELDS = (
    "slot_id",
    "run_id",
    "scope",
    "logical_query_id",
    "candidate_id",
    "primary_leaf_claim_id",
    "route_type",
    "leaf_registry_key",
    "source_types_attempted",
    "action_type",
    "proposal_source",
    "normalized_query",
    "normalized_query_hash",
    "iteration",
    "state",
    "backend_request_ids",
    "action_result_trace",
)


@dataclass(frozen=True)
class RunContext:
    """Immutable execution identity carried by every canonical query slot."""

    run_id: str
    scope: str = "current_run"

    def __post_init__(self):
        if not self.run_id:
            raise ValueError("RunContext.run_id is required")
        if self.scope not in CANONICAL_QUERY_SCOPES:
            raise ValueError(f"invalid RunContext scope: {self.scope}")


def normalize_query_text(query: str) -> str:
    text = str(query or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([,;:])\1+", r"\1", text)
    text = re.sub(r"([!?])\1+", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    return text


def query_strategy_tokens(query: str):
    """Return stable tokens used to reject near-identical search strategies."""
    normalized = normalize_query_text(query)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return {token for token in normalized.split() if token}


def semantic_query_duplicate(left: str, right: str, similarity_threshold: float = 0.90) -> bool:
    """Treat reordered/punctuation-only and near-identical queries as one strategy."""
    if normalize_query_text(left) == normalize_query_text(right):
        return True
    left_tokens = query_strategy_tokens(left)
    right_tokens = query_strategy_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return union > 0 and (intersection / union) >= similarity_threshold


def query_cache_payload(database: str, query: str, max_results: int, plan_version: str, script_version: str = None) -> dict:
    return {
        "database": str(database),
        "normalized_query": normalize_query_text(query),
        "max_results": int(max_results),
        "query_plan_version": plan_version,
        "fetch_script_version": script_version or QUERY_UTILS_VERSION,
    }


def query_cache_hash(database: str, query: str, max_results: int, plan_version: str, script_version: str = None) -> str:
    raw = json.dumps(
        query_cache_payload(database, query, max_results, plan_version, script_version=script_version),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def logical_query_id(query_obj: dict) -> str:
    """Return the stable ID for one conceptual search sent to two backends."""
    candidate_id = query_obj.get("candidate_id")
    strategy_class = query_obj.get("strategy_class") or "base_search"
    normalized_query_hash = query_obj.get("normalized_query_hash")
    if candidate_id and normalized_query_hash:
        # Canonical query pairs are owned by a leaf and slot.  The same text
        # may be deliberately searched for two independent leaves, so the
        # candidate-wide query hash alone is not a unique logical identity.
        owner_id = (
            query_obj.get("primary_leaf_claim_id")
            or query_obj.get("leaf_claim_id")
            or query_obj.get("triggered_by_claim_id")
            or query_obj.get("claim_id")
        )
        payload = {
            "candidate_id": candidate_id,
            "owner_id": owner_id,
            "slot_id": query_obj.get("slot_id"),
            "normalized_query_hash": normalized_query_hash,
            "strategy_class": strategy_class,
        }
    else:
        # Preserve the legacy identifier for non-canonical callers and old
        # fixtures. Canonical pipeline slots always take the owner-aware path.
        payload = {
            "claim_id": query_obj.get("triggered_by_claim_id"),
            "evidence_request_id": query_obj.get("evidence_request_id"),
            "iteration": int(query_obj.get("query_iteration") or 1),
            "europe_pmc_query": normalize_query_text(query_obj.get("europe_pmc_query")),
            "pubmed_query": normalize_query_text(query_obj.get("pubmed_query")),
        }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return "logical-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def with_logical_query_id(query_obj: dict) -> dict:
    """Annotate a query pair without changing its backend-specific query text."""
    item = dict(query_obj)
    item["logical_query_id"] = item.get("logical_query_id") or logical_query_id(item)
    item["logical_query_text"] = (
        item.get("logical_query_text")
        or item.get("europe_pmc_query")
        or item.get("pubmed_query")
        or ""
    )
    return item


def canonical_query_scope(query_obj: dict, default: str = "current_run") -> str:
    """Classify query lineage without treating reused history as live work."""
    explicit = str((query_obj or {}).get("scope") or "").strip()
    if explicit in CANONICAL_QUERY_SCOPES:
        return explicit
    source_mode = str((query_obj or {}).get("source_mode") or "").lower()
    reuse_status = (query_obj or {}).get("reuse_status")
    if reuse_status or source_mode in {"reused", "loaded", "cached", "history"}:
        return "reused_history"
    return default if default in CANONICAL_QUERY_SCOPES else "current_run"


def canonical_query_state(query_obj: dict, default: str = "generated") -> str:
    """Return the canonical lifecycle state, preserving explicit skips."""
    source = query_obj or {}
    explicit = str(source.get("state") or source.get("slot_state") or "").strip()
    if explicit in CANONICAL_QUERY_STATES:
        return explicit
    if source.get("executed") is True:
        return "executed"
    return default if default in CANONICAL_QUERY_STATES else "generated"


def create_query_slot(
    run_id,
    scope,
    candidate_id,
    primary_leaf_claim_id,
    route_type,
    iteration,
    proposal_source,
    action_type,
    *,
    query_obj=None,
    slot_id=None,
    logical_query_id_value=None,
    state="planned",
    normalized_query=None,
    source_types_attempted=None,
    action_result_trace=None,
    state_reason_trace=None,
    backend_request_ids=None,
    leaf_registry_key=None,
):
    """Create the only canonical slot shape used by planners and executors."""
    route_type = {
        "literature": "external_literature_route",
        "database": "external_database_route",
        "experimental": "external_experimental_route",
        "provenance": "internal_provenance_route",
        "manual_review": "manual_review_route",
    }.get(route_type, route_type)
    if scope not in CANONICAL_QUERY_SCOPES:
        raise ValueError(f"invalid query slot scope: {scope}")
    if route_type not in CANONICAL_QUERY_ROUTE_TYPES:
        raise ValueError(f"invalid query slot route_type: {route_type}")
    if state not in CANONICAL_QUERY_STATES:
        raise ValueError(f"invalid query slot state: {state}")
    source = dict(query_obj or {})
    source.update({
        "run_id": run_id,
        "scope": scope,
        "candidate_id": candidate_id,
        "primary_leaf_claim_id": primary_leaf_claim_id,
        "route_type": route_type,
        "iteration": iteration,
        "proposal_source": proposal_source,
        "action_type": action_type,
        "slot_id": slot_id or source.get("slot_id"),
        "logical_query_id": logical_query_id_value or source.get("logical_query_id"),
        "state": state,
        "normalized_query": normalized_query or source.get("normalized_query"),
        "source_types_attempted": source_types_attempted if source_types_attempted is not None else source.get("source_types_attempted"),
        "action_result_trace": action_result_trace if action_result_trace is not None else source.get("action_result_trace"),
        "state_reason_trace": state_reason_trace if state_reason_trace is not None else source.get("state_reason_trace"),
        "backend_request_ids": backend_request_ids if backend_request_ids is not None else source.get("backend_request_ids"),
        "leaf_registry_key": leaf_registry_key or source.get("leaf_registry_key"),
    })
    if state in {"skipped", "failed"} and not source.get("state_reason_trace"):
        reason = source.get("skip_reason") or source.get("failure_reason") or source.get("reason") or source.get("stop_reason")
        source["state_reason_trace"] = [{
            "state": state,
            "reason": reason or "unspecified_slot_state_reason",
        }]
    if state == "executed" and not source.get("action_result_trace"):
        source["action_result_trace"] = [{
            "action_type": action_type,
            "result_status": "executed",
            "reason": "executor_result_trace_required",
        }]
    return _build_canonical_query_record(source)


def _build_canonical_query_record(query_obj: dict, **overrides) -> dict:
    """Build the shared query/slot record used by planning and accounting.

    Policy-specific callers must supply identity, source-contract, action, and
    proposal metadata. This constructor only normalizes transport fields and
    records missing provenance as an invalid migration instead of guessing it.
    """
    source = dict(query_obj or {})
    source.update({key: value for key, value in overrides.items() if value is not None})
    query_text = str(
        source.get("normalized_query")
        or source.get("logical_query_text")
        or source.get("query")
        or source.get("europe_pmc_query")
        or source.get("pubmed_query")
        or ""
    ).strip()
    normalized = normalize_query_text(query_text)
    normalized_hash = source.get("normalized_query_hash") or hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    slot_id = source.get("slot_id")
    logical_id = source.get("logical_query_id")
    if not logical_id and source.get("candidate_id") and source.get("primary_leaf_claim_id") and slot_id:
        logical_id = logical_query_id({
            **source,
            "slot_id": slot_id,
            "normalized_query_hash": normalized_hash,
            "logical_query_text": query_text,
        })
    backend_requests = list(source.get("backend_requests") or [])
    backend_ids = list(source.get("backend_request_ids") or [])
    if not backend_ids:
        backend_ids = [
            request.get("backend_request_id") or request.get("backend_call_id")
            for request in backend_requests
            if request.get("backend_request_id") or request.get("backend_call_id")
        ]
    backend_ids = list(dict.fromkeys(item for item in backend_ids if item))
    action_trace = list(source.get("action_result_trace") or [])
    route_type = source.get("route_type") or source.get("required_route") or source.get("route") or "external_literature_route"
    state_reason_trace = list(source.get("state_reason_trace") or [])
    record = {
        **source,
        "schema_version": source.get("schema_version") or CANONICAL_QUERY_RECORD_SCHEMA_VERSION,
        "slot_id": slot_id,
        "logical_query_id": logical_id,
        "candidate_id": source.get("candidate_id"),
        "primary_leaf_claim_id": source.get("primary_leaf_claim_id") or source.get("leaf_claim_id"),
        "leaf_registry_key": source.get("leaf_registry_key"),
        "source_types_attempted": list(source.get("source_types_attempted") or []),
        "action_type": source.get("action_type"),
        "proposal_source": source.get("proposal_source"),
        "normalized_query": normalized,
        "normalized_query_hash": normalized_hash,
        "iteration": int(source.get("iteration") or source.get("query_iteration") or 1),
        "run_id": source.get("run_id") or source.get("current_run_id"),
        "scope": canonical_query_scope(source),
        "route_type": route_type,
        "state": canonical_query_state(source),
        "backend_request_ids": backend_ids,
        "action_result_trace": action_trace,
        "state_reason_trace": state_reason_trace,
        "logical_query_text": source.get("logical_query_text") or query_text,
    }
    # A skipped/failed slot represents ungenerated capacity, not a search.
    # It must preserve provenance and its explicit stop reason, but it has no
    # query text to normalize.  Requiring a fake sentinel would falsely imply
    # that an external search was executed.
    required_fields = list(CANONICAL_QUERY_RECORD_REQUIRED_FIELDS)
    if record["state"] in {"skipped", "failed"}:
        required_fields.remove("normalized_query")
    missing = [
        field for field in required_fields
        if record.get(field) in (None, "")
        or (field in {"source_types_attempted", "backend_request_ids", "action_result_trace"} and not isinstance(record.get(field), list))
    ]
    record["canonical_schema_valid"] = not missing
    record["canonical_schema_errors"] = missing
    return record


def build_canonical_query_record(query_obj: dict, **overrides) -> dict:
    """Compatibility wrapper that routes every writer through create_query_slot."""
    source = dict(query_obj or {})
    source.update({key: value for key, value in overrides.items() if value is not None})
    route_type = source.get("route_type") or source.get("required_route") or source.get("route") or "external_literature_route"
    return create_query_slot(
        source.get("run_id") or source.get("current_run_id") or "run-unknown",
        canonical_query_scope(source),
        source.get("candidate_id") or source.get("sample"),
        source.get("primary_leaf_claim_id") or source.get("leaf_claim_id") or source.get("claim_id") or "unscoped_claim",
        route_type,
        int(source.get("iteration") or source.get("query_iteration") or 1),
        source.get("proposal_source"),
        source.get("action_type"),
        query_obj=source,
        slot_id=source.get("slot_id"),
        logical_query_id_value=source.get("logical_query_id"),
        state=canonical_query_state(source),
        normalized_query=source.get("normalized_query") or source.get("logical_query_text") or source.get("query"),
        source_types_attempted=source.get("source_types_attempted"),
        action_result_trace=source.get("action_result_trace"),
        state_reason_trace=source.get("state_reason_trace"),
        backend_request_ids=source.get("backend_request_ids"),
        leaf_registry_key=source.get("leaf_registry_key"),
    )


def deduplicate_query_pairs(query_pairs, max_results: int):
    seen = set()
    kept = []
    semantic_rejections = []
    duplicate_rejections = []
    unique = []
    planned = 0

    def compatibility_scope(query_obj):
        candidate_id = query_obj.get("candidate_id") or str(
            query_obj.get("triggered_by_claim_id") or "unscoped_candidate"
        ).split(" ", 1)[0]
        domain = (
            query_obj.get("required_domain")
            or query_obj.get("evidence_domain")
            or query_obj.get("semantic_domain")
            or query_obj.get("leaf_registry_key")
            or "unscoped_domain"
        )
        purpose = (
            query_obj.get("evidence_purpose")
            or query_obj.get("search_purpose")
            or query_obj.get("required_evidence_route")
            or query_obj.get("route_type")
            or query_obj.get("action_type")
            or "external_consistency"
        )
        lineage = query_obj.get("strategy_lineage") or query_obj.get("strategy_class") or "base_search"
        return candidate_id, str(domain), str(purpose), str(lineage)

    for query_obj in query_pairs or []:
        epmc_key = ("Europe PMC", normalize_query_text(query_obj.get("europe_pmc_query")), int(max_results))
        pubmed_key = ("PubMed", normalize_query_text(query_obj.get("pubmed_query")), int(max_results))
        planned += 2

        candidate_id, required_domain, evidence_purpose, strategy_lineage = compatibility_scope(query_obj)
        strategy_class = query_obj.get("strategy_class") or "base_search"
        leaf_claim_id = query_obj.get("leaf_claim_id") or query_obj.get("primary_leaf_claim_id")
        dedupe_key = (
            candidate_id, required_domain, evidence_purpose, strategy_lineage,
            epmc_key, pubmed_key,
        )
        if dedupe_key in seen:
            primary = next(
                (
                    prior for prior in kept
                    if compatibility_scope(prior) == (candidate_id, required_domain, evidence_purpose, strategy_lineage)
                    and normalize_query_text(prior.get("europe_pmc_query")) == epmc_key[1]
                    and normalize_query_text(prior.get("pubmed_query")) == pubmed_key[1]
                ),
                None,
            )
            duplicate_rejections.append({
                "query": query_obj.get("europe_pmc_query") or query_obj.get("pubmed_query"),
                "slot_id": query_obj.get("slot_id"),
                "claim_id": query_obj.get("triggered_by_claim_id"),
                "leaf_claim_id": query_obj.get("leaf_claim_id"),
                "primary_leaf_claim_id": (primary or {}).get("primary_leaf_claim_id") or (primary or {}).get("leaf_claim_id"),
                "primary_slot_id": (primary or {}).get("slot_id"),
                "candidate_id": candidate_id,
                "strategy_class": strategy_class,
                "normalized_query_hash": query_obj.get("normalized_query_hash"),
                "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                "evidence_purpose": evidence_purpose,
                "strategy_lineage": strategy_lineage,
                "evidence_request_id": query_obj.get("evidence_request_id"),
                "iteration": query_obj.get("query_iteration"),
                "logical_query_id": (primary or {}).get("logical_query_id") or logical_query_id(query_obj),
                "proposal_source": query_obj.get("proposal_source"),
                "live_call_id": query_obj.get("live_call_id"),
                "proposal_query_text": query_obj.get("proposal_query_text")
                or query_obj.get("europe_pmc_query")
                or query_obj.get("pubmed_query"),
                "accepted_query_or_action_id": query_obj.get(
                    "accepted_query_or_action_id"
                ),
                "failure_analysis": query_obj.get("failure_analysis"),
                "strategy_change": query_obj.get("strategy_change")
                or query_obj.get("refinement_reason"),
                "prior_strategy": query_obj.get("prior_strategy"),
                "refinement_trigger": query_obj.get(
                    "refinement_trigger"
                ),
                "query_diff_reason": query_obj.get("query_diff_reason"),
                "terms_added": list(query_obj.get("terms_added") or []),
                "terms_removed": list(query_obj.get("terms_removed") or []),
                "reason": "exact_duplicate_query_pair",
            })
            continue
        duplicate_of = next(
            (
                prior for prior in kept
                if compatibility_scope(prior) == (candidate_id, required_domain, evidence_purpose, strategy_lineage)
                if semantic_query_duplicate(
                    query_obj.get("europe_pmc_query"), prior.get("europe_pmc_query")
                ) and semantic_query_duplicate(
                    query_obj.get("pubmed_query"), prior.get("pubmed_query")
                )
            ),
            None,
        ) if kept else None
        if duplicate_of is not None:
            semantic_rejections.append({
                "query": query_obj.get("europe_pmc_query") or query_obj.get("pubmed_query"),
                "duplicate_of": duplicate_of.get("europe_pmc_query") or duplicate_of.get("pubmed_query"),
                "slot_id": query_obj.get("slot_id"),
                "claim_id": query_obj.get("triggered_by_claim_id"),
                "leaf_claim_id": query_obj.get("leaf_claim_id"),
                "primary_leaf_claim_id": duplicate_of.get("primary_leaf_claim_id") or duplicate_of.get("leaf_claim_id"),
                "primary_slot_id": duplicate_of.get("slot_id"),
                "candidate_id": candidate_id,
                "strategy_class": strategy_class,
                "normalized_query_hash": query_obj.get("normalized_query_hash"),
                "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                "evidence_purpose": evidence_purpose,
                "strategy_lineage": strategy_lineage,
                "evidence_request_id": query_obj.get("evidence_request_id"),
                "iteration": query_obj.get("query_iteration"),
                "logical_query_id": duplicate_of.get("logical_query_id") or logical_query_id(query_obj),
                "proposal_source": query_obj.get("proposal_source"),
                "live_call_id": query_obj.get("live_call_id"),
                "proposal_query_text": query_obj.get("proposal_query_text")
                or query_obj.get("europe_pmc_query")
                or query_obj.get("pubmed_query"),
                "accepted_query_or_action_id": query_obj.get(
                    "accepted_query_or_action_id"
                ),
                "failure_analysis": query_obj.get("failure_analysis"),
                "strategy_change": query_obj.get("strategy_change")
                or query_obj.get("refinement_reason"),
                "prior_strategy": query_obj.get("prior_strategy"),
                "refinement_trigger": query_obj.get(
                    "refinement_trigger"
                ),
                "query_diff_reason": query_obj.get("query_diff_reason"),
                "terms_added": list(query_obj.get("terms_added") or []),
                "terms_removed": list(query_obj.get("terms_removed") or []),
                "reason": "semantic_duplicate_requires_material_strategy_difference",
            })
            duplicate_rejections.append(semantic_rejections[-1])
            continue
        seen.add(dedupe_key)
        item = with_logical_query_id(query_obj)
        unique.append(item)
        kept.append(item)

    unique_databases = {
        ("Europe PMC", normalize_query_text(q.get("europe_pmc_query")), int(max_results))
        for q in unique
    } | {
        ("PubMed", normalize_query_text(q.get("pubmed_query")), int(max_results))
        for q in unique
    }

    return unique, {
        "planned_queries": planned,
        "unique_queries": len(unique_databases),
        "deduplicated_queries": max(0, planned - len(unique_databases)),
        "planned_query_pairs": len(query_pairs or []),
        "unique_query_pairs": len(unique),
        "deduplicated_query_pairs": max(0, len(query_pairs or []) - len(unique)),
        "semantic_duplicate_query_pairs": len(semantic_rejections),
        "semantic_duplicate_rejections": semantic_rejections,
        "duplicate_query_rejections": duplicate_rejections,
        "logical_queries_generated": len(query_pairs or []),
        "backend_requests_planned": planned,
        "unique_query_variants": len(unique),
        "duplicate_query_variants": max(0, len(query_pairs or []) - len(unique)),
        "logical_query_ids": [item.get("logical_query_id") for item in unique],
    }
