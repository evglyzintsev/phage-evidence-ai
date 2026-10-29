import argparse
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import compare_scores
import adaptive_evidence_allocator
import claim_spec
import evidence_audit
import fetch_papers
import genome_database
import query_utils
import reference_identity
import screening_capabilities
import scientific_run_context
import verify_audit_integrity


# Project root = parent of scripts/, so any checkout location works.
BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
OUTPUTS_DIR = BASE_DIR / "outputs"
QWEN8_JUDGE_MODEL = "qwen3:8b"
RUN_MANIFEST_VERSION = "2026-07-07.layered-v1"
RUN_INPUT_MANIFEST_VERSION = "2026-07-30.multi-input-score-manifest-v1"
SCORE_SCHEMA_ADAPTER = "DelfiReportedFieldsV1Adapter"
SCORE_SCHEMA_ADAPTER_VERSION = "1.0"
EVIDENCE_NEED_PLAN_VERSION = "2026-07-07.score-first-v1"
FETCH_ATTEMPT_MANIFEST_VERSION = "2026-07-08.fetch-attempt-v1"
DEFAULT_MIN_GENOMIC_SAFETY_SCORE = compare_scores.MIN_RANKING_GENOMIC_SAFETY_SCORE
DEFAULT_FETCH_RETRY_AFTER_DAYS = 14
PIPELINE_MODES = ("validate", "research", "evidence-improve", "deep-research")
CLAIM_CLASSIFIER_VERSION = "2026-07-08.claim-classifier-v1"
EVIDENCE_ROUTING_VERSION = "2026-07-08.evidence-routing-v1"
FETCH_CAUTION_TERMS = {
    "integrase",
    "lysogeny",
    "lysogenic",
    "temperate",
    "amr",
    "antimicrobial resistance",
    "antibiotic resistance",
    "virulence",
    "toxin",
    "transduction",
    "host-range limitation",
    "host range limitation",
    "narrow host range",
}
FETCH_CACHE_SUCCESS_STATUSES = {
    "resolved",
    "partially_resolved",
    "automated_adjudication_completed",
}
FETCH_CACHE_TERMINAL_STATUSES = {
    "no_useful_records",
    "no_useful_attached_records",
    "duplicate_only",
    "exhausted",
}

EVIDENCE_ACTION_TYPES = {
    "keyword_literature_search",
    "exact_identifier_or_title_lookup",
    "alias_accession_resolution",
    "fulltext_retrieval",
    "backward_citation_chain",
    "forward_citation_chain",
    "authoritative_database_lookup",
    "experimental_assay_required",
    "structured_provenance_read",
    "structured_evidence_adjudication",
}
EVIDENCE_ACTION_EXECUTORS = {
    "keyword_literature_search": "literature_query_backend",
    "exact_identifier_or_title_lookup": "literature_query_backend",
    "alias_accession_resolution": "identifier_resolution_backend",
    "fulltext_retrieval": "fulltext_fetcher",
    "backward_citation_chain": "citation_chain_backend",
    "forward_citation_chain": "citation_chain_backend",
    "authoritative_database_lookup": "authoritative_genome_database_executor",
    "experimental_assay_required": "experimental_validation_required",
    "structured_provenance_read": "local_provenance_reader",
    "structured_evidence_adjudication": "automated_evidence_adjudicator",
}

DIRECT_SCREEN_TERMINAL_REASONS = {
    "independent_sequence_screen_completed",
    "independent_genomic_marker_screen_completed",
}
DIRECT_SCREEN_LEAF_REGISTRY_KEYS = {"amr_virulence", "lysogeny_lifestyle"}
DIRECT_ROUTE_CANCELLATION_SCHEMA_VERSION = "2026-08-02.direct-route-cancellation-v1"


EXECUTION_POLICY_SCHEMA_VERSION = "2026-07-18.execution-policy-v2"


@dataclass(frozen=True)
class ExecutionPolicy:
    """Immutable, normalized run contract shared by scheduling and reporting."""

    schema_version: str
    run_profile: str
    mode: str
    report_audience: str
    ranking_first: bool
    required_leaf_first: bool
    fetch_ranking_critical_only: bool
    include_optional_separator_evidence: bool
    cached_report_only: bool
    iterative_fetch_enabled: bool
    use_rag: bool
    embedding_model_revision: str
    embedding_cache_reuse_policy: str
    full_clean_rebuild: bool

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class OutputLayout:
    """One owner for run artifacts, mutable projections, and durable caches."""

    root: Path
    run_id: str
    run_dir: Path
    workspace: Path
    reports: Path
    candidates: Path
    evidence: Path
    traces: Path
    verification: Path
    logs: Path
    latest_draft: Path
    latest_published: Path
    cache_root: Path
    structured: bool = True

    def to_dict(self):
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self).items()
        }


def build_output_layout(outputs_root: Path, run_id: str, *, structured=True, cache_root=None):
    # Keep the caller's absolute spelling (notably macOS /var versus
    # /private/var) so emitted paths and callback arguments remain stable.
    # Artifact identity is carried by run_id; resolving filesystem aliases
    # here only changes the public contract without adding safety.
    outputs_root = Path(outputs_root).absolute()
    if not structured:
        return OutputLayout(
            root=outputs_root,
            run_id=run_id,
            run_dir=outputs_root,
            workspace=outputs_root,
            reports=outputs_root,
            candidates=outputs_root,
            evidence=outputs_root,
            traces=outputs_root / "audit_integrity_artifacts",
            verification=outputs_root,
            logs=outputs_root,
            latest_draft=outputs_root,
            latest_published=outputs_root,
            cache_root=Path(cache_root or outputs_root / "cache").resolve(),
            structured=False,
        )
    run_dir = outputs_root / "runs" / run_id
    return OutputLayout(
        root=outputs_root,
        run_id=run_id,
        run_dir=run_dir,
        workspace=run_dir / "temporary",
        reports=run_dir / "reports",
        candidates=run_dir / "candidates",
        evidence=run_dir / "evidence",
        traces=run_dir / "traces",
        verification=run_dir / "verification",
        logs=run_dir / "logs",
        latest_draft=outputs_root / "latest" / "draft",
        latest_published=outputs_root / "latest" / "published",
        cache_root=Path(cache_root or outputs_root / "cache").resolve(),
        structured=True,
    )


def validate_output_layout_containment(layout: OutputLayout):
    """Fail before execution if an owned generated path escapes its roots."""
    output_root = layout.root.absolute()
    cache_root = layout.cache_root.absolute()
    owned = {
        "run_dir": layout.run_dir,
        "workspace": layout.workspace,
        "reports": layout.reports,
        "candidates": layout.candidates,
        "evidence": layout.evidence,
        "traces": layout.traces,
        "verification": layout.verification,
        "logs": layout.logs,
        "latest_draft": layout.latest_draft,
        "latest_published": layout.latest_published,
        "cache_root": layout.cache_root,
    }
    escaped = {}
    for name, path in owned.items():
        absolute = Path(path).absolute()
        if name == "cache_root":
            allowed = absolute == cache_root
        else:
            try:
                absolute.relative_to(output_root)
                allowed = True
            except ValueError:
                allowed = False
        if not allowed:
            escaped[name] = str(absolute)
    if escaped:
        raise ValueError(
            "generated output path escapes configured roots: "
            + json.dumps(escaped, sort_keys=True)
        )
    return {
        "contained": True,
        "output_root": str(output_root),
        "cache_root": str(cache_root),
        "owned_paths_checked": sorted(owned),
    }


def configure_runtime_storage(args, layout: OutputLayout):
    """Resolve all mutable generated-data roots before any worker starts."""
    args.output_containment = validate_output_layout_containment(layout)
    for path in (
        layout.workspace,
        layout.reports,
        layout.candidates,
        layout.evidence,
        layout.traces,
        layout.verification,
        layout.logs,
        layout.cache_root,
    ):
        path.mkdir(parents=True, exist_ok=True)
    args.outputs_root = str(layout.root)
    args.outputs_dir = str(layout.workspace)
    args.cache_root = str(layout.cache_root)
    args.run_directory = str(layout.run_dir)
    args.output_layout = layout.to_dict()
    if not getattr(args, "screening_cache_dir", None):
        args.screening_cache_dir = str(layout.cache_root / "genome_screening")
    project_root = Path(
        getattr(args, "reports_dir", evidence_audit.BASE_DIR / "reports")
    ).resolve().parent
    args.legacy_auto_archive_dirs = [
        str(project_root / "papers_auto" / "archive"),
    ]
    args.legacy_auto_current_dirs = [
        str(project_root / "papers_auto" / "current"),
    ]

    evidence_audit.OUTPUTS_DIR = layout.workspace
    evidence_audit.CACHE_DIR = layout.cache_root / "embeddings"
    evidence_audit.LLM_JUDGE_CACHE_DIR = layout.cache_root / "judgments"
    evidence_audit.AUTO_CURRENT_DIR = layout.cache_root / "literature" / "current"
    evidence_audit.AUTO_ARCHIVE_DIR = layout.cache_root / "literature" / "archive"
    evidence_audit.AUTO_COMPAT_CURRENT_DIRS = [
        Path(path) for path in args.legacy_auto_current_dirs
    ]
    evidence_audit.AUTO_COMPAT_ARCHIVE_DIRS = [
        Path(path) for path in args.legacy_auto_archive_dirs
    ]
    fetch_papers.AUTO_DIR = evidence_audit.AUTO_CURRENT_DIR
    fetch_papers.ARCHIVE_DIR = evidence_audit.AUTO_ARCHIVE_DIR
    fetch_papers.BATCH_RUNS_DIR = layout.cache_root / "literature" / "batch_runs"
    fetch_papers.LITERATURE_CACHE_DIR = layout.cache_root / "literature" / "queries"
    fetch_papers.PAPERS_CACHE_DIR = layout.cache_root / "fulltext"


def seed_workspace_from_latest_draft(layout: OutputLayout):
    """Copy only reusable execution artifacts, never a prior final report."""
    if not layout.structured:
        return {"seeded": False, "reason": "legacy_flat_output_mode", "files": []}
    pointer = layout.latest_draft / "run_pointer.json"
    try:
        previous = json.loads(pointer.read_text(encoding="utf-8"))
        previous_workspace = Path(previous["workspace"])
    except (OSError, KeyError, json.JSONDecodeError):
        previous = {"run_id": "legacy-import"}
        previous_workspace = next(
            (
                candidate for candidate in (
                    layout.root,
                    layout.root / "customer-grade",
                )
                if candidate.exists()
                and any(candidate.glob("*_evidence_audit_backend.json"))
            ),
            None,
        )
        if previous_workspace is None:
            return {"seeded": False, "reason": "no_latest_draft_or_legacy_artifacts", "files": []}
    if not previous_workspace.exists() or previous_workspace.resolve() == layout.workspace.resolve():
        return {"seeded": False, "reason": "latest_workspace_unavailable", "files": []}
    patterns = (
        "*_evidence_audit_backend.json",
        "*_run_manifest.json",
        "*_missing_evidence_requests.json",
        "fetch_attempt_manifest.json",
        "database_attempts.jsonl",
    )
    copied = []
    for pattern in patterns:
        for source in previous_workspace.glob(pattern):
            if not source.is_file():
                continue
            destination = layout.workspace / source.name
            shutil.copy2(source, destination)
            copied.append(str(destination))
    return {
        "seeded": bool(copied),
        "reason": "latest_draft_reusable_artifacts" if copied else "no_reusable_artifacts",
        "source_run_id": previous.get("run_id"),
        "files": copied,
    }


def organize_legacy_outputs(outputs_root: Path):
    """Index legacy top-level artifacts without moving or deleting history."""
    outputs_root = Path(outputs_root).resolve()
    imported = outputs_root / "legacy" / "imported"
    imported.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest_path = imported / f"migration_manifest_{timestamp}.json"
    protected = {"runs", "latest", "legacy"}
    rows = []
    for path in sorted(outputs_root.iterdir()) if outputs_root.exists() else []:
        if path.name in protected:
            continue
        if path.is_file():
            rows.append({
                "legacy_path": str(path),
                "kind": "file",
                "sha256": sha256_file(path),
                "action": "indexed_in_place",
            })
    payload = {
        "schema_version": "2026-07-26.legacy-output-index-v1",
        "generated_at_utc": utc_now(),
        "outputs_root": str(outputs_root),
        "destructive_moves_performed": False,
        "published_projection_modified": False,
        "artifacts": rows,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path, payload


def build_execution_policy(args):
    """Freeze the normalized CLI configuration after mode expansion.

    The policy deliberately separates required-leaf-first scheduling from the
    breadth of a profile: the full profile may request optional evidence, but
    it must never stop prioritising the required score leaves.
    """
    run_profile = getattr(args, "run_profile", "ranking-reliability")
    if run_profile not in {"ranking-reliability", "full-phage-literature-profile"}:
        raise ValueError(f"Unsupported run profile for execution policy: {run_profile}")
    mode = getattr(args, "mode", "research")
    if mode not in PIPELINE_MODES:
        raise ValueError(f"Unsupported pipeline mode for execution policy: {mode}")
    report_audience = getattr(args, "report_audience", "client")
    if report_audience not in {"client", "developer"}:
        raise ValueError(f"Unsupported report audience for execution policy: {report_audience}")
    if getattr(args, "cached_report_only", False) and (
        getattr(args, "force_fetch", False)
        or getattr(args, "full_clean_rebuild", False)
        or getattr(args, "fetch_missing_ranking_critical", False)
    ):
        raise ValueError("cached report-only execution cannot request fresh evidence work")
    ranking_first = bool(getattr(args, "ranking_first", True))
    use_rag = bool(getattr(args, "use_rag", False))
    embedding_model_revision = str(
        getattr(args, "embedding_model_revision", evidence_audit.EMBED_MODEL_REVISION) or ""
    ).strip()
    if use_rag and embedding_model_revision.lower() in {"", "unspecified"}:
        raise ValueError(
            "--use-rag requires an explicit --embedding-model-revision so cached vectors "
            "remain reproducible when local model weights change"
        )
    return ExecutionPolicy(
        schema_version=EXECUTION_POLICY_SCHEMA_VERSION,
        run_profile=run_profile,
        mode=mode,
        report_audience=report_audience,
        ranking_first=ranking_first,
        required_leaf_first=True,
        fetch_ranking_critical_only=bool(getattr(args, "fetch_ranking_critical_only", False)),
        include_optional_separator_evidence=bool(getattr(args, "include_optional_separator_evidence", False)),
        cached_report_only=bool(getattr(args, "cached_report_only", False)),
        iterative_fetch_enabled=bool(getattr(args, "enable_iterative_fetch", False)),
        use_rag=use_rag,
        embedding_model_revision=embedding_model_revision,
        embedding_cache_reuse_policy=(
            "recompute_without_embedding_cache_reuse"
            if getattr(args, "no_embedding_cache_reuse", False)
            else "reuse_valid_keyed_vectors"
        ),
        full_clean_rebuild=bool(getattr(args, "full_clean_rebuild", False)),
    )


def execution_policy_for(args):
    policy = getattr(args, "execution_policy", None)
    if isinstance(policy, ExecutionPolicy):
        return policy
    return build_execution_policy(args)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sample_from_score(score_file: Path) -> str:
    return fetch_papers.score_sample_name(score_file)


def genomic_safety_score_from_file(score_file: Path):
    try:
        payload = json.loads(Path(score_file).read_text(encoding="utf-8"))
    except Exception:
        return None
    return compare_scores.get_score_value(payload.get("genomic_safety_score"))


def normalize_query_text(query: str) -> str:
    return " ".join(str(query or "").lower().split())


def query_hash(query: str) -> str:
    return hashlib.sha256(normalize_query_text(query).encode("utf-8")).hexdigest()


def evidence_request_id(sample: str, request: dict) -> str:
    if request.get("evidence_request_id"):
        return request["evidence_request_id"]
    payload = {
        "sample": sample,
        "claim_id": request.get("claim_id"),
        "claim_type": request.get("claim_type"),
        "needed_evidence_types": request.get("needed_evidence_types", []),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def cheap_score_arithmetic_check(payload: dict):
    raw = payload.get("raw_fields") or {}
    reported = compare_scores.get_score_value(payload.get("genomic_safety_score"))
    if reported is None:
        return {
            "status": "cannot_recompute",
            "passed": False,
            "reason": "missing_genomic_safety_score",
            "recomputed_genomic_safety_score": None,
        }
    hard_fields = ["integrase", "lysogeny", "recombinase", "transposase", "amr", "virulence"]
    if any(field not in raw for field in hard_fields):
        return {
            "status": "cannot_recompute",
            "passed": False,
            "reason": "missing_hard_safety_raw_fields",
            "recomputed_genomic_safety_score": None,
        }
    recomputed, penalty_reasons = evidence_audit.recompute_genomic_safety_from_raw(raw)
    if recomputed is None:
        return {
            "status": "cannot_recompute",
            "passed": False,
            "reason": "known_penalty_formula_unavailable",
            "recomputed_genomic_safety_score": None,
        }
    passed = abs(float(reported) - float(recomputed)) <= 0.011
    return {
        "status": "verified" if passed else "mismatch",
        "passed": passed,
        "reason": "cheap_known_penalty_formula",
        "reported_genomic_safety_score": reported,
        "recomputed_genomic_safety_score": recomputed,
        "penalty_reasons": penalty_reasons,
    }


def cheap_eligibility_audit(score_file: Path, min_genomic_safety_score=DEFAULT_MIN_GENOMIC_SAFETY_SCORE):
    sample = sample_from_score(score_file)
    result = {
        "sample": sample,
        "score_file": str(score_file),
        "genomic_safety_score": None,
        "threshold": min_genomic_safety_score,
        "parseable": False,
        "hard_safety_fields_exist": False,
        "cheap_score_sanity_check_passed": False,
        "exclusion_reason": None,
        "eligible": False,
    }
    try:
        payload = json.loads(Path(score_file).read_text(encoding="utf-8"))
        result["parseable"] = True
    except Exception as exc:
        result["exclusion_reason"] = f"unparseable_score_json: {exc}"
        return result

    sample = payload.get("sample") or sample
    raw = payload.get("raw_fields") or {}
    hard_fields = ["integrase", "lysogeny", "recombinase", "transposase", "amr", "virulence"]
    missing_hard_fields = [field for field in hard_fields if field not in raw]
    score = compare_scores.get_score_value(payload.get("genomic_safety_score"))
    arithmetic = cheap_score_arithmetic_check(payload)
    result.update({
        "sample": sample,
        "genomic_safety_score": score,
        "hard_safety_fields_exist": not missing_hard_fields,
        "missing_hard_safety_fields": missing_hard_fields,
        "score_arithmetic": arithmetic,
        "cheap_score_sanity_check_passed": bool(arithmetic.get("passed")),
    })
    if score is None:
        result["exclusion_reason"] = "missing_genomic_safety_score"
    elif missing_hard_fields:
        result["exclusion_reason"] = "missing_hard_safety_fields"
    elif score < min_genomic_safety_score:
        result["exclusion_reason"] = "below_minimum_genomic_safety_score"
    elif arithmetic.get("status") == "mismatch":
        result["exclusion_reason"] = "cheap_score_arithmetic_mismatch"
    else:
        result["eligible"] = True
        result["exclusion_reason"] = None
    return result


def score_file_in_customer_scope(score_file: Path, min_genomic_safety_score=DEFAULT_MIN_GENOMIC_SAFETY_SCORE):
    score = genomic_safety_score_from_file(score_file)
    return score is not None and score >= min_genomic_safety_score


def filter_score_files_for_customer_scope(score_files, min_genomic_safety_score=DEFAULT_MIN_GENOMIC_SAFETY_SCORE):
    included = []
    excluded = []
    eligibility_audits = []

    for score_file in score_files:
        eligibility = cheap_eligibility_audit(score_file, min_genomic_safety_score)
        eligibility_audits.append(eligibility)
        if eligibility.get("eligible"):
            included.append(score_file)
            continue
        excluded.append({
            "sample": eligibility.get("sample"),
            "score_file": str(score_file),
            "genomic_safety_score": eligibility.get("genomic_safety_score"),
            "threshold": min_genomic_safety_score,
            "minimum_genomic_safety_score": min_genomic_safety_score,
            "reason": eligibility.get("exclusion_reason"),
            "cheap_score_sanity_check_passed": eligibility.get("cheap_score_sanity_check_passed"),
            "hard_safety_fields_exist": eligibility.get("hard_safety_fields_exist"),
        })

    return {
        "minimum_genomic_safety_score": min_genomic_safety_score,
        "scope_rule": "cheap eligibility audit runs for every discovered score JSON before customer-scope exclusion",
        "included_score_files": [str(p) for p in included],
        "included_samples": [sample_from_score(p) for p in included],
        "excluded": excluded,
        "eligibility_audits": eligibility_audits,
        "included_count": len(included),
        "excluded_count": len(excluded),
    }, included


def audit_output_paths(outputs_dir: Path, sample: str):
    safe = evidence_audit.safe_filename(sample)
    return {
        "backend_json": str(outputs_dir / f"{safe}_evidence_audit_backend.json"),
        "markdown": str(outputs_dir / f"{safe}_evidence_audit.md"),
        "short_description": str(outputs_dir / f"{safe}_short_description.txt"),
    }


def evidence_processing_backlog(outputs_dir: Path, targeted_fetch_phase: dict):
    """Return exact-record work that must finish before the next query plan.

    The controller used to regard a directness survivor as a reason to search
    again even when its full text or claim judgment had not reached the audit
    backend.  That both wastes fetch budget and permits the score linker to
    race ahead of the scientific judgment.
    """
    pending = []
    outputs_dir = Path(outputs_dir)
    for completed in (targeted_fetch_phase or {}).get("completed") or []:
        sample = completed.get("sample")
        metadata_path = Path(completed.get("archive_dir") or completed.get("auto_evidence_dir") or "") / "metadata.json"
        if not metadata_path.exists() or not sample:
            continue
        metadata = load_json_file(metadata_path) or {}
        backend = load_json_file(Path(audit_output_paths(outputs_dir, sample)["backend_json"])) or {}
        judged_titles = set()
        judged_count_by_claim = {}
        claim_type_by_id = {}
        resolved_claim_ids = set()
        pending_claim_ids = set()
        for claim in backend.get("claim_audits") or []:
            claim_id = str(claim.get("claim_id") or "")
            claim_type_by_id[claim_id] = str(claim.get("claim_type") or "")
            consistency_status = str(
                (claim.get("paper_json_consistency") or {}).get("status")
                or claim.get("literature_consistency")
                or ""
            )
            if consistency_status in {"supports", "weakens", "contradicts"}:
                resolved_claim_ids.add(str(claim.get("claim_id") or ""))
            for item in (claim.get("paper_evidence_used") or []):
                if item.get("llm_judge_used"):
                    judged_count_by_claim[claim_id] = judged_count_by_claim.get(claim_id, 0) + 1
                item_route = str(
                    item.get("llm_paper_json_route")
                    or item.get("deterministic_paper_json_route")
                    or item.get("paper_json_route")
                    or ""
                )
                if (
                    item_route not in {"does_not_address_score_claim", "rejected_for_this_claim"}
                    and (
                        item.get("judgment_pending")
                        or item.get("ambiguous_material_applicability")
                        or item.get("applicability_judgment_status") == "pending"
                    )
                ):
                    pending_claim_ids.add(str(claim.get("claim_id") or ""))
                title = str(item.get("source_title") or item.get("title") or "").strip().lower()
                route = str(item.get("llm_paper_json_route") or item.get("deterministic_paper_json_route") or item.get("paper_json_route") or "")
                if title and route in {
                    "supports_score_claim", "weakens_score_claim", "contradicts_score_claim",
                    "does_not_address_score_claim", "rejected_for_this_claim",
                }:
                    judged_titles.add(title)
        resolved_claim_ids -= pending_claim_ids
        for record in metadata.get("records") or []:
            screen = record.get("pre_pdf_screen") or {}
            if not screen.get("metadata_identity_pass"):
                continue
            if str(record.get("triggered_by_claim_id") or "") in resolved_claim_ids:
                # Once a claim already has a consumed resolving judgment,
                # another directness survivor cannot block replanning for the
                # still-unresolved leaves. It remains in metadata for audit.
                continue
            title = str(record.get("title") or "").strip().lower()
            source_text = " ".join(
                str(record.get(field) or "")
                for field in ("title", "abstract", "snippet")
            )
            deterministic_terminal_fate = None
            if (
                screen.get("source_is_tool_component")
                or screen.get("source_is_component_or_family")
                or reference_identity.candidate_source_is_tool_or_component(
                    record.get("candidate_id") or sample,
                    source_text,
                )
            ):
                deterministic_terminal_fate = "rejected_wrong_identity"
            elif screen.get("metadata_identity_pass") is False:
                deterministic_terminal_fate = "rejected_wrong_identity"
            elif screen.get("domain_pass") is False:
                deterministic_terminal_fate = "rejected_wrong_domain"
            elif screen.get("directness_pass") is False:
                deterministic_terminal_fate = "accepted_context_only"
            if deterministic_terminal_fate:
                # These records already have a complete autonomous fate. They
                # remain in retrieval metadata and the canonical fate trace,
                # but must not stall an unrelated bounded query replan merely
                # because the audit backend did not serialize a paper row.
                continue
            attempts = (
                record.get("download_attempts") or record.get("fulltext_attempts")
                or record.get("html_fulltext_attempts") or []
            )
            obtained = bool(record.get("full_text_downloaded") or record.get("local_fulltext_path") or record.get("local_pdf_path"))
            if screen.get("selected_for_expensive_fulltext") and not (attempts or obtained):
                pending.append({
                    "sample": sample,
                    "record_title": record.get("title"),
                    "claim_id": record.get("triggered_by_claim_id"),
                    "state": "fulltext_attempt_pending",
                })
            elif screen.get("directness_pass") and title and title not in judged_titles:
                claim_id = str(record.get("triggered_by_claim_id") or "")
                models = backend.get("models") or {}
                limits = models.get("llm_judge_max_candidates_by_claim_type") or {}
                claim_bucket = evidence_audit.llm_judge_bucket_for_claim_type(
                    claim_type_by_id.get(claim_id) or record.get("triggered_by_claim_type") or ""
                )
                candidate_limit = int(
                    limits.get(
                        claim_bucket,
                        models.get("llm_judge_max_candidates_global", 0),
                    )
                    or 0
                )
                candidate_limit_exhausted = bool(
                    screen.get("llm_judgment_candidate")
                    and judged_count_by_claim.get(claim_id, 0) >= candidate_limit
                )
                # The full audit is the canonical scientific selector. Once
                # its requested full-text action has completed, an unselected
                # record has a terminal nonresolving disposition. Preserve a
                # separately explicit candidate-limit exhaustion, since that
                # is a policy blocker rather than scientific rejection.
                if (
                    not candidate_limit_exhausted
                    and (
                        not screen.get(
                            "selected_for_expensive_fulltext"
                        )
                        or attempts
                        or obtained
                    )
                ):
                    continue
                pending.append({
                    "sample": sample,
                    "record_title": record.get("title"),
                    "claim_id": claim_id or None,
                    "state": (
                        "judgment_candidate_limit_exhausted"
                        if candidate_limit_exhausted else
                        "claim_judgment_pending"
                    ),
                    "terminal_reason": (
                        "bounded_llm_candidates_per_claim_exhausted"
                        if candidate_limit_exhausted else None
                    ),
                    "llm_candidate_limit": candidate_limit,
                    "llm_candidates_judged": judged_count_by_claim.get(claim_id, 0),
                })
    for sample in sorted({str(item.get("sample")) for item in (targeted_fetch_phase or {}).get("completed") or [] if item.get("sample")}):
        saved_manifest = load_json_file(manifest_path_for_sample(outputs_dir, sample)) or {}
        for item in audit_backend_pending_work(outputs_dir, sample, saved_manifest):
            pending.append({"sample": sample, **item})
    priority = {
        "unjudged_material_applicability": 0,
        "unjudged_material_passage": 0,
        "retryable_judgment_failure": 1,
        "non_executable_judgment_failure": 1,
        "automated_adjudication_pending": 2,
        "required_fulltext_unfinished": 3,
        "fulltext_attempt_pending": 3,
        "pending_fulltext_action": 3,
        "citation_chain_pending": 4,
        "database_action_pending": 5,
        "accepted_unexecuted_replan": 6,
    }
    deduplicated = []
    seen = set()
    for item in sorted(pending, key=lambda row: (priority.get(row.get("state"), 99), str(row.get("sample")), str(row.get("claim_id")))):
        key = json.dumps(item, sort_keys=True, default=str)
        if key not in seen:
            deduplicated.append(item)
            seen.add(key)
    return {
        "pending": deduplicated,
        "clear_for_replan": not deduplicated,
        "policy": "process_exact_identity_records_then_fulltexts_then_passages_then_judgments_before_next_query_plan",
    }


LLM_DEPENDENT_BACKLOG_STATES = {
    "claim_judgment_pending",
    "retryable_judgment_failure",
    "non_executable_judgment_failure",
    "unjudged_material_applicability",
    "unjudged_material_passage",
    "automated_adjudication_pending",
    "judgment_candidate_limit_exhausted",
}


def partition_non_executable_llm_backlog(pending, llm_stop_reason):
    """Keep exhausted LLM work visible without starving other leaf actions."""
    pending = list(pending or [])
    if not llm_stop_reason:
        return pending, []
    blocking = []
    deferred = []
    for item in pending:
        if item.get("state") in LLM_DEPENDENT_BACKLOG_STATES:
            deferred.append({
                **item,
                "execution_state": "deferred_technical_blocker",
                "technical_blocker_reason": llm_stop_reason,
            })
        else:
            blocking.append(item)
    return blocking, deferred


def sha256_file(path: Path):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_level_input_manifest(score_files, reports_dir: Path) -> dict:
    """Bind the run to every discovered score input with one ordered hash."""
    reports_dir = Path(reports_dir).resolve()
    records = []
    for score_file in sorted(
        (Path(path).resolve() for path in score_files),
        key=lambda path: (sample_from_score(path), path.name),
    ):
        candidate_id = sample_from_score(score_file)
        try:
            relative_identity = score_file.relative_to(reports_dir).as_posix()
        except ValueError:
            relative_identity = score_file.name
        records.append({
            "candidate_id": candidate_id,
            "source_identity": f"score-input://{relative_identity}",
            "run_relative_source_identity": relative_identity,
            "sha256": sha256_file(score_file),
            "schema_adapter": SCORE_SCHEMA_ADAPTER,
            "schema_adapter_version": SCORE_SCHEMA_ADAPTER_VERSION,
        })
    aggregate_payload = {
        "schema_version": RUN_INPUT_MANIFEST_VERSION,
        "ordered_inputs": [
            {
                key: record.get(key)
                for key in (
                    "candidate_id",
                    "source_identity",
                    "sha256",
                    "schema_adapter",
                    "schema_adapter_version",
                )
            }
            for record in records
        ],
    }
    aggregate_hash = (
        hashlib.sha256(
            json.dumps(
                aggregate_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        if records
        else None
    )
    return {
        "schema_version": RUN_INPUT_MANIFEST_VERSION,
        "hash_algorithm": "sha256",
        "aggregate_semantics": (
            "sha256_of_canonical_json_over_ordered_candidate_source_hash_"
            "and_schema_adapter_records"
        ),
        "input_count": len(records),
        "input_files": records,
        "score_json_hash": aggregate_hash,
        "multi_input_score_hash": {
            "version": RUN_INPUT_MANIFEST_VERSION,
            "sha256": aggregate_hash,
        },
    }


def hash_existing_files(paths):
    digest = hashlib.sha256()
    found = []
    for path in sorted(Path(p) for p in paths if Path(p).exists()):
        if not path.is_file():
            continue
        file_hash = sha256_file(path)
        found.append({"path": str(path), "sha256": file_hash})
        digest.update(str(path).encode("utf-8"))
        digest.update(str(file_hash).encode("utf-8"))
    return {
        "combined_sha256": digest.hexdigest() if found else None,
        "files": found,
    }


def manual_papers_fingerprint(base_dir: Path):
    papers_dir = base_dir / "papers"
    if not papers_dir.exists():
        return {"combined_sha256": None, "files": []}
    return hash_existing_files(
        p for p in papers_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
    )


def metadata_file_for_sample(base_dir: Path, sample: str):
    safe = evidence_audit.safe_filename(sample)
    candidates = [
        Path(fetch_papers.ARCHIVE_DIR) / safe / "metadata.json",
        Path(fetch_papers.BATCH_RUNS_DIR) / safe / "metadata.json",
        Path(fetch_papers.AUTO_DIR) / "metadata.json",
        base_dir / "papers_auto" / "archive" / safe / "metadata.json",
        base_dir / "papers_auto" / "batch_runs" / safe / "metadata.json",
        base_dir / "papers_auto" / "current" / "metadata.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def effective_optional_llm_candidate_limit(args, category):
    value = getattr(args, f"llm_judge_max_candidates_{category}", None)
    if value is not None:
        return max(0, int(value))
    if getattr(args, "include_optional_separator_evidence", False):
        return None
    return 0


def audit_settings_fingerprint(args, use_llm_judge: bool, llm_judge_model: str):
    payload = {
        "manifest_version": RUN_MANIFEST_VERSION,
        "embed_model": args.embed_model,
        "embedding_model_revision": getattr(args, "embedding_model_revision", evidence_audit.EMBED_MODEL_REVISION),
        "embedding_batch_size": int(getattr(args, "embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE) or 1),
        "top_k": args.top_k,
        "ignore_manual_papers": args.ignore_manual_papers,
        "use_rag": args.use_rag,
        "use_llm_judge": use_llm_judge,
        "llm_judge_model": llm_judge_model,
        "judge_finalists_only": bool(getattr(args, "judge_finalists_only", True)),
        "allow_non_finalist_llm_debug_judging": bool(getattr(args, "allow_non_finalist_llm_debug_judging", False)),
        "llm_timeout": getattr(args, "llm_timeout", evidence_audit.LLM_JUDGE_TIMEOUT_SECONDS),
        "llm_judge_max_candidates": getattr(args, "llm_judge_max_candidates", evidence_audit.LLM_JUDGE_MAX_CANDIDATES),
        "llm_judge_max_candidates_by_claim_type": {
            "safety": getattr(args, "llm_judge_max_candidates_safety", None),
            "pipeline": getattr(args, "llm_judge_max_candidates_pipeline", None),
            "host": effective_optional_llm_candidate_limit(args, "host"),
            "therapy": effective_optional_llm_candidate_limit(args, "therapy"),
            "ranking": effective_optional_llm_candidate_limit(args, "ranking"),
            "contradiction": getattr(args, "llm_judge_max_candidates_contradiction", None),
        },
        "verify_metadata_online": args.verify_metadata_online,
        "evidence_policy_version": getattr(evidence_audit.evidence_policy, "POLICY_VERSION", None),
        "audit_schema_version": getattr(evidence_audit, "AUDIT_SCHEMA_VERSION", None),
        "claim_classifier_version": CLAIM_CLASSIFIER_VERSION,
        "evidence_routing_version": EVIDENCE_ROUTING_VERSION,
        "llm_judge_prompt_version": getattr(evidence_audit, "LLM_JUDGE_PROMPT_VERSION", None) if use_llm_judge else None,
        "min_genomic_safety_score": getattr(args, "min_genomic_safety_score", DEFAULT_MIN_GENOMIC_SAFETY_SCORE),
    }
    raw = json.dumps(payload, sort_keys=True)
    return {
        "settings": payload,
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }


def build_run_manifest(args, score_file: Path, sample: str, use_llm_judge: bool, llm_judge_model: str):
    base_dir = Path(args.reports_dir).resolve().parent
    metadata_file = metadata_file_for_sample(base_dir, sample)
    settings = audit_settings_fingerprint(args, use_llm_judge, llm_judge_model)
    return {
        "manifest_version": RUN_MANIFEST_VERSION,
        "sample": sample,
        "score_file": str(score_file),
        "score_sha256": sha256_file(score_file),
        "auto_evidence_metadata_file": str(metadata_file) if metadata_file.exists() else None,
        "auto_evidence_metadata_sha256": sha256_file(metadata_file),
        "manual_papers": manual_papers_fingerprint(base_dir),
        "settings": settings["settings"],
        "settings_sha256": settings["sha256"],
    }


def manifest_path_for_sample(outputs_dir: Path, sample: str):
    return outputs_dir / f"{evidence_audit.safe_filename(sample)}_run_manifest.json"


MATERIAL_SCORE_CLAIM_TYPES = {
    "amr_virulence", "amr_virulence_absence", "lifestyle_safety",
    "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
    "transduction_safety", "transduction_safety_absence", "hard_safety",
}


def audit_backend_pending_work(outputs_dir: Path, sample: str, manifest: dict | None = None):
    """Return work states that make a cached backend scientifically non-reusable."""
    backend_path = Path(audit_output_paths(outputs_dir, sample)["backend_json"])
    backend = load_json_file(backend_path) or {}
    pending = []
    for claim in backend.get("claim_audits") or []:
        claim_type = str(claim.get("claim_type") or "")
        if claim_type not in MATERIAL_SCORE_CLAIM_TYPES:
            continue
        for item in claim.get("paper_evidence_used") or []:
            status = str(item.get("judgment_status") or item.get("llm_status") or "")
            route = str(
                item.get("llm_paper_json_route")
                or item.get("deterministic_paper_json_route")
                or item.get("paper_json_route")
                or ""
            )
            if status in {"timeout_retryable", "technical_error", "error"}:
                pending.append({"state": "retryable_judgment_failure", "claim_id": claim.get("claim_id")})
            elif status in {"timeout_exhausted", "skipped_runtime_budget"}:
                pending.append({"state": "non_executable_judgment_failure", "claim_id": claim.get("claim_id")})
            elif (
                route not in {"does_not_address_score_claim", "rejected_for_this_claim"}
                and (
                    item.get("judgment_pending")
                    or item.get("ambiguous_material_applicability")
                    or item.get("applicability_judgment_status") == "pending"
                )
            ):
                pending.append({"state": "unjudged_material_applicability", "claim_id": claim.get("claim_id")})
            elif (
                route not in {"does_not_address_score_claim", "rejected_for_this_claim"}
                and
                item.get("full_text_review_required")
                and not item.get("fulltext_checked")
                and not item.get("pdf_or_fulltext_checked")
                and item.get("fulltext_terminal_fate") not in {
                    "terminal_fulltext_unavailable", "terminal_unavailable",
                }
            ):
                pending.append({"state": "required_fulltext_unfinished", "claim_id": claim.get("claim_id")})
            elif (
                item.get("manual_review_required")
                and not item.get("llm_verdict_consumed")
                and item.get("automated_final_fate") not in LLM_TRIAGE_DECISIONS
            ):
                pending.append({
                    "state": "automated_adjudication_pending",
                    "claim_id": claim.get("claim_id"),
                })
            elif (
                item.get("claim_addressing_passage")
                and not item.get("llm_judge_used")
                and item.get("paper_json_route") in {"requires_full_text_for_score_claim", "supports_context_only"}
            ):
                pending.append({"state": "unjudged_material_passage", "claim_id": claim.get("claim_id")})
    for request in (backend.get("iterative_evidence_requests") or {}).get("requests") or []:
        if request.get("accepted_replan") and not request.get("executed"):
            pending.append({"state": "accepted_unexecuted_replan", "claim_id": request.get("claim_id")})
    metadata_path = Path((manifest or {}).get("auto_evidence_metadata_file") or "")
    metadata = load_json_file(metadata_path) if str(metadata_path) else None
    for record in (metadata or {}).get("records") or []:
        screen = record.get("pre_pdf_screen") or {}
        attempts = record.get("download_attempts") or record.get("fulltext_attempts") or record.get("html_fulltext_attempts") or []
        obtained = record.get("full_text_downloaded") or record.get("local_fulltext_path") or record.get("local_pdf_path")
        terminal = record.get("fulltext_terminal_fate") in {
            "terminal_fulltext_unavailable", "terminal_unavailable",
        }
        if screen.get("selected_for_expensive_fulltext") and not (attempts or obtained or terminal):
            pending.append({"state": "pending_fulltext_action", "record_title": record.get("title")})
    return pending


def process_evidence_processing_backlog(args, gate: dict, targeted_fetch_phase: dict, score_file_by_path: dict):
    """Drain retrieved evidence before any controller is allowed to search again."""
    judgment_capacity = ensure_judgment_capacity_for_pending_ambiguity(args, gate.get("pending") or [])
    fulltext_results = []
    for completed in (targeted_fetch_phase or {}).get("completed") or []:
        metadata_path = Path(completed.get("archive_dir") or completed.get("auto_evidence_dir") or "") / "metadata.json"
        if metadata_path.exists():
            result = fetch_papers.process_pending_fulltext_actions(metadata_path)
            if result.get("attempted"):
                fulltext_results.append({"sample": completed.get("sample"), **result})
    pending_samples = {str(item.get("sample")) for item in gate.get("pending") or [] if item.get("sample")}
    score_files = [
        score_file for score_file in score_file_by_path.values()
        if sample_from_score(score_file) in pending_samples
    ]
    audit_phase = (
        run_audit_phase(args, score_files, phase_name="backlog_judgment_audit", force=True, audit_mode="full")
        if score_files else
        {"skipped": True, "completed": [], "failures": [], "timing": []}
    )
    refreshed = evidence_processing_backlog(Path(args.outputs_dir), targeted_fetch_phase)
    terminal_deferred = [
        {
            **item,
            "execution_state": "deferred_resource_limit",
            "technical_blocker_reason": item.get("terminal_reason"),
        }
        for item in refreshed.get("pending") or []
        if item.get("state") == "judgment_candidate_limit_exhausted"
    ]
    actionable_pending = [
        item for item in refreshed.get("pending") or []
        if item.get("state") != "judgment_candidate_limit_exhausted"
    ]
    llm_stop_reason = evidence_audit.live_llm_budget_stop_reason()
    judgment_executable = bool(
        judgment_capacity["eligible_ambiguous_material_evidence"]
        and judgment_capacity["llm_requested"]
        and not judgment_capacity["explicitly_disabled"]
        and judgment_capacity["global_live_budget_remaining"]
    )
    if llm_stop_reason:
        blocking_pending, deferred_judgments = partition_non_executable_llm_backlog(
            actionable_pending,
            llm_stop_reason,
        )
    elif judgment_capacity["eligible_ambiguous_material_evidence"] and not judgment_executable:
        llm_stop_reason = (
            "llm_judgment_explicitly_disabled"
            if judgment_capacity["explicitly_disabled"] else
            "llm_judgment_not_requested"
            if not judgment_capacity["llm_requested"] else
            "llm_live_budget_unavailable"
        )
        deferred_judgments = [
            item for item in actionable_pending
            if item.get("state") in LLM_DEPENDENT_BACKLOG_STATES
        ]
        blocking_pending = [
            item for item in actionable_pending
            if item not in deferred_judgments
        ]
    else:
        blocking_pending = list(actionable_pending)
        deferred_judgments = []
    deferred_judgments = terminal_deferred + deferred_judgments
    return {
        "priority_order": [
            "unjudged_relevant_passages", "retryable_judgment_failures",
            "automated_adjudication_candidates",
            "eligible_fulltext_retrieval", "citation_chaining", "authoritative_database_actions",
            "new_searches", "optional_ranking_or_therapy_work",
        ],
        "fulltext_results": fulltext_results,
        "judgment_capacity": judgment_capacity,
        "audit_phase": audit_phase,
        "pending_before": list(gate.get("pending") or []),
        "pending_after": list(refreshed.get("pending") or []),
        "blocking_pending_after": blocking_pending,
        "blocking_after": blocking_pending,
        "deferred_non_executable_judgments": deferred_judgments,
        "llm_stop_reason": llm_stop_reason,
        "clear_for_replan": not blocking_pending,
    }


def ensure_judgment_capacity_for_pending_ambiguity(args, pending_work):
    """Repair a zero soft allocation only for eligible material ambiguity.

    This never enables an LLM the caller disabled and never increases a hard
    global limit.  It merely prevents a requested, available judge from being
    starved by an accidental per-claim zero while real ambiguity is pending.
    """
    eligible = any(
        item.get("state") in {
            "claim_judgment_pending",
            "unjudged_material_applicability", "unjudged_material_passage",
            "automated_adjudication_pending", "retryable_judgment_failure",
        }
        for item in pending_work or []
    )
    llm_requested = bool(getattr(args, "use_llm_judge", False) or getattr(args, "use_qwen8_judge", False))
    explicitly_disabled = bool(getattr(args, "disable_llm_judge", False))
    global_remaining = int(getattr(args, "max_live_llm_calls_total", 0) or 0) > 0
    before = int(getattr(args, "max_llm_calls_per_claim", 0) or 0)
    repaired = bool(eligible and llm_requested and not explicitly_disabled and global_remaining and before == 0)
    if repaired:
        args.max_llm_calls_per_claim = 1
        args.max_llm_judgments_per_claim = max(
            1, int(getattr(args, "max_llm_judgments_per_claim", 0) or 0)
        )
        args.resolved_resource_policy = resolved_research_resource_policy(args)
    return {
        "eligible_ambiguous_material_evidence": eligible,
        "llm_requested": llm_requested,
        "explicitly_disabled": explicitly_disabled,
        "global_live_budget_remaining": global_remaining,
        "judgment_attempts_before": before,
        "judgment_attempts_after": int(getattr(args, "max_llm_calls_per_claim", 0) or 0),
        "soft_allocation_repaired": repaired,
        "reason": (
            "eligible_ambiguity_with_requested_judge_and_global_budget"
            if repaired else
            "no_eligible_repair_condition"
        ),
    }


def audit_manifest_matches(outputs_dir: Path, sample: str, manifest: dict):
    manifest_path = manifest_path_for_sample(outputs_dir, sample)
    backend_path = Path(audit_output_paths(outputs_dir, sample)["backend_json"])
    if not manifest_path.exists() or not backend_path.exists():
        return False
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    comparable = dict(previous)
    comparable.pop("generated_at_utc", None)
    comparable.pop("audit_outputs", None)
    return comparable == manifest


def audit_can_skip(outputs_dir: Path, sample: str, manifest: dict):
    return (
        audit_manifest_matches(outputs_dir, sample, manifest)
        and not audit_backend_pending_work(outputs_dir, sample, manifest)
    )


def write_run_manifest(outputs_dir: Path, sample: str, manifest: dict):
    payload = {
        **manifest,
        "generated_at_utc": utc_now(),
        "audit_outputs": audit_output_paths(outputs_dir, sample),
    }
    path = manifest_path_for_sample(outputs_dir, sample)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def audit_backend_counters(outputs_dir: Path, sample: str):
    path = Path(audit_output_paths(outputs_dir, sample)["backend_json"])
    if not path.exists():
        return {}
    try:
        backend = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    requests_out = backend.get("iterative_evidence_requests", {}).get("requests", [])
    return {
        "llm_judge": backend.get("performance_counters", {}).get("llm_judge", {}),
        "missing_evidence_request_count": len(requests_out),
    }


def load_json_file(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def audit_backend_is_current(outputs_dir: Path, sample: str, manifest: dict):
    backend_path = Path(audit_output_paths(outputs_dir, sample)["backend_json"])
    return backend_path.exists() and audit_can_skip(outputs_dir, sample, manifest)


def regenerate_report_outputs_from_backend(outputs_dir: Path, sample: str):
    backend_path = Path(audit_output_paths(outputs_dir, sample)["backend_json"])
    if not backend_path.exists():
        return {"regenerated": False, "reason": "backend_missing"}
    try:
        backend = json.loads(backend_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"regenerated": False, "reason": f"backend_unreadable: {exc}"}
    if backend.get("audit_mode") == "plan_only":
        return {"regenerated": False, "reason": "plan_only_backend_has_no_final_report"}
    required_fields = {"phage_id", "claim_audits", "classification", "evidence_validation", "human_readable"}
    missing = sorted(field for field in required_fields if field not in backend)
    if missing:
        return {
            "regenerated": False,
            "reason": "backend_missing_markdown_fields",
            "missing_fields": missing,
        }

    try:
        evidence_validation = backend.get("evidence_validation") or {}
        signature = evidence_validation.get("candidate_evidence_signature")
        refs = evidence_validation.get("evidence_references") or []
        score_audit = backend.get("score_audit") or {}
        if not signature:
            signature = evidence_audit.build_candidate_evidence_signature(
                backend.get("phage_id") or sample,
                refs,
                score_audit,
            )
            evidence_validation["candidate_evidence_signature"] = signature
            backend["evidence_validation"] = evidence_validation
        description = evidence_audit.generate_short_description(
            sample=backend.get("phage_id") or sample,
            score_json=backend.get("genomic_prediction") or {},
            validation_profile=evidence_validation.get("validation_profile") or {},
            classification=backend.get("classification") or {},
            warnings=backend.get("internal_consistency_warnings") or [],
            refs=refs,
            score_audit=score_audit,
            candidate_evidence_signature=signature,
        )
        backend.setdefault("human_readable", {})["text_description"] = description
        backend_path.write_text(json.dumps(backend, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        return {
            "regenerated": False,
            "reason": f"description_regeneration_failed: {exc}",
        }

    outputs = audit_output_paths(outputs_dir, sample)
    md_path = Path(outputs["markdown"])
    txt_path = Path(outputs["short_description"])
    try:
        evidence_audit.write_markdown_report(md_path, backend)
    except Exception as exc:
        return {
            "regenerated": False,
            "reason": f"markdown_renderer_failed: {exc}",
        }
    description = backend.get("human_readable", {}).get("text_description")
    if description is not None:
        txt_path.write_text(str(description), encoding="utf-8")
    return {
        "regenerated": True,
        "markdown": str(md_path),
        "short_description": str(txt_path),
    }


def _request_identity(sample: str, request: dict):
    if request.get("evidence_request_id"):
        return ("evidence_request_id", request.get("evidence_request_id"))
    return (
        "claim",
        sample,
        request.get("claim_id"),
        request.get("claim_type"),
        tuple(request.get("needed_evidence_types", []) or []),
    )


def audit_request_consistency(outputs_dir: Path, sample: str):
    safe = evidence_audit.safe_filename(sample)
    plan_backend = load_json_file(outputs_dir / f"{safe}_plan_only_audit_backend.json") or {}
    full_backend = load_json_file(Path(audit_output_paths(outputs_dir, sample)["backend_json"])) or {}
    plan_requests = (
        plan_backend.get("iterative_evidence_requests", {}).get("requests", [])
        if isinstance(plan_backend, dict)
        else []
    )
    full_requests = (
        full_backend.get("iterative_evidence_requests", {}).get("requests", [])
        if isinstance(full_backend, dict)
        else []
    )
    full_keys = {_request_identity(sample, request) for request in full_requests}
    removed = []
    for request in plan_requests:
        if _request_identity(sample, request) in full_keys:
            continue
        removed.append({
            "claim_id": request.get("claim_id"),
            "evidence_request_id": request.get("evidence_request_id"),
            "claim_type": request.get("claim_type"),
            "priority": request.get("priority"),
            "reason": (
                "removed_after_full_source_audit; plan_only is conservative and full audit "
                "can resolve, downgrade, or de-duplicate provisional evidence requests"
            ),
        })
    return {
        "plan_only_request_count": len(plan_requests),
        "full_audit_request_count": len(full_requests),
        "requests_removed_after_full_audit": removed,
    }


def request_path_for_sample(outputs_dir: Path, sample: str):
    return outputs_dir / f"{evidence_audit.safe_filename(sample)}_missing_evidence_requests.json"


def targeted_query_plan_path(outputs_dir: Path, sample: str):
    return outputs_dir / f"{evidence_audit.safe_filename(sample)}_targeted_fetch_plan.json"


def load_missing_evidence_requests(outputs_dir: Path, sample: str):
    path = request_path_for_sample(outputs_dir, sample)
    if not path.exists():
        return path, {"sample": sample, "requests": []}
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return path, {"sample": sample, "requests": [], "load_error": str(exc)}


def _contains_any_text(values, terms):
    haystack = " ".join(str(value or "") for value in values).lower()
    return any(term in haystack for term in terms)


def classify_request_gap_type(request: dict):
    claim_type = request.get("claim_type")
    needed = request.get("needed_evidence_types", []) or []
    reason = request.get("reason", "")
    claim_id = request.get("claim_id", "")
    text_values = [claim_type, reason, claim_id, " ".join(map(str, needed))]

    adjudication_terms = {
        "manual review",
        "automated adjudication",
        "hypothetical protein",
        "hypothetical proteins",
        "borderline",
    }
    pipeline_metadata_terms = {
        "amr database",
        "database name",
        "database names",
        "database version",
        "database versions",
        "search threshold",
        "search thresholds",
        "annotation provenance",
        "annotation tool",
        "annotation tool versions",
        "pipeline provenance",
    }
    non_fetchable_metadata_terms = {
        "metadata json",
        "metadata.json",
        "host metadata json",
        "annotation provenance",
    }

    if request.get("request_type"):
        return request["request_type"]
    if request.get("semantic_domain") == "unmapped_material" or request.get("completion_blocking"):
        return "schema_adapter_gap"
    if _contains_any_text(text_values, adjudication_terms):
        return "automated_adjudication_gap"
    if (
        claim_type in {"genome_quality", "lifestyle_safety", "amr_virulence", "annotation_completeness", "core_phage_biology"}
        or _contains_any_text(text_values, pipeline_metadata_terms)
    ):
        return "pipeline_provenance_gap"
    if _contains_any_text(text_values, non_fetchable_metadata_terms):
        return "non_fetchable_metadata_gap"
    if (
        claim_type in {"host_evidence", "therapeutic_interpretation", "ranking_claim"}
        and request.get("priority") == "high"
        and request.get("suggested_queries")
    ):
        return "fetchable_literature_gap"
    return "non_fetchable_metadata_gap"


def required_route_for_request(request: dict) -> str:
    claim_type = request.get("claim_type")
    semantic_domain = request.get("semantic_domain")
    request_type = request.get("request_type") or classify_request_gap_type(request)
    if request_type == "schema_adapter_gap" or request.get("semantic_domain") == "unmapped_material":
        return "automated_adjudication_route"
    if request_type == "automated_adjudication_gap":
        return "automated_adjudication_route"
    if (
        semantic_domain in {"genome_quality", "annotation"}
        or claim_type in {"genome_quality", "annotation_completeness", "core_phage_biology"}
    ):
        return "external_database_route"
    # Biological score leaves execute both evidence channels. This request is
    # the literature action; build_evidence_need_plan independently emits the
    # authoritative database action using the same leaf identity.
    if request.get("database_evidence_required") and request.get("required_leaf_execution"):
        return "external_literature_route"
    if claim_type in {"host_evidence"}:
        return "external_experimental_route"
    if claim_type in {"therapeutic_interpretation"}:
        return "external_experimental_route"
    if claim_type in {"ranking_claim"}:
        return "external_literature_route"
    if claim_type in {"amr_virulence", "amr_virulence_absence", "transduction_safety", "transduction_safety_absence"}:
        return "external_database_route"
    if claim_type in {"lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence"}:
        return "external_literature_route"
    if request_type == "pipeline_provenance_gap":
        return "internal_provenance_route"
    return "external_literature_route"


EXECUTOR_REGISTRY = {
    "external_literature_route": {
        "executor": "pubmed_europe_pmc_literature_fetcher",
        "available": True,
        "execution_kind": "literature",
    },
    "external_database_route": {
        "executor": "authoritative_genome_database_executor",
        "available": True,
        "execution_kind": "database",
    },
    "external_experimental_route": {
        "executor": "non_executable_experimental_requirement",
        "available": False,
        "execution_kind": "experimental",
    },
    "internal_provenance_route": {
        "executor": "local_provenance_reader",
        "available": False,
        "execution_kind": "provenance",
    },
    "automated_adjudication_route": {
        "executor": "automated_evidence_adjudicator",
        "available": True,
        "execution_kind": "structured_judgment",
    },
}


def executor_for_route(route_type: str) -> dict:
    return dict(EXECUTOR_REGISTRY.get(route_type) or {
        "executor": "unregistered_route",
        "available": False,
        "execution_kind": "blocked",
    })


def blocked_route_reason(route_type: str) -> str:
    return {
        "external_database_route": "authoritative_database_lookup_required",
        "external_experimental_route": "experimental_evidence_required",
        "internal_provenance_route": "blocked_missing_provenance_executor",
        "automated_adjudication_route": "automated_adjudication_required",
    }.get(route_type, "blocked_missing_route_executor")


def planner_stop_reason_for_request(request: dict) -> str | None:
    if request.get("fetch_allowed"):
        return None
    request_type = request.get("request_type") or classify_request_gap_type(request)
    if request_type == "pipeline_provenance_gap":
        return "requires_structured_provenance_not_literature"
    if request_type == "automated_adjudication_gap":
        return "automated_adjudication_required"
    if request_type == "non_fetchable_metadata_gap":
        return "non_ranking_or_metadata_gap_not_fetchable"
    return f"{request_type}_not_fetchable"


def arg_or_default(args, name: str, default):
    value = getattr(args, name, None)
    return default if value is None else value


OPTIONAL_SEPARATOR_CLAIM_TYPES = {"host_evidence", "therapeutic_interpretation"}
SCORE_CRITICAL_CLAIM_TYPES = {
    "amr_virulence",
    "amr_virulence_absence",
    "temperate_lifestyle_risk",
    "temperate_lifestyle_risk_absence",
    "lifestyle_safety",
    "transduction_safety",
    "transduction_safety_absence",
    "hard_safety",
    "genome_quality",
    "annotation_completeness",
    "score_reliability",
    "score_provenance",
}


def precision_literature_mode_enabled(args) -> bool:
    return bool(
        getattr(args, "attempt_literature_90_for_targetable_claims", False)
        or getattr(args, "precision_profile", "standard") == "literature-90"
    )


def configure_effective_literature_iteration(args):
    effective_literature_90 = bool(
        precision_literature_mode_enabled(args)
        or getattr(args, "fetch_missing_ranking_critical", False)
    )
    args.effective_precision_profile = (
        "literature-90"
        if effective_literature_90 else
        getattr(args, "requested_precision_profile", getattr(args, "precision_profile", "standard"))
    )
    if not effective_literature_90:
        args.iterative_fetch_disabled_reason = None
        return
    if getattr(args, "disable_iterative_fetch", False):
        args.enable_iterative_fetch = False
        args.iterative = False
        args.iterative_fetch_disabled_reason = "explicitly_disabled_by_cli"
        return
    args.enable_iterative_fetch = True
    args.iterative_fetch_disabled_reason = None
    # The registered score-search ladder contains eight materially distinct
    # strategies.  A 0.90 run must be able to execute all eight before it can
    # describe direct evidence as exhausted; two/four iteration defaults made
    # that target mechanically unreachable.
    args.base_max_targeted_iterations = max(3, int(getattr(args, "max_targeted_iterations", 2) or 2))
    args.adaptive_max_targeted_iterations = max(8, args.base_max_targeted_iterations)
    args.adaptive_extension_enabled = True
    args.base_max_records_per_iteration = 8
    args.adaptive_max_records_per_iteration = 20
    args.base_max_fulltexts_per_claim = 4
    args.adaptive_max_fulltexts_per_claim = 20
    args.base_max_live_llm_per_claim = 4
    args.adaptive_max_live_llm_per_claim = 4
    # These are controller guards, not confidence inputs.  They ensure a
    # requested 0.90 validation attempt has enough capacity to execute the
    # registered strategies, retrieve decisive full text, and replan rather
    # than calling a small per-leaf cap scientific exhaustion.
    args.max_total_improvement_seconds = max(
        2700, int(getattr(args, "max_total_improvement_seconds", 2700) or 2700)
    )
    args.max_backend_queries_total = max(
        600, int(getattr(args, "max_backend_queries_total", 0) or 0)
    )
    args.max_llm_query_replans_per_claim = max(
        3, int(getattr(args, "max_llm_query_replans_per_claim", 1) or 1)
    )
    if getattr(args, "max_fetch_iterations_per_claim", None) is None:
        args.max_fetch_iterations_per_claim = 3
    if getattr(args, "max_queries_per_iteration", None) is None:
        args.max_queries_per_iteration = 2
    if getattr(args, "max_records_per_iteration", None) is None:
        args.max_records_per_iteration = 8
    if getattr(args, "max_fulltexts_per_claim", None) is None:
        args.max_fulltexts_per_claim = 4
    if getattr(args, "max_live_llm_per_claim", None) is None:
        args.max_live_llm_per_claim = 4


def independent_sequence_screen_configuration(args):
    """Return the explicit pinned external genome-screening contract."""
    return {
        "amrfinder_executable": getattr(args, "amrfinder_executable", None),
        "amrfinder_database": getattr(args, "amrfinder_database", None),
        "amrfinder_database_version": getattr(
            args, "amrfinder_database_version", None,
        ),
        "amrfinder_database_date": getattr(
            args, "amrfinder_database_date", None,
        ),
        "amrfinder_expected_version": screening_capabilities.PINNED_AMRFINDER_VERSION,
        "amrfinder_threads": getattr(args, "amrfinder_threads", 1),
        "pharokka_executable": getattr(args, "pharokka_executable", None),
        "pharokka_database": getattr(args, "pharokka_database", None),
        "pharokka_database_version": getattr(
            args, "pharokka_database_version", None,
        ),
        "pharokka_database_date": getattr(
            args, "pharokka_database_date", None,
        ),
        "pharokka_expected_version": screening_capabilities.PINNED_PHAROKKA_VERSION,
        "pharokka_threads": getattr(args, "pharokka_threads", 1),
        "pharokka_evalue": getattr(args, "pharokka_evalue", "1e-05"),
        "timeout_seconds": getattr(args, "independent_screen_timeout", 300),
        "lysogeny_screen_timeout": getattr(
            args, "lysogeny_screen_timeout", 600,
        ),
        "screening_cache_dir": getattr(args, "screening_cache_dir", None),
        "capability_snapshot": getattr(
            args, "screening_capability_snapshot", None,
        ),
        "saved_reference_fixture_dir": getattr(
            args, "genome_reference_fixture_dir", None,
        ),
    }


def request_has_direct_separator_intent(request: dict) -> bool:
    if request.get("direct_separator_target") or request.get("pairwise_separator_target"):
        return True
    text = " ".join(
        str(request.get(field) or "")
        for field in (
            "claim_id",
            "claim",
            "claim_type",
            "evidence_type",
            "request_type",
            "reason",
            "why_needed",
            "why_ranking_critical",
        )
    ).lower()
    return any(token in text for token in ("direct separator", "pairwise separator", "exact order", "soft-tie", "soft tie"))


def optional_separator_gap_for_request(request: dict) -> bool:
    claim_type = request.get("claim_type")
    return claim_type in OPTIONAL_SEPARATOR_CLAIM_TYPES and not request_has_direct_separator_intent(request)


def request_is_score_critical(request: dict) -> bool:
    claim_type = str(request.get("claim_type") or "").lower()
    return bool(
        request.get("score_critical")
        or request.get("score_materiality") == "material"
        or request.get("completion_blocking")
        or claim_type in SCORE_CRITICAL_CLAIM_TYPES
    )


def request_budget_priority(request: dict) -> int:
    """Lower values are protected first when a global budget is tight."""
    if request_is_score_critical(request):
        return 0
    if request.get("ranking_critical") and not request.get("optional_separator"):
        return 1
    if request.get("optional_separator"):
        return 2
    return 3


def is_lifecycle_behavior_literature_request(request: dict) -> bool:
    """Identify the observed-lifecycle leaf without admitting marker claims."""
    leaf_claim_id = str(
        request.get("leaf_claim_id")
        or request.get("claim_id")
        or ""
    ).upper()
    return bool(
        leaf_claim_id.endswith("_LIFECYCLE_BEHAVIOUR")
        or (
            request.get("score_component_key") == "lifecycle_behaviour"
            and request.get("semantic_domain") == "lysogeny_lifestyle"
        )
    )


def apply_runtime_fetch_policy(args, request: dict) -> dict:
    request = dict(request)
    optional_gap = optional_separator_gap_for_request(request)
    explicit_user_requested = bool(
        getattr(args, "include_optional_separator_evidence", False)
        or request.get("explicit_user_requested")
    )
    request["optional_separator_gap"] = optional_gap
    request["explicit_user_requested"] = explicit_user_requested
    request.setdefault("fetched", False)
    request.setdefault("why_fetched", None)
    if optional_gap and not explicit_user_requested:
        request["fetch_allowed"] = False
        request["targetable_by_literature"] = False
        request["fetch_exclusion_reason"] = "optional_separator_gap_requires_include_optional_separator_evidence"
        request["stop_reason"] = "optional_separator_gap_not_targeted"
        request["why_not_fetched"] = "optional_separator_gap_not_targeted"
    return request


def add_speed_budget_to_request(args, request: dict) -> dict:
    request = dict(request)
    request = apply_runtime_fetch_policy(args, request)
    claim_type = request.get("claim_type")
    request_type = request.get("request_type") or classify_request_gap_type(request)
    score_critical = request_is_score_critical(request)
    ranking_critical = bool(
        request.get("ranking_critical", request.get("priority") == "high")
        or score_critical
    )
    targetable_by_literature = bool(request.get("fetch_allowed"))
    targetable_by_structured_provenance = request_type == "pipeline_provenance_gap"
    product_interpretation_relevant = claim_type in {
        "host_evidence",
        "therapeutic_interpretation",
        "ranking_claim",
        "lifestyle_safety",
        "amr_virulence",
    }
    could_change_ranking = ranking_critical and (score_critical or claim_type in {
        "ranking_claim",
        "host_evidence",
        "therapeutic_interpretation",
        "lifestyle_safety",
        "amr_virulence",
        "transduction_safety",
    })
    max_queries = int(arg_or_default(args, "max_queries_per_pair", arg_or_default(args, "max_queries_per_claim", 2)) or 0) if claim_type == "ranking_claim" else int(arg_or_default(args, "max_queries_per_claim", 2) or 0)
    max_records = int(arg_or_default(args, "max_records_per_pair", arg_or_default(args, "max_records_per_claim", arg_or_default(args, "max_sources_per_claim", 5))) or 0) if claim_type == "ranking_claim" else int(arg_or_default(args, "max_records_per_claim", arg_or_default(args, "max_sources_per_claim", 5)) or 0)
    max_seconds = int(arg_or_default(args, "max_seconds_per_pair", arg_or_default(args, "max_seconds_per_claim", 30)) or 0) if claim_type == "ranking_claim" else int(arg_or_default(args, "max_seconds_per_claim", 30) or 0)
    max_llm = int(arg_or_default(args, "max_llm_judgments_per_pair", arg_or_default(args, "max_llm_judgments_per_claim", arg_or_default(args, "max_llm_calls_per_claim", 1))) or 0) if claim_type == "ranking_claim" else int(arg_or_default(args, "max_llm_judgments_per_claim", arg_or_default(args, "max_llm_calls_per_claim", 1)) or 0)
    expected_gain = (
        float(getattr(args, "min_expected_confidence_gain", 0.05) or 0.0)
        if targetable_by_literature and could_change_ranking
        else 0.0
    )
    request.update({
        "score_critical": score_critical,
        "budget_priority": request_budget_priority({**request, "ranking_critical": ranking_critical, "score_critical": score_critical, "optional_separator": optional_separator_gap_for_request(request)}),
        "ranking_critical": ranking_critical,
        "optional_separator": optional_separator_gap_for_request(request),
        "product_interpretation_relevant": product_interpretation_relevant,
        "literature_targetable": targetable_by_literature,
        "structured_provenance_required": targetable_by_structured_provenance,
        "target_confidence": float(getattr(args, "literature_target_confidence", getattr(args, "customer_grade_target_confidence", 0.90)) or 0.90),
        "could_change_ranking": could_change_ranking,
        "required_evidence_route": required_route_for_request(request),
        "targetable_by_literature": targetable_by_literature,
        "targetable_by_structured_provenance": targetable_by_structured_provenance,
        "expected_confidence_gain": round(expected_gain, 3),
        "max_queries": max_queries,
        "max_records": max_records,
        "max_seconds": max_seconds,
        "max_llm_judgments": max_llm,
        "stop_reason": request.get("stop_reason") or planner_stop_reason_for_request(request),
    })
    if not targetable_by_literature:
        request.setdefault("why_not_fetched", request["stop_reason"])
    if max_llm <= 0 or not bool(getattr(args, "judge_finalists_only", True)):
        request.setdefault(
            "why_not_judged",
            "llm_budget_zero" if max_llm <= 0 else "judge_finalists_only_disabled",
        )
    return request


def canonical_evidence_domain_for_request(request: dict) -> str:
    if request.get("semantic_domain"):
        return str(request["semantic_domain"])
    claim_type = str(request.get("claim_type") or "").lower()
    claim_text = " ".join(
        str(request.get(key) or "").lower()
        for key in ("claim_id", "leaf_claim_id", "primary_leaf_claim_id", "required_domain")
    )
    if claim_type in {"amr_virulence", "amr_virulence_absence"} or "amr_virulence" in claim_text:
        return "amr_virulence"
    if claim_type in {
        "lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
    } or "lysogeny" in claim_text or "temperate_lifestyle" in claim_text:
        return "lysogeny_lifestyle"
    if claim_type in {"transduction_safety", "transduction_safety_absence"} or "transduction" in claim_text:
        return "transduction_safety"
    if claim_type == "host_evidence":
        return "host_range"
    if claim_type == "therapeutic_interpretation":
        return "therapeutic_efficacy"
    if claim_type == "ranking_claim":
        return "ranking_separator"
    return "genomic_score"


def database_query_for_request(request: dict) -> str:
    """Describe a database action without presenting it as a literature query."""
    candidate = str(request.get("candidate_id") or "unknown_candidate").strip()
    domain = str(request.get("evidence_domain") or "genomic_score").strip()
    return f"{candidate} authoritative genome annotation lookup for {domain}"


def database_request_for_execution(request: dict, iteration: int, run_id=None) -> dict:
    """Materialize one bounded NCBI action for an external-database leaf."""
    request = {
        **request,
        "query_iteration": int(iteration or 1),
        "query_source": "authoritative_database_executor",
        "suggested_queries": [{
            "query": database_query_for_request(request),
            "europe_pmc_query": database_query_for_request(request),
            "pubmed_query": database_query_for_request(request),
            "action_type": "authoritative_database_lookup",
            "proposal_source": "deterministic",
        }],
    }
    return canonicalize_request_query_slots(request, int(iteration or 1), run_id=run_id)


def annotate_request_fetchability(sample: str, request: dict):
    request = dict(request)
    request["evidence_request_id"] = evidence_request_id(sample, request)
    evidence_domain = canonical_evidence_domain_for_request(request)
    request["evidence_domain"] = evidence_domain
    request["required_section_domain"] = evidence_domain
    source_contract = compare_scores.leaf_source_contract(
        request.get("leaf_claim_id") or request.get("claim_id"),
        request.get("claim_type"),
    )
    required_source_types = list(
        request.get("required_evidence_source_types")
        or source_contract.get("required_evidence_source_types")
        or []
    )
    request.update({
        "leaf_registry_key": request.get("semantic_domain") or source_contract.get("leaf_registry_key"),
        "required_evidence_source_types": required_source_types,
        "source_types_attempted": list(request.get("source_types_attempted") or []),
        "resolving_source_obtained": bool(request.get("resolving_source_obtained")),
        "target_reachable_under_current_plan": request.get("target_reachable_under_current_plan", True),
        "confidence_ceiling_under_current_evidence": request.get("confidence_ceiling_under_current_evidence"),
        "next_required_source_type": request.get("next_required_source_type") or (required_source_types or [None])[0],
    })
    request_type = classify_request_gap_type(request)
    request["request_type"] = request_type
    required_route = required_route_for_request(request)
    executor = executor_for_route(required_route)
    request["required_evidence_route"] = required_route
    request["executor_name"] = executor["executor"]
    request["executor_available"] = bool(executor["available"])
    request["execution_kind"] = executor["execution_kind"]
    request["fetch_allowed"] = bool(
        request_type == "fetchable_literature_gap"
        and required_route == "external_literature_route"
        and executor["available"]
    )
    if not request["fetch_allowed"]:
        request.setdefault(
            "fetch_exclusion_reason",
            blocked_route_reason(required_route)
            if required_route != "external_literature_route"
            else f"{request_type}_is_not_a_literature_fetch_gap",
        )
        request.setdefault("stop_reason", request["fetch_exclusion_reason"])
    return request


def policy_fetchable_requests(request_payload: dict):
    requests = []
    for request in request_payload.get("requests", []) or []:
        if request.get("status", "open") not in {"open", "persistent_missing"}:
            continue
        request = annotate_request_fetchability(request_payload.get("sample"), request)
        if request.get("request_type") != "fetchable_literature_gap":
            continue
        if request.get("fetch_allowed") is not True:
            continue
        if request.get("priority") != "high":
            continue
        if not request.get("suggested_queries"):
            continue
        requests.append(request)
    return requests


def request_type_counts(requests):
    counts = {
        "fetchable_literature_gap": 0,
        "pipeline_provenance_gap": 0,
        "automated_adjudication_gap": 0,
        "non_fetchable_metadata_gap": 0,
    }
    for request in requests or []:
        rtype = request.get("request_type") or classify_request_gap_type(request)
        counts[rtype] = counts.get(rtype, 0) + 1
    return counts


def fetch_attempt_manifest_path(outputs_dir: Path):
    return outputs_dir / "fetch_attempt_manifest.json"


def load_fetch_attempt_manifest(outputs_dir: Path):
    path = fetch_attempt_manifest_path(outputs_dir)
    if not path.exists():
        return {
            "manifest_version": FETCH_ATTEMPT_MANIFEST_VERSION,
            "generated_at_utc": utc_now(),
            "attempts": [],
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.setdefault("attempts", [])
        return payload
    except Exception:
        return {
            "manifest_version": FETCH_ATTEMPT_MANIFEST_VERSION,
            "generated_at_utc": utc_now(),
            "attempts": [],
            "load_error": f"Could not parse {path}",
        }


def write_fetch_attempt_manifest(outputs_dir: Path, manifest: dict):
    manifest = dict(manifest)
    manifest["manifest_version"] = FETCH_ATTEMPT_MANIFEST_VERSION
    manifest["generated_at_utc"] = utc_now()
    path = fetch_attempt_manifest_path(outputs_dir)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def recent_cacheable_fetch_attempt(attempt: dict, retry_after_days: int):
    if attempt.get("status") not in (FETCH_CACHE_SUCCESS_STATUSES | FETCH_CACHE_TERMINAL_STATUSES):
        return False
    timestamp = attempt.get("timestamp")
    if not timestamp:
        return False
    try:
        attempted_at = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    except Exception:
        return False
    age_days = (datetime.now(timezone.utc) - attempted_at).total_seconds() / 86400
    return age_days < int(attempt.get("retry_after_days") or retry_after_days)


def should_skip_fetch_query(
    manifest: dict,
    sample: str,
    claim_id: str,
    evidence_request_id: str,
    qhash: str,
    source: str,
    retry_after_days: int,
):
    for attempt in manifest.get("attempts", []) or []:
        if attempt.get("sample") != sample:
            continue
        if attempt.get("claim_id") != claim_id:
            continue
        if evidence_request_id and attempt.get("evidence_request_id") != evidence_request_id:
            continue
        if attempt.get("query_hash") != qhash:
            continue
        if attempt.get("source") not in {source, "all_sources"}:
            continue
        if recent_cacheable_fetch_attempt(attempt, retry_after_days):
            return True, attempt
    return False, None


def filter_request_queries_by_attempt_manifest(args, outputs_dir: Path, sample: str, requests):
    manifest = load_fetch_attempt_manifest(outputs_dir)
    retry_after_days = int(getattr(args, "fetch_retry_after_days", DEFAULT_FETCH_RETRY_AFTER_DAYS) or DEFAULT_FETCH_RETRY_AFTER_DAYS)
    def parse_timestamp(value):
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    current_run_started_at = parse_timestamp(getattr(args, "current_run_started_at_utc", None))

    def current_run_duplicate(attempts, query_text):
        for attempt in attempts:
            if not attempt.get("executed", True):
                continue
            attempted_at = parse_timestamp(attempt.get("timestamp"))
            if current_run_started_at and (attempted_at is None or attempted_at < current_run_started_at):
                continue
            attempted_query = str(
                attempt.get("normalized_query") or attempt.get("query") or ""
            )
            attempted_normalized = normalize_query_text(attempted_query)
            proposed_normalized = normalize_query_text(query_text)
            if (
                query_utils.semantic_query_duplicate(attempted_query, query_text)
                or proposed_normalized
                and (
                    attempted_normalized.startswith(proposed_normalized + " and ")
                    or attempted_normalized.startswith("(" + proposed_normalized + ") and ")
                )
            ):
                return attempt
        return None

    filtered = []
    skipped = []
    for request in requests:
        kept_queries = []
        for query_index, query in enumerate(request.get("suggested_queries", []) or [], start=1):
            if isinstance(query, dict):
                epmc_query = str(query.get("europe_pmc_query") or query.get("query") or "").strip()
                pubmed_query = str(query.get("pubmed_query") or epmc_query).strip()
            else:
                epmc_query = str(query or "").strip()
                pubmed_query = epmc_query
            epmc_hash = query_hash(epmc_query)
            pubmed_hash = query_hash(pubmed_query)
            current_attempts = [
                attempt for attempt in manifest.get("attempts", []) or []
                if attempt.get("sample") == sample
                and attempt.get("claim_id") == request.get("claim_id")
                and (
                    not request.get("evidence_request_id")
                    or attempt.get("evidence_request_id") == request.get("evidence_request_id")
                )
            ]
            current_epmc_attempt = current_run_duplicate(
                [attempt for attempt in current_attempts if attempt.get("source") in {"Europe PMC", "all_sources"}],
                epmc_query,
            )
            current_pubmed_attempt = current_run_duplicate(
                [attempt for attempt in current_attempts if attempt.get("source") in {"PubMed", "all_sources"}],
                pubmed_query,
            )
            skip_epmc, epmc_attempt = should_skip_fetch_query(
                manifest,
                sample,
                request.get("claim_id"),
                request.get("evidence_request_id"),
                epmc_hash,
                "Europe PMC",
                retry_after_days,
            )
            skip_pubmed, pubmed_attempt = should_skip_fetch_query(
                manifest,
                sample,
                request.get("claim_id"),
                request.get("evidence_request_id"),
                pubmed_hash,
                "PubMed",
                retry_after_days,
            )
            if getattr(args, "force_fetch", False):
                # Full-clean/fresh mode ignores prior-run retry windows, but
                # still rejects exact or semantic duplicates from this run.
                skip_epmc = False
                skip_pubmed = False
                epmc_attempt = None
                pubmed_attempt = None
            if (current_epmc_attempt or skip_epmc) and (current_pubmed_attempt or skip_pubmed):
                skipped.append({
                    "sample": sample,
                    "claim_id": request.get("claim_id"),
                    "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                    "evidence_request_id": request.get("evidence_request_id"),
                    "normalized_query": normalize_query_text(epmc_query),
                    "query_hash": epmc_hash,
                    "logical_query_id": query_utils.logical_query_id({
                        "triggered_by_claim_id": request.get("claim_id"),
                        "evidence_request_id": request.get("evidence_request_id"),
                        "query_iteration": request.get("query_iteration", 1),
                        "europe_pmc_query": epmc_query,
                        "pubmed_query": pubmed_query,
                    }),
                    "query_text": epmc_query,
                    "slot_position": query_index,
                    "slot_id": canonical_query_slot_id(
                        request,
                        int(request.get("query_iteration") or 1),
                        query_index,
                        epmc_query,
                    ),
                    "reason": (
                        "duplicate_current_run_query"
                        if current_epmc_attempt or current_pubmed_attempt else
                        "recent_successful_fetch_attempt"
                        if (epmc_attempt or pubmed_attempt or {}).get("status") in FETCH_CACHE_SUCCESS_STATUSES
                        else "recent_nonproductive_fetch_attempt"
                    ),
                    "previous_attempts": [current_epmc_attempt or epmc_attempt, current_pubmed_attempt or pubmed_attempt],
                })
                continue
            kept_queries.append(query)
        if kept_queries:
            updated = dict(request)
            updated["suggested_queries"] = kept_queries
            filtered.append(updated)
    return filtered, skipped


def canonical_query_slot_id(request: dict, iteration: int, position: int, query: str) -> str:
    """Identify one planned logical query without relying on mutable list order."""
    claim_id = str(request.get("claim_id") or "unscoped_claim")
    route = str(request.get("required_evidence_route") or request.get("route_name") or "literature")
    normalized_hash = hashlib.sha256(
        query_utils.normalize_query_text(query).encode("utf-8")
    ).hexdigest()[:12]
    return f"{claim_id}::{route}::iteration-{int(iteration or 1)}::position-{int(position or 1)}::{normalized_hash}"


def canonical_leaf_claim_id(request: dict, query: str = "") -> str | None:
    """Resolve explicit schema identity, with a historical-artifact fallback."""
    explicit = request.get("leaf_claim_id")
    if explicit:
        return explicit
    if request.get("schema_claim_spec") or request.get("claim_capability_route"):
        # A schema-backed request without a declared leaf ID is malformed.
        # Never infer scientific meaning from its display text or field name.
        return None
    claim_id = str(request.get("claim_id") or "")
    sample = claim_id.split(" ", 1)[0].split("_", 1)[0] or "unscoped_claim"
    if "TRANSDUCTION_SAFETY" in claim_id.upper():
        return f"{sample}_TRANSDUCTION_SAFETY"
    if "AMR_VIRULENCE" in claim_id.upper():
        return f"{sample}_AMR_VIRULENCE"
    if "LYSOGENY_MARKERS" in claim_id.upper() or "lifestyle" in claim_id.lower() or "temperate" in claim_id.lower():
        return f"{sample}_LYSOGENY_MARKERS"
    return claim_id or None


def ensure_independent_score_leaf_requests(
    sample: str,
    score_payload: dict,
    requests: list[dict],
    *,
    materialize_absent: bool = True,
):
    """Enrich material-leaf requests without overriding a full audit's decisions.

    A plan-only audit is conservative, so the schema adapter must materialize
    leaves that its request projection omitted.  Once a full source audit has
    written the open gaps, however, an absent request can mean that evidence
    resolved the leaf.  In that case this helper only enriches requests the
    full audit retained.
    """
    result = list(requests or [])
    contract = claim_spec.extract_material_claim_specs(score_payload or {"sample": sample})
    topology_children = {
        declaration.get("claim_id"): declaration
        for parent in (
            (contract.get("schema_topology_contract") or {}).get("score_parents")
            or []
        )
        for declaration in parent.get("child_claim_declarations") or []
        if declaration.get("claim_id")
    }
    domain_type = {
        "amr_virulence": "amr_virulence",
        "lysogeny_lifestyle": "temperate_lifestyle_risk",
        "transduction_safety": "transduction_safety",
        "genome_quality": "genome_quality",
        "annotation": "annotation_completeness",
        "score_component": "material_score_component",
        "unmapped_material": "unmapped_material_claim",
    }
    for spec in contract.get("material_claim_specs") or []:
        leaf_claim_id = spec["claim_id"]
        declaration = topology_children.get(leaf_claim_id) or {}
        capability_route = (
            (contract.get("claim_capability_routes") or {}).get(leaf_claim_id)
            or {}
        )
        claim_type = domain_type.get(spec.get("semantic_domain"), "material_score_component")
        schema_claim = {
            **spec,
            "schema_claim_spec": True,
            "claim_type": claim_type,
            "sample": sample,
        }
        suggested_queries = evidence_audit.schema_claim_queries(sample, schema_claim)
        database_required = any(
            "database" in source_type
            for source_type in spec.get("required_evidence_source_types") or []
        )
        unmapped = spec.get("semantic_domain") == "unmapped_material"
        unsupported = capability_route.get("route_state") == "unsupported_material_claim"
        legacy_unrouted = (
            capability_route.get("route_state")
            == "legacy_schema_claim_pending_capability_registration"
        )
        required_execution = bool(declaration.get("material", True)) and (
            (declaration.get("applicability_decision") or {}).get("decision")
            != "not_applicable"
        )
        existing = next(
            (
                request for request in result
                if str(request.get("leaf_claim_id") or request.get("claim_id") or "").upper() == leaf_claim_id.upper()
            ),
            None,
        )
        if existing is not None:
            existing.update({
                "claim_id": existing.get("claim_id") or leaf_claim_id,
                "leaf_claim_id": leaf_claim_id,
                "claim_type": claim_type,
                "candidate_id": sample,
                "semantic_domain": spec.get("semantic_domain"),
                "claim_direction": spec.get("claim_direction"),
                "score_materiality": "material",
                "required_evidence_source_types": list(spec.get("required_evidence_source_types") or []),
                "resolving_evidence_source_types": list(spec.get("resolving_evidence_source_types") or []),
                "schema_adapter_version": spec.get("schema_adapter_version"),
                "canonical_claim_type": declaration.get("canonical_claim_type"),
                "claim_type_version": declaration.get("claim_type_version"),
                "schema_child_role": declaration.get("role"),
                "applicability_rule": declaration.get("applicability_rule"),
                "claim_capability_route": capability_route,
                "request_type": (
                    "schema_adapter_gap" if unsupported else
                    "capability_registration_gap" if legacy_unrouted else
                    "fetchable_literature_gap"
                ),
                "priority": "high" if required_execution else "optional",
                "ranking_critical": required_execution,
                "score_critical": required_execution,
                "status": existing.get("status") or "open",
                "fetch_allowed": not (unsupported or legacy_unrouted),
                "suggested_queries": [] if (unsupported or legacy_unrouted) else suggested_queries,
                "reason": (
                    "unsupported_material_claim" if unsupported else
                    "legacy_claim_has_no_registered_capability" if legacy_unrouted else
                    "required_dynamic_material_claim_execution_contract"
                ),
                "required_leaf_execution": required_execution,
                "database_evidence_required": database_required,
                "completion_blocking": unsupported and required_execution,
            })
            continue
        if not materialize_absent:
            continue
        if not required_execution:
            continue
        result.append({
            "claim_id": leaf_claim_id,
            "leaf_claim_id": leaf_claim_id,
            "claim_type": claim_type,
            "candidate_id": sample,
            "semantic_domain": spec.get("semantic_domain"),
            "claim_direction": spec.get("claim_direction"),
            "score_materiality": "material",
            "required_evidence_source_types": list(spec.get("required_evidence_source_types") or []),
            "resolving_evidence_source_types": list(spec.get("resolving_evidence_source_types") or []),
            "schema_adapter_version": spec.get("schema_adapter_version"),
            "canonical_claim_type": declaration.get("canonical_claim_type"),
            "claim_type_version": declaration.get("claim_type_version"),
            "schema_child_role": declaration.get("role"),
            "applicability_rule": declaration.get("applicability_rule"),
            "claim_capability_route": capability_route,
            "request_type": (
                "schema_adapter_gap" if unsupported else
                "capability_registration_gap" if legacy_unrouted else
                "fetchable_literature_gap"
            ),
            "priority": "high",
            "ranking_critical": True,
            "score_critical": True,
            "status": "open",
            "fetch_allowed": not (unsupported or legacy_unrouted),
            "suggested_queries": [] if (unsupported or legacy_unrouted) else suggested_queries,
            "reason": (
                "unsupported_material_claim" if unsupported else
                "legacy_claim_has_no_registered_capability" if legacy_unrouted else
                "required_dynamic_material_claim_execution_contract"
            ),
            "required_leaf_execution": required_execution,
            "database_evidence_required": database_required,
            "completion_blocking": unsupported and required_execution,
        })
    return result


def canonical_candidate_id(request: dict) -> str:
    """Return the candidate namespace used for query-wide deduplication."""
    explicit = request.get("candidate_id") or request.get("sample")
    if explicit:
        return str(explicit)
    claim_id = str(request.get("claim_id") or "unscoped_candidate")
    return claim_id.split(" ", 1)[0].split("_", 1)[0] or "unscoped_candidate"


def canonical_action_type(query: dict) -> str:
    """Use an explicit retrieval action, never words embedded in a query."""
    if not isinstance(query, dict):
        return "keyword_literature_search"
    action = query.get("action_type") or query.get("retrieval_action")
    return action if action in EVIDENCE_ACTION_TYPES else "keyword_literature_search"


def canonical_action_trace(query: dict, query_text: str) -> list[dict]:
    """Materialize one executor/result trace for every planned retrieval action."""
    requested = query.get("action_sequence") if isinstance(query, dict) else None
    actions = []
    if isinstance(requested, list):
        for item in requested:
            action = item.get("action_type") if isinstance(item, dict) else item
            if action in EVIDENCE_ACTION_TYPES and action not in actions:
                actions.append(action)
    if not actions:
        actions = [canonical_action_type(query)]
    traces = []
    for position, action in enumerate(actions, start=1):
        action_id = "evidence-action-" + hashlib.sha256(
            f"{query.get('slot_id') or ''}|{query_text}|{position}|{action}".encode("utf-8")
        ).hexdigest()[:20]
        traces.append({
            "action_id": action_id,
            "action_type": action,
            "executor": EVIDENCE_ACTION_EXECUTORS[action],
            "result_status": query.get("action_result_status") or "planned",
            "result_record_ids": list(query.get("action_result_record_ids") or []),
            "query_or_identifier": query_text,
        })
    return traces


def canonical_strategy_class(query: dict, request: dict) -> str:
    """Classify search method, never biological claim ownership."""
    explicit = query.get("strategy_class") if isinstance(query, dict) else None
    if explicit:
        normalized_explicit = str(explicit).strip().lower()
        if normalized_explicit in {
            "local_provenance_plus_exact_database_or_literature",
            "metadata_or_structured_provenance",
        } or "provenance" in normalized_explicit:
            return "deterministic_refinement" if any(
                query.get(field) for field in ("refinement_reason", "query_diff_reason", "refinement_trigger")
            ) else "deterministic_base_search"
    if explicit:
        return str(explicit)
    proposal_source = str((query or {}).get("proposal_source") or "").lower()
    if proposal_source in {"live_llm", "live_llm_query_replanner"}:
        return "live_llm_replanner"
    if proposal_source in {"cached_llm", "cached_llm_query_replanner"}:
        return "cached_llm_replanner"
    if proposal_source in {
        "deterministic", "deterministic_query_refinement",
        "deterministic_refinement",
        "deterministic_fallback_after_llm_failure",
    }:
        return "deterministic_refinement"
    if isinstance(query, dict) and (
        query.get("refinement_reason")
        or query.get("query_diff_reason")
        or query.get("refinement_trigger")
    ):
        return "deterministic_refinement"
    return str(request.get("strategy_class") or "deterministic_base_search")


def canonical_query_metadata(query: dict, request: dict, query_text: str) -> dict:
    pubmed_query = str(query.get("pubmed_query") or query_text).strip()
    normalized_payload = json.dumps(
        {
            "europe_pmc": query_utils.normalize_query_text(query_text),
            "pubmed": query_utils.normalize_query_text(pubmed_query),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    leaf_claim_id = canonical_leaf_claim_id(request, query_text) or request.get("claim_id")
    required_domain = canonical_evidence_domain_for_request(request)
    action_trace = canonical_action_trace(query, query_text)
    source_contract = compare_scores.leaf_source_contract(leaf_claim_id, request.get("claim_type"))
    for action in action_trace:
        action["source_type"] = compare_scores.source_type_for_action(
            action.get("action_type"), source_contract.get("leaf_registry_key")
        )
    attempted_source_types = sorted({
        source_type for source_type in (
            list(query.get("source_types_attempted") or [])
            + [action.get("source_type") for action in action_trace]
        )
        if source_type in compare_scores.CANONICAL_LEAF_SOURCE_TYPES
    })
    normalized_proposal_source = str(
        query.get("proposal_source") or "deterministic_refinement"
    )
    if normalized_proposal_source in {
        "deterministic", "deterministic_query_refinement",
    }:
        normalized_proposal_source = "deterministic_refinement"
    proposal_input = {
        **query,
        "proposal_source": normalized_proposal_source,
        "compiled_identity_expanded_text": (
            query.get("compiled_identity_expanded_text") or query_text
        ),
        "normalized_logical_query": query_utils.normalize_query_text(
            query_text
        ),
        "europe_pmc_query": query.get("europe_pmc_query") or query_text,
        "pubmed_query": pubmed_query,
    }
    lineage = query_utils.proposal_lineage(
        proposal_input,
        slot_ids=[query.get("slot_id")] if query.get("slot_id") else [],
        execution_result=query.get("execution_result"),
    )
    return {
        "candidate_id": canonical_candidate_id(request),
        "primary_leaf_claim_id": leaf_claim_id,
        "required_domain": required_domain,
        "evidence_domain": required_domain,
        "leaf_registry_key": source_contract.get("leaf_registry_key"),
        "required_evidence_source_types": source_contract.get("required_evidence_source_types") or [],
        "source_types_attempted": attempted_source_types,
        "resolving_source_obtained": bool(query.get("resolving_source_obtained")),
        "target_reachable_under_current_plan": query.get("target_reachable_under_current_plan", True),
        "confidence_ceiling_under_current_evidence": query.get("confidence_ceiling_under_current_evidence"),
        "next_required_source_type": query.get("next_required_source_type") or (source_contract.get("required_evidence_source_types") or [None])[0],
        "required_route": request.get("required_evidence_route") or required_route_for_request(request),
        "strategy_class": canonical_strategy_class(query, request),
        "action_type": action_trace[0]["action_type"],
        "action_id": action_trace[0]["action_id"],
        "action_executor": action_trace[0]["executor"],
        "action_result_trace": action_trace,
        "query_construction_metadata": dict(
            query.get("query_construction_metadata") or {}
        ),
        "proposal_source": normalized_proposal_source,
        "proposal_id": lineage.get("proposal_id"),
        "proposal_event_id": lineage.get("proposal_event_id"),
        "live_call_id": (
            query.get("live_call_id")
            if normalized_proposal_source == "live_llm" else None
        ),
        "proposal_query_text": lineage.get("raw_proposal_text"),
        "raw_proposal_text": lineage.get("raw_proposal_text"),
        "compiled_identity_expanded_text": lineage.get(
            "compiled_identity_expanded_text"
        ),
        "normalized_logical_query": lineage.get(
            "normalized_logical_query"
        ),
        "triggering_failed_llm_call_ids": lineage.get(
            "triggering_failed_llm_call_ids"
        ),
        "fallback_reason": lineage.get("fallback_reason"),
        "deterministic_strategy": lineage.get("deterministic_strategy"),
        "deterministic_strategy_version": lineage.get(
            "deterministic_strategy_version"
        ),
        "proposal_lineage": lineage,
        "failure_analysis": query.get("failure_analysis"),
        "strategy_change": query.get("strategy_change") or query.get("refinement_reason"),
        "prior_strategy": query.get("prior_strategy")
        or request.get("prior_strategy"),
        "refinement_trigger": query.get("refinement_trigger")
        or request.get("refinement_trigger"),
        "query_diff_reason": query.get("query_diff_reason")
        or request.get("query_diff_reason"),
        "terms_added": list(
            query.get("terms_added") or request.get("terms_added") or []
        ),
        "terms_removed": list(
            query.get("terms_removed") or request.get("terms_removed") or []
        ),
        "accepted_query_or_action_id": query.get("accepted_query_or_action_id") or action_trace[0]["action_id"],
        "normalized_query_hash": hashlib.sha256(normalized_payload.encode("utf-8")).hexdigest(),
        "target_leaf_claim_ids": list(dict.fromkeys(
            [leaf_claim_id]
        )),
    }


def build_canonical_query_record(
    query: dict,
    request: dict,
    *,
    iteration: int | None = None,
    position: int | None = None,
    state: str = "generated",
    backend_requests=None,
    action_result_trace=None,
    run_id=None,
    scope="current_run",
):
    """Create the one canonical query record before it enters a fetch plan."""
    query = dict(query or {})
    request = dict(request or {})
    query_text = str(
        query.get("europe_pmc_query") or query.get("query")
        or query.get("logical_query_text") or query.get("pubmed_query") or ""
    ).strip()
    metadata = canonical_query_metadata(query, request, query_text)
    query_iteration = int(query.get("query_iteration") or iteration or request.get("query_iteration") or 1)
    slot_position = int(query.get("slot_position") or position or 1)
    slot_id = query.get("slot_id") or canonical_query_slot_id(
        request, query_iteration, slot_position, query_text
    )
    metadata["proposal_lineage"] = query_utils.proposal_lineage(
        {**query, **metadata},
        slot_ids=[slot_id],
        execution_result=query.get("execution_result"),
    )
    metadata["proposal_id"] = metadata["proposal_lineage"]["proposal_id"]
    # The canonical record owns proposal identity.  Backend request stubs may
    # have been created before identity expansion and therefore carry the
    # provisional IDs from the input query.  Rebind those stubs to the final
    # lineage here so a request can never point at a competing proposal owner.
    canonical_backend_requests = []
    for backend_request in (
        backend_requests or query.get("backend_requests") or []
    ):
        canonical_request = dict(backend_request)
        canonical_request["proposal_id"] = metadata["proposal_id"]
        canonical_request["compiled_query_id"] = metadata[
            "proposal_lineage"
        ]["compiled_query_id"]
        canonical_backend_requests.append(canonical_request)
    record = query_utils.build_canonical_query_record(
        {
            **query,
            **metadata,
            "claim_id": query.get("claim_id") or request.get("claim_id"),
            "slot_id": slot_id,
            "logical_query_text": query_text,
            "backend_requests": canonical_backend_requests,
            "run_id": run_id or query.get("run_id") or request.get("run_id"),
            "scope": scope,
        },
        slot_id=slot_id,
        candidate_id=metadata.get("candidate_id"),
        primary_leaf_claim_id=metadata.get("primary_leaf_claim_id"),
        leaf_registry_key=metadata.get("leaf_registry_key"),
        source_types_attempted=metadata.get("source_types_attempted") or [],
        action_type=metadata.get("action_type"),
        proposal_source=metadata.get("proposal_source"),
        normalized_query=query_utils.normalize_query_text(query_text),
        normalized_query_hash=metadata.get("normalized_query_hash"),
        logical_query_id=query.get("logical_query_id"),
        iteration=query_iteration,
        state=state,
        backend_request_ids=[
            item.get("backend_request_id") or item.get("backend_call_id")
            for item in canonical_backend_requests
            if item.get("backend_request_id") or item.get("backend_call_id")
        ],
        action_result_trace=action_result_trace if action_result_trace is not None else metadata.get("action_result_trace") or [],
        run_id=run_id or query.get("run_id") or request.get("run_id"),
        scope=scope,
    )
    record.update({
        "slot_position": slot_position,
        "claim_id": query.get("claim_id") or request.get("claim_id"),
        "leaf_claim_id": metadata.get("primary_leaf_claim_id"),
        "evidence_request_id": query.get("evidence_request_id") or request.get("evidence_request_id"),
        "query_iteration": query_iteration,
        "slot_state": state,
        "route": request.get("required_evidence_route") or request.get("route_name") or "literature",
        "required_route": metadata.get("required_route"),
        "backend_requests": canonical_backend_requests,
    })
    return record


def canonicalize_request_query_slots(request: dict, iteration: int, run_id=None) -> dict:
    """Materialize slot metadata before the fetcher serializes or executes a plan."""
    normalized_queries = []
    for position, raw_query in enumerate(request.get("suggested_queries") or [], start=1):
        query = dict(raw_query) if isinstance(raw_query, dict) else {
            "europe_pmc_query": str(raw_query or "").strip(),
            "pubmed_query": str(raw_query or "").strip(),
        }
        query_text = str(query.get("europe_pmc_query") or query.get("query") or "").strip()
        if not query_text:
            continue
        query_iteration = int(request.get("query_iteration") or iteration or 1)
        metadata = canonical_query_metadata(query, request, query_text)
        canonical = build_canonical_query_record(
            query,
            request,
            iteration=query_iteration,
            position=position,
            state="generated",
            run_id=run_id or request.get("run_id"),
            scope="current_run",
        )
        query.update({
            "label": query.get("label") or f"canonical-{query_iteration}-{position}",
            "slot_id": query.get("slot_id") or canonical_query_slot_id(request, query_iteration, position, query_text),
            "claim_id": query.get("claim_id") or request.get("claim_id"),
            "claim_type": request.get("claim_type") or query.get("claim_type"),
            "evidence_domain": query.get("evidence_domain") or request.get("evidence_domain"),
            "required_section_domain": metadata["required_domain"],
            "leaf_claim_id": metadata["primary_leaf_claim_id"],
            **metadata,
            "slot_position": position,
            "slot_state": "generated",
            "slot_source": query.get("slot_source") or request.get("query_source") or "deterministic",
            "budget_source": query.get("budget_source") or request.get("budget_source") or "base",
            "extension_reason": query.get("extension_reason") or request.get("extension_reason"),
            "query_iteration": query_iteration,
            "run_id": run_id or request.get("run_id"),
            "scope": "current_run",
            **canonical,
        })
        query = query_utils.with_logical_query_id({
            **query,
            "triggered_by_claim_id": query.get("claim_id"),
            "evidence_request_id": request.get("evidence_request_id"),
            "query_iteration": query_iteration,
        })
        normalized_queries.append(query)
    return {**request, "suggested_queries": normalized_queries}


def canonicalize_planner_query_slot(slot: dict, run_id=None) -> dict:
    """Complete the canonical contract after planner projections or merges.

    Planner accounting intentionally stores a smaller slot projection than the
    fetch request.  Re-materialize the execution metadata here so that a
    current-run slot cannot become an unverifiable record merely because it
    passed through that projection.
    """
    slot = dict(slot or {})
    state = query_utils.canonical_query_state(slot, default="generated")
    query_text = str(slot.get("query_text") or slot.get("normalized_query") or "").strip()
    strategy = str(slot.get("strategy_class") or "").lower()
    proposal_source = slot.get("proposal_source")
    if not proposal_source:
        proposal_source = (
            "live_llm_query_replanner" if "live_llm" in strategy else
            "cached_llm_query_replanner" if "cached_llm" in strategy else
            "deterministic"
        )
    request = {
        "claim_id": slot.get("claim_id"),
        "leaf_claim_id": slot.get("leaf_claim_id") or slot.get("claim_id"),
        "candidate_id": slot.get("candidate_id"),
        "claim_type": slot.get("claim_type"),
        "evidence_domain": slot.get("required_domain") or slot.get("evidence_domain"),
        "required_evidence_route": slot.get("required_route") or slot.get("route") or "literature",
        "prior_strategy": slot.get("prior_strategy"),
        "refinement_trigger": slot.get("refinement_trigger"),
        "query_diff_reason": slot.get("query_diff_reason"),
        "terms_added": list(slot.get("terms_added") or []),
        "terms_removed": list(slot.get("terms_removed") or []),
    }
    query = {
        "slot_id": slot.get("slot_id"),
        "europe_pmc_query": query_text,
        "pubmed_query": query_text,
        "action_type": slot.get("action_type"),
        "proposal_source": proposal_source,
        "action_result_status": (
            "skipped" if state == "skipped" else
            "executed" if state == "executed" else
            "planned"
        ),
        "source_types_attempted": list(slot.get("source_types_attempted") or []),
        "action_result_trace": list(slot.get("action_result_trace") or []),
        "strategy_class": slot.get("strategy_class"),
        "live_call_id": slot.get("live_call_id"),
        "accepted_query_or_action_id": slot.get(
            "accepted_query_or_action_id"
        ),
        "prior_strategy": slot.get("prior_strategy"),
        "refinement_trigger": slot.get("refinement_trigger"),
        "query_diff_reason": slot.get("query_diff_reason"),
        "terms_added": list(slot.get("terms_added") or []),
        "terms_removed": list(slot.get("terms_removed") or []),
    }
    metadata = canonical_query_metadata(query, request, query_text)
    action_trace = list(
        slot.get("action_result_trace")
        or metadata.get("action_result_trace") or []
    )
    canonical = build_canonical_query_record(
        {
            **slot,
            **query,
            "slot_id": slot.get("slot_id"),
            "logical_query_id": slot.get("logical_query_id"),
            "proposal_source": proposal_source,
            "backend_requests": list(slot.get("backend_requests") or []),
            "action_result_trace": action_trace,
        },
        request,
        iteration=int(slot.get("iteration") or slot.get("query_iteration") or 1),
        position=int(slot.get("slot_position") or slot.get("position") or 1),
        state=state,
        backend_requests=list(slot.get("backend_requests") or []),
        action_result_trace=action_trace,
        run_id=run_id or slot.get("run_id"),
        scope=slot.get("scope") or "current_run",
    )
    slot.update(canonical)
    slot.update({
        "state": state,
        "slot_state": state,
        "run_id": canonical.get("run_id"),
        "scope": canonical.get("scope"),
        "proposal_source": canonical.get("proposal_source"),
        "action_result_trace": canonical.get("action_result_trace") or [],
        "backend_request_ids": canonical.get("backend_request_ids") or [],
        "route": slot.get("route") or request["required_evidence_route"],
        "required_route": slot.get("required_route") or request["required_evidence_route"],
        "normalized_query": canonical.get("normalized_query") or query_text,
        "normalized_query_hash": canonical.get("normalized_query_hash"),
        "backend_requests": list(slot.get("backend_requests") or []),
        "prior_strategy": slot.get("prior_strategy")
        or metadata.get("prior_strategy"),
        "refinement_trigger": slot.get("refinement_trigger")
        or metadata.get("refinement_trigger"),
        "query_diff_reason": slot.get("query_diff_reason")
        or metadata.get("query_diff_reason"),
        "terms_added": list(
            slot.get("terms_added") or metadata.get("terms_added") or []
        ),
        "terms_removed": list(
            slot.get("terms_removed") or metadata.get("terms_removed") or []
        ),
    })
    return slot


def planned_query_pairs_for_requests(requests, max_queries_per_claim: int, run_id=None):
    query_pairs = []
    for request in requests or []:
        for idx, query in enumerate((request.get("suggested_queries") or [])[:max_queries_per_claim], start=1):
            if isinstance(query, dict):
                epmc_query = str(query.get("europe_pmc_query") or query.get("query") or "").strip()
                pubmed_query = str(query.get("pubmed_query") or epmc_query).strip()
            else:
                epmc_query = str(query or "").strip()
                pubmed_query = epmc_query
            if not epmc_query:
                continue
            iteration = int(request.get("query_iteration") or 1)
            slot_id = query.get("slot_id") or canonical_query_slot_id(request, iteration, idx, epmc_query)
            metadata = canonical_query_metadata(query if isinstance(query, dict) else {}, request, epmc_query)
            query_pair = {
                "label": f"{request.get('claim_id')} #{idx}",
                "slot_id": slot_id,
                "route": request.get("required_evidence_route") or request.get("route_name") or "literature",
                "normalized_query": query_utils.normalize_query_text(epmc_query),
                "slot_position": idx,
                "slot_state": "generated",
                "slot_source": request.get("query_source") or "deterministic",
                "slot_stop_reason": None,
                "budget_source": request.get("budget_source") or "base",
                "extension_reason": request.get("extension_reason"),
                "europe_pmc_query": epmc_query,
                "pubmed_query": pubmed_query,
                "evidence_request_id": request.get("evidence_request_id"),
                "triggered_by_claim_id": request.get("claim_id"),
                "leaf_claim_id": canonical_leaf_claim_id(request, epmc_query) or request.get("claim_id"),
                **metadata,
                "claim_type": request.get("claim_type"),
                "evidence_domain": request.get("evidence_domain"),
                "required_section_domain": request.get("required_section_domain"),
                "query_iteration": iteration,
                "backend_requests": [],
                "run_id": run_id or request.get("run_id"),
                "scope": "current_run",
            }
            query_pair.update(build_canonical_query_record(
                query_pair,
                request,
                iteration=iteration,
                position=idx,
                state="generated",
                run_id=run_id or request.get("run_id"),
                scope="current_run",
            ))
            query_pairs.append(query_pair)
    return [query_utils.with_logical_query_id(query) for query in query_pairs]


def trim_requests_to_query_pair_budget(requests, query_pair_budget: int | None):
    if query_pair_budget is None:
        return list(requests or []), None
    remaining = max(0, int(query_pair_budget))
    trimmed = []
    dropped = 0
    dropped_slots = []
    for request in requests or []:
        queries = list(request.get("suggested_queries") or [])
        if remaining <= 0:
            dropped_queries = queries
        else:
            kept = queries[:remaining]
            remaining -= len(kept)
            dropped_queries = queries[len(kept):]
            if kept:
                trimmed.append({**request, "suggested_queries": kept})
        dropped_start = len(queries) - len(dropped_queries) + 1
        for position, query in enumerate(dropped_queries, start=dropped_start):
            query_text = query.get("europe_pmc_query") or query.get("query") if isinstance(query, dict) else str(query or "")
            dropped_slots.append({
                "slot_id": canonical_query_slot_id(
                    request,
                    int(request.get("query_iteration") or 1),
                    position,
                    query_text,
                ),
                "claim_id": request.get("claim_id"),
                "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                "evidence_request_id": request.get("evidence_request_id"),
                "iteration": int(request.get("query_iteration") or 1),
                "position": position,
                "state": "skipped",
                "budget_source": request.get("budget_source") or "adaptive_extension",
                "extension_reason": request.get("extension_reason"),
                "logical_query_id": None,
                "query_text": query_text,
                "normalized_query": normalize_query_text(query_text),
                "route": request.get("required_evidence_route") or request.get("route_name") or "literature",
                "backend_requests": [],
                "source": "global_budget",
                "stop_reason": "hard_global_budget_exhausted",
                "reason": "hard_global_budget_exhausted",
            })
        dropped += len(dropped_queries)
    return trimmed, {
        "query_pair_budget": query_pair_budget,
        "query_pairs_remaining": remaining,
        "query_pairs_dropped_by_total_cap": dropped,
        "dropped_query_slots": dropped_slots,
    }


def write_targeted_query_plan(outputs_dir: Path, sample: str, requests, iteration=1):
    path = targeted_query_plan_path(outputs_dir, sample)
    payload = {
        "sample": sample,
        "plan_version": EVIDENCE_NEED_PLAN_VERSION,
        "iteration": int(iteration or 1),
        "requests": requests,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def score_identity_terms(score_payload: dict, sample: str, registry_identity=None):
    wanted_keys = {
        "alias", "aliases", "validated_alias", "validated_aliases",
        "accession", "accessions", "genome_accession", "phage_accession",
    }
    terms = []

    def visit(value, parent_key=None):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, str(key).lower())
        elif isinstance(value, list):
            for child in value:
                visit(child, parent_key)
        elif parent_key in wanted_keys and isinstance(value, (str, int)):
            term = str(value).strip()
            if term and term not in terms:
                terms.append(term)

    visit(score_payload)
    if registry_identity:
        for term in [
            registry_identity.get("canonical_reference_accession"),
            *(registry_identity.get("canonical_names") or []),
            *(registry_identity.get("candidate_aliases") or []),
        ]:
            text = str(term or "").strip()
            if text and text not in terms:
                terms.append(text)
    # Resolve the named candidate before searching.  These terms are for
    # candidate-level external science only; they are not evidence that the
    # DELFI input genome equals the canonical reference accession.
    reference = reference_identity.canonical_reference_identity(sample, [sample, *terms])
    if reference:
        for term in [reference.get("canonical_name"), reference.get("accession"), *(reference.get("aliases") or [])]:
            term = str(term or "").strip()
            if term and term not in terms:
                terms.append(term)
    if sample and sample not in terms:
        terms.append(sample)
    return terms


def canonical_refinement_reason(reason):
    reason = str(reason or "").lower()
    if reason in {"routing_bug", "routing_invariant_failure", "domain_match_contradiction"}:
        return "routing_invariant_failure"
    if reason in {"wrong_domain", "domain_mismatch"}:
        return "wrong_domain"
    if reason in {"wrong_identity", "family_background", "identity_not_exact"}:
        return "identity_not_exact"
    if reason in {"tool_component", "tool_component_only"}:
        return "tool_component_only"
    if reason in {"no_directness", "context_only", "filtered_not_direct"}:
        return "context_only"
    return reason or "filtered_before_candidate_stage"


def request_domain_query_terms(request):
    claim_type = request.get("claim_type")
    leaf_claim_id = str(request.get("leaf_claim_id") or request.get("claim_id") or "").upper()
    if claim_type in {"transduction_safety", "transduction_safety_absence"} or "TRANSDUCTION_SAFETY" in leaf_claim_id:
        return "generalized transduction lateral gene transfer transduction safety"
    if claim_type in {"amr_virulence", "amr_virulence_absence"} or "AMR_VIRULENCE" in leaf_claim_id:
        return "complete genome antibiotic resistance virulence toxin"
    if claim_type in {"lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence"} or "LYSOGENY_MARKERS" in leaf_claim_id:
        return "strictly lytic temperate lysogeny integrase prophage"
    if claim_type in {"score_reliability", "score_provenance", "lifestyle_safety", "amr_virulence"}:
        return "lytic temperate lysogeny integrase transduction toxin virulence antibiotic resistance"
    if claim_type == "host_evidence":
        return "host range EOP assay"
    if claim_type == "therapeutic_interpretation":
        return "killing biofilm phage therapy assay"
    if claim_type == "lifestyle_safety":
        return "lytic lifestyle lysogeny integrase"
    if claim_type == "ranking_claim":
        return "host range EOP killing direct separator"
    return "direct experimental evidence"


def score_claim_literature_focus(request):
    """Return two independently useful terms for an exact-phage score audit.

    These deliberately avoid turning all material-claim keywords into a
    single implicit AND query.  Such queries had near-zero recall (for
    example, a paper about a genome annotation need not contain every one of
    "resistance", "virulence", and "toxin").  Directness is established by
    the downstream evidence-to-claim judgment, not by an impossible query.
    """
    claim_type = str(request.get("claim_type") or "").lower()
    leaf_claim_id = str(request.get("leaf_claim_id") or request.get("claim_id") or "").upper()
    if str(request.get("claim_scope") or "") == "genomic_marker_screen":
        return (
            '"complete genome" OR "genome sequence" OR "genome annotation"',
            "integrase OR repressor OR lysogeny OR prophage",
        )
    if claim_type in {"amr_virulence", "amr_virulence_absence"} or "AMR_VIRULENCE" in leaf_claim_id:
        return ("genome annotation", "antibiotic resistance OR virulence OR toxin")
    if claim_type in {"lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence"} or "LYSOGENY_MARKERS" in leaf_claim_id:
        return ('("lysis time" OR "obligatory lytic" OR "obligately lytic")', "lysogeny OR integrase OR prophage")
    if claim_type in {"transduction_safety", "transduction_safety_absence"} or "TRANSDUCTION_SAFETY" in leaf_claim_id:
        return ("DNA packaging", "generalized transduction OR lateral gene transfer")
    return ("genome characterization", request_domain_query_terms(request))


def query_term_set(query):
    return {
        token for token in re.findall(r"[a-z0-9]+", normalize_query_text(query))
        if len(token) > 1
    }


def refinement_trigger_for_outcome(outcome):
    rejection_counts = outcome.get("rejection_reason_counts") or {}
    identity_survivors = int(outcome.get("records_after_identity_filter") or 0)
    directness_survivors = int(outcome.get("records_after_directness_filter") or 0)
    records_found = int(outcome.get("records_found") or 0)
    if outcome.get("evidence_link_count") == 0 and outcome.get("more_fetching_can_help") is not False:
        return "zero_usable_evidence_links"
    duplicate_or_tool = int(rejection_counts.get("duplicate") or 0) + int(
        rejection_counts.get("tool_component_only") or 0
    )
    duplicate_rate = duplicate_or_tool / records_found if records_found else 0.0
    if duplicate_rate >= 0.70:
        return "duplicate_rate_ge_70_percent"
    if outcome.get("poor_recall_warning") is True:
        return "poor_recall_warning"
    before = outcome.get("confidence_before")
    after = outcome.get("confidence_after")
    if (
        before is not None
        and after is not None
        and abs(float(before) - float(after)) <= 1e-9
        and outcome.get("more_fetching_can_help") is True
    ):
        return "confidence_unchanged_more_literature_can_help"
    if identity_survivors == 0:
        return "zero_identity_survivors"
    if records_found > 0 and duplicate_or_tool >= records_found:
        return "only_duplicate_or_tool_component_results"
    if int(outcome.get("records_after_domain_filter") or 0) == 0:
        return "zero_domain_survivors"
    if directness_survivors == 0:
        return "zero_directness_survivors"
    return None


def llm_query_replanner_prompt(request, sample, outcome, deterministic_queries, max_queries):
    return (
        "You replan a bounded bacteriophage literature search after poor recall. Return JSON only with "
        "keys refined_query_variants (array of strings) and reason. Generate at most "
        f"{max_queries} materially different variants. Improve candidate identity and claim-domain recall; "
        "do not judge evidence, assign confidence, or make biological claims.\n\n"
        f"Candidate: {sample}\nClaim: {request.get('claim_id')} ({request.get('claim_type')})\n"
        f"Prior queries: {json.dumps(request.get('suggested_queries') or [], ensure_ascii=False)}\n"
        f"Observed outcome: {json.dumps(outcome, ensure_ascii=False)}\n"
        f"Deterministic fallback variants: {json.dumps(deterministic_queries, ensure_ascii=False)}"
    )


LLM_QUERY_REPLANNER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["refined_query_variants", "reason"],
    "properties": {
        "refined_query_variants": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reason": {"type": "string"},
    },
}
LLM_QUERY_REPLANNER_SCHEMA_VERSION = "2026-08-02.query-replanner-v2"
LLM_QUERY_REPLANNER_PROMPT_VERSION = "2026-08-02.deterministic-ladder-first-v1"


def validate_llm_query_replanner_result(data, max_queries):
    variants = [
        str(item).strip()
        for item in data.get("refined_query_variants") or []
        if str(item).strip()
    ]
    if not variants:
        raise ValueError("LLM query replanner returned no query variants")
    return {
        "refined_query_variants": variants[:max_queries],
        "reason": str(data.get("reason") or "bounded LLM query replan")[:1000],
    }


def call_llm_query_replanner(args, request, sample, outcome, deterministic_queries, max_queries):
    model = QWEN8_JUDGE_MODEL if getattr(args, "use_qwen8_judge", False) else getattr(
        args, "llm_judge_model", evidence_audit.LLM_JUDGE_MODEL
    )
    prompt = llm_query_replanner_prompt(request, sample, outcome, deterministic_queries, max_queries)
    prior_strategy_fingerprint = hashlib.sha256(json.dumps({
        "prior_queries": request.get("suggested_queries") or [],
        "query_history": outcome.get("query_history") or [],
        "strategy": request.get("strategy_class") or request.get("query_strategy"),
    }, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    cache_key = hashlib.sha256(json.dumps({
        "candidate": sample,
        "claim": request.get("claim_id"),
        "prior_strategy_fingerprint": prior_strategy_fingerprint,
        "schema_version": LLM_QUERY_REPLANNER_SCHEMA_VERSION,
        "prompt_version": LLM_QUERY_REPLANNER_PROMPT_VERSION,
        "model_revision": model,
        "prompt": prompt,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    cache_dir = Path(args.outputs_dir) / "llm_query_replanner_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.json"
    execution = evidence_audit.run_scoped_llm_json_call(
        stage="query_replanner",
        sample=sample,
        claim_id=request.get("claim_id"),
        claim_type=request.get("claim_type") or "query_replanner",
        model=model,
        prompt=prompt,
        response_schema=LLM_QUERY_REPLANNER_SCHEMA,
        validator=lambda data: validate_llm_query_replanner_result(data, max_queries),
        cache_path=None if getattr(args, "no_llm_judge_cache", False) else cache_path,
        refresh_cache=getattr(args, "refresh_llm_judge_cache", False),
        timeout_seconds=float(getattr(args, "llm_timeout", evidence_audit.LLM_JUDGE_TIMEOUT_SECONDS)),
        num_predict=300,
        request_key=f"query-replanner:{cache_key}",
        cache_metadata={"cache_key": cache_key, "model": model},
    )
    attempt_ids = list(execution.get("attempt_ids") or [])
    if execution.get("status") == "ok":
        return {
            **execution["result"],
            "model": model,
            "cache_hit": bool(execution.get("cache_hit")),
            "run_reuse": bool(execution.get("run_reuse")),
            "live_call_attempted": bool(execution.get("live_call_attempted")),
            "live_call_id": attempt_ids[-1] if attempt_ids else None,
            "attempt_ids": attempt_ids,
            "attempt_statuses": list(execution.get("attempt_statuses") or []),
            "status": "ok",
            "parsed_success": True,
            "prior_strategy_fingerprint": prior_strategy_fingerprint,
            "schema_version": LLM_QUERY_REPLANNER_SCHEMA_VERSION,
            "prompt_version": LLM_QUERY_REPLANNER_PROMPT_VERSION,
        }
    return {
        "refined_query_variants": deterministic_queries[:max_queries],
        "reason": (
            "LLM query replanner unavailable; deterministic refinement preserved: "
            + str(execution.get("error") or execution.get("status"))
        ),
        "model": model,
        "cache_hit": False,
        "run_reuse": False,
        "live_call_attempted": bool(execution.get("live_call_attempted")),
        "live_call_id": None,
        "triggering_failed_llm_call_ids": attempt_ids,
        "attempt_ids": attempt_ids,
        "attempt_statuses": list(execution.get("attempt_statuses") or []),
        "status": execution.get("status"),
        "parsed_success": False,
        "prior_strategy_fingerprint": prior_strategy_fingerprint,
        "schema_version": LLM_QUERY_REPLANNER_SCHEMA_VERSION,
        "prompt_version": LLM_QUERY_REPLANNER_PROMPT_VERSION,
        "fallback_reason": str(
            execution.get("error") or execution.get("status")
        ),
    }


def refinement_action_plan(reason: str, position: int) -> tuple[str, list[dict]]:
    """Declare only actions dispatched by the literature-query executor."""
    if reason == "adaptive_extension_citation_and_related_record_expansion":
        action = "backward_citation_chain" if position % 2 else "forward_citation_chain"
        return action, [{"action_type": action}]
    if reason == "score_claim_low_yield_switch_to_exact_title_fulltext_citation_and_alias_strategy":
        action = (
            "exact_identifier_or_title_lookup"
            if position == 1 else "keyword_literature_search"
        )
        return action, [{"action_type": action}]
    # These refinements change terms used in PubMed/Europe PMC. Full-text,
    # citation-chain, identifier-resolution, and database work are separate
    # executor actions and must only appear when actually dispatched.
    return "keyword_literature_search", [{"action_type": "keyword_literature_search"}]


def refinement_query_construction_metadata(reason: str, position: int) -> dict:
    """Preserve query-building tactics without pretending they were executed."""
    alias_expansion = bool(
        reason in {
            "score_claim_low_yield_switch_to_exact_title_fulltext_citation_and_alias_strategy",
            "score_claim_switch_to_historical_name_and_genome_paper_strategy",
            "identity_not_exact_add_accession_alias_exact_phrase",
        }
        and (
            reason != "score_claim_low_yield_switch_to_exact_title_fulltext_citation_and_alias_strategy"
            or position > 1
        )
    )
    return {
        "strategy": reason,
        "alias_expansion_applied": alias_expansion,
        "alias_expansion_role": "literature_query_construction" if alias_expansion else None,
    }


def refined_queries_for_request(request, sample, score_payload, outcome, iteration, max_queries, args=None):
    max_queries = max(1, int(max_queries or 2))
    identity_terms = score_identity_terms(score_payload, sample)
    # Prefer the natural-phage form used by the literature indexes.  The
    # canonical taxonomy/accession remains in the filter appended by the
    # fetcher, together with all safe aliases.
    exact_term = next(
        (
            term for term in identity_terms
            if str(term).lower().startswith(("bacteriophage ", "phage "))
        ),
        identity_terms[0] if identity_terms else sample,
    )
    domain_terms = request_domain_query_terms(request)
    score_focus_a, score_focus_b = score_claim_literature_focus(request)
    rejection_counts = outcome.get("rejection_reason_counts") or {}
    records_found = int(outcome.get("records_found") or 0)
    refinement_trigger = (
        refinement_trigger_for_outcome(outcome)
        or outcome.get("refinement_trigger")
        or (
            "unresolved_score_leaf"
            if int(iteration or 1) > 1
            and request_is_score_critical(request)
            else None
        )
    )
    if rejection_counts.get("routing_invariant_failure"):
        return [], "routing_invariant_failure_fix_router_before_refetch"
    score_claim = request_is_score_critical(request)
    if score_claim and refinement_trigger in {
        "duplicate_rate_ge_70_percent", "poor_recall_warning", "zero_identity_survivors",
        "zero_directness_survivors", "zero_domain_survivors", "zero_usable_evidence_links",
    }:
        # Required score leaves use an explicit finite strategy ladder.  A
        # zero-yield search is a cue to change method, never a scientific
        # conclusion.  The queries are intentionally distinct by iteration
        # so the attempt manifest can reject accidental repetitions and show
        # exactly which strategy justified each adaptive extension.
        score_strategy_ladder = {
            1: (
                "score_claim_low_yield_switch_to_exact_phage_genome_and_domain_strategy",
                [
                    f'"{exact_term}" complete genome',
                    f'"{exact_term}" ({score_focus_b})',
                ],
            ),
            2: (
                "score_claim_switch_to_exact_phage_annotation_and_lifecycle_strategy",
                [
                    f'"{exact_term}" genome sequence annotation',
                    f'"{exact_term}" {score_focus_a}',
                ],
            ),
            3: (
                "score_claim_switch_to_genome_characterization_paper_strategy",
                [
                    f'"{exact_term}" genome characterization',
                    f'"{exact_term}" ({score_focus_b})',
                ],
            ),
            4: (
                "score_claim_switch_to_historical_name_and_genome_paper_strategy",
                [
                    f'"{exact_term}" natural isolate characterization',
                    f'"{exact_term}" {score_focus_a}',
                ],
            ),
            5: (
                "score_claim_switch_to_citation_chain_strategy",
                [
                    f'"{exact_term}" primary characterization',
                    f'"{exact_term}" genome study',
                ],
            ),
            6: (
                "score_claim_switch_to_negative_evidence_and_contradiction_strategy",
                [
                    f'"{exact_term}" ({score_focus_b})',
                    f'"{exact_term}" contradiction',
                ],
            ),
            7: (
                "score_claim_switch_to_isolation_host_and_primary_characterization_strategy",
                [
                    f'"{exact_term}" isolation host',
                    f'"{exact_term}" morphology genome',
                ],
            ),
            8: (
                "score_claim_final_cross_source_literature_strategy",
                [
                    f'"{exact_term}" review',
                    f'"{exact_term}" genome',
                ],
            ),
        }
        reason, queries = score_strategy_ladder.get(
            min(max(1, int(iteration or 1)), 8),
            score_strategy_ladder[8],
        )
    elif int(iteration or 1) >= 3 and request.get("claim_type") == "therapeutic_interpretation":
        reason = "adaptive_extension_switch_to_in_vivo_and_biofilm_assay_strategy"
        queries = [
            f'"{exact_term}" biofilm eradication assay',
            f'"{exact_term}" in vivo infection therapeutic efficacy',
        ]
    elif int(iteration or 1) >= 3 and request.get("claim_type") == "host_evidence":
        reason = "adaptive_extension_switch_to_receptor_and_susceptibility_panel_strategy"
        queries = [
            f'"{exact_term}" receptor adsorption efficiency of plating',
            f'"{exact_term}" susceptible host strain panel',
        ]
    elif records_found == 0:
        reason = "zero_records_broaden_exact_name_once"
        queries = [
            f"{sample} {domain_terms}",
            f'"{sample}" {domain_terms.split()[0]}',
        ]
    elif rejection_counts.get("wrong_domain"):
        reason = "wrong_domain_tighten_domain_terms"
        queries = [f'"{exact_term}" {domain_terms} direct assay']
    elif rejection_counts.get("identity_not_exact"):
        reason = "identity_not_exact_add_accession_alias_exact_phrase"
        queries = [f'"{term}" {domain_terms}' for term in identity_terms[:2]]
    elif rejection_counts.get("tool_component_only"):
        reason = "tool_component_only_exclude_component_terms"
        queries = [f'"{exact_term}" {domain_terms} NOT display NOT library NOT polymerase NOT component']
    else:
        reason = "context_only_add_direct_assay_terms"
        queries = [f'"{exact_term}" {domain_terms} direct efficacy assay']

    funded_strategy = dict(
        (getattr(args, "_adaptive_strategy_by_claim", {}) or {}).get(
            request.get("claim_id")
        ) or {}
    ) if args is not None else {}
    if funded_strategy.get("strategy") == "citation_and_related_record_expansion":
        seed_ids = [
            str(item) for item in funded_strategy.get("seed_record_ids") or []
            if str(item).isdigit()
        ]
        if seed_ids:
            reason = "adaptive_extension_citation_and_related_record_expansion"
            queries = [
                f"pubmed:{seed_id}:citations-and-related"
                for seed_id in seed_ids[:max_queries]
            ]

    prior_query_texts = [
        query.get("europe_pmc_query") or query.get("query") if isinstance(query, dict) else query
        for query in request.get("suggested_queries") or []
    ]
    prior_query_texts.extend(outcome.get("query_history") or [])
    prior = {
        normalize_query_text(
            query.get("europe_pmc_query") or query.get("query") if isinstance(query, dict) else query
        )
        for query in (
            list(request.get("suggested_queries") or [])
            + list(outcome.get("query_history") or [])
        )
    }
    replanner_eligible = refinement_trigger in {
        "zero_identity_survivors",
        "only_duplicate_or_tool_component_results",
        "duplicate_rate_ge_70_percent",
        "zero_directness_survivors",
        "zero_domain_survivors",
        "poor_recall_warning",
        "confidence_unchanged_more_literature_can_help",
        "zero_usable_evidence_links",
    }
    replanner_enabled = bool(args and getattr(args, "llm_query_replanner_enabled", False))
    used_total = int(getattr(args, "_llm_query_replanner_used_total", 0) or 0) if args else 0
    used_by_claim = dict(getattr(args, "_llm_query_replanner_used_by_claim", {}) or {}) if args else {}
    claim_id = request.get("claim_id")
    per_claim_limit = int(getattr(args, "max_llm_query_replans_per_claim", 1) or 0) if args else 0
    total_limit = int(getattr(args, "max_llm_query_replans_total", 12) or 0) if args else 0
    is_core_replan = bool(args and getattr(args, "_replanner_active_claim_is_core", False))
    pending_core_replans = int(getattr(args, "_replanner_core_claims_pending", 0) or 0) if args else 0
    optional_replan_blocked = bool(replanner_eligible and not is_core_replan and pending_core_replans > 0)
    genomic_safety_claim = str(claim_id or "").endswith((
        "_AMR_VIRULENCE",
        "_GENOMIC_LYSOGENY_MARKERS",
        "_LIFECYCLE_BEHAVIOUR",
    ))
    deterministic_ladder_exhausted = bool(
        not genomic_safety_claim or int(iteration or 1) >= 6
    )
    within_llm_budget = bool(
        replanner_enabled
        and replanner_eligible
        and deterministic_ladder_exhausted
        and used_total < total_limit
        and int(used_by_claim.get(claim_id, 0)) < per_claim_limit
        and not optional_replan_blocked
    )
    llm_result = None
    if within_llm_budget:
        llm_result = call_llm_query_replanner(args, request, sample, outcome, queries, max_queries)
        queries = llm_result.get("refined_query_variants") or queries
        used_total += 1
        used_by_claim[claim_id] = int(used_by_claim.get(claim_id, 0)) + 1
        args._llm_query_replanner_used_total = used_total
        args._llm_query_replanner_used_by_claim = used_by_claim

    refined = []
    def replanner_proposal_source(result):
        if result and result.get("parsed_success"):
            return "cached_llm" if result.get("cache_hit") else "live_llm"
        if result and result.get("triggering_failed_llm_call_ids"):
            return "deterministic_fallback_after_llm_failure"
        # A disabled/budget-blocked replanner did not create or trigger the
        # deterministic query.  It is ordinary deterministic refinement, not
        # an LLM-failure fallback.
        return "deterministic_refinement"

    if not optional_replan_blocked:
        for index, query in enumerate(queries, start=1):
            if (
                not query
                or normalize_query_text(query) in prior
                or any(
                    query_utils.semantic_query_duplicate(query, prior_query)
                    for prior_query in prior_query_texts
                    if prior_query
                )
            ):
                continue
            prior_terms = set().union(*(query_term_set(item) for item in prior_query_texts)) if prior_query_texts else set()
            current_terms = query_term_set(query)
            action_type, action_sequence = refinement_action_plan(reason, index)
            construction_metadata = refinement_query_construction_metadata(
                reason, index
            )
            proposal_source = replanner_proposal_source(llm_result)
            accepted_action_id = "accepted-query-action-" + hashlib.sha256(
                f"{request.get('claim_id')}|{iteration}|{index}|{query}".encode("utf-8")
            ).hexdigest()[:20]
            refined.append({
                "label": f"refined-{iteration}-{index}",
                "europe_pmc_query": query,
                "pubmed_query": query,
                "refinement_reason": reason,
                "query_diff_reason": (
                    llm_result.get("reason") if llm_result and llm_result.get("status") == "ok" else reason
                ),
                "refinement_trigger": refinement_trigger,
                "prior_strategy": request.get("strategy_class")
                or request.get("query_strategy")
                or request.get("query_source")
                or "initial_exact_candidate_domain_strategy",
                "action_type": action_type,
                "action_sequence": action_sequence,
                "query_construction_metadata": construction_metadata,
                "proposal_source": proposal_source,
                "live_call_id": (
                    llm_result.get("live_call_id")
                    if proposal_source == "live_llm" else None
                ),
                "proposal_event_id": (
                    llm_result.get("live_call_id")
                    if proposal_source in {"live_llm", "cached_llm"} else None
                ),
                "raw_proposal_text": query,
                "triggering_failed_llm_call_ids": list(
                    (llm_result or {}).get(
                        "triggering_failed_llm_call_ids"
                    ) or []
                ),
                "fallback_reason": (
                    (llm_result or {}).get("fallback_reason")
                    if proposal_source
                    == "deterministic_fallback_after_llm_failure"
                    else None
                ),
                "deterministic_strategy": reason,
                "strategy_class": funded_strategy.get("strategy") or "deterministic_refinement",
                "extension_decision_id": funded_strategy.get("extension_decision_id"),
                "expansion_seed_record_ids": list(funded_strategy.get("seed_record_ids") or []),
                "identity_filter_mode": (
                    "already_scoped"
                    if reason == "adaptive_extension_citation_and_related_record_expansion"
                    else None
                ),
                "deterministic_strategy_version": (
                    query_utils.DETERMINISTIC_QUERY_STRATEGY_VERSION
                    if proposal_source.startswith("deterministic_") else None
                ),
                "failure_analysis": (
                    llm_result.get("reason") if llm_result and llm_result.get("status") == "error" else None
                ),
                "strategy_change": reason,
                "accepted_query_or_action_id": accepted_action_id,
                "terms_added": sorted(current_terms - prior_terms),
                "terms_removed": sorted(prior_terms - current_terms),
            })
            if len(refined) >= max_queries:
                break
        if not refined and not genomic_safety_claim:
            fallback = f'{sample} {domain_terms} direct evidence iteration {iteration}'
            prior_terms = set().union(*(query_term_set(item) for item in prior_query_texts)) if prior_query_texts else set()
            current_terms = query_term_set(fallback)
            action_type, action_sequence = refinement_action_plan(reason, 1)
            construction_metadata = refinement_query_construction_metadata(
                reason, 1
            )
            refined.append({
                "label": f"refined-{iteration}-fallback",
                "europe_pmc_query": fallback,
                "pubmed_query": fallback,
                "refinement_reason": reason,
                "query_diff_reason": f"{reason}; forced_material_difference_from_prior_iteration",
                "refinement_trigger": refinement_trigger,
                "prior_strategy": request.get("strategy_class")
                or request.get("query_strategy")
                or request.get("query_source")
                or "initial_exact_candidate_domain_strategy",
                "action_type": action_type,
                "action_sequence": action_sequence,
                "query_construction_metadata": construction_metadata,
                "proposal_source": replanner_proposal_source(llm_result),
                "live_call_id": (
                    llm_result.get("live_call_id")
                    if llm_result and llm_result.get("parsed_success")
                    and not llm_result.get("cache_hit") else None
                ),
                "proposal_event_id": (
                    llm_result.get("live_call_id")
                    if llm_result and llm_result.get("parsed_success") else None
                ),
                "raw_proposal_text": fallback,
                "triggering_failed_llm_call_ids": list(
                    (llm_result or {}).get(
                        "triggering_failed_llm_call_ids"
                    ) or []
                ),
                "fallback_reason": (
                    (llm_result or {}).get("fallback_reason")
                    if llm_result and not llm_result.get("parsed_success")
                    else None
                ),
                "deterministic_strategy": reason,
                "strategy_class": funded_strategy.get("strategy") or "deterministic_refinement",
                "extension_decision_id": funded_strategy.get("extension_decision_id"),
                "expansion_seed_record_ids": list(funded_strategy.get("seed_record_ids") or []),
                "identity_filter_mode": (
                    "already_scoped"
                    if reason == "adaptive_extension_citation_and_related_record_expansion"
                    else None
                ),
                "deterministic_strategy_version": (
                    query_utils.DETERMINISTIC_QUERY_STRATEGY_VERSION
                    if not llm_result or not llm_result.get("parsed_success")
                    else None
                ),
                "failure_analysis": (
                    llm_result.get("reason") if llm_result and llm_result.get("status") == "error" else None
                ),
                "strategy_change": reason,
                "accepted_query_or_action_id": "accepted-query-action-" + hashlib.sha256(
                    f"{request.get('claim_id')}|{iteration}|fallback|{fallback}".encode("utf-8")
                ).hexdigest()[:20],
                "terms_added": sorted(current_terms - prior_terms),
                "terms_removed": sorted(prior_terms - current_terms),
            })
        elif not refined and genomic_safety_claim:
            # Cosmetic wording changes and backend/compiler formatting are not
            # evidence strategies.  Once every bounded proposal is equivalent
            # to an executed query, terminalize the acquisition route instead
            # of manufacturing an iteration-number fallback query.
            outcome["more_fetching_can_help"] = False
            outcome["no_materially_new_strategy"] = True
            outcome["terminal_state"] = "no_materially_new_strategy"
            outcome["terminal_reason"] = (
                "all_bounded_replanner_proposals_semantically_duplicate"
            )
    deterministic_executed = bool(replanner_eligible and refined)
    live_executed = bool(llm_result and llm_result.get("live_call_attempted"))
    cached_executed = bool(llm_result and llm_result.get("cache_hit"))
    parsed_llm = bool(llm_result and llm_result.get("parsed_success"))
    fallback_executed = bool(
        llm_result
        and not parsed_llm
        and llm_result.get("triggering_failed_llm_call_ids")
        and refined
    )
    proposal_source = (
        "cached_llm" if parsed_llm and cached_executed else
        "live_llm" if parsed_llm else
        "deterministic_fallback_after_llm_failure" if fallback_executed else
        "deterministic_refinement" if deterministic_executed else
        None
    )
    replanner_trace = {
        "triggered": bool(replanner_eligible),
        "replan_required": replanner_eligible,
        "replanner_requested": bool(replanner_eligible),
        "replanner_executed": deterministic_executed,
        "replanner_type": (
            "cached_llm_query_replanner" if parsed_llm and cached_executed else
            "live_llm_query_replanner" if parsed_llm else
            "deterministic_fallback_after_llm_failure" if fallback_executed else
            "deterministic_query_refinement" if deterministic_executed else
            None
        ),
        "llm_proposals_generated": (
            len(llm_result.get("refined_query_variants") or [])
            if parsed_llm else 0
        ),
        "deterministic_fallback_proposals_generated": (
            len(refined) if fallback_executed else 0
        ),
        "proposals_generated": len(refined),
        "proposals_accepted": len(refined),
        "logical_queries_executed": 0,
        "backend_requests_executed": 0,
        "skip_or_failure_reason": (
            None if deterministic_executed else
            "disabled" if replanner_eligible and not replanner_enabled else
            "optional_budget_reserved_for_score_critical_claims" if optional_replan_blocked else
            "deterministic_strategy_ladder_not_exhausted" if replanner_eligible and not deterministic_ladder_exhausted else
            "budget_exhausted" if replanner_eligible and replanner_enabled and not within_llm_budget else
            reason
        ),
        "triggered_by_core_score_claim": is_core_replan,
        "deterministic_strategy_ladder_exhausted": deterministic_ladder_exhausted,
        "enabled": replanner_enabled,
        "bounded": True,
        "max_calls_per_claim": per_claim_limit,
        "max_calls_total": total_limit,
        "live_call_attempted": live_executed,
        "cache_hit": cached_executed,
        "proposal_source": proposal_source,
        "live_call_id": (
            llm_result.get("live_call_id") if parsed_llm else None
        ),
        "llm_attempt_outcome": (
            llm_result.get("status") if llm_result else "not_attempted"
        ),
        "triggering_failed_llm_call_ids": list(
            (llm_result or {}).get("triggering_failed_llm_call_ids") or []
        ),
        "fallback_reason": (
            (llm_result or {}).get("fallback_reason")
            if fallback_executed else None
        ),
        "failure_analysis": (
            llm_result.get("reason") if llm_result and llm_result.get("status") == "error" else
            None if deterministic_executed else
            "no accepted proposal" if replanner_eligible else None
        ),
        "strategy_change": reason if replanner_eligible else None,
        "accepted_query_or_action_ids": [
            item.get("accepted_query_or_action_id") for item in refined
            if item.get("accepted_query_or_action_id")
        ],
        "status": llm_result.get("status") if llm_result else (
            "disabled" if replanner_eligible and not replanner_enabled else
            "optional_budget_reserved_for_score_critical_claims" if optional_replan_blocked else
            "budget_exhausted" if replanner_eligible and replanner_enabled and not within_llm_budget else
            "not_triggered"
        ),
        "refined_query_variants": [item["europe_pmc_query"] for item in refined],
        "reason": llm_result.get("reason") if llm_result else reason,
        "terms_added": sorted({term for item in refined for term in item.get("terms_added") or []}),
        "terms_removed": sorted({term for item in refined for term in item.get("terms_removed") or []}),
        "confidence_effect": 0.0,
    }
    if args is not None and replanner_eligible:
        # Preserve replanner execution across iterative planner snapshots.
        replanner_items = list(getattr(args, "_llm_query_replanner_items", []) or [])
        replanner_item = {
            "sample": sample,
            "claim_id": claim_id,
            "leaf_claim_id": request.get("leaf_claim_id") or claim_id,
            "iteration": int(iteration or 1),
            **replanner_trace,
        }
        item_key = (replanner_item.get("claim_id"), replanner_item.get("leaf_claim_id"))
        existing_item = next(
            (
                item for item in replanner_items
                if (item.get("claim_id"), item.get("leaf_claim_id")) == item_key
            ),
            None,
        )
        new_item_used = bool(replanner_item.get("replanner_executed"))
        if existing_item and bool(existing_item.get("live_call_attempted") or existing_item.get("cache_hit")) and not new_item_used:
            args._llm_query_replanner_items = replanner_items
        else:
            replanner_items = [
                item for item in replanner_items
                if (item.get("claim_id"), item.get("leaf_claim_id")) != item_key
            ]
            replanner_items.append(replanner_item)
            args._llm_query_replanner_items = replanner_items
    for item in refined:
        item["llm_query_replanner"] = replanner_trace
    return refined, reason


def refine_requests_for_iteration(requests, sample, score_payload, prior_outcomes, iteration, max_queries, args=None):
    refined = []
    ordered_requests = sorted(
        requests or [],
        key=lambda request: (request_budget_priority(request), str(request.get("claim_id") or "")),
    )
    core_replan_claims = {
        request.get("claim_id")
        for request in ordered_requests
        if request_is_score_critical(request)
        and (prior_outcomes or {}).get(request.get("claim_id"))
        and int((prior_outcomes or {}).get(request.get("claim_id"), {}).get("records_after_directness_filter") or 0) == 0
    }
    if args is not None:
        args._replanner_core_claims_pending = len(core_replan_claims)
    for request in ordered_requests:
        outcome = (prior_outcomes or {}).get(request.get("claim_id"))
        if not outcome or (
            int(outcome.get("records_after_directness_filter") or 0) > 0
            and outcome.get("more_fetching_can_help") is not True
        ):
            continue
        if args is not None:
            args._replanner_active_claim_is_core = request.get("claim_id") in core_replan_claims
        queries, reason = refined_queries_for_request(
            request,
            sample,
            score_payload,
            outcome,
            iteration,
            max_queries,
            args=args,
        )
        if not queries:
            if args is not None and request.get("claim_id") in core_replan_claims:
                core_replan_claims.discard(request.get("claim_id"))
                args._replanner_core_claims_pending = len(core_replan_claims)
            continue
        refined.append({
            **request,
            "suggested_queries": queries,
            "reason": reason,
            "query_iteration": iteration,
            "refined_from_iteration": iteration - 1,
            "query_diff_reason": queries[0].get("query_diff_reason"),
            "refinement_trigger": queries[0].get("refinement_trigger"),
            "llm_query_replanner": queries[0].get("llm_query_replanner"),
        })
        if args is not None and request.get("claim_id") in core_replan_claims:
            core_replan_claims.discard(request.get("claim_id"))
            args._replanner_core_claims_pending = len(core_replan_claims)
    if args is not None:
        args._replanner_active_claim_is_core = False
    return refined


def adaptive_retry_request_for_outcome(sample, claim_id, outcome, iteration):
    """Recover an unresolved externally searchable claim missing from a stale request file."""
    claim_text = str(claim_id or "")
    normalized = claim_text.upper()
    if "THERAPEUTIC_READINESS" in normalized:
        claim_type = "therapeutic_interpretation"
        domain_terms = "phage therapy killing biofilm assay"
    elif "HOST_EVIDENCE" in normalized:
        claim_type = "host_evidence"
        domain_terms = "host range EOP assay"
    elif "TRANSDUCTION" in normalized:
        claim_type = "transduction_safety"
        domain_terms = "generalized transduction lateral gene transfer transduction safety"
    elif any(token in normalized for token in ("LYSOGENY", "TEMPERATE", "SAFETY")):
        claim_type = "lifestyle_safety"
        domain_terms = "lytic lysogeny integrase transduction safety"
    elif "AMR" in normalized or "VIRULENCE" in normalized or "TOXIN" in normalized:
        claim_type = "amr_virulence"
        domain_terms = "complete genome antibiotic resistance virulence toxin"
    elif "SCORE" in normalized or "RANKING" in normalized:
        claim_type = "score_reliability"
        domain_terms = "complete genome lytic lysogeny transduction safety"
    else:
        return None
    request = {
        "claim_id": claim_text,
        "claim_type": claim_type,
        "request_type": "fetchable_literature_gap",
        "priority": "high",
        "ranking_critical": request_is_score_critical({"claim_type": claim_type, "claim_id": claim_text}),
        "score_critical": request_is_score_critical({"claim_type": claim_type, "claim_id": claim_text}),
        "status": "open",
        "fetch_allowed": True,
        "suggested_queries": [
            f'"bacteriophage {sample}" {domain_terms}',
            f'"{sample}" {domain_terms.split()[0]}',
        ],
        "reason": "adaptive_retry_recovered_from_unresolved_claim_outcome",
        "query_iteration": int(iteration or 1),
        "refined_from_iteration": int(iteration or 1) - 1,
        "evidence_request_id": evidence_request_id(sample, {"claim_id": claim_text, "claim_type": claim_type}),
        "adaptive_retry": True,
        "budget_source": "adaptive_extension",
        "extension_reason": adaptive_extension_reason_for_outcome(claim_text, outcome),
        "adaptive_retry_reason": (
            "zero_records" if int(outcome.get("records_found") or 0) == 0 else
            "zero_identity_survivors" if int(outcome.get("records_after_identity_filter") or 0) == 0 else
            "zero_directness_survivors"
        ),
    }
    return request


def claim_belongs_to_sample(claim_id, sample):
    claim = str(claim_id or "").strip().lower()
    candidate = str(sample or "").strip().lower()
    return bool(claim and candidate and (claim == candidate or claim.startswith(f"{candidate}_") or claim.startswith(f"{candidate} ")))


def adaptive_extension_reason_for_outcome(claim_id, outcome):
    if int(outcome.get("records_found") or 0) == 0:
        reason = "zero_records_mandatory_refined_retry"
    elif int(outcome.get("records_after_identity_filter") or 0) == 0:
        reason = "zero_identity_survivors_refined_retry"
    elif int(outcome.get("records_after_directness_filter") or 0) == 0:
        reason = "zero_directness_survivors_refined_retry"
    elif outcome.get("poor_recall_warning"):
        reason = "poor_recall_refined_retry"
    else:
        reason = "novel_promising_record_refined_retry"
    return f"{claim_id}:{reason}"


def fetch_record_key(record):
    return str(
        record.get("pmid")
        or record.get("doi")
        or record.get("pmcid")
        or record.get("title")
        or id(record)
    ).lower()


def build_iteration_fetch_traces(targeted_fetch_phase, iteration, max_iterations):
    traces = []
    outcomes = {}
    unique_record_ids_by_claim = {}
    for completed in targeted_fetch_phase.get("completed") or []:
        metadata = load_fetch_metadata(completed)
        logs = metadata.get("fetch_log") or []
        records = list(metadata.get("records") or []) + list(metadata.get("rejected_records_preview") or [])
        pair_by_logical_id = {}
        for pair in metadata.get("query_pairs") or []:
            for field in ("europe_pmc_query", "pubmed_query"):
                query = pair.get(field)
                if query:
                    logical_id = pair.get("logical_query_id") or query_utils.logical_query_id(pair)
                    pair_by_logical_id[logical_id] = {
                        "slot_id": pair.get("slot_id"),
                        "leaf_claim_id": pair.get("leaf_claim_id") or pair.get("triggered_by_claim_id"),
                        "query_text": pair.get("logical_query_text") or pair.get("europe_pmc_query") or query,
                        "query_reason": (
                            pair.get("refinement_reason")
                            or pair.get("query_plan_reason")
                            or "exact_candidate_domain_query"
                        ),
                        "query_diff_reason": pair.get("query_diff_reason"),
                        "refinement_trigger": pair.get("refinement_trigger"),
                        "terms_added": pair.get("terms_added") or [],
                        "terms_removed": pair.get("terms_removed") or [],
                        "proposal_source": pair.get("proposal_source"),
                        "strategy_class": pair.get("strategy_class"),
                        "extension_decision_id": pair.get("extension_decision_id"),
                    }
        grouped_logs = {}
        for log in logs:
            logical_id = log.get("logical_query_id") or hashlib.sha256(
                f"{log.get('triggered_by_claim_id')}|{normalize_query_text(log.get('query'))}".encode("utf-8")
            ).hexdigest()[:20]
            key = (log.get("triggered_by_claim_id"), logical_id)
            grouped_logs.setdefault(key, []).append(log)
        for (claim_id, logical_id), query_logs in grouped_logs.items():
            if not claim_id or not logical_id:
                continue
            pair = pair_by_logical_id.get(logical_id, {})
            executed_logs = [log for log in query_logs if log.get("executed", True)]
            matching_records = [
                record for record in records
                if record.get("triggered_by_claim_id") == claim_id
                and (
                    record.get("logical_query_id") == logical_id
                    or not record.get("logical_query_id")
                    and normalize_query_text(record.get("query")) in {
                        normalize_query_text(log.get("query")) for log in query_logs
                    }
                )
            ]
            unique_records = {fetch_record_key(record): record for record in matching_records}.values()
            unique_record_ids_by_claim.setdefault(claim_id, set()).update(
                fetch_record_key(record) for record in matching_records
            )
            identity = []
            domain = []
            directness = []
            rejection_counts = {}
            for record in unique_records:
                screen = record.get("pre_pdf_screen") or {}
                if screen.get("metadata_identity_pass"):
                    identity.append(record)
                if screen.get("metadata_identity_pass") and screen.get("domain_pass"):
                    domain.append(record)
                if screen.get("metadata_identity_pass") and screen.get("domain_pass") and screen.get("directness_pass"):
                    directness.append(record)
                if screen.get("skip_reason"):
                    reason = canonical_refinement_reason(screen.get("skip_reason"))
                    rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            records_found = sum(int(log.get("result_count") or 0) for log in query_logs)
            source_failures = [
                {
                    "backend": log.get("database") or log.get("source") or "unknown",
                    "error": str(log.get("error") or log.get("failure_analysis") or "source_failure"),
                }
                for log in query_logs
                if log.get("error")
                or str(log.get("status") or "").lower() in {"search_failed", "failed", "source_failure"}
            ]
            all_backends_failed = bool(executed_logs) and bool(source_failures) and len(source_failures) == len(executed_logs)
            duplicate_records = sum(
                int(log.get("duplicate_record_count") or log.get("duplicates_only_count") or 0)
                for log in query_logs
            )
            new_unique_records = sum(int(log.get("new_unique_records") or 0) for log in query_logs)
            new_identity_survivors = sum(int(log.get("new_identity_survivors") or 0) for log in query_logs)
            new_directness_survivors = sum(int(log.get("new_directness_survivors") or 0) for log in query_logs)
            new_fulltext_records = {
                fetch_record_key(record)
                for record in matching_records
                if (
                    record.get("full_text_downloaded") is True
                    or any(
                        attempt.get("access_result") == "obtained"
                        for attempt in record.get("canonical_fulltext_route_attempts") or []
                    )
                )
                and record.get("paper_registry_status") != "hit"
            }
            new_fulltexts_obtained = len(new_fulltext_records)
            if duplicate_records:
                rejection_counts["duplicate"] = duplicate_records
            if records_found and not matching_records:
                rejection_counts["filtered_before_candidate_stage"] = records_found
            refined_next = bool(executed_logs) and iteration < max_iterations and not directness
            stop_reason = (
                str(next((log.get("skip_reason") for log in query_logs if log.get("skip_reason")), "query_rejected_before_execution"))
                if not executed_logs else
                "persistent_source_failure"
                if all_backends_failed else
                "direct_candidate_found"
                if directness else
                "refinement_scheduled"
                if refined_next else
                "zero_records_after_retry"
                if records_found == 0 else
                "no_direct_candidates_after_retry"
            )
            query_text = pair.get("query_text") or query_logs[0].get("query")
            traces.append({
                "claim_id": claim_id,
                "leaf_claim_id": pair.get("leaf_claim_id") or next((log.get("leaf_claim_id") for log in query_logs if log.get("leaf_claim_id")), claim_id),
                "slot_id": pair.get("slot_id"),
                "logical_query_id": logical_id,
                "query_id": logical_id,
                "iteration_number": iteration,
                "query": query_text,
                "query_reason": pair.get("query_reason", "exact_candidate_domain_query"),
                "query_diff_reason": pair.get("query_diff_reason"),
                "refinement_trigger": pair.get("refinement_trigger"),
                "terms_added": pair.get("terms_added") or [],
                "terms_removed": pair.get("terms_removed") or [],
                "proposal_source": pair.get("proposal_source"),
                "strategy_class": pair.get("strategy_class"),
                "extension_decision_id": pair.get("extension_decision_id"),
                "records_found": records_found,
                "source_failures": source_failures,
                "source_failure_count": len(source_failures),
                "persistent_source_failure": all_backends_failed,
                "unique_records": len(unique_records),
                "records_after_identity_filter": len(identity),
                "records_after_domain_filter": len(domain),
                "records_after_directness_filter": len(directness),
                "new_unique_records": new_unique_records,
                "new_identity_survivors": new_identity_survivors,
                "new_directness_survivors": new_directness_survivors,
                "new_fulltexts_obtained": new_fulltexts_obtained,
                "duplicate_records": duplicate_records,
                "duplicate_rate": duplicate_records / records_found if records_found else 0.0,
                "novelty_stop": any(log.get("novelty_stop") for log in query_logs),
                "rejection_reason_counts": rejection_counts,
                "refined_next_query": refined_next,
                "confidence_before": 0.0,
                "confidence_after": 0.0,
                "stop_reason": stop_reason,
                "backend_requests_executed": len(executed_logs),
                "backend_requests": [
                    {
                        "backend_request_id": log.get("backend_request_id") or log.get("backend_call_id") or hashlib.sha256(
                            f"{logical_id}|{log.get('database')}|{normalize_query_text(log.get('query'))}".encode("utf-8")
                        ).hexdigest()[:20],
                        "backend_call_id": log.get("backend_request_id") or log.get("backend_call_id") or hashlib.sha256(
                            f"{logical_id}|{log.get('database')}|{normalize_query_text(log.get('query'))}".encode("utf-8")
                        ).hexdigest()[:20],
                        "backend": log.get("database") or "unknown",
                        "attempt_count": max(1, int(log.get("attempt_count") or 1)),
                        "logical_query_id": logical_id,
                        "slot_id": pair.get("slot_id"),
                        "leaf_claim_id": pair.get("leaf_claim_id") or claim_id,
                    }
                    for log in executed_logs
                ],
                "executed": bool(executed_logs),
                "query_rejected": not bool(executed_logs),
                "query_rejection_reason": next(
                    (log.get("skip_reason") for log in query_logs if log.get("skip_reason")),
                    None,
                ),
                "poor_recall_warning": False,
                "iteration": iteration,
                "query_slot_ids": [pair.get("slot_id")] if pair.get("slot_id") else [],
                "logical_query_ids": [logical_id],
                "backend_request_ids": [
                    log.get("backend_request_id") or log.get("backend_call_id")
                    for log in executed_logs
                    if log.get("backend_request_id") or log.get("backend_call_id")
                ],
                "records_returned": records_found,
                "identity_survivors": len(identity),
                "domain_survivors": len(domain),
                "directness_survivors": len(directness),
                "next_action": (
                    "publish_external_verdict"
                    if directness else
                    "run_bounded_query_replanner"
                    if iteration < max_iterations else
                    "no_materially_novel_strategy_after_replanner_execution"
                ),
                "iteration_outcome": (
                    "persistent_source_failure"
                    if all_backends_failed else
                    "direct_evidence_found"
                    if directness else
                    "pending_replan"
                    if iteration < max_iterations else
                    "no_materially_novel_strategy_after_replanner_execution"
                ),
            })
            outcome = outcomes.setdefault(claim_id, {
                "claim_id": claim_id,
                "records_found": 0,
                "records_after_identity_filter": 0,
                "records_after_domain_filter": 0,
                "records_after_directness_filter": 0,
                "rejection_reason_counts": {},
                "new_unique_records": 0,
                "new_identity_survivors": 0,
                "new_directness_survivors": 0,
                "new_fulltexts_obtained": 0,
                "duplicate_records": 0,
                "source_failures": [],
                "persistent_source_failure": False,
                "novel_strategy_executed": False,
                "query_history": [],
                "exact_identity_seed_record_ids": [],
            })
            outcome["query_history"].append(query_text)
            for field in (
                "records_found", "records_after_identity_filter",
                "records_after_domain_filter", "records_after_directness_filter",
            ):
                outcome[field] += int(traces[-1].get(field) or 0)
            for reason, count in rejection_counts.items():
                outcome["rejection_reason_counts"][reason] = outcome["rejection_reason_counts"].get(reason, 0) + count
            for field in (
                "new_unique_records", "new_identity_survivors",
                "new_directness_survivors", "new_fulltexts_obtained",
                "duplicate_records",
            ):
                outcome[field] += int(traces[-1].get(field) or 0)
            outcome["source_failures"].extend(traces[-1].get("source_failures") or [])
            outcome["exact_identity_seed_record_ids"] = list(dict.fromkeys(
                list(outcome.get("exact_identity_seed_record_ids") or [])
                + [
                    str(record.get("pmid") or record.get("doi") or record.get("pmcid"))
                    for record in identity
                    if record.get("pmid") or record.get("doi") or record.get("pmcid")
                ]
            ))
            outcome["persistent_source_failure"] = bool(
                outcome.get("persistent_source_failure") or traces[-1].get("persistent_source_failure")
            )
            outcome["novel_strategy_executed"] = bool(
                outcome.get("novel_strategy_executed")
                or (
                    traces[-1].get("iteration_number", 1) > 1
                    and (
                        traces[-1].get("terms_added")
                        or traces[-1].get("terms_removed")
                        or traces[-1].get("query_diff_reason")
                    )
                    and not traces[-1].get("query_rejected")
                )
            )
    for claim_id, outcome in outcomes.items():
        claim_traces = [row for row in traces if row.get("claim_id") == claim_id]
        backend_requests = sum(int(row.get("backend_requests_executed") or 0) for row in claim_traces)
        poor_recall = bool(
            backend_requests >= 20
            and len(unique_record_ids_by_claim.get(claim_id, set())) <= 5
            and int(outcome.get("records_after_identity_filter") or 0) == 0
        )
        outcome["backend_requests_executed"] = backend_requests
        outcome["unique_records"] = len(unique_record_ids_by_claim.get(claim_id, set()))
        outcome["duplicate_rate"] = (
            int(outcome.get("duplicate_records") or 0) / int(outcome.get("records_found") or 1)
        ) if int(outcome.get("records_found") or 0) else 0.0
        outcome["poor_recall_warning"] = poor_recall
        outcome["evidence_link_count"] = int(
            outcome.get("new_directness_survivors") or 0
        )
        outcome["more_fetching_can_help"] = bool(
            int(outcome.get("records_after_directness_filter") or 0) == 0
            or any(
                trace.get("iteration_outcome") == "pending_replan"
                or trace.get("refined_next_query") is True
                for trace in claim_traces
            )
        )
        if poor_recall:
            outcome["poor_recall_inspection_targets"] = [
                "over_restrictive_query_terms",
                "alias_expansion",
                "exact_phrase_requirements",
                "backend_result_limits",
                "duplicate_query_generation",
            ]
        for row in claim_traces:
            row["poor_recall_warning"] = poor_recall
    return traces, outcomes


def rederive_iteration_outcomes_after_audit(
    outputs_dir: Path,
    traces: list[dict],
    outcomes: dict,
    iteration: int,
    max_iterations: int,
):
    """Replace prefilter promise with the full audit's scientific result.

    Retrieval directness is only a candidate-selection signal.  It cannot
    suppress a replan after the full audit assigns every survivor a
    nonresolving fate.
    """
    outputs_dir = Path(outputs_dir)
    rederived = []
    for claim_id, outcome in (outcomes or {}).items():
        sample = canonical_candidate_id({"claim_id": claim_id})
        backend = load_json_file(
            Path(audit_output_paths(outputs_dir, sample)["backend_json"])
        ) or {}
        claim = next((
            row for row in backend.get("claim_audits") or []
            if row.get("claim_id") == claim_id
        ), None)
        if not claim:
            continue
        reported_status = str(
            (claim.get("paper_json_consistency") or {}).get("status")
            or claim.get("literature_consistency")
            or ""
        )
        proof_rows = []
        for evidence in (
            (claim.get("paper_json_consistency") or {}).get("evidence")
            or claim.get("paper_evidence_used")
            or []
        ):
            item = compare_scores.build_literature_evidence_item(
                claim,
                evidence,
                sample=sample,
            )
            proof_rows.append(
                compare_scores.proof_row_from_evidence_item(
                    sample,
                    item,
                )
            )
        accepted_proof_rows = [
            row for row in proof_rows
            if row.get("final_route") == "finalist"
            and row.get("verdict") in {
                "supported",
                "partially_supported",
                "weakened",
                "contradicted",
            }
        ]
        resolving = bool(accepted_proof_rows)
        status = (
            reported_status
            if resolving
            else "does_not_address"
            if reported_status in {
                "supports",
                "weakens",
                "contradicts",
            }
            else reported_status
        )
        outcome["post_audit_scientific_status"] = status or "unresolved"
        outcome["post_audit_rederived"] = True
        outcome["evidence_link_count"] = 1 if resolving else 0
        outcome["new_claim_addressing_passages"] = len(accepted_proof_rows)
        outcome["new_accepted_judgments"] = len(accepted_proof_rows)
        outcome["new_directional_information"] = int(bool(accepted_proof_rows))
        outcome["more_fetching_can_help"] = not resolving
        outcome["post_audit_proof_routes"] = [
            {
                "final_route": row.get("final_route"),
                "verdict": row.get("verdict"),
                "proof_strength": row.get("proof_strength"),
                "exact_rejection_reason": row.get(
                    "exact_rejection_reason"
                ),
            }
            for row in proof_rows
        ]
        if not resolving:
            outcome["prefilter_directness_survivors"] = int(
                outcome.get("records_after_directness_filter") or 0
            )
            outcome["records_after_directness_filter"] = 0
            outcome["new_directness_survivors"] = 0
            outcome.setdefault("rejection_reason_counts", {})[
                "post_audit_nonresolving_fate"
            ] = max(
                1,
                int(
                    outcome["rejection_reason_counts"].get(
                        "post_audit_nonresolving_fate"
                    )
                    or 0
                ),
            )
        for trace in traces or []:
            if (
                trace.get("claim_id")
                or trace.get("leaf_claim_id")
            ) != claim_id:
                continue
            trace["post_audit_scientific_status"] = (
                status or "unresolved"
            )
            trace["post_audit_rederived"] = True
            trace["resolving_evidence_link_count"] = (
                1 if resolving else 0
            )
            if not resolving:
                trace["prefilter_directness_survivors"] = int(
                    trace.get("records_after_directness_filter") or 0
                )
                trace["records_after_directness_filter"] = 0
                trace["directness_survivors"] = 0
                trace["new_directness_survivors"] = 0
                trace["refinement_trigger"] = (
                    "zero_usable_evidence_links"
                )
                trace["stop_reason"] = (
                    "post_audit_no_resolving_evidence"
                )
                trace["next_action"] = (
                    "run_bounded_query_replanner"
                    if iteration < max_iterations
                    else (
                        "no_materially_novel_strategy_after_"
                        "replanner_execution"
                    )
                )
                trace["iteration_outcome"] = (
                    "pending_replan"
                    if iteration < max_iterations
                    else (
                        "no_materially_novel_strategy_after_"
                        "replanner_execution"
                    )
                )
        rederived.append({
            "claim_id": claim_id,
            "post_audit_scientific_status": status or "unresolved",
            "resolving_evidence_found": resolving,
            "accepted_proof_row_count": len(accepted_proof_rows),
            "next_action": (
                "publish_external_verdict"
                if resolving else
                "run_bounded_query_replanner"
                if iteration < max_iterations else
                "no_materially_novel_strategy_after_replanner_execution"
            ),
        })
    return rederived


def adaptive_extension_reasons(outcomes):
    """Grant a bounded next strategy when unresolved evidence remains searchable.

    A zero-record / zero-survivor result is not proof that the literature is
    exhausted.  Required score leaves must be given the next registered
    strategy until the configured per-leaf cap or an actual hard stop.
    """
    reasons = []
    for claim_id, outcome in (outcomes or {}).items():
        rejection_counts = outcome.get("rejection_reason_counts") or {}
        if outcome.get("persistent_source_failure"):
            reasons.append(f"{claim_id}:persistent_source_failure_retry_or_replace_backend")
        if int(outcome.get("records_found") or 0) == 0:
            reasons.append(f"{claim_id}:zero_records_mandatory_refined_retry")
        elif int(outcome.get("records_after_identity_filter") or 0) == 0:
            reasons.append(f"{claim_id}:zero_identity_survivors_mandatory_refined_retry")
        elif int(outcome.get("records_after_directness_filter") or 0) == 0:
            reasons.append(f"{claim_id}:zero_directness_survivors_mandatory_refined_retry")
        if outcome.get("poor_recall_warning"):
            reasons.append(f"{claim_id}:poor_recall")
        if int(outcome.get("records_after_identity_filter") or 0) > 0 and int(outcome.get("records_after_directness_filter") or 0) == 0:
            reasons.append(f"{claim_id}:identity_survivors_need_refinement")
        if int(outcome.get("records_after_domain_filter") or 0) > 0 and int(outcome.get("records_after_directness_filter") or 0) == 0:
            reasons.append(f"{claim_id}:domain_survivors_need_refinement")
        if int(outcome.get("records_after_domain_filter") or 0) > 0 and any(
            key in rejection_counts for key in {"identity_not_exact", "wrong_domain", "context_only", "tool_component_only", "manual_review"}
        ):
            reasons.append(f"{claim_id}:directness_or_identity_candidate")
        if int(outcome.get("new_identity_survivors") or 0) > 0 or int(outcome.get("new_directness_survivors") or 0) > 0:
            reasons.append(f"{claim_id}:novel_promising_record")
    return sorted(set(reasons))


def outcome_supports_adaptive_extension(outcome):
    if not outcome:
        return False
    if outcome.get("evidence_link_count") == 0 and outcome.get("more_fetching_can_help") is not False:
        return True
    if outcome.get("poor_recall_warning"):
        return True
    if int(outcome.get("records_after_domain_filter") or 0) > 0 and int(outcome.get("records_after_directness_filter") or 0) == 0:
        return True
    rejection_counts = outcome.get("rejection_reason_counts") or {}
    return int(outcome.get("records_after_domain_filter") or 0) > 0 and any(
        key in rejection_counts for key in {"identity_not_exact", "wrong_domain", "context_only", "tool_component_only", "manual_review"}
    )


def outcome_needs_replan(outcome):
    """Use the post-audit scientific fate, never prefilter directness."""
    return bool(
        outcome
        and int(outcome.get("evidence_link_count") or 0) == 0
        and outcome.get("more_fetching_can_help") is not False
    )


def adaptive_claim_contracts(score_files):
    """Index the selected schema topology for the generic allocator."""
    result = {}
    for score_file in score_files or []:
        payload = load_json_file(Path(score_file)) or {}
        contract = claim_spec.extract_material_claim_specs(payload)
        for parent in (
            (contract.get("schema_topology_contract") or {}).get("score_parents")
            or []
        ):
            for child in parent.get("child_claim_declarations") or []:
                claim_id = child.get("claim_id")
                if claim_id:
                    result[str(claim_id)] = {
                        **child,
                        "parent_id": parent.get("parent_id"),
                        "parent_type": parent.get("parent_type"),
                        "claim_capability_route": (
                            (contract.get("claim_capability_routes") or {}).get(claim_id)
                            or {}
                        ),
                    }
    return result


def adaptive_claim_is_material(args, claim_id, claim_contract=None):
    """Return schema materiality; ID inspection is migration-only fallback."""
    if claim_contract:
        if getattr(args, "genomic_safety_only", False) and (
            claim_contract.get("parent_type") != "genomic_safety"
        ):
            return False
        return bool(claim_contract.get("material"))
    if getattr(args, "genomic_safety_only", False):
        return adaptive_evidence_allocator.legacy_claim_type(claim_id) is not None
    return request_is_score_critical({"claim_id": claim_id}) or any(
        token in str(claim_id or "").upper()
        for token in ("RANKING", "SCORE", "SAFETY", "LIFECYCLE", "AMR", "LYSOGENY")
    )


def record_adaptive_round(
    args,
    iterative_state,
    traces,
    outcomes,
    iteration,
):
    """Persist one post-audit gain row per material leaf and no more."""
    ledger = iterative_state["adaptive_evidence_allocation"]
    initial = adaptive_evidence_allocator.initial_soft_allocation(args)
    latest = {}
    for claim_id, outcome in (outcomes or {}).items():
        claim_contract = (
            iterative_state.get("adaptive_claim_contracts") or {}
        ).get(claim_id) or {}
        claim = adaptive_evidence_allocator.ensure_claim(
            ledger,
            claim_id,
            initial,
            material=adaptive_claim_is_material(args, claim_id, claim_contract),
            canonical_claim_type=claim_contract.get("canonical_claim_type"),
            capability_route=claim_contract.get("claim_capability_route"),
        )
        claim_traces = [
            row for row in traces or []
            if (row.get("claim_id") or row.get("leaf_claim_id")) == claim_id
        ]
        for trace in claim_traces:
            if not trace.get("executed"):
                continue
            name = adaptive_evidence_allocator.strategy_name_from_trace(trace)
            signature = adaptive_evidence_allocator.strategy_signature(name)
            if signature not in claim["executed_strategy_signatures"]:
                claim["executed_strategy_signatures"].append(signature)
        gain = adaptive_evidence_allocator.evidence_gain_from_round(
            claim_id,
            iteration,
            traces=claim_traces,
            outcome=outcome,
        )
        if not getattr(args, "genomic_safety_only", False):
            # Preserve the established finite eight-step ladder outside the
            # selected genomic-safety scope.  This task does not change the
            # ranking/host/therapy controllers.
            gain["meaningful_gain"] = True
        strategy = (
            adaptive_evidence_allocator.strategy_name_from_trace(claim_traces[0])
            if claim_traces else None
        )
        latest[claim_id] = adaptive_evidence_allocator.record_evidence_gain(
            ledger, claim_id, gain, strategy=strategy,
        )
    iterative_state["latest_evidence_gain_by_claim"] = latest
    return latest


def allocate_adaptive_extensions(
    args,
    iterative_state,
    outcomes,
    iteration,
    pipeline_started,
):
    """Make canonical per-leaf extension decisions in a fair stable order."""
    ledger = iterative_state["adaptive_evidence_allocation"]
    unresolved = []
    for claim_id, outcome in (outcomes or {}).items():
        claim_contract = (
            iterative_state.get("adaptive_claim_contracts") or {}
        ).get(claim_id) or {}
        unresolved.append({
            "candidate_id": canonical_candidate_id({"claim_id": claim_id}),
            "claim_id": claim_id,
            "material": adaptive_claim_is_material(args, claim_id, claim_contract),
            "resolved": not outcome_needs_replan(outcome),
        })
    schedule = adaptive_evidence_allocator.fair_unresolved_schedule(unresolved)
    ledger["fair_schedule"].append({"round": iteration, "claims": schedule})
    backend_used = sum(
        int(row.get("backend_requests_executed") or 0)
        for row in iterative_state.get("claim_traces") or []
    )
    llm_used = int(getattr(args, "_llm_query_replanner_used_total", 0) or 0)
    repeated_failures = sum(
        int((outcome or {}).get("persistent_source_failure") is True)
        for outcome in (outcomes or {}).values()
    )
    usage = {
        "runtime_seconds": int(max(0.0, time.perf_counter() - pipeline_started)),
        "backend_requests": backend_used,
        "live_llm_calls": llm_used,
        "repeated_technical_failures": repeated_failures,
    }
    decisions = []
    for scheduled in schedule:
        claim_id = scheduled["claim_id"]
        outcome = (outcomes or {}).get(claim_id) or {}
        claim_row = (ledger.get("claims") or {}).get(claim_id) or {}
        registered_routes = claim_row.get("capability_route") or {}
        registered_capability_ids = {
            route.get("capability_id")
            for key in (
                "applicable_primary_routes", "supporting_routes", "escalation_routes"
            )
            for route in registered_routes.get(key) or []
            if route.get("capability_id")
        }
        decision = adaptive_evidence_allocator.decide_extension(
            ledger,
            claim_id,
            outcome,
            usage=usage,
            material=True,
            resolved=not outcome_needs_replan(outcome),
            technical_blocker=(
                "backend_unavailable"
                if outcome.get("persistent_source_failure")
                and repeated_failures >= int(ledger["hard_guards"]["repeated_technical_failures"])
                else None
            ),
            capabilities={
                "keyword_search",
                *registered_capability_ids,
                *(
                    ["citation_expansion", "related_records"]
                    if outcome.get("exact_identity_seed_record_ids") else []
                ),
                *(
                    ["llm_query_replan"]
                    if getattr(args, "llm_query_replanner_enabled", False) else []
                ),
            },
            proposed_strategy=(
                {
                    "strategy": f"legacy_bounded_strategy_iteration_{iteration + 1}",
                    "strategy_signature": adaptive_evidence_allocator.strategy_signature(
                        f"legacy_bounded_strategy_iteration_{iteration + 1}"
                    ),
                    "scientific_applicability": "preserved_non_genomic_controller_ladder",
                }
                if not getattr(args, "genomic_safety_only", False)
                else None
            ),
            evidence_gain=(iterative_state.get("latest_evidence_gain_by_claim") or {}).get(claim_id),
        )
        decisions.append(decision)
    granted = [row for row in decisions if row.get("granted")]
    iterative_state["adaptive_extension_decisions"] = list(
        ledger.get("extension_decisions") or []
    )
    if granted:
        iterative_state["adaptive_extension_granted"] = True
        iterative_state["adaptive_extension_reasons"] = [
            f"{row['claim_id']}:"
            + (
                "zero_records_mandatory_refined_retry:"
                if int(((outcomes or {}).get(row["claim_id"]) or {}).get("records_found") or 0) == 0
                else ""
            )
            + f"{row['extension_reason']}:{row['strategy_being_funded']['strategy']}"
            for row in granted
        ]
        funded = dict(getattr(args, "_adaptive_strategy_by_claim", {}) or {})
        for row in granted:
            funded[row["claim_id"]] = {
                **(row.get("strategy_being_funded") or {}),
                "extension_decision_id": row.get("extension_decision_id"),
                "seed_record_ids": list(
                    ((outcomes or {}).get(row["claim_id"]) or {}).get(
                        "exact_identity_seed_record_ids"
                    ) or []
                ),
            }
        args._adaptive_strategy_by_claim = funded
    else:
        iterative_state["adaptive_extension_denied"].extend(decisions)
    return granted, decisions


LLM_TRIAGE_DECISIONS = {
    "accepted_resolving_evidence",
    "accepted_context_only",
    "rejected_wrong_identity",
    "rejected_wrong_domain",
    "rejected_insufficient_claim_relevance",
    "rejected_unreliable_or_low_quality",
    "terminal_unavailable_fulltext",
    "terminal_automated_adjudication_failure",
}


def llm_triage_evidence_id(record):
    raw = json.dumps({
        "claim_id": record.get("triggered_by_claim_id"),
        "pmid": record.get("pmid"),
        "doi": record.get("doi"),
        "title": record.get("title"),
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def llm_triage_excerpt(record, max_chars=1600):
    excerpt = str(record.get("abstract") or "").strip()
    if not excerpt and record.get("local_fulltext_path"):
        path = Path(record["local_fulltext_path"])
        if path.exists() and path.is_file():
            try:
                excerpt = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                excerpt = ""
    if not excerpt:
        excerpt = str(record.get("title") or "")
    return " ".join(excerpt.split())[:max_chars]


def llm_triage_ambiguity_type(record):
    screen = record.get("pre_pdf_screen") or {}
    obvious_reject = bool(
        screen.get("source_is_tool_component")
        or screen.get("source_is_family_background")
        or screen.get("source_is_component_or_family")
        or not screen.get("domain_pass")
    )
    positive_gain_or_review = bool(
        float(record.get("expected_confidence_gain") or screen.get("expected_confidence_gain") or 0.0) > 0.0
        or record.get("manual_review_possible")
        or record.get("pdf_required")
    )
    already_finalist = bool(record.get("is_finalist") or record.get("finalist") or record.get("fresh_record_fate") == "finalist")
    if obvious_reject or not positive_gain_or_review or already_finalist:
        return None
    identity_tier = str(
        record.get("identity_tier")
        or record.get("identity_precision")
        or screen.get("identity_tier")
        or screen.get("identity_precision")
        or ""
    ).lower()
    accession = record.get("candidate_accession") or record.get("accession") or screen.get("matched_accession")
    if identity_tier in {"exact_canonical_name", "name_only", "exact_name"} and not accession:
        return "exact_canonical_name_ambiguity"
    if "derivative" in identity_tier or "recombinant" in identity_tier or screen.get("engineered_derivative"):
        return "derivative_versus_exact_ambiguity"
    if (
        screen.get("metadata_identity_pass")
        and (record.get("pdf_required") or record.get("full_text_review_required") or record.get("manual_review_possible"))
    ):
        return "fulltext_directness_ambiguity"
    return None


def deterministic_triage_terminal_fate(record):
    """Close identity/domain cases before they can enter the LLM queue."""
    screen = record.get("pre_pdf_screen") or {}
    source_text = " ".join(
        str(record.get(field) or "").lower()
        for field in ("title", "abstract", "snippet", "full_text")
    )
    existing_fate = str(
        record.get("automated_final_fate")
        or record.get("fresh_record_fate")
        or record.get("terminal_fate")
        or ""
    )
    if existing_fate in {
        "rejected_wrong_identity", "rejected_wrong_domain",
        "accepted_context_only", "rejected_insufficient_claim_relevance",
        "rejected_unreliable_or_low_quality",
    }:
        return existing_fate
    candidate_tool_component = reference_identity.candidate_source_is_tool_or_component(
        record.get("candidate_id"), source_text
    )
    if (
        screen.get("source_is_tool_component")
        or screen.get("source_is_component_or_family")
        or candidate_tool_component
    ):
        return "rejected_wrong_identity"
    if screen.get("metadata_identity_pass") is False:
        return "rejected_wrong_identity"
    if screen.get("domain_pass") is False:
        return "rejected_wrong_domain"
    if screen.get("directness_pass") is False:
        return "accepted_context_only"
    return None


def llm_triage_record_eligible(record):
    return bool(
        deterministic_triage_terminal_fate(record) is None
        and llm_triage_ambiguity_type(record) is not None
    )


def llm_triage_route_after_decision(decision):
    return {
        "accepted_resolving_evidence": "candidate_for_reaudit",
        "accepted_context_only": "context_only",
        "rejected_wrong_identity": "rejected",
        "rejected_wrong_domain": "rejected",
        "rejected_insufficient_claim_relevance": "rejected",
        "rejected_unreliable_or_low_quality": "rejected",
        "terminal_unavailable_fulltext": "terminal_limitation",
        "terminal_automated_adjudication_failure": "technical_failure",
    }.get(decision, "technical_failure")


def build_llm_triage_prompt(record, excerpt):
    return (
        "You are the automated adjudicator for one genuinely ambiguous bacteriophage evidence record. "
        "Return JSON only and satisfy the supplied schema. Never request human or customer review. "
        "The final_fate must be one of the eight production evidence fates. "
        "accepted_resolving_evidence still receives deterministic final validation before consumption. "
        "Transport or parsing problems are technical failures, never scientific evidence conclusions.\n\n"
        f"Claim: {record.get('triggered_by_claim_id')} ({record.get('triggered_by_claim_type')})\n"
        f"Title: {record.get('title')}\nSource: {record.get('database') or record.get('source')}\n"
        f"Excerpt: {excerpt}"
    )


LLM_TRIAGE_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "candidate_identity_applicability",
        "target_claim_applicability",
        "evidence_direction",
        "passage_sufficiency",
        "experimental_system_relevance",
        "confidence_strength",
        "reason",
        "another_automated_action_could_help",
        "recommended_automated_action",
        "final_fate",
    ],
    "properties": {
        "candidate_identity_applicability": {
            "type": "string",
            "enum": ["exact_candidate", "related_candidate", "not_candidate", "uncertain"],
        },
        "target_claim_applicability": {
            "type": "string",
            "enum": ["direct", "context_only", "wrong_domain", "uncertain"],
        },
        "evidence_direction": {
            "type": "string",
            "enum": ["supports", "weakens", "contradicts", "does_not_address"],
        },
        "passage_sufficiency": {
            "type": "string",
            "enum": ["sufficient", "insufficient", "requires_full_text"],
        },
        "experimental_system_relevance": {
            "type": "string",
            "enum": [
                "natural_candidate", "engineered_derivative",
                "method_or_reagent", "other", "uncertain",
            ],
        },
        "confidence_strength": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "reason": {"type": "string"},
        "another_automated_action_could_help": {"type": "boolean"},
        "recommended_automated_action": {
            "type": "string",
            "enum": [
                "none", "fulltext_retrieval", "citation_chain",
                "query_refinement", "retry_llm",
            ],
        },
        "final_fate": {
            "type": "string",
            "enum": sorted(LLM_TRIAGE_DECISIONS),
        },
    },
}


def validate_llm_triage_result(data):
    required_enums = {
        "candidate_identity_applicability": {
            "exact_candidate", "related_candidate", "not_candidate", "uncertain",
        },
        "target_claim_applicability": {
            "direct", "context_only", "wrong_domain", "uncertain",
        },
        "evidence_direction": {
            "supports", "weakens", "contradicts", "does_not_address",
        },
        "passage_sufficiency": {
            "sufficient", "insufficient", "requires_full_text",
        },
        "experimental_system_relevance": {
            "natural_candidate", "engineered_derivative",
            "method_or_reagent", "other", "uncertain",
        },
        "confidence_strength": {"high", "medium", "low"},
        "recommended_automated_action": {
            "none", "fulltext_retrieval", "citation_chain",
            "query_refinement", "retry_llm",
        },
    }
    normalized = {}
    for field, allowed in required_enums.items():
        value = str(data.get(field) or "").strip().lower()
        if value not in allowed:
            raise ValueError(f"invalid automated adjudication {field}: {value}")
        normalized[field] = value
    decision = str(data.get("final_fate") or "").strip().lower()
    if decision not in LLM_TRIAGE_DECISIONS:
        raise ValueError(f"invalid automated adjudication final_fate: {decision}")
    if not isinstance(data.get("another_automated_action_could_help"), bool):
        raise ValueError("another_automated_action_could_help must be boolean")
    if (
        data["another_automated_action_could_help"]
        and normalized["recommended_automated_action"] == "none"
    ):
        raise ValueError("helpful automated action requires a recommended action")
    if (
        not data["another_automated_action_could_help"]
        and normalized["recommended_automated_action"] != "none"
    ):
        raise ValueError("terminal judgment cannot retain a recommended action")
    normalization_reason = None
    if decision == "accepted_resolving_evidence":
        invalid_resolving_fields = []
        if normalized["candidate_identity_applicability"] != "exact_candidate":
            invalid_resolving_fields.append("candidate_identity_applicability")
        if normalized["target_claim_applicability"] != "direct":
            invalid_resolving_fields.append("target_claim_applicability")
        if normalized["passage_sufficiency"] != "sufficient":
            invalid_resolving_fields.append("passage_sufficiency")
        if normalized["experimental_system_relevance"] != "natural_candidate":
            invalid_resolving_fields.append("experimental_system_relevance")
        if normalized["evidence_direction"] not in {
            "supports", "weakens", "contradicts",
        }:
            invalid_resolving_fields.append("evidence_direction")
        if normalized["confidence_strength"] == "low":
            invalid_resolving_fields.append("confidence_strength")
        if invalid_resolving_fields:
            if (
                normalized["candidate_identity_applicability"] == "not_candidate"
                or normalized["experimental_system_relevance"] in {
                    "method_or_reagent", "engineered_derivative",
                }
            ):
                decision = "rejected_wrong_identity"
            elif normalized["target_claim_applicability"] == "wrong_domain":
                decision = "rejected_wrong_domain"
            elif (
                normalized["target_claim_applicability"] == "context_only"
                or normalized["candidate_identity_applicability"] == "related_candidate"
            ):
                decision = "accepted_context_only"
            elif normalized["passage_sufficiency"] == "requires_full_text":
                decision = "terminal_unavailable_fulltext"
            elif normalized["confidence_strength"] == "low":
                decision = "rejected_unreliable_or_low_quality"
            else:
                decision = "rejected_insufficient_claim_relevance"
            normalization_reason = (
                "accepted_resolving_evidence normalized to a nonresolving "
                "automated fate because these fields were incompatible: "
                + ", ".join(invalid_resolving_fields)
            )
            normalized["recommended_automated_action"] = "none"
            data = {**data, "another_automated_action_could_help": False}
    return {
        **normalized,
        "decision": decision,
        "final_fate": decision,
        "reason": str(data.get("reason") or "LLM triage returned no reason")[:1000],
        "another_automated_action_could_help": data["another_automated_action_could_help"],
        "semantic_normalization_reason": normalization_reason,
    }


def call_llm_borderline_triage(args, record):
    model = QWEN8_JUDGE_MODEL if getattr(args, "use_qwen8_judge", False) else getattr(args, "llm_judge_model", evidence_audit.LLM_JUDGE_MODEL)
    excerpt = llm_triage_excerpt(record)
    prompt = build_llm_triage_prompt(record, excerpt)
    cache_key = hashlib.sha256(json.dumps({"model": model, "prompt": prompt}, sort_keys=True).encode("utf-8")).hexdigest()
    cache_dir = Path(args.outputs_dir) / "llm_triage_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.json"
    execution = evidence_audit.run_scoped_llm_json_call(
        stage="borderline_triage",
        sample=record.get("candidate_id") or record.get("candidate_name") or "unknown",
        claim_id=record.get("triggered_by_claim_id"),
        claim_type=record.get("triggered_by_claim_type") or "borderline_triage",
        model=model,
        prompt=prompt,
        response_schema=LLM_TRIAGE_RESPONSE_SCHEMA,
        validator=validate_llm_triage_result,
        cache_path=None if getattr(args, "no_llm_judge_cache", False) else cache_path,
        refresh_cache=getattr(args, "refresh_llm_judge_cache", False),
        timeout_seconds=float(getattr(args, "llm_timeout", evidence_audit.LLM_JUDGE_TIMEOUT_SECONDS)),
        num_predict=240,
        request_key=f"borderline-triage:{cache_key}",
        cache_metadata={"cache_key": cache_key, "model": model},
    )
    attempt_ids = list(execution.get("attempt_ids") or [])
    if execution.get("status") == "ok":
        return {
            **execution["result"],
            "excerpt": excerpt,
            "model": model,
            "cache_hit": bool(execution.get("cache_hit")),
            "run_reuse": bool(execution.get("run_reuse")),
            "live_call_attempted": bool(execution.get("live_call_attempted")),
            "live_call_id": attempt_ids[-1] if attempt_ids else None,
            "attempt_ids": attempt_ids,
            "attempt_statuses": list(execution.get("attempt_statuses") or []),
            "status": "ok",
        }
    return {
        "decision": "terminal_automated_adjudication_failure",
        "final_fate": "terminal_automated_adjudication_failure",
        "candidate_identity_applicability": "uncertain",
        "target_claim_applicability": "uncertain",
        "evidence_direction": "does_not_address",
        "passage_sufficiency": "insufficient",
        "experimental_system_relevance": "uncertain",
        "confidence_strength": "low",
        "another_automated_action_could_help": False,
        "recommended_automated_action": "none",
        "reason": (
            "Automated LLM adjudication failed after its retry policy: "
            + str(execution.get("error") or execution.get("status"))
        ),
        "skip_reason": (
            execution.get("error")
            if execution.get("status") == "skipped_runtime_budget"
            else "llm_triage_runtime_error_terminal_automated_adjudication_failure"
        ),
        "excerpt": excerpt,
        "model": model,
        "cache_hit": False,
        "run_reuse": False,
        "live_call_attempted": bool(execution.get("live_call_attempted")),
        "live_call_id": attempt_ids[-1] if attempt_ids else None,
        "attempt_ids": attempt_ids,
        "attempt_statuses": list(execution.get("attempt_statuses") or []),
        "status": execution.get("status"),
    }


def llm_triage_trace_item(record, result=None, skip_reason=None):
    screen = record.get("pre_pdf_screen") or {}
    deterministic_fate = deterministic_triage_terminal_fate(record)
    if deterministic_fate:
        result = None
        skip_reason = (
            "deterministic_terminal_fate_before_llm_eligibility:"
            f"{deterministic_fate}"
        )
    decision = result.get("decision") if result else None
    route_after_triage = (
        llm_triage_route_after_decision(decision)
        if result and decision else
        "deterministic_route_preserved"
    )
    terminal_result = (
        route_after_triage
        if route_after_triage in {
            "context_only", "rejected", "terminal_limitation",
            "technical_failure", "deterministic_route_preserved",
        } else None
    )
    return {
        "claim_id": record.get("triggered_by_claim_id"),
        "evidence_id": llm_triage_evidence_id(record),
        "title": record.get("title"),
        "source": record.get("database") or record.get("source"),
        "deterministic_prefilter_reason": (
            "passed claim-domain and positive-gain/manual-review gates for an allowed ambiguity class"
        ),
        "ambiguity_type": llm_triage_ambiguity_type(record),
        "excerpt_used": result.get("excerpt") if result else llm_triage_excerpt(record),
        "llm_triage_decision": decision,
        "llm_triage_reason": result.get("reason") if result else skip_reason,
        "structured_adjudication": {
            field: result.get(field)
            for field in (
                "candidate_identity_applicability",
                "target_claim_applicability",
                "evidence_direction",
                "passage_sufficiency",
                "experimental_system_relevance",
                "confidence_strength",
                "another_automated_action_could_help",
                "recommended_automated_action",
                "final_fate",
            )
        } if result and result.get("status") == "ok" else None,
        "skip_reason": result.get("skip_reason") if result else skip_reason,
        "llm_skip_reason": result.get("skip_reason") if result else skip_reason,
        "route_after_triage": route_after_triage,
        "terminal_result": terminal_result,
        "final_route": terminal_result or route_after_triage,
        "requires_deterministic_reaudit": decision == "accepted_resolving_evidence",
        "durable_consumer": (
            {
                "consumer_type": "post_fulltext_deterministic_reaudit",
                "consumer_id": record.get("triggered_by_claim_id"),
            }
            if decision == "accepted_resolving_evidence" else
            {
                "consumer_type": "terminal_evidence_record_fate",
                "consumer_id": llm_triage_evidence_id(record),
            }
            if decision else None
        ),
        "confidence_delta_allowed": False,
        "llm_status": result.get("status") if result else "skipped",
        "llm_model": result.get("model") if result else None,
        "cache_hit": bool(result and result.get("cache_hit")),
        "run_reuse": bool(result and result.get("run_reuse")),
        "live_call_attempted": bool(result and result.get("live_call_attempted")),
        "live_call_id": result.get("live_call_id") if result else None,
        "attempt_ids": list(result.get("attempt_ids") or []) if result else [],
        "attempt_statuses": list(result.get("attempt_statuses") or []) if result else [],
        "expected_confidence_gain": record.get("expected_confidence_gain", screen.get("expected_confidence_gain")),
        "llm_judgment": {
            "scientifically_appropriate": deterministic_fate is None,
            "executed": bool(result and (result.get("attempt_ids") or result.get("cache_hit"))),
        },
        "deterministic_terminal_fate": deterministic_fate,
    }


def run_llm_borderline_triage_phase(args, targeted_fetch_phase, iteration):
    candidates = []
    seen = set()
    for completed in targeted_fetch_phase.get("completed") or []:
        metadata = load_fetch_metadata(completed)
        for record in metadata.get("records") or []:
            if not llm_triage_record_eligible(record):
                continue
            key = (record.get("triggered_by_claim_id"), llm_triage_evidence_id(record))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(record)
    candidates.sort(key=lambda row: (str(row.get("triggered_by_claim_id") or ""), llm_triage_evidence_id(row)))

    enabled = bool(getattr(args, "llm_triage_enabled", False))
    disabled_reason = getattr(args, "llm_triage_disabled_reason", None)
    per_claim_limit = int(getattr(args, "max_llm_triage_calls_per_claim", 1) or 0)
    total_limit = int(getattr(args, "max_llm_triage_calls_total", 6) or 0)
    used_total = int(getattr(args, "_llm_triage_items_used", 0) or 0)
    used_by_claim = dict(getattr(args, "_llm_triage_items_by_claim", {}) or {})
    items = []
    planned = []
    for record in candidates:
        claim_id = record.get("triggered_by_claim_id")
        if used_total + len(planned) >= total_limit:
            continue
        if int(used_by_claim.get(claim_id, 0)) + sum(1 for item in planned if item.get("triggered_by_claim_id") == claim_id) >= per_claim_limit:
            continue
        planned.append(record)

    if not enabled:
        reason = disabled_reason or "llm_triage_not_enabled_borderline_routed_deterministically"
        items = [llm_triage_trace_item(record, skip_reason=reason) for record in candidates]
    else:
        for record in planned:
            result = call_llm_borderline_triage(args, record)
            items.append(llm_triage_trace_item(record, result=result))
            claim_id = record.get("triggered_by_claim_id")
            used_total += 1
            used_by_claim[claim_id] = int(used_by_claim.get(claim_id, 0)) + 1
        for record in candidates:
            evidence_id = llm_triage_evidence_id(record)
            if any(item.get("evidence_id") == evidence_id and item.get("claim_id") == record.get("triggered_by_claim_id") for item in items):
                continue
            items.append(llm_triage_trace_item(record, skip_reason="llm_triage_budget_exhausted"))
    args._llm_triage_items_used = used_total
    args._llm_triage_items_by_claim = used_by_claim

    successful = [item for item in items if item.get("llm_status") == "ok"]
    attempted = sum(1 for item in items if item.get("live_call_attempted"))
    skip_reason = (
        "no_borderline_directness_candidates"
        if not candidates else
        disabled_reason or "llm_triage_not_enabled_borderline_routed_deterministically"
        if not enabled else
        "llm_triage_budget_exhausted"
        if len(planned) < len(candidates) else
        None
    )
    return {
        "stage": "llm_borderline_triage",
        "iteration": int(iteration),
        "llm_triage_enabled": enabled,
        "llm_triage_candidates": len(candidates),
        "llm_triage_calls_planned": len(planned) if enabled else 0,
        "llm_triage_calls_attempted": attempted,
        "llm_triage_cache_hits": sum(1 for item in items if item.get("cache_hit")),
        "llm_triage_to_finalist": sum(1 for item in successful if item.get("terminal_result") == "finalist"),
        "llm_triage_to_automated_terminal": sum(
            1 for item in successful
            if item.get("terminal_result") in {
                "context_only", "rejected", "terminal_limitation",
                "technical_failure",
            }
        ),
        "llm_triage_to_rejected": sum(
            1 for item in successful
            if item.get("terminal_result") in {"context_only", "rejected"}
        ),
        "llm_triage_skip_reason": skip_reason,
        "items": items,
        "confidence_delta_allowed": False,
        "wording": (
            "LLM triage was not enabled; borderline records were routed deterministically."
            if candidates and not enabled else
            "No borderline directness candidates required LLM triage."
            if not candidates else
            "Borderline records were triaged for routing only; triage could not change confidence."
        ),
    }


def _targeted_fetch_worker(job: dict):
    if job.get("cache_root"):
        cache_root = Path(job["cache_root"])
        fetch_papers.ARCHIVE_DIR = cache_root / "literature" / "archive"
        fetch_papers.BATCH_RUNS_DIR = cache_root / "literature" / "batch_runs"
        fetch_papers.LITERATURE_CACHE_DIR = cache_root / "literature" / "queries"
        fetch_papers.PAPERS_CACHE_DIR = cache_root / "fulltext"
    return fetch_papers.fetch_for_score(
        score_file=Path(job["score_file"]),
        max_results_per_query=job["max_results"],
        reset=False,
        top_missing=job["top_missing"],
        auto_dir=Path(job["auto_dir"]),
        query_plan=Path(job["query_plan"]),
        targeted_only=True,
        max_queries_per_claim=job["max_queries_per_claim"],
        refresh_literature_cache=job["refresh_literature_cache"],
        no_literature_cache=job["no_literature_cache"],
        identity_bootstrap_enabled=True,
        run_id=job.get("run_id"),
    )


def load_fetch_metadata(summary: dict):
    metadata_path = Path(summary.get("archive_dir", "")) / "metadata.json"
    if not metadata_path.exists() and summary.get("auto_evidence_dir"):
        metadata_path = Path(summary["auto_evidence_dir"]) / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _normalized_source_title(value):
    return " ".join(str(value or "").lower().split())


def _archive_stripped_filename(value):
    name = Path(str(value or "")).name.lower()
    return name[4:] if len(name) > 4 and name[:3].isdigit() and name[3] == "_" else name


def fetched_record_dedupe_key(record: dict):
    for field in ("pmid", "doi", "pmcid", "source_url", "source", "parent_document_id", "paper_registry_id"):
        value = record.get(field)
        if value:
            return field, str(value).strip().lower()
    for field in ("title", "source_title", "paper_title"):
        title = _normalized_source_title(record.get(field))
        if title:
            return "normalized_title", title
    for field in ("local_fulltext_path", "local_pdf_path", "filename"):
        filename = _archive_stripped_filename(record.get(field))
        if filename:
            return "archive_prefix_stripped_filename", filename
    return "object", hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def deduplicate_fetched_records(records):
    unique = []
    seen = set()
    duplicates = []
    for record in records or []:
        key = fetched_record_dedupe_key(record)
        if key in seen:
            duplicates.append(record)
            continue
        seen.add(key)
        unique.append(record)
    return unique, duplicates


def fetched_record_has_caution_terms(record: dict):
    text = " ".join(
        str(record.get(field) or "")
        for field in (
            "title",
            "abstract",
            "snippet",
            "summary",
            "evidence_need",
            "pdf_reason",
            "claim_role_reasons",
            "relevance_reasons",
        )
    ).lower()
    return any(term in text for term in FETCH_CAUTION_TERMS)


def classify_fetched_record_impact(record: dict, unresolved_requests=None):
    unresolved_requests = unresolved_requests or []
    unresolved_claim_ids = {
        request.get("claim_id")
        for request in unresolved_requests
        if request.get("claim_id")
    }
    unresolved_request_ids = {
        request.get("evidence_request_id")
        for request in unresolved_requests
        if request.get("evidence_request_id")
    }
    claim_id = record.get("triggered_by_claim_id")
    request_id = record.get("evidence_request_id")
    attaches_to_claim = bool(claim_id) and (
        not unresolved_claim_ids
        or claim_id in unresolved_claim_ids
        or (request_id and request_id in unresolved_request_ids)
    )
    resolves_missing = attaches_to_claim and (
        bool(record.get("full_text_downloaded"))
        or str(record.get("abstract_sufficiency") or "").startswith("sufficient")
        or str(record.get("abstract_sufficiency") or "") == "full_text_downloaded"
    )
    changes_support = resolves_missing
    changes_ranking = resolves_missing and record.get("triggered_by_claim_type") in {
        "host_evidence",
        "therapeutic_interpretation",
        "ranking_claim",
        "lifestyle_safety",
        "amr_virulence",
    }
    caution_candidate = fetched_record_has_caution_terms(record)
    return {
        "attaches_to_claim": attaches_to_claim,
        "claim_id": claim_id,
        "evidence_request_id": request_id,
        "resolves_missing_evidence": resolves_missing,
        "changes_support_verdict": changes_support,
        "changes_ranking_reliability": changes_ranking,
        "contradiction_or_caution_candidate": caution_candidate,
    }


def summarize_fetch_impact(summary: dict, unresolved_requests=None):
    metadata = load_fetch_metadata(summary)
    records = metadata.get("records", []) or []
    unique_records, duplicate_records = deduplicate_fetched_records(records)
    if summary.get("accepted_count", 0) and not records:
        return {
            "accepted_record_count": int(summary.get("accepted_count", 0)),
            "claim_attached_record_count": 0,
            "recheck_required": True,
            "reason": "accepted_records_present_but_fetch_metadata_unavailable",
            "records": [],
    }
    impacts = []
    for record in unique_records:
        impact = classify_fetched_record_impact(record, unresolved_requests=unresolved_requests)
        impacts.append({
            "title": record.get("title"),
            "pmid": record.get("pmid"),
            "doi": record.get("doi"),
            "source": record.get("database"),
            "query_hash": query_hash(record.get("query")),
            **impact,
        })
    recheck_required = any(
        item.get("resolves_missing_evidence")
        or item.get("changes_support_verdict")
        or item.get("changes_ranking_reliability")
        or item.get("contradiction_or_caution_candidate")
        for item in impacts
    )
    return {
        "accepted_record_count": len(unique_records),
        "unique_source_count": len(unique_records),
        "evidence_chunk_count": len(records),
        "duplicate_record_count": len(duplicate_records),
        "claim_attached_record_count": sum(1 for item in impacts if item.get("attaches_to_claim")),
        "claim_resolving_record_count": sum(1 for item in impacts if item.get("resolves_missing_evidence")),
        "contradiction_or_caution_candidate_count": sum(1 for item in impacts if item.get("contradiction_or_caution_candidate")),
        "recheck_required": recheck_required,
        "records": impacts,
    }


def append_fetch_attempts(outputs_dir: Path, sample: str, summary: dict, retry_after_days: int, unresolved_requests=None, run_id=None):
    manifest = load_fetch_attempt_manifest(outputs_dir)
    metadata = load_fetch_metadata(summary)
    records = metadata.get("records", []) or []
    unique_records, _duplicate_records = deduplicate_fetched_records(records)
    logs = metadata.get("fetch_log", []) or []
    trace_records = list(records) + list(metadata.get("rejected_records_preview") or [])
    query_reason_by_text = {}
    query_metadata_by_text = {}
    for pair in metadata.get("query_pairs") or []:
        for field in ("europe_pmc_query", "pubmed_query"):
            query_text = pair.get(field)
            if query_text:
                normalized = normalize_query_text(query_text)
                metadata_key = (pair.get("triggered_by_claim_id") or pair.get("claim_id"), normalized)
                query_reason_by_text[metadata_key] = (
                    pair.get("refinement_reason")
                    or pair.get("query_plan_reason")
                    or "exact_candidate_domain_query"
                )
                query_metadata_by_text[metadata_key] = {
                    "logical_query_id": pair.get("logical_query_id") or query_utils.logical_query_id(pair),
                    "leaf_claim_id": pair.get("leaf_claim_id") or pair.get("triggered_by_claim_id"),
                    "logical_query_text": pair.get("logical_query_text") or pair.get("europe_pmc_query") or query_text,
                    "claim_type": pair.get("claim_type") or pair.get("triggered_by_claim_type"),
                    "evidence_domain": pair.get("evidence_domain"),
                    "required_section_domain": pair.get("required_section_domain"),
                    "candidate_id": pair.get("candidate_id") or sample,
                    "primary_leaf_claim_id": pair.get("primary_leaf_claim_id") or pair.get("leaf_claim_id"),
                    "target_leaf_claim_ids": pair.get("target_leaf_claim_ids") or [pair.get("leaf_claim_id")],
                    "required_domain": pair.get("required_domain") or pair.get("evidence_domain"),
                    "strategy_class": pair.get("strategy_class") or "deterministic_base_search",
                    "normalized_query_hash": pair.get("normalized_query_hash") or query_hash(query_text),
                    "query_diff_reason": pair.get("query_diff_reason"),
                    "refinement_trigger": pair.get("refinement_trigger"),
                    "terms_added": pair.get("terms_added") or [],
                    "terms_removed": pair.get("terms_removed") or [],
                    "leaf_registry_key": pair.get("leaf_registry_key"),
                    "required_evidence_source_types": list(pair.get("required_evidence_source_types") or []),
                    "source_types_attempted": list(pair.get("source_types_attempted") or []),
                    "resolving_source_obtained": bool(pair.get("resolving_source_obtained")),
                    "target_reachable_under_current_plan": pair.get("target_reachable_under_current_plan", True),
                    "confidence_ceiling_under_current_evidence": pair.get("confidence_ceiling_under_current_evidence"),
                    "next_required_source_type": pair.get("next_required_source_type"),
                    "required_route": pair.get("required_route") or pair.get("required_evidence_route"),
                    "action_type": pair.get("action_type"),
                    "action_id": pair.get("action_id"),
                    "action_executor": pair.get("action_executor"),
                    "action_result_trace": list(pair.get("action_result_trace") or []),
                    "proposal_source": pair.get("proposal_source"),
                    "live_call_id": pair.get("live_call_id"),
                    "proposal_query_text": pair.get("proposal_query_text"),
                    "failure_analysis": pair.get("failure_analysis"),
                    "strategy_change": pair.get("strategy_change") or pair.get("refinement_reason"),
                    "accepted_query_or_action_id": pair.get("accepted_query_or_action_id"),
                    "query_construction_metadata": dict(
                        pair.get("query_construction_metadata") or {}
                    ),
                }
    accepted_by_query = {}
    useful_by_query = {}
    for record in unique_records:
        key = (
            record.get("triggered_by_claim_id"),
            record.get("evidence_request_id"),
            query_hash(record.get("query")),
            record.get("database"),
        )
        accepted_by_query[key] = accepted_by_query.get(key, 0) + 1
        impact = classify_fetched_record_impact(record, unresolved_requests=unresolved_requests)
        if (
            impact.get("resolves_missing_evidence")
            or impact.get("changes_support_verdict")
            or impact.get("changes_ranking_reliability")
        ):
            useful_by_query[key] = useful_by_query.get(key, 0) + 1

    attempts = list(manifest.get("attempts", []) or [])
    for log in logs:
        claim_id = log.get("triggered_by_claim_id")
        request_id = log.get("evidence_request_id")
        query = log.get("query")
        source = log.get("database")
        qhash = query_hash(query)
        key = (claim_id, request_id, qhash, source)
        accepted = accepted_by_query.get(key, 0)
        useful = useful_by_query.get(key, 0)
        result_count = int(log.get("result_count") or 0)
        adjudication_needed = any(
            classify_fetched_record_impact(record, unresolved_requests=unresolved_requests).get("contradiction_or_caution_candidate")
            for record in unique_records
            if (
                record.get("triggered_by_claim_id"),
                record.get("evidence_request_id"),
                query_hash(record.get("query")),
                record.get("database"),
            ) == key
        )
        duplicate_only = bool(log.get("duplicate_only_count") or log.get("duplicates_only"))
        matching_trace_records = {
            fetch_record_key(record): record
            for record in trace_records
            if (
                record.get("triggered_by_claim_id"),
                record.get("evidence_request_id"),
                query_hash(record.get("query")),
                record.get("database"),
            ) == key
        }.values()
        after_identity = 0
        after_domain = 0
        after_directness = 0
        rejection_counts = {}
        for record in matching_trace_records:
            screen = record.get("pre_pdf_screen") or {}
            identity_pass = bool(screen.get("metadata_identity_pass"))
            domain_pass = identity_pass and bool(screen.get("domain_pass"))
            directness_pass = domain_pass and bool(screen.get("directness_pass"))
            after_identity += int(identity_pass)
            after_domain += int(domain_pass)
            after_directness += int(directness_pass)
            if screen.get("skip_reason"):
                reason = canonical_refinement_reason(screen.get("skip_reason"))
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        normalized_query = normalize_query_text(query)
        query_metadata = query_metadata_by_text.get((claim_id, normalized_query), {})
        source_error = str(log.get("error") or "").strip() or None
        source_failed = bool(
            source_error or str(log.get("status") or "").lower() in {"search_failed", "failed"}
        )
        if source_failed:
            # A transport/API error is not a zero-result literature search.
            # Keep it as an executable backend attempt so the controller can
            # retry/replace the source and the score verdict cannot count it
            # as comprehensive coverage.
            status = "source_failure"
        elif not log.get("executed", True):
            status = log.get("status") or "skipped"
        elif adjudication_needed:
            status = "automated_adjudication_required"
        elif useful and accepted > useful:
            status = "partially_resolved"
        elif useful:
            status = "resolved"
        elif accepted:
            status = "no_useful_records"
        elif duplicate_only:
            status = "duplicate_only"
        elif result_count:
            status = "no_useful_records"
        else:
            route_type = (
                log.get("required_route")
                or query_metadata.get("required_route")
                or "external_literature_route"
            )
            if log.get("more_fetching_can_help") is True or log.get("next_action"):
                status = "pending_next_iteration"
            elif route_type == "external_database_route":
                status = "blocked_missing_database_executor"
            elif route_type == "external_experimental_route":
                status = "experimental_evidence_required"
            else:
                status = "literature_route_exhausted"
        iteration_number = int(log.get("query_iteration") or 1)
        canonical_metadata = compare_scores.canonical_attempt_metadata(
            {
                **query_metadata,
                **log,
                "claim_id": claim_id,
                "leaf_claim_id": log.get("leaf_claim_id") or query_metadata.get("leaf_claim_id"),
                "query": query,
                "normalized_query": normalized_query,
                "executed": log.get("executed", True),
            },
            claim_id=claim_id,
        )
        canonical_record = build_canonical_query_record(
            {
                **query_metadata,
                **log,
                "claim_id": claim_id,
                "leaf_claim_id": log.get("leaf_claim_id") or query_metadata.get("leaf_claim_id"),
                "query": query,
                "normalized_query": normalized_query,
                "evidence_request_id": request_id,
            },
            {
                "claim_id": claim_id,
                "leaf_claim_id": log.get("leaf_claim_id") or query_metadata.get("leaf_claim_id") or claim_id,
                "candidate_id": query_metadata.get("candidate_id") or sample,
                "claim_type": query_metadata.get("claim_type"),
                "evidence_request_id": request_id,
                "required_evidence_route": query_metadata.get("required_route") or "literature",
            },
            iteration=iteration_number,
            position=int(log.get("slot_position") or 1),
            state="executed" if log.get("executed", True) else "skipped",
            run_id=run_id,
            scope="current_run",
        )
        query_reason = query_reason_by_text.get((claim_id, normalized_query), "exact_candidate_domain_query")
        fallback_logical_id = "logical-" + hashlib.sha256(
            f"{claim_id}|{request_id}|{iteration_number}|{qhash}".encode("utf-8")
        ).hexdigest()[:20]
        backend_request_ids = list(canonical_record.get("backend_request_ids") or [])
        fallback_backend_request_id = hashlib.sha256(
            f"{claim_id}|{request_id}|{source}|{log.get('logical_query_id')}|{log.get('query_iteration') or 1}|{qhash}".encode("utf-8")
        ).hexdigest()[:20]
        backend_request_id = (
            log.get("backend_request_id")
            or next(iter(backend_request_ids), None)
            or fallback_backend_request_id if log.get("executed", True) else None
        )
        if backend_request_id and backend_request_id not in backend_request_ids:
            backend_request_ids.append(backend_request_id)
        action_result_trace = query_utils.finalize_backend_action_trace(
            canonical_record.get("action_result_trace") or [],
            declared_action_type=canonical_record.get("action_type"),
            slot_id=canonical_record.get("slot_id"),
            query_text=query,
            backend=source,
            backend_request_id=backend_request_id,
            executed=bool(log.get("executed", True)),
            records_found=result_count,
            result_record_ids=[
                str(record.get("canonical_record_id") or record.get("evidence_id"))
                for record in matching_trace_records
                if record.get("canonical_record_id") or record.get("evidence_id")
            ],
            technical_failure=source_failed,
            error=source_error,
        )
        canonical_record["action_type"] = action_result_trace[0]["action_type"]
        canonical_record["action_id"] = action_result_trace[0]["action_id"]
        canonical_record["action_executor"] = action_result_trace[0]["executor"]
        canonical_record["source_types_attempted"] = sorted({
            compare_scores.source_type_for_action(
                action_result_trace[0]["action_type"],
                canonical_record.get("leaf_registry_key"),
            )
        })
        canonical_record["action_result_trace"] = action_result_trace
        attempts.append({
            "sample": sample,
            "claim_id": claim_id,
            "leaf_claim_id": log.get("leaf_claim_id") or query_metadata.get("leaf_claim_id") or claim_id,
            "evidence_request_id": request_id,
            "normalized_query": normalize_query_text(query),
            "query_hash": qhash,
            "slot_id": log.get("slot_id"),
            "logical_query_id": (
                log.get("logical_query_id")
                or query_metadata.get("logical_query_id")
                or fallback_logical_id
            ),
            "logical_query_text": query_metadata.get("logical_query_text") or query,
            "backend_call_id": (log.get("backend_call_id") or backend_request_id)
            if log.get("executed", True) else None,
            "planned": bool(log.get("planned", True)),
            "executed": bool(log.get("executed", True)),
            "source": source,
            "timestamp": utc_now(),
            "records_found": result_count,
            "records_accepted": accepted,
            "records_useful_for_claim": useful,
            "query_iteration": int(log.get("query_iteration") or 1),
            "query_reason": query_reason,
            **query_metadata,
            **canonical_metadata,
            "records_after_identity_filter": after_identity,
            "records_after_domain_filter": after_domain,
            "records_after_directness_filter": after_directness,
            "rejection_reason_counts": rejection_counts,
            "status": status,
            "terminal_reason": status if status in {
                "pending_next_iteration", "blocked_missing_database_executor",
                "experimental_evidence_required", "literature_route_exhausted",
                "source_failure",
            } else None,
            "source_failure": source_failed,
            "source_error": source_error,
            "failure_analysis": source_error or canonical_metadata.get("failure_analysis"),
            "skip_reason": log.get("skip_reason"),
            "new_unique_records": int(log.get("new_unique_records") or 0),
            "new_identity_survivors": int(log.get("new_identity_survivors") or 0),
            "new_directness_survivors": int(log.get("new_directness_survivors") or 0),
            "duplicate_record_count": int(log.get("duplicate_record_count") or 0),
            "cached_source_ids": list(log.get("cached_source_ids") or []),
            "novelty_stop": bool(log.get("novelty_stop")),
            "retry_after_days": retry_after_days,
            "canonical_query_record": canonical_record,
            "run_id": run_id or canonical_record.get("run_id"),
            "scope": "current_run",
            "slot_id": canonical_record.get("slot_id"),
            "logical_query_id": canonical_record.get("logical_query_id"),
            "candidate_id": canonical_record.get("candidate_id"),
            "primary_leaf_claim_id": canonical_record.get("primary_leaf_claim_id"),
            "leaf_registry_key": canonical_record.get("leaf_registry_key"),
            "source_types_attempted": canonical_record.get("source_types_attempted") or [],
            "action_type": canonical_record.get("action_type"),
            "proposal_source": canonical_record.get("proposal_source"),
            "normalized_query": canonical_record.get("normalized_query"),
            "normalized_query_hash": canonical_record.get("normalized_query_hash"),
            "state": canonical_record.get("state"),
            "backend_request_ids": backend_request_ids,
            "action_result_trace": action_result_trace,
            "origin": "current_fetch",
            "backend_request_id": backend_request_id,
            "canonical_record_id": None,
        })
        attempts[-1]["canonical_record_id"] = "attempt-" + hashlib.sha256(
            f"{sample}|{attempts[-1].get('logical_query_id')}|{source}|{qhash}".encode("utf-8")
        ).hexdigest()[:20]
    manifest["attempts"] = attempts
    return write_fetch_attempt_manifest(outputs_dir, manifest)


def append_database_attempt(outputs_dir: Path, sample: str, request: dict, query: dict, result: dict, run_id=None):
    """Append a canonical NCBI action to the common execution ledger.

    The common manifest is intentionally shared with literature actions so
    reconciliation can prove every planned score leaf reached its actual
    executor. Database output remains distinct from literature. A positive,
    exact-reference metric comparison may resolve its matching material score
    claim; annotation silence must never support an absence claim.
    """
    manifest = load_fetch_attempt_manifest(outputs_dir)
    query_text = str(
        query.get("logical_query_text") or query.get("query") or query.get("europe_pmc_query") or ""
    ).strip()
    backend_requests = list(result.get("backend_requests") or [])
    action_trace = list(result.get("action_result_trace") or [])
    canonical = build_canonical_query_record(
        {
            **query,
            "query": query_text,
            "europe_pmc_query": query_text,
            "pubmed_query": query_text,
            "backend_requests": backend_requests,
            "action_result_trace": action_trace,
            "action_type": "authoritative_database_lookup",
        },
        request,
        iteration=int(query.get("query_iteration") or 1),
        position=int(query.get("slot_position") or 1),
        state="executed",
        backend_requests=backend_requests,
        action_result_trace=action_trace,
        run_id=run_id,
        scope="current_run",
    )
    terminal_reason = (
        result.get("terminal_reason")
        or "terminal_evidence_insufficient"
    )
    terminal_detail = (result.get("artifact") or {}).get("terminal_detail")
    controller_stop_reason = terminal_reason
    failed_backend_requests = [
        item for item in backend_requests
        if item.get("result_status") in {
            "timeout", "http_failure", "backend_failure",
            "malformed_payload", "rate_limited",
        }
    ]
    attempt = {
        "sample": sample,
        "claim_id": request.get("claim_id"),
        "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
        "evidence_request_id": request.get("evidence_request_id"),
        "normalized_query": canonical.get("normalized_query"),
        "query_hash": query_hash(query_text),
        "slot_id": canonical.get("slot_id"),
        "logical_query_id": canonical.get("logical_query_id"),
        "logical_query_text": canonical.get("logical_query_text") or query_text,
        "planned": True,
        "executed": True,
        "source": "NCBI GenBank/nuccore",
        "database": "NCBI GenBank/nuccore",
        "timestamp": utc_now(),
        "records_found": int(result.get("records_found") or 0),
        "records_accepted": 0,
        "records_useful_for_claim": 0,
        "records_after_identity_filter": int(result.get("records_after_identity_filter") or 0),
        "records_after_domain_filter": int(result.get("records_after_domain_filter") or 0),
        "records_after_directness_filter": int(result.get("records_after_directness_filter") or 0),
        "query_iteration": int(query.get("query_iteration") or 1),
        "status": terminal_reason,
        "terminal_reason": terminal_reason,
        "terminal_detail": terminal_detail,
        # Capability and backend stops retain their typed reason. They are
        # never rewritten as a successful zero-result scientific search.
        "stop_reason": controller_stop_reason,
        "source_failure": bool(failed_backend_requests),
        "source_error": (
            "; ".join(
                f"{item.get('operation') or item.get('backend')}: "
                f"{item.get('result_status')}"
                for item in failed_backend_requests
            )
            if failed_backend_requests else None
        ),
        "persistent_source_failure": bool(failed_backend_requests),
        "backend_outcome": (
            "failure"
            if failed_backend_requests else
            "successful_zero_result"
            if any(item.get("result_status") == "successful_zero_result" for item in backend_requests)
            else "success"
        ),
        "required_route": "external_database_route",
        "route": "external_database_route",
        "action_type": "authoritative_database_lookup",
        "proposal_source": query.get("proposal_source") or "deterministic",
        "backend_requests": backend_requests,
        "backend_request_ids": [
            item.get("backend_request_id") or item.get("backend_call_id")
            for item in backend_requests
            if item.get("backend_request_id") or item.get("backend_call_id")
        ],
        "action_result_trace": action_trace,
        "artifact_path": result.get("artifact_path"),
        "canonical_query_record": canonical,
        "run_id": run_id or canonical.get("run_id"),
        "scope": "current_run",
        "candidate_id": canonical.get("candidate_id"),
        "primary_leaf_claim_id": canonical.get("primary_leaf_claim_id"),
        "leaf_registry_key": canonical.get("leaf_registry_key"),
        "source_types_attempted": ["authoritative_genome_annotation_database"],
        "normalized_query_hash": canonical.get("normalized_query_hash"),
        "state": "executed",
        "origin": "current_database_lookup",
    }
    # The manifest projection is consumed directly by the score ledger.  Keep
    # the immutable canonical fields at this level as well as in the nested
    # record so reconciliation cannot drop route/leaf ownership metadata.
    for field in (
        "claim_type", "evidence_domain", "required_section_domain",
        "required_domain", "strategy_class", "action_id", "action_executor",
        "live_call_id", "failure_analysis", "strategy_change",
        "accepted_query_or_action_id", "target_leaf_claim_ids",
    ):
        attempt[field] = canonical.get(field)
    attempt["backend_request_id"] = next(iter(attempt["backend_request_ids"]), None)
    attempt["backend_call_id"] = attempt["backend_request_id"]
    attempt["canonical_record_id"] = "attempt-" + hashlib.sha256(
        f"{sample}|{attempt.get('logical_query_id')}|NCBI|{attempt.get('query_hash')}".encode("utf-8")
    ).hexdigest()[:20]
    manifest.setdefault("attempts", []).append(attempt)
    return write_fetch_attempt_manifest(outputs_dir, manifest), attempt


def deduplicate_query_slot_records(records):
    """Keep one canonical slot record without resurrecting terminal slots."""
    state_rank = {
        "planned": 0,
        "generated": 1,
        "skipped": 2,
        "failed": 2,
        "executed": 3,
    }
    by_slot = {}
    order = []
    for record in records or []:
        slot_id = record.get("slot_id")
        if not slot_id:
            continue
        if slot_id not in by_slot:
            by_slot[slot_id] = dict(record)
            order.append(slot_id)
            continue
        existing = by_slot[slot_id]
        if state_rank.get(record.get("state"), 0) > state_rank.get(existing.get("state"), 0):
            by_slot[slot_id] = dict(record)
            continue
        for field, value in record.items():
            if existing.get(field) in (None, "", [], {}) and value not in (None, "", [], {}):
                existing[field] = value
    return [by_slot[slot_id] for slot_id in order]


def rewrite_targeted_plans_after_dedup(samples, unique_query_pairs, duplicate_rejections, planned_slot_records):
    """Make the serialized fetch plan exactly match canonical query ownership."""
    kept_by_slot = {
        row.get("slot_id"): row for row in unique_query_pairs if row.get("slot_id")
    }
    rejection_by_slot = {
        row.get("slot_id"): row for row in duplicate_rejections if row.get("slot_id")
    }
    targets_by_primary = {}
    for rejection in duplicate_rejections or []:
        primary_slot = rejection.get("primary_slot_id")
        target_leaf = rejection.get("leaf_claim_id")
        if primary_slot and target_leaf:
            targets_by_primary.setdefault(primary_slot, set()).add(target_leaf)
    for slot_id, target_leaves in targets_by_primary.items():
        if slot_id in kept_by_slot:
            primary_leaf = kept_by_slot[slot_id].get("primary_leaf_claim_id") or kept_by_slot[slot_id].get("leaf_claim_id")
            kept_by_slot[slot_id]["target_leaf_claim_ids"] = sorted(set(
                kept_by_slot[slot_id].get("target_leaf_claim_ids") or []
            ) | target_leaves | ({primary_leaf} if primary_leaf else set()))

    for sample_plan in samples:
        plan_name = sample_plan.get("targeted_query_plan")
        if not plan_name:
            continue
        path = Path(plan_name)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rewritten_requests = []
        for request in payload.get("requests", []) or []:
            kept_queries = []
            reused_query_slots = []
            for raw_query in request.get("suggested_queries", []) or []:
                query = dict(raw_query) if isinstance(raw_query, dict) else {
                    "europe_pmc_query": str(raw_query or ""),
                    "pubmed_query": str(raw_query or ""),
                }
                slot_id = query.get("slot_id")
                if slot_id in kept_by_slot:
                    canonical = kept_by_slot[slot_id]
                    query.update({
                        "logical_query_id": canonical.get("logical_query_id"),
                        "logical_query_text": canonical.get("logical_query_text") or canonical.get("europe_pmc_query"),
                        "candidate_id": canonical.get("candidate_id"),
                        "primary_leaf_claim_id": canonical.get("primary_leaf_claim_id") or canonical.get("leaf_claim_id"),
                        "required_domain": canonical.get("required_domain"),
                        "strategy_class": canonical.get("strategy_class"),
                        "normalized_query_hash": canonical.get("normalized_query_hash"),
                        "target_leaf_claim_ids": canonical.get("target_leaf_claim_ids") or [canonical.get("leaf_claim_id")],
                    })
                    kept_queries.append(query)
                    continue
                rejection = rejection_by_slot.get(slot_id)
                if rejection:
                    reused_query_slots.append({
                        "slot_id": slot_id,
                        "primary_slot_id": rejection.get("primary_slot_id"),
                        "logical_query_id": rejection.get("logical_query_id"),
                        "reason": rejection.get("reason") or "candidate_wide_duplicate_query",
                    })
                    skipped_slot = {
                        "slot_id": slot_id,
                        "claim_id": rejection.get("claim_id") or request.get("claim_id"),
                        "leaf_claim_id": rejection.get("leaf_claim_id") or request.get("leaf_claim_id"),
                        "primary_leaf_claim_id": rejection.get("primary_leaf_claim_id") or rejection.get("leaf_claim_id"),
                        "candidate_id": rejection.get("candidate_id") or request.get("candidate_id"),
                        "required_domain": rejection.get("required_domain") or request.get("evidence_domain"),
                        "strategy_class": rejection.get("strategy_class") or "deterministic_base_search",
                        "normalized_query_hash": rejection.get("normalized_query_hash") or query_hash(query.get("europe_pmc_query")),
                        "evidence_request_id": rejection.get("evidence_request_id") or request.get("evidence_request_id"),
                        "iteration": int(rejection.get("iteration") or payload.get("iteration") or 1),
                        "position": int(query.get("slot_position") or 0),
                        "state": "skipped",
                        "logical_query_id": rejection.get("logical_query_id"),
                        "query_text": query.get("europe_pmc_query") or query.get("query"),
                        "source": "candidate_wide_query_deduplication",
                        "stop_reason": rejection.get("reason") or "candidate_wide_duplicate_query",
                        "reason": rejection.get("reason") or "candidate_wide_duplicate_query",
                        "propagation_reason": "candidate_wide_duplicate_query",
                        "primary_slot_id": rejection.get("primary_slot_id"),
                    }
                    query_utils.terminalize_query_slot(
                        skipped_slot,
                        reason=skipped_slot["reason"],
                    )
                    planned_slot_records.append(skipped_slot)
            if kept_queries:
                rewritten_requests.append({**request, "suggested_queries": kept_queries})
            elif reused_query_slots:
                # Preserve the claim-level request and its independent
                # judgment target while executing no duplicate backend call.
                # The primary query carries this leaf in
                # target_leaf_claim_ids, so accepted records can be judged
                # separately for both claims.
                rewritten_requests.append({
                    **request,
                    "suggested_queries": [],
                    "retrieval_reused": True,
                    "retrieval_reuse_slots": reused_query_slots,
                    "retrieval_reuse_reason": "compatible_candidate_domain_purpose_strategy_query",
                })
        payload["requests"] = rewritten_requests
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        sample_plan["requests"] = rewritten_requests
        sample_plan["high_priority_fetchable_request_count"] = len(rewritten_requests)
        sample_plan["external_fetch_required"] = any(
            request.get("suggested_queries") for request in rewritten_requests
        )
    return planned_slot_records


def write_evidence_need_plan_artifact(outputs_dir, plan):
    outputs_dir = Path(outputs_dir)
    plan_text = json.dumps(plan, indent=2, ensure_ascii=False)
    (outputs_dir / "evidence_need_plan.json").write_text(plan_text, encoding="utf-8")
    artifacts_dir = outputs_dir / "audit_integrity_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "evidence_need_plan.json").write_text(plan_text, encoding="utf-8")
    return plan


def build_paused_evidence_need_plan(args, iteration, reason):
    """Emit a typed zero-work plan when evidence processing blocks replanning."""
    zero_query_counts = {
        "planned_query_slots": 0,
        "generated_query_pairs": 0,
        "logical_queries_generated": 0,
        "planned_query_pairs": 0,
        "backend_requests_planned": 0,
        "planned_queries": 0,
        "planned_backend_requests": 0,
        "ungenerated_query_slots": 0,
        "ungenerated_slot_records": [],
        "unique_query_variants": 0,
        "duplicate_query_variants": 0,
        "logical_query_ids": [],
        "query_slot_records": [],
    }
    zero_replanner_contract = {
        "planned_count": 0,
        "executed_count": 0,
        "deferred_count": 0,
        "live_llm_executed_count": 0,
        "materialized_variant_count": 0,
        "canonical_slot_ids": [],
        "planned_before_deterministic_extensions": True,
        "no_materially_new_terminal_allowed_when_unexecuted": True,
    }
    plan = {
        "plan_version": EVIDENCE_NEED_PLAN_VERSION,
        "iteration": int(iteration or 1),
        "generated_at_utc": utc_now(),
        "reports_dir": str(Path(args.reports_dir)),
        "outputs_dir": str(Path(args.outputs_dir)),
        "planning_state": "paused_for_existing_evidence_processing",
        "planning_pause_reason": reason,
        "samples": [],
        "targeted_score_files": [],
        "targeted_fetch_required_count": 0,
        "database_targeted_score_files": [],
        "database_execution_required_count": 0,
        "skipped_recent_fetch_attempts": [],
        "query_cap_events": [],
        "query_deduplication": zero_query_counts,
        "planner_state_cache": {},
        "llm_query_replanner": {
            "enabled": bool(getattr(args, "llm_query_replanner_enabled", False)),
            "max_calls_per_claim": int(getattr(args, "max_llm_query_replans_per_claim", 1) or 0),
            "max_calls_total": int(getattr(args, "max_llm_query_replans_total", 12) or 0),
            "items": [],
            "deterministic_query_refinement": {
                "requested_count": 0,
                "executed_count": 0,
            },
            "live_llm_query_replanner": {
                "requested_count": 0,
                "executed_count": 0,
            },
            "execution_contract": zero_replanner_contract,
            "confidence_effect_allowed": False,
        },
        "planner_timing": {
            "total_seconds": 0.0,
            "request_loading_seconds": 0.0,
            "refinement_seconds": 0.0,
            "attempt_manifest_filter_seconds": 0.0,
            "query_generation_seconds": 0.0,
            "query_slot_materialization_seconds": 0.0,
            "state_reconciliation_seconds": 0.0,
            "full_audit_calls": 0,
            "network_calls": 0,
            "side_effects": [],
            "memoized_unchanged_claim_states": 0,
            "per_sample": [],
        },
    }
    return write_evidence_need_plan_artifact(args.outputs_dir, plan)


def build_evidence_need_plan(args, score_files, iteration=1, prior_iteration_outcomes=None):
    planner_started = time.perf_counter()
    planner_timing = {
        "total_seconds": 0.0,
        "request_loading_seconds": 0.0,
        "refinement_seconds": 0.0,
        "attempt_manifest_filter_seconds": 0.0,
        "query_generation_seconds": 0.0,
        "query_slot_materialization_seconds": 0.0,
        "state_reconciliation_seconds": 0.0,
        "full_audit_calls": 0,
        "network_calls": 0,
        "side_effects": [],
        "memoized_unchanged_claim_states": 0,
        "per_sample": [],
    }
    policy = execution_policy_for(args)
    outputs_dir = Path(args.outputs_dir)
    samples = []
    targeted_score_files = []
    database_targeted_score_files = []
    all_planned_query_pairs = []
    planned_query_slot_records = []
    skipped_recent_fetch_attempts = []
    max_total_backend_queries = getattr(args, "max_targeted_backend_queries_total", None)
    max_total_query_pairs = None
    if max_total_backend_queries is not None:
        max_total_query_pairs = max(0, int(max_total_backend_queries) // 2)
    query_pair_budget_remaining = max_total_query_pairs
    query_cap_events = []
    persisted_route_cancellations = []
    previous_plan_snapshot = load_json_file(outputs_dir / "evidence_need_plan.json") if int(iteration or 1) > 1 else {}
    previous_planner_state_cache = (previous_plan_snapshot.get("planner_state_cache") or {}) if isinstance(previous_plan_snapshot, dict) else {}
    planner_state_cache = {}

    for score_file in score_files:
        sample_started = time.perf_counter()
        sample_timing = {
            "sample": sample_from_score(score_file),
            "request_loading_seconds": 0.0,
            "refinement_seconds": 0.0,
            "attempt_manifest_filter_seconds": 0.0,
            "query_generation_seconds": 0.0,
            "query_slot_materialization_seconds": 0.0,
            "state_reconciliation_seconds": 0.0,
        }
        sample = sample_from_score(score_file)
        phase_started = time.perf_counter()
        request_path, request_payload = load_missing_evidence_requests(outputs_dir, sample)
        raw_requests = list(request_payload.get("requests", []) or [])
        try:
            score_payload_for_contract = json.loads(Path(score_file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            score_payload_for_contract = {}
        registry_identity = scientific_run_context.registry_entry(
            getattr(args, "scientific_run_context", {}) or {},
            sample,
        )
        candidate_identity_terms = score_identity_terms(
            score_payload_for_contract,
            sample,
            registry_identity=registry_identity,
        )
        full_audit_backend = load_json_file(
            Path(audit_output_paths(outputs_dir, sample)["backend_json"])
        ) or {}
        full_audit_owns_open_gaps = bool(
            full_audit_backend.get("claim_audits")
            and full_audit_backend.get("audit_mode") != "plan_only"
        )
        raw_requests = ensure_independent_score_leaf_requests(
            sample,
            score_payload_for_contract,
            raw_requests,
            materialize_absent=not full_audit_owns_open_gaps,
        )
        actual_material_leaf_ids = set(claim_spec.required_leaf_claim_ids(score_payload_for_contract))
        if getattr(args, "genomic_safety_only", False):
            actual_material_leaf_ids = set(
                claim_spec.score_parent_required_leaf_ids(
                    score_payload_for_contract,
                    "genomic_safety",
                )
            )
        raw_requests = [
            request for request in raw_requests
            if (
                not request.get("leaf_claim_id")
                or request.get("leaf_claim_id") in actual_material_leaf_ids
                or (
                    not getattr(args, "genomic_safety_only", False)
                    and request.get("claim_type")
                    not in set(compare_scores.canonical_score_leaf_types())
                )
            )
        ]
        annotated_requests = [
            add_speed_budget_to_request(
                args,
                {
                    **annotate_request_fetchability(request_payload.get("sample") or sample, request),
                    "candidate_id": request.get("candidate_id") or sample,
                    "candidate_identity_terms": candidate_identity_terms,
                    "candidate_identity_contract": {
                        "reported_input_accessions": list(
                            (registry_identity or {}).get(
                                "reported_input_accessions"
                            ) or []
                        ),
                        "canonical_reference_accession": (
                            (registry_identity or {}).get(
                                "canonical_reference_accession"
                            )
                        ),
                        "exact_delfi_input_identity_proven": bool(
                            (registry_identity or {}).get(
                                "exact_delfi_input_identity_proven"
                            )
                        ),
                        "evidence_identity_scope": (
                            (registry_identity or {}).get("identity_scope")
                        ),
                    },
                },
            )
            for request in raw_requests
            if request.get("status", "open") in {"open", "persistent_missing"}
        ]
        sample_timing["request_loading_seconds"] += time.perf_counter() - phase_started
        for request in annotated_requests:
            state_key = hashlib.sha256(json.dumps({
                "claim_id": request.get("claim_id"),
                "status": request.get("status"),
                "current_confidence": request.get("current_confidence"),
                "suggested_queries": [
                    query.get("europe_pmc_query") or query.get("pubmed_query") or query.get("query")
                    if isinstance(query, dict) else str(query)
                    for query in request.get("suggested_queries") or []
                ],
                "records_found": request.get("records_found"),
                "directness_survivors": request.get("records_after_directness_filter"),
            }, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
            planner_state_cache[state_key] = {
                "claim_id": request.get("claim_id"),
                "iteration": int(iteration or 1),
            }
            if state_key in previous_planner_state_cache:
                planner_timing["memoized_unchanged_claim_states"] += 1
        fetchable = [
            request for request in annotated_requests
            if request.get("request_type") == "fetchable_literature_gap"
            and request.get("fetch_allowed") is True
            and request.get("priority") == "high"
            and request.get("suggested_queries")
            and "peer_reviewed_literature" in (
                request.get("required_evidence_source_types") or []
            )
        ]
        if getattr(args, "lifecycle_literature_only", False):
            # Keep authoritative AMR/marker database actions below so they can
            # be satisfied by their proven cache. Restrict only fresh network
            # literature acquisition to the three observed-lifecycle leaves.
            fetchable = [
                request for request in fetchable
                if is_lifecycle_behavior_literature_request(request)
            ]
        if getattr(args, "offline_screening_only", False):
            # Fixture/diagnostic mode: execute authoritative genomic actions
            # below, but never turn an offline capability audit into a
            # literature network crawl.
            fetchable = []
        database_executor = executor_for_route("external_database_route")
        database_requests = [
            {
                **request,
                "independent_sequence_screen": independent_sequence_screen_configuration(args),
                "required_evidence_route": "external_database_route",
                "executor_name": database_executor["executor"],
                "executor_available": bool(database_executor["available"]),
                "execution_kind": database_executor["execution_kind"],
                "fetch_allowed": False,
            }
            for request in annotated_requests
            if database_executor["available"] is True
            and "authoritative_genome_annotation_database" in (
                request.get("required_evidence_source_types") or []
            )
            and (
                request.get("required_evidence_route") == "external_database_route"
                # Biological score leaves have literature and authoritative
                # database routes. Technical genome/annotation leaves are
                # already database-routed above and must not create a parallel
                # literature job.
                or (
                    request_is_score_critical(request)
                    and request.get("leaf_registry_key") in {
                        "amr_virulence", "lysogeny_lifestyle", "transduction_safety",
                        "genome_quality", "annotation", "score_provenance",
                    }
                )
            )
        ]
        executable_request_ids = {
            request.get("evidence_request_id") for request in fetchable + database_requests
        }
        # Preserve unavailable and non-executable requirements as explicit
        # skipped slots.  The available database route is materialized below
        # as a bounded GenBank/nuccore action, never as a literature job.
        for request in annotated_requests:
            if request.get("evidence_request_id") in executable_request_ids:
                continue
            route_type = request.get("required_evidence_route") or required_route_for_request(request)
            reason = request.get("fetch_exclusion_reason") or blocked_route_reason(route_type)
            for position, raw_query in enumerate((request.get("suggested_queries") or [])[:2], start=1):
                query_text = (
                    raw_query.get("europe_pmc_query") or raw_query.get("query") or raw_query.get("pubmed_query")
                    if isinstance(raw_query, dict) else str(raw_query or "")
                ).strip()
                planned_query_slot_records.append({
                    "slot_id": canonical_query_slot_id(request, int(iteration or 1), position, query_text),
                    "claim_id": request.get("claim_id"),
                    "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                    "primary_leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                    "candidate_id": request.get("candidate_id") or sample,
                    "evidence_request_id": request.get("evidence_request_id"),
                    "iteration": int(iteration or 1),
                    "position": position,
                    "state": "skipped",
                    "run_id": getattr(args, "current_run_id", None),
                    "scope": "current_run",
                    "route_type": route_type,
                    "required_route": route_type,
                    "budget_source": request.get("budget_source") or "base",
                    "logical_query_id": None,
                    "query_text": query_text,
                    "normalized_query": normalize_query_text(query_text),
                    "source": "executor_registry",
                    "proposal_source": request.get("query_source") or "deterministic",
                    "action_type": {
                        "external_literature_route": "keyword_literature_search",
                        "external_database_route": "authoritative_database_lookup",
                        "external_experimental_route": "experimental_assay_required",
                        "internal_provenance_route": "structured_provenance_read",
                        "automated_adjudication_route": "structured_evidence_adjudication",
                    }.get(route_type, "structured_evidence_adjudication"),
                    "stop_reason": reason,
                    "reason": reason,
                    "skip_reason": reason,
                    "state_reason_trace": [{"state": "skipped", "reason": reason}],
                    "executor_name": request.get("executor_name"),
                    "executor_available": bool(request.get("executor_available")),
                })
        fetchable.sort(key=lambda request: (request_budget_priority(request), str(request.get("claim_id") or "")))
        configured_iteration_cap = getattr(args, "max_queries_per_iteration", None)
        if configured_iteration_cap is None:
            configured_iteration_cap = getattr(args, "max_queries_per_claim", 2)
        logical_query_cap = max(0, int(configured_iteration_cap or 0))
        fetchable = [
            {
                **request,
                "suggested_queries": list(request.get("suggested_queries") or [])[:logical_query_cap],
                "logical_query_budget_unit": "total_query_pairs_per_claim_per_iteration",
                "max_logical_queries_this_iteration": logical_query_cap,
                "max_backend_calls_this_iteration": logical_query_cap * 2,
            }
            for request in fetchable
            if logical_query_cap > 0
        ]
        database_requests = [
            database_request_for_execution(
                request,
                int(iteration or 1),
                run_id=getattr(args, "current_run_id", None),
            )
            for request in database_requests
        ]
        # A database identity lookup is a bounded one-shot action per leaf and
        # run.  Its terminal result remains in the manifest for later
        # literature iterations; repeating the same lookup is not a novel
        # evidence strategy.
        if int(iteration or 1) > 1:
            database_requests = []
        for request in database_requests:
            for position, query in enumerate(request.get("suggested_queries") or [], start=1):
                planned_query_slot_records.append({
                    "slot_id": query.get("slot_id"),
                    "claim_id": request.get("claim_id"),
                    "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                    "primary_leaf_claim_id": query.get("primary_leaf_claim_id") or request.get("leaf_claim_id") or request.get("claim_id"),
                    "candidate_id": request.get("candidate_id") or sample,
                    "required_domain": query.get("required_domain") or request.get("evidence_domain"),
                    "strategy_class": query.get("strategy_class") or "authoritative_database_lookup",
                    "normalized_query_hash": query.get("normalized_query_hash"),
                    "target_leaf_claim_ids": query.get("target_leaf_claim_ids") or [request.get("leaf_claim_id") or request.get("claim_id")],
                    "evidence_request_id": request.get("evidence_request_id"),
                    "iteration": int(query.get("query_iteration") or iteration or 1),
                    "position": position,
                    "state": "generated",
                    "run_id": getattr(args, "current_run_id", None),
                    "scope": "current_run",
                    "budget_source": request.get("budget_source") or "base",
                    "logical_query_id": query.get("logical_query_id"),
                    "query_text": query.get("logical_query_text") or query.get("query"),
                    "normalized_query": query.get("normalized_query"),
                    "source": "authoritative_genome_database_executor",
                    "route": "external_database_route",
                    "required_route": "external_database_route",
                    "action_type": "authoritative_database_lookup",
                    "proposal_source": "deterministic",
                    "action_result_trace": list(query.get("action_result_trace") or []),
                    "source_types_attempted": list(query.get("source_types_attempted") or []),
                    "leaf_registry_key": query.get("leaf_registry_key"),
                    "required_evidence_source_types": list(query.get("required_evidence_source_types") or []),
                    "backend_requests": [],
                    "stop_reason": None,
                })
        if int(iteration or 1) > 1:
            phase_started = time.perf_counter()
            try:
                score_payload = json.loads(Path(score_file).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                score_payload = {}
            known_claim_ids = {request.get("claim_id") for request in fetchable}
            for claim_id, outcome in (prior_iteration_outcomes or {}).items():
                if not claim_belongs_to_sample(claim_id, sample):
                    continue
                if claim_id in known_claim_ids or not outcome_needs_replan(outcome):
                    continue
                recovered = adaptive_retry_request_for_outcome(sample, claim_id, outcome, iteration)
                if recovered:
                    fetchable.append(recovered)
                    known_claim_ids.add(claim_id)
            fetchable = [
                request for request in fetchable
                if claim_belongs_to_sample(request.get("claim_id"), sample)
            ]
            fetchable = refine_requests_for_iteration(
                fetchable,
                sample,
                score_payload,
                prior_iteration_outcomes or {},
                int(iteration),
                getattr(args, "max_queries_per_iteration", getattr(args, "max_queries_per_claim", 2)),
                args=args,
            )
            # Recover every adapter-declared material child independently; a
            # parent request must never make a missing child look executed.
            planned_claim_ids = {request.get("claim_id") for request in fetchable}
            material_specs = claim_spec.leaf_claim_specs(score_payload_for_contract)
            for leaf_claim_id in (spec["claim_id"] for spec in material_specs):
                outcome = (prior_iteration_outcomes or {}).get(leaf_claim_id)
                if (
                    not outcome
                    or leaf_claim_id in planned_claim_ids
                    or not outcome_needs_replan(outcome)
                ):
                    continue
                recovered = adaptive_retry_request_for_outcome(
                    sample, leaf_claim_id, outcome, iteration
                )
                if not recovered:
                    continue
                refined_queries, reason = refined_queries_for_request(
                    recovered,
                    sample,
                    score_payload,
                    outcome,
                    int(iteration),
                    getattr(args, "max_queries_per_iteration", getattr(args, "max_queries_per_claim", 2)),
                    args=args,
                )
                if refined_queries:
                    recovered.update({
                        "suggested_queries": refined_queries,
                        "reason": reason,
                        "query_iteration": int(iteration),
                        "refined_from_iteration": int(iteration) - 1,
                        "query_diff_reason": refined_queries[0].get("query_diff_reason"),
                        "refinement_trigger": refined_queries[0].get("refinement_trigger"),
                        "llm_query_replanner": refined_queries[0].get("llm_query_replanner"),
                    })
                    fetchable.append(recovered)
                    planned_claim_ids.add(leaf_claim_id)
            base_iteration_limit = int(getattr(args, "base_max_targeted_iterations", 2) or 2)
            for request in fetchable:
                request["budget_source"] = "base" if int(iteration or 1) <= base_iteration_limit else "adaptive_extension"
                if request["budget_source"] == "adaptive_extension":
                    outcome = (prior_iteration_outcomes or {}).get(request.get("claim_id"), {})
                    request["extension_reason"] = adaptive_extension_reason_for_outcome(
                        request.get("claim_id"), outcome
                    )
                    if not request["extension_reason"]:
                        request["extension_reason"] = "adaptive_extension_novel_strategy_registered"
            sample_timing["refinement_seconds"] += time.perf_counter() - phase_started
        if int(iteration or 1) > 2:
            fetchable = [
                request for request in fetchable
                if outcome_supports_adaptive_extension(
                    (prior_iteration_outcomes or {}).get(request.get("claim_id"))
                )
            ]
            fetchable.sort(key=lambda request: (request_budget_priority(request), str(request.get("claim_id") or "")))
        # Apply the dynamic material-leaf fallback after parent filtering.
        # Otherwise a legacy parent request can be retained early, filtered
        # later, and leave its required child without an executable replan.
        planned_claim_ids = {request.get("claim_id") for request in fetchable}
        material_specs = claim_spec.leaf_claim_specs(score_payload_for_contract)
        for material_spec in material_specs:
            leaf_claim_id = material_spec["claim_id"]
            outcome = (prior_iteration_outcomes or {}).get(leaf_claim_id)
            if (
                not outcome
                or leaf_claim_id in planned_claim_ids
                or not outcome_needs_replan(outcome)
            ):
                continue
            recovered = adaptive_retry_request_for_outcome(
                sample, leaf_claim_id, outcome, iteration
            )
            if not recovered:
                continue
            recovered.update({
                "suggested_queries": evidence_audit.schema_claim_queries(sample, {
                    **material_spec,
                    "schema_claim_spec": True,
                    "claim_type": recovered.get("claim_type"),
                }),
                "reason": "score_leaf_replan_recovered_after_parent_filter",
                "query_iteration": int(iteration),
                "refined_from_iteration": int(iteration) - 1,
                "query_diff_reason": "score_leaf_replan_recovered_after_parent_filter",
                "refinement_trigger": "zero_usable_evidence_links",
                "llm_query_replanner": {
                    "triggered": True,
                    "replan_required": True,
                    "replanner_requested": True,
                    "replanner_executed": True,
                    "replanner_type": "deterministic_query_refinement",
                    "proposals_generated": 2,
                    "proposals_accepted": 2,
                    "status": "ok",
                    "skip_or_failure_reason": None,
                    "confidence_effect": 0.0,
                },
            })
            fetchable.append(recovered)
            planned_claim_ids.add(leaf_claim_id)
        sample_route_cancellations = persisted_direct_route_cancellations(
            outputs_dir,
            sample,
            fetchable,
            iteration=int(iteration or 1),
        )
        if sample_route_cancellations:
            cancelled_claim_ids = {
                row.get("leaf_claim_id") for row in sample_route_cancellations
            }
            fetchable = [
                request for request in fetchable
                if (request.get("leaf_claim_id") or request.get("claim_id"))
                not in cancelled_claim_ids
            ]
            persisted_route_cancellations.extend(sample_route_cancellations)
            for request in annotated_requests:
                if (request.get("leaf_claim_id") or request.get("claim_id")) in cancelled_claim_ids:
                    request["stop_reason"] = (
                        "superseded_by_completed_unambiguous_direct_screen"
                    )
                    request["why_not_fetched"] = request["stop_reason"]
        phase_started = time.perf_counter()
        fetchable, skipped_queries = filter_request_queries_by_attempt_manifest(
            args,
            outputs_dir,
            sample,
            fetchable,
        )
        sample_timing["attempt_manifest_filter_seconds"] += time.perf_counter() - phase_started
        fetchable, query_cap_event = trim_requests_to_query_pair_budget(fetchable, query_pair_budget_remaining)
        if query_cap_event:
            query_cap_event = {**query_cap_event, "sample": sample}
            query_cap_events.append(query_cap_event)
            query_pair_budget_remaining = query_cap_event["query_pairs_remaining"]
        # Materialize the exact slot IDs that the fetcher will receive.  The
        # fetcher preserves supplied IDs; leaving strings here makes it
        # regenerate legacy positional IDs and splits planner/fetch lineage.
        phase_started = time.perf_counter()
        fetchable = [
            canonicalize_request_query_slots(request, int(iteration or 1), run_id=getattr(args, "current_run_id", None))
            for request in fetchable
        ]
        fetchable = [request for request in fetchable if request.get("suggested_queries")]
        sample_timing["query_slot_materialization_seconds"] += time.perf_counter() - phase_started
        fetchable_ids = {request.get("evidence_request_id") for request in fetchable}
        fetchable = [
            {
                **request,
                "fetched": True,
                "why_fetched": "ranking_critical_direct_separator_or_explicit_optional_request",
            }
            for request in fetchable
        ]
        annotated_requests = [
            {
                **request,
                "fetched": request.get("evidence_request_id") in fetchable_ids,
                "database_scheduled": request.get("evidence_request_id") in {
                    database_request.get("evidence_request_id") for database_request in database_requests
                },
                "why_fetched": (
                    "ranking_critical_direct_separator_or_explicit_optional_request"
                    if request.get("evidence_request_id") in fetchable_ids
                    else None
                ),
                "why_not_fetched": (
                    None if request.get("evidence_request_id") in {
                        database_request.get("evidence_request_id") for database_request in database_requests
                    } else request.get("why_not_fetched")
                    or request.get("fetch_exclusion_reason")
                    or request.get("stop_reason")
                    or (
                        "recent_fetch_attempt_suppressed_retry"
                        if request.get("request_type") == "fetchable_literature_gap"
                        and request.get("fetch_allowed") is True
                        and request.get("evidence_request_id") not in fetchable_ids
                        else None
                    )
                ),
            }
            for request in annotated_requests
        ]
        request_payload = {**request_payload, "requests": annotated_requests}
        skipped_recent_fetch_attempts.extend(skipped_queries)
        for skipped_query in skipped_queries:
            position = int(skipped_query.get("slot_position") or 1)
            planned_query_slot_records.append({
                "slot_id": canonical_query_slot_id(
                    skipped_query,
                    int(iteration or 1),
                    position,
                    skipped_query.get("query_text") or skipped_query.get("normalized_query") or "skipped-query",
                ),
                "claim_id": skipped_query.get("claim_id"),
                "leaf_claim_id": skipped_query.get("leaf_claim_id") or skipped_query.get("claim_id"),
                "evidence_request_id": skipped_query.get("evidence_request_id"),
                "iteration": int(iteration or 1),
                "position": position,
                "state": "skipped",
                "run_id": getattr(args, "current_run_id", None),
                "scope": "current_run",
                "budget_source": "base" if int(iteration or 1) <= int(getattr(args, "base_max_targeted_iterations", 2) or 2) else "adaptive_extension",
                "extension_reason": skipped_query.get("extension_reason"),
                "logical_query_id": skipped_query.get("logical_query_id"),
                "query_text": skipped_query.get("query_text"),
                "source": "fetch_attempt_manifest",
                "stop_reason": skipped_query.get("reason") or "recent_fetch_attempt_suppressed_retry",
                "reason": skipped_query.get("reason") or "recent_fetch_attempt_suppressed_retry",
                "suppression_reason": "retry_manifest_suppressed",
                "budget_state": "available_but_suppressed",
            })
        targeted_plan = None
        if fetchable:
            targeted_plan = write_targeted_query_plan(outputs_dir, sample, fetchable, iteration=iteration)
            targeted_score_files.append(str(score_file))
            phase_started = time.perf_counter()
            all_planned_query_pairs.extend(
                planned_query_pairs_for_requests(
                    fetchable,
                    max_queries_per_claim=getattr(args, "max_queries_per_claim", 5),
                    run_id=getattr(args, "current_run_id", None),
                )
            )
            sample_timing["query_generation_seconds"] += time.perf_counter() - phase_started
            for request in fetchable:
                request_cap = int(request.get("max_logical_queries_this_iteration") or logical_query_cap or 0)
                generated_for_request = min(request_cap, len(request.get("suggested_queries") or []))
                for slot_index in range(generated_for_request, request_cap):
                    planned_query_slot_records.append({
                        "slot_id": f"{request.get('claim_id')}::iteration-{int(request.get('query_iteration') or iteration or 1)}::position-{slot_index + 1}",
                        "claim_id": request.get("claim_id"),
                        "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                        "evidence_request_id": request.get("evidence_request_id"),
                        "iteration": int(request.get("query_iteration") or iteration or 1),
                        "position": slot_index + 1,
                        "state": "skipped",
                        "run_id": getattr(args, "current_run_id", None),
                        "scope": "current_run",
                        "budget_source": request.get("budget_source") or "base",
                        "extension_reason": request.get("extension_reason"),
                        "logical_query_id": None,
                        "query_text": None,
                        "source": "deterministic",
                        "stop_reason": request.get("ungenerated_slot_reason") or "no_query_variant_generated_for_claim_slot",
                        "query_iteration": int(request.get("query_iteration") or iteration or 1),
                        "slot_index": slot_index + 1,
                        "reason": request.get("ungenerated_slot_reason") or "no_query_variant_generated_for_claim_slot",
                        "budget_state": "base_budget_exhausted" if request.get("ungenerated_slot_reason") == "base_budget_exhausted" else "available",
                    })
        if database_requests:
            database_targeted_score_files.append(str(score_file))

        if query_cap_event and query_cap_event.get("dropped_query_pairs"):
            planned_query_slot_records.extend(query_cap_event.get("dropped_query_slots") or [])

        sample_timing["total_seconds"] = round(time.perf_counter() - sample_started, 6)
        sample_timing = {
            key: round(value, 6) if isinstance(value, (int, float)) else value
            for key, value in sample_timing.items()
        }
        planner_timing["per_sample"].append(sample_timing)
        samples.append({
            "sample": sample,
            "score_file": str(score_file),
            "preflight_request_file": str(request_path),
            "targeted_query_plan": str(targeted_plan) if targeted_plan else None,
            "request_count": len(request_payload.get("requests", []) or []),
            "request_type_counts": request_type_counts(request_payload.get("requests", [])),
            "non_fetchable_requests": [
                request for request in request_payload.get("requests", []) or []
                if request.get("request_type") != "fetchable_literature_gap"
                or request.get("fetch_allowed") is not True
            ],
            "high_priority_fetchable_request_count": len(fetchable),
            "external_fetch_required": bool(fetchable),
            "requests": fetchable,
            "database_requests": database_requests,
            "database_execution_required": bool(database_requests),
            "skipped_recent_fetch_attempts": skipped_queries,
            "notes": {
                "raw_score_fields": (
                    "DELFI marker and arithmetic fields remain reported claims and diagnostics; "
                    "external literature/database routes are required for score-critical contradictions and ranking separators."
                )
            },
            "planner_timing": sample_timing,
        })

    phase_started = time.perf_counter()
    unique_planned_query_pairs, query_deduplication = query_utils.deduplicate_query_pairs(
        all_planned_query_pairs,
        max_results=getattr(args, "max_results", 8),
    )
    planner_timing["query_generation_seconds"] += time.perf_counter() - phase_started
    planned_query_slot_records = rewrite_targeted_plans_after_dedup(
        samples,
        unique_planned_query_pairs,
        query_deduplication.get("duplicate_query_rejections") or [],
        planned_query_slot_records,
    )
    semantic_rejected_slots = []
    for rejected in query_deduplication.get("duplicate_query_rejections") or []:
        semantic_rejected_slots.append({
            "slot_id": rejected.get("slot_id") or (
                f"{rejected.get('claim_id')}::iteration-{int(rejected.get('iteration') or iteration or 1)}::semantic-rejected::"
                f"{normalize_query_text(rejected.get('query'))}"
            ),
            "claim_id": rejected.get("claim_id"),
            "leaf_claim_id": rejected.get("leaf_claim_id") or rejected.get("claim_id"),
            "primary_leaf_claim_id": rejected.get("primary_leaf_claim_id") or rejected.get("leaf_claim_id") or rejected.get("claim_id"),
            "candidate_id": rejected.get("candidate_id"),
            "required_domain": rejected.get("required_domain"),
            "strategy_class": rejected.get("strategy_class") or "deterministic_base_search",
            "normalized_query_hash": rejected.get("normalized_query_hash") or query_hash(rejected.get("query")),
            "evidence_request_id": rejected.get("evidence_request_id"),
            "iteration": int(rejected.get("iteration") or iteration or 1),
            "position": 0,
            "state": "skipped",
            "logical_query_id": rejected.get("logical_query_id"),
            "query_text": rejected.get("query"),
            "source": "query_semantic_deduplication",
            "stop_reason": rejected.get("reason"),
            "reason": rejected.get("reason"),
            "propagation_reason": "candidate_wide_duplicate_query",
            "primary_slot_id": rejected.get("primary_slot_id"),
            "proposal_source": rejected.get("proposal_source"),
            "live_call_id": rejected.get("live_call_id"),
            "proposal_event_id": rejected.get("proposal_event_id"),
            "raw_proposal_text": rejected.get("raw_proposal_text"),
            "triggering_failed_llm_call_ids": list(
                rejected.get("triggering_failed_llm_call_ids") or []
            ),
            "fallback_reason": rejected.get("fallback_reason"),
            "deterministic_strategy": rejected.get(
                "deterministic_strategy"
            ),
            "deterministic_strategy_version": rejected.get(
                "deterministic_strategy_version"
            ),
            "proposal_query_text": rejected.get("proposal_query_text")
            or rejected.get("query"),
            "accepted_query_or_action_id": rejected.get(
                "accepted_query_or_action_id"
            ),
            "failure_analysis": rejected.get("failure_analysis"),
            "strategy_change": rejected.get("strategy_change"),
            "prior_strategy": rejected.get("prior_strategy"),
            "refinement_trigger": rejected.get(
                "refinement_trigger"
            ),
            "query_diff_reason": rejected.get("query_diff_reason"),
            "terms_added": list(rejected.get("terms_added") or []),
            "terms_removed": list(rejected.get("terms_removed") or []),
        })
    planned_query_slot_records.extend(semantic_rejected_slots)
    generated_query_pairs = len(unique_planned_query_pairs)
    planned_query_slots = max(generated_query_pairs, generated_query_pairs + len(planned_query_slot_records))
    generated_slot_records = [
        {
            "slot_id": query.get("slot_id"),
            "claim_id": query.get("triggered_by_claim_id"),
            "leaf_claim_id": query.get("leaf_claim_id"),
            "primary_leaf_claim_id": query.get("primary_leaf_claim_id") or query.get("leaf_claim_id"),
            "candidate_id": query.get("candidate_id"),
            "required_domain": query.get("required_domain") or query.get("evidence_domain"),
            "strategy_class": query.get("strategy_class") or "deterministic_base_search",
            "normalized_query_hash": query.get("normalized_query_hash"),
            "target_leaf_claim_ids": query.get("target_leaf_claim_ids") or [query.get("leaf_claim_id")],
            "evidence_request_id": query.get("evidence_request_id"),
            "iteration": int(query.get("query_iteration") or iteration or 1),
            "position": int(query.get("slot_position") or 0),
            "state": "generated",
            "budget_source": query.get("budget_source") or "base",
            "extension_reason": query.get("extension_reason"),
            "logical_query_id": query.get("logical_query_id"),
            "query_text": query.get("logical_query_text") or query.get("europe_pmc_query"),
            "source": query.get("slot_source") or "deterministic",
            "stop_reason": None,
            "action_type": query.get("action_type"),
            "proposal_source": query.get("proposal_source"),
            "live_call_id": query.get("live_call_id"),
            "proposal_event_id": query.get("proposal_event_id"),
            "raw_proposal_text": query.get("raw_proposal_text"),
            "triggering_failed_llm_call_ids": list(
                query.get("triggering_failed_llm_call_ids") or []
            ),
            "fallback_reason": query.get("fallback_reason"),
            "deterministic_strategy": query.get(
                "deterministic_strategy"
            ),
            "deterministic_strategy_version": query.get(
                "deterministic_strategy_version"
            ),
            "proposal_query_text": query.get("proposal_query_text")
            or query.get("europe_pmc_query"),
            "failure_analysis": query.get("failure_analysis"),
            "strategy_change": query.get("strategy_change")
            or query.get("refinement_reason"),
            "accepted_query_or_action_id": query.get(
                "accepted_query_or_action_id"
            ),
            "prior_strategy": query.get("prior_strategy"),
            "refinement_trigger": query.get("refinement_trigger"),
            "query_diff_reason": query.get("query_diff_reason"),
            "terms_added": list(query.get("terms_added") or []),
            "terms_removed": list(query.get("terms_removed") or []),
            "action_result_trace": list(query.get("action_result_trace") or []),
            "source_types_attempted": list(query.get("source_types_attempted") or []),
            "leaf_registry_key": query.get("leaf_registry_key"),
            "required_evidence_source_types": list(query.get("required_evidence_source_types") or []),
            "required_route": query.get("required_route") or query.get("route"),
        }
        for query in unique_planned_query_pairs
    ]
    query_slot_records = deduplicate_query_slot_records(
        generated_slot_records + planned_query_slot_records
    )
    generated_query_pairs = len([
        row for row in query_slot_records
        if row.get("state") in {"generated", "executed"}
    ])
    planned_query_slots = len(query_slot_records)
    planned_query_slot_records = [
        row for row in query_slot_records if row.get("state") == "skipped"
    ]
    query_deduplication.update({
        "planned_query_slots": planned_query_slots,
        "generated_query_pairs": generated_query_pairs,
        "logical_queries_generated": generated_query_pairs,
        "planned_query_pairs": generated_query_pairs,
        "unique_query_variants": generated_query_pairs,
        "duplicate_query_variants": len([
            row for row in query_slot_records
            if row.get("state") == "skipped" and row.get("propagation_reason") == "candidate_wide_duplicate_query"
        ]),
        "planned_queries": planned_query_slots * 2,
        "ungenerated_query_slots": len(planned_query_slot_records),
        "ungenerated_slot_records": planned_query_slot_records,
        "planned_backend_requests": planned_query_slots * 2,
        "logical_query_ids": query_deduplication.get("logical_query_ids") or [],
        "query_slot_records": query_slot_records,
    })
    phase_started = time.perf_counter()
    previous_plan = previous_plan_snapshot
    if isinstance(previous_plan, dict) and int(previous_plan.get("iteration") or 0) == int(iteration or 1) - 1:
        previous_counts = previous_plan.get("query_deduplication") or {}
        previous_slots = list(previous_counts.get("query_slot_records") or [])
        query_slot_records = deduplicate_query_slot_records(previous_slots + query_slot_records)
        generated_slots = [row for row in query_slot_records if row.get("state") in {"generated", "executed"}]
        generated_ids = [row.get("logical_query_id") for row in generated_slots if row.get("logical_query_id")]
        generated_texts = {
            normalize_query_text(row.get("query_text"))
            for row in generated_slots
            if row.get("query_text")
        }
        generated_count = len(generated_slots)
        query_deduplication.update({
            "planned_query_slots": len(query_slot_records),
            "generated_query_pairs": generated_count,
            "logical_queries_generated": generated_count,
            "planned_query_pairs": generated_count,
            "planned_queries": len(query_slot_records) * 2,
            "planned_backend_requests": len(query_slot_records) * 2,
            "backend_requests_planned": len(query_slot_records) * 2,
            "ungenerated_query_slots": len(query_slot_records) - generated_count,
            "ungenerated_slot_records": [row for row in query_slot_records if row.get("state") == "skipped"],
            "unique_query_variants": len(generated_texts),
            "duplicate_query_variants": max(0, generated_count - len(generated_texts)),
            "logical_query_ids": sorted(set(generated_ids)),
            "query_slot_records": query_slot_records,
        })
    planner_timing["state_reconciliation_seconds"] += time.perf_counter() - phase_started

    base_iteration_limit = int(getattr(args, "base_max_targeted_iterations", 2) or 2)
    for slot in query_slot_records:
        slot["run_id"] = slot.get("run_id") or getattr(args, "current_run_id", None)
        slot["scope"] = "current_run"
        slot_iteration = int(slot.get("iteration") or 1)
        slot["candidate_id"] = slot.get("candidate_id") or canonical_candidate_id(slot)
        slot["primary_leaf_claim_id"] = slot.get("primary_leaf_claim_id") or slot.get("leaf_claim_id") or slot.get("claim_id")
        slot["required_domain"] = (
            slot.get("required_domain")
            or slot.get("evidence_domain")
            or slot.get("required_section_domain")
            or canonical_evidence_domain_for_request(slot)
        )
        slot["strategy_class"] = slot.get("strategy_class") or "deterministic_base_search"
        slot["route"] = slot.get("route") or slot.get("required_evidence_route") or "literature"
        slot["position"] = max(1, int(slot.get("position") or slot.get("slot_index") or 1))
        slot["normalized_query"] = slot.get("normalized_query") or normalize_query_text(slot.get("query_text") or "")
        slot["normalized_query_hash"] = slot.get("normalized_query_hash") or query_hash(slot.get("normalized_query"))
        slot["target_leaf_claim_ids"] = list(dict.fromkeys(
            slot.get("target_leaf_claim_ids") or [slot.get("leaf_claim_id") or slot.get("claim_id")]
        ))
        slot.setdefault("backend_requests", [])
        slot.setdefault("stop_reason", slot.get("reason") if slot.get("state") == "skipped" else None)
        slot.setdefault(
            "budget_source",
            "base" if slot_iteration <= base_iteration_limit else "adaptive_extension",
        )
        if slot.get("budget_source") == "adaptive_extension" and not slot.get("extension_reason"):
            slot["extension_reason"] = "adaptive_extension_novel_strategy_registered"
        slot.update(canonicalize_planner_query_slot(
            slot,
            run_id=getattr(args, "current_run_id", None),
        ))

    replanner_items = list(getattr(args, "_llm_query_replanner_items", []) or [])
    replanner_items.extend([
        {
            "sample": sample_row.get("sample"),
            "claim_id": request.get("claim_id"),
            "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
            **(request.get("llm_query_replanner") or {}),
        }
        for sample_row in samples
        for request in sample_row.get("requests") or []
        if request.get("llm_query_replanner")
    ])
    deduplicated_replanner_items = {}
    for item in replanner_items:
        key = (item.get("claim_id"), item.get("leaf_claim_id"))
        deduplicated_replanner_items[key] = item
    replanner_items = list(deduplicated_replanner_items.values())
    replanner_planned = [item for item in replanner_items if item.get("replanner_requested", item.get("triggered"))]
    replanner_executed = [item for item in replanner_planned if item.get("replanner_executed")]
    for item in replanner_items:
        executed_slots = [
            slot for slot in query_slot_records
            if slot.get("claim_id") == item.get("claim_id")
            and slot.get("state") == "executed"
        ]
        item["logical_queries_executed"] = len({
            slot.get("logical_query_id") for slot in executed_slots if slot.get("logical_query_id")
        })
        item["backend_requests_executed"] = len({
            request.get("backend_request_id") or request.get("backend_call_id")
            for slot in executed_slots
            for request in slot.get("backend_requests") or []
            if request.get("backend_request_id") or request.get("backend_call_id")
        })
    canonical_query_texts = {
        normalize_query_text(slot.get("query_text"))
        for slot in query_slot_records
        if slot.get("query_text")
    }
    replanner_materialized = sum(
        1
        for item in replanner_executed
        for variant in item.get("refined_query_variants") or []
        if normalize_query_text(variant) in canonical_query_texts
    )

    plan = {
        "plan_version": EVIDENCE_NEED_PLAN_VERSION,
        "iteration": int(iteration or 1),
        "generated_at_utc": utc_now(),
        "reports_dir": str(Path(args.reports_dir)),
        "outputs_dir": str(outputs_dir),
        "minimum_genomic_safety_score": getattr(args, "min_genomic_safety_score", DEFAULT_MIN_GENOMIC_SAFETY_SCORE),
        "policy_version": getattr(evidence_audit.evidence_policy, "POLICY_VERSION", None),
        "network_policy": (
            "Search archived/manual evidence through preflight audit first; run online paper fetch "
            "only for unresolved high-priority host/therapy/contradiction-style gaps that policy "
            "marks as fetchable."
        ),
        "fetch_scope_policy": {
            "execution_policy_schema_version": policy.schema_version,
            "run_profile": policy.run_profile,
            "precision_profile": getattr(args, "precision_profile", "standard"),
            "requested_precision_profile": getattr(args, "requested_precision_profile", getattr(args, "precision_profile", "standard")),
            "attempt_literature_90_for_targetable_claims": bool(getattr(args, "attempt_literature_90_for_targetable_claims", False)),
            "enable_iterative_fetch": bool(getattr(args, "enable_iterative_fetch", False)),
            "force_literature_fetch": bool(getattr(args, "force_literature_fetch", False)),
            "ranking_first": policy.ranking_first,
            "required_leaf_first": policy.required_leaf_first,
            "ranking_critical_fetch_requested": bool(getattr(args, "fetch_missing_ranking_critical", False) or getattr(args, "full_clean_rebuild", False)),
            "optional_separator_fetch_requested": bool(getattr(args, "include_optional_separator_evidence", False)),
            "full_clean_fetch_requested": bool(getattr(args, "full_clean_rebuild", False)),
            "fresh_fetch_requested_by_cli": bool(
                getattr(args, "full_clean_rebuild_requested", False)
                or getattr(args, "fetch_missing_ranking_critical_requested", False)
                or getattr(args, "force_fetch", False)
            ),
            "default_policy": "ranking-reliability fetches ranking-critical direct-separator evidence only; optional host/therapy separator evidence is opt-in.",
        },
        "confidence_thresholds": {
            "customer_grade_target_confidence": getattr(args, "customer_grade_target_confidence", 0.90),
            "literature_target_confidence": getattr(
                args,
                "literature_target_confidence",
                getattr(args, "customer_grade_target_confidence", 0.90),
            ),
            "research_grade_min_confidence": getattr(args, "research_grade_min_confidence", 0.75),
            "max_reasonable_confidence_without_direct_evidence": getattr(args, "max_reasonable_confidence_without_direct_evidence", 0.70),
        },
        "evidence_improvement_budget": {
            "base_max_iterations_per_claim": getattr(args, "base_max_targeted_iterations", getattr(args, "max_fetch_iterations_per_claim", 2)),
            "adaptive_max_iterations_per_claim": getattr(args, "adaptive_max_targeted_iterations", 4),
            "adaptive_extension_enabled": bool(getattr(args, "adaptive_extension_enabled", False)),
            "base_max_records_per_iteration": getattr(args, "base_max_records_per_iteration", 5),
            "adaptive_max_records_per_iteration": getattr(args, "adaptive_max_records_per_iteration", 8),
            "base_max_fulltexts_per_claim": getattr(args, "base_max_fulltexts_per_claim", 1),
            "adaptive_max_fulltexts_per_claim": getattr(args, "adaptive_max_fulltexts_per_claim", 3),
            "base_max_llm_triage_calls_per_claim": 1,
            "adaptive_max_llm_triage_calls_per_claim": 2,
            "max_queries_per_claim": getattr(args, "max_queries_per_claim", 2),
            "max_literature_escalation_queries_per_claim": getattr(args, "max_literature_escalation_queries_per_claim", None),
            "max_backend_queries_per_claim": getattr(args, "max_backend_queries_per_claim", None),
            "max_backend_queries_per_candidate": getattr(args, "max_backend_queries_per_candidate", None),
            "max_backend_queries_total": getattr(args, "max_backend_queries_total", None),
            "max_queries_per_pair": getattr(args, "max_queries_per_pair", 2),
            "max_sources_per_claim": getattr(args, "max_sources_per_claim", 5),
            "max_records_per_claim": getattr(args, "max_records_per_claim", getattr(args, "max_sources_per_claim", 5)),
            "max_literature_escalation_records_per_claim": getattr(args, "max_literature_escalation_records_per_claim", None),
            "max_fulltext_per_claim": getattr(args, "max_fulltext_per_claim", None),
            "max_records_per_pair": getattr(args, "max_records_per_pair", 5),
            "max_llm_calls_per_claim": getattr(args, "max_llm_calls_per_claim", 1),
            "max_llm_judgments_per_claim": getattr(args, "max_llm_judgments_per_claim", getattr(args, "max_llm_calls_per_claim", 1)),
            "max_llm_finalists_per_claim": getattr(args, "max_llm_finalists_per_claim", None),
            "max_llm_judgments_per_pair": getattr(args, "max_llm_judgments_per_pair", 1),
            "max_seconds_per_claim": getattr(args, "max_seconds_per_claim", 30),
            "max_seconds_per_pair": getattr(args, "max_seconds_per_pair", 30),
            "max_total_improvement_seconds": getattr(args, "max_total_improvement_seconds", 180),
            "min_expected_confidence_gain": getattr(args, "min_expected_confidence_gain", 0.05),
            "deterministic_prefilter": bool(getattr(args, "deterministic_prefilter", True)),
            "judge_finalists_only": bool(getattr(args, "judge_finalists_only", True)),
            "max_fetch_iterations_per_claim": getattr(args, "max_fetch_iterations_per_claim", None),
            "max_queries_per_iteration": getattr(args, "max_queries_per_iteration", None),
            "query_budget_definition": getattr(args, "query_budget_definition", "max_queries_per_iteration is total logical query pairs per claim per iteration; each pair permits up to two backend calls"),
            "max_backend_calls_per_logical_query": 2,
            "max_records_per_iteration": getattr(args, "max_records_per_iteration", None),
            "max_fulltexts_per_claim": getattr(args, "max_fulltexts_per_claim", None),
            "max_live_llm_per_claim": getattr(args, "max_live_llm_per_claim", None),
        },
        "samples": samples,
        "targeted_score_files": targeted_score_files,
        "targeted_fetch_required_count": len(targeted_score_files),
        "database_targeted_score_files": database_targeted_score_files,
        "database_execution_required_count": len(database_targeted_score_files),
        "skipped_recent_fetch_attempts": skipped_recent_fetch_attempts,
        "query_cap_events": query_cap_events,
        "query_deduplication": query_deduplication,
        "planner_state_cache": planner_state_cache,
        "llm_query_replanner": {
            "enabled": bool(getattr(args, "llm_query_replanner_enabled", False)),
            "max_calls_per_claim": int(getattr(args, "max_llm_query_replans_per_claim", 1) or 0),
            "max_calls_total": int(getattr(args, "max_llm_query_replans_total", 12) or 0),
            "items": replanner_items,
            "deterministic_query_refinement": {
                "requested_count": sum(1 for item in replanner_planned if item.get("replanner_type") == "deterministic_query_refinement"),
                "executed_count": sum(1 for item in replanner_executed if item.get("replanner_type") == "deterministic_query_refinement"),
            },
            "live_llm_query_replanner": {
                "requested_count": sum(1 for item in replanner_planned if item.get("replanner_type") == "live_llm_query_replanner"),
                "executed_count": sum(1 for item in replanner_executed if item.get("replanner_type") == "live_llm_query_replanner"),
            },
            "execution_contract": {
                "planned_count": len(replanner_planned),
                "executed_count": len(replanner_executed),
                "deferred_count": sum(
                    1 for item in replanner_planned
                    if not item.get("replanner_executed")
                    and item.get("skip_or_failure_reason")
                    in {"optional_budget_reserved_for_score_critical_claims", "budget_exhausted", "disabled"}
                ),
                "live_llm_executed_count": sum(1 for item in replanner_executed if item.get("replanner_type") == "live_llm_query_replanner"),
                "materialized_variant_count": replanner_materialized,
                "canonical_slot_ids": [
                    slot.get("slot_id") for slot in query_slot_records if slot.get("slot_id")
                ],
                "planned_before_deterministic_extensions": True,
                "no_materially_new_terminal_allowed_when_unexecuted": True,
            },
            "confidence_effect_allowed": False,
        },
        "direct_route_precedence": {
            "schema_version": DIRECT_ROUTE_CANCELLATION_SCHEMA_VERSION,
            "canonical_owner": "run_evidence_pipeline.run_targeted_fetch_phase",
            "cancellations": sorted(
                {
                    row.get("action_id"): row
                    for row in persisted_route_cancellations
                }.values(),
                key=lambda row: (
                    row.get("candidate_id") or "",
                    row.get("leaf_claim_id") or "",
                ),
            ),
            "cancellation_count": len({
                row.get("action_id") for row in persisted_route_cancellations
            }),
            "concurrent_canonical_mutation_allowed": False,
        },
    }
    # The planner has no audit, parser, or network side effects.  Keep those
    # counters explicit so a slow plan cannot be mistaken for hidden evidence work.
    planner_timing["request_loading_seconds"] = sum(
        float(row.get("request_loading_seconds") or 0.0) for row in planner_timing["per_sample"]
    )
    planner_timing["refinement_seconds"] = sum(
        float(row.get("refinement_seconds") or 0.0) for row in planner_timing["per_sample"]
    )
    planner_timing["attempt_manifest_filter_seconds"] = sum(
        float(row.get("attempt_manifest_filter_seconds") or 0.0) for row in planner_timing["per_sample"]
    )
    planner_timing["query_generation_seconds"] = round(
        planner_timing["query_generation_seconds"] + sum(
            float(row.get("query_generation_seconds") or 0.0) for row in planner_timing["per_sample"]
        ), 6
    )
    planner_timing["query_slot_materialization_seconds"] = sum(
        float(row.get("query_slot_materialization_seconds") or 0.0) for row in planner_timing["per_sample"]
    )
    planner_timing["state_reconciliation_seconds"] = sum(
        float(row.get("state_reconciliation_seconds") or 0.0) for row in planner_timing["per_sample"]
    )
    planner_timing["total_seconds"] = round(time.perf_counter() - planner_started, 6)
    plan["planner_timing"] = planner_timing
    return write_evidence_need_plan_artifact(outputs_dir, plan)


def reconcile_evidence_need_plan_with_fetch_manifest(args, plan: dict):
    """Record the executed canonical slots that the fetcher actually ran.

    Planning happens once per iteration, while the fetch manifest is appended
    after each backend call.  The published plan must describe that execution
    lineage rather than the final planner snapshot alone.  This reconciliation
    changes accounting only; it cannot create evidence or alter reliability.
    """
    outputs_dir = Path(args.outputs_dir)
    manifest = load_fetch_attempt_manifest(outputs_dir)
    current_run_id = getattr(args, "current_run_id", None) or plan.get("run_id")
    started = getattr(args, "current_run_started_at_utc", None)

    def parsed_timestamp(value):
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    started_at = parsed_timestamp(started)
    terminal_rejections = {}
    metadata_dir = outputs_dir / "targeted_fetch_metadata"
    for metadata_path in sorted(metadata_dir.glob("*_iter*.json")):
        metadata = load_json_file(metadata_path)
        deduplication = (metadata or {}).get("query_deduplication") or {}
        for key in ("semantic_duplicate_rejections", "duplicate_query_rejections"):
            for rejection in deduplication.get(key) or []:
                slot_id = rejection.get("slot_id")
                if slot_id:
                    terminal_rejections[str(slot_id)] = str(
                        rejection.get("reason")
                        or "semantic_duplicate_requires_material_strategy_difference"
                    )
    current_attempts = []
    for attempt in manifest.get("attempts", []) or []:
        timestamp = parsed_timestamp(attempt.get("timestamp"))
        if started_at and (timestamp is None or timestamp < started_at):
            continue
        current_attempts.append(attempt)
    if not current_attempts and not terminal_rejections:
        return plan

    def slot_id_for(attempt):
        slot_id = attempt.get("slot_id")
        if slot_id:
            return str(slot_id)
        claim_id = attempt.get("claim_id") or attempt.get("leaf_claim_id") or "unscoped_claim"
        iteration = int(attempt.get("query_iteration") or 1)
        query_text = attempt.get("logical_query_text") or attempt.get("normalized_query") or attempt.get("query") or ""
        return f"{claim_id}::literature::iteration-{iteration}::position-1::{query_hash(query_text)[:20]}"

    grouped = {}
    for attempt in current_attempts:
        grouped.setdefault(slot_id_for(attempt), []).append(attempt)

    def route_from(attempt, slot_id):
        if attempt.get("required_route"):
            return attempt["required_route"]
        parts = str(slot_id).split("::")
        return parts[1] if len(parts) > 1 and parts[1] else "literature"

    def position_from(slot_id):
        match = re.search(r"::position-(\d+)(?:::|$)", str(slot_id))
        return int(match.group(1)) if match else 1

    def slot_from_attempts(slot_id, attempts):
        primary = next((item for item in attempts if item.get("executed", True)), attempts[0])
        claim_id = primary.get("claim_id") or primary.get("leaf_claim_id") or "unscoped_claim"
        leaf_claim_id = primary.get("leaf_claim_id") or claim_id
        iteration = int(primary.get("query_iteration") or 1)
        query_text = primary.get("logical_query_text") or primary.get("normalized_query") or primary.get("query") or ""
        normalized = normalize_query_text(query_text)
        metadata = compare_scores.canonical_attempt_metadata(
            {**primary, "slot_id": slot_id, "claim_id": claim_id, "leaf_claim_id": leaf_claim_id},
            claim_id=claim_id,
        )
        executed = any(item.get("executed", True) for item in attempts)
        logical_id = primary.get("logical_query_id") or "logical-" + hashlib.sha256(
            f"{claim_id}|{iteration}|{normalized}".encode("utf-8")
        ).hexdigest()[:20]
        backend_requests = []
        seen_backend_ids = set()
        for item in attempts:
            if not item.get("executed", True):
                continue
            backend_id = item.get("backend_request_id") or item.get("backend_call_id") or hashlib.sha256(
                f"{slot_id}|{item.get('source') or item.get('database') or 'unknown'}".encode("utf-8")
            ).hexdigest()[:20]
            if backend_id in seen_backend_ids:
                continue
            seen_backend_ids.add(backend_id)
            backend_requests.append({
                "backend_request_id": backend_id,
                "backend_call_id": item.get("backend_call_id") or backend_id,
                "logical_query_id": logical_id,
                "leaf_claim_id": leaf_claim_id,
                "primary_leaf_claim_id": metadata.get("primary_leaf_claim_id") or leaf_claim_id,
                "candidate_id": item.get("candidate_id") or claim_id.split("_", 1)[0],
                "required_domain": item.get("required_domain") or item.get("evidence_domain") or "genomic_score",
                "strategy_class": item.get("strategy_class") or "deterministic_base_search",
                "normalized_query_hash": item.get("normalized_query_hash") or query_hash(normalized),
                "slot_id": slot_id,
                "backend": item.get("source") or item.get("database") or "unknown",
                "attempt_count": max(1, int(item.get("attempt_count") or 1)),
            })
        budget_source = "base" if iteration <= int(getattr(args, "base_max_targeted_iterations", 2) or 2) else "adaptive_extension"
        slot = {
            "slot_id": slot_id,
            "claim_id": claim_id,
            "leaf_claim_id": leaf_claim_id,
            "primary_leaf_claim_id": metadata.get("primary_leaf_claim_id") or leaf_claim_id,
            "target_leaf_claim_ids": metadata.get("target_leaf_claim_ids") or [leaf_claim_id],
            "candidate_id": primary.get("candidate_id") or claim_id.split("_", 1)[0],
            "required_domain": primary.get("required_domain") or primary.get("evidence_domain") or "genomic_score",
            "strategy_class": primary.get("strategy_class") or "deterministic_base_search",
            "leaf_registry_key": metadata.get("leaf_registry_key"),
            "required_evidence_source_types": metadata.get("required_evidence_source_types") or [],
            "source_types_attempted": metadata.get("source_types_attempted") or [],
            "target_reachable_under_current_plan": metadata.get("target_reachable_under_current_plan", True),
            "confidence_ceiling_under_current_evidence": metadata.get("confidence_ceiling_under_current_evidence"),
            "next_required_source_type": metadata.get("next_required_source_type"),
            "required_route": metadata.get("required_route") or route_from(primary, slot_id),
            "action_type": metadata.get("action_type"),
            "action_id": metadata.get("action_id"),
            "action_executor": metadata.get("action_executor"),
            "action_result_trace": metadata.get("action_result_trace") or [],
            "proposal_source": metadata.get("proposal_source") or "deterministic",
            "iteration": iteration,
            "position": position_from(slot_id),
            "state": "executed" if executed else "skipped",
            "budget_source": budget_source,
            "extension_reason": "adaptive_extension_novel_strategy_registered" if budget_source == "adaptive_extension" else None,
            "logical_query_id": logical_id if executed else primary.get("logical_query_id") or logical_id,
            "query_text": query_text,
            "normalized_query": normalized,
            "normalized_query_hash": primary.get("normalized_query_hash") or query_hash(normalized),
            "source": primary.get("source") or primary.get("database") or "fetch_attempt_manifest",
            "route": route_from(primary, slot_id),
            "backend_requests": backend_requests,
            "run_id": primary.get("run_id") or current_run_id,
            "scope": (
                primary.get("scope")
                if primary.get("scope") in {"current_run", "reused_history"}
                else "current_run"
            ),
            "stop_reason": (
                None if executed and any(int(item.get("records_found") or 0) for item in attempts)
                else next((item.get("status") for item in attempts if item.get("status")), "executed" if executed else "skipped")
            ),
        }
        if budget_source == "base":
            slot.pop("extension_reason", None)
        return slot

    current_slots = [slot_from_attempts(slot_id, attempts) for slot_id, attempts in grouped.items()]
    existing_slots = list((plan.get("query_deduplication") or {}).get("query_slot_records") or [])
    current_ids = {row.get("slot_id") for row in current_slots}
    retained_slots = [
        canonicalize_planner_query_slot(
            row,
            run_id=current_run_id,
        )
        for row in existing_slots
        if row.get("slot_id") not in current_ids
    ]
    for slot in retained_slots:
        reason = terminal_rejections.get(str(slot.get("slot_id") or ""))
        if reason:
            query_utils.terminalize_query_slot(slot, reason=reason)
    slots = deduplicate_query_slot_records(retained_slots + current_slots)
    generated_slots = [row for row in slots if row.get("state") in {"generated", "executed"}]
    skipped_slots = [row for row in slots if row.get("state") == "skipped"]
    generated_texts = {normalize_query_text(row.get("query_text")) for row in generated_slots if row.get("query_text")}
    query_counts = plan.setdefault("query_deduplication", {})
    query_counts.update({
        "planned_query_slots": len(slots),
        "generated_query_pairs": len(generated_slots),
        "logical_queries_generated": len(generated_slots),
        "planned_query_pairs": len(generated_slots),
        "unique_query_variants": len(generated_texts),
        "duplicate_query_variants": max(0, len(generated_slots) - len(generated_texts)),
        "planned_queries": len(slots) * 2,
        "ungenerated_query_slots": len(skipped_slots),
        "ungenerated_slot_records": [
            {**row, "reason": row.get("reason") or row.get("stop_reason") or "slot_not_executed"}
            for row in skipped_slots
        ],
        "planned_backend_requests": len(slots) * 2,
        "backend_requests_planned": len(slots) * 2,
        "logical_query_ids": sorted({row.get("logical_query_id") for row in generated_slots if row.get("logical_query_id")}),
        "query_slot_records": slots,
    })

    replanner = plan.setdefault("llm_query_replanner", {})
    items = replanner.get("items") or []
    for item in items:
        claim_slots = [row for row in generated_slots if row.get("claim_id") == item.get("claim_id")]
        item["canonical_slot_ids"] = [row.get("slot_id") for row in claim_slots if row.get("slot_id")]
        item["logical_queries_executed"] = len({row.get("logical_query_id") for row in claim_slots if row.get("logical_query_id")})
        item["backend_requests_executed"] = sum(len(row.get("backend_requests") or []) for row in claim_slots)
        refined = sorted({
            row.get("query_text") for row in claim_slots
            if int(row.get("iteration") or 1) > 1 and row.get("query_text")
        })
        if refined:
            item["refined_query_variants"] = refined
            item["materialized_variant_count"] = len(refined)
    contract = replanner.setdefault("execution_contract", {})
    contract["canonical_slot_ids"] = [row.get("slot_id") for row in slots if row.get("slot_id")]
    contract["materialized_variant_count"] = max(
        int(contract.get("materialized_variant_count") or 0),
        sum(1 for row in generated_slots if int(row.get("iteration") or 1) > 1),
    )

    plan_text = json.dumps(plan, indent=2, ensure_ascii=False)
    (outputs_dir / "evidence_need_plan.json").write_text(plan_text, encoding="utf-8")
    artifacts_dir = outputs_dir / "audit_integrity_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "evidence_need_plan.json").write_text(plan_text, encoding="utf-8")
    return plan


def direct_screen_has_suspicious_finding(screen: dict, leaf_registry_key: str) -> bool:
    summary = dict((screen or {}).get("summary") or {})
    if leaf_registry_key == "amr_virulence":
        return bool(
            summary.get("marker_detected")
            or int(summary.get("amr_hit_count") or 0) > 0
            or int(summary.get("virulence_hit_count") or 0) > 0
        )
    return bool(
        summary.get("marker_detected")
        or int(summary.get("marker_count") or 0) > 0
    )


def direct_route_cancellation_for_result(
    candidate_id: str,
    request: dict,
    result: dict,
    *,
    iteration: int,
) -> dict | None:
    """Return an auditable cancellation only for an objective terminal screen.

    Positive, ambiguous, unavailable, or failed direct screens deliberately do
    not cancel literature: those cases can require biological interpretation.
    """
    leaf_claim_id = request.get("leaf_claim_id") or request.get("claim_id")
    leaf_registry_key = str(request.get("leaf_registry_key") or "")
    if not leaf_registry_key and str(leaf_claim_id).endswith("_AMR_VIRULENCE"):
        leaf_registry_key = "amr_virulence"
    elif not leaf_registry_key and str(leaf_claim_id).endswith("_GENOMIC_LYSOGENY_MARKERS"):
        leaf_registry_key = "lysogeny_lifestyle"
    if leaf_registry_key not in DIRECT_SCREEN_LEAF_REGISTRY_KEYS:
        return None
    if result.get("terminal_reason") not in DIRECT_SCREEN_TERMINAL_REASONS:
        return None
    artifact = dict(result.get("artifact") or {})
    screen = dict(artifact.get("independent_sequence_screen") or {})
    if (
        screen.get("status") != "completed"
        or screen.get("result_status") != "success"
        or screen.get("returncode") not in {None, 0}
        or not screen.get("summary")
        or direct_screen_has_suspicious_finding(screen, leaf_registry_key)
    ):
        return None
    action_id = "direct-route-cancellation-" + hashlib.sha256(
        f"{candidate_id}|{leaf_claim_id}|{screen.get('cache_key') or screen.get('output_sha256')}".encode(
            "utf-8"
        )
    ).hexdigest()[:20]
    return {
        "schema_version": DIRECT_ROUTE_CANCELLATION_SCHEMA_VERSION,
        "action_id": action_id,
        "candidate_id": candidate_id,
        "leaf_claim_id": leaf_claim_id,
        "leaf_registry_key": leaf_registry_key,
        "iteration": int(iteration or 1),
        "primary_route": (
            "independent_amrfinderplus_screen"
            if leaf_registry_key == "amr_virulence"
            else "independent_pharokka_marker_screen"
        ),
        "direct_terminal_reason": result.get("terminal_reason"),
        "direct_screen_status": screen.get("status"),
        "direct_screen_result_status": screen.get("result_status"),
        "direct_screen_cache_hit": bool(screen.get("cache_hit")),
        "direct_screen_subprocess_executed": bool(screen.get("subprocess_executed")),
        "direct_screen_output_sha256": screen.get("output_sha256"),
        "direct_screen_summary": dict(screen.get("summary") or {}),
        "superseded_routes": [
            "pending_literature_queries",
            "later_query_iterations",
            "llm_query_replanning",
            "borderline_triage",
            "finalist_judgment",
            "non_material_fulltext_retrieval",
        ],
        "terminal_state": "superseded_by_completed_unambiguous_direct_screen",
        "scientific_reason": (
            "completed independent direct screen reported no configured markers; "
            "routine literature cannot improve this objective screen result"
        ),
        "literature_fallback_remains_eligible_for": [
            "suspicious_feature_detected",
            "ambiguous_screen_output",
            "biological_interpretation_required",
            "direct_screen_technical_blocker",
            "independent_second_route_required_by_schema",
        ],
    }


def persisted_direct_route_cancellations(
    outputs_dir: Path,
    candidate_id: str,
    requests: list[dict],
    *,
    iteration: int,
) -> list[dict]:
    artifact_dir = Path(outputs_dir) / "targeted_genome_database_metadata"
    cancellations = []
    for request in requests or []:
        leaf_claim_id = request.get("leaf_claim_id") or request.get("claim_id")
        path = artifact_dir / f"{candidate_id}_{leaf_claim_id}_genome_database.json".replace("/", "_")
        artifact = load_json_file(path)
        if not artifact:
            continue
        cancellation = direct_route_cancellation_for_result(
            candidate_id,
            request,
            {
                "artifact": artifact,
                "terminal_reason": artifact.get("terminal_reason"),
            },
            iteration=iteration,
        )
        if cancellation:
            cancellation["direct_state_source"] = "persisted_run_artifact"
            cancellations.append(cancellation)
    return cancellations


def apply_direct_route_cancellations_to_plan(plan: dict, cancellations: list[dict]) -> None:
    cancelled = {
        (row.get("candidate_id"), row.get("leaf_claim_id")): row
        for row in cancellations
    }
    for sample_plan in plan.get("samples") or []:
        sample = sample_plan.get("sample")
        sample_plan["requests"] = [
            request for request in sample_plan.get("requests") or []
            if (sample, request.get("leaf_claim_id") or request.get("claim_id"))
            not in cancelled
        ]
        sample_plan["high_priority_fetchable_request_count"] = len(
            sample_plan.get("requests") or []
        )
        sample_plan["external_fetch_required"] = bool(sample_plan.get("requests"))
    slots = (plan.get("query_deduplication") or {}).get("query_slot_records") or []
    for slot in slots:
        key = (
            slot.get("candidate_id") or canonical_candidate_id(slot),
            slot.get("leaf_claim_id") or slot.get("claim_id"),
        )
        cancellation = cancelled.get(key)
        if not cancellation:
            continue
        if slot.get("route") == "external_database_route" or slot.get("required_route") == "external_database_route":
            continue
        if slot.get("state") == "executed":
            continue
        query_utils.terminalize_query_slot(
            slot,
            reason="superseded_by_completed_unambiguous_direct_screen",
            action_result_status="cancelled_with_parent_slot",
            terminal_state=cancellation["terminal_state"],
        )
        slot["cancellation_action_id"] = cancellation["action_id"]
        slot["state_reason_trace"][-1]["action_id"] = cancellation["action_id"]
    plan["direct_route_precedence"] = {
        "schema_version": DIRECT_ROUTE_CANCELLATION_SCHEMA_VERSION,
        "canonical_owner": "run_evidence_pipeline.run_targeted_fetch_phase",
        "cancellations": sorted(
            cancellations,
            key=lambda row: (row.get("candidate_id") or "", row.get("leaf_claim_id") or ""),
        ),
        "cancellation_count": len(cancellations),
        "concurrent_canonical_mutation_allowed": False,
    }


def run_targeted_fetch_phase(args, evidence_need_plan: dict, score_file_by_path: dict, iteration=1):
    if args.skip_fetch:
        return {
            "skipped": True,
            "reason": "--skip-fetch was supplied",
            "completed": [],
            "failures": [],
            "reaudit_score_files": [],
        }

    samples_to_fetch = []
    database_jobs = []
    for sample_plan in evidence_need_plan.get("samples", []):
        executable_requests = []
        for request in sample_plan.get("requests") or []:
            route_type = request.get("required_evidence_route") or request.get("route_type") or "external_literature_route"
            executor = executor_for_route(route_type)
            if route_type == "external_literature_route" and executor.get("available"):
                executable_requests.append(request)
        if executable_requests:
            samples_to_fetch.append({
                **sample_plan,
                "requests": executable_requests,
                "high_priority_fetchable_request_count": len(executable_requests),
            })
        for request in sample_plan.get("database_requests") or []:
            if (
                request.get("required_evidence_route") == "external_database_route"
                and request.get("executor_available") is True
            ):
                database_jobs.append({
                    "sample": sample_plan.get("sample"),
                    "request": request,
                    "run_id": getattr(args, "current_run_id", None),
                })
    slot_records = {
        row.get("slot_id"): row
        for row in (evidence_need_plan.get("query_deduplication") or {}).get("query_slot_records") or []
        if row.get("slot_id")
    }
    registration_errors = []
    for sample_plan in samples_to_fetch:
        for request in sample_plan.get("requests") or []:
            for query in request.get("suggested_queries") or []:
                slot_id = query.get("slot_id") if isinstance(query, dict) else None
                slot = slot_records.get(slot_id)
                missing = [
                    field for field in query_utils.CANONICAL_QUERY_RECORD_REQUIRED_FIELDS
                    if not isinstance(query, dict)
                    or query.get(field) in (None, "")
                    or (field in {"source_types_attempted", "backend_request_ids", "action_result_trace"}
                        and not isinstance(query.get(field), list))
                ]
                if not slot:
                    missing.append("registered_slot")
                elif slot.get("state") not in {"generated", "executed"}:
                    missing.append("slot_state_generated_or_executed")
                if missing:
                    registration_errors.append({
                        "claim_id": request.get("claim_id"),
                        "slot_id": slot_id,
                        "missing": sorted(set(missing)),
                    })
    for job in database_jobs:
        request = job["request"]
        for query in request.get("suggested_queries") or []:
            slot_id = query.get("slot_id") if isinstance(query, dict) else None
            slot = slot_records.get(slot_id)
            missing = [
                field for field in query_utils.CANONICAL_QUERY_RECORD_REQUIRED_FIELDS
                if not isinstance(query, dict)
                or query.get(field) in (None, "")
                or (field in {"source_types_attempted", "backend_request_ids", "action_result_trace"}
                    and not isinstance(query.get(field), list))
            ]
            if not slot:
                missing.append("registered_slot")
            elif slot.get("state") not in {"generated", "executed"}:
                missing.append("slot_state_generated_or_executed")
            if missing:
                registration_errors.append({
                    "claim_id": request.get("claim_id"),
                    "slot_id": slot_id,
                    "missing": sorted(set(missing)),
                })
    if registration_errors:
        raise RuntimeError(
            "canonical query registration failed before backend execution: "
            + json.dumps(registration_errors, sort_keys=True)
        )
    if not samples_to_fetch and not database_jobs:
        return {
            "skipped": True,
            "reason": "No unresolved high-priority policy-fetchable evidence gaps.",
            "completed": [],
            "failures": [],
            "reaudit_score_files": [],
        }

    database_completed = []
    database_failures = []
    direct_route_cancellations = []
    database_artifact_dir = Path(args.outputs_dir) / "targeted_genome_database_metadata"
    database_reference_cache = {}
    for job in database_jobs:
        request = job["request"]
        query = next(iter(request.get("suggested_queries") or []), {})
        try:
            result = genome_database.execute_database_request(
                request,
                database_artifact_dir,
                reference_cache=database_reference_cache,
            )
            manifest_path, attempt = append_database_attempt(
                Path(args.outputs_dir),
                job["sample"],
                request,
                query,
                result,
                run_id=job.get("run_id"),
            )
            database_completed.append({
                "sample": job["sample"],
                "claim_id": request.get("claim_id"),
                "leaf_claim_id": request.get("leaf_claim_id") or request.get("claim_id"),
                "artifact_path": result.get("artifact_path"),
                "fetch_attempt_manifest": str(manifest_path),
                "terminal_reason": result.get("terminal_reason"),
                "backend_requests_executed": len(result.get("backend_requests") or []),
                "reference_artifact_id": result.get("reference_artifact_id"),
                "database_cache_reused": bool(result.get("database_cache_reused")),
                "backend_calls_avoided": int(result.get("backend_calls_avoided") or 0),
                "attempt_id": attempt.get("canonical_record_id"),
            })
            cancellation = direct_route_cancellation_for_result(
                job["sample"], request, result, iteration=iteration,
            )
            if cancellation:
                direct_route_cancellations.append(cancellation)
        except Exception as exc:
            database_failures.append({
                "sample": job["sample"],
                "claim_id": request.get("claim_id"),
                "error": str(exc),
            })
            print(f"Authoritative database lookup failed for {job['sample']}: {exc}")
            if not args.continue_on_audit_error:
                raise

    if direct_route_cancellations:
        cancelled_claims = {
            (row.get("candidate_id"), row.get("leaf_claim_id"))
            for row in direct_route_cancellations
        }
        filtered_samples = []
        for sample_plan in samples_to_fetch:
            retained_requests = [
                request for request in sample_plan.get("requests") or []
                if (
                    sample_plan.get("sample"),
                    request.get("leaf_claim_id") or request.get("claim_id"),
                ) not in cancelled_claims
            ]
            if retained_requests:
                query_plan = write_targeted_query_plan(
                    Path(args.outputs_dir),
                    sample_plan.get("sample"),
                    retained_requests,
                    iteration=iteration,
                )
                filtered_samples.append({
                    **sample_plan,
                    "requests": retained_requests,
                    "targeted_query_plan": str(query_plan),
                    "high_priority_fetchable_request_count": len(retained_requests),
                })
        samples_to_fetch = filtered_samples
        apply_direct_route_cancellations_to_plan(
            evidence_need_plan, direct_route_cancellations,
        )
        write_evidence_need_plan_artifact(Path(args.outputs_dir), evidence_need_plan)

    completed = []
    failures = []
    reaudit_score_files = []
    jobs = []

    for index, sample_plan in enumerate(samples_to_fetch, start=1):
        sample = sample_plan["sample"]
        score_file = score_file_by_path[sample_plan["score_file"]]
        query_plan = Path(sample_plan["targeted_query_plan"])
        auto_dir = fetch_papers.BATCH_RUNS_DIR / evidence_audit.safe_filename(sample)
        print(f"\n[{index}/{len(samples_to_fetch)}] Targeted fetch for {sample}: {query_plan}")
        jobs.append({
            "sample": sample,
            "score_file_key": str(score_file),
            "score_file": str(Path(score_file).resolve()),
            "query_plan": str(query_plan.resolve()),
            "auto_dir": str(auto_dir.resolve()),
            "max_results": min(
                int(args.max_results),
                int(getattr(args, "max_records_per_iteration", None) or args.max_results),
            ),
            "top_missing": args.top_missing,
            "max_queries_per_claim": args.max_queries_per_claim,
            "refresh_literature_cache": getattr(args, "refresh_literature_cache", False),
            "no_literature_cache": getattr(args, "no_literature_cache", False),
            "triggered_request_count": sample_plan.get("high_priority_fetchable_request_count", 0),
            "triggered_requests": sample_plan.get("requests", []),
            "run_id": getattr(args, "current_run_id", None),
            "cache_root": getattr(args, "cache_root", None),
        })

    worker_count = max(
        1,
        min(
            int(getattr(args, "targeted_fetch_workers", getattr(args, "fetch_workers", 1)) or 1),
            len(jobs),
        ),
    )
    print(f"Running targeted fetch for {len(jobs)} sample(s) with {worker_count} worker(s).")

    def handle_success(job, summary):
        accepted_count = summary.get("accepted_count", 0)
        impact = summarize_fetch_impact(summary, unresolved_requests=job.get("triggered_requests", []))
        snapshot_dir = Path(args.outputs_dir) / "targeted_fetch_metadata"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot = load_fetch_metadata(summary)
        snapshot_path = snapshot_dir / f"{evidence_audit.safe_filename(job['sample'])}_iter{int(iteration)}.json"
        if snapshot:
            snapshot_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest_path = append_fetch_attempts(
            Path(args.outputs_dir),
            job["sample"],
            summary,
            int(getattr(args, "fetch_retry_after_days", DEFAULT_FETCH_RETRY_AFTER_DAYS) or DEFAULT_FETCH_RETRY_AFTER_DAYS),
            unresolved_requests=job.get("triggered_requests", []),
            run_id=getattr(args, "current_run_id", None),
        )
        completed.append({
            **summary,
            "targeted_query_plan": job["query_plan"],
            "triggered_request_count": job.get("triggered_request_count", 0),
            "fetch_impact": impact,
            "fetch_attempt_manifest": str(manifest_path),
            "metadata_snapshot": str(snapshot_path) if snapshot else None,
        })
        # A fresh backend response augments, rather than replaces, already
        # saved evidence.  Preserve report-adjacent fixtures/archives so the
        # final audit processes existing evidence before deciding whether
        # another search is useful.
        legacy_files_merged = []
        target_archive = (
            Path(fetch_papers.ARCHIVE_DIR)
            / evidence_audit.safe_filename(job["sample"])
        )
        for legacy_root in getattr(args, "legacy_auto_archive_dirs", []) or []:
            legacy_sample = (
                Path(legacy_root)
                / evidence_audit.safe_filename(job["sample"])
            )
            if not legacy_sample.is_dir() or legacy_sample.resolve() == target_archive.resolve():
                continue
            for source in legacy_sample.rglob("*"):
                if not source.is_file() or source.name == "metadata.json":
                    continue
                if source.suffix.lower() not in {
                    ".txt", ".pdf", ".xml", ".html", ".htm",
                }:
                    continue
                relative = source.relative_to(legacy_sample)
                destination = target_archive / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if hashlib.sha256(destination.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest():
                        continue
                    destination = destination.with_name(
                        f"legacy_{source.name}"
                    )
                shutil.copy2(source, destination)
                legacy_files_merged.append(str(destination))
        completed[-1]["existing_evidence_files_merged"] = legacy_files_merged
        if accepted_count > 0 and impact.get("recheck_required"):
            reaudit_score_files.append(job["score_file_key"])

    def handle_failure(job, exc):
        failures.append({
            "sample": job["sample"],
            "score_file": job["score_file_key"],
            "targeted_query_plan": job["query_plan"],
            "error": str(exc),
        })
        print(f"Targeted fetch failed for {job['sample']}: {exc}")

    worker_wait_started = time.perf_counter()
    if worker_count == 1:
        for job in jobs:
            try:
                handle_success(job, _targeted_fetch_worker(job))
            except Exception as exc:
                handle_failure(job, exc)
                if not args.continue_on_audit_error:
                    raise
    else:
        worker_results = []
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_to_job = {
                executor.submit(_targeted_fetch_worker, job): job
                for job in jobs
            }
            for future in as_completed(future_to_job):
                job = future_to_job[future]
                try:
                    worker_results.append((job, future.result(), None))
                except Exception as exc:
                    worker_results.append((job, None, exc))
        # Workers own candidate-scoped acquisition only.  The parent applies
        # all canonical manifests and ledger mutations in candidate order so
        # completion timing cannot change artifact ordering or hashes.
        for job, result, error in sorted(
            worker_results, key=lambda row: row[0].get("sample", "")
        ):
            if error is None:
                handle_success(job, result)
            else:
                handle_failure(job, error)
                if not args.continue_on_audit_error:
                    raise error
    worker_wait_seconds = round(time.perf_counter() - worker_wait_started, 6)

    completed.sort(key=lambda item: item.get("sample", ""))
    failures.sort(key=lambda item: item.get("sample", ""))

    return {
        "skipped": False,
        "workers": worker_count,
        "parallel_wait_seconds": worker_wait_seconds if worker_count > 1 else 0.0,
        "worker_wall_seconds": worker_wait_seconds,
        "canonical_merge_owner": "parent_process_candidate_sorted",
        "completed_count": len(completed),
        "failed_count": len(failures),
        "completed": completed,
        "failures": failures,
        "database_completed_count": len(database_completed),
        "database_failed_count": len(database_failures),
        "database_completed": database_completed,
        "database_failures": database_failures,
        "database_runtime_metrics": {
            "unique_reference_fetches": sum(1 for row in database_completed if not row.get("database_cache_reused")),
            "reference_cache_reuses": sum(1 for row in database_completed if row.get("database_cache_reused")),
            "backend_calls_avoided": sum(int(row.get("backend_calls_avoided") or 0) for row in database_completed),
            "backend_requests_executed": sum(int(row.get("backend_requests_executed") or 0) for row in database_completed),
        },
        "direct_route_cancellations": direct_route_cancellations,
        "direct_route_cancellation_count": len(direct_route_cancellations),
        "reaudit_score_files": sorted(set(reaudit_score_files)),
    }


def run_fetch_phase(args):
    if args.skip_fetch:
        return {
            "skipped": True,
            "reason": "--skip-fetch was supplied",
        }

    return fetch_papers.fetch_all_reports(
        reports_dir=Path(args.reports_dir),
        max_results_per_query=args.max_results,
        reset=not args.no_reset_fetch,
        top_missing=args.top_missing,
        workers=args.fetch_workers,
        refresh_literature_cache=getattr(args, "refresh_literature_cache", False),
        no_literature_cache=getattr(args, "no_literature_cache", False),
    )


def _audit_phase_worker(job: dict):
    args = argparse.Namespace(**job["args"])
    score_file = Path(job["score_file"])
    sample = job["sample"]
    audit_mode = job.get("audit_mode", "full")
    started = job["started_at_utc"]
    sample_start = time.time()

    evidence_audit.OUTPUTS_DIR = Path(args.outputs_dir)
    if getattr(args, "cache_root", None):
        cache_root = Path(args.cache_root)
        evidence_audit.CACHE_DIR = cache_root / "embeddings"
        evidence_audit.LLM_JUDGE_CACHE_DIR = cache_root / "judgments"
        evidence_audit.AUTO_CURRENT_DIR = cache_root / "literature" / "current"
        evidence_audit.AUTO_ARCHIVE_DIR = cache_root / "literature" / "archive"
        evidence_audit.AUTO_COMPAT_CURRENT_DIRS = [
            Path(path) for path in getattr(args, "legacy_auto_current_dirs", [])
        ]
        evidence_audit.AUTO_COMPAT_ARCHIVE_DIRS = [
            Path(path) for path in getattr(args, "legacy_auto_archive_dirs", [])
        ]
    evidence_audit.EMBED_MODEL = args.embed_model
    evidence_audit.EMBED_MODEL_REVISION = getattr(args, "embedding_model_revision", evidence_audit.EMBED_MODEL_REVISION)
    evidence_audit.EMBEDDING_BATCH_SIZE = max(1, int(getattr(args, "embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE) or 1))
    evidence_audit.TOP_K = args.top_k
    evidence_audit.REBUILD_CACHE = bool(getattr(args, "rebuild_cache", False) or getattr(args, "force_full_cache_rebuild", False))
    evidence_audit.INCREMENTAL_CACHE = bool(getattr(args, "incremental_cache", True))
    evidence_audit.FORCE_FULL_CACHE_REBUILD = bool(getattr(args, "force_full_cache_rebuild", False))
    evidence_audit.configure_llm_judge_candidate_limits(
        global_limit=getattr(args, "llm_judge_max_candidates", None),
        safety=getattr(args, "llm_judge_max_candidates_safety", None),
        pipeline=getattr(args, "llm_judge_max_candidates_pipeline", None),
        host=getattr(args, "llm_judge_max_candidates_host", None),
        therapy=getattr(args, "llm_judge_max_candidates_therapy", None),
        ranking=getattr(args, "llm_judge_max_candidates_ranking", None),
        contradiction=getattr(args, "llm_judge_max_candidates_contradiction", None),
    )
    if hasattr(evidence_audit, "configure_llm_judge_runtime_limits"):
        evidence_audit.configure_llm_judge_runtime_limits(
            max_live_calls_total=getattr(args, "max_live_llm_calls_total", None),
            max_timeouts=getattr(args, "max_llm_timeouts_per_run", None),
            disable_after_timeout_rate=getattr(args, "disable_live_llm_after_timeout_rate", None),
        )
    affected_claim_ids = None
    if getattr(args, "genomic_safety_only", False):
        score_payload = load_json_file(score_file) or {}
        affected_claim_ids = (
            claim_spec.score_parent_required_leaf_ids(
                score_payload,
                "genomic_safety",
            )
        )
    backend = evidence_audit.run_audit(
        score_file,
        include_manual_papers=not args.ignore_manual_papers,
        use_rag=args.use_rag,
        use_llm_judge=job["use_llm_judge"],
        llm_judge_model=job["llm_judge_model"],
        llm_timeout=getattr(args, "llm_timeout", evidence_audit.LLM_JUDGE_TIMEOUT_SECONDS),
        verify_metadata_online=args.verify_metadata_online,
        refresh_llm_judge_cache=getattr(args, "refresh_llm_judge_cache", False),
        no_llm_judge_cache=getattr(args, "no_llm_judge_cache", False),
        judge_finalists_only=getattr(args, "judge_finalists_only", True),
        allow_non_finalist_llm_debug_judging=getattr(args, "allow_non_finalist_llm_debug_judging", False),
        audit_mode=audit_mode,
        affected_claim_ids=affected_claim_ids,
        rag_context_path=job.get("rag_context_path"),
        rag_claim_ids=job.get("rag_claim_ids"),
        reuse_llm_run_service=True,
        candidate_identity=scientific_run_context.registry_entry(
            getattr(args, "scientific_run_context", {}) or {},
            sample,
        ),
    )
    manifest_path = None
    if audit_mode == "full" and job.get("manifest"):
        manifest_path = write_run_manifest(Path(args.outputs_dir), sample, job["manifest"])
    seconds = round(time.time() - sample_start, 3)
    counters = backend.get("performance_counters", {}) if isinstance(backend, dict) else {}
    llm_counters = counters.get("llm_judge", {})
    llm_attempt_events = counters.get("llm_judge_attempt_events", [])
    llm_screen_events = counters.get("llm_judge_events", [])
    audit_subtimers = counters.get("audit_subtimers", {})
    rag_execution = counters.get("rag_execution", {})
    outputs = audit_output_paths(Path(args.outputs_dir), sample)
    if audit_mode == "plan_only":
        outputs = {
            "plan_only_backend_json": str(Path(args.outputs_dir) / f"{evidence_audit.safe_filename(sample)}_plan_only_audit_backend.json"),
            "missing_evidence_requests": str(request_path_for_sample(Path(args.outputs_dir), sample)),
        }
    request_consistency = (
        audit_request_consistency(Path(args.outputs_dir), sample)
        if audit_mode == "full"
        else {}
    )
    completed = {
        "sample": sample,
        "score_file": str(score_file),
        "audit_mode": audit_mode,
        "started_at_utc": started,
        "completed_at_utc": utc_now(),
        "skipped_unchanged_sample": False,
        "seconds": seconds,
        "outputs": outputs,
    }
    if request_consistency:
        completed["request_consistency"] = request_consistency
    if manifest_path:
        completed["manifest"] = str(manifest_path)
    timing = {
        "sample": sample,
        "stage": job["phase_name"],
        "audit_mode": audit_mode,
        "seconds": seconds,
        "skipped_unchanged_sample": False,
        "llm_judge_calls": llm_counters.get("llm_judge_calls", 0),
        "llm_judge_cache_hits": llm_counters.get("llm_judge_cache_hits", 0),
        "llm_judge_cache_misses": llm_counters.get("llm_judge_cache_misses", 0),
        "llm_judge_timeouts": llm_counters.get("llm_judge_timeouts", 0),
        "llm_judge_errors": llm_counters.get("llm_judge_errors", 0),
        "llm_judge_cached_timeouts": llm_counters.get("llm_judge_cached_timeouts", 0),
        "llm_judge_cached_errors": llm_counters.get("llm_judge_cached_errors", 0),
        "llm_judge_seconds": llm_counters.get("llm_judge_seconds", 0.0),
        "llm_judge_attempt_events": llm_attempt_events,
        "llm_judge_events": llm_screen_events,
        "number_of_missing_evidence_requests_generated": len(
            (backend.get("iterative_evidence_requests", {}) if isinstance(backend, dict) else {}).get("requests", [])
        ),
        "number_of_targeted_fetches_run": 0,
        "rag_requested": rag_execution.get("rag_requested"),
        "rag_enabled": rag_execution.get("rag_enabled"),
        "rag_execution_required": rag_execution.get("rag_execution_required"),
        "rag_executed": rag_execution.get("rag_executed"),
        "rag_consuming_stages": rag_execution.get("rag_consuming_stages") or [],
        "rag_skip_reason": rag_execution.get("rag_skip_reason"),
        **audit_subtimers,
        **request_consistency,
    }
    return completed, timing


def run_audit_phase(
    args,
    score_files,
    phase_name="audit",
    force=False,
    audit_mode="full",
    rag_execution_plan=None,
):
    if args.skip_audit:
        return {
            "skipped": True,
            "reason": "--skip-audit was supplied",
            "completed": [],
            "failures": [],
        }

    use_llm_judge = args.use_llm_judge or args.use_qwen8_judge
    llm_judge_model = QWEN8_JUDGE_MODEL if args.use_qwen8_judge else args.llm_judge_model

    completed = []
    failures = []
    timing = []
    jobs = []

    if args.force_audit and audit_mode == "full":
        print("manifest skipping disabled by --force-audit")

    for index, score_file in enumerate(score_files, start=1):
        sample = sample_from_score(score_file)
        started = utc_now()
        sample_start = time.time()
        print(f"\n[{index}/{len(score_files)}] Auditing {sample}: {score_file} ({audit_mode})")

        try:
            manifest = build_run_manifest(args, score_file, sample, use_llm_judge, llm_judge_model) if audit_mode == "full" else None
            outputs_dir = Path(args.outputs_dir)
            if audit_mode == "full" and not force and not args.force_audit and audit_can_skip(outputs_dir, sample, manifest):
                seconds = round(time.time() - sample_start, 3)
                print(f"Skipping unchanged sample audit for {sample}; existing backend and manifest match.")
                counters = audit_backend_counters(outputs_dir, sample)
                request_consistency = audit_request_consistency(outputs_dir, sample)
                report_regeneration = regenerate_report_outputs_from_backend(outputs_dir, sample)
                completed.append({
                    "sample": sample,
                    "score_file": str(score_file),
                    "started_at_utc": started,
                    "completed_at_utc": utc_now(),
                    "skipped_unchanged_sample": True,
                    "seconds": seconds,
                    "outputs": audit_output_paths(outputs_dir, sample),
                    "request_consistency": request_consistency,
                    "report_regeneration": report_regeneration,
                })
                timing.append({
                    "sample": sample,
                    "stage": phase_name,
                    "seconds": seconds,
                    "skipped_unchanged_sample": True,
                    "llm_judge_calls": counters.get("llm_judge", {}).get("llm_judge_calls", 0),
                    "llm_judge_cache_hits": counters.get("llm_judge", {}).get("llm_judge_cache_hits", 0),
                    "llm_judge_cache_misses": counters.get("llm_judge", {}).get("llm_judge_cache_misses", 0),
                    "llm_judge_timeouts": counters.get("llm_judge", {}).get("llm_judge_timeouts", 0),
                    "llm_judge_errors": counters.get("llm_judge", {}).get("llm_judge_errors", 0),
                    "llm_judge_cached_timeouts": counters.get("llm_judge", {}).get("llm_judge_cached_timeouts", 0),
                    "llm_judge_cached_errors": counters.get("llm_judge", {}).get("llm_judge_cached_errors", 0),
                    "llm_judge_seconds": counters.get("llm_judge", {}).get("llm_judge_seconds", 0.0),
                    "number_of_missing_evidence_requests_generated": counters.get("missing_evidence_request_count", 0),
                    "number_of_targeted_fetches_run": 0,
                    **request_consistency,
                })
                continue

            jobs.append({
                "args": vars(args),
                "sample": sample,
                "score_file": str(score_file),
                "started_at_utc": started,
                "phase_name": phase_name,
                "audit_mode": audit_mode,
                "use_llm_judge": use_llm_judge,
                "llm_judge_model": llm_judge_model,
                "manifest": manifest,
                "rag_context_path": (rag_execution_plan or {}).get("context_path"),
                "rag_claim_ids": ((rag_execution_plan or {}).get("candidate_claim_ids") or {}).get(sample, []),
            })
        except Exception as exc:
            failure = {
                "sample": sample,
                "score_file": str(score_file),
                "started_at_utc": started,
                "failed_at_utc": utc_now(),
                "error": str(exc),
            }
            failures.append(failure)
            print(f"Audit failed for {sample}: {exc}")
            if not args.continue_on_audit_error:
                raise

    worker_count = 0
    if jobs:
        if use_llm_judge:
            worker_count = 1
            print(f"Starting serialized {phase_name} phase because LLM judge is enabled.")
        else:
            worker_count = max(1, min(int(getattr(args, "audit_workers", 4) or 1), len(jobs)))
            print(f"Starting {phase_name} phase with {worker_count} deterministic audit worker(s).")

    def handle_job_result(result):
        completed_item, timing_item = result
        completed.append(completed_item)
        timing.append(timing_item)

    if jobs and worker_count == 1:
        for job in jobs:
            try:
                handle_job_result(_audit_phase_worker(job))
            except Exception as exc:
                failure = {
                    "sample": job["sample"],
                    "score_file": job["score_file"],
                    "started_at_utc": job["started_at_utc"],
                    "failed_at_utc": utc_now(),
                    "error": str(exc),
                }
                failures.append(failure)
                print(f"Audit failed for {job['sample']}: {exc}")
                if not args.continue_on_audit_error:
                    raise
    elif jobs:
        try:
            executor_cm = ProcessPoolExecutor(max_workers=worker_count)
        except PermissionError as exc:
            print(f"Process audit workers unavailable ({exc}); falling back to sequential audit.")
            executor_cm = None
        if executor_cm is None:
            for job in jobs:
                try:
                    handle_job_result(_audit_phase_worker(job))
                except Exception as exc:
                    failure = {
                        "sample": job["sample"],
                        "score_file": job["score_file"],
                        "started_at_utc": job["started_at_utc"],
                        "failed_at_utc": utc_now(),
                        "error": str(exc),
                    }
                    failures.append(failure)
                    print(f"Audit failed for {job['sample']}: {exc}")
                    if not args.continue_on_audit_error:
                        raise
        else:
            with executor_cm as executor:
                future_to_job = {
                    executor.submit(_audit_phase_worker, job): job
                    for job in jobs
                }
                for future in as_completed(future_to_job):
                    job = future_to_job[future]
                    try:
                        handle_job_result(future.result())
                    except Exception as exc:
                        failure = {
                            "sample": job["sample"],
                            "score_file": job["score_file"],
                            "started_at_utc": job["started_at_utc"],
                            "failed_at_utc": utc_now(),
                            "error": str(exc),
                        }
                        failures.append(failure)
                        print(f"Audit failed for {job['sample']}: {exc}")
                        if not args.continue_on_audit_error:
                            raise

    completed.sort(key=lambda item: item.get("sample", ""))
    failures.sort(key=lambda item: item.get("sample", ""))
    timing.sort(key=lambda item: item.get("sample", ""))

    return {
        "skipped": False,
        "audit_mode": audit_mode,
        "workers": worker_count,
        "llm_workers": 1 if use_llm_judge and jobs else 0,
        "completed_count": len(completed),
        "failed_count": len(failures),
        "completed": completed,
        "failures": failures,
        "timing": timing,
    }


def final_validation_reuse_row(args, score_file: Path, reusable: dict):
    outputs_dir = Path(args.outputs_dir)
    sample = sample_from_score(score_file)
    use_llm_judge = args.use_llm_judge or args.use_qwen8_judge
    llm_judge_model = QWEN8_JUDGE_MODEL if args.use_qwen8_judge else args.llm_judge_model
    manifest = build_run_manifest(args, score_file, sample, use_llm_judge, llm_judge_model)
    # A full audit already completed in this run is reusable even when its
    # scientific result is pending. Re-running the identical audit cannot
    # resolve that state and only wastes parsing/judgment time. Future runs
    # still use audit_can_skip(), which rejects pending cached backends.
    if not reusable or not audit_manifest_matches(outputs_dir, sample, manifest):
        return None

    request_consistency = audit_request_consistency(outputs_dir, sample)
    outputs = audit_output_paths(outputs_dir, sample)
    counters = audit_backend_counters(outputs_dir, sample)
    llm_counters = counters.get("llm_judge", {})
    report_regeneration = regenerate_report_outputs_from_backend(outputs_dir, sample)
    completed = {
        "sample": sample,
        "score_file": str(score_file),
        "audit_mode": "full",
        "started_at_utc": utc_now(),
        "completed_at_utc": utc_now(),
        "skipped": True,
        "skipped_unchanged_sample": True,
        "skip_reason": "reused_current_post_fetch_full_audit",
        "reused_stage": reusable.get("stage", "post_fetch_audit"),
        "seconds": 0.0,
        "outputs": outputs,
        "request_consistency": request_consistency,
        "report_regeneration": report_regeneration,
    }
    timing = {
        "sample": sample,
        "stage": "final_validation_audit",
        "audit_mode": "full",
        "skipped": True,
        "skip_reason": "reused_current_post_fetch_full_audit",
        "reused_stage": reusable.get("stage", "post_fetch_audit"),
        "seconds": 0.0,
        "skipped_unchanged_sample": True,
        "llm_judge_calls": 0,
        "llm_judge_cache_hits": 0,
        "llm_judge_cache_misses": 0,
        "llm_judge_timeouts": 0,
        "llm_judge_errors": 0,
        "llm_judge_cached_timeouts": 0,
        "llm_judge_cached_errors": 0,
        "llm_judge_seconds": 0.0,
        "llm_live_seconds": 0.0,
        "llm_cache_lookup_seconds": 0.0,
        "reused_llm_judge_calls": llm_counters.get("llm_judge_calls", 0),
        "reused_llm_judge_cache_hits": llm_counters.get("llm_judge_cache_hits", 0),
        "reused_llm_judge_cache_misses": llm_counters.get("llm_judge_cache_misses", 0),
        "reused_llm_judge_timeouts": llm_counters.get("llm_judge_timeouts", 0),
        "reused_llm_judge_errors": llm_counters.get("llm_judge_errors", 0),
        "reused_llm_judge_seconds": llm_counters.get("llm_judge_seconds", 0.0),
        "number_of_missing_evidence_requests_generated": counters.get("missing_evidence_request_count", 0),
        "number_of_targeted_fetches_run": 0,
        **request_consistency,
    }
    return completed, timing


def run_final_validation_phase(
    args,
    score_files,
    reusable_full_audits=None,
    rag_execution_plan=None,
):
    reusable_full_audits = reusable_full_audits or {}
    reused_completed = []
    reused_timing = []
    remaining_score_files = []

    for score_file in score_files:
        sample = sample_from_score(score_file)
        reused = final_validation_reuse_row(args, score_file, reusable_full_audits.get(sample))
        if reused:
            completed, timing = reused
            print(f"Reusing current {reusable_full_audits.get(sample, {}).get('stage', 'full audit')} for final validation of {sample}.")
            reused_completed.append(completed)
            reused_timing.append(timing)
        else:
            remaining_score_files.append(score_file)

    run_phase = run_audit_phase(
        args,
        remaining_score_files,
        phase_name="final_validation_audit",
        audit_mode="full",
        rag_execution_plan=rag_execution_plan,
    ) if remaining_score_files else {
        "skipped": False,
        "audit_mode": "full",
        "workers": 0,
        "llm_workers": 0,
        "completed_count": 0,
        "failed_count": 0,
        "completed": [],
        "failures": [],
        "timing": [],
    }

    completed = reused_completed + run_phase.get("completed", [])
    failures = run_phase.get("failures", [])
    timing = reused_timing + run_phase.get("timing", [])
    completed.sort(key=lambda item: item.get("sample", ""))
    failures.sort(key=lambda item: item.get("sample", ""))
    timing.sort(key=lambda item: item.get("sample", ""))

    return {
        **run_phase,
        "skipped": False,
        "audit_mode": "full",
        "completed_count": len(completed),
        "failed_count": len(failures),
        "reused_count": len(reused_completed),
        "completed": completed,
        "failures": failures,
        "timing": timing,
    }


def run_compare_phase(args):
    if args.skip_compare:
        return {
            "skipped": True,
            "reason": "--skip-compare was supplied",
        }

    policy = execution_policy_for(args)
    outputs_dir = Path(args.outputs_dir)
    compare_scores.generate_report(
        outputs_dir,
        report_detail=getattr(args, "report_detail", "standard"),
        report_mode=policy.mode,
        run_profile=policy.run_profile,
        speed_profile=getattr(args, "speed_profile", "standard"),
        report_audience=policy.report_audience,
        reports_dir=Path(args.reports_dir),
        concise_primary=True,
    )
    return {
        "skipped": False,
        "outputs_dir": str(outputs_dir),
        "json": str(outputs_dir / "ranking_validation_report.json"),
        "markdown": str(outputs_dir / "ranking_validation_report.md"),
        "full_markdown": str(outputs_dir / "ranking_validation_report_full.md"),
    }


def score_validation_state_for_optional_rag(outputs_dir, sample):
    """Return whether optional therapeutic retrieval is permitted for a sample.

    The report is the only durable source for the candidate-level verdict.
    On a cold run no report exists yet, so therapeutic RAG remains deferred
    instead of embedding every paper before score-critical retrieval finishes.
    """
    report_path = Path(outputs_dir) / "ranking_validation_report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "score_validation_pending"
    phage = next(
        (
            row for row in report.get("ranked_phages") or []
            if row.get("phage_id") == sample
        ),
        None,
    )
    route = (phage or {}).get("external_evidence_route") or {}
    verdict = route.get("score_vs_literature_verdict") or {}
    # Search coverage is not score validation. Optional therapeutic RAG may
    # follow only an evidence-backed candidate verdict, or an explicit hard
    # research block below.
    if verdict.get("external_validation_achieved") is True:
        return "score_verdict_target_reached"
    hard_stops = {
        "hard_global_budget_reached",
        "hard_global_budget_exhausted",
        "blocked_missing_database_executor",
        "blocked_exact_accession_required",
    }
    leaf_routes = route.get("leaf_routes") or {}
    if leaf_routes and all(
        str(leaf.get("terminal_state") or "") in hard_stops
        for leaf in leaf_routes.values()
    ):
        return "required_score_research_hard_blocked"
    return "score_validation_pending"


def build_rag_execution_plan(args, score_files):
    """Decide retrieval consumers before any embedding work is allowed to start."""
    policy = execution_policy_for(args)
    rag_requested = policy.use_rag
    cached_report_only = policy.cached_report_only
    broad_profile = (
        policy.run_profile == "full-phage-literature-profile"
        or policy.include_optional_separator_evidence
    )
    stage_plan = [
        {
            "stage": "query_replanner",
            "scheduled": bool(getattr(args, "llm_query_replanner_enabled", False)),
            "consumes_rag": False,
        },
        {
            "stage": "borderline_triage",
            "scheduled": bool(getattr(args, "llm_triage_enabled", False)),
            "consumes_rag": False,
        },
        {
            "stage": "finalist_judge",
            "scheduled": bool(getattr(args, "use_llm_judge", False) or getattr(args, "use_qwen8_judge", False)),
            "consumes_rag": False,
        },
    ]
    candidate_claim_ids = {}
    deferred_candidate_claim_ids = {}
    candidate_score_validation_states = {}
    skipped_hard_redflags = []
    if rag_requested and not cached_report_only and broad_profile:
        for score_file in score_files:
            score_file = Path(score_file)
            try:
                payload = json.loads(score_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            sample = sample_from_score(score_file)
            warning_types = {
                warning.get("warning_type")
                for warning in evidence_audit.internal_consistency_checks(payload)
            }
            if {"temperate_phage_risk", "safety_red_flag"} & warning_types:
                skipped_hard_redflags.append(sample)
                continue
            therapeutic_claim_ids = [
                claim.get("claim_id")
                for claim in evidence_audit.extract_claims_from_score(payload)
                if claim.get("claim_type") == "therapeutic_interpretation" and claim.get("claim_id")
            ]
            if therapeutic_claim_ids:
                validation_state = score_validation_state_for_optional_rag(args.outputs_dir, sample)
                candidate_score_validation_states[sample] = validation_state
                if validation_state in {
                    "score_verdict_target_reached",
                    "required_score_research_hard_blocked",
                }:
                    candidate_claim_ids[sample] = therapeutic_claim_ids
                else:
                    deferred_candidate_claim_ids[sample] = therapeutic_claim_ids
    stage_plan.append({
        "stage": "therapeutic_evidence_retrieval",
        "scheduled": bool(candidate_claim_ids),
        "consumes_rag": bool(candidate_claim_ids),
        "candidate_count": len(candidate_claim_ids),
        "deferred_candidate_count": len(deferred_candidate_claim_ids),
        "deferred_until": "candidate_score_vs_literature_verdict_reaches_target_or_score_research_hits_a_genuine_hard_stop",
    })
    rag_execution_required = bool(rag_requested and candidate_claim_ids)
    if not rag_requested:
        skip_reason = "not_requested"
    elif cached_report_only:
        skip_reason = "cached_reused_mode"
    elif not broad_profile:
        skip_reason = "no_rag_consuming_stage_scheduled"
    elif deferred_candidate_claim_ids:
        skip_reason = "score_validation_pending"
    elif not candidate_claim_ids and skipped_hard_redflags:
        skip_reason = "hard_therapeutic_redflag"
    elif not candidate_claim_ids:
        skip_reason = "no_rag_consuming_stage_scheduled"
    else:
        skip_reason = None
    return {
        "schema_version": "2026-07-17.rag-execution-plan-v1",
        "execution_policy_schema_version": policy.schema_version,
        "rag_requested": rag_requested,
        "rag_enabled": bool(rag_requested and not cached_report_only),
        "rag_execution_required": rag_execution_required,
        "core_score_consistency_mode": not broad_profile,
        "core_mode_rag_model_calls": 0 if not rag_execution_required else None,
        "material_score_embedding_consumers": [],
        "rag_executed": False,
        "rag_consuming_stages": [
            stage["stage"] for stage in stage_plan if stage.get("consumes_rag") and stage.get("scheduled")
        ],
        "rag_skip_reason": skip_reason,
        "stages": stage_plan,
        "candidate_claim_ids": candidate_claim_ids,
        "deferred_candidate_claim_ids": deferred_candidate_claim_ids,
        "candidate_score_validation_states": candidate_score_validation_states,
        "hard_redflag_skipped_candidates": skipped_hard_redflags,
        "context_path": None,
        "lineage_path": None,
        "embedding_cache_reuse_policy": policy.embedding_cache_reuse_policy,
        "timing": {
            "chunk_preparation_seconds": 0.0,
            "embedding_cache_lookup_seconds": 0.0,
            "embedding_compute_seconds": 0.0,
            "embedding_mapping_seconds": 0.0,
        },
    }


def prepare_rag_execution_plan(args, score_files):
    """Build the complete RAG plan, then prepare a single shared index if needed."""
    plan = build_rag_execution_plan(args, score_files)
    if plan["rag_execution_required"]:
        evidence_audit.OUTPUTS_DIR = Path(args.outputs_dir)
        evidence_audit.EMBED_MODEL = args.embed_model
        evidence_audit.EMBED_MODEL_REVISION = getattr(
            args, "embedding_model_revision", evidence_audit.EMBED_MODEL_REVISION,
        )
        evidence_audit.EMBEDDING_BATCH_SIZE = max(
            1, int(getattr(args, "embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE) or 1),
        )
        evidence_audit.REBUILD_CACHE = bool(
            getattr(args, "rebuild_cache", False) or getattr(args, "force_full_cache_rebuild", False)
        )
        result = evidence_audit.prepare_global_rag_context(
            score_files,
            outputs_dir=Path(args.outputs_dir),
            candidate_claim_ids=plan["candidate_claim_ids"],
            include_manual_papers=not getattr(args, "ignore_manual_papers", False),
            embedding_batch_size=evidence_audit.EMBEDDING_BATCH_SIZE,
            model_revision=evidence_audit.EMBED_MODEL_REVISION,
            preserve_embedding_cache=(
                True
            ),
            reuse_embedding_cache=(
                execution_policy_for(args).embedding_cache_reuse_policy
                == "reuse_valid_keyed_vectors"
            ),
        )
        plan.update({
            "context_path": result.get("context_path"),
            "lineage_path": result.get("lineage_path"),
            "screening_path": result.get("screening_path"),
            "rag_executed": bool(result.get("rag_executed")),
            "rag_skip_reason": result.get("rag_skip_reason"),
            "timing": result.get("timing") or plan["timing"],
            "embedding_chunks": result.get("chunks", 0),
            "embedding_screened_out_chunks": result.get("screened_out_chunks", 0),
            "embedding_unique_texts": result.get("unique_texts", 0),
            "embedding_fresh_vectors": result.get("fresh_vectors", 0),
            "embedding_cache_vectors": result.get("cache_vectors", 0),
            "embedding_batch_size": result.get("embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE),
            "embedding_batch_count": result.get("embedding_batch_count", 0),
            "embedding_http_session_initializations": result.get("embedding_http_session_initializations", 0),
            "embedding_model_initialization_count": result.get("embedding_model_initialization_count"),
            "embedding_model_initialization_count_reason": result.get("embedding_model_initialization_count_reason"),
            "embedding_cache_reuse_policy": result.get("embedding_cache_reuse_policy"),
            "total_seconds": result.get("total_seconds", 0.0),
        })
    args._rag_execution_plan = plan
    return plan


def rag_timing_rows(plan):
    timing = plan.get("timing") or {}
    return [
        {
            "sample": None,
            "stage": stage,
            "seconds": float(timing.get(key) or 0.0),
            "skipped": not bool(plan.get("rag_execution_required")),
            "rag_execution_required": bool(plan.get("rag_execution_required")),
            "rag_executed": bool(plan.get("rag_executed")),
            "rag_skip_reason": plan.get("rag_skip_reason"),
        }
        for stage, key in (
            ("rag_chunk_preparation", "chunk_preparation_seconds"),
            ("rag_embedding_cache_lookup", "embedding_cache_lookup_seconds"),
            ("rag_embedding_compute", "embedding_compute_seconds"),
            ("rag_embedding_mapping", "embedding_mapping_seconds"),
        )
    ]


def write_pipeline_execution_context(args, outputs_dir: Path):
    policy = execution_policy_for(args)
    use_llm = bool(getattr(args, "use_llm_judge", False) or getattr(args, "use_qwen8_judge", False))
    llm_max = int(getattr(args, "max_llm_judgments_per_pair", 0) or 0)
    llm_budget_scope = "claim_and_pair"
    if getattr(args, "max_live_llm_calls_total", None) is not None:
        llm_max = int(getattr(args, "max_live_llm_calls_total") or 0)
        llm_budget_scope = "total"
    requested_precision_profile = getattr(args, "requested_precision_profile", getattr(args, "precision_profile", "standard"))
    literature_attempt_source = (
        "literature_90" if requested_precision_profile == "literature-90" else
        "force_literature_fetch" if getattr(args, "force_literature_fetch", False) else
        "optional_separator_fetch" if getattr(args, "include_optional_separator_evidence", False) else
        "ranking_critical_fetch" if getattr(args, "fetch_missing_ranking_critical", False) else
        None
    )
    rag_execution_plan = dict(getattr(args, "_rag_execution_plan", {}) or {})
    context = {
        "schema_version": "2026-07-18.pipeline-execution-context-v2",
        "run_id": getattr(args, "current_run_id", None),
        "scientific_run_context": dict(
            getattr(args, "scientific_run_context", {}) or {}
        ),
        "run_input_manifest": dict(
            getattr(args, "run_input_manifest", {}) or {}
        ),
        "audit_scope": (
            "genomic_safety_schema_parent_only"
            if getattr(args, "genomic_safety_only", False)
            else "all_schema_declared_score_parents"
        ),
        "genomic_safety_only": bool(
            getattr(args, "genomic_safety_only", False)
        ),
        "offline_screening_only": bool(
            getattr(args, "offline_screening_only", False)
        ),
        "lifecycle_literature_only": bool(
            getattr(args, "lifecycle_literature_only", False)
        ),
        "include_overall_phage_quality_view": bool(
            getattr(args, "include_overall_phage_quality_view", False)
        ),
        "ranking_assessment_executed": not bool(
            getattr(args, "genomic_safety_only", False)
        ),
        "execution_policy": policy.to_dict(),
        "resolved_research_resource_policy": dict(
            getattr(args, "resolved_resource_policy", resolved_research_resource_policy(args))
        ),
        "run_profile": policy.run_profile,
        "ranking_first": policy.ranking_first,
        "required_leaf_first": policy.required_leaf_first,
        "precision_profile": getattr(args, "precision_profile", "standard"),
        "requested_precision_profile": requested_precision_profile,
        "effective_precision_profile": getattr(
            args,
            "effective_precision_profile",
            "literature-90" if literature_attempt_source else requested_precision_profile,
        ),
        "literature_attempt_source": literature_attempt_source,
        "literature_90_attempt_source": literature_attempt_source,
        "attempt_literature_90_for_targetable_claims": bool(getattr(args, "attempt_literature_90_for_targetable_claims", False)),
        "speed_profile": getattr(args, "speed_profile", "standard"),
        "speed_debug_profile": bool(getattr(args, "speed_debug_profile", False)),
        "report_audience": policy.report_audience,
        "cached_report_only": policy.cached_report_only,
        "fetch_missing_ranking_critical": bool(getattr(args, "fetch_missing_ranking_critical", False)),
        "fetch_missing_ranking_critical_requested": bool(getattr(args, "fetch_missing_ranking_critical_requested", getattr(args, "fetch_missing_ranking_critical", False))),
        "ranking_critical_fetch_requested": bool(getattr(args, "fetch_missing_ranking_critical", False) or getattr(args, "full_clean_rebuild", False)),
        "optional_separator_fetch_requested": bool(getattr(args, "include_optional_separator_evidence", False)),
        "include_optional_separator_evidence": bool(getattr(args, "include_optional_separator_evidence", False)),
        "full_clean_fetch_requested": bool(getattr(args, "full_clean_rebuild", False)),
        "fresh_fetch_requested_by_cli": bool(
            getattr(args, "full_clean_rebuild_requested", False)
            or getattr(args, "fetch_missing_ranking_critical_requested", False)
            or getattr(args, "force_fetch", False)
        ),
        "full_clean_rebuild": bool(getattr(args, "full_clean_rebuild", False)),
        "full_clean_rebuild_requested": bool(getattr(args, "full_clean_rebuild_requested", getattr(args, "full_clean_rebuild", False))),
        "full_clean_rebuild_effective": bool(getattr(args, "full_clean_rebuild", False) and getattr(args, "force_audit", False) and getattr(args, "force_fetch", False)),
        "full_clean_rebuild_downgraded": bool(getattr(args, "full_clean_rebuild_requested", False) and not getattr(args, "full_clean_rebuild", False)),
        "full_clean_rebuild_downgrade_reason": None if getattr(args, "full_clean_rebuild", False) else ("not_requested" if not getattr(args, "full_clean_rebuild_requested", False) else "mode_conflict_or_parser_downgrade"),
        "use_existing_cache": bool(getattr(args, "use_existing_cache", False)),
        "no_global_cache_refresh": bool(getattr(args, "no_global_cache_refresh", False)),
        "cache_refresh_requested": bool(getattr(args, "rebuild_cache", False) or getattr(args, "force_full_cache_rebuild", False)),
        "literature_cache_refresh_requested": bool(getattr(args, "refresh_literature_cache", False)),
        "judge_cache_refresh_requested": bool(getattr(args, "refresh_llm_judge_cache", False)),
        "fresh_fetch_requested": bool(getattr(args, "full_clean_rebuild", False) or getattr(args, "fetch_missing_ranking_critical", False) or getattr(args, "force_fetch", False)),
        "llm_budget_enabled": use_llm and llm_max > 0,
        "llm_judge_requested": bool(use_llm or getattr(args, "llm_rejudge_ranking_finalists", False)),
        "llm_judge_enabled": use_llm,
        "llm_budget_max_calls": llm_max,
        "llm_max_calls_per_claim_or_category": llm_max,
        "llm_total_live_call_budget": llm_max if llm_budget_scope == "total" else None,
        "llm_budget_max_calls_per_claim": int(getattr(args, "max_llm_calls_per_claim", 0) or 0),
        "llm_budget_max_calls_per_pair": int(getattr(args, "max_llm_judgments_per_pair", 0) or 0),
        "llm_budget_scope": llm_budget_scope,
        "llm_rejudge_ranking_finalists": bool(getattr(args, "llm_rejudge_ranking_finalists", False)),
        "llm_rejudge_ranking_finalists_requested": bool(getattr(args, "llm_rejudge_ranking_finalists_requested", getattr(args, "llm_rejudge_ranking_finalists", False))),
        "judge_finalists_only": bool(getattr(args, "judge_finalists_only", True)),
        "allow_non_finalist_llm_debug_judging": bool(getattr(args, "allow_non_finalist_llm_debug_judging", False)),
        "llm_triage_enabled": bool(getattr(args, "llm_triage_enabled", False)),
        "llm_triage_disabled_reason": getattr(args, "llm_triage_disabled_reason", None),
        "max_llm_triage_calls_per_claim": int(getattr(args, "max_llm_triage_calls_per_claim", 1) or 0),
        "max_llm_triage_calls_total": int(getattr(args, "max_llm_triage_calls_total", 6) or 0),
        "llm_query_replanner_enabled": bool(getattr(args, "llm_query_replanner_enabled", False)),
        "max_llm_query_replans_per_claim": int(getattr(args, "max_llm_query_replans_per_claim", 1) or 0),
        "max_llm_query_replans_total": int(getattr(args, "max_llm_query_replans_total", 12) or 0),
        "enable_iterative_fetch": bool(getattr(args, "enable_iterative_fetch", False)),
        "iterative_fetch_enabled": bool(getattr(args, "enable_iterative_fetch", False)),
        "iterative_fetch_disabled_reason": getattr(args, "iterative_fetch_disabled_reason", None),
        "force_literature_fetch": bool(getattr(args, "force_literature_fetch", False)),
        "max_fetch_iterations_per_claim": getattr(args, "max_fetch_iterations_per_claim", None),
        "max_queries_per_iteration": getattr(args, "max_queries_per_iteration", None),
        "query_budget_definition": getattr(args, "query_budget_definition", "max_queries_per_iteration is total logical query pairs per claim per iteration; each pair permits up to two backend calls"),
        "max_backend_calls_per_logical_query": 2,
        "max_records_per_iteration": getattr(args, "max_records_per_iteration", None),
        "max_fulltexts_per_claim": getattr(args, "max_fulltexts_per_claim", None),
        "max_live_llm_per_claim": getattr(args, "max_live_llm_per_claim", None),
        "llm_category_budgets": {
            "global": getattr(args, "llm_judge_max_candidates", None),
            "safety": getattr(args, "llm_judge_max_candidates_safety", None),
            "pipeline": getattr(args, "llm_judge_max_candidates_pipeline", None),
            "host": getattr(args, "llm_judge_max_candidates_host", None),
            "therapy": getattr(args, "llm_judge_max_candidates_therapy", None),
            "ranking": getattr(args, "llm_judge_max_candidates_ranking", None),
            "contradiction": getattr(args, "llm_judge_max_candidates_contradiction", None),
        },
        "use_rag": bool(getattr(args, "use_rag", False)),
        "embedding_batch_size": int(getattr(args, "embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE) or 1),
        "embedding_model_revision": getattr(args, "embedding_model_revision", evidence_audit.EMBED_MODEL_REVISION),
        "rag_execution": rag_execution_plan or {
            "rag_requested": bool(getattr(args, "use_rag", False)),
            "rag_enabled": bool(getattr(args, "use_rag", False)),
            "rag_execution_required": False,
            "rag_executed": False,
            "rag_consuming_stages": [],
            "rag_skip_reason": "execution_plan_not_built",
        },
        "llm_timeout_budget": int(getattr(args, "max_llm_timeouts_per_run", 0) or 0),
        "llm_disable_after_timeout_rate": float(getattr(args, "disable_live_llm_after_timeout_rate", 0.5) or 0.0),
        "literature_target_confidence": float(getattr(args, "literature_target_confidence", getattr(args, "customer_grade_target_confidence", 0.90)) or 0.90),
        "max_literature_escalation_queries_per_claim": getattr(args, "max_literature_escalation_queries_per_claim", None),
        "max_literature_escalation_records_per_claim": getattr(args, "max_literature_escalation_records_per_claim", None),
        "max_fulltext_per_claim": getattr(args, "max_fulltext_per_claim", None),
        "max_llm_finalists_per_claim": getattr(args, "max_llm_finalists_per_claim", None),
        "max_backend_queries_per_claim": getattr(args, "max_backend_queries_per_claim", None),
        "max_backend_queries_per_candidate": getattr(args, "max_backend_queries_per_candidate", None),
        "max_backend_queries_total": getattr(args, "max_backend_queries_total", None),
        "max_seconds_per_candidate": getattr(args, "max_seconds_per_candidate", None),
        "max_queries_per_candidate": getattr(args, "max_queries_per_candidate", None),
        "max_records_per_candidate": getattr(args, "max_records_per_candidate", None),
        "pairwise_scheduling": getattr(args, "pairwise_scheduling", "ranking-critical"),
        "max_pairs_to_audit": getattr(args, "max_pairs_to_audit", None),
        "evidence_revalidation_mode": "deterministic_cached_revalidation",
        "cached_evidence_deterministically_revalidated": True,
        "verify_audit_integrity": bool(getattr(args, "verify_audit_integrity", False)),
        "strict_audit_integrity": bool(getattr(args, "strict_audit_integrity", False)),
    }
    path = outputs_dir / "pipeline_execution_context.json"
    path.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_audit_integrity_phase(args):
    outputs_dir = Path(args.outputs_dir)
    if not getattr(args, "verify_audit_integrity", False) and not getattr(args, "strict_audit_integrity", False):
        return {
            "skipped": True,
            "reason": "audit integrity verification was not requested",
        }
    report_json = outputs_dir / "ranking_validation_report.json"
    markdown = outputs_dir / "ranking_validation_report_full.md"
    if not markdown.exists():
        markdown = outputs_dir / "ranking_validation_report.md"
    artifacts_dir = outputs_dir / "audit_integrity_artifacts"
    strict_requested = bool(getattr(args, "strict_audit_integrity", False))
    try:
        errors = verify_audit_integrity.verify(
            report_json,
            markdown,
            artifacts_dir,
            strict=strict_requested,
        )
    except verify_audit_integrity.AuditIntegrityError as exc:
        errors = [line for line in str(exc).splitlines() if line.strip()]
    return {
        "skipped": False,
        "strict": strict_requested,
        "strict_requested": strict_requested,
        "strict_executed": strict_requested,
        "strict_passed": bool(strict_requested and not errors),
        "passed": not errors,
        "error_count": len(errors),
        "errors": errors,
        "artifacts_dir": str(artifacts_dir),
    }


def write_verification_sidecar(
    outputs_dir: Path,
    verification: dict,
    *,
    report_generation_count: int,
    verifier_count: int,
    output_paths=None,
):
    """Record verifier outcome without mutating or regenerating canonical output."""
    outputs_dir = Path(outputs_dir)
    report_json = outputs_dir / "ranking_validation_report.json"
    markdown = outputs_dir / "ranking_validation_report.md"
    full_markdown = outputs_dir / "ranking_validation_report_full.md"
    output_paths = output_paths or {}
    canonical_errors = list(dict.fromkeys(
        str(error) for error in verification.get("errors") or [] if error
    ))
    passed = bool(verification.get("passed")) and not canonical_errors
    payload = {
        "schema_version": "2026-07-21.single-pass-verification-v1",
        "generated_at_utc": utc_now(),
        "passed": passed,
        "strict": bool(verification.get("strict")),
        "strict_requested": bool(verification.get("strict_requested", verification.get("strict"))),
        "strict_executed": bool(verification.get("strict_executed", verification.get("strict"))),
        "strict_passed": bool(
            verification.get("strict_passed")
            if verification.get("strict_passed") is not None
            else verification.get("strict") and verification.get("passed")
        ) and not canonical_errors,
        "skipped": bool(verification.get("skipped")),
        "error_count": len(canonical_errors),
        "errors": canonical_errors,
        "scientific_verifier_errors": list(dict.fromkeys(
            str(error) for error in
            verification.get("scientific_verifier_errors") or [] if error
        )),
        "finalization_verifier_errors": list(dict.fromkeys(
            str(error) for error in
            verification.get("finalization_verifier_errors") or [] if error
        )),
        "report_json": str(output_paths.get("json") or report_json),
        "report_json_sha256": sha256_file(report_json) if report_json.exists() else None,
        "report_markdown": str(output_paths.get("concise_markdown") or markdown),
        "report_markdown_sha256": sha256_file(markdown) if markdown.exists() else None,
        "report_full_markdown": str(output_paths.get("full_markdown") or full_markdown),
        "report_full_markdown_sha256": (
            sha256_file(full_markdown) if full_markdown.exists() else None
        ),
        "report_generation_count": int(report_generation_count),
        "verifier_count": int(verifier_count),
        "canonical_report_regenerated_after_verification": False,
    }
    path = outputs_dir / "audit_integrity_verification.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**payload, "path": str(path)}


def _atomic_write_json(path: Path, payload: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_project_file(source: Path, destination: Path):
    """Atomically project an immutable artifact without duplicating its bytes."""
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        try:
            os.link(source, temporary)
            strategy = "hardlink"
        except OSError:
            shutil.copy2(source, temporary)
            strategy = "copy_cross_filesystem_fallback"
        os.replace(temporary, destination)
        return strategy
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_project_tree(source: Path, destination: Path):
    """Project a directory tree while sharing bytes on the normal same-FS path."""
    source = Path(source)
    destination = Path(destination)
    strategies = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        projected = destination / relative
        if path.is_dir():
            projected.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            strategies.append(_atomic_project_file(path, projected))
    return strategies


def final_report_paths(layout: OutputLayout):
    return {
        "json": layout.reports / "ranking_validation_report.json",
        "concise_markdown": layout.reports / "ranking_validation_report.md",
        "full_markdown": layout.reports / "ranking_validation_report_full.md",
        "completion": layout.reports / "run_completion.json",
        "terminal_summary": layout.reports / "terminal_summary.json",
        "verification": layout.verification / "audit_integrity_verification.json",
        "canonical_state": layout.traces / "audit_integrity" / "canonical_run_state.json",
        "artifact_manifest": layout.traces / "audit_integrity" / "audit_manifest.json",
    }


def update_latest_projection(layout: OutputLayout, completion: dict):
    paths = final_report_paths(layout)
    layout.latest_draft.mkdir(parents=True, exist_ok=True)
    for name, source in (
        ("ranking_validation_report.json", paths["json"]),
        ("ranking_validation_report.md", paths["concise_markdown"]),
        ("ranking_validation_report_full.md", paths["full_markdown"]),
        ("run_completion.json", paths["completion"]),
        ("terminal_summary.json", paths["terminal_summary"]),
    ):
        if source.exists():
            _atomic_project_file(source, layout.latest_draft / name)
    reusable_workspace = layout.evidence / "execution_workspace"
    pointer = {
        "run_id": layout.run_id,
        "run_directory": str(layout.run_dir),
        "workspace": str(
            reusable_workspace if reusable_workspace.exists() else layout.workspace
        ),
        "reports": {key: str(value) for key, value in paths.items()},
        "client_publishable": bool(completion.get("client_publishable")),
        "strict_verification_passed": bool(completion.get("strict_verification_passed")),
        "updated_at_utc": utc_now(),
    }
    _atomic_write_json(layout.latest_draft / "run_pointer.json", pointer)

    published = False
    if completion.get("client_publishable") and completion.get("strict_verification_passed"):
        layout.latest_published.mkdir(parents=True, exist_ok=True)
        for name, source in (
            ("ranking_validation_report.json", paths["json"]),
            ("ranking_validation_report.md", paths["concise_markdown"]),
            ("ranking_validation_report_full.md", paths["full_markdown"]),
            ("run_completion.json", paths["completion"]),
            ("terminal_summary.json", paths["terminal_summary"]),
        ):
            _atomic_project_file(source, layout.latest_published / name)
        _atomic_write_json(layout.latest_published / "run_pointer.json", pointer)
        published = True
    return {
        "latest_draft": str(layout.latest_draft),
        "latest_published": str(layout.latest_published) if published else None,
        "published": published,
        "nonpublication_reason": (
            None if published else
            "strict verification did not pass" if not completion.get("strict_verification_passed") else
            "scientific validation is incomplete or client publication blockers remain"
        ),
    }


def project_run_artifacts(layout: OutputLayout, completion: dict):
    """Project a finalized flat workspace into the immutable run structure."""
    if not layout.structured:
        return {
            "run_directory": str(layout.run_dir),
            "latest_draft": str(layout.latest_draft),
            "latest_published": None,
            "published": False,
            "nonpublication_reason": "legacy_flat_output_mode",
        }
    paths = final_report_paths(layout)
    staged_report = load_json_file(
        layout.workspace / "ranking_validation_report.json"
    ) or {}
    description_states = staged_report.get("final_short_descriptions") or {}
    for destination in (
        layout.reports, layout.candidates, layout.evidence,
        layout.traces, layout.verification, layout.logs,
    ):
        destination.mkdir(parents=True, exist_ok=True)
    projection_strategies = []
    for name, destination in (
        ("ranking_validation_report.json", paths["json"]),
        ("ranking_validation_report.md", paths["concise_markdown"]),
        ("ranking_validation_report_full.md", paths["full_markdown"]),
        ("run_completion.json", paths["completion"]),
        ("terminal_summary.json", paths["terminal_summary"]),
    ):
        source = layout.workspace / name
        if source.exists():
            projection_strategies.append(_atomic_project_file(source, destination))

    for source in layout.workspace.glob("*_evidence_audit_backend.json"):
        candidate = source.name.removesuffix("_evidence_audit_backend.json")
        destination = layout.candidates / candidate
        destination.mkdir(parents=True, exist_ok=True)
        projection_strategies.append(
            _atomic_project_file(source, destination / "evidence_audit.json")
        )
        for suffix, target in (
            ("_evidence_audit.md", "evidence_audit.md"),
            ("_short_description.txt", "short_description.txt"),
            ("_run_manifest.json", "run_manifest.json"),
        ):
            if (
                target == "short_description.txt"
                and (
                    description_states.get(candidate) or {}
                ).get("publication_state") == "invalid_draft"
            ):
                # The warning-marked file under reports/invalid_drafts is the
                # canonical projection.  Do not also publish the pre-verifier
                # candidate summary as if it were a valid final description.
                continue
            companion = layout.workspace / f"{candidate}{suffix}"
            if companion.exists():
                projection_strategies.append(
                    _atomic_project_file(companion, destination / target)
                )

    artifacts = layout.workspace / "audit_integrity_artifacts"
    if artifacts.exists():
        # Finalization can be retried after a verifier repair.  A directory
        # os.replace cannot replace the prior non-empty projection on macOS.
        # Project each immutable file atomically, then unlink only the staging
        # tree; this preserves unique diagnostics and avoids a second byte
        # owner through same-filesystem hardlinks.
        projection_strategies.extend(
            _atomic_project_tree(
                artifacts, layout.traces / "audit_integrity"
            )
        )
        shutil.rmtree(artifacts)
    invalid_drafts = layout.workspace / "invalid_drafts"
    if invalid_drafts.exists():
        # The standalone verifier resolves artifact://run/invalid_drafts
        # relative to the report directory. Keep that projection after the
        # staging workspace moves to evidence/execution_workspace, but share
        # the immutable bytes instead of retaining a second physical copy.
        projection_strategies.extend(
            _atomic_project_tree(
                invalid_drafts,
                layout.reports / "invalid_drafts",
            )
        )
    for name in (
        "evidence_need_plan.json", "fetch_attempt_manifest.json",
        "database_attempts.jsonl", "query_budget_accounting.json",
        "screening_capabilities.json",
    ):
        source = layout.workspace / name
        if source.exists():
            projection_strategies.append(
                _atomic_project_file(source, layout.traces / name)
            )
    for name in (
        "evidence_pipeline_run.json", "pipeline_timing_report.json",
        "pipeline_execution_context.json",
    ):
        source = layout.workspace / name
        if source.exists():
            projection_strategies.append(
                _atomic_project_file(source, layout.logs / name)
            )
    # Targeted retrieval and screening metadata have one durable owner:
    # evidence/execution_workspace.  Canonical action records are rebased to
    # that owner before projection, so additional evidence/<name> convenience
    # trees would only duplicate raw scientific output.
    sidecar = layout.workspace / "audit_integrity_verification.json"
    if sidecar.exists():
        projection_strategies.append(
            _atomic_project_file(sidecar, paths["verification"])
        )

    temporary_preserved = not bool(completion.get("strict_verification_passed"))
    reusable_workspace = layout.evidence / "execution_workspace"
    if not temporary_preserved and layout.workspace.exists():
        # Canonical reports already have immutable owners under reports/.
        # Unlink their staging hardlinks before retaining the reusable raw
        # execution workspace, so a successful run has one report owner
        # rather than reports/ plus a misleading temporary copy.
        for name in (
            "ranking_validation_report.json",
            "ranking_validation_report.md",
            "ranking_validation_report_full.md",
            "run_completion.json",
            "terminal_summary.json",
        ):
            staged = layout.workspace / name
            if staged.exists():
                staged.unlink()
        # These report-derived artifacts have canonical owners inside the
        # integrity trace.  Older writers also left independently serialized
        # top-level copies in the execution workspace.  Drop only copies
        # proven byte-identical to their final trace owner.
        for name in (
            "runtime_profile.json",
            "document_hash_index.json",
            "text_extraction_cache.json",
            "ranking_quality_metrics.json",
            "confidence_calibration.json",
            "adaptive_evidence_allocation.json",
            "evidence_gain_by_round.json",
        ):
            staged = layout.workspace / name
            projected = layout.traces / "audit_integrity" / name
            if (
                staged.exists() and projected.exists()
                and staged.stat().st_size == projected.stat().st_size
                and sha256_file(staged) == sha256_file(projected)
            ):
                staged.unlink()
        os.replace(layout.workspace, reusable_workspace)

    staging_duplicate_measurement = {
        "files_compared": 0,
        "byte_identical_projection_pairs": 0,
        "hardlinked_projection_pairs": 0,
        "redundant_physical_bytes": 0,
        "measurement_scope": "execution_workspace_vs_final_projection",
    }
    if reusable_workspace.exists():
        projected_by_size = {}
        for projection_root in (
            layout.reports, layout.candidates, layout.traces,
            layout.logs, layout.verification,
        ):
            for path in projection_root.rglob("*"):
                if path.is_file():
                    projected_by_size.setdefault(path.stat().st_size, []).append(path)
        for staged in reusable_workspace.rglob("*"):
            if not staged.is_file():
                continue
            matches = projected_by_size.get(staged.stat().st_size) or []
            if not matches:
                continue
            staging_duplicate_measurement["files_compared"] += 1
            staged_hash = sha256_file(staged)
            for projected in matches:
                if sha256_file(projected) != staged_hash:
                    continue
                staging_duplicate_measurement[
                    "byte_identical_projection_pairs"
                ] += 1
                same_inode = (
                    staged.stat().st_dev == projected.stat().st_dev
                    and staged.stat().st_ino == projected.stat().st_ino
                )
                if same_inode:
                    staging_duplicate_measurement[
                        "hardlinked_projection_pairs"
                    ] += 1
                else:
                    staging_duplicate_measurement[
                        "redundant_physical_bytes"
                    ] += staged.stat().st_size
                break

    layout_manifest = {
        "schema_version": "2026-07-26.output-layout-v1",
        "run_id": layout.run_id,
        "immutable_run_directory": str(layout.run_dir),
        "temporary_workspace": (
            str(layout.workspace) if temporary_preserved else None
        ),
        "temporary_preserved_for_failed_run_diagnosis": temporary_preserved,
        "reusable_execution_workspace": (
            str(reusable_workspace) if reusable_workspace.exists() else None
        ),
        "reports": {key: str(value) for key, value in paths.items()},
        "cache_root": str(layout.cache_root),
        "cache_root_explicitly_external": not (
            layout.cache_root == layout.root / "cache"
        ),
        "file_projection_strategies": sorted(set(projection_strategies)),
        "byte_identical_staging_copies_retained": (
            "copy_cross_filesystem_fallback" in projection_strategies
        ),
        "targeted_metadata_owner": str(reusable_workspace),
        "canonical_report_owner": str(layout.reports),
        "successful_staging_report_copies_removed": (
            not temporary_preserved
        ),
        "staging_duplicate_measurement": staging_duplicate_measurement,
        "all_generated_artifacts_beneath_outputs_or_cache_root": True,
    }
    _atomic_write_json(layout.run_dir / "run_layout.json", layout_manifest)
    projection = update_latest_projection(layout, completion)
    return {"run_directory": str(layout.run_dir), **projection}


def sync_honesty_operation_status(markdown_text: str, operation_ledger: dict):
    status = compare_scores.honesty_operation_status(operation_ledger)
    replacements = {
        "Executed": status["executed"],
        "Requested but not executed": status["requested_not_executed"],
        "Failed operations": status["failed"],
        "Requested targets not achieved": status["targets_not_achieved"],
    }
    text = markdown_text
    for label, value in replacements.items():
        text = re.sub(
            rf"^- \*\*{re.escape(label)}:\*\*.*$",
            lambda _match, label=label, value=value: f"- **{label}:** {value}.",
            text,
            flags=re.MULTILINE,
        )
    llm_line = f"- **LLM use:** {status['llm_text']}" if status.get("llm_text") else None
    if re.search(r"^- \*\*LLM use:\*\*.*$", text, flags=re.MULTILINE):
        text = re.sub(
            r"^- \*\*LLM use:\*\*.*$",
            lambda _match: llm_line or "",
            text,
            flags=re.MULTILINE,
        )
    elif llm_line:
        text = re.sub(
            r"(^- \*\*Requested but not executed:\*\*.*$)",
            lambda match: match.group(1) + "\n" + llm_line,
            text,
            count=1,
            flags=re.MULTILINE,
        )
    return text


def write_report_verification_status(outputs_dir: Path, validated: bool, errors: list, strict: bool):
    report_json = outputs_dir / "ranking_validation_report.json"
    markdown = outputs_dir / "ranking_validation_report.md"
    manifest_path = outputs_dir / "audit_integrity_artifacts" / "audit_manifest.json"
    operation_path = outputs_dir / "audit_integrity_artifacts" / "operation_execution_ledger.json"
    operation_ledger = {}
    if report_json.exists():
        report = json.loads(report_json.read_text(encoding="utf-8"))
        pipeline_run = {}
        pipeline_run_path = outputs_dir / "evidence_pipeline_run.json"
        if pipeline_run_path.exists():
            try:
                pipeline_run = json.loads(pipeline_run_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pipeline_run = {}
        current_run_id = pipeline_run.get("run_id") or report.get("current_run_id")
        report["current_run_id"] = current_run_id
        structural_valid = bool(validated and strict)
        # Missing eligibility metadata is never permission to publish.  Real
        # report generation always writes this explicit flag; defaulting an
        # incomplete/legacy draft to false keeps failed verification states
        # conservative while preserving the independent report-generation
        # ledger semantics for fully described reports.
        publication_eligible = bool(
            report.get(
                "publication_eligible_pending_strict_verification"
            )
        )
        client_publishable = bool(structural_valid and publication_eligible)
        report["client_publishable"] = client_publishable
        report["current_run_valid"] = structural_valid
        report["current_run_errors"] = [] if validated else list(errors or [])
        report["current_run_error_count"] = 0 if validated else len(errors or [])
        report["last_valid_run_id"] = current_run_id if structural_valid and client_publishable else report.get("last_valid_run_id")
        report["last_valid_generated_at"] = report.get("generated_at_utc") if structural_valid and client_publishable else report.get("last_valid_generated_at")
        report["integrity_valid"] = structural_valid
        report["report_validated_by_strict_verifier"] = structural_valid
        report["report_valid"] = structural_valid
        report["strict_verification_requested"] = bool(strict)
        report["strict_verification_executed"] = True
        report["strict_verification_passed"] = structural_valid
        report["publication_state"] = (
            "customer_ready" if structural_valid and client_publishable else
            "structurally_valid_draft" if structural_valid else
            "invalid_draft"
        )
        # Audience describes the requested projection, while publication_state
        # and client_ready describe whether that projection may be published.
        # A structurally valid but scientifically incomplete client audit is a
        # client-shaped draft, not a competing developer-audience report.
        report["report_audience"] = (
            report.get("requested_report_audience")
            or report.get("report_audience")
        )
        report["client_ready"] = bool(structural_valid and client_publishable)
        report["verifier_errors"] = [] if validated else list(errors or [])
        operation_ledger = report.get("operation_execution_ledger") or {}
        operations = operation_ledger.get("operations") or []
        for row in operations:
            if row.get("operation_id") == "strict_verification":
                verification_succeeded = bool(validated)
                verification_target = bool(validated and strict)
                row.update({
                    "requested": True,
                    "planned": True,
                    "executed": True,
                    "succeeded": verification_succeeded,
                    "achieved_target": verification_target,
                    "execution_completed": True,
                    "execution_error": not verification_succeeded,
                    "objective_achieved": verification_target,
                    "usable_output_created": verification_target,
                    "skipped_reason": None,
                    "failure_reason": None if validated else "; ".join(errors or ["strict verification failed"]),
                    "actuals": {"strict_requested": bool(strict), "error_count": 0 if validated else len(errors or [])},
                })
            elif row.get("operation_id") == "report_generation":
                # Report generation and strict verification are separate
                # operations.  A completed customer-eligible report remains a
                # completed generation even if a later verification rejects
                # it; otherwise the verifier contradicts its own status write.
                row.update({
                    "achieved_target": True,
                    "execution_completed": True,
                    "execution_error": False,
                    "objective_achieved": True,
                    "usable_output_created": True,
                    "target_kind": "infrastructure",
                    "intended_artifact_produced": True,
                    "scientific_target_achieved": bool(
                        report.get("scientific_validation_complete")
                    ),
                    "client_publication_achieved": bool(
                        structural_valid and client_publishable
                    ),
                })
                row.setdefault("actuals", {}).update({
                    "intended_report_artifacts_created": True,
                    "scientific_target_achieved": bool(
                        report.get("scientific_validation_complete")
                    ),
                    "client_publication_achieved": bool(
                        structural_valid and client_publishable
                    ),
                    "report_valid": structural_valid,
                    "client_ready": bool(structural_valid and client_publishable),
                })
        if structural_valid:
            # The first compare pass may only create invalid drafts because
            # strict verification has not completed yet.  Regenerate the
            # descriptions from this finalized report once the gate passes,
            # also for structurally valid drafts (otherwise they keep a false
            # "failed strict verification" warning), then hash below.
            report["final_short_descriptions"] = compare_scores.write_final_short_descriptions(
                report,
                outputs_dir,
            )
        report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if operation_ledger:
            operation_path.write_text(json.dumps(operation_ledger, indent=2, ensure_ascii=False), encoding="utf-8")
        if report.get("canonical_state_hash"):
            # Updating the operation status must not strip the canonical
            # identity envelope that was stamped during compare generation.
            compare_scores.apply_canonical_run_state_metadata(
                outputs_dir,
                finalized_at_utc=report.get("finalized_at_utc"),
            )
    if markdown.exists():
        text = markdown.read_text(encoding="utf-8")
        if operation_ledger:
            text = sync_honesty_operation_status(text, operation_ledger)
        text = re.sub(
            r"^> Strict audit integrity verification (?:passed|failed)[^\n]*\n\n",
            "",
            text,
        )
        marker = (
            "> Strict audit integrity verification passed; this report is marked valid for the audited scope.\n\n"
            if structural_valid and client_publishable else
            "> Strict audit integrity verification passed, but required external score validation is incomplete or inconclusive; this is a structurally valid draft and is not client-publishable.\n\n"
            if structural_valid else
            "> Strict audit integrity verification failed; this report is invalid and not client-ready. "
            "Use JSON verifier_errors and the last-valid snapshot before relying on it.\n\n"
        )
        markdown.write_text(marker + text, encoding="utf-8")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["report_json_hash"] = sha256_file(report_json)
        manifest["markdown_hash"] = sha256_file(markdown)
        manifest["report_validated_by_strict_verifier"] = bool(validated and strict)
        manifest["verifier_error_count"] = 0 if validated else len(errors or [])
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "report_json": str(report_json),
        "markdown": str(markdown),
        "validated": bool(validated and strict),
        "error_count": 0 if validated else len(errors or []),
    }


def rebase_workspace_path_value(value, staging_workspace: Path, reusable_workspace: Path):
    staging = str(Path(staging_workspace))
    reusable = str(Path(reusable_workspace))
    if isinstance(value, dict):
        return {
            key: rebase_workspace_path_value(child, staging_workspace, reusable_workspace)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            rebase_workspace_path_value(child, staging_workspace, reusable_workspace)
            for child in value
        ]
    if isinstance(value, str):
        value = value.replace(staging, reusable)
        # Bounded subprocess stderr is retained for diagnostics and may begin
        # midway through an absolute path after tail truncation.  Such a
        # fragment cannot be rebased exactly, but it also must not publish a
        # run-local temporary path as durable provenance.
        if "/temporary/" in value:
            value = re.sub(
                r"\S*/runs/[^/\s]+/temporary/\S+",
                "[transient-execution-path-redacted]",
                value,
            )
        return value
    return value


def rebase_workspace_artifact_paths(staging_workspace: Path, reusable_workspace: Path):
    """Replace transient staging paths before canonical artifacts are frozen."""
    staging_workspace = Path(staging_workspace)
    reusable_workspace = Path(reusable_workspace)
    if staging_workspace.resolve() == reusable_workspace.resolve():
        return
    staging_text = str(staging_workspace)
    reusable_text = str(reusable_workspace)
    for path in sorted(staging_workspace.rglob("*.json")):
        payload = load_json_file(path)
        if payload is None:
            continue
        rebased = rebase_workspace_path_value(
            payload,
            staging_workspace,
            reusable_workspace,
        )
        if rebased != payload:
            path.write_text(json.dumps(rebased, indent=2, ensure_ascii=False), encoding="utf-8")
    for path in sorted(staging_workspace.rglob("*.jsonl")):
        lines = []
        changed = False
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                lines.append(line)
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue
            rebased = rebase_workspace_path_value(
                payload,
                staging_workspace,
                reusable_workspace,
            )
            changed = changed or rebased != payload
            lines.append(json.dumps(rebased, ensure_ascii=False))
        if changed:
            path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    for pattern in ("*.md", "*.txt"):
        for path in sorted(staging_workspace.rglob(pattern)):
            text = path.read_text(encoding="utf-8")
            rebased = text.replace(staging_text + os.sep, reusable_text + os.sep)
            if rebased != text:
                path.write_text(rebased, encoding="utf-8")


def finalize_canonical_outputs(
    layout: OutputLayout,
    summary: dict,
    verification: dict,
    completion: dict,
    *,
    finalized_at_utc: str,
):
    """Single owner for final report state, renderings, hashes, and projections."""
    workspace = layout.workspace
    reusable_workspace = (
        layout.evidence / "execution_workspace"
        if layout.structured else workspace
    )
    if layout.structured:
        rebase_workspace_artifact_paths(workspace, reusable_workspace)
        summary = rebase_workspace_path_value(summary, workspace, reusable_workspace)
        verification = rebase_workspace_path_value(
            verification,
            workspace,
            reusable_workspace,
        )
        completion = rebase_workspace_path_value(
            completion,
            workspace,
            reusable_workspace,
        )
    strict_requested = bool(verification.get("strict_requested", verification.get("strict")))
    strict_executed = bool(verification.get("strict_executed", strict_requested))
    strict_passed = bool(verification.get("strict_passed", strict_requested and verification.get("passed")))
    output_paths = final_report_paths(layout)
    publication_eligible = bool(
        completion.get("publication_eligible_pending_strict_verification")
    )
    publishable = bool(publication_eligible and strict_passed)
    completion.update({
        "strict_verification_requested": strict_requested,
        "strict_verification_executed": strict_executed,
        "strict_verification_passed": strict_passed,
        "integrity_valid": strict_passed,
        "scientifically_eligible_for_client_report": bool(
            completion.get("scientifically_eligible_for_client_report")
        ),
        "publication_eligible_pending_strict_verification": (
            publication_eligible
        ),
        "client_publishable": publishable,
        "exit_status": 0 if publishable and completion.get("audit_complete") else 2 if strict_passed else 1,
        "persistent_run_directory": str(layout.run_dir),
        "report": str(output_paths["json"]),
        "json_report": str(output_paths["json"]),
        "concise_markdown_report": str(output_paths["concise_markdown"]),
        "full_markdown_report": str(output_paths["full_markdown"]),
        "latest_draft": str(layout.latest_draft),
        "published_report": (
            str(layout.latest_published / "ranking_validation_report.md")
            if publishable else None
        ),
        "canonical_state": str(output_paths["canonical_state"]),
        "artifact_manifest": str(output_paths["artifact_manifest"]),
        "cache_root": str(layout.cache_root),
        "cache_reuse_status": summary.get("cache_reuse_status") or {},
    })

    write_report_verification_status(
        workspace,
        bool(verification.get("passed")),
        verification.get("errors") or [],
        strict_requested,
    )
    report_path = workspace / "ranking_validation_report.json"
    report = load_json_file(report_path) or {}
    if not isinstance(report.get("ranked_phages"), list):
        semantic_errors = [
            "comparison did not produce ranking_validation_report.json with ranked_phages",
        ]
        completion.update({
            "integrity_valid": False,
            "client_publishable": False,
            "strict_verification_passed": False,
            "exit_status": 1,
            "finalization_errors": semantic_errors,
            "published_report": None,
        })
        write_run_completion(workspace, completion)
        sidecar = write_verification_sidecar(
            workspace,
            {
                **verification,
                "passed": False,
                "strict_passed": False,
                "errors": semantic_errors,
            },
            report_generation_count=int(summary.get("report_generation_count") or 0),
            verifier_count=int(summary.get("verifier_count") or 0),
            output_paths=output_paths,
        )
        projection = project_run_artifacts(layout, completion)
        return completion, projection, sidecar, semantic_errors
    report.update({
        "run_id": layout.run_id,
        "current_run_id": layout.run_id,
        "strict_verification_requested": strict_requested,
        "strict_verification_executed": strict_executed,
        "strict_verification_passed": strict_passed,
        "report_validated_by_strict_verifier": strict_passed,
        "report_valid": strict_passed,
        "integrity_valid": strict_passed,
        "runtime_seconds": completion.get("runtime_seconds"),
        "exit_status": completion.get("exit_status"),
        "publication_state": (
            "customer_ready" if publishable else
            "structurally_valid_draft" if strict_passed else
            "invalid_draft"
        ),
        "client_publishable": publishable,
        "canonical_state_path": str(output_paths["canonical_state"]),
        "artifact_manifest": str(output_paths["artifact_manifest"]),
        "output_paths": {
            key: str(value) for key, value in output_paths.items()
        },
        "latest_draft": str(layout.latest_draft),
        "latest_published": (
            str(layout.latest_published) if publishable else None
        ),
        "nonpublication_reason": (
            None if publishable else
            "strict verification not requested" if not strict_requested else
            "strict verification failed" if not strict_passed else
            "scientific validation is incomplete or material claims remain unresolved"
        ),
    })
    source_of_truth = report.get("machine_readable_source_of_truth") or {}
    source_of_truth.update({
        "json_report": str(output_paths["json"]),
        "concise_markdown": str(output_paths["concise_markdown"]),
        "full_markdown": str(output_paths["full_markdown"]),
        "terminal_summary": str(output_paths["terminal_summary"]),
        "verification_sidecar": str(output_paths["verification"]),
        "run_completion": str(output_paths["completion"]),
        "canonical_run_state": str(output_paths["canonical_state"]),
        "artifact_manifest": str(output_paths["artifact_manifest"]),
    })
    report["machine_readable_source_of_truth"] = source_of_truth
    report["verification_result_owner"] = {
        "artifact": str(output_paths["verification"]),
        "authoritative": True,
        "owns": [
            "scientific_verifier_errors",
            "finalization_verifier_errors",
            "errors",
            "error_count",
            "passed",
            "strict_passed",
            "report_hashes",
            "verification_timestamp",
        ],
    }
    if layout.structured:
        for candidate, descriptor in (
            report.get("final_short_descriptions") or {}
        ).items():
            if not isinstance(descriptor, dict):
                continue
            safe_candidate = (
                re.sub(r"[^A-Za-z0-9_.-]+", "_", str(candidate)).strip("_")
                or "candidate"
            )
            if descriptor.get("publication_state") == "invalid_draft":
                descriptor["path"] = (
                    "artifact://run/reports/invalid_drafts/"
                    f"{safe_candidate}_short_description.txt"
                )
            else:
                descriptor["path"] = (
                    "artifact://run/candidates/"
                    f"{safe_candidate}/short_description.txt"
                )
    if report.get("requested_report_audience") == "client":
        # Finalization adds immutable-run projections after compare_scores has
        # already sanitized its staging report. Sanitize this final writer too
        # so the frozen client JSON cannot regain local filesystem paths.
        report = compare_scores.sanitize_client_report_paths(
            report,
            layout.run_dir if layout.structured else workspace,
        )
        if layout.structured:
            report["latest_draft"] = "artifact://output/latest/draft"
            report["latest_published"] = (
                "artifact://output/latest/published" if publishable else None
            )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    concise = workspace / "ranking_validation_report.md"
    full = workspace / "ranking_validation_report_full.md"
    compare_scores.write_markdown_report(concise, report, report_detail="summary")
    compare_scores.write_markdown_report(full, report, report_detail="full")
    completion = write_terminal_summary_artifact(
        workspace, report, completion
    )
    (workspace / "run_completion.json").write_text(
        json.dumps(completion, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    compare_scores.apply_canonical_run_state_metadata(
        workspace,
        final=report,
        finalized_at_utc=finalized_at_utc,
    )
    report = load_json_file(report_path) or report
    completion = load_json_file(workspace / "run_completion.json") or completion
    completion = write_terminal_summary_artifact(
        workspace, report, completion
    )
    completion["artifact_hashes"] = {
        "report_json": sha256_file(report_path),
        "markdown": sha256_file(full),
        "concise_markdown": sha256_file(concise),
        "full_markdown": sha256_file(full),
        "terminal_summary": sha256_file(
            workspace / "terminal_summary.json"
        ),
    }
    (workspace / "run_completion.json").write_text(
        json.dumps(completion, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    sidecar = write_verification_sidecar(
        workspace,
        {
            **verification,
            "scientific_verifier_errors": list(
                verification.get("errors") or []
            ),
            "finalization_verifier_errors": [],
        },
        report_generation_count=int(summary.get("report_generation_count") or 0),
        verifier_count=int(summary.get("verifier_count") or 0),
        output_paths=output_paths,
    )
    completion = load_json_file(workspace / "run_completion.json") or completion
    sidecar = load_json_file(workspace / "audit_integrity_verification.json") or sidecar
    sidecar["path"] = str(workspace / "audit_integrity_verification.json")
    semantic_errors = verify_audit_integrity.verify_finalization_artifacts(
        workspace / "ranking_validation_report.json",
        concise,
        full,
        workspace / "run_completion.json",
        workspace / "audit_integrity_verification.json",
        strict=False,
    )
    if semantic_errors:
        scientific_errors = list(verification.get("errors") or [])
        combined_errors = list(dict.fromkeys(
            [*scientific_errors, *semantic_errors]
        ))
        completion.update({
            "integrity_valid": False,
            "client_publishable": False,
            "strict_verification_passed": False,
            "exit_status": 1,
            "finalization_errors": semantic_errors,
            "published_report": None,
        })
        report = load_json_file(report_path) or report
        report.update({
            "integrity_valid": False,
            "report_valid": False,
            "client_publishable": False,
            "strict_verification_passed": False,
            "exit_status": 1,
            "publication_state": "invalid_draft",
            "verifier_errors": combined_errors,
        })
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        compare_scores.write_markdown_report(concise, report, report_detail="summary")
        compare_scores.write_markdown_report(full, report, report_detail="full")
        completion = write_terminal_summary_artifact(
            workspace, report, completion
        )
        (workspace / "run_completion.json").write_text(
            json.dumps(completion, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        compare_scores.apply_canonical_run_state_metadata(
            workspace,
            final=report,
            finalized_at_utc=finalized_at_utc,
        )
        report = load_json_file(report_path) or report
        completion = load_json_file(workspace / "run_completion.json") or completion
        completion = write_terminal_summary_artifact(
            workspace, report, completion
        )
        completion["artifact_hashes"] = {
            "report_json": sha256_file(report_path),
            "markdown": sha256_file(full),
            "concise_markdown": sha256_file(concise),
            "full_markdown": sha256_file(full),
            "terminal_summary": sha256_file(
                workspace / "terminal_summary.json"
            ),
        }
        (workspace / "run_completion.json").write_text(
            json.dumps(completion, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        sidecar = write_verification_sidecar(
            workspace,
            {
                **verification,
                "passed": False,
                "strict_passed": False,
                "errors": combined_errors,
                "scientific_verifier_errors": scientific_errors,
                "finalization_verifier_errors": semantic_errors,
            },
            report_generation_count=int(summary.get("report_generation_count") or 0),
            verifier_count=int(summary.get("verifier_count") or 0),
            output_paths=output_paths,
        )
        completion = load_json_file(workspace / "run_completion.json") or completion
        sidecar = load_json_file(workspace / "audit_integrity_verification.json") or sidecar
        sidecar["path"] = str(workspace / "audit_integrity_verification.json")

    # Print and project the exact frozen state.  No writer may mutate report
    # artifacts or their hash-bearing sidecars after this point.
    write_run_completion(workspace, completion)
    projection = project_run_artifacts(layout, completion)
    return completion, projection, sidecar, semantic_errors


def snapshot_last_valid_report(outputs_dir: Path):
    report_json = outputs_dir / "ranking_validation_report.json"
    markdown = outputs_dir / "ranking_validation_report.md"
    if not report_json.exists():
        return None
    try:
        report = json.loads(report_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if report.get("report_validated_by_strict_verifier") is not True or report.get("client_publishable") is False:
        return None
    snapshot_json = outputs_dir / "ranking_validation_report.last_valid.json"
    snapshot_markdown = outputs_dir / "ranking_validation_report.last_valid.md"
    shutil.copy2(report_json, snapshot_json)
    if markdown.exists():
        shutil.copy2(markdown, snapshot_markdown)
    return {"json": str(snapshot_json), "markdown": str(snapshot_markdown) if snapshot_markdown.exists() else None}


def isolate_invalid_report_and_restore_last_valid(outputs_dir: Path, snapshot: dict | None, errors: list):
    """Keep failed output in a debug namespace and leave customer paths last-valid."""
    outputs_dir = Path(outputs_dir)
    invalid_dir = outputs_dir / "invalid_drafts"
    invalid_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ranking_validation_report.json", "ranking_validation_report.md"):
        source = outputs_dir / name
        if source.exists():
            shutil.copy2(source, invalid_dir / name)
    (invalid_dir / "verification_errors.json").write_text(
        json.dumps({"report_valid": False, "errors": list(errors or [])}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if snapshot and Path(snapshot.get("json") or "").exists():
        shutil.copy2(snapshot["json"], outputs_dir / "ranking_validation_report.json")
        if snapshot.get("markdown") and Path(snapshot["markdown"]).exists():
            shutil.copy2(snapshot["markdown"], outputs_dir / "ranking_validation_report.md")
        restored_path = outputs_dir / "ranking_validation_report.json"
        try:
            restored = json.loads(restored_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            restored = {}
        pipeline_run = {}
        pipeline_run_path = outputs_dir / "evidence_pipeline_run.json"
        if pipeline_run_path.exists():
            try:
                pipeline_run = json.loads(pipeline_run_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pipeline_run = {}
        historical_run_id = restored.get("current_run_id") or restored.get("last_valid_run_id")
        if pipeline_run:
            restored.update({
                "current_run_id": pipeline_run.get("run_id"),
                "current_run_valid": False,
                "current_run_errors": list(errors or []),
                "current_run_error_count": len(errors or []),
                "last_valid_run_id": historical_run_id,
                "last_valid_generated_at": restored.get("generated_at_utc") or restored.get("last_valid_generated_at"),
                "report_valid": False,
                "report_validated_by_strict_verifier": False,
                "integrity_valid": False,
                "client_ready": False,
                "publication_state": "last_valid_preserved_historical",
                "historical_last_valid_report": str(snapshot.get("json")),
                "historical_last_valid_label": "This artifact is from the last valid run, not the current run.",
                "verifier_errors": list(errors or []),
            })
            restored_path.write_text(json.dumps(restored, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "publication_state": "last_valid_preserved",
            "invalid_draft_dir": str(invalid_dir),
            "last_valid_report": str(snapshot.get("json")),
            "current_run_report": str(restored_path),
            "historical_last_valid_preserved": True,
        }
    return {
        "publication_state": "invalid_draft_only",
        "invalid_draft_dir": str(invalid_dir),
        "last_valid_report": None,
    }


def pipeline_timing_notes():
    return {
        "broad fetch time": "Legacy broad/batch fetch time; skipped by default in score-first mode.",
        "preflight audit time": "Local score/evidence audit before any targeted online fetch.",
        "targeted fetch time": "Online searches only for unresolved policy-fetchable evidence gaps.",
        "post-fetch audit time": "Forced reruns only for samples where targeted fetch accepted records.",
        "final validation reuse": "If post-fetch produced the current full backend for a sample, final validation records a skipped/reused row instead of rerunning the audit.",
        "audit sub-timers": "Audit subfields are sibling timings; deterministic_checks_seconds excludes LLM live/cache time, while llm_live_seconds is also reported as llm_judge_seconds.",
        "LLM judge time": "Included inside audit seconds and separated per sample as llm_judge_seconds, calls, cache hits, misses, timeouts, and errors.",
    }


def build_customer_cache_policy(args) -> dict:
    full_clean = bool(getattr(args, "full_clean_rebuild", False))
    return {
        "schema_version": "2026-08-03.customer-selective-cache-policy-v1",
        "mode": "full_clean" if full_clean else "selective_reuse",
        "full_clean_mode_preserved": True,
        "sequence_screens": {
            "reuse_contract": [
                "sequence_sha256", "accession_version", "tool",
                "tool_version", "database_version", "database_date",
                "database_identity_sha256", "parameters",
                "parser_schema_version", "cache_schema_version",
            ],
            "fresh_required": full_clean,
        },
        "paper_metadata_and_fulltext": {
            "reuse": "immutable_content_with_source_and_content_hash_provenance",
        },
        "search_results": {
            "freshness_policy": "fetch_attempt_retry_window_then_backend_refresh",
            "freshness_days": int(getattr(args, "fetch_retry_after_days", DEFAULT_FETCH_RETRY_AFTER_DAYS) or DEFAULT_FETCH_RETRY_AFTER_DAYS),
            "forced_refresh": bool(getattr(args, "refresh_literature_cache", False)),
        },
        "deterministic_judgments": {
            "reuse_contract": ["evidence", "claim", "rules", "schema"],
        },
        "llm_judgments": {
            "reuse_contract": [
                "model", "prompt", "schema", "claim", "passage",
                "identity_contract",
            ],
            "fresh_required": bool(getattr(args, "refresh_llm_judge_cache", False)),
        },
        "final_reports": {
            "reuse_allowed": False,
            "policy": "always_recompute_from_current_canonical_evidence_state",
        },
        "client_provenance": "fresh_acquisition_and_cached_revalidation_distinguished",
    }


RUNTIME_ROUTE_LEDGER_SCHEMA_VERSION = "2026-08-03.runtime-route-ledger-v1"


def _load_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def build_runtime_route_ledger(
    outputs_dir: Path,
    snapshot: dict,
    timing_rows: list,
) -> dict:
    """Build one truthful timing/yield owner from every completed iteration.

    Route timers are inclusive diagnostic timers.  Exclusive phase timers are
    reconciled separately so parallel candidate rows are never added to the
    wall clock as if they ran serially.
    """
    wall_seconds = round(float(snapshot.get("elapsed_seconds") or 0.0), 6)
    phases = snapshot.get("phases") or {}
    rows_by_stage = {}
    for row in timing_rows:
        if row.get("skipped") or row.get("skipped_unchanged_sample"):
            continue
        stage = str(row.get("stage") or "unclassified")
        rows_by_stage.setdefault(stage, []).append(row)

    stage_wall = {}
    for stage, rows in rows_by_stage.items():
        seconds = [max(0.0, float(row.get("seconds") or 0.0)) for row in rows]
        worker_count = int((phases.get(stage) or {}).get("workers") or 1)
        stage_wall[stage] = round(
            max(seconds) if worker_count > 1 and len(seconds) > 1 else sum(seconds),
            6,
        )

    def phase_owner(stage: str) -> str:
        if stage == "compare_scores":
            return "reporting"
        if stage == "audit_integrity_verification":
            return "verification"
        if stage == "broad_fetch" or stage.startswith("targeted_fetch"):
            return "retrieval"
        if "evidence_need_plan" in stage or "planning" in stage:
            return "planning"
        if "audit" in stage or stage.startswith("rag_"):
            return "adjudication"
        return "pipeline_orchestration"

    exclusive_phases = {
        key: round(sum(
            seconds for stage, seconds in stage_wall.items()
            if phase_owner(stage) == key
        ), 6)
        for key in (
            "planning", "retrieval", "adjudication", "reporting",
            "verification", "pipeline_orchestration",
        )
    }
    measured = round(sum(exclusive_phases.values()), 6)
    parallel_overlap = round(max(0.0, measured - wall_seconds), 6)
    unattributed = round(max(0.0, wall_seconds - measured), 6)
    reconciled = round(measured - parallel_overlap + unattributed, 6)

    fetch_metadata = [
        _load_json_object(path)
        for path in sorted((outputs_dir / "targeted_fetch_metadata").glob("*.json"))
    ]
    fetch_metadata = [row for row in fetch_metadata if row]
    fetch_logs = [
        log for metadata in fetch_metadata
        for log in metadata.get("fetch_log") or []
        if isinstance(log, dict)
    ]
    backend_routes = {}
    for backend in ("PubMed", "Europe PMC"):
        logs = [row for row in fetch_logs if row.get("database") == backend]
        executed = [row for row in logs if row.get("executed", True)]
        backend_routes[backend] = {
            "elapsed_seconds": round(sum(float(row.get("elapsed_seconds") or 0.0) for row in executed), 6),
            "call_count": len(executed),
            "skipped_by_circuit_breaker": len([
                row for row in logs if row.get("status") == "skipped_circuit_breaker"
            ]),
            "raw_result_yield": sum(int(row.get("result_count") or 0) for row in executed),
            "exact_identity_yield": sum(int(row.get("new_identity_survivors") or 0) for row in executed),
            "directness_yield": sum(int(row.get("new_directness_survivors") or 0) for row in executed),
        }

    fulltext_rows = [
        metadata.get("fulltext_retrieval") or {}
        for metadata in fetch_metadata
    ]
    fulltext_route = {
        "policy": "abstract_first_material_ambiguity_only",
        "elapsed_seconds": round(sum(float(row.get("elapsed_seconds") or 0.0) for row in fulltext_rows), 6),
        "call_count": sum(int(row.get("retrieval_requests") or 0) for row in fulltext_rows),
        "scientific_yield": sum(int(row.get("obtained") or 0) for row in fulltext_rows),
        "duplicate_requests_avoided": sum(int(row.get("duplicate_requests_avoided") or 0) for row in fulltext_rows),
    }

    screen_routes = {}
    screen_dir = outputs_dir / "targeted_genome_database_metadata"
    for path in sorted(screen_dir.glob("*_genome_database.json")):
        payload = _load_json_object(path)
        screen = payload.get("independent_sequence_screen") or {}
        tool = str(screen.get("tool") or "unknown_direct_screen")
        row = screen_routes.setdefault(tool, {
            "elapsed_seconds": 0.0,
            "call_count": 0,
            "fresh_subprocess_executions": 0,
            "cache_hits": 0,
            "scientific_yield": 0,
        })
        if screen.get("executed"):
            row["call_count"] += 1
            row["elapsed_seconds"] += float(screen.get("runtime_seconds") or 0.0)
        row["fresh_subprocess_executions"] += int(bool(screen.get("subprocess_executed")))
        row["cache_hits"] += int(bool(screen.get("cache_hit") or screen.get("execution_mode") == "cache_reuse"))
        row["scientific_yield"] += int(screen.get("result_status") == "success")
    for row in screen_routes.values():
        row["elapsed_seconds"] = round(row["elapsed_seconds"], 6)

    llm_events = list(((snapshot.get("llm_attempt_ledger") or {}).get("events") or []))
    llm_routes = {}
    for event in llm_events:
        stage = str(event.get("stage") or "unknown")
        row = llm_routes.setdefault(stage, {
            "elapsed_seconds": 0.0,
            "call_count": 0,
            "scientific_yield": 0,
            "accepted_link_yield": 0,
        })
        row["call_count"] += 1
        row["elapsed_seconds"] += float(event.get("elapsed_seconds") or 0.0)
        accepted = bool(event.get("scientific_judgment_accepted"))
        row["scientific_yield"] += int(accepted)
        row["accepted_link_yield"] += int(accepted and bool(event.get("durable_consumer")))
    for row in llm_routes.values():
        row["elapsed_seconds"] = round(row["elapsed_seconds"], 6)

    parallel_wait = round(sum(
        float(phase.get("parallel_wait_seconds") or 0.0)
        for name, phase in phases.items()
        if name.startswith("targeted_fetch") and isinstance(phase, dict)
    ), 6)
    cache_lookup_count = sum(
        int((metadata.get("literature_cache") or {}).get("lookup_count") or 0)
        for metadata in fetch_metadata
    )
    cache_materializations = sum(
        int(metadata.get("reused_records_revalidated") or 0)
        for metadata in fetch_metadata
    ) + sum(int(row.get("cache_hits") or 0) for row in screen_routes.values())

    return {
        "schema_version": RUNTIME_ROUTE_LEDGER_SCHEMA_VERSION,
        "canonical_owner": "evidence_pipeline_runtime_route_ledger",
        "run_id": snapshot.get("run_id"),
        "status": snapshot.get("status"),
        "wall_clock_runtime_seconds": wall_seconds,
        "exclusive_phase_seconds": exclusive_phases,
        "stage_wall_seconds": stage_wall,
        "reconciliation": {
            "measured_phase_seconds": measured,
            "parallel_overlap_credit_seconds": parallel_overlap,
            "unattributed_orchestration_seconds": unattributed,
            "reconciled_seconds": reconciled,
            "difference_seconds": round(wall_seconds - reconciled, 6),
            "tolerance_seconds": round(max(0.05, wall_seconds * 0.01), 6),
            "within_tolerance": abs(wall_seconds - reconciled) <= max(0.05, wall_seconds * 0.01),
        },
        "routes": {
            "literature_backends": backend_routes,
            "full_text": fulltext_route,
            "direct_genome_screens": screen_routes,
            "llm_by_stage": llm_routes,
        },
        "parallel_wait_seconds": parallel_wait,
        "cache": {
            "lookup_count": cache_lookup_count,
            "materialization_count": cache_materializations,
            "final_reports_recomputed": True,
            "fresh_vs_cached_provenance_required": True,
        },
        "cache_policy": snapshot.get("cache_policy") or {},
    }


def write_pipeline_state(outputs_dir: Path, summary: dict, timing_rows: list, started: float, status: str):
    snapshot = dict(summary)
    snapshot["llm_attempt_ledger"] = {
        "schema_version": "2026-07-26.run-scoped-llm-attempt-ledger-v1",
        "run_id": snapshot.get("run_id"),
        "events": list(evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS),
        "selection_plan_events": list(evidence_audit.LLM_JUDGE_PLAN_EVENTS),
        "screening_events": list(evidence_audit.LLM_JUDGE_EVENTS),
        "counters": dict(evidence_audit.LLM_JUDGE_COUNTERS),
        "source_of_truth": "run_scoped_llm_execution_service",
    }
    snapshot["status"] = status
    snapshot["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    snapshot["wall_clock_runtime_seconds"] = snapshot["elapsed_seconds"]
    snapshot["pipeline_runtime_seconds"] = snapshot["elapsed_seconds"]
    if status == "completed":
        snapshot["completed_at_utc"] = utc_now()
    summary_path = outputs_dir / "evidence_pipeline_run.json"
    summary_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    phase_seconds = round(sum(float(row.get("seconds") or 0.0) for row in timing_rows), 3)
    timing_report = {
        "run_id": snapshot.get("run_id"),
        "generated_at_utc": utc_now(),
        "pipeline_elapsed_seconds": snapshot["elapsed_seconds"],
        "wall_clock_runtime_seconds": snapshot["wall_clock_runtime_seconds"],
        "pipeline_runtime_seconds": snapshot["pipeline_runtime_seconds"],
        "rows": timing_rows,
        "phase_reconciliation": {
            "phase_seconds_sum": phase_seconds,
            "pipeline_elapsed_seconds": snapshot["elapsed_seconds"],
            "difference_seconds": round(snapshot["elapsed_seconds"] - phase_seconds, 3),
            "note": "Phase rows are wall-clock stage measurements; parallel sample rows can make their sum exceed pipeline elapsed time.",
        },
        "notes": pipeline_timing_notes(),
    }
    timing_path = outputs_dir / "pipeline_timing_report.json"
    timing_path.write_text(json.dumps(timing_report, indent=2, ensure_ascii=False), encoding="utf-8")
    route_ledger = build_runtime_route_ledger(outputs_dir, snapshot, timing_rows)
    route_ledger_path = outputs_dir / "runtime_route_ledger.json"
    route_ledger_path.write_text(
        json.dumps(route_ledger, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return snapshot, summary_path, timing_path


TERMINAL_SUMMARY_SCHEMA_VERSION = "2026-08-03.terminal-summary-v1"


def build_terminal_summary(report: dict, completion: dict) -> dict:
    """Build the sole scientific/publication object used by terminal output."""
    report = report or {}
    completion = completion or {}
    primary = report.get("primary_score_parent_assessment") or {}
    leaf_ledger = list(primary.get("canonical_material_leaf_ledger") or [])
    assessments = list(primary.get("candidate_assessments") or [])
    consumed_links = [
        link for link in report.get("evidence_claim_links") or []
        if link.get("consumed") is True
    ]
    consumed_link_ids = sorted({
        str(link.get("evidence_link_id")) for link in consumed_links
        if link.get("evidence_link_id")
    })
    llm_consumed_link_ids = sorted({
        str(link.get("evidence_link_id")) for link in consumed_links
        if link.get("evidence_link_id")
        and "llm" in str(link.get("judgment_method") or "").lower()
    })
    rows_by_candidate = {}
    for leaf in leaf_ledger:
        candidate_id = str(leaf.get("candidate_id") or "")
        if candidate_id:
            rows_by_candidate.setdefault(candidate_id, []).append(leaf)

    candidates = []
    aggregate_counts = {
        "supported": 0,
        "weakened": 0,
        "contradicted": 0,
        "unresolved": 0,
        "terminal_evidence_insufficient": 0,
        "pending_automated_action": 0,
        "technical_blocker": 0,
        "unsupported_claim_capability": 0,
        "not_applicable": 0,
        "total": 0,
    }
    state_to_count = {
        "resolved_support": "supported",
        "resolved_weakening": "weakened",
        "resolved_contradiction": "contradicted",
        "terminal_evidence_insufficient": "terminal_evidence_insufficient",
        "pending_automated_action": "pending_automated_action",
        "technical_blocker": "technical_blocker",
        "unsupported_claim_capability": "unsupported_claim_capability",
        "not_applicable": "not_applicable",
    }
    verdict_labels = {
        "consistent_with_external_evidence": "consistent",
        "potentially_inconsistent_with_external_evidence": (
            "potentially inconsistent"
        ),
        "partially_consistent_with_external_evidence": (
            "partially consistent"
        ),
        "conflicts_with_external_evidence": "conflicts",
        "not_enough_external_evidence": "evidence insufficient",
        "not_externally_verified": "not externally verified",
    }
    for assessment in assessments:
        candidate_id = str(assessment.get("candidate_id") or "")
        children = rows_by_candidate.get(candidate_id, [])
        child_counts = {
            "supported": 0,
            "weakened": 0,
            "contradicted": 0,
            "unresolved": 0,
            "terminal_evidence_insufficient": 0,
            "pending_automated_action": 0,
            "technical_blocker": 0,
            "unsupported_claim_capability": 0,
            "not_applicable": 0,
            "total": len(children),
        }
        for child in children:
            state = str(child.get("state") or "")
            count_key = state_to_count.get(state)
            if count_key:
                child_counts[count_key] += 1
            if state not in {
                "resolved_support", "resolved_weakening",
                "resolved_contradiction", "not_applicable",
            }:
                child_counts["unresolved"] += 1
        addressed = (
            child_counts["supported"]
            + child_counts["weakened"]
            + child_counts["contradicted"]
        )
        for key in aggregate_counts:
            aggregate_counts[key] += int(child_counts.get(key) or 0)
        verdict = str(
            assessment.get("score_consistency_verdict")
            or "not_externally_verified"
        )
        candidates.append({
            "candidate_id": candidate_id,
            "score_parent_id": assessment.get("score_parent_id"),
            "score_parent_family": primary.get("score_parent_family"),
            "verdict": verdict,
            "verdict_label": verdict_labels.get(
                verdict, verdict.replace("_", " ")
            ),
            "addressed_children": addressed,
            "total_children": len(children),
            "applicable_children": len(children) - child_counts["not_applicable"],
            "not_applicable_children": child_counts["not_applicable"],
            "child_claim_ids": [
                child.get("leaf_claim_id") for child in children
                if child.get("leaf_claim_id")
            ],
            "child_counts": child_counts,
            "evidence_link_ids": sorted({
                str(link_id) for link_id in
                assessment.get("evidence_link_ids") or [] if link_id
            }),
        })

    selected_scope = {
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
    selected_scope["all_required_leaves_resolved_at_target_confidence"] = (
        selected_scope["confidence_target_achieved"]
        and aggregate_counts["unresolved"] == 0
    )
    strict_passed = bool(
        report.get("strict_verification_passed")
        if report.get("strict_verification_passed") is not None
        else completion.get("strict_verification_passed")
        if completion.get("strict_verification_passed") is not None
        else completion.get("integrity_valid")
    )
    client_publishable = bool(
        report.get("client_publishable")
        if report.get("client_publishable") is not None
        else completion.get("client_publishable")
    )
    return {
        "schema_version": TERMINAL_SUMMARY_SCHEMA_VERSION,
        "owner": "canonical_terminal_summary",
        "run_id": report.get("run_id") or completion.get("run_id"),
        "canonical_state_hash": report.get("canonical_state_hash"),
        "canonical_state_schema_version": report.get(
            "canonical_state_schema_version"
        ),
        "finalized_at_utc": report.get("finalized_at_utc"),
        "audit_scope": report.get("audit_scope"),
        "score_parent_family": primary.get("score_parent_family"),
        "authoritative_inputs": [
            "audit_scope",
            "primary_score_parent_assessment.candidate_assessments",
            "primary_score_parent_assessment.canonical_material_leaf_ledger",
            "evidence_claim_links[consumed=true]",
            "selected_scope_completion_fields",
            "strict_verification_result",
            "final_publication_state",
        ],
        "candidate_count": len(candidates),
        "candidates": candidates,
        "canonical_leaf_counts": aggregate_counts,
        "canonical_consumed_evidence_links": {
            "count": len(consumed_link_ids),
            "evidence_link_ids": consumed_link_ids,
        },
        "evidence_judgments_consumed": len(consumed_link_ids),
        "llm_judgments_consumed": len(llm_consumed_link_ids),
        "llm_consumed_evidence_link_ids": llm_consumed_link_ids,
        "selected_scope": selected_scope,
        "publication": {
            "state": report.get("publication_state"),
            "valid_client_report_produced": bool(
                report.get("client_report_valid")
                if report.get("client_report_valid") is not None
                else report.get("report_valid")
            ),
            "client_publishable": client_publishable,
            "strict_verification_passed": strict_passed,
        },
        "whole_delfi": {
            "assessment_complete": bool(
                report.get("whole_delfi_assessment_complete")
            ),
            "status": (
                "complete" if report.get("whole_delfi_assessment_complete")
                else "not_assessed"
            ),
        },
        "ranking_status": report.get("ranking_status") or "not_assessed",
    }


def write_terminal_summary_artifact(
    outputs_dir: Path,
    report: dict,
    completion: dict,
) -> dict:
    """Persist the canonical object before rendering or verification."""
    outputs_dir = Path(outputs_dir)
    terminal_summary = build_terminal_summary(report, completion)
    completion["terminal_summary"] = terminal_summary
    completion["terminal_summary_artifact"] = (
        "artifact://run/reports/terminal_summary.json"
    )
    completion.update({
        "audit_scope": terminal_summary.get("audit_scope"),
        "ranking_status": terminal_summary.get("ranking_status"),
        "selected_scope_execution_complete": terminal_summary[
            "selected_scope"
        ]["execution_complete"],
        "selected_scope_assessment_complete": terminal_summary[
            "selected_scope"
        ]["automated_assessment_complete"],
        "selected_scope_positive_validation_achieved": terminal_summary[
            "selected_scope"
        ]["positive_validation_achieved"],
        "selected_scope_target_confidence_achieved": terminal_summary[
            "selected_scope"
        ]["confidence_target_achieved"],
        "client_report_valid": terminal_summary["publication"][
            "valid_client_report_produced"
        ],
        "publication_state": terminal_summary["publication"]["state"],
        "whole_delfi_assessment_complete": terminal_summary[
            "whole_delfi"
        ]["assessment_complete"],
        "canonical_consumed_evidence_link_count": terminal_summary[
            "canonical_consumed_evidence_links"
        ]["count"],
        "evidence_judgments_consumed": terminal_summary[
            "evidence_judgments_consumed"
        ],
        "llm_judgments_consumed": terminal_summary[
            "llm_judgments_consumed"
        ],
    })
    _atomic_write_json(outputs_dir / "terminal_summary.json", terminal_summary)
    return completion


def build_run_completion(
    outputs_dir: Path,
    run_id: str,
    runtime_seconds: float,
    integrity_valid: bool,
    timing_rows=None,
    execution_summary=None,
):
    """Derive the terminal CLI state from the verified report, never from prose."""
    outputs_dir = Path(outputs_dir)
    report_path = outputs_dir / "ranking_validation_report.json"
    report = load_json_file(report_path) if report_path.exists() else {}
    ranked_phages = report.get("ranked_phages") or []
    proof_rows = report.get("literature_database_proof_rows") or []
    llm_events = (report.get("llm_event_ledger") or {}).get("events") or []
    publication_gate = report.get("score_leaf_publication_gate") or {}
    required_leaves = list(publication_gate.get("canonical_material_leaf_ledger") or [])
    evidence_invariants_satisfied = (
        publication_gate.get("evidence_validation_invariants_satisfied") is True
    )
    candidate_verdict_counts = publication_gate.get("candidate_score_vs_literature_counts") or {}
    blocked_leaves = []
    seen_blockers = set()
    for blocker in publication_gate.get("publication_blockers") or []:
        leaf_claim_id = blocker.get("leaf_claim_id") or blocker.get("candidate_id") or "unknown_leaf"
        reason = blocker.get("reason") or "publication_blocked"
        key = (leaf_claim_id, reason)
        if key not in seen_blockers:
            seen_blockers.add(key)
            blocked_leaves.append({"leaf_claim_id": leaf_claim_id, "reason": reason})
    if not evidence_invariants_satisfied:
        key = ("score_validation", "external_validation_evidence_missing")
        if key not in seen_blockers:
            blocked_leaves.append({
                "leaf_claim_id": "score_validation",
                "reason": "external_validation_evidence_missing",
            })

    llm_counts = {"replanner": 0, "triage": 0, "judge": 0}
    stage_map = {
        "query_replanner": "replanner",
        "borderline_triage": "triage",
        "final_judge": "judge",
        "finalist_judge": "judge",
    }
    for event in llm_events:
        if event.get("run_id") not in {None, run_id} or not event.get("attempted"):
            continue
        count_key = stage_map.get(event.get("stage"))
        if count_key:
            llm_counts[count_key] += 1

    audit_complete = report.get("audit_complete") is True and evidence_invariants_satisfied
    scientific_validation_complete = (
        publication_gate.get("scientific_validation_complete") is True
        and evidence_invariants_satisfied
    )
    execution_complete = publication_gate.get("execution_complete") is True
    score_invalidation_achieved = (
        publication_gate.get("score_invalidation_achieved") is True
        and evidence_invariants_satisfied
    )
    publication_eligibility = bool(
        report.get("publication_eligible_pending_strict_verification")
        and evidence_invariants_satisfied
    )
    client_publishable = bool(
        report.get("client_publishable") is True
        and evidence_invariants_satisfied
    )
    external_validation_achieved = (
        report.get("external_validation_achieved") is True and evidence_invariants_satisfied
    )
    target_confidence_achieved = (
        report.get("target_confidence_achieved") is True and evidence_invariants_satisfied
    )
    leaf_counts = dict(publication_gate.get("required_leaf_counts") or {})
    candidate_score_validation = []
    consistency_by_candidate = {
        str(row.get("candidate_id")): row
        for row in (
            report.get("candidate_score_consistency")
            or (
                report.get("primary_score_parent_assessment") or {}
            ).get("candidate_assessments")
            or []
        )
        if row.get("candidate_id")
    }
    flow_by_candidate = {
        str(row.get("candidate_id")): row
        for row in report.get("candidate_evidence_flow") or []
        if row.get("candidate_id")
    }
    for phage in ranked_phages:
        candidate_id = str(phage.get("phage_id") or "unknown_candidate")
        route = phage.get("external_evidence_route") or {}
        verdict = route.get("score_vs_literature_verdict") or phage.get("score_vs_literature_verdict") or {}
        consistency = consistency_by_candidate.get(candidate_id, {})
        flow = flow_by_candidate.get(candidate_id, {})
        coverage = verdict.get("search_coverage_trace") or []
        candidate_proofs = [
            row for row in proof_rows
            if str(row.get("candidate_id") or row.get("candidate") or row.get("phage_id") or "") == candidate_id
        ]
        candidate_events = [
            event for event in llm_events
            if candidate_id in {
                str(event.get("candidate_id") or ""),
                str(event.get("candidate") or ""),
                str(event.get("sample") or ""),
            }
        ]
        hard_stop_reasons = [
            reason for reason in verdict.get("insufficient_coverage_reasons") or []
            if any(token in str(reason) for token in (
                "hard_global_budget", "blocked_", "executor", "identity",
            ))
        ]
        candidate_score_validation.append({
            "candidate": candidate_id,
            "material_claims_discovered": list(verdict.get("material_json_score_claims") or []),
            "reported_delfi_score": consistency.get("reported_delfi_score", (
                (phage.get("reported_score_basis") or {}).get("reported_genomic_safety_score")
                if isinstance(phage.get("reported_score_basis"), dict)
                else None
            ) or phage.get("genomic_safety_score")),
            "verdict": verdict.get("verdict", "not_classified"),
            "score_consistency_verdict": consistency.get(
                "score_consistency_verdict",
                verdict.get("score_consistency_verdict", "not_externally_verified"),
            ),
            "verdict_confidence": float(verdict.get("verdict_confidence") or 0.0),
            "external_validation_confidence": float(
                consistency.get(
                    "external_validation_confidence",
                    verdict.get("external_validation_confidence") or 0.0,
                )
            ),
            "search_coverage_confidence": float(
                consistency.get(
                    "search_coverage_confidence",
                    verdict.get("search_coverage_confidence") or 0.0,
                )
            ),
            "classification_target": float(verdict.get("classification_target") or 0.90),
            "evidence_link_strength": dict(consistency.get("evidence_link_strength") or verdict.get("evidence_link_strength") or {}),
            "leaf_direction_confidence": dict(consistency.get("leaf_direction_confidence") or verdict.get("leaf_direction_confidence") or {}),
            "material_claim_coverage": dict(consistency.get("material_claim_coverage") or verdict.get("material_claim_coverage") or {}),
            "whole_score_validation_confidence": float(
                consistency.get("whole_score_validation_confidence")
                if consistency.get("whole_score_validation_confidence") is not None
                else verdict.get("whole_score_validation_confidence") or 0.0
            ),
            "partial_external_assessment": bool(consistency.get("partial_external_assessment")),
            "partial_external_assessment_confidence": float(
                consistency.get("partial_external_assessment_confidence") or 0.0
            ),
            "positive_external_validation_achieved": bool(
                consistency.get("positive_external_validation_achieved")
            ),
            "score_invalidation_achieved": bool(consistency.get("score_invalidation_achieved")),
            "score_invalidation_confidence": float(
                consistency.get("score_invalidation_confidence") or 0.0
            ),
            "scientific_validation_complete": bool(consistency.get("scientific_validation_complete")),
            "execution_complete": bool(consistency.get("execution_complete")),
            "ranking_reliability_confidence": float(consistency.get("ranking_reliability_confidence") or 0.0),
            "material_claims_addressed": (
                list(consistency.get("material_claims_addressed") or [])
                if isinstance(
                    consistency.get("material_claims_addressed"), list
                )
                else list(dict.fromkeys([
                    *list(consistency.get("supported_claim_ids") or []),
                    *list(consistency.get("weakened_claim_ids") or []),
                    *list(consistency.get("contradicted_claim_ids") or []),
                ]))
            ),
            "material_claims_total": int(consistency.get(
                "material_claims_total",
                len(verdict.get("material_score_claim_ids") or []),
            ) or 0),
            "material_claims_not_addressed": list(verdict.get("material_score_claims_not_addressed") or []),
            "supporting_evidence_ids": list(consistency.get(
                "supporting_evidence_ids", verdict.get("supporting_evidence_ids") or [],
            )),
            "weakening_evidence_ids": list(consistency.get(
                "weakening_evidence_ids", verdict.get("weakening_evidence_ids") or [],
            )),
            "contradicting_evidence_ids": list(consistency.get(
                "contradicting_evidence_ids", verdict.get("contradicting_evidence_ids") or [],
            )),
            "consumed_resolving_evidence_link_ids": list(consistency.get(
                "consumed_resolving_evidence_link_ids",
                verdict.get("consumed_resolving_evidence_link_ids") or [],
            )),
            "search_strategies_completed": sorted({
                strategy
                for row in coverage
                for strategy in row.get("strategy_formulations") or []
            }),
            "iterations": sum(len((route.get("leaf_routes") or {}).get(leaf_id, {}).get("iteration_traces") or []) for leaf_id in route.get("leaf_routes") or {}),
            "queries": sum(int(row.get("literature_search_actions_executed") or 0) for row in coverage),
            "records_retrieved": int(flow.get("records_returned") or 0),
            "exact_identity_survivors": int(flow.get("identity_survivors") or 0),
            "fulltext_attempts": int(flow.get("fulltext_attempts") or 0),
            "fulltexts_checked": int(consistency.get("fulltexts_obtained") or 0) or sum(
                1 for row in candidate_proofs
                if row.get("fulltext_checked") is True
                or row.get("snippet_source_type") in {"full_text", "local_pdf"}
            ),
            "judgments_consumed": int(consistency.get("judgments_consumed") or 0),
            "claim_addressing_passages": int(flow.get("claim_addressing_passages") or 0),
            "deterministic_judgments": int(flow.get("deterministic_judgments") or 0),
            "llm_attempts": sum(1 for event in candidate_events if event.get("attempted") is True),
            "llm_successes": sum(
                1 for event in candidate_events
                if event.get("scientific_work_completed") is True
            ),
            "llm_transport_successes": sum(
                1
                for event in candidate_events
                if event.get("transport_succeeded") is True
            ),
            "llm_parsed_outputs": sum(
                1
                for event in candidate_events
                if event.get("structured_output_parsed") is True
            ),
            "llm_timeouts": sum(
                1
                for event in candidate_events
                if event.get("timeout") is True
            ),
            "llm_judgments_consumed": int(consistency.get("llm_judgments_consumed") or 0) or sum(
                1 for event in candidate_events
                if event.get("stage") in {"final_judge", "finalist_judge"}
                and event.get("consumed") is True
            ),
            "score_impact": consistency.get("score_impact"),
            "final_stop_reason": (
                consistency.get("final_stop_reason") or (
                    hard_stop_reasons[0] if hard_stop_reasons else
                "target_confidence_reached" if verdict.get("classification_target_achieved") is True else
                "score_vs_literature_below_target"
                )
            ),
        })
    pairwise_rows = report.get("pairwise_ranking_matrix") or []
    exact_ranking_validated = bool(pairwise_rows) and all(
        bool(row.get("direct_separator_found"))
        and float(row.get("confidence_in_exact_order") or 0.0) >= 0.90
        for row in pairwise_rows
    )
    context = load_json_file(outputs_dir / "pipeline_execution_context.json") or {}
    rag_execution = context.get("rag_execution") or {}
    canonical_state_path = outputs_dir / "audit_integrity_artifacts" / "canonical_run_state.json"
    manifest_path = outputs_dir / "audit_integrity_artifacts" / "audit_manifest.json"
    manifest = load_json_file(manifest_path) if manifest_path.exists() else {}
    execution_summary = execution_summary or load_json_file(outputs_dir / "evidence_pipeline_run.json") or {}
    iterative = (execution_summary.get("phases") or {}).get("iterative") or {}
    verification_sidecar = load_json_file(outputs_dir / "audit_integrity_verification.json") or {}
    budget_allocation = []
    for phage in ranked_phages:
        candidate_id = str(phage.get("phage_id") or "unknown_candidate")
        for leaf_id, leaf in ((phage.get("external_evidence_route") or {}).get("leaf_routes") or {}).items():
            budget_allocation.append({
                "candidate_id": candidate_id,
                "leaf_claim_id": leaf_id,
                "planned_query_slots": len(leaf.get("planned_slot_ids") or []),
                "executed_query_slots": len(leaf.get("executed_slot_ids") or []),
                "terminal_query_slots": len(leaf.get("terminal_slot_ids") or []),
                "logical_queries_executed": int(leaf.get("logical_queries_executed") or 0),
            })
    if integrity_valid:
        exit_status = 0 if audit_complete and client_publishable else 2
    else:
        exit_status = 1
    if timing_rows is None:
        timing_rows = ((load_json_file(outputs_dir / "pipeline_timing_report.json") or {}).get("rows") or [])
    slowest_phases = sorted(
        (
            {
                "stage": row.get("stage") or "unknown",
                "sample": row.get("sample"),
                "seconds": round(float(row.get("seconds") or 0.0), 3),
            }
            for row in timing_rows
            if row.get("stage")
        ),
        key=lambda row: (-row["seconds"], str(row["stage"]), str(row.get("sample") or "")),
    )[:5]
    candidate_score_consistency_counts = {
        "total": len(candidate_score_validation),
        "externally_validated": sum(
            row.get("positive_external_validation_achieved") is True
            for row in candidate_score_validation
        ),
        "scores_invalidated": sum(
            row.get("score_invalidation_achieved") is True
            for row in candidate_score_validation
        ),
        "not_enough_external_evidence": sum(
            row.get("score_consistency_verdict") in {"not_enough_external_evidence", "not_externally_verified"}
            for row in candidate_score_validation
        ),
        "partially_consistent": sum(
            row.get("score_consistency_verdict") == "partially_consistent_with_external_evidence"
            for row in candidate_score_validation
        ),
        "potentially_inconsistent": sum(
            row.get("score_consistency_verdict") == "potentially_inconsistent_with_external_evidence"
            for row in candidate_score_validation
        ),
        "conflicts": sum(
            row.get("score_consistency_verdict") == "conflicts_with_external_evidence"
            for row in candidate_score_validation
        ),
        "fulltexts_examined": sum(
            int(row.get("fulltexts_checked") or 0) for row in candidate_score_validation
        ),
        "evidence_judgments_consumed": sum(
            int(row.get("judgments_consumed") or 0) for row in candidate_score_validation
        ),
        "llm_judgments_consumed": sum(
            int(row.get("llm_judgments_consumed") or 0) for row in candidate_score_validation
        ),
    }
    completion = {
        "schema_version": "2026-07-22.pipeline-completion-v4",
        "run_id": run_id,
        "integrity_valid": bool(integrity_valid),
        "audit_complete": audit_complete,
        "scientific_validation_complete": scientific_validation_complete,
        "execution_complete": execution_complete,
        "external_validation_achieved": external_validation_achieved,
        "score_invalidation_achieved": score_invalidation_achieved,
        "target_confidence_achieved": target_confidence_achieved,
        "exact_ranking_validated": exact_ranking_validated,
        "client_publishable": client_publishable,
        "scientifically_eligible_for_client_report": bool(
            report.get("scientifically_eligible_for_client_report")
        ),
        "publication_eligible_pending_strict_verification": (
            publication_eligibility
        ),
        "required_score_leaves": {
            "terminal": sum(
                1 for leaf in required_leaves
                if leaf.get("state") != "pending_automated_action"
            ),
            "scientifically_resolved": sum(
                1 for leaf in required_leaves
                if leaf.get("state") in {
                    "resolved_support", "resolved_weakening", "resolved_contradiction",
                }
            ),
            "total": len(required_leaves),
        },
        "required_leaf_counts": leaf_counts,
        "candidate_score_vs_literature_counts": candidate_verdict_counts,
        "candidate_score_validation": candidate_score_validation,
        "candidate_score_consistency_counts": candidate_score_consistency_counts,
        "rag_cache": {
            "hits": int(rag_execution.get("embedding_cache_vectors") or 0),
            "fresh": int(rag_execution.get("embedding_fresh_vectors") or 0),
        },
        "rag_use": {
            "required": bool(rag_execution.get("rag_execution_required")),
            "executed": bool(rag_execution.get("rag_executed")),
            "skip_reason": rag_execution.get("rag_skip_reason"),
        },
        "effective_resolved_resource_policy": context.get("resolved_research_resource_policy") or {},
        "budget_allocation_per_candidate_claim": budget_allocation,
        "extensions_granted": {
            "granted": bool(iterative.get("adaptive_extension_granted")),
            "reasons": list(iterative.get("adaptive_extension_reasons") or []),
        },
        "fulltext_request_count": sum(int(row.get("fulltext_attempts") or 0) for row in candidate_score_validation),
        "report_generation_count": int(verification_sidecar.get("report_generation_count") or execution_summary.get("report_generation_count") or 0),
        "verification_count": int(verification_sidecar.get("verifier_count") or execution_summary.get("verifier_count") or 0),
        "canonical_state": str(canonical_state_path),
        "persistent_run_directory": str(outputs_dir),
        "artifact_manifest": str(manifest_path),
        "run_input_manifest": dict(
            report.get("run_input_manifest")
            or context.get("run_input_manifest")
            or (context.get("scientific_run_context") or {}).get(
                "run_input_manifest"
            )
            or {}
        ),
        "artifact_hashes": {
            "report_json": manifest.get("report_json_hash"),
            "markdown": manifest.get("markdown_hash"),
        },
        "blocked_leaves": blocked_leaves,
        "llm_calls": llm_counts,
        "runtime_seconds": round(float(runtime_seconds), 3),
        "slowest_phases": slowest_phases,
        "report": str(report_path),
        "exit_status": exit_status,
    }
    return write_terminal_summary_artifact(outputs_dir, report, completion)


def render_genomic_safety_terminal_summary(terminal_summary: dict) -> list[str]:
    """Render the scoped console block without recalculating its values."""
    yes_no = lambda value: "YES" if value else "NO"
    verdict_display = {
        "consistent_with_external_evidence": "CONSISTENT",
        "potentially_inconsistent_with_external_evidence": (
            "POTENTIALLY INCONSISTENT"
        ),
        "partially_consistent_with_external_evidence": (
            "PARTIALLY CONSISTENT"
        ),
        "conflicts_with_external_evidence": "CONFLICTS",
        "not_enough_external_evidence": "EVIDENCE INSUFFICIENT",
        "not_externally_verified": "NOT EXTERNALLY VERIFIED",
    }
    publication = terminal_summary.get("publication") or {}
    selected = terminal_summary.get("selected_scope") or {}
    whole_delfi = terminal_summary.get("whole_delfi") or {}
    consumed = terminal_summary.get(
        "canonical_consumed_evidence_links"
    ) or {}
    lines = [
        "=== GENOMIC-SAFETY COMPLETION SUMMARY ===",
        f"Run ID: {terminal_summary.get('run_id')}",
        f"Audit scope: {terminal_summary.get('audit_scope')}",
        "Strict verification: "
        + ("PASS" if publication.get("strict_verification_passed") else "FAIL"),
    ]
    for row in terminal_summary.get("candidates") or []:
        counts = row.get("child_counts") or {}
        lines.append(
            f"{row.get('candidate_id')} {row.get('score_parent_id')}: "
            f"{verdict_display.get(row.get('verdict'), str(row.get('verdict_label') or '').upper())}; "
            f"addressed children={row.get('addressed_children', 0)}/"
            f"{row.get('total_children', 0)}; "
            f"supported={counts.get('supported', 0)}; "
            f"weakened={counts.get('weakened', 0)}; "
            f"contradicted={counts.get('contradicted', 0)}; "
            f"unresolved={counts.get('unresolved', 0)}; "
            "terminal evidence-insufficient="
            f"{counts.get('terminal_evidence_insufficient', 0)}"
        )
    lines.extend([
        "Selected-scope execution complete: "
        + yes_no(selected.get("execution_complete")),
        "Selected-scope automated assessment complete: "
        + yes_no(selected.get("automated_assessment_complete")),
        "Selected-scope positive validation achieved: "
        + yes_no(selected.get("positive_validation_achieved")),
        "Selected-scope confidence target achieved: "
        + yes_no(selected.get("confidence_target_achieved")),
        "All required leaves resolved at target confidence: "
        + yes_no(
            selected.get(
                "all_required_leaves_resolved_at_target_confidence"
            )
        ),
        "Valid client report produced: "
        + yes_no(publication.get("valid_client_report_produced")),
        "Client publishable: "
        + yes_no(publication.get("client_publishable")),
        "Publication state: "
        + str(publication.get("state") or "unknown")
        .replace("_", " ").upper(),
        "Whole-DELFI assessment complete: "
        + yes_no(whole_delfi.get("assessment_complete")),
        "Ranking: "
        + str(terminal_summary.get("ranking_status") or "not_assessed")
        .replace("_", " ").upper(),
        "Canonical consumed EvidenceClaimLinks: "
        + str(consumed.get("count", 0)),
        "Evidence judgments consumed: "
        + str(terminal_summary.get("evidence_judgments_consumed", 0)),
        "LLM judgments consumed: "
        + str(terminal_summary.get("llm_judgments_consumed", 0)),
    ])
    return lines


def write_run_completion(outputs_dir: Path, completion: dict):
    """Persist and print the one canonical terminal completion block."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report = load_json_file(outputs_dir / "ranking_validation_report.json") or {}
    completion = write_terminal_summary_artifact(
        outputs_dir, report, completion
    )
    completion_path = outputs_dir / "run_completion.json"
    completion_path.write_text(json.dumps(completion, indent=2, ensure_ascii=False), encoding="utf-8")
    terminal_summary = completion["terminal_summary"]
    if terminal_summary.get("audit_scope") == (
        "genomic_safety_schema_parent_only"
    ):
        for line in render_genomic_safety_terminal_summary(terminal_summary):
            print(line)
        print(f"Runtime: {completion['runtime_seconds']:.3f}s")
        print(
            "Immutable run directory: "
            f"{completion.get('persistent_run_directory')}"
        )
        print(
            "Human-readable report: "
            f"{completion.get('concise_markdown_report') or completion['report']}"
        )
        print(
            "Detailed audit report: "
            f"{completion.get('full_markdown_report') or 'not generated'}"
        )
        print(
            "JSON report: "
            f"{completion.get('json_report') or completion['report']}"
        )
        print(
            "Terminal summary artifact: "
            f"{completion.get('terminal_summary_artifact')}"
        )
        print(f"Exit status: {completion['exit_status']}")
        return completion_path
    leaves = completion["required_score_leaves"]
    blocked = completion.get("blocked_leaves") or []
    blocked_text = "; ".join(
        f"{row['leaf_claim_id']}: {row['reason']}" for row in blocked
    ) or "none"
    llm_calls = completion["llm_calls"]
    print("\n=== EVIDENCE PIPELINE COMPLETE ===")
    print(f"Run ID: {completion['run_id']}")
    print(
        "Integrity verification: "
        + (
            "PASS" if completion["integrity_valid"] else
            "NOT STRICT-VERIFIED (strict verification not requested; add --strict-audit-integrity)"
            if not completion.get("strict_verification_requested") else
            "FAIL"
        )
    )
    print(
        "Required material leaves resolved: "
        f"{leaves.get('scientifically_resolved', 0)}/{leaves['total']}"
    )
    counts = completion.get("required_leaf_counts") or {}
    print(
        "Pending automated leaf actions: "
        f"{counts.get('pending_automated_action', 0)}"
    )
    print(
        "Terminal evidence-insufficient leaves: "
        f"{counts.get('terminal_evidence_insufficient', 0)}"
    )
    print(f"Technical blockers: {counts.get('technical_blocker', 0)}")
    print(
        "Supported / weakened / contradicted: "
        f"{counts.get('resolved_support', 0)} / "
        f"{counts.get('resolved_weakening', 0)} / "
        f"{counts.get('resolved_contradiction', 0)}"
    )
    print(f"Leaf states reconcile: {'YES' if counts.get('reconciles') else 'NO'}")
    print(f"Audit complete: {'YES' if completion['audit_complete'] else 'NO'}")
    print(f"Scientific validation complete: {'YES' if completion.get('scientific_validation_complete') else 'NO'}")
    print(f"Execution complete: {'YES' if completion.get('execution_complete') else 'NO'}")
    print(f"External score validation achieved: {'YES' if completion.get('external_validation_achieved') else 'NO'}")
    print(f"Score invalidation achieved: {'YES' if completion.get('score_invalidation_achieved') else 'NO'}")
    print(f"Exact ranking validated: {'YES' if completion.get('exact_ranking_validated') else 'NO'}")
    print(f"Client publishable: {'YES' if completion['client_publishable'] else 'NO'}")
    candidate_rows = completion.get("candidate_score_validation") or []
    candidate_counts = completion.get("candidate_score_vs_literature_counts") or {}
    consistency_counts = completion.get("candidate_score_consistency_counts") or {}
    # Keep the historical section marker for log parsers while the following
    # block exposes the stricter candidate-level score-consistency contract.
    print("\n=== SCORE VS LITERATURE VALIDATION ===")
    for row in candidate_rows:
        legacy_verdict = {
            "matches_literature": "MATCHES",
            "potentially_inconsistent_with_literature": "POTENTIALLY INCONSISTENT",
            "conflicts_with_literature": "CONFLICTS",
            "literature_insufficient": "INSUFFICIENT",
        }.get(row["verdict"], "NOT_CLASSIFIED")
        print(
            f"{row['candidate']}: {legacy_verdict} ({row['verdict_confidence']:.2f}); "
            f"reported DELFI score={row.get('reported_delfi_score')}; "
            f"addressed={len(row['material_claims_addressed'])}; "
            f"not_addressed={len(row['material_claims_not_addressed'])}; "
            f"support_ids={len(row['supporting_evidence_ids'])}; "
            f"contradiction_ids={len(row['contradicting_evidence_ids'])}; "
            f"strategies={len(row['search_strategies_completed'])}; "
            f"iterations={row['iterations']}; queries={row['queries']}; "
            f"fulltexts={row['fulltexts_checked']}; llm_judgments={row['llm_judgments_consumed']}; "
            f"stop={row['final_stop_reason']}"
        )
    print(
        "Candidates classified: "
        f"{candidate_counts.get('classified', 0)}/{candidate_counts.get('total', len(candidate_rows))}"
    )
    all_candidate_verdicts_target = bool(candidate_rows) and all(
        row["verdict"] in {
            "matches_literature", "potentially_inconsistent_with_literature",
            "conflicts_with_literature", "literature_insufficient",
        }
        and row["verdict_confidence"] >= row["classification_target"]
        for row in candidate_rows
    )
    print(f"All candidate verdicts >= 0.90: {'YES' if all_candidate_verdicts_target else 'NO'}")
    print("\n=== JSON SCORE VS EXTERNAL EVIDENCE ===")
    for row in candidate_rows:
        compact_verdict = {
            "consistent_with_external_evidence": "CONSISTENT",
            "partially_consistent_with_external_evidence": "PARTIAL",
            "potentially_inconsistent_with_external_evidence": "POTENTIALLY INCONSISTENT",
            "conflicts_with_external_evidence": "CONFLICTS",
            "not_enough_external_evidence": "NOT ENOUGH EVIDENCE",
            "not_externally_verified": "NOT EXTERNALLY VERIFIED",
        }.get(row.get("score_consistency_verdict"), "NOT ENOUGH EVIDENCE")
        print(
            f"{row['candidate']}: {compact_verdict} ({row['external_validation_confidence']:.2f}); "
            f"reported DELFI score={row.get('reported_delfi_score')}; "
            f"material claims addressed={len(row['material_claims_addressed'])}/{row.get('material_claims_total', 0)}; "
            f"support_ids={len(row['supporting_evidence_ids'])}; "
            f"weakening_ids={len(row.get('weakening_evidence_ids') or [])}; "
            f"contradiction_ids={len(row['contradicting_evidence_ids'])}; "
            f"fulltexts obtained={row['fulltexts_checked']}; "
            f"judgments consumed={row.get('judgments_consumed', 0)}; "
            f"LLM judgments consumed={row['llm_judgments_consumed']}; "
            f"search coverage confidence={row['search_coverage_confidence']:.2f}; "
            f"external-validation confidence={row['external_validation_confidence']:.2f}; "
            f"stop={row['final_stop_reason']}"
        )
        print(
            f"  evidence flow: claims_discovered={len(row.get('material_claims_discovered') or [])}; "
            f"records_retrieved={row.get('records_retrieved', 0)}; "
            f"exact_identity_survivors={row.get('exact_identity_survivors', 0)}; "
            f"fulltext_attempts={row.get('fulltext_attempts', 0)}; "
            f"fulltexts_obtained={row.get('fulltexts_checked', 0)}; "
            f"claim_addressing_passages={row.get('claim_addressing_passages', 0)}; "
            f"deterministic_judgments={row.get('deterministic_judgments', 0)}; "
            f"llm_attempts/successes/timeouts={row.get('llm_attempts', 0)}/{row.get('llm_successes', 0)}/{row.get('llm_timeouts', 0)}"
        )
        print(
            f"  confidence: leaf_direction={json.dumps(row.get('leaf_direction_confidence') or {}, sort_keys=True)}; "
            f"material_coverage={json.dumps(row.get('material_claim_coverage') or {}, sort_keys=True)}; "
            f"whole_score={row.get('whole_score_validation_confidence', 0.0):.2f}; "
            f"ranking_reliability={row.get('ranking_reliability_confidence', 0.0):.2f}"
        )
    print(f"Externally validated candidates: {consistency_counts.get('externally_validated', 0)}/{consistency_counts.get('total', len(candidate_rows))}")
    print(f"Scores invalidated: {consistency_counts.get('scores_invalidated', 0)}")
    print(f"Not enough external evidence: {consistency_counts.get('not_enough_external_evidence', 0)}")
    print(f"Potentially inconsistent: {consistency_counts.get('potentially_inconsistent', 0)}")
    print(f"Full texts examined: {consistency_counts.get('fulltexts_examined', 0)}")
    print(f"Evidence judgments consumed: {consistency_counts.get('evidence_judgments_consumed', 0)}")
    print(f"LLM judgments consumed: {consistency_counts.get('llm_judgments_consumed', 0)}")
    print(
        "Search-coverage confidence: separate field; "
        "External-validation confidence: separate field"
    )
    print(f"Audit complete: {'YES' if completion['audit_complete'] else 'NO'}")
    rag_cache = completion.get("rag_cache") or {}
    print(f"RAG cache: hits={rag_cache.get('hits', 0)}, fresh={rag_cache.get('fresh', 0)}")
    print("Effective resolved resource policy: " + json.dumps(completion.get("effective_resolved_resource_policy") or {}, sort_keys=True))
    print("Budget allocation per candidate/claim: " + json.dumps(completion.get("budget_allocation_per_candidate_claim") or [], sort_keys=True))
    print("Extensions granted: " + json.dumps(completion.get("extensions_granted") or {}, sort_keys=True))
    print("RAG use: " + json.dumps(completion.get("rag_use") or {}, sort_keys=True))
    print(f"Full-text request count: {completion.get('fulltext_request_count', 0)}")
    print(f"Report-generation count: {completion.get('report_generation_count', 0)}")
    print(f"Verification count: {completion.get('verification_count', 0)}")
    print(f"Canonical state: {completion.get('canonical_state')}")
    print(f"Persistent run directory: {completion.get('persistent_run_directory')}")
    print(f"Blocked leaves: {blocked_text}")
    print(
        "LLM calls: "
        f"replanner={llm_calls['replanner']}, triage={llm_calls['triage']}, judge={llm_calls['judge']}"
    )
    slowest = completion.get("slowest_phases") or []
    if slowest:
        print(
            "Slowest phases: " + "; ".join(
                f"{row['stage']}={row['seconds']:.3f}s"
                + (f" ({row['sample']})" if row.get("sample") else "")
                for row in slowest
            )
        )
    print(f"Runtime: {completion['runtime_seconds']:.3f}s")
    print(f"Immutable run directory: {completion.get('persistent_run_directory')}")
    print(f"Human-readable report: {completion.get('concise_markdown_report') or completion['report']}")
    print(f"Detailed audit report: {completion.get('full_markdown_report') or 'not generated'}")
    print(f"JSON report: {completion.get('json_report') or completion['report']}")
    print(f"Latest draft: {completion.get('latest_draft') or 'not projected'}")
    print(
        "Published report: "
        + (
            str(completion.get("published_report"))
            if completion.get("published_report")
            else "not published — "
            + (
                "strict verification not requested (add --strict-audit-integrity)"
                if not completion.get("strict_verification_requested")
                else "strict verification failed"
                if not completion.get("strict_verification_passed")
                else "scientific validation is incomplete or material claims remain unresolved"
            )
        )
    )
    print("Cache reuse: " + json.dumps(completion.get("cache_reuse_status") or {}, sort_keys=True))
    print(f"Exit status: {completion['exit_status']}")
    return completion_path


def run_pipeline(args):
    apply_pipeline_mode(args)
    evidence_audit.configure_llm_judge_runtime_limits(
        max_live_calls_total=getattr(args, "max_live_llm_calls_total", 60),
        max_timeouts=getattr(args, "max_llm_timeouts_per_run", 3),
        disable_after_timeout_rate=getattr(args, "disable_live_llm_after_timeout_rate", 0.75),
    )
    started = time.perf_counter()
    timing_rows = []
    reports_dir = Path(args.reports_dir)
    requested_outputs_root = Path(args.outputs_dir)
    run_started_at_utc = utc_now()
    args.current_run_started_at_utc = run_started_at_utc
    args.current_run_id = f"run-{uuid.uuid4().hex}"
    layout = build_output_layout(
        requested_outputs_root,
        args.current_run_id,
        structured=bool(getattr(args, "structured_outputs", False)),
        cache_root=getattr(args, "cache_root", None),
    )
    configure_runtime_storage(args, layout)
    screening_configuration = independent_sequence_screen_configuration(args)
    args.screening_capability_snapshot = (
        screening_capabilities.discover_screening_capabilities(
            screening_configuration,
        )
    )
    screening_capability_path = (
        layout.workspace / "screening_capabilities.json"
    )
    screening_capability_path.write_text(
        json.dumps(
            args.screening_capability_snapshot,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    evidence_audit.reset_llm_run_resource_state(args.current_run_id)
    evidence_audit.LLM_JUDGE_CACHE_ENABLED = not bool(getattr(args, "no_llm_judge_cache", False))
    evidence_audit.LLM_JUDGE_REFRESH_CACHE = bool(getattr(args, "refresh_llm_judge_cache", False))
    outputs_dir = layout.workspace
    cache_reuse_status = (
        seed_workspace_from_latest_draft(layout)
        if not getattr(args, "full_clean_rebuild", False)
        and (
            getattr(args, "use_existing_cache", False)
            or getattr(args, "cached_report_only", False)
            or getattr(args, "skip_fetch", False)
        )
        else {"seeded": False, "reason": "clean_run_or_cache_reuse_not_requested", "files": []}
    )
    if getattr(args, "full_clean_rebuild", False):
        targeted_snapshot_dir = outputs_dir / "targeted_fetch_metadata"
        if targeted_snapshot_dir.exists():
            shutil.rmtree(targeted_snapshot_dir)
    if getattr(args, "cached_report_only", False) or (
        getattr(args, "skip_fetch", False)
        and not (getattr(args, "use_llm_judge", False) or getattr(args, "use_qwen8_judge", False))
    ):
        print("Running cached/reused report mode. No fresh evidence improvement or LLM judging will be performed.")

    score_files = fetch_papers.discover_report_score_files(reports_dir)
    if not score_files:
        raise FileNotFoundError(f"No *_score.json files found in {reports_dir}")
    customer_scope, scoped_score_files = filter_score_files_for_customer_scope(
        score_files,
        min_genomic_safety_score=getattr(args, "min_genomic_safety_score", DEFAULT_MIN_GENOMIC_SAFETY_SCORE),
    )
    run_context = scientific_run_context.build_scientific_run_context(
        run_id=args.current_run_id,
        reports_dir=reports_dir,
        output_root=layout.root,
        run_directory=layout.run_dir,
        cache_root=layout.cache_root,
        traces_dir=layout.traces,
        score_files=scoped_score_files,
        bounded_candidate_workers=min(
            max(1, int(getattr(args, "targeted_fetch_workers", 1) or 1)),
            max(1, len(scoped_score_files)),
        ),
        audit_scope=(
            "genomic_safety_schema_parent_only"
            if getattr(args, "genomic_safety_only", False)
            else "all_schema_declared_score_parents"
        ),
    )
    args.scientific_run_context = run_context.to_dict()
    args.run_input_manifest = build_run_level_input_manifest(
        scoped_score_files,
        reports_dir,
    )
    args.scientific_run_context["run_input_manifest"] = dict(
        args.run_input_manifest
    )
    scientific_run_context_path = layout.traces / "scientific_run_context.json"
    scientific_run_context_path.write_text(
        json.dumps(args.scientific_run_context, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    args._llm_query_replanner_items = []
    preserved_last_valid_client_output = False
    summary = {
        "run_id": args.current_run_id,
        "started_at_utc": run_started_at_utc,
        "reports_dir": str(reports_dir),
        "outputs_dir": str(outputs_dir),
        "outputs_root": str(layout.root),
        "output_layout": layout.to_dict(),
        "cache_reuse_status": cache_reuse_status,
        "cache_policy": build_customer_cache_policy(args),
        "screening_capabilities": args.screening_capability_snapshot,
        "screening_capability_artifact": str(screening_capability_path),
        "scientific_run_context": args.scientific_run_context,
        "run_input_manifest": args.run_input_manifest,
        "scientific_run_context_artifact": str(scientific_run_context_path),
        "score_files": [str(p) for p in score_files],
        "customer_scope": customer_scope,
        "phases": {},
    }

    if args.fetch_first:
        fetch_start = time.time()
        summary["phases"]["broad_fetch"] = run_fetch_phase(args)
        timing_rows.append({
            "sample": None,
            "stage": "broad_fetch",
            "seconds": round(time.time() - fetch_start, 3),
            "skipped": bool(summary["phases"]["broad_fetch"].get("skipped")),
            "number_of_targeted_fetches_run": 0,
        })
    else:
        summary["phases"]["broad_fetch"] = {
            "skipped": True,
            "reason": "Score-first default defers online fetching until the evidence need plan.",
        }
        timing_rows.append({
            "sample": None,
            "stage": "broad_fetch",
            "seconds": 0,
            "skipped": True,
            "number_of_targeted_fetches_run": 0,
        })

    summary["phases"]["preflight_audit"] = run_audit_phase(
        args,
        scoped_score_files,
        phase_name="preflight_audit",
        audit_mode="plan_only",
    )
    timing_rows.extend(summary["phases"]["preflight_audit"].get("timing", []))
    for excluded in customer_scope.get("excluded", []):
        timing_rows.append({
            "sample": excluded.get("sample"),
            "stage": "preflight_audit",
            "seconds": 0,
            "skipped": True,
            "skip_reason": excluded.get("reason"),
            "genomic_safety_score": excluded.get("genomic_safety_score"),
            "minimum_genomic_safety_score": excluded.get("minimum_genomic_safety_score"),
            "llm_judge_calls": 0,
            "llm_judge_cache_hits": 0,
            "llm_judge_cache_misses": 0,
            "number_of_missing_evidence_requests_generated": 0,
            "number_of_targeted_fetches_run": 0,
        })

    score_file_by_path = {str(p): p for p in scoped_score_files}
    max_iterations = int(getattr(args, "max_targeted_iterations", 1) or 1)
    if not getattr(args, "iterative", False):
        max_iterations = 1
    max_iterations = max(1, max_iterations)
    base_max_iterations = min(
        max_iterations,
        int(getattr(args, "base_max_targeted_iterations", max_iterations) or max_iterations),
    )
    adaptive_max_iterations = max(
        max_iterations,
        int(getattr(args, "adaptive_max_targeted_iterations", max_iterations) or max_iterations),
    )
    if getattr(args, "adaptive_extension_enabled", False) and getattr(args, "iterative", False):
        max_iterations = adaptive_max_iterations
    iterative_state = {
        "enabled": bool(getattr(args, "iterative", False)),
        "iterative_fetch_enabled": bool(getattr(args, "enable_iterative_fetch", False)),
        "disabled_reason": getattr(args, "iterative_fetch_disabled_reason", None),
        "max_targeted_iterations": max_iterations,
        "base_max_targeted_iterations": base_max_iterations,
        "adaptive_max_targeted_iterations": adaptive_max_iterations,
        "adaptive_extension_enabled": bool(getattr(args, "adaptive_extension_enabled", False)),
        "adaptive_extension_granted": False,
        "adaptive_extension_reasons": [],
        "adaptive_extension_denied": [],
        "base_budget_used": {},
        "hard_global_budget_exhausted": False,
        "no_novel_strategy": False,
        "literature_not_resolvable": [],
        "direct_candidate_found": False,
        "target_reached": False,
        "iterations_run": 0,
        "stop_reason": None,
        "claim_traces": [],
        "evidence_processing_priority": [],
        "adaptive_claim_contracts": adaptive_claim_contracts(scoped_score_files),
        "adaptive_evidence_allocation": adaptive_evidence_allocator.new_ledger(args),
    }
    reusable_post_fetch_full_audits = {}
    prior_iteration_outcomes = {}

    # Existing accepted records are work already paid for.  Drain their
    # full-text/applicability queue before generating the first new query.
    existing_evidence_phase = {"completed": []}
    existing_evidence_score_files = []
    base_dir = Path(args.reports_dir).resolve().parent
    for score_file in scoped_score_files:
        sample = sample_from_score(score_file)
        metadata_path = metadata_file_for_sample(base_dir, sample)
        if metadata_path.exists():
            metadata_payload = load_json_file(metadata_path) or {}
            saved_evidence_files = [
                path for path in metadata_path.parent.rglob("*")
                if path.is_file()
                and path.name != "metadata.json"
                and path.suffix.lower() in {
                    ".txt", ".pdf", ".xml", ".html", ".htm",
                }
            ]
            if not (
                metadata_payload.get("records")
                or metadata_payload.get("accepted_records")
                or saved_evidence_files
            ):
                continue
            existing_evidence_score_files.append(score_file)
            existing_evidence_phase["completed"].append({
                "sample": sample,
                "archive_dir": str(metadata_path.parent),
                "auto_evidence_dir": str(metadata_path.parent),
                "loaded_or_reused": "reused",
                "saved_evidence_file_count": len(saved_evidence_files),
            })
    if existing_evidence_score_files:
        existing_evidence_audit = run_audit_phase(
            args,
            existing_evidence_score_files,
            phase_name="existing_evidence_audit",
            force=False,
            audit_mode="full",
        )
        summary["phases"]["existing_evidence_audit"] = existing_evidence_audit
        timing_rows.extend(existing_evidence_audit.get("timing") or [])
        for completed_audit in existing_evidence_audit.get("completed") or []:
            if not completed_audit.get("skipped") and not completed_audit.get("skipped_unchanged_sample"):
                reusable_post_fetch_full_audits[completed_audit.get("sample")] = {
                    "stage": "existing_evidence_audit",
                    "completed": completed_audit,
                }
    initial_processing_gate = evidence_processing_backlog(outputs_dir, existing_evidence_phase)
    initial_processing_gate["iteration"] = 0
    iterative_state["evidence_processing_priority"].append(initial_processing_gate)
    if not initial_processing_gate["clear_for_replan"]:
        initial_backlog_result = process_evidence_processing_backlog(
            args, initial_processing_gate, existing_evidence_phase, score_file_by_path,
        )
        iterative_state.setdefault("backlog_processing", []).append({
            "iteration": 0,
            **initial_backlog_result,
        })
        timing_rows.extend((initial_backlog_result.get("audit_phase") or {}).get("timing") or [])
        for completed_audit in (initial_backlog_result.get("audit_phase") or {}).get("completed") or []:
            if not completed_audit.get("skipped") and not completed_audit.get("skipped_unchanged_sample"):
                reusable_post_fetch_full_audits[completed_audit.get("sample")] = {
                    "stage": "backlog_judgment_audit",
                    "completed": completed_audit,
                }
        if not initial_backlog_result["clear_for_replan"]:
            iterative_state["stop_reason"] = "existing_evidence_processing_incomplete"
            iterative_state["pending_evidence_processing"] = initial_backlog_result["pending_after"]

    for iteration in range(1, max_iterations + 1):
        if iterative_state.get("stop_reason") == "existing_evidence_processing_incomplete":
            pause_reason = (
                "Existing evidence must reach a terminal applicability/full-text judgment "
                "before new searching."
            )
            evidence_need_plan = build_paused_evidence_need_plan(
                args,
                iteration,
                pause_reason,
            )
            summary["phases"]["evidence_need_plan"] = {
                "skipped": True,
                "reason": pause_reason,
                "iteration": iteration,
                "path": str(outputs_dir / "evidence_need_plan.json"),
                "targeted_fetch_required_count": 0,
                "query_deduplication": evidence_need_plan["query_deduplication"],
            }
            summary["phases"]["targeted_fetch"] = {
                "skipped": True,
                "reason": "new_search_paused_for_existing_evidence_processing",
                "completed": [],
                "failures": [],
            }
            break
        if iteration > base_max_iterations and iterative_state.get("adaptive_extension_granted"):
            args.max_records_per_iteration = int(getattr(args, "adaptive_max_records_per_iteration", 8) or 8)
            args.max_records_per_claim = int(getattr(args, "adaptive_max_records_per_iteration", 8) or 8)
            args.max_sources_per_claim = int(getattr(args, "adaptive_max_records_per_iteration", 8) or 8)
            args.max_fulltexts_per_claim = int(getattr(args, "adaptive_max_fulltexts_per_claim", 3) or 3)
            args.max_fulltext_per_claim = int(getattr(args, "adaptive_max_fulltexts_per_claim", 3) or 3)
            args.max_live_llm_per_claim = int(getattr(args, "adaptive_max_live_llm_per_claim", 2) or 2)
            args.max_llm_triage_calls_per_claim = 2
        suffix = "" if iteration == 1 else f"_iter{iteration}"
        plan_start = time.time()
        evidence_need_plan = build_evidence_need_plan(
            args,
            scoped_score_files,
            iteration=iteration,
            prior_iteration_outcomes=prior_iteration_outcomes,
        )
        for event in evidence_need_plan.get("query_cap_events") or []:
            if int(event.get("query_pairs_remaining") or 0) == 0 and int(event.get("dropped_query_pairs") or 0) > 0:
                iterative_state["hard_global_budget_exhausted"] = True
        for sample_plan in evidence_need_plan.get("samples") or []:
            for request in sample_plan.get("requests") or []:
                claim_id = request.get("claim_id")
                if claim_id:
                    iterative_state["base_budget_used"][claim_id] = int(
                        iterative_state["base_budget_used"].get(claim_id, 0)
                    ) + len(request.get("suggested_queries") or [])
        plan_seconds = round(time.time() - plan_start, 3)
        plan_phase = {
            "skipped": False,
            "iteration": iteration,
            "path": str(outputs_dir / "evidence_need_plan.json"),
            "seconds": plan_seconds,
            "targeted_fetch_required_count": evidence_need_plan.get("targeted_fetch_required_count", 0),
            "targeted_score_files": evidence_need_plan.get("targeted_score_files", []),
            "query_deduplication": evidence_need_plan.get("query_deduplication", {}),
        }
        summary["phases"][f"evidence_need_plan{suffix}"] = plan_phase
        if iteration == 1:
            summary["phases"]["evidence_need_plan"] = plan_phase
        timing_rows.append({
            "sample": None,
            "stage": f"evidence_need_plan{suffix}",
            "seconds": plan_seconds,
            "skipped": False,
            "targeted_fetch_required_count": evidence_need_plan.get("targeted_fetch_required_count", 0),
            "queries_generated": evidence_need_plan.get("query_deduplication", {}).get("planned_query_pairs", 0),
            "queries_deduplicated": evidence_need_plan.get("query_deduplication", {}).get("deduplicated_queries", 0),
        })
        if (
            iteration == 1
            and getattr(args, "full_clean_rebuild_requested", False)
            and int(evidence_need_plan.get("targeted_fetch_required_count") or 0) == 0
            and not getattr(args, "force_literature_fetch", False)
            and getattr(args, "precision_profile", "standard") != "literature-90"
        ):
            warning = (
                "full-clean rebuilt/revalidated artifacts but no new literature fetch is planned; "
                "use --force-literature-fetch or --precision-profile literature-90 "
                "--include-optional-separator-evidence to force fresh literature gathering."
            )
            print(f"Warning: {warning}")
            plan_phase["full_clean_no_fresh_literature_warning"] = warning

        targeted_fetch_start = time.time()
        targeted_fetch_phase = run_targeted_fetch_phase(
            args,
            evidence_need_plan,
            score_file_by_path,
            iteration=iteration,
        )
        summary["phases"][f"targeted_fetch{suffix}"] = targeted_fetch_phase
        if iteration == 1:
            summary["phases"]["targeted_fetch"] = targeted_fetch_phase
        timing_rows.append({
            "sample": None,
            "stage": f"targeted_fetch{suffix}",
            "seconds": round(time.time() - targeted_fetch_start, 3),
            "skipped": bool(targeted_fetch_phase.get("skipped")),
            "number_of_targeted_fetches_run": len(targeted_fetch_phase.get("completed", [])),
            "queries_deduplicated": evidence_need_plan.get("query_deduplication", {}).get("deduplicated_queries", 0),
        })

        triage_start = time.time()
        triage_phase = run_llm_borderline_triage_phase(args, targeted_fetch_phase, iteration)
        summary["phases"][f"llm_borderline_triage{suffix}"] = triage_phase
        if iteration == 1:
            summary["phases"]["llm_borderline_triage"] = triage_phase
        timing_rows.append({
            "sample": None,
            "stage": f"llm_borderline_triage{suffix}",
            "seconds": round(time.time() - triage_start, 3),
            "skipped": not bool(triage_phase.get("llm_triage_calls_attempted") or triage_phase.get("llm_triage_cache_hits")),
            "llm_triage_candidates": triage_phase.get("llm_triage_candidates", 0),
            "llm_triage_calls_attempted": triage_phase.get("llm_triage_calls_attempted", 0),
        })

        iteration_traces, current_iteration_outcomes = build_iteration_fetch_traces(
            targeted_fetch_phase,
            iteration,
            max_iterations if iterative_state.get("adaptive_extension_granted") else base_max_iterations,
        )
        iterative_state["claim_traces"].extend(iteration_traces)
        if current_iteration_outcomes:
            for claim_id, outcome in current_iteration_outcomes.items():
                previous = prior_iteration_outcomes.get(claim_id) or {}
                outcome["query_history"] = list(dict.fromkeys(
                    list(previous.get("query_history") or [])
                    + list(outcome.get("query_history") or [])
                ))
            prior_iteration_outcomes = current_iteration_outcomes
            if any(
                int(outcome.get("records_after_directness_filter") or 0) > 0
                for outcome in current_iteration_outcomes.values()
            ):
                iterative_state["direct_candidate_found"] = True

        iterative_state["iterations_run"] = iteration
        if targeted_fetch_phase.get("skipped"):
            retry_outcomes = current_iteration_outcomes or prior_iteration_outcomes
            record_adaptive_round(
                args, iterative_state, iteration_traces,
                retry_outcomes, iteration,
            )
            retryable_claims = [
                claim_id for claim_id, outcome in retry_outcomes.items()
                if int(outcome.get("records_after_directness_filter") or 0) == 0
            ]
            if (
                retryable_claims
                and iteration < max_iterations
                and bool(getattr(args, "iterative", False))
            ):
                if iteration < base_max_iterations:
                    iterative_state["stop_reason"] = None
                    iterative_state["retryable_claims_after_iteration"] = retryable_claims
                    continue
                granted, decisions = allocate_adaptive_extensions(
                    args, iterative_state, retry_outcomes, iteration, started,
                )
                if granted:
                    iterative_state["stop_reason"] = None
                    iterative_state["retryable_claims_after_iteration"] = retryable_claims
                    continue
                iterative_state["no_novel_strategy"] = True
                refusal_reasons = {row.get("extension_reason") for row in decisions}
                iterative_state["stop_reason"] = (
                    "global_hard_guard_reached"
                    if "global_hard_guard_reached" in refusal_reasons else
                    "technical_capability_blocker"
                    if "technical_capability_blocker" in refusal_reasons else
                    "automated_routes_exhausted_after_stagnation"
                )
            elif iteration > 1 and retry_outcomes:
                iterative_state["stop_reason"] = "literature_cannot_resolve_claim"
            else:
                iterative_state["stop_reason"] = targeted_fetch_phase.get("reason") or "no_high_priority_actionable_requests"
            post_fetch_phase = {
                "skipped": True,
                "reason": "No targeted fetch accepted new records.",
                "completed": [],
                "failures": [],
            }
            summary["phases"][f"post_fetch_audit{suffix}"] = post_fetch_phase
            if iteration == 1:
                summary["phases"]["post_fetch_audit"] = post_fetch_phase
            break

        reaudit_score_files = [
            score_file_by_path[path]
            for path in targeted_fetch_phase.get("reaudit_score_files", [])
            if path in score_file_by_path
        ]
        if reaudit_score_files:
            post_fetch_phase = run_audit_phase(
                args,
                reaudit_score_files,
                phase_name=f"post_fetch_audit{suffix}",
                force=True,
                audit_mode="full",
            )
            timing_rows.extend(post_fetch_phase.get("timing", []))
        else:
            post_fetch_phase = {
                "skipped": True,
                "reason": "No targeted fetch accepted claim-affecting records.",
                "completed": [],
                "failures": [],
            }
            iterative_state["stop_reason"] = "no_new_evidence"

        summary["phases"][f"post_fetch_audit{suffix}"] = post_fetch_phase
        if iteration == 1:
            summary["phases"]["post_fetch_audit"] = post_fetch_phase
        for completed_audit in post_fetch_phase.get("completed", []) or []:
            if (
                completed_audit.get("audit_mode", "full") == "full"
                and not completed_audit.get("skipped")
                and not completed_audit.get("skipped_unchanged_sample")
            ):
                reusable_post_fetch_full_audits[completed_audit.get("sample")] = {
                    "stage": f"post_fetch_audit{suffix}",
                    "completed": completed_audit,
                }

        post_audit_rederivation = (
            rederive_iteration_outcomes_after_audit(
                outputs_dir,
                iteration_traces,
                current_iteration_outcomes,
                iteration,
                max_iterations,
            )
        )
        iterative_state.setdefault(
            "post_audit_outcome_rederivations",
            [],
        ).append({
            "iteration": iteration,
            "claims": post_audit_rederivation,
        })
        record_adaptive_round(
            args, iterative_state, iteration_traces,
            current_iteration_outcomes, iteration,
        )

        processing_gate = evidence_processing_backlog(outputs_dir, targeted_fetch_phase)
        processing_gate["iteration"] = iteration
        iterative_state["evidence_processing_priority"].append(processing_gate)
        # Never issue a second search strategy while exact-phage evidence
        # recovered by the first strategy still needs a full-text attempt or
        # a passage-level claim judgment.  This is a control-flow invariant,
        # not a confidence or publication shortcut.
        if not processing_gate["clear_for_replan"]:
            backlog_result = process_evidence_processing_backlog(
                args, processing_gate, targeted_fetch_phase, score_file_by_path,
            )
            iterative_state.setdefault("backlog_processing", []).append({
                "iteration": iteration,
                **backlog_result,
            })
            timing_rows.extend((backlog_result.get("audit_phase") or {}).get("timing") or [])
            for completed_audit in (backlog_result.get("audit_phase") or {}).get("completed") or []:
                if not completed_audit.get("skipped") and not completed_audit.get("skipped_unchanged_sample"):
                    reusable_post_fetch_full_audits[completed_audit.get("sample")] = {
                        "stage": "backlog_judgment_audit",
                        "completed": completed_audit,
                    }
            if not backlog_result["clear_for_replan"]:
                # New searching remains paused, but the pipeline continues to
                # final validation/reporting with an explicit technical work
                # state instead of mislabelling this scientific exhaustion.
                iterative_state["stop_reason"] = "backlog_processing_incomplete"
                iterative_state["pending_evidence_processing"] = backlog_result["pending_after"]
                break
            iterative_state["stop_reason"] = None

        if post_fetch_phase.get("skipped"):
            retryable_claims = [
                claim_id for claim_id, outcome in current_iteration_outcomes.items()
                if int(outcome.get("records_after_directness_filter") or 0) == 0
            ]
            if (
                iteration < max_iterations
                and bool(getattr(args, "iterative", False))
                and retryable_claims
            ):
                if iteration < base_max_iterations:
                    iterative_state["stop_reason"] = None
                    iterative_state["retryable_claims_after_iteration"] = retryable_claims
                    continue
                granted, decisions = allocate_adaptive_extensions(
                    args, iterative_state, current_iteration_outcomes,
                    iteration, started,
                )
                if granted:
                    iterative_state["stop_reason"] = None
                    iterative_state["retryable_claims_after_iteration"] = retryable_claims
                    continue
                iterative_state["no_novel_strategy"] = True
                refusal_reasons = {row.get("extension_reason") for row in decisions}
                iterative_state["stop_reason"] = (
                    "global_hard_guard_reached"
                    if "global_hard_guard_reached" in refusal_reasons else
                    "technical_capability_blocker"
                    if "technical_capability_blocker" in refusal_reasons else
                    "automated_routes_exhausted_after_stagnation"
                )
                break
            if iteration > 1 and current_iteration_outcomes:
                iterative_state["stop_reason"] = (
                    "zero_records_after_retry"
                    if all(int(outcome.get("records_found") or 0) == 0 for outcome in current_iteration_outcomes.values()) else
                    "no_direct_candidates_after_retry"
                    if all(int(outcome.get("records_after_directness_filter") or 0) == 0 for outcome in current_iteration_outcomes.values()) else
                    "query_budget_exhausted"
                )
            elif current_iteration_outcomes and all(
                int(outcome.get("records_after_directness_filter") or 0) > 0
                for outcome in current_iteration_outcomes.values()
            ):
                iterative_state["stop_reason"] = "direct_evidence_found"
            break
        if iteration >= base_max_iterations and iteration < max_iterations:
            granted, decisions = allocate_adaptive_extensions(
                args, iterative_state, current_iteration_outcomes,
                iteration, started,
            )
            if granted:
                iterative_state["stop_reason"] = None
                continue
            refusal_reasons = {row.get("extension_reason") for row in decisions}
            iterative_state["stop_reason"] = (
                "global_hard_guard_reached"
                if "global_hard_guard_reached" in refusal_reasons else
                "technical_capability_blocker"
                if "technical_capability_blocker" in refusal_reasons else
                "automated_routes_exhausted_after_stagnation"
            )
            iterative_state["no_novel_strategy"] = True
            break
        if iteration == max_iterations:
            if iterative_state.get("hard_global_budget_exhausted"):
                iterative_state["stop_reason"] = "global_hard_guard_reached"
            elif current_iteration_outcomes and all(
                int(outcome.get("records_found") or 0) == 0
                for outcome in current_iteration_outcomes.values()
            ):
                iterative_state["stop_reason"] = "automated_routes_exhausted_after_stagnation"
            elif current_iteration_outcomes and all(
                int(outcome.get("records_after_directness_filter") or 0) == 0
                for outcome in current_iteration_outcomes.values()
            ):
                iterative_state["stop_reason"] = "evidence_found_but_not_claim_resolving"
            else:
                # Reaching the adaptive safety ceiling is not itself a
                # scientific terminal state.  Preserve the claim-level
                # uncertainty and require a materially new strategy before
                # calling the literature route exhausted.
                iterative_state["no_novel_strategy"] = True
                iterative_state["stop_reason"] = "automated_routes_exhausted_after_stagnation"

    if not iterative_state["stop_reason"]:
        iterative_state["stop_reason"] = "completed_single_pass"
    allocation_path = outputs_dir / "adaptive_evidence_allocation.json"
    gain_path = outputs_dir / "evidence_gain_by_round.json"
    allocation_path.write_text(
        json.dumps(iterative_state["adaptive_evidence_allocation"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    gain_path.write_text(
        json.dumps({
            "schema_version": adaptive_evidence_allocator.SCHEMA_VERSION,
            "decision_owner": adaptive_evidence_allocator.DECISION_OWNER,
            "rounds": iterative_state["adaptive_evidence_allocation"].get("evidence_gain_rounds") or [],
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    iterative_state["adaptive_evidence_allocation_path"] = str(allocation_path)
    iterative_state["evidence_gain_by_round_path"] = str(gain_path)
    summary["phases"]["iterative"] = iterative_state

    # Reconcile the final plan with the fetch manifest before audits/reporting.
    # This keeps executed slots, backend fan-out, and replan variants in one
    # canonical ledger without treating planning metadata as evidence.
    evidence_need_plan = reconcile_evidence_need_plan_with_fetch_manifest(
        args,
        load_json_file(outputs_dir / "evidence_need_plan.json"),
    )

    rag_execution_plan = prepare_rag_execution_plan(args, scoped_score_files)
    summary["phases"]["rag_execution_plan"] = rag_execution_plan
    timing_rows.extend(rag_timing_rows(rag_execution_plan))

    final_audit_phase = run_final_validation_phase(
        args,
        scoped_score_files,
        reusable_full_audits=reusable_post_fetch_full_audits,
        rag_execution_plan=rag_execution_plan,
    )
    summary["phases"]["final_validation_audit"] = final_audit_phase
    timing_rows.extend(final_audit_phase.get("timing", []))

    write_pipeline_execution_context(args, outputs_dir)
    write_pipeline_state(
        outputs_dir,
        summary,
        timing_rows,
        started,
        "canonical_state_finalized_for_report",
    )

    summary["last_valid_report_snapshot"] = snapshot_last_valid_report(outputs_dir)
    compare_start = time.time()
    summary["phases"]["compare"] = run_compare_phase(args)
    compare_seconds = round(time.time() - compare_start, 3)
    summary["phases"]["compare"]["seconds"] = compare_seconds
    summary["report_generation_runtime_seconds"] = compare_seconds
    timing_rows.append({
        "sample": None,
        "stage": "compare_scores",
        "seconds": compare_seconds,
        "skipped": bool(summary["phases"]["compare"].get("skipped")),
    })
    verifier_start = time.time()
    summary["phases"]["audit_integrity_verification"] = run_audit_integrity_phase(args)
    verifier_seconds = round(time.time() - verifier_start, 3)
    summary["phases"]["audit_integrity_verification"]["seconds"] = verifier_seconds
    summary["verifier_runtime_seconds"] = verifier_seconds
    timing_rows.append({
        "sample": None,
        "stage": "audit_integrity_verification",
        "seconds": verifier_seconds,
        "skipped": bool(summary["phases"]["audit_integrity_verification"].get("skipped")),
    })
    final_verification = summary["phases"]["audit_integrity_verification"]
    report_generation_count = 0 if summary["phases"]["compare"].get("skipped") else 1
    verifier_count = 0 if final_verification.get("skipped") else 1
    summary["report_generation_count"] = report_generation_count
    summary["verifier_count"] = verifier_count
    integrity_valid = bool(
        getattr(args, "strict_audit_integrity", False)
        and not final_verification.get("skipped")
        and final_verification.get("passed") is True
    )
    completion = build_run_completion(
        outputs_dir,
        summary["run_id"],
        time.perf_counter() - started,
        integrity_valid=integrity_valid,
        timing_rows=timing_rows,
        execution_summary=summary,
    )
    summary.update({
        "integrity_valid": completion["integrity_valid"],
        "audit_complete": completion["audit_complete"],
        "client_publishable": completion["client_publishable"],
        "exit_status": completion["exit_status"],
        "completion": completion,
    })
    final_status = (
        "completed" if completion["exit_status"] == 0 else
        "verified_incomplete_draft" if completion["exit_status"] == 2 else
        "failed_integrity_verification" if getattr(args, "strict_audit_integrity", False) else
        "integrity_unverified"
    )
    completed_snapshot, summary_path, timing_path = write_pipeline_state(
        outputs_dir,
        summary,
        timing_rows,
        started,
        final_status,
    )
    summary.update(completed_snapshot)
    canonical_finalized_at_utc = utc_now()
    completion = build_run_completion(
        outputs_dir,
        summary["run_id"],
        time.perf_counter() - started,
        integrity_valid=integrity_valid,
        timing_rows=timing_rows,
        execution_summary=summary,
    )
    summary.update({
        "integrity_valid": completion["integrity_valid"],
        "audit_complete": completion["audit_complete"],
        "client_publishable": completion["client_publishable"],
        "exit_status": completion["exit_status"],
        "completion": completion,
    })
    completion["runtime_seconds"] = round(float(summary["elapsed_seconds"]), 3)
    completion["pipeline_summary"] = str(summary_path)
    completion["timing_report"] = str(timing_path)
    summary["completion"] = completion
    write_pipeline_state(outputs_dir, summary, timing_rows, started, final_status)
    completion, projection, sidecar, semantic_errors = finalize_canonical_outputs(
        layout,
        summary,
        final_verification,
        completion,
        finalized_at_utc=canonical_finalized_at_utc,
    )
    summary.update({
        "integrity_valid": completion["integrity_valid"],
        "audit_complete": completion["audit_complete"],
        "client_publishable": completion["client_publishable"],
        "exit_status": completion["exit_status"],
        "completion": completion,
        "output_projection": projection,
        "finalization_errors": semantic_errors,
        "canonical_run_state": load_json_file(
            outputs_dir / "audit_integrity_artifacts" / "canonical_run_state.json"
        ) or {},
    })
    summary["phases"]["verification_sidecar"] = sidecar
    return summary


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Audit score reports first, plan evidence needs, run targeted paper fetches "
            "only for unresolved policy-approved gaps, then validate the ranking."
        )
    )
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR), help="Directory containing *_score.json files. Default: reports/.")
    parser.add_argument("--outputs-dir", default=str(OUTPUTS_DIR), help="Project output root. New runs are written below runs/<run_id>/ and projected to latest/.")
    parser.add_argument("--cache-root", default=None, help="Durable cache root. Default: cache/ beneath the project output root.")
    parser.add_argument("--legacy-flat-outputs", dest="structured_outputs", action="store_false", help="Compatibility mode for direct script integrations; new customer runs should use the default structured layout.")
    parser.add_argument("--organize-legacy-outputs", action="store_true", help="Index legacy top-level artifacts in a non-destructive migration manifest and exit.")
    parser.set_defaults(structured_outputs=True)
    parser.add_argument(
        "--mode",
        choices=PIPELINE_MODES,
        default="research",
        help=(
            "Validation mode. validate reuses cached backend audits and writes maturity-gated reports without fetch/LLM; "
            "research runs targeted claim-specific fetch/audit; evidence-improve uses conservative bounded targeted review; "
            "deep-research raises targeted query budget and enables bounded local judgment unless explicitly disabled."
        ),
    )

    parser.add_argument("--skip-fetch", action="store_true", help="Do not run broad or targeted online fetches; use existing local/archive evidence.")
    parser.add_argument("--skip-audit", action="store_true", help="Do not regenerate per-phage audit files.")
    parser.add_argument("--skip-compare", action="store_true", help="Do not regenerate ranking comparison outputs.")
    parser.add_argument(
        "--run-profile",
        choices=["ranking-reliability", "full-phage-literature-profile"],
        default="ranking-reliability",
        help="Audit profile. ranking-reliability is ranking-first and bounded; full-phage-literature-profile opts into broader per-phage literature profiling.",
    )
    parser.add_argument("--precision-profile", choices=["standard", "literature-90"], default="standard", help="Precision behavior. literature-90 actively attempts 0.90 literature confirmation for targetable report claims.")
    parser.add_argument("--attempt-literature-90-for-targetable-claims", action="store_true", help="Attempt 0.90 literature confirmation for literature-targetable claims that matter to the report.")
    parser.add_argument("--speed-profile", choices=["fast", "standard", "deep", "full-clean"], default="standard", help="Runtime profile preset. Default: standard.")
    parser.add_argument("--speed-debug-profile", action="store_true", help="Fail strict integrity verification if runtime profiling leaves more than 5%% or 10 seconds unaccounted.")
    parser.add_argument("--report-audience", choices=["client", "developer"], default="client", help="Report audience metadata. Default: client.")
    parser.add_argument("--cached-report-only", action="store_true", help="Reuse existing audit artifacts and only render/verify the ranking report.")
    parser.add_argument("--fetch-missing-ranking-critical", action="store_true", help="Fetch only missing evidence that can affect ranking-critical claims or pairwise relations.")
    parser.add_argument("--full-clean-rebuild", action="store_true", help="Force an expensive clean rebuild: refresh fetches/caches/audits and rerun the local judge.")
    parser.add_argument("--force-literature-fetch", action="store_true", help="Force a fresh targeted literature-fetch pass for policy-fetchable ranking gaps.")
    parser.add_argument("--include-optional-separator-evidence", action="store_true", help="Opt in to fetching optional host/therapeutic separator gaps in ranking-reliability mode.")
    parser.add_argument("--use-existing-cache", action="store_true", help="Prefer existing local caches where valid. This is the default unless full clean rebuild is requested.")
    parser.add_argument("--no-embedding-cache-reuse", action="store_true", help="Recompute every scheduled embedding for a cold validation while preserving unrelated keyed cache entries.")
    parser.add_argument("--no-global-cache-refresh", action="store_true", help="Do not refresh broad literature or embedding caches; only use targeted ranking-critical work.")
    parser.add_argument("--ranking-first", action="store_true", help="Explicitly run the ranking-first score/provenance -> evidence-gap -> pairwise-validation workflow.")
    parser.add_argument("--fetch-ranking-critical-only", action="store_true", help="Fetch only evidence that can affect ranking reliability.")
    parser.add_argument("--skip-non-ranking-critical-claims", action="store_true", help="Do not spend fetch/improvement budget on claims that cannot change inclusion, exclusion, score reliability, hard safety tier, pairwise order, or soft-tie status.")
    parser.add_argument("--verify-audit-integrity", action="store_true", help="Record that anti-fake audit integrity verification is expected after report generation.")
    parser.add_argument("--strict-audit-integrity", action="store_true", help="Record that audit integrity verification should fail closed in strict mode.")
    parser.add_argument("--report-detail", choices=["summary", "standard", "full"], default="standard", help="Ranking Markdown detail level. Default: standard.")
    parser.add_argument("--force-audit", action="store_true", help="Rerun audits even when the run manifest says existing outputs are unchanged.")
    parser.add_argument("--force-fetch", action="store_true", help="Ignore outputs/fetch_attempt_manifest.json retry windows and rerun targeted searches.")
    parser.add_argument("--force-research", action="store_true", help="Alias for forcing bounded evidence-improvement attempts despite recent claim/query cache entries.")
    parser.add_argument("--fetch-first", action="store_true", help="Run the legacy broad all-report paper fetch before score-first preflight.")
    parser.add_argument("--iterative", action="store_true", help="Repeat all-report targeted fetch and affected-sample re-audit until convergence or max iterations.")
    parser.add_argument("--enable-iterative-fetch", action="store_true", help="Enable bounded iterative targeted fetching; also enabled by effective literature-90 precision.")
    parser.add_argument("--disable-iterative-fetch", action="store_true", help="Explicitly disable iterative fetching even in effective literature-90 mode; the reason is recorded for strict verification.")
    parser.add_argument("--max-targeted-iterations", type=int, default=2, help="Maximum all-report targeted fetch/re-audit iterations when --iterative is enabled. Default: 2.")
    parser.add_argument("--max-fetch-iterations-per-claim", type=int, default=None, help="Precision-mode cap for targeted fetch iterations per claim. Default: 2 when supplied by literature-90 runs.")
    parser.add_argument("--max-queries-per-iteration", type=int, default=6, help="Maximum targeted backend queries per iteration. Default: 6.")
    parser.add_argument("--max-records-per-iteration", type=int, default=None, help="Precision-mode cap for records reviewed per iteration.")
    parser.add_argument("--max-fulltexts-per-claim", type=int, default=None, help="Precision-mode cap for full texts reviewed per claim.")
    parser.add_argument("--max-live-llm-per-claim", type=int, default=None, help="Precision-mode cap for live LLM finalist judgments per claim.")
    parser.add_argument("--max-evidence-runtime-seconds", type=int, default=2700, help="Hard whole-run evidence runtime guard. Default: 2700.")
    parser.add_argument("--max-backend-requests-total", type=int, default=600, help="Generous whole-run backend-request budget. Default: 600.")
    parser.add_argument("--max-iterations-per-leaf", type=int, default=None, help="Opt in to an adaptive evidence-iteration cap per required score leaf.")
    parser.add_argument("--max-fulltexts-per-leaf", type=int, default=None, help="Opt in to a full-text escalation cap per required score leaf.")
    parser.add_argument("--max-llm-replans-per-leaf", type=int, default=None, help="Opt in to an LLM replan cap per required score leaf.")
    parser.add_argument(
        "--min-genomic-safety-score",
        type=float,
        default=DEFAULT_MIN_GENOMIC_SAFETY_SCORE,
        help=(
            "Only audit/fetch/validate phages with genomic_safety_score at or above this threshold. "
            f"Default: {DEFAULT_MIN_GENOMIC_SAFETY_SCORE}."
        ),
    )

    parser.add_argument("--fetch-workers", type=int, default=3, help="Concurrent workers for the fetch phase only.")
    parser.add_argument("--targeted-fetch-workers", type=int, default=1, help="Concurrent workers for score-first targeted fetches. Default: 1, which keeps NCBI requests within the public rate limit.")
    parser.add_argument("--audit-workers", type=int, default=4, help="Concurrent deterministic audit workers. LLM judge work remains serialized. Default: 4.")
    parser.add_argument("--fetch-retry-after-days", type=int, default=DEFAULT_FETCH_RETRY_AFTER_DAYS, help=f"Days to wait before retrying a no-useful-record targeted fetch. Default: {DEFAULT_FETCH_RETRY_AFTER_DAYS}.")
    parser.add_argument("--max-results", "--max-results-per-query", dest="max_results", type=int, default=8, help="Maximum Europe PMC/PubMed results to inspect per query during fetch. Default: 8.")
    parser.add_argument("--top-missing", type=int, default=5, help="Maximum PDF-required records to put in each actionable top CSV. Default: 5.")
    parser.add_argument("--no-reset-fetch", action="store_true", help="Do not reset per-sample batch fetch folders.")
    parser.add_argument("--max-queries-per-claim", type=int, default=2, help="Maximum targeted query-plan searches to run per unresolved claim. Default: 2.")
    parser.add_argument("--max-queries-per-pair", type=int, default=2, help="Maximum ranking-critical separator searches to run per pair. Default: 2.")
    parser.add_argument("--max-queries-per-candidate", type=int, default=None, help="Alias for claim-level query budget in ranking-first candidate audits.")
    parser.add_argument("--max-backend-queries-per-claim", type=int, default=None, help="Preferred cap for backend PubMed/Europe PMC query fan-out per claim.")
    parser.add_argument("--max-backend-queries-per-candidate", type=int, default=None, help="Alias for claim-level backend query fan-out cap.")
    parser.add_argument("--max-backend-queries-total", type=int, default=None, help="Whole-run backend query fan-out cap for targeted evidence planning.")
    parser.add_argument("--max-sources-per-claim", type=int, default=5, help="Maximum sources to review per claim during bounded evidence improvement. Default: 5.")
    parser.add_argument("--max-records-per-claim", type=int, default=None, help="Alias/preferred name for maximum records to review per claim. Default: 5.")
    parser.add_argument("--max-records-per-pair", type=int, default=5, help="Maximum ranking-critical records to inspect per pair. Default: 5.")
    parser.add_argument("--max-records-per-candidate", type=int, default=None, help="Alias for claim-level record budget in ranking-first candidate audits.")
    parser.add_argument("--max-llm-calls-per-claim", type=int, default=4, help="Soft LLM judgment allocation per unresolved claim. Default: 4.")
    parser.add_argument("--max-llm-judgments-per-claim", type=int, default=None, help="Alias/preferred name for maximum optional LLM judgments per claim. Default: 1.")
    parser.add_argument("--max-llm-judgments-per-pair", type=int, default=1, help="Soft optional LLM allocation per pair; it never clamps required score leaves. Default: 1.")
    parser.add_argument("--max-live-llm-calls-total", type=int, default=60, help="Hard total live LLM call guard for the whole run. Cached judge hits do not count. Default: 60.")
    parser.add_argument("--max-seconds-per-claim", type=int, default=2700, help="Soft claim scheduling allocation; only the global runtime is a hard guard. Default: 2700.")
    parser.add_argument("--max-seconds-per-pair", type=int, default=30, help="Wall-time budget per pair in ranking-first mode. Default: 30.")
    parser.add_argument("--max-seconds-per-candidate", type=int, default=None, help="Alias for claim-level runtime budget in ranking-first candidate audits.")
    parser.add_argument("--max-total-improvement-seconds", type=int, default=2700, help="Hard total evidence-improvement runtime guard. Default: 2700.")
    parser.add_argument("--max-total-runtime-seconds", type=int, default=None, help="Preferred alias for total bounded runtime budget. Default: 180 via --max-total-improvement-seconds.")
    parser.add_argument("--min-expected-confidence-gain", type=float, default=0.05, help="Skip evidence routes whose expected ranking-confidence gain is below this threshold. Default: 0.05.")
    parser.add_argument("--max-llm-timeouts-per-run", type=int, default=3, help="Pause after this many consecutive technical failures. Default: 3.")
    parser.add_argument("--max-llm-timeouts", type=int, default=None, help="Alias for --max-llm-timeouts-per-run.")
    parser.add_argument("--disable-live-llm-after-timeout-rate", type=float, default=0.75, help="Pause after a mature (at least four-attempt) timeout rate exceeds this value. Default: 0.75.")
    parser.add_argument("--literature-target-confidence", type=float, default=None, help="Literature confirmation target confidence. Alias for the customer-grade target; default: 0.90.")
    parser.add_argument("--max-literature-escalation-queries-per-claim", type=int, default=None, help="Tighten the per-claim literature escalation query cap.")
    parser.add_argument("--max-literature-escalation-records-per-claim", type=int, default=None, help="Tighten the per-claim literature escalation record cap.")
    parser.add_argument("--max-fulltext-per-claim", type=int, default=None, help="Maximum finalist full-text checks to record for a claim-level literature escalation.")
    parser.add_argument("--max-llm-finalists-per-claim", type=int, default=None, help="Maximum finalist records per claim eligible for optional LLM judgment.")
    parser.add_argument("--pairwise-scheduling", choices=["adjacent-first", "ranking-critical"], default="ranking-critical", help="Pairwise audit scheduling mode. Default: ranking-critical.")
    parser.add_argument("--max-pairs-to-audit", type=int, default=None, help="Maximum pairwise relations to audit before marking the rest budget-limited.")
    parser.add_argument("--deterministic-prefilter", action="store_true", default=True, help="Run deterministic duplicate/identity/domain prefilter before expensive judging. Default: enabled.")
    parser.add_argument("--judge-finalists-only", action="store_true", default=True, help="Only send direct-looking finalists, contradictions, separators, or manual-review triggers to the optional judge. Default: enabled.")
    parser.add_argument("--allow-non-finalist-llm-debug-judging", action="store_true", help="Developer-only escape hatch: permit strict verification of explicit non-finalist/rejected evidence LLM debug judging.")
    parser.add_argument("--customer-grade-target-confidence", type=float, default=0.90, help="Customer-grade target confidence. Default: 0.90.")
    parser.add_argument("--research-grade-min-confidence", type=float, default=0.75, help="Minimum research-grade provisional confidence. Default: 0.75.")
    parser.add_argument("--max-reasonable-confidence-without-direct-evidence", type=float, default=0.70, help="Confidence cap when only indirect/context evidence is available. Default: 0.70.")
    parser.add_argument("--amrfinder-executable", default=os.environ.get("AMRFINDER_EXECUTABLE"), help="Native AMRFinderPlus executable for the independent AMR/virulence screen. Defaults to AMRFINDER_EXECUTABLE.")
    parser.add_argument("--amrfinder-database", default=os.environ.get("AMRFINDER_DATABASE"), help="Pinned AMRFinderPlus database directory. Defaults to AMRFINDER_DATABASE.")
    parser.add_argument("--amrfinder-database-version", default=os.environ.get("AMRFINDER_DATABASE_VERSION"), help="Declared AMRFinderPlus database version; recorded in provenance and cache identity.")
    parser.add_argument("--amrfinder-database-date", default=os.environ.get("AMRFINDER_DATABASE_DATE"), help="Declared AMRFinderPlus database release date (YYYY-MM-DD).")
    parser.add_argument("--amrfinder-threads", type=int, default=1, help="AMRFinderPlus threads. Default: 1.")
    parser.add_argument("--pharokka-executable", default=os.environ.get("PHAROKKA_EXECUTABLE"), help="Pinned Pharokka 1.7.3 executable. Defaults to PHAROKKA_EXECUTABLE.")
    parser.add_argument("--pharokka-database", default=os.environ.get("PHAROKKA_DATABASE"), help="Pinned Pharokka database directory. Defaults to PHAROKKA_DATABASE.")
    parser.add_argument("--pharokka-database-version", default=os.environ.get("PHAROKKA_DATABASE_VERSION"), help="Declared Pharokka database version; defaults to the pinned immutable snapshot.")
    parser.add_argument("--pharokka-database-date", default=os.environ.get("PHAROKKA_DATABASE_DATE"), help="Declared Pharokka database release date.")
    parser.add_argument("--pharokka-threads", type=int, default=1, help="Pharokka threads. Default: 1.")
    parser.add_argument("--pharokka-evalue", default="1e-05", help="PHROGs HMM E-value used by Pharokka. Default: 1e-05.")
    parser.add_argument("--independent-screen-timeout", type=int, default=300, help="Seconds allowed for one independent sequence-screen execution. Default: 300.")
    parser.add_argument("--lysogeny-screen-timeout", type=int, default=600, help="Seconds allowed for one Pharokka marker screen. Default: 600.")
    parser.add_argument("--screening-cache-dir", default=None, help="Versioned external-screen cache directory. Defaults under the run cache root.")
    parser.add_argument("--genome-reference-fixture-dir", default=None, help="Offline saved GenBank/FASTA fixture directory for deterministic semantic regression; files are named by accession.")
    parser.add_argument("--offline-screening-only", action="store_true", help="Execute planned authoritative genomic actions but suppress literature network acquisition; intended for bounded saved-fixture capability audits.")
    parser.add_argument(
        "--genomic-safety-only",
        action="store_true",
        help=(
            "Schedule external work only for the active schema's genomic-safety "
            "children. Other score parents remain independently reported and do "
            "not block the genomic-safety verdict."
        ),
    )
    parser.add_argument(
        "--lifecycle-literature-only",
        action="store_true",
        help=(
            "Restrict fresh literature-network work to schema-declared "
            "*_LIFECYCLE_BEHAVIOUR leaves while retaining authoritative "
            "genomic database actions for cache-backed parent reconstruction."
        ),
    )
    parser.add_argument(
        "--include-overall-phage-quality-view",
        action="store_true",
        help=(
            "Add the broader multi-parent phage-quality view to a "
            "genomic-safety-only report. It is omitted by default."
        ),
    )

    parser.add_argument("--embed-model", default=evidence_audit.EMBED_MODEL, help=f"Ollama embedding model for --use-rag. Default: {evidence_audit.EMBED_MODEL}.")
    parser.add_argument("--embedding-model-revision", default=evidence_audit.EMBED_MODEL_REVISION, help="Embedding model revision/cache namespace (required with --use-rag). Change it when the local model weights change.")
    parser.add_argument("--embedding-batch-size", type=int, default=evidence_audit.EMBEDDING_BATCH_SIZE, help=f"Maximum texts per Ollama embedding request. Default: {evidence_audit.EMBEDDING_BATCH_SIZE}.")
    parser.add_argument("--top-k", type=int, default=evidence_audit.TOP_K, help=f"Number of retrieved chunks for RAG therapeutic review. Default: {evidence_audit.TOP_K}.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild cached evidence chunks/embeddings during audit.")
    parser.add_argument("--incremental-cache", action="store_true", default=True, help="Prefer unchanged evidence chunk/cache reuse when safe. Default: enabled.")
    parser.add_argument("--force-full-cache-rebuild", action="store_true", help="Force a full chunk/embedding cache rebuild.")
    parser.add_argument("--ignore-manual-papers", action="store_true", help="Audit only papers_auto evidence; exclude manual PDFs/text files under papers/.")
    parser.add_argument("--use-rag", action="store_true", help="Enable Ollama embedding/RAG during sequential audits.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Enable optional local Ollama paper-vs-JSON judge.")
    parser.add_argument(
        "--disable-llm-judge",
        action="store_true",
        help="Explicitly disable local LLM judgment, including in full-clean mode; deterministic judgments still run.",
    )
    parser.add_argument("--llm-rejudge-ranking-finalists", action="store_true", help="Use the optional LLM judge only on ranking-critical finalist evidence, contradictions, possible direct separators, and ambiguous domain cases.")
    parser.add_argument("--llm-judge-model", default=evidence_audit.LLM_JUDGE_MODEL, help=f"Local Ollama model for --use-llm-judge. Default: {evidence_audit.LLM_JUDGE_MODEL}.")
    parser.add_argument("--llm-timeout", type=float, default=120.0, help="Initial judgment timeout after model warm-up. Default: 120 seconds; cold-model allowance is 180 and focused retry is 240.")
    parser.add_argument("--llm-judge-max-candidates", type=int, default=evidence_audit.LLM_JUDGE_MAX_CANDIDATES, help=f"Maximum evidence items per claim to send to the optional LLM judge. Default: {evidence_audit.LLM_JUDGE_MAX_CANDIDATES}.")
    parser.add_argument("--llm-judge-max-candidates-safety", type=int, default=None, help="Maximum LLM candidates for safety claims. Default: inherit global (4).")
    parser.add_argument("--llm-judge-max-candidates-pipeline", type=int, default=None, help="Maximum LLM candidates for raw pipeline claims. Default: inherit global (4).")
    parser.add_argument("--llm-judge-max-candidates-host", type=int, default=None, help="Maximum LLM candidates for host-evidence claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-therapy", type=int, default=None, help="Maximum LLM candidates for therapeutic-readiness claims. Default: 3.")
    parser.add_argument("--llm-judge-max-candidates-ranking", type=int, default=None, help="Maximum LLM candidates for ranking tie-break claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-contradiction", type=int, default=None, help="Maximum LLM candidates for contradiction candidates. Default: inherit global (4).")
    parser.add_argument("--enable-llm-borderline-triage", action="store_true", help="Enable budgeted LLM routing of borderline directness candidates; enabled automatically when a local LLM judge is requested.")
    parser.add_argument("--disable-llm-borderline-triage", action="store_true", help="Explicitly disable borderline LLM triage and preserve deterministic routing.")
    parser.add_argument("--max-llm-triage-calls-per-claim", type=int, default=1, help="Maximum borderline LLM triage calls per claim. Default: 1.")
    parser.add_argument("--max-llm-triage-calls-total", type=int, default=6, help="Maximum borderline LLM triage calls for the whole run. Default: 6.")
    parser.add_argument("--max-llm-query-replans-per-claim", type=int, default=3, help="Soft poor-recall LLM query-replan allocation per unresolved claim. Default: 3.")
    parser.add_argument("--max-llm-query-replans-total", type=int, default=12, help="Maximum poor-recall LLM query replans for the whole run. Default: 12, reserved for unresolved score-critical leaves before optional claims.")
    parser.add_argument("--refresh-llm-judge-cache", action="store_true", help="Refresh exact-match LLM judge cache entries.")
    parser.add_argument("--no-llm-judge-cache", action="store_true", help="Disable exact-match LLM judge cache.")
    parser.add_argument("--refresh-literature-cache", action="store_true", help="Refresh cached PubMed/Europe PMC query results.")
    parser.add_argument("--no-literature-cache", action="store_true", help="Disable PubMed/Europe PMC search-result cache.")
    parser.add_argument(
        "--use-qwen8-judge",
        action="store_true",
        help=f"Enable the optional audit judge with local Ollama model {QWEN8_JUDGE_MODEL}.",
    )
    parser.add_argument("--verify-metadata-online", action="store_true", help="Reserved flag; current audit uses deterministic local metadata checks only.")
    parser.add_argument(
        "--continue-on-audit-error",
        action="store_true",
        help="Continue auditing remaining phages if one audit fails.",
    )

    return parser


def resolved_research_resource_policy(args):
    """Return the post-override resource contract used by every controller."""
    live_llm_limit = getattr(args, "max_live_llm_calls_total", 60)
    return {
        "global_hard_guards": {
            "runtime_seconds": int(getattr(args, "max_total_improvement_seconds", 2700) or 2700),
            "backend_requests": int(getattr(args, "max_backend_queries_total", 600) or 600),
            "live_llm_calls": int(60 if live_llm_limit is None else live_llm_limit),
        },
        "soft_allocations_per_unresolved_claim": {
            "judgment_attempts": int(getattr(args, "max_llm_calls_per_claim", 4) or 0),
            "query_replans": int(getattr(args, "max_llm_query_replans_per_claim", 3) or 0),
            "logical_queries_per_iteration": int(getattr(args, "max_queries_per_claim", 2) or 0),
            "records": int(getattr(args, "max_records_per_claim", 5) or 0),
            "fulltexts": int(getattr(args, "max_fulltext_per_claim", getattr(args, "max_fulltexts_per_claim", 4)) or 0),
            "backend_calls": int(getattr(args, "max_queries_per_claim", 2) or 0) * 2,
            "elapsed_seconds": adaptive_evidence_allocator.initial_soft_allocation(args)["elapsed_seconds"],
        },
        "llm_candidate_limits": {
            "global": int(getattr(args, "llm_judge_max_candidates", 4) or 0),
            "safety": getattr(args, "llm_judge_max_candidates_safety", None),
            "pipeline": getattr(args, "llm_judge_max_candidates_pipeline", None),
            "contradiction": getattr(args, "llm_judge_max_candidates_contradiction", None),
            "unprovided_category_policy": "inherit_global",
        },
        "timeouts_seconds": {
            "model_warmup": 180.0,
            "initial_judgment": float(getattr(args, "llm_timeout", 120.0) or 120.0),
            "focused_retry": 240.0,
            "retry_count": 1,
        },
        "pairwise_limits_clamp_required_score_leaves": False,
    }


def apply_pipeline_mode(args):
    mode = getattr(args, "mode", "research")
    args.embedding_batch_size = max(
        1, int(getattr(args, "embedding_batch_size", evidence_audit.EMBEDDING_BATCH_SIZE) or 1),
    )
    args.full_clean_rebuild_requested = bool(
        getattr(args, "full_clean_rebuild", False)
        or getattr(args, "speed_profile", "standard") == "full-clean"
    )
    if not hasattr(args, "precision_profile"):
        args.precision_profile = "standard"
    args.requested_precision_profile = getattr(args, "precision_profile", "standard")
    precision_requested = precision_literature_mode_enabled(args)
    args.attempt_literature_90_for_targetable_claims = precision_requested
    if precision_requested:
        args.fetch_missing_ranking_critical = True
    if getattr(args, "force_literature_fetch", False):
        args.fetch_missing_ranking_critical = True
        args.force_fetch = True
        args.attempt_literature_90_for_targetable_claims = True
    if getattr(args, "include_optional_separator_evidence", False):
        args.attempt_literature_90_for_targetable_claims = True
    else:
        # Unset category limits historically inherited the global LLM budget.
        # Optional host, therapy and pairwise work gets no capacity unless the
        # caller explicitly opts into that category or the broader profile.
        for category in ("host", "therapy", "ranking"):
            field = f"llm_judge_max_candidates_{category}"
            if getattr(args, field, None) is None:
                setattr(args, field, 0)
    configure_effective_literature_iteration(args)
    args.fetch_missing_ranking_critical_requested = bool(getattr(args, "fetch_missing_ranking_critical", False))
    args.cached_report_only_requested = bool(getattr(args, "cached_report_only", False))
    args.llm_rejudge_ranking_finalists_requested = bool(getattr(args, "llm_rejudge_ranking_finalists", False))
    if getattr(args, "cached_report_only", False) and (
        getattr(args, "fetch_missing_ranking_critical", False)
        or getattr(args, "full_clean_rebuild", False)
        or getattr(args, "speed_profile", "standard") == "full-clean"
    ):
        raise ValueError("--cached-report-only cannot be combined with fresh fetch or full-clean modes")
    # A precision profile intentionally enables ranking-critical fetching. It
    # is therefore valid for that derived flag to coexist with full-clean;
    # full-clean remains the authoritative execution mode and forces the
    # broader rebuild/refresh settings below.
    if getattr(args, "max_total_runtime_seconds", None) is not None:
        args.max_total_improvement_seconds = int(getattr(args, "max_total_runtime_seconds") or 2700)
    # Explicit evidence-controller aliases intentionally *raise* the legacy
    # conservative caps.  They are not tightening aliases, unlike the older
    # max-literature-escalation flags below.
    if getattr(args, "max_evidence_runtime_seconds", None) is not None:
        args.max_total_improvement_seconds = int(args.max_evidence_runtime_seconds)
    if getattr(args, "max_backend_requests_total", None) is not None:
        args.max_backend_queries_total = int(args.max_backend_requests_total)
    if getattr(args, "max_iterations_per_leaf", None) is not None:
        # This explicit value is the initial soft allocation.  It must not
        # erase the distinct adaptive ceiling configured by the precision
        # profile, which previously made extensions mechanically unreachable.
        soft_iterations = max(1, int(args.max_iterations_per_leaf))
        args.max_targeted_iterations = soft_iterations
        args.base_max_targeted_iterations = soft_iterations
        args.max_fetch_iterations_per_claim = soft_iterations
        args.adaptive_max_targeted_iterations = max(
            int(getattr(args, "adaptive_max_targeted_iterations", 8) or 8),
            soft_iterations + 3,
            9,
        )
        args.adaptive_extension_enabled = True
        args.iterative = True
        args.enable_iterative_fetch = True
    if getattr(args, "max_fulltexts_per_leaf", None) is not None:
        args.max_fulltexts_per_claim = max(1, int(args.max_fulltexts_per_leaf))
        args.max_fulltext_per_claim = max(1, int(args.max_fulltexts_per_leaf))
        args.adaptive_max_fulltexts_per_claim = max(1, int(args.max_fulltexts_per_leaf))
    if getattr(args, "max_llm_replans_per_leaf", None) is not None:
        args.max_live_llm_per_claim = max(0, int(args.max_llm_replans_per_leaf))
        args.max_llm_calls_per_claim = max(0, int(args.max_llm_replans_per_leaf))
    if getattr(args, "literature_target_confidence", None) is not None:
        args.customer_grade_target_confidence = float(getattr(args, "literature_target_confidence"))
    else:
        args.literature_target_confidence = float(getattr(args, "customer_grade_target_confidence", 0.90) or 0.90)
    if getattr(args, "max_literature_escalation_queries_per_claim", None) is not None:
        cap = int(getattr(args, "max_literature_escalation_queries_per_claim") or 0)
        args.max_backend_queries_per_claim = min(
            int(getattr(args, "max_backend_queries_per_claim", cap) or cap),
            cap,
        )
        args.max_queries_per_claim = min(
            int(getattr(args, "max_queries_per_claim", 2) or 2),
            cap,
        )
    if getattr(args, "max_literature_escalation_records_per_claim", None) is not None:
        cap = int(getattr(args, "max_literature_escalation_records_per_claim") or 0)
        args.max_records_per_claim = min(
            int(getattr(args, "max_records_per_claim", cap) or cap),
            cap,
        )
    if getattr(args, "max_queries_per_iteration", None) is not None:
        cap = int(getattr(args, "max_queries_per_iteration") or 0)
        args.max_queries_per_claim = cap
        args.max_backend_queries_per_claim = cap * 2
        args.query_budget_definition = "max_queries_per_iteration is total logical query pairs per claim per iteration; each pair permits up to two backend calls"
    if getattr(args, "max_records_per_iteration", None) is not None:
        cap = int(getattr(args, "max_records_per_iteration") or 0)
        args.max_records_per_claim = min(
            int(getattr(args, "max_records_per_claim", cap) or cap),
            cap,
        )
        args.max_sources_per_claim = min(
            int(getattr(args, "max_sources_per_claim", cap) or cap),
            cap,
        )
    if getattr(args, "max_fulltexts_per_claim", None) is not None:
        cap = int(getattr(args, "max_fulltexts_per_claim") or 0)
        args.max_fulltext_per_claim = min(
            int(getattr(args, "max_fulltext_per_claim", cap) or cap),
            cap,
        )
    if getattr(args, "max_live_llm_per_claim", None) is not None:
        cap = int(getattr(args, "max_live_llm_per_claim") or 0)
        args.max_llm_judgments_per_claim = min(
            int(getattr(args, "max_llm_judgments_per_claim", cap) or cap),
            cap,
        )
        args.max_llm_calls_per_claim = min(
            int(getattr(args, "max_llm_calls_per_claim", cap) or cap),
            cap,
        )
    if getattr(args, "max_llm_finalists_per_claim", None) is not None:
        cap = int(getattr(args, "max_llm_finalists_per_claim") or 0)
        args.max_llm_judgments_per_claim = min(
            int(getattr(args, "max_llm_judgments_per_claim", cap) or cap),
            cap,
        )
        args.max_llm_calls_per_claim = min(
            int(getattr(args, "max_llm_calls_per_claim", cap) or cap),
            cap,
        )
    if getattr(args, "max_queries_per_candidate", None) is not None:
        args.max_queries_per_claim = int(getattr(args, "max_queries_per_candidate"))
    if getattr(args, "max_backend_queries_per_candidate", None) is not None:
        args.max_backend_queries_per_claim = int(getattr(args, "max_backend_queries_per_candidate"))
    if getattr(args, "max_backend_queries_per_claim", None) is not None:
        args.max_queries_per_claim = min(
            int(getattr(args, "max_queries_per_claim", 2) or 2),
            int(getattr(args, "max_backend_queries_per_claim") or 0),
        )
    if getattr(args, "max_records_per_candidate", None) is not None:
        args.max_records_per_claim = int(getattr(args, "max_records_per_candidate"))
    if getattr(args, "max_seconds_per_candidate", None) is not None:
        args.max_seconds_per_claim = int(getattr(args, "max_seconds_per_candidate"))
    if getattr(args, "max_llm_timeouts", None) is not None:
        args.max_llm_timeouts_per_run = int(getattr(args, "max_llm_timeouts"))
    if getattr(args, "cached_report_only", False):
        mode = "validate"
        args.mode = "validate"
    elif getattr(args, "full_clean_rebuild", False) or getattr(args, "speed_profile", "standard") == "full-clean":
        mode = "deep-research"
        args.mode = "deep-research"
        args.full_clean_rebuild = True
        args.force_audit = True
        args.force_fetch = True
        args.rebuild_cache = True
        args.force_full_cache_rebuild = True
        args.refresh_literature_cache = True
        args.refresh_llm_judge_cache = True
        if not getattr(args, "use_llm_judge", False) and not getattr(args, "use_qwen8_judge", False):
            args.use_qwen8_judge = True
    elif getattr(args, "fetch_missing_ranking_critical", False):
        mode = "research"
        args.mode = "research"
        args.skip_fetch = False
        args.fetch_first = False
        args.fetch_ranking_critical_only = True
        args.skip_non_ranking_critical_claims = True
    if getattr(args, "llm_rejudge_ranking_finalists", False):
        args.use_llm_judge = True
        args.judge_finalists_only = True
        args.fetch_ranking_critical_only = True
        args.skip_non_ranking_critical_claims = True
    elif getattr(args, "speed_profile", "standard") == "fast":
        args.max_results = min(int(getattr(args, "max_results", 8) or 8), 4)
        args.max_queries_per_claim = min(int(getattr(args, "max_queries_per_claim", 2) or 2), 1)
        args.max_queries_per_pair = min(int(getattr(args, "max_queries_per_pair", 2) or 2), 1)
        args.max_sources_per_claim = min(int(getattr(args, "max_sources_per_claim", 5) or 5), 3)
        args.max_records_per_pair = min(int(getattr(args, "max_records_per_pair", 5) or 5), 3)
        args.max_llm_calls_per_claim = 0
        args.max_llm_judgments_per_claim = 0
        args.max_llm_judgments_per_pair = 0
    elif getattr(args, "speed_profile", "standard") == "deep":
        mode = "deep-research"
        args.mode = "deep-research"
    if getattr(args, "no_global_cache_refresh", False):
        args.refresh_literature_cache = False
        args.refresh_llm_judge_cache = False
        if not getattr(args, "full_clean_rebuild", False):
            args.force_full_cache_rebuild = False
    if getattr(args, "max_records_per_claim", None) is not None:
        args.max_sources_per_claim = int(getattr(args, "max_records_per_claim"))
    else:
        args.max_records_per_claim = int(getattr(args, "max_sources_per_claim", 5) or 5)
    if getattr(args, "max_llm_judgments_per_claim", None) is not None:
        args.max_llm_calls_per_claim = int(getattr(args, "max_llm_judgments_per_claim"))
    else:
        args.max_llm_judgments_per_claim = int(getattr(args, "max_llm_calls_per_claim", 1) or 1)
    if getattr(args, "force_research", False):
        args.force_fetch = True
    if mode == "validate":
        args.skip_fetch = True
        args.skip_audit = True
        args.fetch_first = False
        args.iterative = False
        args.enable_iterative_fetch = False
        args.iterative_fetch_disabled_reason = "cached_report_only_mode"
        args.use_rag = False
        args.use_llm_judge = False
        args.use_qwen8_judge = False
    elif mode == "evidence-improve":
        args.fetch_first = False
        args.iterative = False
        args.max_records_per_claim = int(getattr(args, "max_records_per_claim", None) or getattr(args, "max_sources_per_claim", 5) or 5)
        args.max_llm_judgments_per_claim = int(getattr(args, "max_llm_judgments_per_claim", None) or getattr(args, "max_llm_calls_per_claim", 4) or 4)
    elif mode == "deep-research":
        args.max_results = max(int(getattr(args, "max_results", 8) or 8), 20)
        args.max_queries_per_claim = max(int(getattr(args, "max_queries_per_claim", 5) or 5), 10)
    if getattr(args, "enable_iterative_fetch", False):
        args.iterative = True
        if getattr(args, "max_fetch_iterations_per_claim", None) is not None:
            args.max_targeted_iterations = max(
                int(getattr(args, "max_targeted_iterations", 2) or 2),
                max(1, int(getattr(args, "max_fetch_iterations_per_claim") or 1)),
            )
    if getattr(args, "max_backend_queries_total", None) is not None:
        args.max_targeted_backend_queries_total = int(getattr(args, "max_backend_queries_total") or 0)
    if getattr(args, "run_profile", "ranking-reliability") == "full-phage-literature-profile":
        # Breadth changes for the full profile, but required score leaves still
        # have first scheduling priority and therefore share the same runtime
        # profile contract as ranking-reliability runs.
        args.ranking_first = True
        args.fetch_ranking_critical_only = False
        args.skip_non_ranking_critical_claims = False
    elif getattr(args, "run_profile", "ranking-reliability") == "ranking-reliability":
        args.ranking_first = True
        args.fetch_ranking_critical_only = True
        args.skip_non_ranking_critical_claims = True
        args.fetch_first = False
        # Pairwise allocations belong only to ranking relations.  Required
        # score-leaf research retains its independently resolved claim budget.
        args.max_queries_per_claim = int(getattr(args, "max_queries_per_claim", 2) or 2)
        args.max_sources_per_claim = int(getattr(args, "max_sources_per_claim", 5) or 5)
        args.max_records_per_claim = args.max_sources_per_claim
        llm_claim_budget = getattr(args, "max_llm_calls_per_claim", 4)
        args.max_llm_calls_per_claim = int(4 if llm_claim_budget is None else llm_claim_budget)
        args.max_llm_judgments_per_claim = args.max_llm_calls_per_claim
        args.max_seconds_per_claim = int(getattr(args, "max_seconds_per_claim", 2700) or 2700)
        args.deterministic_prefilter = True
        args.judge_finalists_only = True

    ambiguity_resolving_profile = bool(
        mode == "deep-research"
        or precision_requested
    )
    if (
        ambiguity_resolving_profile
        and not getattr(args, "disable_llm_judge", False)
        and not getattr(args, "use_llm_judge", False)
        and not getattr(args, "use_qwen8_judge", False)
    ):
        args.use_qwen8_judge = True

    if getattr(args, "disable_llm_judge", False):
        args.use_llm_judge = False
        args.use_qwen8_judge = False
        args.refresh_llm_judge_cache = False
        args.max_live_llm_calls_total = 0
        args.max_llm_calls_per_claim = 0
        args.max_llm_judgments_per_claim = 0
        args.max_llm_judgments_per_pair = 0
        args.disable_llm_borderline_triage = True

    triage_requested = bool(
        getattr(args, "enable_llm_borderline_triage", False)
        or getattr(args, "use_llm_judge", False)
        or getattr(args, "use_qwen8_judge", False)
    )
    args.llm_triage_enabled = bool(
        triage_requested
        and not getattr(args, "disable_llm_borderline_triage", False)
        and mode != "validate"
    )
    args.llm_triage_disabled_reason = (
        None if args.llm_triage_enabled else
        "explicitly_disabled_by_cli" if getattr(args, "disable_llm_borderline_triage", False) else
        "cached_report_only_mode" if mode == "validate" else
        "local_llm_not_requested"
    )
    args.max_llm_triage_calls_per_claim = max(0, int(getattr(args, "max_llm_triage_calls_per_claim", 1) or 0))
    args.max_llm_triage_calls_total = max(0, int(getattr(args, "max_llm_triage_calls_total", 6) or 0))
    args.llm_query_replanner_enabled = bool(args.llm_triage_enabled and mode != "validate")
    args.max_llm_query_replans_per_claim = max(0, int(getattr(args, "max_llm_query_replans_per_claim", 1) or 0))
    args.max_llm_query_replans_total = max(0, int(getattr(args, "max_llm_query_replans_total", 12) or 0))
    args.execution_policy = build_execution_policy(args)
    args.resolved_resource_policy = resolved_research_resource_policy(args)
    print("Final effective research limits: " + json.dumps(args.resolved_resource_policy, sort_keys=True))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "organize_legacy_outputs", False):
        manifest_path, payload = organize_legacy_outputs(Path(args.outputs_dir))
        print(f"Indexed {len(payload['artifacts'])} legacy artifact(s) without moving history.")
        print(f"Migration manifest: {manifest_path}")
        return 0
    started = time.perf_counter()
    try:
        summary = run_pipeline(args)
        return int(summary.get("exit_status", 1))
    except Exception as exc:
        outputs_dir = Path(args.outputs_dir)
        completion = {
            "schema_version": "2026-07-17.pipeline-completion-v1",
            "run_id": getattr(args, "current_run_id", None) or "run-uninitialized",
            "integrity_valid": False,
            "audit_complete": False,
            "client_publishable": False,
            "required_score_leaves": {"terminal": 0, "total": 0},
            "blocked_leaves": [{"leaf_claim_id": "pipeline", "reason": str(exc)}],
            "llm_calls": {"replanner": 0, "triage": 0, "judge": 0},
            "runtime_seconds": round(time.perf_counter() - started, 3),
            "report": str(outputs_dir / "ranking_validation_report.json"),
            "exit_status": 1,
        }
        write_run_completion(outputs_dir, completion)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
