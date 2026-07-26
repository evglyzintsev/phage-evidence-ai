"""Bounded authoritative genome-database lookups for score safety leaves.

This module deliberately separates an authoritative annotation lookup from an
independent sequence screen.  A GenBank record can establish which annotated
features were returned for an exact accession, but neither an absent qualifier
nor a bare candidate alias is evidence that a safety marker is absent.
"""

import hashlib
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import reference_identity


NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "phage-evidence-ai/1.0 (+https://github.com/openai/phage-evidence-ai)"
NCBI_MIN_REQUEST_INTERVAL_SECONDS = 0.34
NCBI_MAX_RATE_LIMIT_RETRIES = 3
_ncbi_last_request_at = 0.0
# A short phage alias such as ``T7`` must never be mistaken for an accession.
# Accepted forms cover RefSeq/GenBank underscore accessions and legacy compact
# accessions with at least five digits.
ACCESSION_RE = re.compile(r"^(?:[A-Z]{1,8}_\d+|[A-Z]{1,4}\d{5,})(?:\.\d+)?$", re.IGNORECASE)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def stable_id(prefix, *values):
    payload = "|".join(str(value or "") for value in values)
    return f"{prefix}-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def explicit_accessions(identity_terms):
    return sorted({
        str(term).strip()
        for term in identity_terms or []
        if ACCESSION_RE.fullmatch(str(term).strip())
    })


def _ncbi_get(endpoint, params, timeout):
    """Throttled bounded retry so a transient NCBI 429 is not a zero result."""
    global _ncbi_last_request_at
    for attempt in range(NCBI_MAX_RATE_LIMIT_RETRIES):
        wait_seconds = NCBI_MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _ncbi_last_request_at)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        response = requests.get(
            endpoint,
            params={**params, "tool": "phage-evidence-ai", "email": "noreply@example.invalid"},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        _ncbi_last_request_at = time.monotonic()
        if getattr(response, "status_code", None) != 429 or attempt + 1 == NCBI_MAX_RATE_LIMIT_RETRIES:
            response.raise_for_status()
            return response
        retry_after = response.headers.get("Retry-After") if getattr(response, "headers", None) else None
        try:
            delay = max(1.0, float(retry_after))
        except (TypeError, ValueError):
            delay = float(attempt + 1)
        time.sleep(delay)
    raise RuntimeError("unreachable NCBI retry state")


def _ncbi_json(endpoint, params, calls, operation):
    call = {
        "operation": operation,
        "database": params.get("db"),
        "endpoint": endpoint,
        "executed": False,
    }
    calls.append(call)
    try:
        response = _ncbi_get(endpoint, params, timeout=20)
        call.update({"executed": True, "status_code": response.status_code})
        return response.json()
    except Exception as exc:  # Network failures are recorded, never hidden.
        call["error"] = str(exc)
        return {}


def _ncbi_text(endpoint, params, calls, operation):
    call = {
        "operation": operation,
        "database": params.get("db"),
        "endpoint": endpoint,
        "executed": False,
    }
    calls.append(call)
    try:
        response = _ncbi_get(endpoint, params, timeout=30)
        call.update({"executed": True, "status_code": response.status_code})
        return response.text
    except Exception as exc:  # Network failures are recorded, never hidden.
        call["error"] = str(exc)
        return ""


def resolve_accession(candidate_id, identity_terms, calls):
    """Resolve only an unambiguous accession; never choose a search hit."""
    explicit = explicit_accessions(identity_terms)
    if len(explicit) == 1:
        return {
            "status": "resolved_explicit_accession",
            "accession": explicit[0],
            "accessions": explicit,
            "identity_basis": "score_input_accession",
        }
    if len(explicit) > 1:
        return {
            "status": "ambiguous_explicit_accessions",
            "accession": None,
            "accessions": explicit,
            "identity_basis": "score_input_accession",
        }

    reference = reference_identity.canonical_reference_identity(candidate_id, identity_terms)
    if reference:
        return {
            "status": "resolved_canonical_reference_accession",
            "accession": reference["accession"],
            "accessions": [reference["accession"]],
            "identity_basis": "curated_ncbi_reference_catalog",
            "reference_identity": reference,
        }

    query = f'"{candidate_id}" AND (complete genome[Title] OR genome[Title])'
    search = _ncbi_json(
        NCBI_ESEARCH,
        {"db": "nuccore", "term": query, "retmode": "json", "retmax": 8},
        calls,
        "nuccore_esearch",
    )
    ids = list(((search.get("esearchresult") or {}).get("idlist") or []))
    if not ids:
        return {
            "status": "external_lookup_failed" if calls and calls[-1].get("error") else "no_genome_record_found",
            "accession": None,
            "accessions": [],
            "identity_basis": "ncbi_nuccore_search",
            "query": query,
        }
    summary = _ncbi_json(
        NCBI_ESUMMARY,
        {"db": "nuccore", "id": ",".join(ids[:8]), "retmode": "json"},
        calls,
        "nuccore_esummary",
    )
    result = summary.get("result") or {}
    accessions = sorted({
        str((result.get(str(record_id)) or {}).get("accessionversion") or (result.get(str(record_id)) or {}).get("caption") or "").strip()
        for record_id in ids[:8]
    } - {""})
    return {
        "status": "resolved_search_accession" if len(accessions) == 1 else "ambiguous_search_accessions",
        "accession": accessions[0] if len(accessions) == 1 else None,
        "accessions": accessions,
        "identity_basis": "ncbi_nuccore_search",
        "query": query,
    }


def parse_genbank_annotations(genbank_text):
    """Extract only declared feature qualifiers; this is not a gene caller."""
    features = []
    current = None
    in_features = False
    for line in (genbank_text or "").splitlines():
        if line.startswith("FEATURES"):
            in_features = True
            continue
        if in_features and line.startswith("ORIGIN"):
            break
        if not in_features:
            continue
        match = re.match(r"^\s{5}(\S+)\s+(.+)$", line)
        if match:
            current = {"feature_type": match.group(1), "location": match.group(2).strip(), "qualifiers": []}
            features.append(current)
            continue
        qualifier = re.match(r'^\s{21}/(?:gene|product|note|function|label)="?(.+?)"?$', line)
        if current and qualifier:
            current["qualifiers"].append(qualifier.group(1).strip())
    annotation_text = " ".join(
        qualifier for feature in features for qualifier in feature.get("qualifiers") or []
    ).lower()
    locus_match = re.search(r"^LOCUS\s+\S+\s+(\d+)\s+bp\b", genbank_text or "", re.MULTILINE)
    definition_match = re.search(r"^DEFINITION\s+(.+?)(?=\n[A-Z][A-Z ]{2,}\s)", genbank_text or "", re.MULTILINE | re.DOTALL)
    definition = " ".join((definition_match.group(1) if definition_match else "").split())
    feature_type_counts = {}
    for feature in features:
        feature_type = str(feature.get("feature_type") or "unknown")
        feature_type_counts[feature_type] = feature_type_counts.get(feature_type, 0) + 1
    terms = {
        "amr_or_virulence_annotations": [
            term for term in ("antibiotic resistance", "drug resistance", "beta-lactam", "virulence", "toxin")
            if term in annotation_text
        ],
        "lifestyle_marker_annotations": [
            # Do not use the broad stem "lysogen": references to a host such
            # as "lambda lysogens" are not evidence that this phage has a
            # lysogenic lifestyle. Require lifecycle-specific wording.
            term for term in (
                "integrase", "lysogeny", "lysogenic", "temperate",
                "prophage", "repressor", "excisionase", "att site",
            )
            if term in annotation_text
        ],
        "transduction_related_annotations": [
            term for term in ("transduction", "horizontal gene transfer", "mobilization")
            if term in annotation_text
        ],
    }
    return {
        "feature_count": len(features),
        "feature_type_counts": feature_type_counts,
        "cds_count": int(feature_type_counts.get("CDS") or 0),
        "genome_length": int(locus_match.group(1)) if locus_match else None,
        "definition": definition or None,
        "complete_genome_declared": "complete genome" in definition.lower(),
        "annotation_term_hits": terms,
        "annotation_excerpt_hash": hashlib.sha256(annotation_text.encode("utf-8")).hexdigest(),
    }


def _screen_output_summary(output_text):
    """Summarise AMRFinderPlus TSV without treating an empty result as silence.

    The raw TSV is persisted next to the database artifact.  This compact
    projection is only used for routing a completed, versioned screen into the
    evidence layer.
    """
    lines = [line for line in (output_text or "").splitlines() if line.strip()]
    if not lines:
        return {"row_count": 0, "amr_hit_count": 0, "virulence_hit_count": 0, "headers": []}
    headers = [cell.strip() for cell in lines[0].split("\t")]
    normalized_headers = [header.lower().replace(" ", "_") for header in headers]
    type_index = next((index for index, header in enumerate(normalized_headers) if header in {
        "element_type", "type", "subtype",
    }), None)
    amr_hits = 0
    virulence_hits = 0
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.split("\t")]
        value = cells[type_index].lower() if type_index is not None and type_index < len(cells) else ""
        if "virulence" in value:
            virulence_hits += 1
        elif "amr" in value or "antimicrobial" in value or "resistance" in value:
            amr_hits += 1
    return {
        "row_count": max(0, len(lines) - 1),
        "amr_hit_count": amr_hits,
        "virulence_hit_count": virulence_hits,
        "headers": headers,
    }


def execute_independent_sequence_screen(fasta_text, accession, request, artifact_dir):
    """Run a caller-supplied AMRFinderPlus executable with durable provenance.

    No executable is downloaded or guessed here.  The configured command must
    already be runnable on the current platform, and the result is kept as an
    external sequence-screen artifact rather than an annotation inference.
    """
    configuration = dict(request.get("independent_sequence_screen") or {})
    configured_executable = str(configuration.get("amrfinder_executable") or "").strip()
    if not configured_executable:
        return {
            "executed": False,
            "status": "not_configured",
            "reason": "no_independent_sequence_screen_executor_configured",
        }
    executable = (
        configured_executable
        if "/" in configured_executable else shutil.which(configured_executable)
    )
    if not executable or not Path(executable).is_file():
        return {
            "executed": False,
            "status": "not_configured",
            "reason": "configured_independent_sequence_screen_executable_not_found",
            "configured_executable": configured_executable,
        }
    if not fasta_text:
        return {
            "executed": False,
            "status": "failed",
            "reason": "authoritative_fasta_retrieval_failed",
            "configured_executable": executable,
        }

    artifact_dir = Path(artifact_dir)
    input_path = artifact_dir / f"{request.get('candidate_id')}_{request.get('leaf_claim_id')}_screen_input.fasta".replace("/", "_")
    output_path = artifact_dir / f"{request.get('candidate_id')}_{request.get('leaf_claim_id')}_amrfinder.tsv".replace("/", "_")
    input_path.write_text(fasta_text, encoding="utf-8")
    command = [executable, "--nucleotide", str(input_path), "--plus", "--output", str(output_path)]
    database = str(configuration.get("amrfinder_database") or "").strip()
    if database:
        command.extend(["--database", database])
    timeout_seconds = max(1, int(configuration.get("timeout_seconds") or 300))
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "executed": False,
            "status": "failed",
            "reason": "independent_sequence_screen_execution_failed",
            "configured_executable": executable,
            "error": str(exc),
            "command": command,
        }
    output_text = output_path.read_text(encoding="utf-8") if output_path.exists() else completed.stdout
    summary = _screen_output_summary(output_text)
    result = {
        "executed": True,
        "status": "completed" if completed.returncode == 0 else "failed",
        "reason": None if completed.returncode == 0 else "independent_sequence_screen_nonzero_exit",
        "tool": "NCBI AMRFinderPlus",
        "configured_executable": executable,
        "database": database or None,
        "command": command,
        "returncode": completed.returncode,
        "timeout_seconds": timeout_seconds,
        "input_accession": accession,
        "input_fasta_path": str(input_path),
        "input_fasta_sha256": hashlib.sha256(fasta_text.encode("utf-8")).hexdigest(),
        "output_path": str(output_path) if output_path.exists() else None,
        "output_sha256": hashlib.sha256(output_text.encode("utf-8")).hexdigest() if output_text else None,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "summary": summary,
    }
    return result


def execute_database_request(request, artifact_dir, reference_cache=None):
    """Run one bounded lookup and persist provenance under the run output.

    The returned status is intentionally not a safety conclusion.  A resolved
    accession records a database attempt; it still requires a compatible
    direct evidence item or an independent sequence screen before any score
    leaf can be externally resolved.
    """
    request = dict(request or {})
    candidate_id = str(request.get("candidate_id") or "")
    leaf_claim_id = str(request.get("leaf_claim_id") or request.get("claim_id") or "")
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    reference_cache = reference_cache if reference_cache is not None else {}
    reference_entries = reference_cache.setdefault("reference_entries", {})
    fasta_entries = reference_cache.setdefault("fasta_entries", {})
    identity_terms = request.get("candidate_identity_terms") or [candidate_id]
    reference_key = json.dumps({
        "candidate_id": candidate_id.casefold(),
        "identity_terms": sorted(str(term).casefold() for term in identity_terms),
    }, sort_keys=True)
    calls = []
    cached_reference = reference_entries.get(reference_key)
    database_cache_reused = cached_reference is not None
    if cached_reference is None:
        identity = resolve_accession(candidate_id, identity_terms, calls)
        accession = identity.get("accession")
        genbank_text = ""
        annotations = None
        if accession:
            genbank_text = _ncbi_text(
                NCBI_EFETCH,
                {"db": "nuccore", "id": accession, "rettype": "gb", "retmode": "text"},
                calls,
                "nuccore_efetch_genbank",
            )
            if genbank_text:
                annotations = parse_genbank_annotations(genbank_text)
        cached_reference = {
            "identity": identity,
            "accession": accession,
            "genbank_text": genbank_text,
            "annotations": annotations,
            "reference_artifact_id": stable_id("candidate-reference", candidate_id, accession),
        }
        reference_entries[reference_key] = cached_reference
    identity = dict(cached_reference.get("identity") or {})
    accession = cached_reference.get("accession")
    genbank_text = cached_reference.get("genbank_text") or ""
    annotations = cached_reference.get("annotations")
    reference_artifact_id = cached_reference.get("reference_artifact_id")
    fasta_text = ""

    screen = {"executed": False, "status": "not_requested", "reason": "not_applicable_to_claim_type"}
    if accession and request.get("claim_type") in {"amr_virulence", "amr_virulence_absence"}:
        screen_configuration = dict(request.get("independent_sequence_screen") or {})
        if screen_configuration.get("amrfinder_executable"):
            if accession not in fasta_entries:
                fasta_entries[accession] = _ncbi_text(
                    NCBI_EFETCH,
                    {"db": "nuccore", "id": accession, "rettype": "fasta", "retmode": "text"},
                    calls,
                    "nuccore_efetch_fasta_for_independent_screen",
                )
            fasta_text = fasta_entries.get(accession) or ""
        screen = execute_independent_sequence_screen(fasta_text, accession, request, artifact_dir)

    semantic_domain = str(request.get("semantic_domain") or request.get("evidence_domain") or "")
    claim_type = str(request.get("claim_type") or "")
    amr_domain = semantic_domain == "amr_virulence" or claim_type in {"amr_virulence", "amr_virulence_absence"}
    lifestyle_domain = semantic_domain == "lysogeny_lifestyle" or claim_type in {
        "lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
    }
    transduction_domain = semantic_domain == "transduction_safety" or claim_type in {
        "transduction_safety", "transduction_safety_absence",
    }
    if not accession:
        terminal_reason = "blocked_exact_accession_required"
        terminal_detail = "exact_candidate_accession_not_resolved_from_input_or_nuccore_search"
    elif not genbank_text:
        terminal_reason = "terminal_unresolved"
        terminal_detail = "authoritative_genome_database_lookup_failed"
    elif amr_domain and screen.get("status") == "completed":
        terminal_reason = "independent_sequence_screen_completed"
        terminal_detail = "independent_sequence_screen_completed"
    elif amr_domain:
        # Annotation lookup completed.  It is deliberately insufficient for
        # absence claims without a configured independent sequence-screening
        # tool and is recorded as an honest terminal capability boundary.
        terminal_reason = "terminal_unresolved"
        terminal_detail = "independent_sequence_screen_executor_not_configured"
    elif lifestyle_domain:
        terminal_reason = "authoritative_annotation_retrieved"
        terminal_detail = "lifecycle_annotation_retrieved"
    elif transduction_domain:
        terminal_reason = "authoritative_annotation_retrieved"
        terminal_detail = "packaging_transfer_annotation_retrieved"
    else:
        terminal_reason = "authoritative_annotation_retrieved"
        terminal_detail = "authoritative_annotation_retrieved"

    backend_requests = [
        {
            "backend_request_id": stable_id("ncbi", leaf_claim_id, call.get("operation"), index),
            "backend_call_id": stable_id("ncbi", leaf_claim_id, call.get("operation"), index),
            "backend": "NCBI GenBank/nuccore",
            "operation": call.get("operation"),
            "executed": bool(call.get("executed")),
            "status_code": call.get("status_code"),
            "error": call.get("error"),
        }
        for index, call in enumerate(calls, start=1)
    ]
    artifact = {
        "schema_version": "2026-07-18.authoritative-genome-database-v1",
        "generated_at_utc": utc_now(),
        "candidate_id": candidate_id,
        "leaf_claim_id": leaf_claim_id,
        "claim_type": request.get("claim_type"),
        "identity_resolution": identity,
        "authoritative_source": "NCBI GenBank/nuccore",
        "accession": accession,
        "calls": calls,
        "backend_requests": backend_requests,
        "genbank_sha256": hashlib.sha256(genbank_text.encode("utf-8")).hexdigest() if genbank_text else None,
        "annotation_summary": annotations,
        "reference_artifact_id": reference_artifact_id,
        "database_cache_reused": database_cache_reused,
        "independent_sequence_screen": screen,
        "terminal_reason": terminal_reason,
        "terminal_detail": terminal_detail,
        "safety_conclusion": "not_inferred_from_annotation_absence",
    }
    path = artifact_dir / f"{candidate_id}_{leaf_claim_id}_genome_database.json".replace("/", "_")
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    action_trace = {
        "action_id": stable_id("database-action", candidate_id, leaf_claim_id, accession),
        "action_type": "authoritative_database_lookup",
        "executor": "authoritative_genome_database_executor",
        "source_type": "authoritative_genome_annotation_database",
        "authoritative_source": "NCBI GenBank/nuccore",
        "status": (
            "reused" if database_cache_reused else
            "executed" if any(call.get("executed") for call in calls) else
            "failed"
        ),
        "accession": accession,
        "identity_status": identity.get("status"),
        "semantic_domain": semantic_domain,
        "claim_direction": request.get("claim_direction"),
        "annotation_summary": annotations,
        "terminal_reason": terminal_reason,
        "terminal_detail": terminal_detail,
        "artifact_path": str(path),
        "reference_artifact_id": reference_artifact_id,
        "database_cache_reused": database_cache_reused,
        "safety_conclusion": "not_inferred_from_annotation_absence",
    }
    if screen.get("status") == "completed":
        screen_summary = screen.get("summary") or {}
        detected = int(screen_summary.get("amr_hit_count") or 0) + int(screen_summary.get("virulence_hit_count") or 0)
        action_trace = [action_trace, {
            "action_id": stable_id("sequence-screen", candidate_id, leaf_claim_id, accession),
            "action_type": "independent_sequence_screen",
            "executor": "ncbi_amrfinderplus_executor",
            "source_type": "independent_sequence_screen",
            "status": "executed",
            "result_status": "completed",
            "accession": accession,
            "identity_status": identity.get("status"),
            "artifact_path": screen.get("output_path"),
            "screening_result": screen,
            "finding": (
                "AMRFinderPlus detected AMR or virulence markers"
                if detected else
                "AMRFinderPlus completed with no AMR or virulence marker hits"
            ),
            "safety_conclusion": "independent_sequence_screen_result_recorded",
        }]
    else:
        action_trace = [action_trace]
    return {
        "artifact": artifact,
        "artifact_path": str(path),
        "backend_requests": backend_requests,
        "action_result_trace": action_trace,
        "records_found": int(bool(accession)),
        "records_accepted": 0,
        "records_after_identity_filter": int(bool(accession and genbank_text)),
        "records_after_domain_filter": int(bool(accession and annotations)),
        "records_after_directness_filter": int(bool(
            annotations and (
                (amr_domain and (annotations.get("annotation_term_hits") or {}).get("amr_or_virulence_annotations"))
                or (lifestyle_domain and (annotations.get("annotation_term_hits") or {}).get("lifestyle_marker_annotations"))
                or (transduction_domain and (annotations.get("annotation_term_hits") or {}).get("transduction_related_annotations"))
            )
        )),
        "reference_artifact_id": reference_artifact_id,
        "database_cache_reused": database_cache_reused,
        "backend_calls_avoided": 2 if database_cache_reused else 0,
        "terminal_reason": terminal_reason,
    }
