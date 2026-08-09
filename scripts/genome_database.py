"""Bounded authoritative genome-database lookups for score safety leaves.

This module deliberately separates an authoritative annotation lookup from an
independent sequence screen.  A GenBank record can establish which annotated
features were returned for an exact accession, but neither an absent qualifier
nor a bare candidate alias is evidence that a safety marker is absent.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import reference_identity
import screening_capabilities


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


def executable_runtime_environment(executable):
    """Expose sibling executables from an isolated runtime to child tools."""
    environment = os.environ.copy()
    executable_path = Path(str(executable)).expanduser()
    if executable_path.parent != Path("."):
        runtime_bin = str(executable_path.resolve().parent)
        current_path = environment.get("PATH", "")
        environment["PATH"] = (
            f"{runtime_bin}{os.pathsep}{current_path}"
            if current_path
            else runtime_bin
        )
    return environment


def pharokka_runtime_environment(executable):
    """Keep PHANOTATE's version probe machine-readable under its legacy API."""
    environment = executable_runtime_environment(executable)
    warning_filter = (
        "ignore:pkg_resources is deprecated as an API:UserWarning"
    )
    existing_filters = environment.get("PYTHONWARNINGS", "")
    environment["PYTHONWARNINGS"] = (
        f"{warning_filter},{existing_filters}"
        if existing_filters
        else warning_filter
    )
    return environment


def stable_id(prefix, *values):
    payload = "|".join(str(value or "") for value in values)
    return f"{prefix}-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def materialize_cached_screen_artifact(
    cached,
    *,
    input_path,
    output_path,
    command,
):
    """Copy a validated cached raw result into the current action workspace.

    Screen-cache records are content-addressed scientific results, but their
    original absolute paths are run-local provenance.  A reuse action must
    therefore own a current-run raw artifact rather than publishing a pointer
    into another run's transient workspace.
    """
    cached = dict(cached or {})
    source_value = cached.get("output_path")
    source_path = Path(str(source_value)) if source_value else None
    expected_sha256 = cached.get("output_sha256")
    if (
        source_path is None
        or not source_path.is_file()
        or not expected_sha256
        or hashlib.sha256(source_path.read_bytes()).hexdigest()
        != expected_sha256
    ):
        return None
    old_input_path = str(cached.get("input_fasta_path") or "")
    old_output_path = str(cached.get("output_path") or "")

    def rebase_cached_strings(value):
        if isinstance(value, dict):
            return {
                key: rebase_cached_strings(child)
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [rebase_cached_strings(child) for child in value]
        if isinstance(value, str):
            if old_input_path:
                value = value.replace(old_input_path, str(input_path))
            if old_output_path:
                value = value.replace(old_output_path, str(output_path))
            # Tool stderr is bounded by tail length and can begin midway
            # through an old absolute path, so exact replacement alone is
            # insufficient.  Preserve the diagnostic text while removing
            # non-durable prior-run staging locations.
            if "/temporary/" in value:
                value = re.sub(
                    r"\S*/temporary/\S+",
                    "[prior-run-artifact-path-rebased]",
                    value,
                )
            return value
        return value

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, output_path)
    cached = rebase_cached_strings(cached)
    cached.update({
        "input_fasta_path": str(input_path),
        "output_path": str(output_path),
        "command": list(command),
        "executed": False,
        "subprocess_executed": False,
        "fresh_execution": False,
        "execution_mode": "cache_reuse",
        "source_execution_runtime_seconds": float(
            cached.get("runtime_seconds") or 0.0
        ),
        "runtime_seconds": 0.0,
        "cache_hit": True,
        "cache_artifact_materialized": True,
    })
    return cached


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
        call.update({
            "executed": True,
            "response_received": True,
            "status_code": response.status_code,
        })
        try:
            payload = response.json()
        except (TypeError, ValueError) as exc:
            call.update({
                "result_status": "malformed_payload",
                "failure_class": "malformed_payload",
                "error": str(exc),
            })
            return {}
        if not isinstance(payload, dict):
            call.update({
                "result_status": "malformed_payload",
                "failure_class": "malformed_payload",
                "error": f"expected JSON object, received {type(payload).__name__}",
            })
            return {}
        call["result_status"] = (
            "successful_zero_result" if not payload else "success"
        )
        call["zero_result"] = not payload
        return payload
    except requests.Timeout as exc:
        call.update({
            "result_status": "timeout",
            "failure_class": "timeout",
            "error": str(exc),
        })
        return {}
    except requests.HTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        call.update({
            "executed": True,
            "response_received": True,
            "status_code": status_code,
            "result_status": "rate_limited" if status_code == 429 else "http_failure",
            "failure_class": "rate_limit" if status_code == 429 else "http_failure",
            "error": str(exc),
        })
        return {}
    except requests.RequestException as exc:
        call.update({
            "result_status": "backend_failure",
            "failure_class": "backend_failure",
            "error": str(exc),
        })
        return {}
    except Exception as exc:  # Unexpected backend-client failures remain explicit.
        call.update({
            "result_status": "backend_failure",
            "failure_class": "backend_failure",
            "error": str(exc),
        })
        return {}


def _ncbi_text(endpoint, params, calls, operation, expected_format=None):
    call = {
        "operation": operation,
        "database": params.get("db"),
        "endpoint": endpoint,
        "executed": False,
    }
    calls.append(call)
    try:
        response = _ncbi_get(endpoint, params, timeout=30)
        call.update({
            "executed": True,
            "response_received": True,
            "status_code": response.status_code,
        })
        text = response.text or ""
        if not text.strip():
            call.update({
                "result_status": "successful_zero_result",
                "zero_result": True,
            })
            return ""
        malformed = bool(
            expected_format == "genbank"
            and not (
                text.lstrip().startswith("LOCUS")
                and "\nFEATURES" in text
                and "\nORIGIN" in text
            )
        ) or bool(
            expected_format == "fasta"
            and not text.lstrip().startswith(">")
        )
        if malformed:
            call.update({
                "result_status": "malformed_payload",
                "failure_class": "malformed_payload",
                "error": f"response is not valid {expected_format}",
            })
            return ""
        call.update({"result_status": "success", "zero_result": False})
        return text
    except requests.Timeout as exc:
        call.update({
            "result_status": "timeout",
            "failure_class": "timeout",
            "error": str(exc),
        })
        return ""
    except requests.HTTPError as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        call.update({
            "executed": True,
            "response_received": True,
            "status_code": status_code,
            "result_status": "rate_limited" if status_code == 429 else "http_failure",
            "failure_class": "rate_limit" if status_code == 429 else "http_failure",
            "error": str(exc),
        })
        return ""
    except requests.RequestException as exc:
        call.update({
            "result_status": "backend_failure",
            "failure_class": "backend_failure",
            "error": str(exc),
        })
        return ""
    except Exception as exc:
        call.update({
            "result_status": "backend_failure",
            "failure_class": "backend_failure",
            "error": str(exc),
        })
        return ""


def backend_terminal_detail(calls, operation):
    """Classify one backend operation without converting failure to no evidence."""
    call = next(
        (item for item in reversed(calls) if item.get("operation") == operation),
        {},
    )
    result_status = call.get("result_status")
    return {
        "timeout": "authoritative_backend_timeout",
        "http_failure": "authoritative_backend_http_failure",
        "backend_failure": "authoritative_backend_failure",
        "malformed_payload": "authoritative_backend_malformed_payload",
        "rate_limited": "authoritative_backend_rate_limited",
        "successful_zero_result": "authoritative_backend_successful_zero_result",
    }.get(result_status, "authoritative_genome_database_lookup_failed")


def _saved_reference_text(configuration, accession, calls, operation, kind):
    """Load a declared offline reference fixture with backend-equivalent status."""
    fixture_dir = str(
        (configuration or {}).get("saved_reference_fixture_dir") or ""
    ).strip()
    if not fixture_dir:
        return None, None
    suffixes = ("gb", "gbk", "genbank") if kind == "genbank" else ("fasta", "fa", "fna")
    candidates = [
        Path(fixture_dir) / f"{accession}.{suffix}" for suffix in suffixes
    ]
    path = next((item for item in candidates if item.is_file()), None)
    call = {
        "operation": operation,
        "database": "saved_reference_fixture",
        "endpoint": str(path or candidates[0]),
        "executed": False,
        "fixture_mode": True,
    }
    calls.append(call)
    if path is None:
        call.update({
            "result_status": "capability_blocker",
            "failure_class": "fixture_missing",
            "error": f"saved {kind} fixture not found for {accession}",
        })
        return "", None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        call.update({
            "result_status": "backend_failure",
            "failure_class": "fixture_read_failure",
            "error": str(exc),
        })
        return "", str(path)
    call.update({"executed": True, "response_received": True})
    if not text.strip():
        call.update({
            "result_status": "successful_zero_result",
            "zero_result": True,
        })
        return "", str(path)
    malformed = (
        kind == "genbank"
        and not (
            text.lstrip().startswith("LOCUS")
            and "\nFEATURES" in text
            and "\nORIGIN" in text
        )
    ) or (kind == "fasta" and not text.lstrip().startswith(">"))
    if malformed:
        call.update({
            "result_status": "malformed_payload",
            "failure_class": "malformed_payload",
            "error": f"saved fixture is not valid {kind}",
        })
        return "", str(path)
    call.update({
        "result_status": "success",
        "zero_result": False,
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    })
    return text, str(path)


def resolve_accession(
    candidate_id, identity_terms, calls, candidate_identity_contract=None,
):
    """Resolve only an unambiguous accession; never choose a search hit."""
    identity_contract = dict(candidate_identity_contract or {})
    explicit = explicit_accessions(
        identity_contract.get("reported_input_accessions") or []
    )
    reference = reference_identity.canonical_reference_identity(
        candidate_id, identity_terms
    )
    canonical_accession = (
        identity_contract.get("canonical_reference_accession")
        or (reference or {}).get("accession")
    )

    def identity_fields(resolved_accession, basis, scope):
        return {
            "reported_input_accession": (
                explicit[0] if len(explicit) == 1 else None
            ),
            "reported_input_accessions": explicit,
            "canonical_catalog_accession": canonical_accession,
            "resolved_retrieval_accession": resolved_accession,
            "evidence_identity_scope": scope,
            "identity_basis": basis,
            "exact_delfi_input_identity_proven": bool(
                identity_contract.get("exact_delfi_input_identity_proven")
            ),
        }

    if len(explicit) == 1:
        return {
            "status": "resolved_explicit_accession",
            "accession": explicit[0],
            "accessions": explicit,
            **identity_fields(
                explicit[0],
                "reported_input_accession",
                "reported_input_reference",
            ),
        }
    if len(explicit) > 1:
        return {
            "status": "ambiguous_explicit_accessions",
            "accession": None,
            "accessions": explicit,
            **identity_fields(
                None,
                "ambiguous_reported_input_accessions",
                "ambiguous_reported_input_reference",
            ),
        }

    if reference:
        return {
            "status": "resolved_canonical_reference_accession",
            "accession": reference["accession"],
            "accessions": [reference["accession"]],
            **identity_fields(
                reference["accession"],
                "curated_ncbi_reference_catalog",
                "canonical_reference_entity",
            ),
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
            **identity_fields(
                None, "ncbi_nuccore_search", "unresolved_reference_search"
            ),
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
        **identity_fields(
            accessions[0] if len(accessions) == 1 else None,
            "ncbi_nuccore_search",
            (
                "resolved_search_reference"
                if len(accessions) == 1
                else "ambiguous_search_reference"
            ),
        ),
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
    """Compatibility wrapper around the strict production TSV parser."""
    return screening_capabilities.parse_amrfinder_tsv(output_text)


def _screen_capability(configuration, capability_name):
    snapshot = configuration.get("capability_snapshot") or {}
    capability = (snapshot.get("capabilities") or {}).get(capability_name)
    if capability:
        return dict(capability)
    discovered = screening_capabilities.discover_screening_capabilities(
        configuration
    )
    return dict((discovered.get("capabilities") or {}).get(capability_name) or {})


def _capability_blocker(capability, *, reason_prefix):
    state = capability.get("state") or "unavailable_installable"
    reason = capability.get("reason") or state
    return {
        "executed": False,
        "status": "capability_blocker",
        "result_status": "capability_blocker",
        "failure_class": "capability",
        "capability_state": state,
        "reason": f"{reason_prefix}_{reason}",
        "setup_hint": capability.get("setup_hint"),
        "capability": capability,
    }


def execute_independent_sequence_screen(fasta_text, accession, request, artifact_dir):
    """Run pinned AMRFinderPlus with strict parsing, identity, and cache keys."""
    configuration = dict(request.get("independent_sequence_screen") or {})
    capability = _screen_capability(configuration, "amr_virulence_screen")
    if not capability.get("available"):
        return _capability_blocker(
            capability, reason_prefix="amrfinder_capability",
        )
    executable = capability.get("executable")
    if not fasta_text:
        return {
            "executed": False,
            "status": "blocked_backend_failure",
            "result_status": "blocked_backend_failure",
            "reason": "authoritative_fasta_retrieval_failed",
            "configured_executable": executable,
        }
    observed_accession = screening_capabilities.fasta_accession(fasta_text)
    if not screening_capabilities.accession_versions_match(
        accession, observed_accession,
    ):
        return {
            "executed": False,
            "status": "failed",
            "result_status": "accession_version_mismatch",
            "failure_class": "identity",
            "reason": "independent_screen_fasta_accession_version_mismatch",
            "expected_accession": accession,
            "observed_accession": observed_accession,
        }

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    input_path = artifact_dir / f"{request.get('candidate_id')}_{request.get('leaf_claim_id')}_screen_input.fasta".replace("/", "_")
    output_path = artifact_dir / f"{request.get('candidate_id')}_{request.get('leaf_claim_id')}_amrfinder.tsv".replace("/", "_")
    input_path.write_text(fasta_text, encoding="utf-8")
    database_metadata = dict(capability.get("database") or {})
    database = str(database_metadata.get("path") or "").strip()
    parameters = {
        "input_mode": "translated_nucleotide",
        "plus": True,
        "threads": int(configuration.get("amrfinder_threads") or 1),
        "organism": None,
    }
    command = [
        executable,
        "--nucleotide", str(input_path),
        "--plus",
        "--threads", str(parameters["threads"]),
        "--database", database,
        "--output", str(output_path),
    ]
    timeout_seconds = max(1, int(configuration.get("timeout_seconds") or 300))
    input_sha256 = hashlib.sha256(fasta_text.encode("utf-8")).hexdigest()
    cache_key = screening_capabilities.screening_cache_key(
        sequence_sha256=input_sha256,
        accession=accession,
        tool="NCBI AMRFinderPlus",
        tool_version=capability.get("tool_version"),
        database_version=database_metadata.get("version"),
        database_date=database_metadata.get("release_date"),
        database_identity_sha256=database_metadata.get("identity_sha256"),
        parameters=parameters,
        parser_schema_version=screening_capabilities.AMRFINDER_PARSER_SCHEMA_VERSION,
        schema_adapter_version=str(
            request.get("schema_adapter_version") or "historical-adapter-v1"
        ),
        canonical_claim_type="amr_virulence",
        claim_type_version=str(request.get("claim_type_version") or "1.0"),
        capability_id="independent_amr_virulence_sequence_screen",
        capability_version="1.0",
        candidate_identity={
            "candidate_id": request.get("candidate_id"),
            "accession_version": accession,
            "identity_scope": request.get("identity_scope") or "canonical_reference_entity",
        },
    )
    cached = screening_capabilities.load_screen_cache(
        configuration.get("screening_cache_dir"), cache_key,
    )
    if cached:
        materialized = materialize_cached_screen_artifact(
            cached,
            input_path=input_path,
            output_path=output_path,
            command=command,
        )
        if materialized:
            return materialized
    execution_started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=executable_runtime_environment(executable),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "executed": True,
            "status": "failed",
            "result_status": "timeout",
            "failure_class": "timeout",
            "reason": "independent_sequence_screen_timeout",
            "configured_executable": executable,
            "error": str(exc),
            "command": command,
        }
    except OSError as exc:
        return {
            "executed": False,
            "status": "capability_blocker",
            "result_status": "capability_blocker",
            "failure_class": "capability",
            "reason": "independent_sequence_screen_execution_unavailable",
            "configured_executable": executable,
            "error": str(exc),
            "command": command,
        }
    runtime_seconds = round(time.monotonic() - execution_started, 6)
    output_text = output_path.read_text(encoding="utf-8") if output_path.exists() else completed.stdout
    summary = _screen_output_summary(output_text)
    if completed.returncode == 0 and summary.get("status") != "completed":
        return {
            "executed": True,
            "status": "failed",
            "result_status": "malformed_output",
            "failure_class": "malformed_output",
            "reason": summary.get("reason") or "amrfinder_output_malformed",
            "tool": "NCBI AMRFinderPlus",
            "tool_version": capability.get("tool_version"),
            "database_version": database_metadata.get("version"),
            "database_date": database_metadata.get("release_date"),
            "command": command,
            "returncode": completed.returncode,
            "parser_result": summary,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    result = {
        "executed": True,
        "status": "completed" if completed.returncode == 0 else "failed",
        "result_status": "success" if completed.returncode == 0 else "nonzero_exit",
        "failure_class": None if completed.returncode == 0 else "tool_failure",
        "reason": None if completed.returncode == 0 else "independent_sequence_screen_nonzero_exit",
        "tool": "NCBI AMRFinderPlus",
        "tool_version": capability.get("tool_version"),
        "configured_executable": executable,
        "database": database,
        "database_version": database_metadata.get("version"),
        "database_date": database_metadata.get("release_date"),
        "database_identity_sha256": database_metadata.get("identity_sha256"),
        "parameters": parameters,
        "thresholds": {
            "database_curated_method_cutoffs": True,
            "reported_method_column_retained": True,
        },
        "parser_schema_version": screening_capabilities.AMRFINDER_PARSER_SCHEMA_VERSION,
        "command": command,
        "returncode": completed.returncode,
        "runtime_seconds": runtime_seconds,
        "subprocess_executed": True,
        "fresh_execution": True,
        "execution_mode": "fresh_execution",
        "timeout_seconds": timeout_seconds,
        "input_accession": accession,
        "observed_fasta_accession": observed_accession,
        "identity_scope": "canonical_reference_entity",
        "exact_delfi_input_identity_proven": False,
        "input_fasta_path": str(input_path),
        "input_fasta_sha256": input_sha256,
        "output_path": str(output_path) if output_path.exists() else None,
        "output_sha256": hashlib.sha256(output_text.encode("utf-8")).hexdigest() if output_text else None,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "summary": summary,
        "cache_key": cache_key,
        "cache_hit": False,
    }
    cache_path = screening_capabilities.write_screen_cache(
        configuration.get("screening_cache_dir"), cache_key, result,
    )
    result["cache_path"] = cache_path
    return result


def execute_independent_lifestyle_screen(
    fasta_text, accession, request, artifact_dir,
):
    """Run a pinned Pharokka/PHROGs screen for lysogeny/mobile markers."""
    configuration = dict(request.get("independent_sequence_screen") or {})
    capability = _screen_capability(
        configuration, "lysogeny_mobile_element_screen",
    )
    if not capability.get("available"):
        return _capability_blocker(
            capability, reason_prefix="pharokka_capability",
        )
    executable = capability.get("executable")
    if not fasta_text:
        return {
            "executed": False,
            "status": "blocked_backend_failure",
            "result_status": "blocked_backend_failure",
            "failure_class": "backend_failure",
            "reason": "authoritative_fasta_retrieval_failed",
        }
    observed_accession = screening_capabilities.fasta_accession(fasta_text)
    if not screening_capabilities.accession_versions_match(
        accession, observed_accession,
    ):
        return {
            "executed": False,
            "status": "failed",
            "result_status": "accession_version_mismatch",
            "failure_class": "identity",
            "reason": "independent_lysogeny_screen_fasta_accession_version_mismatch",
            "expected_accession": accession,
            "observed_accession": observed_accession,
        }

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prefix = re.sub(
        r"[^A-Za-z0-9_.-]+", "_",
        f"{request.get('candidate_id')}_{request.get('leaf_claim_id')}",
    )
    input_path = artifact_dir / f"{prefix}_pharokka_input.fasta"
    output_dir = artifact_dir / f"{prefix}_pharokka"
    input_path.write_text(fasta_text, encoding="utf-8")
    database_metadata = dict(capability.get("database") or {})
    parameters = {
        "threads": int(configuration.get("pharokka_threads") or 1),
        "evalue": str(configuration.get("pharokka_evalue") or "1e-05"),
        "mode": "phrogs_hmm_fast",
        "gene_predictor": str(
            configuration.get("pharokka_gene_predictor") or "prodigal-gv"
        ),
        "skip_mash": True,
        "skip_extra_annotations": True,
    }
    command = [
        executable,
        "-i", str(input_path),
        "-o", str(output_dir),
        "-d", database_metadata["path"],
        "-t", str(parameters["threads"]),
        "-p", prefix,
        "-e", parameters["evalue"],
        "-g", parameters["gene_predictor"],
        "-f",
        "--fast",
        "--skip_mash",
        "--skip_extra_annotations",
    ]
    timeout_seconds = max(
        1, int(configuration.get("lysogeny_screen_timeout") or 600)
    )
    input_sha256 = hashlib.sha256(fasta_text.encode("utf-8")).hexdigest()
    cache_key = screening_capabilities.screening_cache_key(
        sequence_sha256=input_sha256,
        accession=accession,
        tool="Pharokka/PHROGs",
        tool_version=capability.get("tool_version"),
        database_version=database_metadata.get("version"),
        database_date=database_metadata.get("release_date"),
        database_identity_sha256=database_metadata.get("identity_sha256"),
        parameters=parameters,
        parser_schema_version=screening_capabilities.PHAROKKA_PARSER_SCHEMA_VERSION,
        schema_adapter_version=str(
            request.get("schema_adapter_version") or "historical-adapter-v1"
        ),
        canonical_claim_type="genomic_lysogeny_markers",
        claim_type_version=str(request.get("claim_type_version") or "1.0"),
        capability_id="independent_phage_annotation_marker_screen",
        capability_version="1.0",
        candidate_identity={
            "candidate_id": request.get("candidate_id"),
            "accession_version": accession,
            "identity_scope": request.get("identity_scope") or "canonical_reference_entity",
        },
    )
    cached = screening_capabilities.load_screen_cache(
        configuration.get("screening_cache_dir"), cache_key,
    )
    if cached:
        cached_output_name = Path(
            str(cached.get("output_path") or f"{prefix}.gff")
        ).name
        materialized = materialize_cached_screen_artifact(
            cached,
            input_path=input_path,
            output_path=output_dir / cached_output_name,
            command=command,
        )
        if materialized:
            return materialized
    execution_started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=pharokka_runtime_environment(executable),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "executed": True,
            "status": "failed",
            "result_status": "timeout",
            "failure_class": "timeout",
            "reason": "independent_lysogeny_screen_timeout",
            "error": str(exc),
            "command": command,
        }
    except OSError as exc:
        return {
            "executed": False,
            "status": "capability_blocker",
            "result_status": "capability_blocker",
            "failure_class": "capability",
            "reason": "independent_lysogeny_screen_execution_unavailable",
            "error": str(exc),
            "command": command,
        }
    runtime_seconds = round(time.monotonic() - execution_started, 6)
    if completed.returncode != 0:
        return {
            "executed": True,
            "status": "failed",
            "result_status": "nonzero_exit",
            "failure_class": "tool_failure",
            "reason": "independent_lysogeny_screen_nonzero_exit",
            "tool": "Pharokka/PHROGs",
            "tool_version": capability.get("tool_version"),
            "database_version": database_metadata.get("version"),
            "database_date": database_metadata.get("release_date"),
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    gff_path = next(iter(sorted(output_dir.glob("*.gff"))), None)
    if not gff_path:
        return {
            "executed": True,
            "status": "failed",
            "result_status": "malformed_output",
            "failure_class": "malformed_output",
            "reason": "pharokka_gff_output_missing",
            "command": command,
            "returncode": completed.returncode,
        }
    gff_text = gff_path.read_text(encoding="utf-8")
    summary = screening_capabilities.parse_pharokka_gff(gff_text)
    if summary.get("status") != "completed":
        return {
            "executed": True,
            "status": "failed",
            "result_status": "malformed_output",
            "failure_class": "malformed_output",
            "reason": summary.get("reason") or "pharokka_output_malformed",
            "parser_result": summary,
            "command": command,
            "returncode": completed.returncode,
        }
    result = {
        "executed": True,
        "status": "completed",
        "result_status": "success",
        "failure_class": None,
        "reason": None,
        "tool": "Pharokka/PHROGs",
        "tool_version": capability.get("tool_version"),
        "configured_executable": executable,
        "database": database_metadata.get("path"),
        "database_version": database_metadata.get("version"),
        "database_date": database_metadata.get("release_date"),
        "database_identity_sha256": database_metadata.get("identity_sha256"),
        "parameters": parameters,
        "thresholds": {
            "phrogs_hmm_evalue": parameters["evalue"],
            "gene_prediction": parameters["gene_predictor"],
        },
        "parser_schema_version": screening_capabilities.PHAROKKA_PARSER_SCHEMA_VERSION,
        "command": command,
        "returncode": completed.returncode,
        "runtime_seconds": runtime_seconds,
        "subprocess_executed": True,
        "fresh_execution": True,
        "execution_mode": "fresh_execution",
        "timeout_seconds": timeout_seconds,
        "input_accession": accession,
        "observed_fasta_accession": observed_accession,
        "identity_scope": "canonical_reference_entity",
        "exact_delfi_input_identity_proven": False,
        "input_fasta_path": str(input_path),
        "input_fasta_sha256": input_sha256,
        "output_path": str(gff_path),
        "output_sha256": hashlib.sha256(gff_text.encode("utf-8")).hexdigest(),
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "summary": summary,
        "negative_result_limitation": (
            "No detected marker means no match within Pharokka's "
            f"{parameters['gene_predictor']} gene calls, PHROGs database, "
            "and configured E-value; divergent, "
            "novel, non-coding, or missed genes are not excluded."
        ),
        "cache_key": cache_key,
        "cache_hit": False,
    }
    result["cache_path"] = screening_capabilities.write_screen_cache(
        configuration.get("screening_cache_dir"), cache_key, result,
    )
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
        identity = resolve_accession(
            candidate_id,
            identity_terms,
            calls,
            candidate_identity_contract=request.get(
                "candidate_identity_contract"
            ),
        )
        accession = identity.get("accession")
        genbank_text = ""
        annotations = None
        reference_fixture_path = None
        if accession:
            screen_configuration = dict(
                request.get("independent_sequence_screen") or {}
            )
            fixture_text, reference_fixture_path = _saved_reference_text(
                screen_configuration,
                accession,
                calls,
                "nuccore_efetch_genbank",
                "genbank",
            )
            genbank_text = (
                fixture_text
                if fixture_text is not None
                else _ncbi_text(
                    NCBI_EFETCH,
                    {
                        "db": "nuccore",
                        "id": accession,
                        "rettype": "gb",
                        "retmode": "text",
                    },
                    calls,
                    "nuccore_efetch_genbank",
                    expected_format="genbank",
                )
            )
            if genbank_text:
                annotations = parse_genbank_annotations(genbank_text)
        cached_reference = {
            "identity": identity,
            "accession": accession,
            "genbank_text": genbank_text,
            "annotations": annotations,
            "reference_artifact_id": stable_id("candidate-reference", candidate_id, accession),
            "reference_fixture_path": reference_fixture_path,
        }
        reference_entries[reference_key] = cached_reference
    identity = dict(cached_reference.get("identity") or {})
    accession = cached_reference.get("accession")
    genbank_text = cached_reference.get("genbank_text") or ""
    annotations = cached_reference.get("annotations")
    reference_artifact_id = cached_reference.get("reference_artifact_id")
    reference_fixture_path = cached_reference.get("reference_fixture_path")
    semantic_domain = str(request.get("semantic_domain") or request.get("evidence_domain") or "")
    claim_type = str(request.get("claim_type") or "")
    amr_domain = semantic_domain == "amr_virulence" or claim_type in {"amr_virulence", "amr_virulence_absence"}
    lifestyle_domain = semantic_domain == "lysogeny_lifestyle" or claim_type in {
        "lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
    }
    transduction_domain = semantic_domain == "transduction_safety" or claim_type in {
        "transduction_safety", "transduction_safety_absence",
    }
    fasta_text = ""
    screen = {
        "executed": False,
        "status": "not_requested",
        "reason": "not_applicable_to_claim_type",
    }
    screen_configuration = dict(request.get("independent_sequence_screen") or {})
    genomic_marker_screen = bool(
        lifestyle_domain
        and "GENOMIC_LYSOGENY_MARKERS" in leaf_claim_id.upper()
    )
    capability_name = (
        "amr_virulence_screen" if amr_domain else
        "lysogeny_mobile_element_screen" if genomic_marker_screen else
        None
    )
    capability = (
        _screen_capability(screen_configuration, capability_name)
        if capability_name else {}
    )
    if accession and capability.get("available"):
        if accession not in fasta_entries:
            fixture_fasta, _ = _saved_reference_text(
                screen_configuration,
                accession,
                calls,
                "nuccore_efetch_fasta_for_independent_screen",
                "fasta",
            )
            fasta_entries[accession] = (
                fixture_fasta
                if fixture_fasta is not None
                else _ncbi_text(
                    NCBI_EFETCH,
                    {
                        "db": "nuccore",
                        "id": accession,
                        "rettype": "fasta",
                        "retmode": "text",
                    },
                    calls,
                    "nuccore_efetch_fasta_for_independent_screen",
                    expected_format="fasta",
                )
            )
        fasta_text = fasta_entries.get(accession) or ""
    if accession and amr_domain:
        screen = execute_independent_sequence_screen(
            fasta_text, accession, request, artifact_dir,
        )
    elif accession and genomic_marker_screen:
        screen = execute_independent_lifestyle_screen(
            fasta_text, accession, request, artifact_dir,
        )

    if not accession:
        terminal_reason = "blocked_exact_accession_required"
        terminal_detail = "exact_candidate_accession_not_resolved_from_input_or_nuccore_search"
    elif not genbank_text:
        terminal_detail = backend_terminal_detail(
            calls, "nuccore_efetch_genbank",
        )
        terminal_reason = (
            "terminal_unresolved"
            if terminal_detail == "authoritative_backend_successful_zero_result"
            else "blocked_authoritative_backend"
        )
    elif amr_domain and screen.get("status") == "completed":
        terminal_reason = "independent_sequence_screen_completed"
        terminal_detail = "independent_sequence_screen_completed"
    elif amr_domain and screen.get("status") == "capability_blocker":
        # Annotation lookup completed.  It is deliberately insufficient for
        # absence claims without a configured independent sequence-screening
        # tool and is recorded as an honest terminal capability boundary.
        terminal_reason = "blocked_missing_sequence_screen_capability"
        terminal_detail = screen.get("reason")
    elif amr_domain:
        terminal_reason = "blocked_independent_sequence_screen_failure"
        terminal_detail = screen.get("reason") or "independent_sequence_screen_failed"
    elif genomic_marker_screen and screen.get("status") == "completed":
        terminal_reason = "independent_genomic_marker_screen_completed"
        terminal_detail = "independent_genomic_marker_screen_completed"
    elif genomic_marker_screen and screen.get("status") == "capability_blocker":
        terminal_reason = "blocked_missing_lysogeny_screen_capability"
        terminal_detail = screen.get("reason")
    elif genomic_marker_screen:
        terminal_reason = "blocked_independent_lysogeny_screen_failure"
        terminal_detail = (
            screen.get("reason") or "independent_lysogeny_screen_failed"
        )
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
            "backend": (
                "saved NCBI GenBank reference fixture"
                if call.get("fixture_mode") else "NCBI GenBank/nuccore"
            ),
            "operation": call.get("operation"),
            "executed": bool(call.get("executed")),
            "response_received": bool(call.get("response_received")),
            "status_code": call.get("status_code"),
            "result_status": call.get("result_status"),
            "failure_class": call.get("failure_class"),
            "zero_result": bool(call.get("zero_result")),
            "error": call.get("error"),
        }
        for index, call in enumerate(calls, start=1)
    ]
    artifact = {
        "schema_version": "2026-07-29.external-genome-screening-v2",
        "generated_at_utc": utc_now(),
        "candidate_id": candidate_id,
        "leaf_claim_id": leaf_claim_id,
        "claim_type": request.get("claim_type"),
        "identity_resolution": identity,
        "authoritative_source": (
            "saved NCBI GenBank reference fixture"
            if reference_fixture_path else "NCBI GenBank/nuccore"
        ),
        "accession": accession,
        "calls": calls,
        "backend_requests": backend_requests,
        "genbank_sha256": hashlib.sha256(genbank_text.encode("utf-8")).hexdigest() if genbank_text else None,
        "annotation_summary": annotations,
        "reference_artifact_id": reference_artifact_id,
        "reference_fixture_path": reference_fixture_path,
        "database_cache_reused": database_cache_reused,
        "independent_sequence_screen": screen,
        "screening_capability": capability,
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
        "authoritative_source": (
            "saved NCBI GenBank reference fixture"
            if reference_fixture_path else "NCBI GenBank/nuccore"
        ),
        "status": (
            "reused" if database_cache_reused else
            "executed" if genbank_text else
            "failed"
        ),
        "result_status": (
            "success"
            if genbank_text else
            next((
                call.get("result_status") for call in reversed(calls)
                if call.get("operation") == "nuccore_efetch_genbank"
            ), "backend_failure")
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
        "reference_fixture_path": reference_fixture_path,
        "database_cache_reused": database_cache_reused,
        "safety_conclusion": "not_inferred_from_annotation_absence",
    }
    if screen.get("status") == "completed" and amr_domain:
        screen_summary = screen.get("summary") or {}
        detected = int(screen_summary.get("amr_hit_count") or 0) + int(screen_summary.get("virulence_hit_count") or 0)
        action_trace = [action_trace, {
            "action_id": stable_id("sequence-screen", candidate_id, leaf_claim_id, accession),
            "action_type": "independent_sequence_screen",
            "executor": "ncbi_amrfinderplus_executor",
            "source_type": "independent_sequence_screen",
            "status": "reused" if screen.get("cache_hit") else "executed",
            "result_status": "completed",
            "cache_hit": bool(screen.get("cache_hit")),
            "subprocess_executed": bool(
                screen.get("subprocess_executed")
            ),
            "execution_mode": screen.get("execution_mode"),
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
    elif screen.get("status") == "completed" and genomic_marker_screen:
        screen_summary = screen.get("summary") or {}
        detected = int(screen_summary.get("marker_count") or 0)
        action_trace = [action_trace, {
            "action_id": stable_id(
                "lysogeny-screen", candidate_id, leaf_claim_id, accession,
            ),
            "action_type": "independent_genomic_marker_screen",
            "executor": "pharokka_phrogs_marker_executor",
            "source_type": "independent_genomic_marker_screen",
            "status": "reused" if screen.get("cache_hit") else "executed",
            "result_status": "completed",
            "cache_hit": bool(screen.get("cache_hit")),
            "subprocess_executed": bool(
                screen.get("subprocess_executed")
            ),
            "execution_mode": screen.get("execution_mode"),
            "accession": accession,
            "identity_status": identity.get("status"),
            "artifact_path": screen.get("output_path"),
            "screening_result": screen,
            "finding": (
                "Pharokka/PHROGs detected lysogeny or mobile-element markers"
                if detected else
                "Pharokka/PHROGs completed with no configured lysogeny or "
                "mobile-element marker hits"
            ),
            "safety_conclusion": (
                "independent_genomic_marker_screen_result_recorded"
            ),
        }]
    else:
        action_trace = [action_trace]
        if amr_domain and screen.get("status") != "not_requested":
            action_trace.append({
                "action_id": stable_id(
                    "sequence-screen", candidate_id, leaf_claim_id, accession,
                ),
                "action_type": "independent_sequence_screen",
                "executor": "ncbi_amrfinderplus_executor",
                "source_type": "independent_sequence_screen",
                "status": screen.get("status"),
                "result_status": screen.get("result_status"),
                "failure_class": screen.get("failure_class"),
                "reason": screen.get("reason"),
                "accession": accession,
                "identity_status": identity.get("status"),
                "screening_result": screen,
                "terminal_reason": terminal_reason,
                "terminal_detail": terminal_detail,
                "safety_conclusion": "not_inferred_without_completed_independent_screen",
            })
        if genomic_marker_screen and screen.get("status") != "not_requested":
            action_trace.append({
                "action_id": stable_id(
                    "lysogeny-screen", candidate_id, leaf_claim_id, accession,
                ),
                "action_type": "independent_genomic_marker_screen",
                "executor": "pharokka_phrogs_marker_executor",
                "source_type": "independent_genomic_marker_screen",
                "status": screen.get("status"),
                "result_status": screen.get("result_status"),
                "failure_class": screen.get("failure_class"),
                "reason": screen.get("reason"),
                "accession": accession,
                "identity_status": identity.get("status"),
                "screening_result": screen,
                "terminal_reason": terminal_reason,
                "terminal_detail": terminal_detail,
                "safety_conclusion": (
                    "not_inferred_without_completed_independent_lysogeny_screen"
                ),
            })
    return {
        "artifact": artifact,
        "artifact_path": str(path),
        "backend_requests": backend_requests,
        "action_result_trace": action_trace,
        "records_found": int(bool(genbank_text)),
        "records_accepted": 0,
        "records_after_identity_filter": int(bool(accession and genbank_text)),
        "records_after_domain_filter": int(bool(accession and annotations)),
        "records_after_directness_filter": int(bool(
            (
                screen.get("status") == "completed"
                and (
                    (amr_domain and (screen.get("summary") or {}).get("marker_detected"))
                    or (
                        lifestyle_domain
                        and (screen.get("summary") or {}).get("marker_detected")
                    )
                )
            )
            or annotations and (
                (amr_domain and (annotations.get("annotation_term_hits") or {}).get("amr_or_virulence_annotations"))
                or (lifestyle_domain and (annotations.get("annotation_term_hits") or {}).get("lifestyle_marker_annotations"))
                or (transduction_domain and (annotations.get("annotation_term_hits") or {}).get("transduction_related_annotations"))
            )
        )),
        "reference_artifact_id": reference_artifact_id,
        "database_cache_reused": database_cache_reused,
        "backend_calls_avoided": 2 if database_cache_reused else 0,
        "terminal_reason": terminal_reason,
        "terminal_detail": terminal_detail,
    }
