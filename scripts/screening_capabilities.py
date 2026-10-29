#!/usr/bin/env python3
"""Discovery, parsing, and cache contracts for external genome screens.

Scientific runs never install tools or update databases.  This module only
discovers explicitly pinned capabilities, validates their versions/databases,
and provides deterministic parsers shared by production execution and fixture
diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


CAPABILITY_SCHEMA_VERSION = "2026-07-29.external-screening-capability-v1"
SCREEN_CACHE_SCHEMA_VERSION = "2026-07-29.external-screen-cache-v1"
AMRFINDER_PARSER_SCHEMA_VERSION = "2026-07-29.amrfinder-tsv-parser-v1"
PHAROKKA_PARSER_SCHEMA_VERSION = "2026-07-29.pharokka-gff-parser-v1"
PINNED_AMRFINDER_VERSION = "4.2.7"
PINNED_PHAROKKA_VERSION = "1.7.3"
PINNED_PHAROKKA_DATABASE_VERSION = "1.4.0-v2"
PINNED_PHAROKKA_DATABASE_DATE = "2023-08-23"
PINNED_PHAROKKA_DATABASE_MD5 = "c21144209b993c06fae2dac906d73b96"

AMRFINDER_INSTALL_COMMAND = (
    "micromamba create -n phage-amrfinder -c conda-forge -c bioconda "
    "ncbi-amrfinderplus=4.2.7"
)
PHAROKKA_INSTALL_COMMAND = (
    "micromamba create -n phage-pharokka -c conda-forge -c bioconda "
    "pharokka=1.7.3"
)
PHAROKKA_DATABASE_URL = (
    "https://zenodo.org/records/8276347/files/"
    "pharokka_v1.4.0_databases.tar.gz"
)

AMRFINDER_REQUIRED_HEADER_GROUPS = {
    "symbol": {"element_symbol", "gene_symbol"},
    "name": {"element_name", "gene_name"},
    "type": {"type", "element_type"},
}
LYSOGENY_MARKER_PATTERNS = {
    "integrase": re.compile(r"\bintegrase\b", re.I),
    "recombinase": re.compile(
        r"\b(?:site[- ]specific\s+)?recombinase\b|\bserine recombination\b",
        re.I,
    ),
    "transposase": re.compile(r"\btransposase\b|\binsertion sequence\b", re.I),
    "excisionase": re.compile(r"\bexcisionase\b|\bxis\b", re.I),
    "prophage": re.compile(r"\bprophage\b|\blysogeny\b|\blysogenic\b", re.I),
    "temperate_repressor": re.compile(
        r"\b(?:lysogeny|temperate|cI)[ -]?(?:maintenance )?repressor\b",
        re.I,
    ),
    "attachment_site": re.compile(r"\batt[plrb]?\s+site\b|\battachment site\b", re.I),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def normalized_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def fasta_accession(fasta_text: str) -> str | None:
    first = next(
        (line.strip() for line in (fasta_text or "").splitlines() if line.strip()),
        "",
    )
    if not first.startswith(">"):
        return None
    token = first[1:].split(None, 1)[0].strip()
    if "|" in token:
        token = token.split("|")[-1]
    return token or None


def accession_versions_match(expected: str, observed: str | None) -> bool:
    if not expected or not observed:
        return False
    return str(expected).casefold() == str(observed).casefold()


def parse_amrfinder_tsv(text: str) -> dict:
    """Parse AMRFinderPlus TSV and reject missing/unknown output schemas."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return {
            "status": "malformed_output",
            "reason": "amrfinder_output_missing_header",
            "parser_schema_version": AMRFINDER_PARSER_SCHEMA_VERSION,
            "rows": [],
        }
    reader = csv.DictReader(lines, delimiter="\t")
    headers = list(reader.fieldnames or [])
    normalized = {normalized_header(header): header for header in headers}
    missing_groups = sorted(
        group
        for group, alternatives in AMRFINDER_REQUIRED_HEADER_GROUPS.items()
        if not alternatives.intersection(normalized)
    )
    if missing_groups:
        return {
            "status": "malformed_output",
            "reason": "amrfinder_output_missing_required_columns",
            "missing_column_groups": missing_groups,
            "headers": headers,
            "parser_schema_version": AMRFINDER_PARSER_SCHEMA_VERSION,
            "rows": [],
        }
    parsed_rows = []
    for raw in reader:
        row = {normalized_header(key): str(value or "").strip() for key, value in raw.items()}
        element_type = row.get("type") or row.get("element_type") or ""
        symbol = row.get("element_symbol") or row.get("gene_symbol") or ""
        name = row.get("element_name") or row.get("gene_name") or ""
        parsed_rows.append({
            "element_symbol": symbol,
            "element_name": name,
            "element_type": element_type,
            "element_subtype": row.get("subtype") or row.get("element_subtype"),
            "method": row.get("method"),
            "contig_id": row.get("contig_id") or row.get("protein_identifier"),
            "start": row.get("start"),
            "stop": row.get("stop"),
            "strand": row.get("strand"),
            "coverage_percent": row.get("coverage_of_reference"),
            "identity_percent": row.get("identity_to_reference"),
            "closest_reference_accession": row.get("closest_reference_accession"),
            "hmm_accession": row.get("hmm_accession"),
            "raw": row,
        })
    amr_hits = [
        row for row in parsed_rows
        if row["element_type"].strip().upper() == "AMR"
    ]
    virulence_hits = [
        row for row in parsed_rows
        if row["element_type"].strip().upper() == "VIRULENCE"
    ]
    return {
        "status": "completed",
        "parser_schema_version": AMRFINDER_PARSER_SCHEMA_VERSION,
        "headers": headers,
        "row_count": len(parsed_rows),
        "amr_hit_count": len(amr_hits),
        "virulence_hit_count": len(virulence_hits),
        "marker_detected": bool(amr_hits or virulence_hits),
        "rows": parsed_rows,
        "amr_hits": amr_hits,
        "virulence_hits": virulence_hits,
    }


def _gff_attributes(text: str) -> dict:
    result = {}
    for item in str(text or "").split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def parse_pharokka_gff(text: str) -> dict:
    """Parse stable GFF3 output and extract declared temperate-risk markers."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not any(line.startswith("##gff-version 3") for line in lines[:5]):
        return {
            "status": "malformed_output",
            "reason": "pharokka_output_missing_gff3_header",
            "parser_schema_version": PHAROKKA_PARSER_SCHEMA_VERSION,
            "markers": [],
        }
    features = []
    malformed_rows = []
    for line_number, line in enumerate(lines, start=1):
        if line == "##FASTA":
            break
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 9:
            malformed_rows.append(line_number)
            continue
        seqid, source, feature_type, start, end, score, strand, phase, attributes_text = fields
        try:
            start_value = int(start)
            end_value = int(end)
        except ValueError:
            malformed_rows.append(line_number)
            continue
        attributes = _gff_attributes(attributes_text)
        annotation = " ".join(
            str(attributes.get(key) or "")
            for key in (
                "product", "function", "Name", "gene", "phrog",
                "top_hit", "custom_annotation", "note",
            )
        )
        marker_types = sorted(
            name for name, pattern in LYSOGENY_MARKER_PATTERNS.items()
            if pattern.search(annotation)
        )
        feature = {
            "seqid": seqid,
            "source": source,
            "feature_type": feature_type,
            "start": start_value,
            "end": end_value,
            "strand": strand,
            "score": score,
            "phase": phase,
            "attributes": attributes,
            "annotation": annotation.strip(),
            "marker_types": marker_types,
        }
        features.append(feature)
    if malformed_rows:
        return {
            "status": "malformed_output",
            "reason": "pharokka_output_has_malformed_feature_rows",
            "malformed_line_numbers": malformed_rows,
            "parser_schema_version": PHAROKKA_PARSER_SCHEMA_VERSION,
            "markers": [],
        }
    markers = [
        {
            "marker_type": marker_type,
            "seqid": feature["seqid"],
            "start": feature["start"],
            "end": feature["end"],
            "strand": feature["strand"],
            "feature_type": feature["feature_type"],
            "annotation": feature["annotation"],
            "phrog": feature["attributes"].get("phrog"),
            "top_hit": feature["attributes"].get("top_hit"),
        }
        for feature in features
        for marker_type in feature["marker_types"]
    ]
    return {
        "status": "completed",
        "parser_schema_version": PHAROKKA_PARSER_SCHEMA_VERSION,
        "feature_count": len(features),
        "marker_count": len(markers),
        "marker_detected": bool(markers),
        "markers": markers,
    }


def _resolve_executable(configured: str | None, command_name: str) -> str | None:
    candidate = str(configured or "").strip()
    if candidate:
        if "/" in candidate:
            path = Path(candidate)
            return str(path.resolve()) if path.is_file() else None
        return shutil.which(candidate)
    return shutil.which(command_name)


def _probe(command: list[str], timeout: int = 20) -> dict:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return {"status": "timeout", "error": str(exc), "command": command}
    except OSError as exc:
        return {"status": "unavailable", "error": str(exc), "command": command}
    output = "\n".join(
        value.strip() for value in (completed.stdout, completed.stderr) if value.strip()
    )
    return {
        "status": "success" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "output": output,
        "command": command,
    }


def _version_from_output(text: str) -> str | None:
    match = re.search(r"\b(\d+\.\d+(?:\.\d+)?)\b", str(text or ""))
    return match.group(1) if match else None


def _database_metadata(
    path_value: str | None,
    *,
    configured_version: str | None = None,
    configured_date: str | None = None,
) -> dict:
    path = Path(str(path_value or "")).expanduser() if path_value else None
    if not path or not path.is_dir():
        return {
            "available": False,
            "path": str(path) if path else None,
            "version": configured_version,
            "release_date": configured_date,
            "reason": "database_directory_unavailable",
        }
    try:
        has_entries = any(path.iterdir())
    except OSError:
        has_entries = False
    if not has_entries:
        return {
            "available": False,
            "path": str(path.resolve()),
            "version": configured_version,
            "release_date": configured_date,
            "reason": "database_directory_empty_or_unreadable",
        }
    version_file = next(
        (
            candidate
            for candidate in (
                path / "version.txt",
                path / "database_version.txt",
                path / "VERSION",
            )
            if candidate.is_file()
        ),
        None,
    )
    version_text = ""
    if version_file:
        try:
            version_text = version_file.read_text(encoding="utf-8").strip()
        except OSError:
            version_text = ""
    version = configured_version or _version_from_output(version_text)
    release_date = configured_date
    if not release_date:
        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", version_text)
        release_date = date_match.group(1) if date_match else None
    identity_payload = {
        "path": str(path.resolve()),
        "version": version,
        "release_date": release_date,
        "version_file_text": version_text,
    }
    return {
        "available": bool(version and release_date),
        "path": str(path.resolve()),
        "version": version,
        "release_date": release_date,
        "identity_sha256": sha256_text(json.dumps(identity_payload, sort_keys=True)),
        "version_file": str(version_file) if version_file else None,
        "reason": None if version and release_date else "database_version_or_date_unavailable",
    }


def discover_tool_capability(
    tool: str,
    configuration: dict,
) -> dict:
    if tool == "amrfinder":
        executable_name = "amrfinder"
        configured_executable = configuration.get("amrfinder_executable")
        database_path = configuration.get("amrfinder_database")
        expected_version = str(
            configuration.get("amrfinder_expected_version")
            or PINNED_AMRFINDER_VERSION
        )
        configured_db_version = configuration.get("amrfinder_database_version")
        configured_db_date = configuration.get("amrfinder_database_date")
        install_command = AMRFINDER_INSTALL_COMMAND
        version_args = ["--version"]
        database_args = ["--database_version"]
    elif tool == "pharokka":
        executable_name = "pharokka.py"
        configured_executable = configuration.get("pharokka_executable")
        database_path = configuration.get("pharokka_database")
        expected_version = str(
            configuration.get("pharokka_expected_version")
            or PINNED_PHAROKKA_VERSION
        )
        configured_db_version = (
            configuration.get("pharokka_database_version")
            or PINNED_PHAROKKA_DATABASE_VERSION
        )
        configured_db_date = (
            configuration.get("pharokka_database_date")
            or PINNED_PHAROKKA_DATABASE_DATE
        )
        install_command = PHAROKKA_INSTALL_COMMAND
        version_args = ["--version"]
        database_args = []
    else:
        raise ValueError(f"unknown screening tool: {tool}")

    if configuration.get(f"{tool}_policy") == "blocked":
        return {
            "tool": tool,
            "state": "blocked_by_policy",
            "available": False,
            "executable": None,
            "expected_tool_version": expected_version,
            "setup_hint": install_command,
        }

    executable = _resolve_executable(configured_executable, executable_name)
    if not executable:
        return {
            "tool": tool,
            "state": "unavailable_installable",
            "available": False,
            "executable": None,
            "configured_executable": configured_executable,
            "expected_tool_version": expected_version,
            "setup_hint": install_command,
            "reason": "pinned_executable_not_found",
        }

    version_probe = _probe([executable, *version_args])
    observed_version = _version_from_output(version_probe.get("output"))
    if version_probe.get("status") != "success":
        return {
            "tool": tool,
            "state": "technically_failed",
            "available": False,
            "executable": executable,
            "expected_tool_version": expected_version,
            "version_probe": version_probe,
            "reason": "tool_version_probe_failed",
            "setup_hint": install_command,
        }
    if observed_version != expected_version:
        return {
            "tool": tool,
            "state": "version_mismatch",
            "available": False,
            "executable": executable,
            "tool_version": observed_version,
            "expected_tool_version": expected_version,
            "version_probe": version_probe,
            "reason": "unpinned_tool_version_refused",
            "setup_hint": install_command,
        }

    database = _database_metadata(
        database_path,
        configured_version=configured_db_version,
        configured_date=configured_db_date,
    )
    database_probe = None
    if tool == "amrfinder" and database.get("available"):
        database_probe = _probe(
            [executable, "--database", database["path"], *database_args]
        )
        if database_probe.get("status") == "success":
            probe_version = _version_from_output(database_probe.get("output"))
            if probe_version and not database.get("version"):
                database["version"] = probe_version
    if not database.get("available"):
        return {
            "tool": tool,
            "state": "database_unavailable",
            "available": False,
            "executable": executable,
            "tool_version": observed_version,
            "expected_tool_version": expected_version,
            "database": database,
            "database_probe": database_probe,
            "reason": database.get("reason"),
            "setup_hint": install_command,
        }
    if database_probe and database_probe.get("status") != "success":
        return {
            "tool": tool,
            "state": "technically_failed",
            "available": False,
            "executable": executable,
            "tool_version": observed_version,
            "database": database,
            "database_probe": database_probe,
            "reason": "database_version_probe_failed",
            "setup_hint": install_command,
        }
    return {
        "tool": tool,
        "state": "available_executable",
        "available": True,
        "executable": executable,
        "tool_version": observed_version,
        "expected_tool_version": expected_version,
        "database": database,
        "version_probe": version_probe,
        "database_probe": database_probe,
        "setup_hint": install_command,
    }


def discover_screening_capabilities(configuration: dict | None = None) -> dict:
    configuration = dict(configuration or {})
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "generated_at_utc": utc_now(),
        "installation_policy": (
            "diagnostic_only; scientific runs never install tools or update databases"
        ),
        "capabilities": {
            "amr_virulence_screen": discover_tool_capability(
                "amrfinder", configuration,
            ),
            "lysogeny_mobile_element_screen": discover_tool_capability(
                "pharokka", configuration,
            ),
        },
        "pinned_deployment": {
            "amrfinderplus": {
                "version": PINNED_AMRFINDER_VERSION,
                "install_command": AMRFINDER_INSTALL_COMMAND,
            },
            "pharokka": {
                "version": PINNED_PHAROKKA_VERSION,
                "install_command": PHAROKKA_INSTALL_COMMAND,
                "database_version": PINNED_PHAROKKA_DATABASE_VERSION,
                "database_release_date": PINNED_PHAROKKA_DATABASE_DATE,
                "database_url": PHAROKKA_DATABASE_URL,
                "database_archive_md5": PINNED_PHAROKKA_DATABASE_MD5,
            },
        },
    }


def screening_cache_key(
    *,
    sequence_sha256: str,
    accession: str,
    tool: str,
    tool_version: str,
    database_version: str,
    database_date: str,
    database_identity_sha256: str | None = None,
    parameters: dict,
    parser_schema_version: str,
    schema_adapter_version: str = "historical-adapter-v1",
    canonical_claim_type: str = "historical-screen-claim",
    claim_type_version: str = "migration-v1",
    capability_id: str = "historical-screen-capability",
    capability_version: str = "migration-v1",
    candidate_identity: dict | None = None,
) -> dict:
    contract = {
        "schema_version": SCREEN_CACHE_SCHEMA_VERSION,
        "sequence_sha256": sequence_sha256,
        "accession_version": accession,
        "tool": tool,
        "tool_version": tool_version,
        "database_version": database_version,
        "database_date": database_date,
        "database_identity_sha256": database_identity_sha256,
        "parameters": parameters,
        "parser_schema_version": parser_schema_version,
        "schema_adapter_version": schema_adapter_version,
        "canonical_claim_type": canonical_claim_type,
        "claim_type_version": claim_type_version,
        "capability_id": capability_id,
        "capability_version": capability_version,
        "candidate_identity": candidate_identity or {
            "accession_version": accession,
        },
    }
    return {
        "contract": contract,
        "key_sha256": sha256_text(json.dumps(contract, sort_keys=True)),
    }


def load_screen_cache(cache_dir: str | Path | None, expected_key: dict) -> dict | None:
    if not cache_dir:
        return None
    cache_root = Path(cache_dir)

    def validated_result(path: Path, required_key: dict) -> dict | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("cache_key") != required_key:
            return None
        result = payload.get("result")
        if not isinstance(result, dict) or result.get("status") != "completed":
            return None
        return result

    path = cache_root / f"{expected_key['key_sha256']}.json"
    result = validated_result(path, expected_key)
    if result is not None:
        return {**result, "cache_hit": True, "cache_path": str(path)}

    # Cache records written before database-content identity became part of the
    # key remain reusable only when the result itself recorded the exact
    # requested database identity.  This is a compatibility lookup, not a
    # relaxation: every other scientific input remains content-addressed and a
    # missing or mismatched database identity is rejected.
    contract = dict(expected_key.get("contract") or {})
    expected_database_identity = contract.pop("database_identity_sha256", None)
    if not expected_database_identity:
        return None
    legacy_key = {
        "contract": contract,
        "key_sha256": sha256_text(json.dumps(contract, sort_keys=True)),
    }
    legacy_path = cache_root / f"{legacy_key['key_sha256']}.json"
    legacy_result = validated_result(legacy_path, legacy_key)
    if (
        legacy_result is None
        or legacy_result.get("database_identity_sha256")
        != expected_database_identity
    ):
        return None
    return {
        **legacy_result,
        "cache_hit": True,
        "cache_path": str(legacy_path),
        "cache_compatibility_mode": (
            "validated_legacy_key_without_database_identity"
        ),
        "requested_cache_key": expected_key,
    }


def write_screen_cache(
    cache_dir: str | Path | None,
    cache_key: dict,
    result: dict,
) -> str | None:
    if not cache_dir or result.get("status") != "completed":
        return None
    cache_root = Path(cache_dir)
    path = cache_root / f"{cache_key['key_sha256']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached_result = dict(result)
    raw_source_value = result.get("output_path")
    raw_source = Path(str(raw_source_value)) if raw_source_value else None
    if raw_source is not None and raw_source.is_file():
        suffix = "".join(raw_source.suffixes) or ".raw"
        raw_cache_path = (
            cache_root / "raw" / f"{cache_key['key_sha256']}{suffix}"
        )
        raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_source, raw_cache_path)
        raw_sha256 = hashlib.sha256(raw_cache_path.read_bytes()).hexdigest()
        if result.get("output_sha256") and raw_sha256 != result["output_sha256"]:
            return None
        cached_result.update({
            "output_path": str(raw_cache_path),
            "output_sha256": raw_sha256,
            "cache_owned_raw_artifact": True,
        })
    payload = {
        "schema_version": SCREEN_CACHE_SCHEMA_VERSION,
        "written_at_utc": utc_now(),
        "cache_key": cache_key,
        "result": cached_result,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def verify_deterministic_fixtures(fixture_dir: str | Path) -> dict:
    fixture_dir = Path(fixture_dir)
    cases = {
        "amr_marker_detected": parse_amrfinder_tsv(
            (fixture_dir / "amrfinder_marker_detected.tsv").read_text(encoding="utf-8")
        ),
        "amr_no_marker": parse_amrfinder_tsv(
            (fixture_dir / "amrfinder_no_marker.tsv").read_text(encoding="utf-8")
        ),
        "lysogeny_marker_detected": parse_pharokka_gff(
            (fixture_dir / "pharokka_marker_detected.gff").read_text(encoding="utf-8")
        ),
        "lysogeny_no_marker": parse_pharokka_gff(
            (fixture_dir / "pharokka_no_marker.gff").read_text(encoding="utf-8")
        ),
    }
    passed = bool(
        cases["amr_marker_detected"].get("marker_detected")
        and cases["amr_no_marker"].get("status") == "completed"
        and not cases["amr_no_marker"].get("marker_detected")
        and cases["lysogeny_marker_detected"].get("marker_detected")
        and cases["lysogeny_no_marker"].get("status") == "completed"
        and not cases["lysogeny_no_marker"].get("marker_detected")
    )
    return {"passed": passed, "fixture_dir": str(fixture_dir), "cases": cases}


def run_candidate_offline_capability_smoke(
    capability_snapshot: dict,
    reference_fixture_dir: str | Path,
    artifact_dir: str | Path,
    *,
    candidate_id: str,
) -> dict:
    """Execute the two canonical-reference screens for one named candidate."""
    import genome_database

    candidate_id = str(candidate_id or "").strip()
    if not candidate_id:
        raise ValueError("candidate_id is required for a screening smoke")
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "saved_reference_fixture_dir": str(Path(reference_fixture_dir).resolve()),
        "capability_snapshot": capability_snapshot,
        "screening_cache_dir": str(artifact_dir / "cache"),
    }
    cases = {}
    for leaf_suffix, claim_type, semantic_domain in (
        ("AMR_VIRULENCE", "amr_virulence", "amr_virulence"),
        (
            "GENOMIC_LYSOGENY_MARKERS",
            "lifestyle_safety",
            "lysogeny_lifestyle",
        ),
    ):
        leaf_claim_id = f"{candidate_id}_{leaf_suffix}"
        result = genome_database.execute_database_request(
            {
                "candidate_id": candidate_id,
                "leaf_claim_id": leaf_claim_id,
                "claim_type": claim_type,
                "semantic_domain": semantic_domain,
                "claim_direction": "absence",
                "candidate_identity_terms": [candidate_id],
                "independent_sequence_screen": configuration,
            },
            artifact_dir,
        )
        cases[leaf_claim_id] = {
            "terminal_reason": result.get("terminal_reason"),
            "terminal_detail": result.get("terminal_detail"),
            "artifact_path": result.get("artifact_path"),
            "action_result_trace": result.get("action_result_trace"),
        }
    completed = all(
        row.get("terminal_reason") in {
            "independent_sequence_screen_completed",
            "independent_genomic_marker_screen_completed",
        }
        for row in cases.values()
    )
    return {
        "candidate_id": candidate_id,
        "identity_scope": "canonical_reference_entity",
        "exact_delfi_input_identity_proven": False,
        "completed": completed,
        "cases": cases,
    }


def run_phi29_offline_capability_smoke(
    capability_snapshot: dict,
    reference_fixture_dir: str | Path,
    artifact_dir: str | Path,
) -> dict:
    """Compatibility wrapper for the original golden Phi29 diagnostic."""
    return run_candidate_offline_capability_smoke(
        capability_snapshot,
        reference_fixture_dir,
        artifact_dir,
        candidate_id="Phi29",
    )


def configuration_from_args(args) -> dict:
    return {
        "amrfinder_executable": args.amrfinder_executable,
        "amrfinder_database": args.amrfinder_database,
        "amrfinder_database_version": args.amrfinder_database_version,
        "amrfinder_database_date": args.amrfinder_database_date,
        "pharokka_executable": args.pharokka_executable,
        "pharokka_database": args.pharokka_database,
        "pharokka_database_version": args.pharokka_database_version,
        "pharokka_database_date": args.pharokka_database_date,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnose pinned external genomic-screening capabilities."
    )
    parser.add_argument("command", nargs="?", default="diagnose", choices=["diagnose"])
    parser.add_argument("--amrfinder-executable", default=os.environ.get("AMRFINDER_EXECUTABLE"))
    parser.add_argument("--amrfinder-database", default=os.environ.get("AMRFINDER_DATABASE"))
    parser.add_argument("--amrfinder-database-version", default=os.environ.get("AMRFINDER_DATABASE_VERSION"))
    parser.add_argument("--amrfinder-database-date", default=os.environ.get("AMRFINDER_DATABASE_DATE"))
    parser.add_argument("--pharokka-executable", default=os.environ.get("PHAROKKA_EXECUTABLE"))
    parser.add_argument("--pharokka-database", default=os.environ.get("PHAROKKA_DATABASE"))
    parser.add_argument("--pharokka-database-version", default=os.environ.get("PHAROKKA_DATABASE_VERSION"))
    parser.add_argument("--pharokka-database-date", default=os.environ.get("PHAROKKA_DATABASE_DATE"))
    parser.add_argument(
        "--verify-fixture",
        action="store_true",
        help="Validate deterministic detected/no-detected parser fixtures.",
    )
    parser.add_argument(
        "--fixture-dir",
        default=str(
            Path(__file__).resolve().parents[1]
            / "tests" / "fixtures" / "external_screening"
        ),
    )
    parser.add_argument("--json-output", default=None)
    parser.add_argument(
        "--phi29-reference-fixture-dir",
        default=None,
        help="Compatibility alias for --reference-fixture-dir with --candidate Phi29.",
    )
    parser.add_argument(
        "--reference-fixture-dir",
        default=None,
        help="Run a bounded candidate canonical-reference smoke from saved GenBank/FASTA fixtures.",
    )
    parser.add_argument("--candidate", default="Phi29")
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Artifact directory for --phi29-reference-fixture-dir.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = discover_screening_capabilities(configuration_from_args(args))
    if args.verify_fixture:
        try:
            result["fixture_verification"] = verify_deterministic_fixtures(
                args.fixture_dir
            )
        except OSError as exc:
            result["fixture_verification"] = {
                "passed": False,
                "error": str(exc),
            }
    reference_fixture_dir = (
        args.reference_fixture_dir or args.phi29_reference_fixture_dir
    )
    if reference_fixture_dir:
        candidate_id = (
            "Phi29" if args.phi29_reference_fixture_dir and not args.reference_fixture_dir
            else args.candidate
        )
        artifact_dir = (
            args.artifact_dir
            or Path(args.json_output or "screening-diagnostic.json").parent
            / f"{str(candidate_id).lower()}_smoke"
        )
        result["candidate_capability_smoke"] = run_candidate_offline_capability_smoke(
            result,
            reference_fixture_dir,
            artifact_dir,
            candidate_id=candidate_id,
        )
        if args.phi29_reference_fixture_dir and not args.reference_fixture_dir:
            result["phi29_capability_smoke"] = result["candidate_capability_smoke"]
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    external_ready = all(
        capability.get("available")
        for capability in result["capabilities"].values()
    )
    fixture_ready = (
        not args.verify_fixture
        or result.get("fixture_verification", {}).get("passed") is True
    )
    return 0 if external_ready and fixture_ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
