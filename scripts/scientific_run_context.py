"""Explicit immutable context for one external scientific-audit run."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import reference_identity


SCIENTIFIC_RUN_CONTEXT_VERSION = "2026-07-29.scientific-run-context-v1"


def _identity_values(payload, wanted_keys):
    values = []

    def visit(value, parent_key=None):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, str(key).casefold())
        elif isinstance(value, list):
            for child in value:
                visit(child, parent_key)
        elif parent_key in wanted_keys and isinstance(value, (str, int)):
            text = str(value).strip()
            if text and text not in values:
                values.append(text)

    visit(payload)
    return values


def candidate_registry_entry(score_file):
    """Derive exactly one candidate from one supplied DELFI score input."""
    score_path = Path(score_file).resolve()
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    candidate_id = str(
        payload.get("sample")
        or payload.get("phage_id")
        or payload.get("candidate_id")
        or score_path.name.removesuffix("_score.json")
    ).strip()
    aliases = _identity_values(
        payload,
        {"alias", "aliases", "validated_alias", "validated_aliases"},
    )
    accessions = _identity_values(
        payload,
        {
            "accession", "accessions", "reported_accession",
            "genome_accession", "phage_accession",
        },
    )
    hosts = _identity_values(
        payload,
        {"host", "hosts", "reported_host", "canonical_host", "host_species"},
    )
    strains = _identity_values(
        payload,
        {"strain", "host_strain", "canonical_strain", "isolate"},
    )
    resolver_payload = {
        "candidate_label": candidate_id,
        "aliases": aliases,
        "reported_accession": accessions[0] if len(accessions) == 1 else None,
        "host": hosts[0] if hosts else None,
        "strain": strains[0] if strains else None,
    }
    external_records = [
        {
            "accession": accession,
            "source": "reported_DELFI_accession",
        }
        for accession in accessions
    ] if len(accessions) > 1 else []
    identity = reference_identity.CandidateIdentityResolver().resolve(
        resolver_payload,
        external_records=external_records,
    )
    return {
        **identity,
        "candidate_id": candidate_id,
        "score_input_path": str(score_path),
        "score_input_sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
        "candidate_source": "supplied_DELFI_score_input",
        "reported_input_accessions": accessions,
        "reported_hosts": hosts,
        "reported_strains": strains,
        "audit_candidate": True,
    }


@dataclass(frozen=True)
class ScientificRunContext:
    schema_version: str
    run_id: str
    reports_dir: str
    output_root: str
    run_directory: str
    cache_root: str
    action_ledger_path: str
    material_leaf_ledger_path: str
    evidence_links_path: str
    session_state_path: str
    llm_state_path: str
    candidate_registry: tuple
    bounded_candidate_workers: int
    audit_scope: str

    def to_dict(self):
        payload = asdict(self)
        payload["candidate_registry"] = list(self.candidate_registry)
        payload["candidate_count"] = len(self.candidate_registry)
        payload["candidate_ids"] = [
            row["candidate_id"] for row in self.candidate_registry
        ]
        payload["candidate_membership_policy"] = (
            "only_supplied_DELFI_score_inputs_become_audit_candidates"
        )
        return payload


def build_scientific_run_context(
    *,
    run_id,
    reports_dir,
    output_root,
    run_directory,
    cache_root,
    traces_dir,
    score_files,
    bounded_candidate_workers,
    audit_scope="all_schema_declared_score_parents",
):
    registry = tuple(candidate_registry_entry(path) for path in score_files)
    candidate_ids = [row["candidate_id"] for row in registry]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("duplicate candidate IDs in supplied DELFI score inputs")
    traces_dir = Path(traces_dir).resolve()
    return ScientificRunContext(
        schema_version=SCIENTIFIC_RUN_CONTEXT_VERSION,
        run_id=str(run_id),
        reports_dir=str(Path(reports_dir).resolve()),
        output_root=str(Path(output_root).resolve()),
        run_directory=str(Path(run_directory).resolve()),
        cache_root=str(Path(cache_root).resolve()),
        action_ledger_path=str(
            traces_dir / "audit_integrity" / "operation_execution_ledger.json"
        ),
        material_leaf_ledger_path=str(
            traces_dir / "audit_integrity" / "canonical_run_state.json"
        ),
        evidence_links_path=str(
            traces_dir / "audit_integrity" / "evidence_links.jsonl"
        ),
        session_state_path=str(traces_dir / "scientific_sessions.json"),
        llm_state_path=str(traces_dir / "llm_run_state.json"),
        candidate_registry=registry,
        bounded_candidate_workers=max(1, int(bounded_candidate_workers or 1)),
        audit_scope=str(audit_scope),
    )


def registry_entry(context, candidate_id):
    rows = (
        context.get("candidate_registry") or []
        if isinstance(context, dict)
        else context.candidate_registry
    )
    matches = [
        row for row in rows
        if str(row.get("candidate_id")) == str(candidate_id)
    ]
    return matches[0] if len(matches) == 1 else None
