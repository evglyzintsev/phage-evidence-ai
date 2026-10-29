"""Curated reference identities used only for exact named reference phages.

These mappings allow a score that explicitly names a canonical reference phage
to reach its authoritative NCBI record. They do not establish that an
otherwise unspecified user isolate has the reference sequence. Callers must
retain that scope limitation in their audit output.
"""

import json
import re
from pathlib import Path


REFERENCE_IDENTITY_CATALOG_VERSION = "2026-07-19.ncbi-reference-phage-v1"
REFERENCE_IDENTITY_REGISTRY_PATH = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "reference_identities.v1.json"
)


def load_reference_identity_registry(path=REFERENCE_IDENTITY_REGISTRY_PATH):
    """Load candidate data from the versioned registry, never code branches."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("catalog_version") != REFERENCE_IDENTITY_CATALOG_VERSION:
        raise ValueError("reference identity registry version mismatch")
    records = payload.get("identities")
    if not isinstance(records, list):
        raise ValueError("reference identity registry identities must be a list")
    registry = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("reference identity registry record must be an object")
        accession = str(record.get("accession") or "").strip()
        canonical_name = str(record.get("canonical_name") or "").strip()
        aliases = tuple(
            str(alias).strip()
            for alias in record.get("aliases") or []
            if str(alias).strip()
        )
        if not accession or not canonical_name or not aliases:
            raise ValueError("reference identity registry record is incomplete")
        key = normalize_identity_name(record.get("registry_key") or aliases[0])
        if key in registry:
            raise ValueError(f"duplicate reference identity registry key: {key}")
        registry[key] = {
            **record,
            "canonical_name": canonical_name,
            "accession": accession,
            "aliases": aliases,
        }
    return registry

_DERIVATIVE_OR_NONREFERENCE_TERMS = (
    "derivative",
    "recombinant",
    "engineered",
    "mutant",
    "variant",
    "like",
    "chimera",
    "refactor",
)

_TOOL_OR_COMPONENT_SOURCE_TERMS = (
    "rna polymerase",
    "dna polymerase",
    "promoter system",
    "promoter vector",
    "expression system",
    "packaging vector",
    "cloning vector",
    "delivery vector",
    "virus-like particle",
    "capsid platform",
    "molecular motor",
    "dna-packaging motor",
    "packaging rna",
    "motor rna",
    "prna",
    "rna nanoparticle",
    "nanoparticle",
    "recombinant protein",
)


def normalize_identity_name(value):
    """Normalize a name for exact catalog-alias matching only."""
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


CANONICAL_REFERENCE_IDENTITIES = load_reference_identity_registry()


def candidate_identity_record(candidate_id):
    candidate_key = normalize_identity_name(candidate_id)
    matches = [
        record for record in CANONICAL_REFERENCE_IDENTITIES.values()
        if candidate_key in {
            normalize_identity_name(alias) for alias in record["aliases"]
        }
    ]
    return matches[0] if len(matches) == 1 else None


def candidate_identity_aliases(candidate_id):
    """Return schema-neutral aliases from identity data, never science logic."""
    candidate = str(candidate_id or "").strip()
    generic = [
        candidate,
        f"bacteriophage {candidate}",
        f"phage {candidate}",
        f"{candidate} bacteriophage",
        f"{candidate} phage",
    ]
    reference = candidate_identity_record(candidate)
    aliases = list((reference or {}).get("aliases") or [])
    canonical_name = (reference or {}).get("canonical_name")
    return list(dict.fromkeys(
        value for value in [*generic, canonical_name, *aliases]
        if str(value or "").strip()
    ))


def candidate_identity_metadata(candidate_id, field):
    reference = candidate_identity_record(candidate_id)
    if not reference:
        return []
    return list(reference.get(field) or [])


def candidate_non_target_context_terms(candidate_id):
    return candidate_identity_metadata(candidate_id, "non_target_context_terms")


def candidate_tool_component_terms(candidate_id):
    return candidate_identity_metadata(candidate_id, "tool_component_terms")


def candidate_phage_context_terms(candidate_id):
    return candidate_identity_metadata(candidate_id, "phage_context_terms")


def foreign_reference_phage_mentioned(candidate_id, value):
    """Detect a different catalogued phage subject using identity data only."""
    text = normalize_identity_name(value)
    target = candidate_identity_record(candidate_id)
    target_accession = (target or {}).get("accession")
    for record in CANONICAL_REFERENCE_IDENTITIES.values():
        if target_accession and record.get("accession") == target_accession:
            continue
        subject_aliases = [
            alias for alias in record.get("aliases") or []
            if "phage" in normalize_identity_name(alias)
        ]
        if any(normalize_identity_name(alias) in text for alias in subject_aliases):
            return True
    return False


def candidate_source_is_tool_or_component(candidate_id, value):
    """Apply global and identity-record tool/component exclusions uniformly."""
    text = normalize_identity_name(value)
    return (
        source_is_tool_or_component_text(text)
        or any(
            normalize_identity_name(term) in text
            for term in candidate_tool_component_terms(candidate_id)
        )
    )


def source_is_tool_or_component_text(value):
    """Return whether a source uses a phage/component as a tool, not its subject."""
    text = normalize_identity_name(value)
    return any(term in text for term in _TOOL_OR_COMPONENT_SOURCE_TERMS)


def canonical_reference_identity(candidate_id, identity_terms=None):
    """Return a reference record only for an exact, non-derivative alias.

    The candidate name itself must be one of the catalog aliases. A nearby
    name such as T7-like or any supplied derivative qualifier is rejected
    rather than guessed. An explicit input accession is intentionally handled
    by the caller first, so this function never overrides score provenance.
    """
    candidate_key = normalize_identity_name(candidate_id)
    terms = [normalize_identity_name(term) for term in identity_terms or [] if str(term).strip()]
    all_terms = [candidate_key, *terms]
    if any(
        re.search(rf"\b{re.escape(term)}\b", value)
        for value in all_terms
        for term in _DERIVATIVE_OR_NONREFERENCE_TERMS
    ):
        return None

    matches = []
    for record in CANONICAL_REFERENCE_IDENTITIES.values():
        if record.get("authoritative_reference", True) is not True:
            continue
        aliases = {normalize_identity_name(alias) for alias in record["aliases"]}
        if candidate_key in aliases:
            matches.append(record)
    if len(matches) != 1:
        return None

    reference = matches[0]
    # Reject a supplied name term that points to a different canonical
    # reference. This makes conflicting score metadata fail closed.
    for term in terms:
        for other in CANONICAL_REFERENCE_IDENTITIES.values():
            other_aliases = {normalize_identity_name(alias) for alias in other["aliases"]}
            if term in other_aliases and other["accession"] != reference["accession"]:
                return None

    return {
        "catalog_version": REFERENCE_IDENTITY_CATALOG_VERSION,
        "canonical_name": reference["canonical_name"],
        "accession": reference["accession"],
        "aliases": list(reference["aliases"]),
        "source": reference["source"],
        "source_url": reference["source_url"],
        "identity_scope": "canonical_reference_entity",
        "scope_limitation": (
            "This resolves the exact canonical reference name for authoritative "
            "database retrieval only; it does not prove that an unspecified "
            "user isolate or score-input genome equals the reference record."
        ),
    }


class CandidateIdentityResolver:
    """One candidate-agnostic resolver for cache, JSON and external records.

    The resolver establishes a named canonical reference entity for evidence
    retrieval.  It never upgrades that result into proof of the exact DELFI
    input sequence.
    """

    schema_version = "2026-07-21.candidate-identity-resolver-v1"

    def resolve(self, candidate, external_records=None):
        payload = candidate if isinstance(candidate, dict) else {"candidate_label": candidate}
        label = str(
            payload.get("candidate_label") or payload.get("sample")
            or payload.get("phage_id") or payload.get("name") or "unknown_candidate"
        ).strip()
        aliases = [
            str(value).strip()
            for value in payload.get("aliases") or payload.get("candidate_aliases") or []
            if str(value).strip()
        ]
        host = payload.get("host") or payload.get("reported_host")
        taxonomy_id = payload.get("taxonomy_id") or payload.get("taxid")
        reported_accession = payload.get("accession") or payload.get("reported_accession")
        terms = [label, *aliases, str(host or "")]
        derivative = any(
            re.search(rf"\b{re.escape(term)}\b", normalize_identity_name(value))
            for value in terms
            for term in _DERIVATIVE_OR_NONREFERENCE_TERMS
        )
        cached = None if derivative else canonical_reference_identity(label, aliases)
        records = [record for record in external_records or [] if isinstance(record, dict)]

        accessions = []
        canonical_names = []
        taxonomy_ids = []
        sources = []
        if reported_accession:
            accessions.append(str(reported_accession))
            sources.append("reported_DELFI_accession")
        if taxonomy_id:
            taxonomy_ids.append(str(taxonomy_id))
            sources.append("reported_DELFI_taxonomy_id")
        if cached:
            accessions.append(cached["accession"])
            canonical_names.append(cached["canonical_name"])
            aliases.extend(cached.get("aliases") or [])
            sources.append(cached["source"])
        for record in records:
            accession = record.get("accession") or record.get("canonical_accession")
            name = record.get("canonical_name") or record.get("scientific_name") or record.get("title")
            taxid = record.get("taxonomy_id") or record.get("taxid")
            source = record.get("source") or record.get("database")
            if accession:
                accessions.append(str(accession))
            if name:
                canonical_names.append(str(name))
            if taxid:
                taxonomy_ids.append(str(taxid))
            if source:
                sources.append(str(source))
            aliases.extend(str(value) for value in record.get("aliases") or [] if str(value).strip())

        accessions = list(dict.fromkeys(accessions))
        canonical_names = list(dict.fromkeys(canonical_names))
        taxonomy_ids = list(dict.fromkeys(taxonomy_ids))
        aliases = list(dict.fromkeys([label, *aliases]))
        ambiguous = derivative or len(accessions) > 1 or len(canonical_names) > 1 or len(taxonomy_ids) > 1
        if derivative:
            status = "engineered_or_derivative_identity"
            confidence = 0.0
        elif ambiguous:
            status = "ambiguous_identity"
            confidence = 0.35
        elif accessions or taxonomy_ids or canonical_names:
            status = "resolved_canonical_reference_entity"
            confidence = 0.95 if cached or reported_accession else 0.85
        else:
            status = "unresolved_identity"
            confidence = 0.0
        return {
            "schema_version": self.schema_version,
            "candidate_id": label,
            "candidate_label": label,
            "candidate_aliases": aliases,
            "reported_host": host,
            "host_strain_metadata": {
                "host": host,
                "strain": payload.get("strain") or payload.get("host_strain"),
            },
            "reported_taxonomy_id": str(taxonomy_id) if taxonomy_id is not None else None,
            "reported_accession": str(reported_accession) if reported_accession else None,
            "canonical_reference_accession": (
                accessions[0] if len(accessions) == 1 else None
            ),
            "status": status,
            "identity_source": list(dict.fromkeys(sources)),
            "candidate_identity_confidence": confidence,
            "canonical_names": canonical_names,
            "canonical_reference_accessions": accessions,
            "taxonomy_ids": taxonomy_ids,
            "authoritative_sources": list(dict.fromkeys(sources)),
            "identity_scope": "canonical_reference_entity" if status.startswith("resolved") else "unresolved",
            "ambiguity_retained": ambiguous,
            "engineered_derivative": derivative,
            "exact_delfi_input_identity_proven": False,
            "exact_delfi_input_hash": None,
            "scope_limitation": (
                "Canonical identity is for external evidence retrieval only and does not prove "
                "the exact DELFI input genome."
            ),
        }
