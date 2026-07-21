"""Curated reference identities used only for exact named reference phages.

These mappings allow a score that explicitly names a canonical reference phage
to reach its authoritative NCBI record. They do not establish that an
otherwise unspecified user isolate has the reference sequence. Callers must
retain that scope limitation in their audit output.
"""

import re


REFERENCE_IDENTITY_CATALOG_VERSION = "2026-07-19.ncbi-reference-phage-v1"

CANONICAL_REFERENCE_IDENTITIES = {
    "phi29": {
        "canonical_name": "Bacillus phage phi29",
        "accession": "NC_011048.1",
        "aliases": (
            "phi29",
            "phage phi29",
            "bacteriophage phi29",
            "bacillus phage phi29",
            "bacillus bacteriophage phi29",
        ),
        "source": "NCBI RefSeq/nuccore",
        "source_url": "https://www.ncbi.nlm.nih.gov/nuccore/NC_011048.1",
    },
    "t3": {
        "canonical_name": "Enterobacteria phage T3",
        "accession": "NC_003298.1",
        "aliases": (
            "t3",
            "phage t3",
            "bacteriophage t3",
            "enterobacteria phage t3",
            "escherichia coli phage t3",
        ),
        "source": "NCBI RefSeq/nuccore",
        "source_url": "https://www.ncbi.nlm.nih.gov/nuccore/NC_003298.1",
    },
    "t7": {
        "canonical_name": "Enterobacteria phage T7",
        "accession": "NC_001604.1",
        "aliases": (
            "t7",
            "phage t7",
            "bacteriophage t7",
            "enterobacteria phage t7",
            "escherichia coli phage t7",
        ),
        "source": "NCBI RefSeq/nuccore",
        "source_url": "https://www.ncbi.nlm.nih.gov/nuccore/NC_001604.1",
    },
}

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


def normalize_identity_name(value):
    """Normalize a name for exact catalog-alias matching only."""
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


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
