import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
import re
import shutil
import time
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote, urlparse

import requests

import claim_spec
import evidence_registry
import query_utils
import reference_identity

try:
    import trafilatura
except Exception:
    trafilatura = None

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path.home() / "phage-evidence-ai"
REPORTS_DIR = BASE_DIR / "reports"
AUTO_DIR = BASE_DIR / "papers_auto" / "current"
ARCHIVE_DIR = BASE_DIR / "papers_auto" / "archive"
BATCH_RUNS_DIR = BASE_DIR / "papers_auto" / "batch_runs"
LITERATURE_CACHE_DIR = BASE_DIR / ".cache" / "literature_search"
PAPERS_CACHE_DIR = BASE_DIR / "papers_cache"
LITERATURE_QUERY_PLAN_VERSION = "2026-07-17.canonical-query-plan-v2"
FETCH_SCRIPT_VERSION = "2026-07-17.canonical-query-fetch-v2"
LITERATURE_CACHE_SCHEMA_VERSION = "2026-07-17.literature-cache-v2"
LITERATURE_CACHE_ENABLED = True
LITERATURE_REFRESH_CACHE = False
LITERATURE_CACHE_STATS = {
    "query_cache_hits": 0,
    "query_cache_misses": 0,
    "query_cache_writes": 0,
    "query_cache_invalidated": 0,
}
EVIDENCE_REGISTRY_STATS = {
    "registry_hits": 0,
    "registry_misses": 0,
    "registry_writes": 0,
}

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
UNPAYWALL_API = "https://api.unpaywall.org/v2"
OPENALEX_WORKS_API = "https://api.openalex.org/works"
PMC_BIOC_API = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json"

NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
NCBI_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NCBI_ELINK = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"

USER_AGENT = "phage-evidence-ai/1.0-html"
NCBI_MIN_REQUEST_INTERVAL_SECONDS = 0.34
NCBI_MAX_RATE_LIMIT_RETRIES = 3
_ncbi_last_request_at = 0.0
_HTTP_SESSION = None
_HTTP_SESSION_INITIALIZATION_COUNT = 0
_FULLTEXT_ROUTE_CACHE_LOCK = threading.Lock()
_NCBI_REQUEST_LOCK = threading.Lock()
FULLTEXT_ROUTE_CACHE_SCHEMA_VERSION = "2026-07-21.fulltext-route-cache-v1"
MAX_FULLTEXT_ROUTES_PER_RECORD = 3
FULLTEXT_RECORD_WORKERS = 4


def get_http_session():
    """Reuse one connection pool for metadata and full-text retrieval."""
    global _HTTP_SESSION, _HTTP_SESSION_INITIALIZATION_COUNT
    if _HTTP_SESSION is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        _HTTP_SESSION = session
        _HTTP_SESSION_INITIALIZATION_COUNT += 1
    return _HTTP_SESSION


def fulltext_route_cache_path():
    return PAPERS_CACHE_DIR / "fulltext_route_cache.json"


def load_fulltext_route_cache():
    path = fulltext_route_cache_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    if payload.get("schema_version") != FULLTEXT_ROUTE_CACHE_SCHEMA_VERSION:
        payload = {"schema_version": FULLTEXT_ROUTE_CACHE_SCHEMA_VERSION, "routes": {}}
    payload.setdefault("routes", {})
    return payload


def fulltext_route_cache_key(record: dict, route_type: str, url: str):
    paper_id = evidence_registry.canonical_paper_id(record)
    normalized_url = str(url or "").strip()
    return hashlib.sha256(f"{paper_id}|{route_type}|{normalized_url}".encode("utf-8")).hexdigest()


def cached_fulltext_route(record: dict, route_type: str, url: str):
    with _FULLTEXT_ROUTE_CACHE_LOCK:
        return dict(load_fulltext_route_cache().get("routes", {}).get(
            fulltext_route_cache_key(record, route_type, url),
            {},
        ))


def store_fulltext_route(record: dict, route_type: str, url: str, fate: dict):
    with _FULLTEXT_ROUTE_CACHE_LOCK:
        payload = load_fulltext_route_cache()
        payload["routes"][fulltext_route_cache_key(record, route_type, url)] = {
            "paper_id": evidence_registry.canonical_paper_id(record),
            "route_type": route_type,
            "url": url,
            "terminal_technical_fate": fate.get("terminal_technical_fate"),
            "ok": bool(fate.get("ok")),
            "message": fate.get("message"),
            "local_path": fate.get("local_path"),
            "updated_at_epoch": time.time(),
        }
        path = fulltext_route_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================
# Helpers
# ============================================================

def safe_filename(text: str, max_len: int = 120) -> str:
    text = text or "untitled"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:max_len].strip("_")


def reset_current_dir(auto_dir: Path = None):
    target_dir = Path(auto_dir or AUTO_DIR)
    if target_dir.exists():
        shutil.rmtree(target_dir)

    (target_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    (target_dir / "abstracts").mkdir(parents=True, exist_ok=True)
    (target_dir / "fulltexts").mkdir(parents=True, exist_ok=True)


def ensure_dirs(auto_dir: Path = None):
    target_dir = Path(auto_dir or AUTO_DIR)
    (target_dir / "pdfs").mkdir(parents=True, exist_ok=True)
    (target_dir / "abstracts").mkdir(parents=True, exist_ok=True)
    (target_dir / "fulltexts").mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    LITERATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    evidence_registry.ensure_registry_dirs(PAPERS_CACHE_DIR)


def load_score(score_file: Path):
    with open(score_file, "r", encoding="utf-8") as f:
        return json.load(f)


def record_text_for_relevance(record: dict):
    return " ".join([
        str(record.get("title") or ""),
        str(record.get("abstract") or ""),
        str(record.get("journal") or ""),
    ]).lower()


def title_text(record: dict):
    return str(record.get("title") or "").lower()


def has_any(text: str, keywords):
    return any(keyword in text for keyword in keywords)


LIFESTYLE_DIRECTNESS_TERMS = (
    "strictly lytic", "obligately lytic", "virulent phage",
    "lytic cycle", "lytic-cycle", "lytic lifecycle", "lytic life cycle",
    "no known lysogenic cycle", "temperate", "lysogenic", "lysogeny",
    "prophage", "integrase", "repressor", "carrier state", "pseudolysogeny",
)
TRANSDUCTION_DIRECTNESS_TERMS = (
    "generalized transduction", "specialized transduction",
    "horizontal gene transfer", "host dna packaging", "packaging error",
    "transducing particle", "gene mobilization", "transduction",
)
AMR_VIRULENCE_DIRECTNESS_TERMS = (
    "amr", "antibiotic resistance", "antimicrobial resistance",
    "resistance determinant", "virulence factor", "virulence gene", "toxin",
    "pathogenicity determinant", "undesirable gene",
)


# ============================================================
# Query building
# ============================================================

def get_phage_aliases(sample: str):
    s = sample.strip()
    lower = s.lower()

    aliases = [
        s,
        f"{s} phage",
        f"{s} bacteriophage",
        f"phage {s}",
        f"bacteriophage {s}",
    ]

    known = {
        "p22": [
            "P22",
            "P22 phage",
            "P22 bacteriophage",
            "Salmonella P22",
            "Salmonella phage P22",
            "Salmonella bacteriophage P22",
            "Enterobacteria phage P22",
        ],
        "t7": [
            "T7",
            "T7 phage",
            "T7 bacteriophage",
            "bacteriophage T7",
            "Escherichia coli phage T7",
            "Enterobacteria phage T7",
        ],
        "t3": [
            "T3",
            "T3 phage",
            "T3 bacteriophage",
            "bacteriophage T3",
            "Escherichia coli phage T3",
            "Enterobacteria phage T3",
        ],
        "lambda": [
            "lambda phage",
            "phage lambda",
            "bacteriophage lambda",
            "Escherichia phage lambda",
            "Enterobacteria phage lambda",
        ],
        "lambda_phage": [
            "lambda phage",
            "phage lambda",
            "bacteriophage lambda",
            "Escherichia phage lambda",
            "Enterobacteria phage lambda",
        ],
    }

    aliases.extend(known.get(lower, []))

    seen = set()
    unique = []

    for alias in aliases:
        cleaned = alias.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            unique.append(cleaned)
            seen.add(key)

    return unique


def bootstrap_candidate_identity(sample: str, auto_dir: Path, score_payload=None):
    """Resolve exact taxonomy/accession context before repeated literature searches."""
    path = Path(auto_dir) / "identity_bootstrap.json"
    # Exact named reference phages have a curated authoritative route.  Use
    # it before broad NCBI search so a noisy result set cannot turn T3/T7 or
    # phi29 into an artificial ambiguity.  This scope is candidate-level
    # identity for literature/database retrieval only, never DELFI input
    # sequence proof.
    score_payload = score_payload if isinstance(score_payload, dict) else {}
    resolver = reference_identity.CandidateIdentityResolver()
    identity_seed = resolver.resolve({
        "candidate_label": sample,
        "aliases": score_payload.get("aliases") or score_payload.get("candidate_aliases") or [],
        "host": score_payload.get("host") or score_payload.get("reported_host"),
        "taxonomy_id": score_payload.get("taxonomy_id") or score_payload.get("taxid"),
        "accession": score_payload.get("accession") or score_payload.get("reported_accession"),
    })
    if identity_seed.get("status") == "resolved_canonical_reference_entity":
        accession = (identity_seed.get("canonical_reference_accessions") or [None])[0]
        canonical_name = (identity_seed.get("canonical_names") or [sample])[0]
        reference = {
            **identity_seed,
            "accession": accession,
            "canonical_name": canonical_name,
            "aliases": identity_seed.get("candidate_aliases") or [sample],
            "source": (identity_seed.get("authoritative_sources") or ["NCBI RefSeq/nuccore"])[0],
            "source_url": f"https://www.ncbi.nlm.nih.gov/nuccore/{accession}" if accession else None,
        }
        payload = {
            "schema_version": "2026-07-19.identity-bootstrap-v2",
            "sample": sample,
            "status": "resolved_canonical_reference_entity",
            "cache_reused": False,
            "authoritative_sources": [reference["source"]],
            "calls": [],
            "identity_call_count": 0,
            "taxonomy_ids": [],
            "taxonomy_names": [reference["canonical_name"]],
            "accessions": [reference["accession"]],
            "host_candidates": [],
            "candidate_aliases": list(reference.get("aliases") or []),
            "canonical_reference_identity": reference,
            "identity_scope": "canonical_reference_entity",
            "exact_delfi_input_identity_proven": False,
            "exact_delfi_input_hash": None,
            "candidate_identity_confidence": identity_seed.get("candidate_identity_confidence"),
            "candidate_identity_resolver": identity_seed,
            "ambiguity_retained": False,
            "failures": [],
            "query_terms": {
                "canonical_name": reference["canonical_name"],
                "canonical_accession": reference["accession"],
            },
        }
        Path(auto_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            cached["cache_reused"] = True
            return cached
        except (OSError, json.JSONDecodeError):
            pass

    calls = []
    failures = []
    taxonomy_ids = []
    nucleotide_ids = []
    taxonomy_names = []
    accessions = []
    host_candidates = []

    def ncbi_json(endpoint, params, operation):
        calls.append({"operation": operation, "database": params.get("db"), "executed": False})
        try:
            response = ncbi_get(
                endpoint,
                params={**params, "tool": "phage-evidence-ai", "email": "noreply@example.invalid"},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            calls[-1]["executed"] = True
            calls[-1]["status_code"] = response.status_code
            return payload
        except Exception as exc:
            calls[-1]["error"] = str(exc)
            failures.append({"operation": operation, "error": str(exc)})
            return {}

    taxonomy_query = f'"{sample}" AND (phage OR bacteriophage)'
    taxonomy_search = ncbi_json(
        NCBI_ESEARCH,
        {"db": "taxonomy", "term": taxonomy_query, "retmode": "json", "retmax": 8},
        "taxonomy_esearch",
    )
    taxonomy_ids = list(((taxonomy_search.get("esearchresult") or {}).get("idlist") or []))
    if taxonomy_ids:
        taxonomy_summary = ncbi_json(
            NCBI_ESUMMARY,
            {"db": "taxonomy", "id": ",".join(taxonomy_ids[:8]), "retmode": "json"},
            "taxonomy_esummary",
        )
        result = taxonomy_summary.get("result") or {}
        for tax_id in taxonomy_ids[:8]:
            row = result.get(str(tax_id)) or {}
            for field in ("scientificname", "commonname", "status"):
                if row.get(field):
                    taxonomy_names.append(str(row[field]))

    nucleotide_query = f'"{sample}" AND (complete genome[Title] OR genome[Title])'
    nucleotide_search = ncbi_json(
        NCBI_ESEARCH,
        {"db": "nuccore", "term": nucleotide_query, "retmode": "json", "retmax": 8},
        "genbank_esearch",
    )
    nucleotide_ids = list(((nucleotide_search.get("esearchresult") or {}).get("idlist") or []))
    if nucleotide_ids:
        nucleotide_summary = ncbi_json(
            NCBI_ESUMMARY,
            {"db": "nuccore", "id": ",".join(nucleotide_ids[:8]), "retmode": "json"},
            "genbank_esummary",
        )
        result = nucleotide_summary.get("result") or {}
        for record_id in nucleotide_ids[:8]:
            row = result.get(str(record_id)) or {}
            accession = row.get("accessionversion") or row.get("caption")
            if accession:
                accessions.append(str(accession))
            organism = str(row.get("organism") or "").strip()
            if organism:
                host_candidates.append(organism)

    taxonomy_names = sorted(set(taxonomy_names))
    accessions = sorted(set(accessions))
    host_candidates = sorted(set(host_candidates))
    external_identity_records = []
    for index, accession in enumerate(accessions):
        external_identity_records.append({
            "accession": accession,
            "canonical_name": taxonomy_names[index] if index < len(taxonomy_names) else None,
            "taxonomy_id": taxonomy_ids[index] if index < len(taxonomy_ids) else None,
            "source": "NCBI Taxonomy/nuccore",
            "aliases": get_phage_aliases(sample),
        })
    resolved_identity = resolver.resolve({
        "candidate_label": sample,
        "aliases": score_payload.get("aliases") or score_payload.get("candidate_aliases") or [],
        "host": score_payload.get("host") or score_payload.get("reported_host"),
        "taxonomy_id": score_payload.get("taxonomy_id") or score_payload.get("taxid"),
        "accession": score_payload.get("accession") or score_payload.get("reported_accession"),
    }, external_records=external_identity_records)
    if failures and not taxonomy_ids and not nucleotide_ids:
        status = "external_lookup_failed"
    elif len(taxonomy_ids) == 1 and len(accessions) == 1:
        status = "resolved"
    elif taxonomy_ids or accessions:
        status = "ambiguous"
    else:
        status = "unresolved"
    payload = {
        "schema_version": "2026-07-12.identity-bootstrap-v1",
        "sample": sample,
        "status": status,
        "cache_reused": False,
        "authoritative_sources": ["NCBI Taxonomy", "NCBI GenBank/nuccore"],
        "calls": calls,
        "identity_call_count": sum(1 for call in calls if call.get("executed")),
        "taxonomy_ids": taxonomy_ids,
        "taxonomy_names": taxonomy_names,
        "accessions": accessions,
        "host_candidates": host_candidates,
        "candidate_aliases": sorted(set(get_phage_aliases(sample) + taxonomy_names)),
        "ambiguity_retained": status == "ambiguous",
        "candidate_identity_confidence": resolved_identity.get("candidate_identity_confidence"),
        "canonical_reference_accessions": resolved_identity.get("canonical_reference_accessions") or [],
        "exact_delfi_input_identity_proven": False,
        "exact_delfi_input_hash": None,
        "candidate_identity_resolver": resolved_identity,
        "failures": failures,
        "query_terms": {"taxonomy": taxonomy_query, "genbank": nucleotide_query},
    }
    Path(auto_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def fielded_europe_pmc_query(term: str):
    return f'TITLE:"{term}" OR ABSTRACT:"{term}"'


def fielded_pubmed_query(term: str):
    return f'"{term}"[Title/Abstract]'


def load_query_plan(query_plan: Path, max_queries_per_claim: int = 5, priorities=None, identity_bootstrap=None):
    priorities = set(priorities or [])
    with open(query_plan, "r", encoding="utf-8") as f:
        data = json.load(f)

    query_pairs = []
    seen = set()
    identity_bootstrap = identity_bootstrap or {}
    identity_terms = []
    if identity_bootstrap.get("status") in {"resolved", "resolved_canonical_reference_entity"}:
        identity_terms = list(identity_bootstrap.get("taxonomy_names") or [])[:2]
        identity_terms.extend(list(identity_bootstrap.get("accessions") or [])[:2])
        # Literature indexes commonly use the historical natural-phage name
        # (for example, "bacteriophage T7") rather than the current taxonomy
        # label.  These aliases resolve the same named canonical reference;
        # they do not establish DELFI input-genome identity.
        identity_terms.extend(list(identity_bootstrap.get("candidate_aliases") or []))
        identity_terms = [
            term for term in dict.fromkeys(str(term).strip() for term in identity_terms)
            # Bare short labels such as T3/T7 are too ambiguous as a search
            # filter.  Their phage-qualified aliases remain available.
            if term and not (len(term) <= 3 and term.replace("-", "").isalnum())
        ]

    def leaf_claim_id_for_query(request, query_text):
        explicit = request.get("leaf_claim_id")
        if explicit:
            return explicit
        claim_id = str(request.get("claim_id") or "")
        return claim_id or None

    for request in data.get("requests", []):
        if priorities and request.get("priority") not in priorities:
            continue
        queries = request.get("suggested_queries", [])[:max_queries_per_claim]
        for idx, query in enumerate(queries, start=1):
            if isinstance(query, dict):
                epmc_query = str(query.get("europe_pmc_query") or query.get("query") or "").strip()
                pubmed_query = str(query.get("pubmed_query") or epmc_query).strip()
                label_suffix = query.get("label") or idx
            else:
                epmc_query = str(query).strip()
                pubmed_query = epmc_query
                label_suffix = idx
            if not epmc_query:
                continue
            # Keep the exact proposal text distinct from the backend query.
            # The executor may append a canonical candidate-identity filter,
            # but that transport transformation must not erase which live LLM
            # event produced the proposal.
            proposal_query_text = (
                query.get("proposal_query_text") or epmc_query
                if isinstance(query, dict) else epmc_query
            )
            identity_filter_mode = (
                query.get("identity_filter_mode")
                if isinstance(query, dict) else None
            )
            if identity_terms and identity_filter_mode != "already_scoped":
                identity_filter = " OR ".join(f'"{term}"' for term in identity_terms)
                epmc_query = f"({epmc_query}) AND ({identity_filter})"
                pubmed_query = f"({pubmed_query}) AND ({identity_filter})"
            candidate_id = request.get("candidate_id") or data.get("sample") or "unscoped_candidate"
            strategy_class = (
                query.get("strategy_class") if isinstance(query, dict) else None
            ) or request.get("strategy_class") or "deterministic_base_search"
            # Identical text can intentionally audit different material score
            # leaves. Preserve both owners; downstream backend caching may
            # reuse the HTTP response without silently dropping leaf lineage.
            leaf_owner = request.get("leaf_claim_id") or request.get("claim_id")
            key = (epmc_query.lower(), pubmed_query.lower(), candidate_id, leaf_owner, strategy_class)
            if key in seen:
                continue
            seen.add(key)
            slot_id = (
                query.get("slot_id")
                if isinstance(query, dict) and query.get("slot_id")
                else f"{request.get('claim_id')}::iteration-{int(data.get('iteration', data.get('query_iteration', 1)) or 1)}::position-{idx}"
            )
            proposal_source = (
                query.get("proposal_source") if isinstance(query, dict) else None
            ) or "deterministic_refinement"
            lineage = query_utils.proposal_lineage(
                {
                    **(query if isinstance(query, dict) else {}),
                    "proposal_source": proposal_source,
                    "proposal_query_text": proposal_query_text,
                    "compiled_identity_expanded_text": epmc_query,
                    "normalized_logical_query": (
                        query_utils.normalize_query_text(epmc_query)
                    ),
                    "europe_pmc_query": epmc_query,
                    "pubmed_query": pubmed_query,
                },
                slot_ids=[slot_id],
            )
            query_pairs.append(query_utils.with_logical_query_id({
                "label": f"targeted {request.get('claim_id')} #{label_suffix}",
                "slot_id": slot_id,
                "slot_position": idx,
                "europe_pmc_query": epmc_query,
                "pubmed_query": pubmed_query,
                "evidence_request_id": request.get("evidence_request_id"),
                "triggered_by_claim_id": request.get("claim_id"),
                "triggered_by_claim_type": request.get("claim_type"),
                "claim_type": request.get("claim_type"),
                "evidence_domain": request.get("evidence_domain"),
                "required_section_domain": request.get("required_section_domain"),
                "candidate_id": candidate_id,
                "primary_leaf_claim_id": (
                    query.get("primary_leaf_claim_id") if isinstance(query, dict) else None
                ) or request.get("primary_leaf_claim_id") or request.get("leaf_claim_id"),
                "required_domain": (
                    query.get("required_domain") if isinstance(query, dict) else None
                ) or request.get("required_domain") or request.get("evidence_domain"),
                "strategy_class": strategy_class,
                "proposal_query_text": proposal_query_text,
                "proposal_source": proposal_source,
                "proposal_id": lineage.get("proposal_id"),
                "proposal_event_id": lineage.get("proposal_event_id"),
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
                "deterministic_strategy": lineage.get(
                    "deterministic_strategy"
                ),
                "deterministic_strategy_version": lineage.get(
                    "deterministic_strategy_version"
                ),
                "proposal_lineage": lineage,
                "live_call_id": (
                    query.get("live_call_id")
                    if isinstance(query, dict)
                    and proposal_source == "live_llm" else None
                ),
                "accepted_query_or_action_id": (
                    query.get("accepted_query_or_action_id") if isinstance(query, dict) else None
                ),
                "failure_analysis": (
                    query.get("failure_analysis") if isinstance(query, dict) else None
                ),
                "strategy_change": (
                    query.get("strategy_change") if isinstance(query, dict) else None
                ) or (
                    query.get("refinement_reason") if isinstance(query, dict) else None
                ),
                "prior_strategy": (
                    query.get("prior_strategy") if isinstance(query, dict) else None
                ) or request.get("prior_strategy"),
                "action_type": (
                    query.get("action_type") if isinstance(query, dict) else None
                ),
                "action_sequence": (
                    list(query.get("action_sequence") or []) if isinstance(query, dict) else []
                ),
                "query_construction_metadata": (
                    dict(query.get("query_construction_metadata") or {})
                    if isinstance(query, dict) else {}
                ),
                "identity_filter_mode": identity_filter_mode,
                "extension_decision_id": (
                    query.get("extension_decision_id") if isinstance(query, dict) else None
                ),
                "expansion_seed_record_ids": (
                    list(query.get("expansion_seed_record_ids") or [])
                    if isinstance(query, dict) else []
                ),
                "normalized_query_hash": (
                    query.get("normalized_query_hash") if isinstance(query, dict) else None
                ),
                "target_leaf_claim_ids": (
                    query.get("target_leaf_claim_ids") if isinstance(query, dict) else None
                ) or [request.get("leaf_claim_id") or request.get("claim_id")],
                "evidence_need": "; ".join(request.get("needed_evidence_types", [])),
                "query_iteration": data.get("iteration", data.get("query_iteration", 1)),
                "query_plan_priority": request.get("priority"),
                "query_plan_reason": request.get("reason"),
                "refinement_reason": (
                    query.get("refinement_reason") if isinstance(query, dict) else None
                ) or request.get("refinement_reason"),
                # The execution trace is a contract: every refinement after
                # the initial plan needs its material difference and the
                # observed outcome which triggered it.  Requests made by the
                # score-leaf planner carry those fields even when an
                # individual query variant does not.
                "query_diff_reason": (
                    query.get("query_diff_reason") if isinstance(query, dict) else None
                ) or request.get("query_diff_reason") or (
                    "initial_exact_candidate_domain_strategy"
                    if int(data.get("iteration", data.get("query_iteration", 1)) or 1) == 1
                    else "score_leaf_refinement_strategy"
                ),
                "refinement_trigger": (
                    query.get("refinement_trigger") if isinstance(query, dict) else None
                ) or request.get("refinement_trigger") or (
                    "initial_query"
                    if int(data.get("iteration", data.get("query_iteration", 1)) or 1) == 1
                    else "unresolved_score_leaf"
                ),
                "terms_added": query.get("terms_added", []) if isinstance(query, dict) else [],
                "terms_removed": query.get("terms_removed", []) if isinstance(query, dict) else [],
                "expected_confidence_gain": request.get("expected_confidence_gain"),
                "leaf_claim_id": (
                    leaf_claim_id_for_query(request, epmc_query)
                    or (query.get("leaf_claim_id") if isinstance(query, dict) else None)
                    or request.get("claim_id")
                ),
                "identity_bootstrap_status": identity_bootstrap.get("status", "not_requested"),
                "identity_bootstrap_accessions": identity_bootstrap.get("accessions", []),
            }))

    return query_pairs


def build_queries(score_json: dict):
    """Build generic broad queries from CandidateIdentity + ClaimSpec."""
    sample = str(score_json.get("sample") or score_json.get("phage_id") or "unknown_phage")
    identity = reference_identity.CandidateIdentityResolver().resolve({
        "candidate_label": sample,
        "aliases": score_json.get("aliases") or score_json.get("candidate_aliases") or [],
        "host": score_json.get("host") or score_json.get("reported_host"),
        "taxonomy_id": score_json.get("taxonomy_id") or score_json.get("taxid"),
        "accession": score_json.get("accession") or score_json.get("reported_accession"),
    })
    aliases = [
        alias for alias in identity.get("candidate_aliases") or [sample]
        if alias and not (len(alias) <= 3 and alias.replace("-", "").isalnum())
    ]
    if not aliases:
        aliases = [f"bacteriophage {sample}"]
    identity_expression = " OR ".join(f'"{alias}"' for alias in aliases[:6])
    query_pairs = []
    seen = set()
    for spec in claim_spec.leaf_claim_specs(score_json):
        if spec.get("semantic_domain") == "unmapped_material":
            continue
        synonyms = [str(term).strip() for term in spec.get("synonyms") or [] if str(term).strip()]
        domain = str(spec.get("semantic_domain") or "score_component").replace("_", " ")
        strategy_terms = synonyms[:5] or [domain]
        # Absence claims search for the positive condition so potential
        # contradictions are fetched instead of assuming absence from silence.
        focus = " OR ".join(f'"{term}"' for term in strategy_terms)
        epmc_query = f"({identity_expression}) AND ({focus})"
        pubmed_query = epmc_query
        key = (epmc_query.lower(), spec.get("claim_id"))
        if key in seen:
            continue
        seen.add(key)
        query_pairs.append({
            "label": f"{spec['claim_id']} generic material-claim search",
            "candidate_id": sample,
            "claim_id": spec["claim_id"],
            "leaf_claim_id": spec["claim_id"],
            "semantic_domain": spec.get("semantic_domain"),
            "claim_direction": spec.get("claim_direction"),
            "strategy_class": "contradiction_focused_absence_search" if spec.get("claim_direction") == "absence" else "claim_spec_domain_search",
            "europe_pmc_query": epmc_query,
            "pubmed_query": pubmed_query,
        })
    return query_pairs


def build_query_pairs(score_json: dict, query_plan: Path = None, targeted_only: bool = False, max_queries_per_claim: int = 5):
    targeted_pairs = []
    if query_plan:
        targeted_pairs = load_query_plan(
            Path(query_plan),
            max_queries_per_claim=max_queries_per_claim,
            identity_bootstrap=score_json.get("_identity_bootstrap"),
        )

    if targeted_only:
        return targeted_pairs

    return build_queries(score_json) + targeted_pairs


# ============================================================
# Europe PMC
# ============================================================

def literature_cache_key(database: str, query: str, max_results: int) -> str:
    return query_utils.query_cache_hash(
        database,
        query,
        max_results,
        LITERATURE_QUERY_PLAN_VERSION,
        script_version=FETCH_SCRIPT_VERSION,
    )


def literature_cache_path(database: str, query: str, max_results: int) -> Path:
    database_dir = safe_filename(str(database).lower().replace(" ", "_"))
    path = LITERATURE_CACHE_DIR / database_dir
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{literature_cache_key(database, query, max_results)}.json"


def load_literature_cache(database: str, query: str, max_results: int):
    if not LITERATURE_CACHE_ENABLED or LITERATURE_REFRESH_CACHE:
        return None
    path = literature_cache_path(database, query, max_results)
    if not path.exists():
        LITERATURE_CACHE_STATS["query_cache_misses"] += 1
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        required = {
            "cache_schema_version": LITERATURE_CACHE_SCHEMA_VERSION,
            "database": database,
            "normalized_query": query_utils.normalize_query_text(query),
            "max_results": int(max_results),
            "query_plan_version": LITERATURE_QUERY_PLAN_VERSION,
            "fetch_script_version": FETCH_SCRIPT_VERSION,
        }
        if any(payload.get(key) != value for key, value in required.items()):
            # Old entries remain on disk for forensics, but are never exposed
            # as evidence. The caller regenerates the backend result.
            LITERATURE_CACHE_STATS["query_cache_invalidated"] += 1
            LITERATURE_CACHE_STATS["query_cache_misses"] += 1
            return None
        if not isinstance(payload.get("results"), list):
            LITERATURE_CACHE_STATS["query_cache_invalidated"] += 1
            LITERATURE_CACHE_STATS["query_cache_misses"] += 1
            return None
        LITERATURE_CACHE_STATS["query_cache_hits"] += 1
        return payload.get("results")
    except Exception:
        LITERATURE_CACHE_STATS["query_cache_misses"] += 1
        return None


def save_literature_cache(database: str, query: str, max_results: int, results):
    if not LITERATURE_CACHE_ENABLED:
        return
    path = literature_cache_path(database, query, max_results)
    payload = {
        "database": database,
        "query": query,
        "normalized_query": query_utils.normalize_query_text(query),
        "max_results": max_results,
        "query_plan_version": LITERATURE_QUERY_PLAN_VERSION,
        "fetch_script_version": FETCH_SCRIPT_VERSION,
        "cache_schema_version": LITERATURE_CACHE_SCHEMA_VERSION,
        "cached_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LITERATURE_CACHE_STATS["query_cache_writes"] += 1


def search_europe_pmc(query: str, page_size: int = 8):
    cached = load_literature_cache("Europe PMC", query, page_size)
    if cached is not None:
        return cached

    params = {
        "query": query,
        "format": "json",
        "pageSize": page_size,
        "resultType": "core",
        "sort": "relevance",
    }

    response = get_http_session().get(
        EUROPE_PMC_SEARCH,
        params=params,
        timeout=30,
        headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()

    data = response.json()
    results = data.get("resultList", {}).get("result", [])
    save_literature_cache("Europe PMC", query, page_size, results)
    return results


def extract_pdf_urls_from_europe_pmc(record: dict):
    urls = []

    full_text_list = record.get("fullTextUrlList", {}).get("fullTextUrl", [])

    if isinstance(full_text_list, dict):
        full_text_list = [full_text_list]

    for item in full_text_list:
        url = item.get("url")
        style = (item.get("documentStyle") or item.get("urlStyle") or "").lower()
        availability = (item.get("availability") or "").lower()

        if not url:
            continue

        if "pdf" in style or url.lower().endswith(".pdf"):
            urls.append(url)
        elif "open access" in availability and url.lower().endswith(".pdf"):
            urls.append(url)

    return urls


def normalize_europe_pmc_record(record: dict, query_label: str, query_text: str):
    return {
        "database": "Europe PMC",
        "query_label": query_label,
        "query": query_text,
        "source": "Europe PMC",
        "title": record.get("title"),
        "journal": record.get("journalTitle"),
        "year": record.get("pubYear"),
        "doi": record.get("doi"),
        "pmid": record.get("pmid"),
        "pmcid": record.get("pmcid"),
        "authors": record.get("authorString"),
        "abstract": record.get("abstractText"),
        "is_open_access": record.get("isOpenAccess"),
        "cited_by_count": record.get("citedByCount"),
        "europe_pmc_id": record.get("id"),
        "_raw_europe_pmc_record": record,
    }


# ============================================================
# PubMed fallback
# ============================================================

def ncbi_get(endpoint: str, *, params: dict, timeout: int):
    """Issue a conservatively throttled NCBI request with bounded 429 retry.

    A process-level delay is enough when the score-first controller uses its
    single-worker default.  A failed response is still raised to the caller so
    it is recorded as a source failure rather than converted to zero results.
    """
    global _ncbi_last_request_at
    for attempt in range(NCBI_MAX_RATE_LIMIT_RETRIES):
        with _NCBI_REQUEST_LOCK:
            wait_seconds = NCBI_MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _ncbi_last_request_at)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            response = get_http_session().get(
                endpoint,
                params=params,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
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

def search_pubmed(query: str, retmax: int = 8):
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": retmax,
        "sort": "relevance",
    }

    response = ncbi_get(NCBI_ESEARCH, params=params, timeout=30)

    data = response.json()
    return data.get("esearchresult", {}).get("idlist", [])


def fetch_pubmed_records(pmids):
    if not pmids:
        return []

    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
    }

    response = ncbi_get(NCBI_EFETCH, params=params, timeout=40)

    root = ET.fromstring(response.content)
    records = []

    for article in root.findall(".//PubmedArticle"):
        medline = article.find("MedlineCitation")
        article_node = medline.find("Article") if medline is not None else None

        if article_node is None:
            continue

        pmid_node = medline.find("PMID")
        pmid = pmid_node.text if pmid_node is not None else None

        title_node = article_node.find("ArticleTitle")
        title = "".join(title_node.itertext()) if title_node is not None else None

        abstract_texts = []
        for abstract_node in article_node.findall(".//AbstractText"):
            label = abstract_node.attrib.get("Label")
            text = "".join(abstract_node.itertext())
            if label:
                abstract_texts.append(f"{label}: {text}")
            else:
                abstract_texts.append(text)

        abstract = "\n".join(abstract_texts) if abstract_texts else None

        journal_title = None
        journal_node = article_node.find("Journal")
        if journal_node is not None:
            jt = journal_node.find("Title")
            journal_title = jt.text if jt is not None else None

        year = None
        pub_date = article_node.find(".//PubDate")
        if pub_date is not None:
            y = pub_date.find("Year")
            year = y.text if y is not None else None

        doi = None
        pmcid = None

        # Only the article's own identifier list is authoritative.  A broad
        # descendant search also walks PubMedData/ReferenceList and can let a
        # cited paper's PMCID overwrite the requested article's PMCID.
        for id_node in article.findall("./PubmedData/ArticleIdList/ArticleId"):
            id_type = id_node.attrib.get("IdType")
            if id_type == "doi":
                doi = id_node.text
            elif id_type == "pmc":
                pmcid = id_node.text

        authors = []
        for author in article_node.findall(".//Author"):
            last = author.findtext("LastName")
            initials = author.findtext("Initials")
            if last:
                authors.append(f"{last} {initials or ''}".strip())

        records.append({
            "database": "PubMed",
            "source": "PubMed",
            "title": title,
            "journal": journal_title,
            "year": year,
            "doi": doi,
            "pmid": pmid,
            "pmcid": pmcid,
            "authors": ", ".join(authors),
            "abstract": abstract,
            "is_open_access": None,
            "cited_by_count": None,
            "europe_pmc_id": None,
        })

    return records


def pubmed_search_and_fetch(query: str, retmax: int = 8):
    cached = load_literature_cache("PubMed", query, retmax)
    if cached is not None:
        return cached

    pmids = search_pubmed(query, retmax=retmax)
    records = fetch_pubmed_records(pmids)
    save_literature_cache("PubMed", query, retmax, records)
    return records


def expand_pubmed_citations_and_related(seed_pmids, retmax: int = 8):
    """Execute bounded PubMed citation/related expansion with seed lineage."""
    seeds = list(dict.fromkeys(str(item) for item in seed_pmids or [] if str(item).isdigit()))
    if not seeds:
        return [], {"status": "terminal_not_applicable", "reason": "no_pubmed_seed_ids"}
    params = {
        "dbfrom": "pubmed",
        "db": "pubmed",
        "id": ",".join(seeds[:4]),
        "retmode": "xml",
        "linkname": "pubmed_pubmed_refs,pubmed_pubmed_citedin,pubmed_pubmed",
    }
    response = ncbi_get(NCBI_ELINK, params=params, timeout=40)
    root = ET.fromstring(response.content)
    linked = []
    relation_by_pmid = {}
    for link_set in root.findall(".//LinkSetDb"):
        relation = link_set.findtext("LinkName") or "pubmed_related"
        for node in link_set.findall("./Link/Id"):
            pmid = str(node.text or "").strip()
            if pmid and pmid not in seeds and pmid not in relation_by_pmid:
                relation_by_pmid[pmid] = relation
                linked.append(pmid)
            if len(linked) >= max(1, int(retmax or 8)):
                break
        if len(linked) >= max(1, int(retmax or 8)):
            break
    records = fetch_pubmed_records(linked)
    for record in records:
        record.update({
            "expansion_seed_pmids": seeds,
            "expansion_relation": relation_by_pmid.get(str(record.get("pmid"))),
            "expansion_target_claim_preserved": True,
            "context_seed_is_not_resolving_evidence": True,
        })
    return records, {
        "status": "successful_with_results" if records else "successful_zero_result",
        "seed_pmids": seeds,
        "linked_pmids": linked,
        "relation_types": sorted(set(relation_by_pmid.values())),
    }



# ============================================================
# Legal open-access full text helpers
# ============================================================

def normalize_pmcid(pmcid: str):
    if not pmcid:
        return None
    pmcid = str(pmcid).strip()
    if not pmcid:
        return None
    if not pmcid.upper().startswith("PMC"):
        pmcid = "PMC" + pmcid
    return pmcid


def pmcid_numeric(pmcid: str):
    pmcid = normalize_pmcid(pmcid)
    if not pmcid:
        return None
    return re.sub(r"^PMC", "", pmcid, flags=re.IGNORECASE)


def save_fulltext(record: dict, index: int, text: str, source_label: str):
    if not text or len(text.strip()) < 500:
        return None

    title = record.get("title") or "untitled"
    filename = f"{index:03d}_{safe_filename(title)}_{safe_filename(source_label, 40)}.txt"
    path = AUTO_DIR / "fulltexts" / filename

    header = f"""Evidence scope: {record.get('evidence_scope')}
Full text source: {source_label}
Database: {record.get('database')}
Title: {record.get('title')}
Journal: {record.get('journal')}
Year: {record.get('year')}
DOI: {record.get('doi')}
PMID: {record.get('pmid')}
PMCID: {record.get('pmcid')}

"""
    path.write_text(header + text, encoding="utf-8", errors="ignore")
    return path


def extract_text_from_xml_bytes(xml_bytes: bytes):
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return None

    # Remove very noisy reference-list text where possible.
    for ref_list in list(root.findall(".//ref-list")):
        parent = None
        for candidate in root.iter():
            if ref_list in list(candidate):
                parent = candidate
                break
        if parent is not None:
            try:
                parent.remove(ref_list)
            except Exception:
                pass

    parts = []
    preferred_tags = {"article-title", "abstract", "sec", "title", "p"}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in preferred_tags:
            text = " ".join(" ".join(elem.itertext()).split())
            if len(text) > 40:
                parts.append(text)

    text = "\n\n".join(parts)
    if len(text) < 1000:
        text = "\n\n".join(" ".join(x.split()) for x in root.itertext() if len(" ".join(x.split())) > 40)

    return text if len(text) >= 1000 else None


def extract_xml_article_title(xml_bytes: bytes):
    """Return the JATS article's own title, excluding cited-reference titles."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return None
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "article-title":
            continue
        title = " ".join(" ".join(elem.itertext()).split())
        if title:
            return title
    return None


def extract_text_from_bioc_json(data):
    passages = []

    def walk(obj):
        if isinstance(obj, dict):
            if isinstance(obj.get("text"), str) and len(obj["text"].strip()) > 40:
                passages.append(obj["text"].strip())
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    text = "\n\n".join(passages)
    return text if len(text) >= 1000 else None


def extract_bioc_article_title(data):
    documents = data if isinstance(data, list) else [data]
    for document in documents:
        for passage in (document or {}).get("passages") or []:
            infons = passage.get("infons") or {}
            passage_type = str(infons.get("type") or infons.get("section_type") or "").lower()
            if passage_type in {"title", "article-title", "front"}:
                title = " ".join(str(passage.get("text") or "").split())
                if title:
                    return title
    return None


def structured_fulltext_matches_record(text: str, record: dict, declared_article_title: str = None):
    """Reject a PMC/BioC body when it is not the requested article.

    PMC identifiers occasionally arrive through an upstream bibliographic
    mapping that is stale or wrong.  The old structured-text branch accepted
    any sufficiently long XML body and wrote the *requested* citation into
    its header.  That lets an unrelated article look like exact-phage
    full-text evidence.  Require meaningful title overlap before treating a
    structured response as evidence for the requested record.
    """
    if not text:
        return False, "empty structured text"
    title = str(record.get("title") or "").strip()
    if not title:
        return False, "record has no title for structured-text identity check"
    if declared_article_title:
        declared_overlap = title_overlap_score(title, declared_article_title)
        if declared_overlap < 0.75:
            return False, (
                "structured-text declared article-title mismatch "
                f"(overlap={declared_overlap:.2f}; declared={declared_article_title!r})"
            )
    overlap = title_overlap_score(title, declared_article_title or text[:4000])
    if overlap < 0.50:
        return False, f"structured-text title mismatch (overlap={overlap:.2f})"
    return True, f"structured-text title overlap={overlap:.2f}"


def fetch_pmc_fulltext(record: dict):
    """
    Try legal/open PMC full text as structured text.
    This is often better for the auditor than a PDF.
    """
    pmcid = normalize_pmcid(record.get("pmcid"))
    if not pmcid:
        return None, "no PMCID"

    attempts = []

    # 1) NCBI EFetch PMC XML.
    numeric = pmcid_numeric(pmcid)
    if numeric:
        try:
            response = ncbi_get(
                NCBI_EFETCH,
                params={"db": "pmc", "id": numeric, "retmode": "xml"},
                timeout=45,
            )
            attempts.append({"source": "NCBI EFetch PMC XML", "status": response.status_code})
            if response.status_code == 200 and response.content:
                text = extract_text_from_xml_bytes(response.content)
                if text:
                    matches, reason = structured_fulltext_matches_record(
                        text, record, declared_article_title=extract_xml_article_title(response.content),
                    )
                    if matches:
                        return ("NCBI_EFetch_PMC_XML", text), "downloaded"
                    attempts.append({"source": "NCBI EFetch PMC XML", "error": reason})
        except Exception as e:
            attempts.append({"source": "NCBI EFetch PMC XML", "error": str(e)})

    # 2) NCBI BioC JSON for PMC OA articles.
    try:
        url = f"{PMC_BIOC_API}/{pmcid}/unicode"
        response = ncbi_get(url, params={}, timeout=45)
        attempts.append({"source": "PMC BioC JSON", "status": response.status_code})
        if response.status_code == 200 and response.text.strip():
            data = response.json()
            text = extract_text_from_bioc_json(data)
            if text:
                declared_title = extract_bioc_article_title(data)
                matches, reason = structured_fulltext_matches_record(
                    text, record, declared_article_title=declared_title,
                )
                if matches:
                    return ("PMC_BioC_JSON", text), "downloaded"
                attempts.append({"source": "PMC BioC JSON", "error": reason})
    except Exception as e:
        attempts.append({"source": "PMC BioC JSON", "error": str(e)})

    record["fulltext_attempts"] = attempts
    return None, "PMC full text unavailable or not OA/retrievable"


def query_openalex_locations(record: dict):
    """
    Use OpenAlex as an OA-location finder by DOI first, then title search.
    Returns a list of candidate PDF/landing URLs and records what was found.
    """
    urls = []
    metadata = {"queried": False, "source": "OpenAlex", "results": []}

    mailto = os.environ.get("OPENALEX_EMAIL") or os.environ.get("UNPAYWALL_EMAIL")
    headers = {"User-Agent": USER_AGENT}

    def collect_from_work(work):
        found = []
        open_access = work.get("open_access") or {}
        if open_access.get("oa_url"):
            found.append(open_access.get("oa_url"))

        for loc_key in ["best_oa_location", "primary_location"]:
            loc = work.get(loc_key) or {}
            if loc.get("pdf_url"):
                found.append(loc.get("pdf_url"))
            if loc.get("landing_page_url"):
                found.append(loc.get("landing_page_url"))

        for loc in work.get("locations") or []:
            if loc.get("pdf_url"):
                found.append(loc.get("pdf_url"))
            if loc.get("landing_page_url"):
                found.append(loc.get("landing_page_url"))

        return found

    try:
        doi = record.get("doi")
        if doi:
            metadata["queried"] = True
            url = f"{OPENALEX_WORKS_API}/doi:{quote(doi, safe='')}"
            params = {"mailto": mailto} if mailto else {}
            response = get_http_session().get(url, params=params, headers=headers, timeout=30)
            metadata["results"].append({"mode": "doi", "status": response.status_code})
            if response.status_code == 200:
                work = response.json()
                urls.extend(collect_from_work(work))

        if not urls and record.get("title"):
            metadata["queried"] = True
            params = {"search": record.get("title"), "per-page": 3}
            if mailto:
                params["mailto"] = mailto
            response = get_http_session().get(OPENALEX_WORKS_API, params=params, headers=headers, timeout=30)
            metadata["results"].append({"mode": "title", "status": response.status_code})
            if response.status_code == 200:
                data = response.json()
                for work in data.get("results", [])[:3]:
                    urls.extend(collect_from_work(work))

    except Exception as e:
        metadata["results"].append({"error": str(e)})

    seen = set()
    unique = []
    for url in urls:
        if url and url not in seen:
            unique.append(url)
            seen.add(url)

    record["openalex_lookup"] = metadata
    return unique



def query_unpaywall_locations(record: dict):
    """
    Returns legal OA candidate URLs from Unpaywall by DOI.
    Includes direct PDF URLs and OA landing pages. Requires UNPAYWALL_EMAIL.
    """
    email = os.environ.get("UNPAYWALL_EMAIL")
    doi = record.get("doi")
    urls = []
    metadata = {"queried": False, "source": "Unpaywall", "results": []}

    if not email or not doi:
        record["unpaywall_lookup"] = metadata
        return []

    try:
        metadata["queried"] = True
        url = f"{UNPAYWALL_API}/{quote(doi)}"
        response = get_http_session().get(
            url,
            params={"email": email},
            timeout=30,
            headers={"User-Agent": USER_AGENT},
        )
        metadata["results"].append({"status": response.status_code})

        if response.status_code != 200:
            record["unpaywall_lookup"] = metadata
            return []

        data = response.json()
        locations = []
        if data.get("best_oa_location"):
            locations.append(data.get("best_oa_location"))
        locations.extend(data.get("oa_locations") or [])

        for loc in locations:
            if not isinstance(loc, dict):
                continue
            for key in ["url_for_pdf", "url_for_landing_page", "url"]:
                value = loc.get(key)
                if value:
                    urls.append(value)

    except Exception as e:
        metadata["results"].append({"error": str(e)})

    seen = set()
    unique = []
    for url in urls:
        if url and url not in seen:
            unique.append(url)
            seen.add(url)

    metadata["url_count"] = len(unique)
    record["unpaywall_lookup"] = metadata
    return unique


# ============================================================
# HTML full-text helpers
# ============================================================

TRUSTED_HTML_DOMAINS = [
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "frontiersin.org",
    "mdpi.com",
    "plos.org",
    "biomedcentral.com",
    "springeropen.com",
    "microbiologyresearch.org",
    "asm.org",
    "elifesciences.org",
    "peerj.com",
    "nature.com",
    "sciencedirect.com",  # often abstract/landing only; validator must reject paywalls
    "wiley.com",          # often abstract/landing only; validator must reject paywalls
]

BAD_HTML_MARKERS = [
    "enable cookies",
    "access denied",
    "sign in",
    "log in",
    "purchase access",
    "subscribe to access",
    "institutional login",
    "captcha",
    "robot check",
    "403 forbidden",
    "not authorized",
    "javascript is disabled",
    "we use cookies",
]

ARTICLE_MARKERS = [
    "abstract",
    "introduction",
    "materials and methods",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "references",
]


def url_domain(url: str):
    try:
        return urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return ""


def is_probably_trusted_article_html_url(url: str):
    domain = url_domain(url)
    if not domain:
        return False
    return any(domain.endswith(d) for d in TRUSTED_HTML_DOMAINS)


def title_overlap_score(record_title: str, text: str):
    if not record_title or not text:
        return 0

    title_words = {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", record_title)
        if len(w) >= 4
    }
    if not title_words:
        return 0

    lower = text.lower()
    matched = sum(1 for w in title_words if w in lower)
    return matched / max(1, len(title_words))


def clean_extracted_html_text(text: str):
    if not text:
        return ""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_html_text_with_fallback(html: str, url: str):
    """
    Extract article-like text from HTML.
    Uses trafilatura if installed, otherwise BeautifulSoup, otherwise a crude regex fallback.
    """
    if not html:
        return None

    # 1) Best extractor for main article text.
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                favor_recall=True,
            )
            extracted = clean_extracted_html_text(extracted or "")
            if extracted:
                return extracted
        except Exception:
            pass

    # 2) BeautifulSoup fallback.
    if BeautifulSoup is not None:
        try:
            soup = BeautifulSoup(html, "lxml")

            for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form"]):
                tag.decompose()

            candidates = []
            selectors = [
                "article",
                "main",
                "div.article",
                "div.article-body",
                "div#article-body",
                "section.article-section",
                "div.fulltext-view",
                "div.jats-article-body",
                "div.body",
            ]
            for selector in selectors:
                for node in soup.select(selector):
                    txt = node.get_text("\n", strip=True)
                    if len(txt.split()) > 250:
                        candidates.append(txt)

            if not candidates:
                candidates.append(soup.get_text("\n", strip=True))

            text = max(candidates, key=lambda x: len(x.split()))
            return clean_extracted_html_text(text)
        except Exception:
            pass

    # 3) Crude fallback.
    try:
        text = re.sub(r"<script.*?</script>", " ", html, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text)
        return clean_extracted_html_text(text)
    except Exception:
        return None


def looks_like_article_fulltext(text: str, record: dict):
    if not text:
        return False, "empty"

    words = text.split()
    if len(words) < 700:
        return False, f"too short ({len(words)} words)"

    lower = text.lower()

    if any(marker in lower for marker in BAD_HTML_MARKERS):
        return False, "looks like login/paywall/cookie/access page"

    marker_count = sum(1 for marker in ARTICLE_MARKERS if marker in lower)
    overlap = title_overlap_score(record.get("title") or "", text)

    # Accept either title overlap + article markers, or enough scientific section markers.
    if marker_count >= 2 and overlap >= 0.20:
        return True, f"article markers={marker_count}, title overlap={overlap:.2f}"

    if marker_count >= 3 and len(words) >= 1200:
        return True, f"article markers={marker_count}, long body={len(words)} words"

    return False, f"not enough article evidence: markers={marker_count}, title overlap={overlap:.2f}, words={len(words)}"


def fetch_html_fulltext(url: str, record: dict):
    """
    Controlled fallback: try to parse a public article HTML page.
    This is not a general scraper. It only accepts pages that look like real article full text.
    """
    if not url:
        return None, "empty URL"

    if not is_probably_trusted_article_html_url(url):
        return None, f"skipped untrusted/non-whitelisted HTML domain: {url_domain(url)}"

    try:
        response = get_http_session().get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=45,
            allow_redirects=True,
        )
    except Exception as e:
        return None, f"HTML fetch failed: {e}"

    if response.status_code != 200:
        return None, f"HTML HTTP {response.status_code}"

    content_type = response.headers.get("content-type", "").lower()
    content = response.content

    if content.startswith(b"%PDF"):
        return None, "URL returned PDF bytes, not HTML"

    if "html" not in content_type and "text/plain" not in content_type and not response.text.lstrip().startswith("<"):
        return None, f"not HTML-like content-type={content_type}"

    html = response.text
    extracted = extract_html_text_with_fallback(html, response.url or url)
    extracted = clean_extracted_html_text(extracted or "")

    ok, reason = looks_like_article_fulltext(extracted, record)
    if not ok:
        return None, reason

    source_label = f"HTML_{safe_filename(url_domain(response.url or url), 50)}"
    return (source_label, extracted), reason

# ============================================================
# PDF helpers
# ============================================================

def pmc_pdf_url(pmcid: str):
    pmcid = normalize_pmcid(pmcid)
    if not pmcid:
        return None
    return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"


def fulltext_url_type(url: str):
    """Classify a discovered location before making a content request."""
    value = str(url or "").strip()
    parsed = urlparse(value)
    path = parsed.path.lower()
    if path.endswith(".pdf") or "/pdf/" in path or "format=pdf" in parsed.query.lower():
        return "pdf"
    if is_probably_trusted_article_html_url(value):
        return "html"
    return "landing_page"


def typed_fulltext_url_candidates(urls):
    typed = []
    seen = set()
    priority = {"pdf": 0, "html": 1, "landing_page": 2}
    for position, url in enumerate(urls or []):
        value = str(url or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        typed.append({"url": value, "route_type": fulltext_url_type(value), "position": position})
    return sorted(typed, key=lambda item: (priority[item["route_type"]], item["position"]))


def query_unpaywall_for_pdf(doi: str):
    email = os.environ.get("UNPAYWALL_EMAIL")

    if not email or not doi:
        return None

    url = f"{UNPAYWALL_API}/{quote(doi)}"
    params = {"email": email}

    try:
        response = get_http_session().get(
            url,
            params=params,
            timeout=30,
            headers={"User-Agent": USER_AGENT}
        )

        if response.status_code != 200:
            return None

        data = response.json()
        best = data.get("best_oa_location") or {}

        pdf_url = best.get("url_for_pdf")
        if pdf_url:
            return pdf_url

        landing = best.get("url")
        if landing and landing.lower().endswith(".pdf"):
            return landing

    except Exception:
        return None

    return None


def download_pdf(url: str, out_path: Path):
    headers = {"User-Agent": USER_AGENT}

    try:
        response = get_http_session().get(
            url,
            headers=headers,
            timeout=60,
            allow_redirects=True
        )

        if response.status_code != 200:
            return False, f"HTTP {response.status_code}"

        content = response.content
        content_type = response.headers.get("content-type", "").lower()

        if not content.startswith(b"%PDF") and "pdf" not in content_type:
            return False, f"URL returned HTML/page, not direct PDF; content-type={content_type}"

        out_path.write_bytes(content)
        return True, "downloaded"

    except Exception as e:
        return False, str(e)


# ============================================================
# Relevance filtering + source triage
# ============================================================

def is_sample_specific(record: dict, sample: str):
    text = record_text_for_relevance(record)
    lower = sample.lower()

    if lower == "p22":
        return (
            "p22" in text
            and any(k in text for k in [
                "bacteriophage",
                "phage",
                "salmonella",
                "transduction",
                "lysogen",
                "lysogeny",
                "integrase",
                "prophage",
                "capsid",
                "tailspike",
                "receptor",
            ])
        )

    if lower == "t3":
        return (
            "t3" in text
            and any(k in text for k in [
                "bacteriophage",
                "phage",
                "escherichia",
                "e. coli",
                "lysis",
                "genome",
                "capsid",
            ])
        )

    if lower == "t7":
        return (
            "t7" in text
            and any(k in text for k in [
                "bacteriophage",
                "phage",
                "escherichia",
                "e. coli",
                "lysis",
                "genome",
                "capsid",
            ])
        )

    if lower in {"lambda", "lambda_phage"}:
        return (
            "lambda" in text
            and any(k in text for k in [
                "bacteriophage",
                "phage",
                "lysogeny",
                "integrase",
                "prophage",
                "repressor",
            ])
        )

    aliases = [a.lower() for a in get_phage_aliases(sample)]
    return any(alias in text for alias in aliases)


def is_general_safety_record(record: dict):
    text = record_text_for_relevance(record)

    keywords = [
        "phage therapy",
        "bacteriophage therapy",
        "safety",
        "temperate",
        "lysogenic",
        "integrase",
        "transduction",
        "virulence",
        "antibiotic resistance",
        "antimicrobial resistance",
        "quality and safety",
    ]

    return any(k in text for k in keywords)


def accept_record(record: dict, sample: str):
    if is_sample_specific(record, sample):
        return True, "sample_specific"

    if is_general_safety_record(record):
        return True, "shared_general"

    return False, "irrelevant"


def infer_claim_roles(record: dict, sample: str, score_json: dict):
    """
    Assigns roles based on title/abstract only.
    Do not use the query string as evidence.
    """
    text = record_text_for_relevance(record)
    title = title_text(record)
    lower = sample.lower()
    raw = score_json.get("raw_fields", {})

    roles = []
    reasons = []

    risk_terms = list(dict.fromkeys(
        LIFESTYLE_DIRECTNESS_TERMS
        + TRANSDUCTION_DIRECTNESS_TERMS
        + AMR_VIRULENCE_DIRECTNESS_TERMS
    ))
    host_terms = [
        "host range", "host-range", "receptor", "tailspike", "adsorption",
        "specificity", "efficiency of plating", "eop", "susceptibility",
        "strain", "strains"
    ]
    genome_terms = [
        "complete genome", "genome", "genomic", "sequence", "sequencing",
        "annotation", "comparative genomics"
    ]
    therapy_terms = [
        "phage therapy", "therapeutic", "clinical", "preclinical",
        "mouse", "murine", "galleria", "zebrafish", "patient", "in vivo",
        "survival", "bacterial burden"
    ]
    killing_terms = [
        "killing assay", "time-kill", "time kill", "cfu", "log reduction",
        "biofilm", "growth inhibition", "lysis curve"
    ]
    safety_method_terms = [
        "endotoxin", "purity", "sterility", "production", "manufacturing",
        "toxicity", "adverse", "pharmacokinetic", "pharmacodynamics"
    ]
    amr_virulence_terms = list(AMR_VIRULENCE_DIRECTNESS_TERMS)
    engineering_terms = [
        "engineered", "engineering", "genetically modified", "deletion mutant",
        "deleted", "knockout", "remove lysogeny", "lytic derivative"
    ]
    review_terms = ["review", "guideline", "requirements", "criteria", "recommendations"]

    if has_any(text, risk_terms):
        roles.append("temperate_or_transduction_risk_context")
        reasons.append("abstract/title discusses temperate, lysogeny, integrase, prophage, or transduction context")

    if has_any(text, host_terms):
        roles.append("host_range_or_receptor_context")
        reasons.append("abstract/title discusses host range, receptor specificity, EOP, or strain specificity")

    if has_any(text, genome_terms):
        roles.append("genome_or_annotation_context")
        reasons.append("abstract/title discusses genome, sequence, or annotation context")

    if has_any(text, therapy_terms):
        roles.append("therapeutic_or_preclinical_context")
        reasons.append("abstract/title discusses therapeutic, preclinical, clinical, or in vivo context")

    if has_any(text, killing_terms):
        roles.append("phenotypic_killing_context")
        reasons.append("abstract/title discusses killing, CFU reduction, biofilm, or lysis assay context")

    if has_any(text, safety_method_terms):
        roles.append("production_or_safety_methods_context")
        reasons.append("abstract/title discusses production, purity, sterility, toxicity, or PK/PD context")

    if has_any(text, amr_virulence_terms):
        roles.append("amr_or_virulence_context")
        reasons.append("abstract/title discusses AMR or virulence context")

    if has_any(text, engineering_terms):
        roles.append("genetic_engineering_context")
        reasons.append("abstract/title discusses engineering, deletion, knockout, or modified phage context")

    if record.get("evidence_scope") == "shared_general" and has_any(title, review_terms):
        roles.append("shared_general_safety_review")
        reasons.append("record appears to be a general safety review/guideline")

    if lower == "p22" and has_any(text, ["salmonella", "tailspike", "generalized transduction", "lysogeny", "prophage"]):
        roles.append("p22_specific_biology_or_risk_context")
        reasons.append("P22-specific Salmonella/tailspike/transduction/lysogeny context detected")

    if raw.get("integrase") or raw.get("lysogeny"):
        if has_any(text, risk_terms):
            roles.append("score_risk_penalty_consistency_check")
            reasons.append("paper may support checking the score.json temperate-risk penalty")

    if not roles:
        roles.append("general_relevance")
        reasons.append("accepted source but no detailed role inferred from title/abstract")

    # Deduplicate while preserving order.
    seen = set()
    roles_unique = []
    for role in roles:
        if role not in seen:
            roles_unique.append(role)
            seen.add(role)

    seen = set()
    reasons_unique = []
    for reason in reasons:
        if reason not in seen:
            reasons_unique.append(reason)
            seen.add(reason)

    return roles_unique, reasons_unique


def classify_abstract_sufficiency(record: dict, sample: str, score_json: dict):
    """
    Decides whether a missing PDF should actually be requested.

    Principle:
    - Abstract/title can be sufficient for relevance screening and simple context.
    - PDF is required for detailed scientific validation: exact strains, EOP,
      killing assays, in vivo/clinical, AMR/virulence methods, engineering details,
      production/purity, or contradiction resolution.
    """
    text = record_text_for_relevance(record)
    title = title_text(record)
    scope = record.get("evidence_scope")
    roles, role_reasons = infer_claim_roles(record, sample, score_json)

    pdf_required = False
    pdf_reason = "Abstract/title sufficient for screening-level context."
    abstract_sufficiency = "sufficient_for_screening"

    detailed_validation_roles = {
        "host_range_or_receptor_context",
        "therapeutic_or_preclinical_context",
        "phenotypic_killing_context",
        "production_or_safety_methods_context",
        "amr_or_virulence_context",
        "genetic_engineering_context",
    }

    detailed_validation_terms = [
        "efficiency of plating", " eop", "plaque assay", "clinical isolate",
        "killing assay", "time-kill", "time kill", "cfu", "log reduction",
        "biofilm", "mouse", "murine", "in vivo", "clinical trial", "patient",
        "endotoxin", "purity", "sterility", "production", "toxicity",
        "engineered", "deletion mutant", "knockout", "genetically modified",
        "antibiotic resistance gene", "virulence gene"
    ]

    # Abstracts are usually enough for these simple roles.
    simple_context_roles = {
        "temperate_or_transduction_risk_context",
        "genome_or_annotation_context",
        "shared_general_safety_review",
        "p22_specific_biology_or_risk_context",
        "score_risk_penalty_consistency_check",
    }

    if any(role in detailed_validation_roles for role in roles) or has_any(text, detailed_validation_terms):
        pdf_required = True
        abstract_sufficiency = "insufficient_needs_pdf"
        pdf_reason = (
            "PDF needed for detailed validation: exact host range/strain data, methods/results, "
            "phenotypic assays, in vivo/clinical evidence, engineering details, AMR/virulence methods, "
            "or production/purity data."
        )

    if scope == "shared_general" and has_any(title, ["review", "guideline", "criteria", "requirements"]):
        # General reviews are useful from abstracts for background unless we need exact criteria wording.
        if not pdf_required:
            abstract_sufficiency = "sufficient_for_general_context"
            pdf_reason = "General safety/review abstract is enough for screening-level context."

    if any(role in simple_context_roles for role in roles) and not pdf_required:
        abstract_sufficiency = "sufficient_for_screening"
        pdf_reason = "Abstract/title is enough for simple relevance, risk-context, or score-consistency screening."

    # If the abstract itself is missing, the PDF/landing page becomes more important.
    if not record.get("abstract"):
        pdf_required = True
        abstract_sufficiency = "insufficient_no_abstract"
        pdf_reason = "No abstract available; full text or landing-page review is needed to assess relevance."

    # Full text already downloaded means no manual PDF request is needed.
    if record.get("full_text_downloaded"):
        pdf_required = False
        abstract_sufficiency = "full_text_downloaded"
        pdf_reason = "Full text was already downloaded automatically."

    record["claim_roles"] = roles
    record["claim_role_reasons"] = role_reasons[:12]
    record["abstract_sufficiency"] = abstract_sufficiency
    record["pdf_required"] = pdf_required
    record["pdf_reason"] = pdf_reason

    return record


def new_pre_pdf_counters():
    return {
        "raw_records_found": 0,
        "fresh_records_after_dedup": 0,
        "records_after_metadata_identity_filter": 0,
        "records_after_identity_filter": 0,
        "records_after_domain_filter": 0,
        "records_after_directness_prefilter": 0,
        "records_selected_for_pdf": 0,
        "pdfs_downloaded": 0,
        "fulltexts_downloaded": 0,
        "pdfs_skipped_no_directness": 0,
        "pdfs_skipped_context_only": 0,
        "pdfs_skipped_wrong_domain": 0,
        "pdfs_skipped_identity_not_exact": 0,
        "pdfs_skipped_tool_component": 0,
        "pdfs_skipped_family_background": 0,
        "fresh_records_rejected_metadata": 0,
        "fresh_records_context_only": 0,
        "fresh_records_wrong_domain": 0,
        "fresh_records_wrong_identity": 0,
        "fresh_records_tool_component": 0,
        "fresh_records_family_background": 0,
        "fresh_records_duplicate": 0,
        "fresh_records_low_expected_gain": 0,
        "fresh_records_metadata_conflict": 0,
        "fresh_records_direct_candidates": 0,
        "fresh_records_selected_for_pdf": 0,
        "fresh_records_finalists": 0,
        "reused_records_revalidated": 0,
        "finalist_records": 0,
}


def terminal_fresh_record_fate_counts(counters):
    return {
        "direct_candidate": int(counters.get("fresh_records_direct_candidates") or 0)
        - int(counters.get("fresh_records_finalists") or 0),
        "context_only": int(counters.get("fresh_records_context_only") or 0),
        "wrong_domain": int(counters.get("fresh_records_wrong_domain") or 0),
        "wrong_identity": int(counters.get("fresh_records_wrong_identity") or 0),
        "tool_component": int(counters.get("fresh_records_tool_component") or 0),
        "family_background": int(counters.get("fresh_records_family_background") or 0),
        "duplicate": int(counters.get("fresh_records_duplicate") or 0),
        "low_expected_gain": int(counters.get("fresh_records_low_expected_gain") or 0),
        "metadata_conflict": int(counters.get("fresh_records_metadata_conflict") or 0),
        "finalist": int(counters.get("fresh_records_finalists") or 0),
    }


def text_contains_alias(text: str, aliases):
    return any(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, flags=re.I)
        for alias in aliases
        if alias
    )


def title_is_engineered_derivative(title: str, sample: str):
    title_text_value = " ".join(str(title or "").lower().split())
    sample_text = " ".join(str(sample or "").lower().split())
    explicit_terms = (
        "recombinant phage", "engineered phage", "genetically modified phage",
        "derivative phage", "chimeric phage", "hybrid phage", "continuous evolution",
        f"{sample_text}-derived", f"{sample_text} derived",
    )
    if sample_text and any(term in title_text_value for term in explicit_terms):
        return True
    return bool(
        sample_text
        and (
            re.search(rf"\b{re.escape(sample_text)}\s+mutants?\b", title_text_value)
            or re.search(rf"\bmutant\s+(?:bacteriophage\s+|phage\s+)?{re.escape(sample_text)}\b", title_text_value)
        )
    )


def title_is_distinct_named_variant(title: str, aliases):
    """Reject names such as T7-Ah when the candidate is canonical T7."""
    title_text_value = " ".join(str(title or "").lower().split())
    for alias in sorted(
        {str(value or "").strip().lower() for value in aliases},
        key=len,
        reverse=True,
    ):
        if not alias:
            continue
        if re.search(
            rf"(?<![a-z0-9]){re.escape(alias)}(?:[-‐-—][a-z0-9]+|[a-z]+\d*)\b",
            title_text_value,
        ):
            return True
    return False


def title_explicitly_names_other_phage(title: str, aliases):
    """Return true when the title's grammatical subject is another phage."""
    title_text_value = " ".join(str(title or "").lower().split())
    if text_contains_alias(title_text_value, aliases):
        return False
    # Capture the immediate name after ``phage``.  Allowing optional tokens
    # here made the regex consume ``T1`` and return the following generic word
    # ``infection``, incorrectly retaining a T1 paper for candidate T3.
    match = re.search(
        r"\b(?:bacteriophage|phage)\s+([a-z0-9φ][a-z0-9φ._-]*)\b",
        title_text_value,
    )
    if not match:
        return False
    named_subject = match.group(1)
    generic_subjects = {
        "biology", "characterization", "display", "genome", "host-range",
        "host", "infection", "lifecycle", "principles", "therapy", "vector",
    }
    return named_subject not in generic_subjects


def text_designates_candidate_as_distinct_variant(text: str, aliases):
    """Detect explicit isolate/derivative designations of a canonical name."""
    normalized = " ".join(str(text or "").lower().split())
    for alias in sorted({str(value or "").strip().lower() for value in aliases}, key=len, reverse=True):
        if not alias:
            continue
        if re.search(
            rf"(?<![a-z0-9]){re.escape(alias)}\b.{{0,45}}\b(?:designated|named|called)\s+(?:as\s+)?[a-z0-9][a-z0-9._-]+",
            normalized,
        ):
            return True
    return False


def pre_pdf_screen_record(record: dict, sample: str):
    title = str(record.get("title") or "")
    abstract = str(record.get("abstract") or "")
    text = f"{title} {abstract}".lower()
    aliases = get_phage_aliases(sample)
    title_has_identity = text_contains_alias(title, aliases)
    text_has_identity = text_contains_alias(text, aliases)
    family_terms = (
        "-like phage",
        "phage-like",
        "relative of",
        "coevolution",
        "diversification",
        "host-dependent modification",
    )
    source_is_family_background = any(term in text for term in family_terms)
    source_is_tool_component = reference_identity.source_is_tool_or_component_text(text)
    source_is_engineered_derivative = title_is_engineered_derivative(title, sample)
    source_is_distinct_variant = (
        title_is_distinct_named_variant(title, aliases)
        or text_designates_candidate_as_distinct_variant(text, aliases)
    )
    source_names_other_phage = title_explicitly_names_other_phage(title, aliases)
    source_is_component_or_family = source_is_family_background or source_is_tool_component
    exact_title_identity_pass = bool(
        record.get("evidence_scope") == "sample_specific"
        and text_has_identity
        and title_has_identity
        and not source_is_component_or_family
        and not source_is_engineered_derivative
        and not source_is_distinct_variant
        and not source_names_other_phage
    )
    ambiguous_exact_candidate = bool(
        record.get("evidence_scope") == "sample_specific"
        and text_has_identity
        and not title_has_identity
        and not source_is_component_or_family
        and not source_is_engineered_derivative
        and not source_is_distinct_variant
        and not source_names_other_phage
    )
    # Ambiguous records that still name the candidate are retained for the
    # deterministic/LLM judgment stage. They are not promoted to exact
    # identity and cannot resolve a claim until judgment confirms identity.
    identity_pass = exact_title_identity_pass or ambiguous_exact_candidate

    roles = set(record.get("claim_roles") or [])
    claim_type = str(record.get("triggered_by_claim_type") or "").lower()
    host_roles = {"host_range_or_receptor_context"}
    therapy_roles = {
        "therapeutic_or_preclinical_context",
        "phenotypic_killing_context",
        "production_or_safety_methods_context",
    }
    risk_roles = {
        "temperate_or_transduction_risk_context",
        "score_risk_penalty_consistency_check",
        "amr_or_virulence_context",
    }
    if claim_type == "host_evidence":
        domain_pass = bool(roles & host_roles)
    elif claim_type in {"therapeutic_interpretation", "therapeutic_readiness"}:
        domain_pass = bool(roles & therapy_roles)
    elif claim_type in {"ranking_claim", "pairwise_separator"}:
        domain_pass = bool(roles & (host_roles | therapy_roles))
    elif claim_type in {
        "lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
        "amr_virulence", "amr_virulence_absence", "transduction_safety",
        "transduction_safety_absence", "manual_review", "material_score_component",
    }:
        domain_pass = bool(roles & risk_roles)
    else:
        domain_pass = bool(roles & (host_roles | therapy_roles | risk_roles))

    direct_terms_by_claim = {
        "host": (
            "host range", "host-range", "efficiency of plating", " eop", "plaque assay",
            "receptor", "adsorption", "susceptible strain", "restrictive strain", "permissive host",
        ),
        "therapy": (
            "time-kill", "time kill", "cfu", "log reduction", "biofilm", "bacterial burden",
            "survival", "in vivo", "murine", "mouse", "clinical isolate", "killing assay",
            "endotoxin", "purity", "sterility", "toxicity",
        ),
        "risk": (
            LIFESTYLE_DIRECTNESS_TERMS
            + TRANSDUCTION_DIRECTNESS_TERMS
            + AMR_VIRULENCE_DIRECTNESS_TERMS
        ),
    }
    if claim_type == "host_evidence":
        direct_terms = direct_terms_by_claim["host"]
    elif claim_type in {"therapeutic_interpretation", "therapeutic_readiness"}:
        direct_terms = direct_terms_by_claim["therapy"]
    elif claim_type in {
        "lifestyle_safety", "temperate_lifestyle_risk", "temperate_lifestyle_risk_absence",
        "amr_virulence", "amr_virulence_absence", "transduction_safety",
        "transduction_safety_absence", "manual_review", "material_score_component",
    }:
        direct_terms = direct_terms_by_claim["risk"]
    else:
        direct_terms = direct_terms_by_claim["host"] + direct_terms_by_claim["therapy"] + direct_terms_by_claim["risk"]
    review_only = (
        any(term in title.lower() for term in ("review", "guideline", "requirements", "perspective"))
        or any(term in abstract.lower() for term in (
            "in this review", "this review summarizes", "we review ",
            "systematic review", "scoping review", "this perspective",
        ))
    )
    directness_pass = bool(domain_pass and not review_only and any(term in text for term in direct_terms))

    configured_gain = record.get("expected_confidence_gain")
    if configured_gain is None:
        configured_gain = 0.05 if directness_pass else 0.0
    try:
        expected_gain = float(configured_gain or 0.0)
    except (TypeError, ValueError):
        expected_gain = 0.0
    expected_gain_pass = expected_gain > 0.0

    if source_is_tool_component:
        skip_reason = "tool_component"
    elif source_is_family_background:
        skip_reason = "family_background"
    elif source_is_distinct_variant:
        skip_reason = "wrong_identity"
    elif source_names_other_phage:
        skip_reason = "wrong_identity"
    elif not identity_pass:
        skip_reason = "wrong_identity"
    elif not domain_pass:
        skip_reason = "wrong_domain"
    elif not directness_pass:
        skip_reason = "no_directness"
    elif not expected_gain_pass:
        skip_reason = "no_expected_confidence_gain"
    else:
        skip_reason = None
    return {
        "metadata_identity_pass": identity_pass,
        "candidate_identity_tier": (
            "tool/component" if source_is_tool_component else
            "engineered_or_recombinant_derivative" if source_is_engineered_derivative else
            "related_phage" if source_is_family_background or source_is_distinct_variant or source_names_other_phage else
            "exact_canonical_name" if exact_title_identity_pass else
            "ambiguous_exact_candidate" if ambiguous_exact_candidate else
            "ambiguous"
        ),
        "exact_identity_pass": exact_title_identity_pass,
        "ambiguous_identity_judgment_candidate": ambiguous_exact_candidate,
        "llm_judgment_candidate": ambiguous_exact_candidate,
        "domain_pass": domain_pass,
        "directness_pass": directness_pass,
        "source_is_component_or_family": source_is_component_or_family,
        "source_is_tool_component": source_is_tool_component,
        "source_is_family_background": source_is_family_background,
        "source_is_engineered_derivative": source_is_engineered_derivative,
        "source_is_distinct_named_variant": source_is_distinct_variant,
        "source_names_other_phage": source_names_other_phage,
        "expected_confidence_gain": expected_gain,
        "expected_confidence_gain_pass": expected_gain_pass,
        "selected_for_expensive_fulltext": skip_reason is None and bool(record.get("pdf_required")),
        "skip_reason": skip_reason,
    }


def relevance_score(record: dict, sample: str):
    """
    Scores records so only the best 3-5 truly PDF-required records are requested.
    Higher = more useful to download.
    """
    text = record_text_for_relevance(record)
    title = title_text(record)
    scope = record.get("evidence_scope")
    lower = sample.lower()

    score = 0
    reasons = []

    if scope == "sample_specific":
        score += 50
        reasons.append("sample-specific")
    elif scope == "shared_general":
        score += 15
        reasons.append("shared/general safety")

    if lower in text:
        score += 20
        reasons.append(f"mentions {sample}")

    strong_keywords = [
        "complete genome", "genome", "annotation", "integrase", "lysogeny",
        "lysogenic", "temperate", "prophage", "repressor", "transduction",
        "generalized transduction", "host range", "receptor", "tailspike",
        "infection", "lysis",
    ]

    for kw in strong_keywords:
        if kw in title:
            score += 8
            reasons.append(f"title:{kw}")
        elif kw in text:
            score += 4
            reasons.append(kw)

    therapy_keywords = [
        "phage therapy", "therapeutic", "safety", "virulence",
        "antibiotic resistance", "antimicrobial resistance", "quality", "clinical",
        "preclinical", "mouse", "murine", "in vivo", "eop", "efficiency of plating",
        "killing assay", "time-kill", "cfu", "endotoxin", "purity", "engineered"
    ]

    for kw in therapy_keywords:
        if kw in title:
            score += 7
            reasons.append(f"title:{kw}")
        elif kw in text:
            score += 4
            reasons.append(kw)

    if scope == "shared_general":
        if "review" in title or "requirements" in title or "criteria" in title:
            score += 10
            reasons.append("good general review/guideline")

    if record.get("doi"):
        score += 3
        reasons.append("has DOI")
    if record.get("pmid"):
        score += 2
        reasons.append("has PMID")
    if record.get("pmcid"):
        score += 5
        reasons.append("has PMCID")

    try:
        year = int(record.get("year") or 0)
        if year >= 2015 and scope == "shared_general":
            score += 6
            reasons.append("recent general safety paper")
        elif year >= 2000 and scope == "sample_specific":
            score += 3
            reasons.append("modern sample-specific paper")
    except Exception:
        pass

    if lower == "p22":
        p22_boosts = [
            "salmonella", "generalized transduction", "tailspike", "receptor",
            "lysogeny", "integrase", "prophage",
        ]
        for kw in p22_boosts:
            if kw in title:
                score += 10
                reasons.append(f"P22-title:{kw}")
            elif kw in text:
                score += 5
                reasons.append(f"P22:{kw}")

    # If PDF is required, prioritize it higher in the manual-download queue.
    if record.get("pdf_required"):
        score += 25
        reasons.append("PDF required for detailed validation")
    elif record.get("abstract_sufficiency", "").startswith("sufficient"):
        score -= 10
        reasons.append("abstract sufficient; PDF not prioritized")

    record["relevance_score"] = score
    record["relevance_reasons"] = reasons[:14]

    return score


def select_top_pdf_required(records, sample: str, limit: int):
    for r in records:
        relevance_score(r, sample)

    required = [r for r in records if r.get("pdf_required")]
    required = sorted(required, key=lambda r: r.get("relevance_score", 0), reverse=True)

    sample_specific = [r for r in required if r.get("evidence_scope") == "sample_specific"]
    shared_general = [r for r in required if r.get("evidence_scope") == "shared_general"]

    selected = []

    # Prioritize sample-specific detailed-validation papers.
    selected.extend(sample_specific[:limit])

    # If there is still room, add general safety papers that truly need PDFs.
    for r in shared_general:
        if len(selected) >= limit:
            break
        selected.append(r)

    # Fill any remaining slots.
    for r in required:
        if len(selected) >= limit:
            break
        if r not in selected:
            selected.append(r)

    return selected[:limit]


METADATA_FIELDS = ("title", "year", "journal", "pmid", "doi", "pmcid")


def _normalized_metadata_value(field, value):
    if value is None:
        return ""
    text = " ".join(str(value).strip().split())
    if field in {"title", "journal", "doi", "pmid", "pmcid"}:
        text = text.lower()
    if field == "doi":
        text = re.sub(r"^https?://doi.org/", "", text)
    if field == "pmcid" and text and not text.startswith("pmc"):
        text = f"pmc{text}"
    return text


def _metadata_identity_tokens(record):
    tokens = []
    for field in ("pmcid", "pmid", "doi"):
        value = _normalized_metadata_value(field, record.get(field))
        if value:
            tokens.append(f"{field}:{value}")
    return tokens


def validate_record_metadata(record, metadata_registry=None):
    """Validate one backend record without merging metadata by response position."""
    metadata_registry = metadata_registry if metadata_registry is not None else {}
    malformed = []
    title = _normalized_metadata_value("title", record.get("title"))
    if not title:
        malformed.append("title_missing")
    if not _metadata_identity_tokens(record):
        malformed.append("stable_identifier_missing")

    year = _normalized_metadata_value("year", record.get("year"))
    if year and not re.fullmatch(r"(?:18|19|20|21)\d{2}", year):
        malformed.append("year_invalid")
    doi = _normalized_metadata_value("doi", record.get("doi"))
    if doi and not re.fullmatch(r"10\.\d+/\S+", doi):
        malformed.append("doi_invalid")
    pmid = _normalized_metadata_value("pmid", record.get("pmid"))
    if pmid and not re.fullmatch(r"\d+", pmid):
        malformed.append("pmid_invalid")
    pmcid = _normalized_metadata_value("pmcid", record.get("pmcid"))
    if pmcid and not re.fullmatch(r"pmc\d+", pmcid):
        malformed.append("pmcid_invalid")
    journal = _normalized_metadata_value("journal", record.get("journal"))
    if journal and journal == title:
        malformed.append("journal_equals_title")

    snapshot = {
        field: _normalized_metadata_value(field, record.get(field))
        for field in METADATA_FIELDS
    }
    conflict_fields = set(malformed)
    conflicting_records = []
    for token in _metadata_identity_tokens(record):
        entry = metadata_registry.setdefault(token, {"snapshot": snapshot, "records": []})
        prior = entry.get("snapshot") or {}
        token_conflict_fields = set()
        for field in METADATA_FIELDS:
            current_value = snapshot.get(field)
            prior_value = prior.get(field)
            if current_value and prior_value and current_value != prior_value:
                token_conflict_fields.add(field)
        conflict_fields.update(token_conflict_fields)
        # A repeated PMID/PMCID/DOI is normally a duplicate occurrence, not
        # a conflict. Only propagate the fail-closed conflict state to prior
        # records when at least one populated metadata field actually differs.
        if token_conflict_fields:
            conflicting_records.extend(entry.get("records") or [])
        if not entry.get("records"):
            entry["snapshot"] = snapshot
        entry.setdefault("records", []).append(record)

    conflict_fields = sorted(conflict_fields)
    conflict = bool(conflict_fields)
    details = []
    if malformed:
        details.extend(malformed)
    if any(field in conflict_fields for field in METADATA_FIELDS):
        details.append("cross_backend_metadata_disagreement")
    record["metadata_validation"] = "conflict" if conflict else "passed"
    record["metadata_conflict"] = conflict
    record["metadata_conflict_fields"] = conflict_fields
    record["metadata_blocked"] = conflict
    record["metadata_manual_review"] = conflict
    record["metadata_validation_notes"] = sorted(set(details))
    record["metadata_identity_tokens"] = _metadata_identity_tokens(record)
    if conflicting_records:
        record["_metadata_conflicting_records"] = list(dict.fromkeys(map(id, conflicting_records)))
    return not conflict


# ============================================================
# Saving outputs
# ============================================================

def save_abstract(record: dict, index: int):
    title = record.get("title") or "untitled"
    filename = f"{index:03d}_{safe_filename(title)}.txt"
    path = AUTO_DIR / "abstracts" / filename

    text = f"""Evidence scope: {record.get("evidence_scope")}
Database: {record.get("database")}
Title: {record.get("title")}
Journal: {record.get("journal")}
Year: {record.get("year")}
DOI: {record.get("doi")}
PMID: {record.get("pmid")}
PMCID: {record.get("pmcid")}
Source: {record.get("source")}
Query label: {record.get("query_label")}
Query: {record.get("query")}
Triggered by claim id: {record.get("triggered_by_claim_id")}
Triggered by claim type: {record.get("triggered_by_claim_type")}
Evidence need: {record.get("evidence_need")}
Query iteration: {record.get("query_iteration")}
Claim roles: {", ".join(record.get("claim_roles", []))}
Abstract sufficiency: {record.get("abstract_sufficiency")}
PDF required: {record.get("pdf_required")}
PDF reason: {record.get("pdf_reason")}

Abstract:
{record.get("abstract") or "No abstract available."}
"""

    path.write_text(text, encoding="utf-8")
    return path


def csv_fieldnames():
    return [
        "priority_rank",
        "relevance_score",
        "relevance_reasons",
        "pdf_required",
        "pdf_reason",
        "abstract_sufficiency",
        "full_text_available",
        "full_text_kind",
        "local_fulltext_path",
        "claim_roles",
        "claim_role_reasons",
        "title",
        "year",
        "journal",
        "doi",
        "pmid",
        "pmcid",
        "database",
        "evidence_scope",
        "query_label",
        "query",
        "evidence_request_id",
        "triggered_by_claim_id",
        "triggered_by_claim_type",
        "evidence_need",
        "query_iteration",
        "metadata_validation",
        "metadata_conflict",
        "metadata_conflict_fields",
        "metadata_blocked",
        "metadata_manual_review",
    ]


def write_records_csv(path: Path, records):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames())
        writer.writeheader()

        for idx, r in enumerate(records, start=1):
            writer.writerow({
                "priority_rank": idx,
                "relevance_score": r.get("relevance_score"),
                "relevance_reasons": "; ".join(r.get("relevance_reasons", [])),
                "pdf_required": r.get("pdf_required"),
                "pdf_reason": r.get("pdf_reason"),
                "abstract_sufficiency": r.get("abstract_sufficiency"),
                "full_text_available": r.get("full_text_available"),
                "full_text_kind": r.get("full_text_kind"),
                "local_fulltext_path": r.get("local_fulltext_path"),
                "claim_roles": "; ".join(r.get("claim_roles", [])),
                "claim_role_reasons": "; ".join(r.get("claim_role_reasons", [])),
                "title": r.get("title"),
                "year": r.get("year"),
                "journal": r.get("journal"),
                "doi": r.get("doi"),
                "pmid": r.get("pmid"),
                "pmcid": r.get("pmcid"),
                "database": r.get("database"),
                "evidence_scope": r.get("evidence_scope"),
                "query_label": r.get("query_label"),
                "query": r.get("query"),
                "evidence_request_id": r.get("evidence_request_id"),
                "triggered_by_claim_id": r.get("triggered_by_claim_id"),
                "triggered_by_claim_type": r.get("triggered_by_claim_type"),
                "evidence_need": r.get("evidence_need"),
                "query_iteration": r.get("query_iteration"),
                "metadata_validation": r.get("metadata_validation"),
                "metadata_conflict": r.get("metadata_conflict"),
                "metadata_conflict_fields": "; ".join(r.get("metadata_conflict_fields") or []),
                "metadata_blocked": r.get("metadata_blocked"),
                "metadata_manual_review": r.get("metadata_manual_review"),
            })


# Backward-compatible wrapper name from older versions.
def write_missing_csv(path: Path, records, include_relevance=True):
    write_records_csv(path, records)


# ============================================================
# Download logic
# ============================================================

def _try_download_for_record(record: dict, raw_europe_pmc_record: dict | None, record_index: int):
    """
    Try to obtain legal/open full text automatically.

    Order:
    1. If abstract is sufficient, skip downloads.
    2. PMC XML / BioC structured text.
    3. Direct PDFs from Europe PMC / PMC / Unpaywall / OpenAlex.
    4. Controlled trusted HTML article parsing from OA landing pages.
    5. Only then leave it as manual PDF-required.

    Important:
    - The audit needs useful text, not PDF format specifically.
    - HTML pages are accepted only when they look like article full text.
    """
    record.setdefault("download_attempts", [])
    record.setdefault("fulltext_attempts", [])
    record.setdefault("html_fulltext_attempts", [])
    record["full_text_downloaded"] = False
    record["full_text_available"] = False
    record["full_text_kind"] = None
    route_metrics = {
        "route_cap": MAX_FULLTEXT_ROUTES_PER_RECORD,
        "routes_attempted": 0,
        "retrieval_requests": 0,
        "duplicate_requests_avoided": 0,
        "terminal_fates": [],
    }
    record["fulltext_route_metrics"] = route_metrics

    if not record.get("pdf_required"):
        record["download_attempts"].append({
            "ok": True,
            "message": "Skipped full-text/PDF/HTML download because abstract/title is sufficient for current screening role.",
            "manual_pdf_needed": False,
            "terminal_technical_fate": "not_required_abstract_sufficient",
        })
        return record

    # 1) Try PMC XML/BioC full text. This is often better than PDF for text mining.
    structured_cache_url = f"pmcid:{normalize_pmcid(record.get('pmcid')) or 'none'}"
    structured_cached = cached_fulltext_route(record, "structured_text", structured_cache_url)
    cached_path = Path(structured_cached.get("local_path") or "") if structured_cached.get("local_path") else None
    if structured_cached.get("ok") and cached_path and cached_path.exists():
        record.update({
            "full_text_downloaded": True,
            "full_text_available": True,
            "full_text_kind": "structured_text",
            "local_fulltext_path": str(cached_path),
            "pdf_required": False,
            "abstract_sufficiency": "full_text_downloaded",
            "pdf_reason": "Structured full text was reused from the persistent route cache.",
        })
        route_metrics["duplicate_requests_avoided"] += 1
        route_metrics["terminal_fates"].append("cache_hit_success")
        record["fulltext_attempts"].append({
            "source": "persistent full-text route cache",
            "ok": True,
            "message": "Structured full text reused.",
            "terminal_technical_fate": "cache_hit_success",
            "cache_hit": True,
        })
        return record
    if structured_cached and not structured_cached.get("ok"):
        route_metrics["duplicate_requests_avoided"] += 1
        route_metrics["terminal_fates"].append("cache_hit_terminal_failure")
        fulltext_result, fulltext_message = None, structured_cached.get("message") or "cached terminal failure"
    else:
        if record.get("pmcid"):
            route_metrics["routes_attempted"] += 1
            route_metrics["retrieval_requests"] += 1
        fulltext_result, fulltext_message = fetch_pmc_fulltext(record)
    if fulltext_result:
        source_label, text = fulltext_result
        # A successful structured-text retrieval is a real full-text attempt.
        # Record it explicitly so the audit ledger does not report a obtained
        # PMC article as an unattempted full-text candidate.
        record["fulltext_attempts"].append({
            "source": source_label,
            "ok": True,
            "message": "Structured full text obtained.",
            "terminal_technical_fate": "obtained_structured_text",
        })
        path = save_fulltext(record, record_index, text, source_label)
        if path:
            print(f"    Structured full text saved: {path.name}")
            record["full_text_downloaded"] = True
            record["full_text_available"] = True
            record["full_text_kind"] = "structured_text"
            record["local_fulltext_path"] = str(path)
            record["pdf_required"] = False
            record["abstract_sufficiency"] = "full_text_downloaded"
            record["pdf_reason"] = "Structured full text was downloaded automatically; no manual PDF needed."
            route_metrics["terminal_fates"].append("obtained_structured_text")
            store_fulltext_route(record, "structured_text", structured_cache_url, {
                "ok": True,
                "message": "Structured full text obtained.",
                "terminal_technical_fate": "obtained_structured_text",
                "local_path": str(path),
            })
            return record
    else:
        fate = "not_available" if record.get("pmcid") else "not_applicable_no_pmcid"
        record["fulltext_attempts"].append({
            "source": "PMC full text", "ok": False, "message": fulltext_message,
            "terminal_technical_fate": fate,
        })
        route_metrics["terminal_fates"].append(fate)
        if not structured_cached:
            store_fulltext_route(record, "structured_text", structured_cache_url, {
                "ok": False,
                "message": fulltext_message,
                "terminal_technical_fate": fate,
            })

    # 2) Collect candidate URLs from multiple legal/OA sources.
    candidate_urls = []

    if raw_europe_pmc_record:
        candidate_urls.extend(extract_pdf_urls_from_europe_pmc(raw_europe_pmc_record))

    if record.get("pmcid"):
        candidate_urls.append(pmc_pdf_url(record["pmcid"]))
        candidate_urls.append(f"https://pmc.ncbi.nlm.nih.gov/articles/{normalize_pmcid(record['pmcid'])}/")

    # Unpaywall locations include PDF and landing pages.
    candidate_urls.extend(query_unpaywall_locations(record))

    # OpenAlex locations include OA URLs, PDFs, and landing pages.
    candidate_urls.extend(query_openalex_locations(record))

    typed_urls = typed_fulltext_url_candidates(candidate_urls)

    # 3) First try direct PDFs from candidate URLs.
    downloaded = False
    download_attempts = record.get("download_attempts", [])

    remaining_routes = max(0, MAX_FULLTEXT_ROUTES_PER_RECORD - route_metrics["routes_attempted"])
    for candidate in [item for item in typed_urls if item["route_type"] == "pdf"][:remaining_routes]:
        pdf_url = candidate["url"]
        pdf_name = f"{record_index:03d}_{safe_filename(record.get('title'))}.pdf"
        pdf_path = AUTO_DIR / "pdfs" / pdf_name
        cached = cached_fulltext_route(record, "pdf", pdf_url)
        cached_pdf = Path(cached.get("local_path") or "") if cached.get("local_path") else None
        if cached.get("ok") and cached_pdf and cached_pdf.exists():
            ok, message = True, "reused cached PDF"
            pdf_path = cached_pdf
            route_metrics["duplicate_requests_avoided"] += 1
            terminal_fate = "cache_hit_success"
        elif cached and not cached.get("ok"):
            ok, message = False, cached.get("message") or "cached terminal failure"
            route_metrics["duplicate_requests_avoided"] += 1
            terminal_fate = "cache_hit_terminal_failure"
        else:
            route_metrics["routes_attempted"] += 1
            route_metrics["retrieval_requests"] += 1
            ok, message = download_pdf(pdf_url, pdf_path)
            terminal_fate = "obtained_pdf" if ok else "pdf_route_failed"
            store_fulltext_route(record, "pdf", pdf_url, {
                "ok": ok, "message": message, "terminal_technical_fate": terminal_fate,
                "local_path": str(pdf_path) if ok else None,
            })

        download_attempts.append({
            "url": pdf_url,
            "route_type": "pdf",
            "ok": ok,
            "message": message,
            "local_pdf_path": str(pdf_path) if ok else None,
            "terminal_technical_fate": terminal_fate,
        })
        route_metrics["terminal_fates"].append(terminal_fate)

        if ok:
            print(f"    PDF downloaded: {pdf_path.name}")
            downloaded = True
            record["local_pdf_path"] = str(pdf_path)
            record["full_text_kind"] = "pdf"
            record["full_text_available"] = True
            record["pdf_required"] = False
            record["abstract_sufficiency"] = "full_text_downloaded"
            record["pdf_reason"] = "PDF was downloaded automatically; no manual PDF needed."
            break
        else:
            print(f"    PDF failed: {message}")

    record["download_attempts"] = download_attempts
    record["full_text_downloaded"] = downloaded

    if downloaded:
        return record

    # 4) Controlled HTML parsing fallback.
    #    We do this after direct PDF attempts, and only for trusted/open article-like domains.
    html_attempts = record.get("html_fulltext_attempts", [])

    remaining_routes = max(0, MAX_FULLTEXT_ROUTES_PER_RECORD - route_metrics["routes_attempted"])
    for candidate in [item for item in typed_urls if item["route_type"] == "html"][:remaining_routes]:
        html_url = candidate["url"]
        cached = cached_fulltext_route(record, "html", html_url)
        cached_html = Path(cached.get("local_path") or "") if cached.get("local_path") else None
        if cached.get("ok") and cached_html and cached_html.exists():
            record.update({
                "full_text_downloaded": True,
                "full_text_available": True,
                "full_text_kind": "html_full_text",
                "local_fulltext_path": str(cached_html),
                "pdf_required": False,
                "abstract_sufficiency": "full_text_downloaded",
                "pdf_reason": "HTML full text was reused from the persistent route cache.",
            })
            route_metrics["duplicate_requests_avoided"] += 1
            route_metrics["terminal_fates"].append("cache_hit_success")
            html_attempts.append({
                "url": html_url, "route_type": "html", "ok": True,
                "message": "reused cached HTML full text",
                "terminal_technical_fate": "cache_hit_success", "cache_hit": True,
            })
            record["html_fulltext_attempts"] = html_attempts
            return record
        if cached and not cached.get("ok"):
            html_result, html_message = None, cached.get("message") or "cached terminal failure"
            route_metrics["duplicate_requests_avoided"] += 1
            terminal_fate = "cache_hit_terminal_failure"
        else:
            route_metrics["routes_attempted"] += 1
            route_metrics["retrieval_requests"] += 1
            html_result, html_message = fetch_html_fulltext(html_url, record)
            terminal_fate = "obtained_html" if html_result else "html_route_failed"
        html_attempts.append({
            "url": html_url,
            "route_type": "html",
            "ok": bool(html_result),
            "message": html_message,
            "terminal_technical_fate": terminal_fate,
        })
        route_metrics["terminal_fates"].append(terminal_fate)

        if html_result:
            source_label, text = html_result
            path = save_fulltext(record, record_index, text, source_label)
            if path:
                print(f"    HTML full text saved: {path.name}")
                record["full_text_downloaded"] = True
                record["full_text_available"] = True
                record["full_text_kind"] = "html_full_text"
                record["local_fulltext_path"] = str(path)
                record["pdf_required"] = False
                record["abstract_sufficiency"] = "full_text_downloaded"
                record["pdf_reason"] = "HTML article full text was extracted automatically; no manual PDF needed."
                record["html_fulltext_attempts"] = html_attempts
                store_fulltext_route(record, "html", html_url, {
                    "ok": True, "message": html_message,
                    "terminal_technical_fate": "obtained_html", "local_path": str(path),
                })
                return record
        elif not cached:
            store_fulltext_route(record, "html", html_url, {
                "ok": False, "message": html_message,
                "terminal_technical_fate": terminal_fate,
            })

    record["html_fulltext_attempts"] = html_attempts
    for candidate in [item for item in typed_urls if item["route_type"] == "landing_page"]:
        record["html_fulltext_attempts"].append({
            "url": candidate["url"],
            "route_type": "landing_page",
            "ok": False,
            "message": "Landing page was not requested as a PDF or untrusted HTML route.",
            "terminal_technical_fate": "skipped_landing_page_not_fulltext_route",
        })

    # If we reached here, full text is still missing and manual PDF may be needed.
    record["fulltext_terminal_fate"] = "terminal_fulltext_unavailable"
    return record


def _fulltext_failure_category(attempt):
    fate = str(attempt.get("terminal_technical_fate") or "").lower()
    message = str(attempt.get("message") or "").lower()
    if attempt.get("ok"):
        return None
    if "not_applicable" in fate or "no_pmcid" in fate:
        return "route_not_applicable"
    if any(term in message for term in ("403", "401", "paywall", "access denied", "forbidden")):
        return "access_restricted"
    if "timeout" in message:
        return "timeout"
    if "unsupported" in message or "content type" in message:
        return "unsupported_content_format"
    if "parse" in message or "extract" in message:
        return "metadata_or_content_parsing_failure"
    if "cache_hit_terminal_failure" in fate:
        return "cached_terminal_failure"
    return "source_unavailable"


def finalize_fulltext_attempt_contract(record):
    """Create one typed, deduplicated route ledger for every full-text try."""
    raw_attempts = []
    for collection, default_type in (
        (record.get("fulltext_attempts") or [], "structured_text"),
        (record.get("download_attempts") or [], "pdf"),
        (record.get("html_fulltext_attempts") or [], "html"),
    ):
        for item in collection:
            attempt = dict(item)
            attempt.setdefault("route_type", default_type)
            raw_attempts.append(attempt)
    canonical = []
    seen = set()
    for attempt in raw_attempts:
        source = str(attempt.get("source") or attempt.get("route_type") or "unknown")
        stable_id = str(
            attempt.get("url")
            or attempt.get("stable_source_identifier")
            or f"{source}:{record.get('pmcid') or record.get('doi') or record.get('pmid') or 'unidentified'}"
        )
        route_key = (source.lower(), stable_id.lower())
        if route_key in seen:
            continue
        seen.add(route_key)
        canonical.append({
            "attempt_id": "fulltext-attempt-" + hashlib.sha256(
                f"{record.get('pmid') or record.get('doi') or record.get('title')}|{source}|{stable_id}".encode("utf-8")
            ).hexdigest()[:20],
            "source": source,
            "stable_source_identifier": stable_id,
            "url": attempt.get("url"),
            "access_result": (
                "obtained" if attempt.get("ok") else
                "not_applicable" if "not_applicable" in str(attempt.get("terminal_technical_fate") or "") else
                "failed"
            ),
            "content_type": attempt.get("route_type") or "structured_text",
            "failure_category": _fulltext_failure_category(attempt),
            "cache_hit": bool(attempt.get("cache_hit") or "cache_hit" in str(attempt.get("terminal_technical_fate") or "")),
            "terminal_technical_fate": attempt.get("terminal_technical_fate"),
        })
    for index, attempt in enumerate(canonical):
        attempt["another_supported_route_remains"] = bool(
            not attempt.get("access_result") == "obtained"
            and any(
                later.get("stable_source_identifier") != attempt.get("stable_source_identifier")
                for later in canonical[index + 1:]
            )
        )
    record["canonical_fulltext_route_attempts"] = canonical
    record["duplicate_fulltext_route_attempts"] = len(raw_attempts) - len(canonical)
    return record


def try_download_for_record(record: dict, raw_europe_pmc_record: dict | None, record_index: int):
    return finalize_fulltext_attempt_contract(
        _try_download_for_record(record, raw_europe_pmc_record, record_index)
    )


def process_pending_fulltext_actions(metadata_path: Path):
    """Drain already-selected full-text work without issuing a new search."""
    global AUTO_DIR
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        return {"attempted": 0, "obtained": 0, "remaining": 0}
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    records = list(payload.get("records") or [])
    previous_auto_dir = AUTO_DIR
    AUTO_DIR = metadata_path.parent
    ensure_dirs(AUTO_DIR)
    attempted = 0
    obtained = 0
    retrieval_metrics = {}
    try:
        eligible = []
        for index, record in enumerate(records, start=1):
            screen = record.get("pre_pdf_screen") or {}
            attempts = (
                record.get("download_attempts") or record.get("fulltext_attempts")
                or record.get("html_fulltext_attempts") or []
            )
            already_obtained = bool(
                record.get("full_text_downloaded") or record.get("local_fulltext_path")
                or record.get("local_pdf_path")
            )
            if not screen.get("selected_for_expensive_fulltext") or attempts or already_obtained:
                continue
            record["pdf_required"] = True
            record["_record_index"] = index
            eligible.append(record)
        counters = new_pre_pdf_counters()
        retrieval_metrics = retrieve_fulltexts_concurrently(
            eligible,
            str(payload.get("sample") or "unknown_candidate"),
            {},
            counters,
            max_workers=FULLTEXT_RECORD_WORKERS,
        )
        attempted = len(eligible)
        obtained = int(retrieval_metrics.get("obtained") or 0)
        payload["records"] = records
        payload["pending_fulltext_retrieval"] = retrieval_metrics
        metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        AUTO_DIR = previous_auto_dir
    remaining = sum(
        1 for record in records
        if (record.get("pre_pdf_screen") or {}).get("selected_for_expensive_fulltext")
        and not (
            record.get("download_attempts") or record.get("fulltext_attempts")
            or record.get("html_fulltext_attempts") or record.get("full_text_downloaded")
        )
    )
    return {
        "attempted": attempted,
        "obtained": obtained,
        "remaining": remaining,
        "fulltext_retrieval": retrieval_metrics,
    }

# ============================================================
# Main fetch logic
# ============================================================

def process_record(
    record,
    raw_record,
    sample,
    score_json,
    record_index,
    seen_keys,
    accepted_records,
    rejected_records,
    missing_full_text,
    screening_counters=None,
    metadata_registry=None,
    defer_fulltext=False,
):
    process_started = time.time()
    screening_counters = screening_counters if screening_counters is not None else new_pre_pdf_counters()
    metadata_registry = metadata_registry if metadata_registry is not None else {}
    metadata_valid = validate_record_metadata(record, metadata_registry)
    conflicting_ids = set(record.pop("_metadata_conflicting_records", []) or [])
    for prior in list(accepted_records) + list(rejected_records):
        if id(prior) not in conflicting_ids:
            continue
        prior["metadata_validation"] = "conflict"
        prior["metadata_conflict"] = True
        prior["metadata_conflict_fields"] = sorted(set(
            (prior.get("metadata_conflict_fields") or []) + (record.get("metadata_conflict_fields") or [])
        ))
        prior["metadata_blocked"] = True
        prior["metadata_manual_review"] = True
        prior["metadata_validation_notes"] = sorted(set(
            (prior.get("metadata_validation_notes") or []) + ["cross_backend_metadata_disagreement"]
        ))
        if prior in accepted_records:
            accepted_records.remove(prior)
            if prior in missing_full_text:
                missing_full_text.remove(prior)
            if prior not in rejected_records:
                rejected_records.append(prior)

    if not metadata_valid:
        screening_counters["fresh_records_after_dedup"] += 1
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_metadata_conflict"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
        record["pre_pdf_screen"] = {
            "metadata_identity_pass": False,
            "domain_pass": False,
            "directness_pass": False,
            "selected_for_expensive_fulltext": False,
            "skip_reason": "metadata_conflict",
            "metadata_conflict": True,
            "metadata_blocked": True,
            "manual_review_required": True,
        }
        record["metadata_rejection_reason"] = "metadata_conflict_blocked_preserved_for_manual_review"
        record["processing_elapsed_seconds"] = round(time.time() - process_started, 3)
        rejected_records.append(record)
        return record_index
    key = (
        record.get("doi")
        or record.get("pmid")
        or record.get("pmcid")
        or record.get("title")
    )

    if not key:
        screening_counters["fresh_records_after_dedup"] += 1
        screening_counters["fresh_records_wrong_identity"] += 1
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
        return record_index
    if key in seen_keys:
        screening_counters["fresh_records_duplicate"] += 1
        return record_index

    seen_keys.add(key)
    screening_counters["fresh_records_after_dedup"] += 1
    paper_id = evidence_registry.canonical_paper_id(record)
    record["paper_registry_id"] = paper_id
    cached_record = evidence_registry.load_record(PAPERS_CACHE_DIR, paper_id)
    if cached_record:
        EVIDENCE_REGISTRY_STATS["registry_hits"] += 1
        record["paper_registry_status"] = "hit"
    else:
        EVIDENCE_REGISTRY_STATS["registry_misses"] += 1
        record["paper_registry_status"] = "miss"

    accepted, scope = accept_record(record, sample)
    record["evidence_scope"] = scope

    if not accepted:
        record["pre_pdf_screen"] = {
            "metadata_identity_pass": False,
            "domain_pass": False,
            "directness_pass": False,
            "selected_for_expensive_fulltext": False,
            "skip_reason": "wrong_identity",
        }
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_wrong_identity"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
        record["processing_elapsed_seconds"] = round(time.time() - process_started, 3)
        rejected_records.append(record)
        return record_index

    # First classify by abstract/title before trying PDF.
    record = classify_abstract_sufficiency(record, sample, score_json)
    screen = pre_pdf_screen_record(record, sample)
    record["pre_pdf_screen"] = screen
    record["expected_confidence_gain"] = screen["expected_confidence_gain"]
    if screen["metadata_identity_pass"]:
        screening_counters["records_after_metadata_identity_filter"] += 1
        screening_counters["records_after_identity_filter"] += 1
    if screen["metadata_identity_pass"] and screen["domain_pass"]:
        screening_counters["records_after_domain_filter"] += 1
    if screen["metadata_identity_pass"] and screen["domain_pass"] and screen["directness_pass"]:
        screening_counters["records_after_directness_prefilter"] += 1
    if screen["skip_reason"] == "wrong_identity":
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_wrong_identity"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
    elif screen["skip_reason"] == "tool_component":
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_tool_component"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
        screening_counters["pdfs_skipped_tool_component"] += 1
    elif screen["skip_reason"] == "family_background":
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_family_background"] += 1
        screening_counters["pdfs_skipped_identity_not_exact"] += 1
        screening_counters["pdfs_skipped_family_background"] += 1
    elif screen["skip_reason"] == "wrong_domain":
        screening_counters["fresh_records_wrong_domain"] += 1
        screening_counters["pdfs_skipped_wrong_domain"] += 1
    elif screen["skip_reason"] == "no_directness":
        screening_counters["fresh_records_context_only"] += 1
        screening_counters["pdfs_skipped_no_directness"] += 1
        screening_counters["pdfs_skipped_context_only"] += 1
    elif screen["skip_reason"] == "no_expected_confidence_gain":
        screening_counters["fresh_records_rejected_metadata"] += 1
        screening_counters["fresh_records_low_expected_gain"] += 1
    else:
        screening_counters["fresh_records_direct_candidates"] += 1
        if screen["selected_for_expensive_fulltext"]:
            screening_counters["records_selected_for_pdf"] += 1
            screening_counters["fresh_records_selected_for_pdf"] += 1

    if screen["skip_reason"]:
        record["pdf_required"] = False
        record["pdf_reason"] = f"Skipped before full-text/PDF work: {screen['skip_reason']}."
        record["processing_elapsed_seconds"] = round(time.time() - process_started, 3)
        rejected_records.append(record)
        return record_index

    print(
        f"  Accepted {record.get('database')} [{scope}] "
        f"[{record.get('abstract_sufficiency')}; pdf_required={record.get('pdf_required')}]: "
        f"{record.get('title')}"
    )

    record["_record_index"] = record_index
    if raw_record is not None:
        record["_raw_europe_pmc_record"] = raw_record
    if defer_fulltext:
        record.setdefault("download_attempts", [])
        record.setdefault("fulltext_attempts", [])
        record.setdefault("html_fulltext_attempts", [])
        record["full_text_downloaded"] = False
        record["full_text_available"] = False
        record["full_text_kind"] = None
        record["fulltext_deferred_to_bounded_worker_pool"] = bool(record.get("pdf_required"))
    else:
        download_started = time.time()
        record = try_download_for_record(
            record=record,
            raw_europe_pmc_record=raw_record,
            record_index=record_index
        )
        record["download_elapsed_seconds"] = round(time.time() - download_started, 3)
        if record.get("full_text_downloaded"):
            screening_counters["fulltexts_downloaded"] += 1
        if record.get("full_text_kind") == "pdf":
            screening_counters["pdfs_downloaded"] += 1

    # Reclassify after automatic PDF download, because downloaded PDFs mean manual download is not needed.
    record = classify_abstract_sufficiency(record, sample, score_json)

    abstract_path = save_abstract(record, record_index)
    record["local_abstract_path"] = str(abstract_path)
    try:
        registry_payload = evidence_registry.store_record(
            PAPERS_CACHE_DIR,
            record,
            abstract_text=abstract_path.read_text(encoding="utf-8"),
        )
        EVIDENCE_REGISTRY_STATS["registry_writes"] += 1
        record["paper_registry_record"] = registry_payload.get("paper_id")
    except Exception as exc:
        record["paper_registry_error"] = str(exc)

    if not defer_fulltext and "_raw_europe_pmc_record" in record:
        record.pop("_raw_europe_pmc_record", None)

    if not record.get("full_text_downloaded"):
        missing_full_text.append(record)

    record["processing_elapsed_seconds"] = round(time.time() - process_started, 3)
    accepted_records.append(record)
    return record_index + 1


def process_query_records(
    records,
    raw_record_lookup,
    sample,
    score_json,
    record_index,
    seen_keys,
    accepted_records,
    rejected_records,
    missing_full_text,
    screening_counters,
    metadata_registry=None,
):
    """Process one backend response and return measured novelty for its query."""
    prior_seen_keys = set(seen_keys)
    accepted_before = len(accepted_records)
    rejected_before = len(rejected_records)
    duplicate_record_count = 0
    seen_during_query = set(prior_seen_keys)
    for record in records:
        key = (
            record.get("doi")
            or record.get("pmid")
            or record.get("pmcid")
            or record.get("title")
        )
        if key and key in seen_during_query:
            duplicate_record_count += 1
        elif key:
            seen_during_query.add(key)
        raw_record = raw_record_lookup(record) if raw_record_lookup else None
        record_index = process_record(
            record,
            raw_record,
            sample,
            score_json,
            record_index,
            seen_keys,
            accepted_records,
            rejected_records,
            missing_full_text,
            screening_counters,
            metadata_registry,
            defer_fulltext=True,
        )

    new_rows = accepted_records[accepted_before:] + rejected_records[rejected_before:]
    # A registry hit is already known evidence. It is reported for provenance,
    # but does not count as new search yield or a new survivor.
    novel_rows = [row for row in new_rows if row.get("paper_registry_status") != "hit"]
    cached_source_ids = sorted({
        str(row.get("paper_registry_id"))
        for row in new_rows
        if row.get("paper_registry_status") == "hit" and row.get("paper_registry_id")
    })
    duplicate_record_count += len(cached_source_ids)
    identity_survivors = sum(
        1 for row in novel_rows
        if (row.get("pre_pdf_screen") or {}).get("metadata_identity_pass")
    )
    directness_survivors = sum(
        1 for row in novel_rows
        if (row.get("pre_pdf_screen") or {}).get("metadata_identity_pass")
        and (row.get("pre_pdf_screen") or {}).get("domain_pass")
        and (row.get("pre_pdf_screen") or {}).get("directness_pass")
    )
    return record_index, {
        "new_unique_records": len(novel_rows),
        "new_identity_survivors": identity_survivors,
        "new_directness_survivors": directness_survivors,
        "duplicate_record_count": duplicate_record_count,
        "cached_source_ids": cached_source_ids,
        "cached_source_id_count": len(cached_source_ids),
    }


def retrieve_fulltexts_concurrently(records, sample, score_json, screening_counters, max_workers=FULLTEXT_RECORD_WORKERS):
    """Drain selected full-text work with bounded record-level concurrency."""
    candidates = [
        record for record in records or []
        if record.get("pdf_required")
        and (record.get("pre_pdf_screen") or {}).get("selected_for_expensive_fulltext")
        and not record.get("full_text_downloaded")
    ]
    workers = max(1, min(int(max_workers or FULLTEXT_RECORD_WORKERS), 6, len(candidates) or 1))
    started = time.perf_counter()

    def retrieve(record):
        item_started = time.perf_counter()
        result = try_download_for_record(
            record,
            record.get("_raw_europe_pmc_record"),
            int(record.get("_record_index") or 1),
        )
        result["download_elapsed_seconds"] = round(time.perf_counter() - item_started, 3)
        return result

    if candidates:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(retrieve, record) for record in candidates]
            for future in as_completed(futures):
                future.result()

    for record in records or []:
        classify_abstract_sufficiency(record, sample, score_json)
        record.pop("_raw_europe_pmc_record", None)
        record.pop("_record_index", None)
    obtained = sum(1 for record in candidates if record.get("full_text_downloaded"))
    pdfs = sum(1 for record in candidates if record.get("full_text_kind") == "pdf")
    screening_counters["fulltexts_downloaded"] += obtained
    screening_counters["pdfs_downloaded"] += pdfs
    route_metrics = [record.get("fulltext_route_metrics") or {} for record in candidates]
    return {
        "policy": "abstract_first_material_ambiguity_only",
        "eligibility_contract": {
            "exact_candidate_identity_required": True,
            "correct_scientific_domain_required": True,
            "plausible_abstract_claim_relevance_required": True,
            "abstract_must_be_insufficient": True,
            "material_leaf_change_possible_required": True,
            "deterministically_rejected_records_excluded": True,
        },
        "candidate_records": len(candidates),
        "workers": workers if candidates else 0,
        "obtained": obtained,
        "retrieval_requests": sum(int(row.get("retrieval_requests") or 0) for row in route_metrics),
        "duplicate_requests_avoided": sum(int(row.get("duplicate_requests_avoided") or 0) for row in route_metrics),
        "routes_attempted": sum(int(row.get("routes_attempted") or 0) for row in route_metrics),
        "success_rate": round(obtained / len(candidates), 3) if candidates else 0.0,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "http_session_initializations": _HTTP_SESSION_INITIALIZATION_COUNT,
        "max_routes_per_record": MAX_FULLTEXT_ROUTES_PER_RECORD,
    }


def annotate_record_origin(record: dict, run_id: str = None, origin: str = "current_fetch", backend_request_id: str = None) -> dict:
    """Stamp occurrence lineage before any evidence or counter projection."""
    query_text = record.get("query") or record.get("logical_query_text") or ""
    normalized_query_hash = record.get("normalized_query_hash") or hashlib.sha256(
        query_utils.normalize_query_text(query_text).encode("utf-8")
    ).hexdigest()
    logical_id = record.get("logical_query_id") or query_utils.logical_query_id({
        "candidate_id": record.get("candidate_id"),
        "primary_leaf_claim_id": record.get("primary_leaf_claim_id") or record.get("leaf_claim_id"),
        "leaf_claim_id": record.get("leaf_claim_id"),
        "slot_id": record.get("slot_id"),
        "normalized_query_hash": normalized_query_hash,
        "strategy_class": record.get("strategy_class") or "deterministic_base_search",
        "triggered_by_claim_id": record.get("triggered_by_claim_id"),
        "evidence_request_id": record.get("evidence_request_id"),
        "query_iteration": record.get("query_iteration"),
        "europe_pmc_query": query_text,
        "pubmed_query": query_text,
    })
    backend = record.get("database") or record.get("source") or "unknown_backend"
    backend_id = backend_request_id or record.get("backend_request_id") or "backend-" + hashlib.sha256(
        f"{logical_id or ''}|{backend}|{record.get('query_hash') or record.get('query') or ''}".encode("utf-8")
    ).hexdigest()[:20]
    canonical_id = record.get("canonical_record_id") or record.get("paper_registry_id")
    if not canonical_id:
        canonical_id = evidence_registry.canonical_paper_id(record)
    record.update({
        "run_id": run_id or record.get("run_id"),
        "origin": origin,
        "logical_query_id": logical_id,
        "backend_request_id": backend_id,
        "canonical_record_id": str(canonical_id),
    })
    return record


BACKEND_CIRCUIT_BREAKER_SCHEMA_VERSION = "2026-08-02.backend-leaf-circuit-v1"


def backend_circuit_state(states: dict, leaf_claim_id: str, backend: str) -> dict:
    return states.setdefault((leaf_claim_id, backend), {
        "schema_version": BACKEND_CIRCUIT_BREAKER_SCHEMA_VERSION,
        "leaf_claim_id": leaf_claim_id,
        "backend": backend,
        "queries_evaluated": 0,
        "material_query_hashes": [],
        "raw_results": 0,
        "exact_identity_survivors": 0,
        "directness_survivors": 0,
        "technical_failures": 0,
        "open": False,
        "reason": None,
        "remaining_lookup_routes": [
            "doi_lookup", "pmcid_lookup", "fulltext_lookup",
            "citation_expansion", "known_record_lookup",
        ],
    })


def record_backend_circuit_observation(states: dict, log: dict) -> None:
    leaf = str(log.get("leaf_claim_id") or log.get("triggered_by_claim_id") or "")
    backend = str(log.get("database") or "")
    if not leaf or backend not in {"Europe PMC", "PubMed"} or not log.get("executed"):
        return
    state = backend_circuit_state(states, leaf, backend)
    state["queries_evaluated"] += 1
    query_hash = log.get("normalized_query_hash") or hashlib.sha256(
        query_utils.normalize_query_text(log.get("query") or "").encode("utf-8")
    ).hexdigest()
    if query_hash not in state["material_query_hashes"]:
        state["material_query_hashes"].append(query_hash)
    state["raw_results"] += int(log.get("result_count") or 0)
    state["exact_identity_survivors"] += int(log.get("new_identity_survivors") or 0)
    state["directness_survivors"] += int(log.get("new_directness_survivors") or 0)
    if log.get("error") or log.get("status") == "search_failed":
        state["technical_failures"] += 1


def evaluate_backend_circuit_breakers(states: dict, leaf_claim_id: str) -> None:
    for backend, other in (("Europe PMC", "PubMed"), ("PubMed", "Europe PMC")):
        state = backend_circuit_state(states, leaf_claim_id, backend)
        other_state = backend_circuit_state(states, leaf_claim_id, other)
        if state["open"]:
            continue
        if (
            state["queries_evaluated"] >= 2
            and len(state["material_query_hashes"]) >= 2
            and state["directness_survivors"] == 0
            and state["technical_failures"] == 0
            and other_state["directness_survivors"] > 0
        ):
            state["open"] = True
            state["reason"] = (
                "multiple_materially_distinct_valid_queries_zero_directness_"
                "while_alternate_backend_produced_usable_evidence"
            )


def fetch_for_score(
    score_file: Path,
    max_results_per_query: int,
    reset: bool,
    top_missing: int,
    auto_dir: Path = None,
    query_plan: Path = None,
    targeted_only: bool = False,
    max_queries_per_claim: int = 5,
    refresh_literature_cache: bool = False,
    no_literature_cache: bool = False,
    identity_bootstrap_enabled: bool = False,
    run_id: str = None,
):
    global AUTO_DIR, LITERATURE_CACHE_ENABLED, LITERATURE_REFRESH_CACHE
    global LITERATURE_CACHE_STATS, EVIDENCE_REGISTRY_STATS
    previous_auto_dir = AUTO_DIR
    previous_literature_cache_enabled = LITERATURE_CACHE_ENABLED
    previous_literature_refresh_cache = LITERATURE_REFRESH_CACHE
    previous_literature_cache_stats = dict(LITERATURE_CACHE_STATS)
    previous_registry_stats = dict(EVIDENCE_REGISTRY_STATS)
    LITERATURE_CACHE_STATS = {
        "query_cache_hits": 0,
        "query_cache_misses": 0,
        "query_cache_writes": 0,
        "query_cache_invalidated": 0,
    }
    EVIDENCE_REGISTRY_STATS = {
        "registry_hits": 0,
        "registry_misses": 0,
        "registry_writes": 0,
    }
    LITERATURE_CACHE_ENABLED = not bool(no_literature_cache)
    LITERATURE_REFRESH_CACHE = bool(refresh_literature_cache)
    if auto_dir is not None:
        AUTO_DIR = Path(auto_dir)

    if reset:
        reset_current_dir(AUTO_DIR)
    else:
        ensure_dirs(AUTO_DIR)

    score_json = load_score(score_file)
    sample = score_json.get("sample", score_file.stem.replace("_score", "unknown"))

    identity_bootstrap = (
        bootstrap_candidate_identity(sample, AUTO_DIR, score_json)
        if identity_bootstrap_enabled
        else {"status": "not_requested", "identity_call_count": 0, "cache_reused": False}
    )
    score_json["_identity_bootstrap"] = identity_bootstrap

    planned_query_pairs = build_query_pairs(
        score_json,
        query_plan=query_plan,
        targeted_only=targeted_only,
        max_queries_per_claim=max_queries_per_claim,
    )
    query_pairs, query_deduplication = query_utils.deduplicate_query_pairs(
        planned_query_pairs,
        max_results=max_results_per_query,
    )

    accepted_records = []
    rejected_records = []
    missing_full_text = []
    fetch_log = []
    screening_counters = new_pre_pdf_counters()
    metadata_registry = {}

    seen_keys = set()
    record_index = 1
    cumulative_raw_records = 0
    cumulative_duplicate_records = 0
    cumulative_new_unique_records = 0
    cumulative_new_identity_survivors = 0
    cumulative_new_directness_survivors = 0
    novelty_stop_reason = None
    backend_circuit_states = {}

    print(f"\nSample: {sample}")
    print(f"Total query pairs: {len(planned_query_pairs)}")
    print(
        "Unique database queries after dedupe: "
        f"{query_deduplication['unique_queries']} "
        f"(deduplicated {query_deduplication['deduplicated_queries']})"
    )

    for q in query_pairs:
        print(f"- {q['label']}")

    for query_index, query_obj in enumerate(query_pairs):
        label = query_obj["label"]
        epmc_query = query_obj["europe_pmc_query"]
        pubmed_query = query_obj["pubmed_query"]
        lineage_fields = {
            "proposal_id": query_obj.get("proposal_id"),
            "compiled_query_id": (
                (query_obj.get("proposal_lineage") or {}).get(
                    "compiled_query_id"
                )
            ),
            "proposal_event_id": query_obj.get("proposal_event_id"),
            "proposal_source": query_obj.get("proposal_source"),
            "proposal_lineage": query_obj.get("proposal_lineage"),
        }

        if novelty_stop_reason:
            for database, query in (("Europe PMC", epmc_query), ("PubMed", pubmed_query)):
                fetch_log.append({
                    "database": database,
                    "query_label": label,
                    "query": query,
                    "status": "skipped_saturation",
                    "executed": False,
                    "planned": True,
                    "attempt_count": 0,
                    "result_count": 0,
                    "elapsed_seconds": 0.0,
                    "skip_reason": novelty_stop_reason,
                    "new_unique_records": 0,
                    "new_identity_survivors": 0,
                    "new_directness_survivors": 0,
                    "duplicate_record_count": 0,
                    "cached_source_ids": [],
                    "evidence_request_id": query_obj.get("evidence_request_id"),
                    "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
                    "leaf_claim_id": query_obj.get("leaf_claim_id"),
                    "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
                    "evidence_need": query_obj.get("evidence_need"),
                    "query_iteration": query_obj.get("query_iteration"),
                    "slot_id": query_obj.get("slot_id"),
                    "logical_query_id": query_obj.get("logical_query_id"),
                    "logical_query_text": query_obj.get("logical_query_text"),
                    "candidate_id": query_obj.get("candidate_id"),
                    "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
                    "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                    "strategy_class": query_obj.get("strategy_class") or "deterministic_base_search",
                    "normalized_query_hash": query_obj.get("normalized_query_hash"),
                    "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
                    **lineage_fields,
                })
            continue

        if query_obj.get("action_type") in {
            "backward_citation_chain", "forward_citation_chain"
        }:
            citation_started = time.time()
            seed_pmids = [
                str(item) for item in query_obj.get("expansion_seed_record_ids") or []
                if str(item).isdigit()
            ]
            citation_error = None
            citation_trace = {}
            citation_records = []
            try:
                citation_records, citation_trace = expand_pubmed_citations_and_related(
                    seed_pmids,
                    retmax=max_results_per_query,
                )
            except Exception as exc:
                citation_error = str(exc)
                citation_trace = {
                    "status": "technical_failure",
                    "reason": citation_error,
                    "seed_pmids": seed_pmids,
                }
            for record in citation_records:
                record.update({
                    "query_label": label,
                    "query": pubmed_query,
                    "evidence_request_id": query_obj.get("evidence_request_id"),
                    "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
                    "leaf_claim_id": query_obj.get("leaf_claim_id"),
                    "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
                    "evidence_need": query_obj.get("evidence_need"),
                    "query_iteration": query_obj.get("query_iteration"),
                    "slot_id": query_obj.get("slot_id"),
                    "logical_query_id": query_obj.get("logical_query_id"),
                    "candidate_id": query_obj.get("candidate_id"),
                    "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
                    "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
                    "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                    "strategy_class": "citation_and_related_record_expansion",
                    "extension_decision_id": query_obj.get("extension_decision_id"),
                    **lineage_fields,
                })
            record_index, citation_novelty = process_query_records(
                citation_records,
                None,
                sample, score_json, record_index, seen_keys, accepted_records,
                rejected_records, missing_full_text, screening_counters,
                metadata_registry,
            )
            fetch_log.append({
                "database": "PubMed ELink",
                "source": "PubMed ELink",
                "query_label": label,
                "query": pubmed_query,
                "status": "search_failed" if citation_error else citation_trace.get("status"),
                "executed": bool(seed_pmids),
                "planned": True,
                "attempt_count": 1 if seed_pmids else 0,
                "result_count": len(citation_records),
                "elapsed_seconds": round(time.time() - citation_started, 3),
                "error": citation_error,
                "evidence_request_id": query_obj.get("evidence_request_id"),
                "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
                "leaf_claim_id": query_obj.get("leaf_claim_id"),
                "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
                "query_iteration": query_obj.get("query_iteration"),
                "slot_id": query_obj.get("slot_id"),
                "logical_query_id": query_obj.get("logical_query_id"),
                "logical_query_text": query_obj.get("logical_query_text"),
                "candidate_id": query_obj.get("candidate_id"),
                "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
                "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                "strategy_class": "citation_and_related_record_expansion",
                "action_type": query_obj.get("action_type"),
                "action_executor": "citation_chain_backend",
                "expansion_lineage": citation_trace,
                "extension_decision_id": query_obj.get("extension_decision_id"),
                "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
                **lineage_fields,
                **citation_novelty,
            })
            continue

        print(f"\nSearching Europe PMC [{label}]: {epmc_query}")

        epmc_results = []
        epmc_started = time.time()
        epmc_elapsed = 0.0
        epmc_error = None
        leaf_claim_id = str(query_obj.get("leaf_claim_id") or query_obj.get("triggered_by_claim_id") or "")
        epmc_circuit = backend_circuit_state(
            backend_circuit_states, leaf_claim_id, "Europe PMC",
        )
        epmc_executed = not epmc_circuit.get("open")
        if epmc_executed:
            try:
                epmc_results = search_europe_pmc(epmc_query, page_size=max_results_per_query)
                epmc_elapsed = round(time.time() - epmc_started, 3)
                print(f"  Europe PMC results found: {len(epmc_results)}")
            except Exception as e:
                epmc_elapsed = round(time.time() - epmc_started, 3)
                print(f"  Europe PMC search failed: {e}")
                epmc_error = str(e)
        else:
            print(f"  Europe PMC skipped: {epmc_circuit.get('reason')}")

        epmc_log = {
            "database": "Europe PMC",
            "query_label": label,
            "query": epmc_query,
            "status": (
                "skipped_circuit_breaker" if not epmc_executed else
                "search_failed" if epmc_error else "searched"
            ),
            "result_count": len(epmc_results),
            "elapsed_seconds": epmc_elapsed,
            "evidence_request_id": query_obj.get("evidence_request_id"),
            "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
            "leaf_claim_id": query_obj.get("leaf_claim_id"),
            "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
            "evidence_need": query_obj.get("evidence_need"),
            "query_iteration": query_obj.get("query_iteration"),
            "slot_id": query_obj.get("slot_id"),
            "logical_query_id": query_obj.get("logical_query_id"),
            "logical_query_text": query_obj.get("logical_query_text"),
            "candidate_id": query_obj.get("candidate_id"),
            "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
            "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
            "strategy_class": query_obj.get("strategy_class") or "deterministic_base_search",
            "normalized_query_hash": query_obj.get("normalized_query_hash"),
            "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
            **lineage_fields,
                    "error": epmc_error,
                    "executed": epmc_executed,
                    "attempt_count": 1 if epmc_executed else 0,
                    "planned": True,
                    "circuit_breaker_reason": (
                        epmc_circuit.get("reason") if not epmc_executed else None
                    ),
                    "backend_remains_available_for": (
                        list(epmc_circuit.get("remaining_lookup_routes") or [])
                        if not epmc_executed else []
                    ),
        }

        if epmc_executed:
            time.sleep(0.3)

        epmc_normalized_records = []
        epmc_raw_by_record = {}
        for raw_record in epmc_results:
            record = normalize_europe_pmc_record(raw_record, label, epmc_query)
            record.update({
                "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
                "leaf_claim_id": query_obj.get("leaf_claim_id"),
                "evidence_request_id": query_obj.get("evidence_request_id"),
                "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
                "evidence_need": query_obj.get("evidence_need"),
                "query_iteration": query_obj.get("query_iteration"),
                "slot_id": query_obj.get("slot_id"),
                "logical_query_id": query_obj.get("logical_query_id"),
                "candidate_id": query_obj.get("candidate_id"),
                "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
                "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
                "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
                "strategy_class": query_obj.get("strategy_class") or "deterministic_base_search",
                "normalized_query_hash": query_obj.get("normalized_query_hash"),
                "expected_confidence_gain": query_obj.get("expected_confidence_gain"),
                **lineage_fields,
            })
            epmc_normalized_records.append(record)
            epmc_raw_by_record[id(record)] = raw_record
        record_index, epmc_novelty = process_query_records(
            epmc_normalized_records,
            lambda record: epmc_raw_by_record.get(id(record)),
            sample, score_json, record_index, seen_keys, accepted_records,
            rejected_records, missing_full_text, screening_counters,
            metadata_registry,
        )
        epmc_log.update(epmc_novelty)
        fetch_log.append(epmc_log)
        record_backend_circuit_observation(backend_circuit_states, epmc_log)

        print(f"Searching PubMed [{label}]: {pubmed_query}")

        pubmed_records = []
        pubmed_started = time.time()
        pubmed_elapsed = 0.0
        pubmed_error = None
        pubmed_circuit = backend_circuit_state(
            backend_circuit_states, leaf_claim_id, "PubMed",
        )
        pubmed_executed = not pubmed_circuit.get("open")
        if pubmed_executed:
            try:
                pubmed_records = pubmed_search_and_fetch(pubmed_query, retmax=max_results_per_query)
                pubmed_elapsed = round(time.time() - pubmed_started, 3)
                print(f"  PubMed records found: {len(pubmed_records)}")
            except Exception as e:
                pubmed_elapsed = round(time.time() - pubmed_started, 3)
                print(f"  PubMed search failed: {e}")
                pubmed_error = str(e)
        else:
            print(f"  PubMed skipped: {pubmed_circuit.get('reason')}")

        pubmed_log = {
            "database": "PubMed",
            "query_label": label,
            "query": pubmed_query,
            "status": (
                "skipped_circuit_breaker" if not pubmed_executed else
                "search_failed" if pubmed_error else "searched"
            ),
            "result_count": len(pubmed_records),
            "elapsed_seconds": pubmed_elapsed,
            "evidence_request_id": query_obj.get("evidence_request_id"),
                "triggered_by_claim_id": query_obj.get("triggered_by_claim_id"),
                "leaf_claim_id": query_obj.get("leaf_claim_id"),
            "triggered_by_claim_type": query_obj.get("triggered_by_claim_type"),
            "evidence_need": query_obj.get("evidence_need"),
            "query_iteration": query_obj.get("query_iteration"),
            "slot_id": query_obj.get("slot_id"),
            "logical_query_id": query_obj.get("logical_query_id"),
            "logical_query_text": query_obj.get("logical_query_text"),
            "candidate_id": query_obj.get("candidate_id"),
            "primary_leaf_claim_id": query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id"),
            "required_domain": query_obj.get("required_domain") or query_obj.get("evidence_domain"),
            "strategy_class": query_obj.get("strategy_class") or "deterministic_base_search",
            "normalized_query_hash": query_obj.get("normalized_query_hash"),
            "target_leaf_claim_ids": query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")],
            **lineage_fields,
            "error": pubmed_error,
            "executed": pubmed_executed,
            "attempt_count": 1 if pubmed_executed else 0,
            "planned": True,
            "circuit_breaker_reason": (
                pubmed_circuit.get("reason") if not pubmed_executed else None
            ),
            "backend_remains_available_for": (
                list(pubmed_circuit.get("remaining_lookup_routes") or [])
                if not pubmed_executed else []
            ),
        }

        if pubmed_executed:
            time.sleep(0.34)

        for record in pubmed_records:
            record["query_label"] = label
            record["query"] = pubmed_query
            record["evidence_request_id"] = query_obj.get("evidence_request_id")
            record["triggered_by_claim_id"] = query_obj.get("triggered_by_claim_id")
            record["leaf_claim_id"] = query_obj.get("leaf_claim_id")
            record["triggered_by_claim_type"] = query_obj.get("triggered_by_claim_type")
            record["evidence_need"] = query_obj.get("evidence_need")
            record["query_iteration"] = query_obj.get("query_iteration")
            record["slot_id"] = query_obj.get("slot_id")
            record["logical_query_id"] = query_obj.get("logical_query_id")
            record["candidate_id"] = query_obj.get("candidate_id")
            record["primary_leaf_claim_id"] = query_obj.get("primary_leaf_claim_id") or query_obj.get("leaf_claim_id")
            record["target_leaf_claim_ids"] = query_obj.get("target_leaf_claim_ids") or [query_obj.get("leaf_claim_id")]
            record["required_domain"] = query_obj.get("required_domain") or query_obj.get("evidence_domain")
            record["strategy_class"] = query_obj.get("strategy_class") or "deterministic_base_search"
            record["normalized_query_hash"] = query_obj.get("normalized_query_hash")
            record["expected_confidence_gain"] = query_obj.get("expected_confidence_gain")
            record.update(lineage_fields)

        record_index, pubmed_novelty = process_query_records(
            pubmed_records,
            None,
            sample, score_json, record_index, seen_keys, accepted_records,
            rejected_records, missing_full_text, screening_counters,
            metadata_registry,
        )
        pubmed_log.update(pubmed_novelty)
        fetch_log.append(pubmed_log)
        record_backend_circuit_observation(backend_circuit_states, pubmed_log)
        evaluate_backend_circuit_breakers(
            backend_circuit_states, leaf_claim_id,
        )

        pair_raw = int(epmc_log.get("result_count") or 0) + int(pubmed_log.get("result_count") or 0)
        pair_duplicates = int(epmc_log.get("duplicate_record_count") or 0) + int(pubmed_log.get("duplicate_record_count") or 0)
        pair_new_unique = int(epmc_log.get("new_unique_records") or 0) + int(pubmed_log.get("new_unique_records") or 0)
        pair_new_identity = int(epmc_log.get("new_identity_survivors") or 0) + int(pubmed_log.get("new_identity_survivors") or 0)
        pair_new_directness = int(epmc_log.get("new_directness_survivors") or 0) + int(pubmed_log.get("new_directness_survivors") or 0)
        cumulative_raw_records += pair_raw
        cumulative_duplicate_records += pair_duplicates
        cumulative_new_unique_records += pair_new_unique
        cumulative_new_identity_survivors += pair_new_identity
        cumulative_new_directness_survivors += pair_new_directness
        cumulative_duplicate_rate = cumulative_duplicate_records / cumulative_raw_records if cumulative_raw_records else 0.0
        if (
            query_index + 1 < len(query_pairs)
            and cumulative_raw_records >= 10
            and cumulative_duplicate_rate >= 0.70
            and pair_new_unique == 0
            and cumulative_new_identity_survivors == 0
            and cumulative_new_directness_survivors == 0
        ):
            novelty_stop_reason = "duplicate_saturation_zero_novelty"
            epmc_log["novelty_stop"] = True
            pubmed_log["novelty_stop"] = True

    fulltext_retrieval_metrics = retrieve_fulltexts_concurrently(
        accepted_records,
        sample,
        score_json,
        screening_counters,
        max_workers=FULLTEXT_RECORD_WORKERS,
    )
    missing_full_text[:] = [
        record for record in missing_full_text
        if not record.get("full_text_downloaded")
    ]

    for r in missing_full_text:
        classify_abstract_sufficiency(r, sample, score_json)
        relevance_score(r, sample)

    missing_full_text_sorted = sorted(
        missing_full_text,
        key=lambda r: r.get("relevance_score", 0),
        reverse=True
    )

    abstract_sufficient_records = [
        r for r in missing_full_text_sorted
        if not r.get("pdf_required")
    ]

    pdf_required_records = [
        r for r in missing_full_text_sorted
        if r.get("pdf_required")
    ]

    pdf_required_top_records = select_top_pdf_required(
        pdf_required_records,
        sample=sample,
        limit=top_missing
    )

    screening_counters["raw_records_found"] = sum(int(row.get("result_count") or 0) for row in fetch_log)
    fresh_record_fate_counts = terminal_fresh_record_fate_counts(screening_counters)
    for record in accepted_records + rejected_records + abstract_sufficient_records + pdf_required_records:
        annotate_record_origin(record, run_id=run_id, origin="current_fetch")
    for log in fetch_log:
        log.setdefault("run_id", run_id)
        log.setdefault("origin", "current_fetch")
        log.setdefault("backend_request_id", "backend-" + hashlib.sha256(
            f"{log.get('logical_query_id') or ''}|{log.get('database') or ''}|{log.get('query') or ''}".encode("utf-8")
        ).hexdigest()[:20])
        log["backend_query"] = log.get("query")
        lineage = dict(log.get("proposal_lineage") or {})
        if lineage:
            lineage["execution_result"] = {
                "backend": log.get("database"),
                "backend_request_id": log.get("backend_request_id"),
                "status": log.get("status"),
                "executed": bool(log.get("executed")),
                "records_found": int(log.get("result_count") or 0),
            }
            log["proposal_lineage"] = lineage

    all_processed_records = accepted_records + rejected_records
    metadata_conflict_records = [
        record for record in all_processed_records
        if record.get("metadata_conflict") is True
    ]
    novelty_summary = {
        "raw_records_seen": cumulative_raw_records,
        "duplicate_records_seen": cumulative_duplicate_records,
        "duplicate_rate": cumulative_duplicate_records / cumulative_raw_records if cumulative_raw_records else 0.0,
        "new_unique_records": cumulative_new_unique_records,
        "new_identity_survivors": cumulative_new_identity_survivors,
        "new_directness_survivors": cumulative_new_directness_survivors,
        "stopped_early_for_saturation": bool(novelty_stop_reason),
        "stop_reason": novelty_stop_reason,
    }
    metadata = {
        "sample": sample,
        "run_id": run_id,
        "origin_policy": "current_fetch_records_are_never_reused_history",
        "score_file": str(score_file),
        "query_pairs": query_pairs,
        "query_deduplication": query_deduplication,
        "identity_bootstrap": identity_bootstrap,
        "query_novelty": novelty_summary,
        "query_plan": str(query_plan) if query_plan else None,
        "targeted_only": targeted_only,
        "max_queries_per_claim": max_queries_per_claim,
        "literature_cache": {
            "enabled": LITERATURE_CACHE_ENABLED,
            "refresh": LITERATURE_REFRESH_CACHE,
            "cache_dir": str(LITERATURE_CACHE_DIR) if LITERATURE_CACHE_ENABLED else None,
            "query_plan_version": LITERATURE_QUERY_PLAN_VERSION,
            "stats": dict(LITERATURE_CACHE_STATS),
        },
        "paper_registry": {
            "enabled": True,
            "cache_dir": str(PAPERS_CACHE_DIR),
            "stats": dict(EVIDENCE_REGISTRY_STATS),
        },
        "backend_query_compilation_audit": {
            "schema_version": BACKEND_CIRCUIT_BREAKER_SCHEMA_VERSION,
            "backend_specific_queries_preserved": True,
            "known_result_canary_policy": (
                "at least two materially distinct valid leaf queries are "
                "observed before a zero-yield circuit may open"
            ),
            "query_pairs_checked": len(query_pairs),
            "rows": [{
                "logical_query_id": row.get("logical_query_id"),
                "leaf_claim_id": row.get("leaf_claim_id"),
                "europe_pmc_query": row.get("europe_pmc_query"),
                "pubmed_query": row.get("pubmed_query"),
                "europe_pmc_query_valid": bool(str(row.get("europe_pmc_query") or "").strip()),
                "pubmed_query_valid": bool(str(row.get("pubmed_query") or "").strip()),
            } for row in query_pairs],
        },
        "backend_circuit_breakers": {
            "schema_version": BACKEND_CIRCUIT_BREAKER_SCHEMA_VERSION,
            "states": sorted(
                backend_circuit_states.values(),
                key=lambda row: (row.get("leaf_claim_id") or "", row.get("backend") or ""),
            ),
            "open_count": sum(
                int(bool(row.get("open")))
                for row in backend_circuit_states.values()
            ),
            "permanent_backend_removal": False,
        },
        "fulltext_retrieval": fulltext_retrieval_metrics,
        "pre_pdf_counters": dict(screening_counters),
        "fresh_record_fate_counts": fresh_record_fate_counts,
        "metadata_integrity": {
            "records_checked": len(all_processed_records),
            "conflict_count": len(metadata_conflict_records),
            "conflict_record_ids": sorted({
                str(record.get("paper_registry_id") or evidence_registry.canonical_paper_id(record))
                for record in metadata_conflict_records
            }),
            "conflicts_blocked_from_external_evidence": True,
            "positional_metadata_merge_used": False,
        },
        "accepted_count": len(accepted_records),
        "rejected_count": len(rejected_records),
        "missing_full_text_count": len(missing_full_text),
        "full_text_saved_count": len(list((AUTO_DIR / "fulltexts").glob("*.txt"))),
        "pdf_saved_count": len(list((AUTO_DIR / "pdfs").glob("*.pdf"))),
        "abstract_sufficient_count": len(abstract_sufficient_records),
        "pdf_required_count": len(pdf_required_records),
        "pdf_required_top_count": len(pdf_required_top_records),
        **dict(screening_counters),
        "records": accepted_records,
        "record_occurrence_ledger": all_processed_records,
        "abstract_sufficient_records": abstract_sufficient_records,
        "pdf_required_top_records": pdf_required_top_records,
        "pdf_required_all_records": pdf_required_records,
        "rejected_records_preview": rejected_records[:30],
        "fetch_log": fetch_log,
        "notes": {
            "abstract_sufficient_csv": "Relevant papers where abstract/title is enough for screening/context. No manual PDF needed at this stage.",
            "pdf_required_top_csv": "Only the top actionable records where the PDF is truly useful/needed for detailed validation.",
            "pdf_required_all_csv": "Internal/debug list only. Do not manually download all of these.",
            "missing_full_text_all_csv": "All accepted records without downloaded full text, for debugging/archive only."
        }
    }

    metadata_path = AUTO_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    missing_all_csv = AUTO_DIR / "missing_full_text_all.csv"
    abstract_sufficient_csv = AUTO_DIR / "abstract_sufficient.csv"
    pdf_required_top_csv = AUTO_DIR / "pdf_required_top.csv"
    pdf_required_all_csv = AUTO_DIR / "pdf_required_all.csv"

    # Backward-compatible name. Now this contains only PDF-required top records.
    missing_top_csv = AUTO_DIR / "missing_full_text_top.csv"

    write_records_csv(missing_all_csv, missing_full_text_sorted)
    write_records_csv(abstract_sufficient_csv, abstract_sufficient_records)
    write_records_csv(pdf_required_all_csv, pdf_required_records)
    write_records_csv(pdf_required_top_csv, pdf_required_top_records)
    write_records_csv(missing_top_csv, pdf_required_top_records)

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_sample_dir = ARCHIVE_DIR / safe_filename(sample)

    if archive_sample_dir.exists():
        shutil.rmtree(archive_sample_dir)

    shutil.copytree(AUTO_DIR, archive_sample_dir)

    print("\nDone.")
    print(f"Accepted records: {len(accepted_records)}")
    print(f"Rejected records: {len(rejected_records)}")
    print(f"Full texts/PDFs downloaded automatically: {sum(1 for r in accepted_records if r.get('full_text_downloaded'))}")
    print(f"Full-text TXT files saved (PMC/XML/HTML): {len(list((AUTO_DIR / 'fulltexts').glob('*.txt')))}")
    print(f"PDF files saved: {len(list((AUTO_DIR / 'pdfs').glob('*.pdf')))}")
    print(f"Abstracts saved: {len(list((AUTO_DIR / 'abstracts').glob('*.txt')))}")
    print(f"Missing full text total: {len(missing_full_text)}")
    print(f"Abstract sufficient, no manual PDF needed: {len(abstract_sufficient_records)}")
    print(f"PDF-required candidates internally reviewed: {len(pdf_required_records)}")
    print(f"Actionable manual PDF downloads requested: {len(pdf_required_top_records)}")
    print(f"Use this CSV for manual downloading: {pdf_required_top_csv}")
    print(f"Abstract-sufficient sources: {abstract_sufficient_csv}")
    print(f"All missing full text archived here: {missing_all_csv}")
    print(f"Backward-compatible top CSV: {missing_top_csv}")
    print(f"Metadata: {metadata_path}")
    print(f"Auto evidence folder: {AUTO_DIR}")
    print(f"Archived copy: {archive_sample_dir}")

    summary = {
        "sample": sample,
        "run_id": run_id,
        "origin_policy": "current_fetch_records_are_never_reused_history",
        "score_file": str(score_file),
        "auto_evidence_dir": str(AUTO_DIR),
        "archive_dir": str(archive_sample_dir),
        "literature_cache": {
            "enabled": LITERATURE_CACHE_ENABLED,
            "refresh": LITERATURE_REFRESH_CACHE,
            "cache_dir": str(LITERATURE_CACHE_DIR) if LITERATURE_CACHE_ENABLED else None,
            "query_plan_version": LITERATURE_QUERY_PLAN_VERSION,
            "stats": dict(LITERATURE_CACHE_STATS),
        },
        "query_deduplication": query_deduplication,
        "query_novelty": novelty_summary,
        "paper_registry": {
            "enabled": True,
            "cache_dir": str(PAPERS_CACHE_DIR),
            "stats": dict(EVIDENCE_REGISTRY_STATS),
        },
        "accepted_count": len(accepted_records),
        "rejected_count": len(rejected_records),
        "missing_full_text_count": len(missing_full_text),
        "abstract_sufficient_count": len(abstract_sufficient_records),
        "pdf_required_count": len(pdf_required_records),
        "pdf_required_top_count": len(pdf_required_top_records),
        "pre_pdf_counters": dict(screening_counters),
        "fresh_record_fate_counts": fresh_record_fate_counts,
        "metadata_integrity": {
            "records_checked": len(all_processed_records),
            "conflict_count": len(metadata_conflict_records),
            "conflicts_blocked_from_external_evidence": True,
            "positional_metadata_merge_used": False,
        },
        **dict(screening_counters),
    }

    if auto_dir is not None:
        AUTO_DIR = previous_auto_dir
    LITERATURE_CACHE_ENABLED = previous_literature_cache_enabled
    LITERATURE_REFRESH_CACHE = previous_literature_refresh_cache
    LITERATURE_CACHE_STATS = previous_literature_cache_stats
    EVIDENCE_REGISTRY_STATS = previous_registry_stats

    return summary


def score_sample_name(score_file: Path) -> str:
    try:
        score_json = load_score(score_file)
        return score_json.get("sample") or score_file.stem.replace("_score", "")
    except Exception:
        return score_file.stem.replace("_score", "")


def discover_report_score_files(reports_dir: Path):
    reports_dir = Path(reports_dir)
    return sorted(p for p in reports_dir.glob("*_score.json") if p.is_file())


def _fetch_for_score_worker(args):
    score_file, max_results_per_query, reset, top_missing, auto_dir, refresh_literature_cache, no_literature_cache = args
    return fetch_for_score(
        score_file=Path(score_file),
        max_results_per_query=max_results_per_query,
        reset=reset,
        top_missing=top_missing,
        auto_dir=Path(auto_dir),
        refresh_literature_cache=refresh_literature_cache,
        no_literature_cache=no_literature_cache,
    )


def fetch_all_reports(
    reports_dir: Path,
    max_results_per_query: int,
    reset: bool,
    top_missing: int,
    workers: int,
    refresh_literature_cache: bool = False,
    no_literature_cache: bool = False,
):
    score_files = discover_report_score_files(reports_dir)
    if not score_files:
        raise FileNotFoundError(f"No *_score.json files found in {reports_dir}")

    worker_count = max(1, min(int(workers or 1), len(score_files)))
    BATCH_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []
    for score_file in score_files:
        sample = score_sample_name(score_file)
        auto_dir = BATCH_RUNS_DIR / safe_filename(sample or score_file.stem)
        jobs.append((
            str(score_file),
            max_results_per_query,
            reset,
            top_missing,
            str(auto_dir),
            refresh_literature_cache,
            no_literature_cache,
        ))

    print(f"Fetching papers for {len(jobs)} report(s) from {reports_dir} with {worker_count} worker(s).")
    print("Each phage writes to its own papers_auto/batch_runs/<sample> directory, then archives to papers_auto/archive/<sample>.")

    summaries = []
    failures = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_job = {
            executor.submit(_fetch_for_score_worker, job): job
            for job in jobs
        }
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            score_file = job[0]
            try:
                summary = future.result()
                summaries.append(summary)
                print(
                    f"Completed {summary['sample']}: accepted={summary['accepted_count']}, "
                    f"pdf_required_top={summary['pdf_required_top_count']}, archive={summary['archive_dir']}"
                )
            except Exception as exc:
                failures.append({"score_file": score_file, "error": str(exc)})
                print(f"Failed {score_file}: {exc}")

    batch_summary = {
        "reports_dir": str(reports_dir),
        "workers": worker_count,
        "literature_cache": {
            "enabled": not bool(no_literature_cache),
            "refresh": bool(refresh_literature_cache),
            "cache_dir": str(LITERATURE_CACHE_DIR) if not no_literature_cache else None,
            "query_plan_version": LITERATURE_QUERY_PLAN_VERSION,
        },
        "query_deduplication": {
            "planned_queries": sum(
                s.get("query_deduplication", {}).get("planned_queries", 0)
                for s in summaries
            ),
            "unique_queries": sum(
                s.get("query_deduplication", {}).get("unique_queries", 0)
                for s in summaries
            ),
            "deduplicated_queries": sum(
                s.get("query_deduplication", {}).get("deduplicated_queries", 0)
                for s in summaries
            ),
        },
        "paper_registry": {
            "cache_dir": str(PAPERS_CACHE_DIR),
            "stats": {
                "registry_hits": sum(
                    s.get("paper_registry", {}).get("stats", {}).get("registry_hits", 0)
                    for s in summaries
                ),
                "registry_misses": sum(
                    s.get("paper_registry", {}).get("stats", {}).get("registry_misses", 0)
                    for s in summaries
                ),
                "registry_writes": sum(
                    s.get("paper_registry", {}).get("stats", {}).get("registry_writes", 0)
                    for s in summaries
                ),
            },
        },
        "completed_count": len(summaries),
        "failed_count": len(failures),
        "completed": sorted(summaries, key=lambda item: item.get("sample", "")),
        "failures": failures,
    }
    summary_path = BATCH_RUNS_DIR / "batch_summary.json"
    summary_path.write_text(json.dumps(batch_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nBatch fetch complete.")
    print(f"Completed: {len(summaries)}")
    print(f"Failed: {len(failures)}")
    print(f"Batch summary: {summary_path}")

    if failures:
        failed = ", ".join(f["score_file"] for f in failures)
        raise RuntimeError(f"Batch fetch failed for {len(failures)} report(s): {failed}")

    return batch_summary


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch papers for a phage score report.")
    parser.add_argument("score_file", nargs="?", help="Path to score.json")
    parser.add_argument("--all-reports", action="store_true", help="Fetch papers for every *_score.json in the reports folder concurrently.")
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR), help="Folder to scan when --all-reports is used.")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent report fetch workers for --all-reports.")
    parser.add_argument("--max-results", type=int, default=8, help="Maximum Europe PMC/PubMed results to inspect per query. Default: 8.")
    parser.add_argument("--top-missing", type=int, default=5, help="Maximum PDF-required records to put in the actionable top CSV. Default: 5.")
    parser.add_argument("--no-reset", action="store_true", help="Append/reuse the current auto evidence folder instead of clearing it before this fetch.")
    parser.add_argument("--query-plan", help="Path to outputs/<sample>_missing_evidence_requests.json for targeted fetching.")
    parser.add_argument("--targeted-only", action="store_true", help="Run only query-plan searches and skip the broad query set.")
    parser.add_argument("--max-queries-per-claim", type=int, default=5, help="Maximum suggested query-plan queries to run per claim.")
    parser.add_argument("--refresh-literature-cache", action="store_true", help="Refresh cached PubMed/Europe PMC query results.")
    parser.add_argument("--no-literature-cache", action="store_true", help="Disable PubMed/Europe PMC search-result cache for this run.")

    args = parser.parse_args()

    if args.all_reports:
        fetch_all_reports(
            reports_dir=Path(args.reports_dir),
            max_results_per_query=args.max_results,
            reset=not args.no_reset,
            top_missing=args.top_missing,
            workers=args.workers,
            refresh_literature_cache=args.refresh_literature_cache,
            no_literature_cache=args.no_literature_cache,
        )
    else:
        if not args.score_file:
            parser.error("score_file is required unless --all-reports is used")
        fetch_for_score(
            score_file=Path(args.score_file),
            max_results_per_query=args.max_results,
            reset=not args.no_reset,
            top_missing=args.top_missing,
            query_plan=Path(args.query_plan) if args.query_plan else None,
            targeted_only=args.targeted_only,
            max_queries_per_claim=args.max_queries_per_claim,
            refresh_literature_cache=args.refresh_literature_cache,
            no_literature_cache=args.no_literature_cache,
        )
