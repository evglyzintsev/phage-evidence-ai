import argparse
import csv
import json
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import requests


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path.home() / "phage-evidence-ai"
AUTO_DIR = BASE_DIR / "papers_auto" / "current"
ARCHIVE_DIR = BASE_DIR / "papers_auto" / "archive"

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
UNPAYWALL_API = "https://api.unpaywall.org/v2"

NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

USER_AGENT = "phage-evidence-ai/0.6"


# ============================================================
# Helpers
# ============================================================

def safe_filename(text: str, max_len: int = 120) -> str:
    text = text or "untitled"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:max_len].strip("_")


def reset_current_dir():
    if AUTO_DIR.exists():
        shutil.rmtree(AUTO_DIR)

    (AUTO_DIR / "pdfs").mkdir(parents=True, exist_ok=True)
    (AUTO_DIR / "abstracts").mkdir(parents=True, exist_ok=True)


def ensure_dirs():
    (AUTO_DIR / "pdfs").mkdir(parents=True, exist_ok=True)
    (AUTO_DIR / "abstracts").mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)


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


def fielded_europe_pmc_query(term: str):
    return f'TITLE:"{term}" OR ABSTRACT:"{term}"'


def fielded_pubmed_query(term: str):
    return f'"{term}"[Title/Abstract]'


def build_queries(score_json: dict):
    sample = score_json.get("sample", "unknown_phage")
    raw = score_json.get("raw_fields", {})
    lower = sample.lower()

    query_pairs = []

    def add(label, europe_pmc_query, pubmed_query=None):
        query_pairs.append({
            "label": label,
            "europe_pmc_query": europe_pmc_query,
            "pubmed_query": pubmed_query or europe_pmc_query,
        })

    if lower == "p22":
        terms = [
            "P22",
            "bacteriophage P22",
            "phage P22",
            "Salmonella P22",
            "Salmonella bacteriophage P22",
            "P22 transduction",
            "P22 generalized transduction",
            "P22 lysogeny",
            "P22 integrase",
            "P22 prophage",
            "P22 repressor",
            "P22 complete genome",
            "P22 genome",
            "P22 tailspike",
            "P22 receptor binding",
        ]

        for term in terms:
            add(
                f"P22 fielded: {term}",
                fielded_europe_pmc_query(term),
                fielded_pubmed_query(term)
            )

        add(
            "P22 context broad",
            '(TITLE:"P22" OR ABSTRACT:"P22") AND (TITLE:"Salmonella" OR ABSTRACT:"Salmonella" OR TITLE:"bacteriophage" OR ABSTRACT:"bacteriophage" OR TITLE:"transduction" OR ABSTRACT:"transduction")',
            '("P22"[Title/Abstract]) AND ("Salmonella"[Title/Abstract] OR "bacteriophage"[Title/Abstract] OR "phage"[Title/Abstract] OR "transduction"[Title/Abstract])'
        )

    elif lower == "t3":
        terms = [
            "T3",
            "bacteriophage T3",
            "phage T3",
            "Escherichia coli phage T3",
            "T3 genome",
            "T3 complete genome",
            "T3 infection",
            "T3 lysis",
            "T3 host range",
        ]
        for term in terms:
            add(f"T3 fielded: {term}", fielded_europe_pmc_query(term), fielded_pubmed_query(term))

    elif lower == "t7":
        terms = [
            "T7",
            "bacteriophage T7",
            "phage T7",
            "Escherichia coli phage T7",
            "T7 genome",
            "T7 complete genome",
            "T7 infection",
            "T7 lysis",
            "T7 host range",
        ]
        for term in terms:
            add(f"T7 fielded: {term}", fielded_europe_pmc_query(term), fielded_pubmed_query(term))

    elif lower in {"lambda", "lambda_phage"}:
        terms = [
            "bacteriophage lambda",
            "lambda phage",
            "phage lambda",
            "lambda lysogeny",
            "lambda integrase",
            "lambda prophage",
            "lambda repressor",
            "lambda site specific recombination",
            "lambda genome",
        ]
        for term in terms:
            add(f"lambda fielded: {term}", fielded_europe_pmc_query(term), fielded_pubmed_query(term))

    aliases = get_phage_aliases(sample)

    for alias in aliases:
        add(f"{alias} broad", alias, alias)
        add(f"{alias} genome", f"{alias} genome", f"{alias} genome")
        add(f"{alias} host range", f"{alias} host range", f"{alias} host range")
        add(f"{alias} transduction", f"{alias} transduction", f"{alias} transduction")

        if raw.get("integrase") or raw.get("lysogeny"):
            add(f"{alias} integrase", f"{alias} integrase", f"{alias} integrase")
            add(f"{alias} lysogeny", f"{alias} lysogeny", f"{alias} lysogeny")
            add(f"{alias} temperate", f"{alias} temperate", f"{alias} temperate")
            add(f"{alias} generalized transduction", f"{alias} generalized transduction", f"{alias} generalized transduction")

    general_terms = [
        "phage therapy safety criteria temperate phage integrase virulence antibiotic resistance",
        "therapeutic bacteriophage genome safety transduction virulence resistance genes",
        "bacteriophage therapy exclusion criteria temperate lysogenic phages",
        "phage therapy quality safety requirements",
    ]

    for term in general_terms:
        add(f"shared safety: {term}", term, term)

    seen = set()
    unique = []

    for q in query_pairs:
        key = (q["europe_pmc_query"].lower(), q["pubmed_query"].lower())
        if key not in seen:
            unique.append(q)
            seen.add(key)

    return unique


# ============================================================
# Europe PMC
# ============================================================

def search_europe_pmc(query: str, page_size: int = 8):
    params = {
        "query": query,
        "format": "json",
        "pageSize": page_size,
        "resultType": "core",
        "sort": "relevance",
    }

    response = requests.get(
        EUROPE_PMC_SEARCH,
        params=params,
        timeout=30,
        headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()

    data = response.json()
    return data.get("resultList", {}).get("result", [])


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

def search_pubmed(query: str, retmax: int = 8):
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": retmax,
        "sort": "relevance",
    }

    response = requests.get(
        NCBI_ESEARCH,
        params=params,
        timeout=30,
        headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()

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

    response = requests.get(
        NCBI_EFETCH,
        params=params,
        timeout=40,
        headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()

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

        for id_node in article.findall(".//ArticleId"):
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
    pmids = search_pubmed(query, retmax=retmax)
    time.sleep(0.34)
    records = fetch_pubmed_records(pmids)
    return records


# ============================================================
# PDF helpers
# ============================================================

def pmc_pdf_url(pmcid: str):
    if not pmcid:
        return None

    pmcid = pmcid.strip()
    if not pmcid.upper().startswith("PMC"):
        pmcid = "PMC" + pmcid

    return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"


def query_unpaywall_for_pdf(doi: str):
    email = os.environ.get("UNPAYWALL_EMAIL")

    if not email or not doi:
        return None

    url = f"{UNPAYWALL_API}/{quote(doi)}"
    params = {"email": email}

    try:
        response = requests.get(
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
        response = requests.get(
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

    risk_terms = [
        "temperate", "lysogeny", "lysogenic", "lysogen", "integrase",
        "prophage", "repressor", "transduction", "generalized transduction",
        "horizontal gene transfer"
    ]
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
    amr_virulence_terms = [
        "antibiotic resistance", "antimicrobial resistance", "virulence gene",
        "virulence factor", "amr", "resistance gene"
    ]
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
            })


# Backward-compatible wrapper name from older versions.
def write_missing_csv(path: Path, records, include_relevance=True):
    write_records_csv(path, records)


# ============================================================
# Download logic
# ============================================================

def try_download_for_record(record: dict, raw_europe_pmc_record: dict | None, record_index: int):
    pdf_urls = []

    if raw_europe_pmc_record:
        pdf_urls.extend(extract_pdf_urls_from_europe_pmc(raw_europe_pmc_record))

    if record.get("pmcid"):
        pdf_urls.append(pmc_pdf_url(record["pmcid"]))

    if record.get("doi"):
        unpaywall_pdf = query_unpaywall_for_pdf(record["doi"])
        if unpaywall_pdf:
            pdf_urls.append(unpaywall_pdf)

    seen_urls = set()
    unique_pdf_urls = []

    for url in pdf_urls:
        if url and url not in seen_urls:
            unique_pdf_urls.append(url)
            seen_urls.add(url)

    downloaded = False
    download_attempts = []

    for pdf_url in unique_pdf_urls[:4]:
        pdf_name = f"{record_index:03d}_{safe_filename(record.get('title'))}.pdf"
        pdf_path = AUTO_DIR / "pdfs" / pdf_name

        ok, message = download_pdf(pdf_url, pdf_path)

        download_attempts.append({
            "url": pdf_url,
            "ok": ok,
            "message": message,
            "local_pdf_path": str(pdf_path) if ok else None
        })

        if ok:
            print(f"    PDF downloaded: {pdf_path.name}")
            downloaded = True
            record["local_pdf_path"] = str(pdf_path)
            break
        else:
            print(f"    PDF failed: {message}")

    record["download_attempts"] = download_attempts
    record["full_text_downloaded"] = downloaded

    return record


# ============================================================
# Main fetch logic
# ============================================================

def process_record(record, raw_record, sample, score_json, record_index, seen_keys, accepted_records, rejected_records, missing_full_text):
    key = (
        record.get("doi")
        or record.get("pmid")
        or record.get("pmcid")
        or record.get("title")
    )

    if not key or key in seen_keys:
        return record_index

    seen_keys.add(key)

    accepted, scope = accept_record(record, sample)
    record["evidence_scope"] = scope

    if not accepted:
        rejected_records.append(record)
        return record_index

    # First classify by abstract/title before trying PDF.
    record = classify_abstract_sufficiency(record, sample, score_json)

    print(
        f"  Accepted {record.get('database')} [{scope}] "
        f"[{record.get('abstract_sufficiency')}; pdf_required={record.get('pdf_required')}]: "
        f"{record.get('title')}"
    )

    record = try_download_for_record(
        record=record,
        raw_europe_pmc_record=raw_record,
        record_index=record_index
    )

    # Reclassify after automatic PDF download, because downloaded PDFs mean manual download is not needed.
    record = classify_abstract_sufficiency(record, sample, score_json)

    abstract_path = save_abstract(record, record_index)
    record["local_abstract_path"] = str(abstract_path)

    if "_raw_europe_pmc_record" in record:
        record.pop("_raw_europe_pmc_record", None)

    if not record.get("full_text_downloaded"):
        missing_full_text.append(record)

    accepted_records.append(record)
    return record_index + 1


def fetch_for_score(score_file: Path, max_results_per_query: int, reset: bool, top_missing: int):
    if reset:
        reset_current_dir()
    else:
        ensure_dirs()

    score_json = load_score(score_file)
    sample = score_json.get("sample", score_file.stem.replace("_score", "unknown"))

    query_pairs = build_queries(score_json)

    accepted_records = []
    rejected_records = []
    missing_full_text = []
    fetch_log = []

    seen_keys = set()
    record_index = 1

    print(f"\nSample: {sample}")
    print(f"Total query pairs: {len(query_pairs)}")

    for q in query_pairs:
        print(f"- {q['label']}")

    for query_obj in query_pairs:
        label = query_obj["label"]
        epmc_query = query_obj["europe_pmc_query"]
        pubmed_query = query_obj["pubmed_query"]

        print(f"\nSearching Europe PMC [{label}]: {epmc_query}")

        epmc_results = []
        try:
            epmc_results = search_europe_pmc(epmc_query, page_size=max_results_per_query)
            print(f"  Europe PMC results found: {len(epmc_results)}")
        except Exception as e:
            print(f"  Europe PMC search failed: {e}")
            fetch_log.append({
                "database": "Europe PMC",
                "query_label": label,
                "query": epmc_query,
                "status": "search_failed",
                "error": str(e)
            })

        fetch_log.append({
            "database": "Europe PMC",
            "query_label": label,
            "query": epmc_query,
            "status": "searched",
            "result_count": len(epmc_results)
        })

        time.sleep(0.3)

        for raw_record in epmc_results:
            record = normalize_europe_pmc_record(raw_record, label, epmc_query)
            record_index = process_record(
                record,
                raw_record,
                sample,
                score_json,
                record_index,
                seen_keys,
                accepted_records,
                rejected_records,
                missing_full_text
            )

        print(f"Searching PubMed [{label}]: {pubmed_query}")

        pubmed_records = []
        try:
            pubmed_records = pubmed_search_and_fetch(pubmed_query, retmax=max_results_per_query)
            print(f"  PubMed records found: {len(pubmed_records)}")
        except Exception as e:
            print(f"  PubMed search failed: {e}")
            fetch_log.append({
                "database": "PubMed",
                "query_label": label,
                "query": pubmed_query,
                "status": "search_failed",
                "error": str(e)
            })

        fetch_log.append({
            "database": "PubMed",
            "query_label": label,
            "query": pubmed_query,
            "status": "searched",
            "result_count": len(pubmed_records)
        })

        time.sleep(0.34)

        for record in pubmed_records:
            record["query_label"] = label
            record["query"] = pubmed_query

            record_index = process_record(
                record,
                None,
                sample,
                score_json,
                record_index,
                seen_keys,
                accepted_records,
                rejected_records,
                missing_full_text
            )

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

    metadata = {
        "sample": sample,
        "score_file": str(score_file),
        "query_pairs": query_pairs,
        "accepted_count": len(accepted_records),
        "rejected_count": len(rejected_records),
        "missing_full_text_count": len(missing_full_text),
        "abstract_sufficient_count": len(abstract_sufficient_records),
        "pdf_required_count": len(pdf_required_records),
        "pdf_required_top_count": len(pdf_required_top_records),
        "records": accepted_records,
        "abstract_sufficient_records": abstract_sufficient_records,
        "pdf_required_top_records": pdf_required_top_records,
        "pdf_required_all_records": pdf_required_records,
        "rejected_records_preview": rejected_records[:30],
        "fetch_log": fetch_log,
        "notes": {
            "abstract_sufficient_csv": "Relevant papers where abstract/title is enough for screening/context. No manual PDF needed at this stage.",
            "pdf_required_top_csv": "Only the top records where the PDF is truly useful/needed for detailed validation.",
            "missing_full_text_all_csv": "All accepted records without downloaded PDFs, for debugging/archive only."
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
    print(f"PDFs downloaded automatically: {sum(1 for r in accepted_records if r.get('full_text_downloaded'))}")
    print(f"Abstracts saved: {len(list((AUTO_DIR / 'abstracts').glob('*.txt')))}")
    print(f"Missing full text total: {len(missing_full_text)}")
    print(f"Abstract sufficient, no manual PDF needed: {len(abstract_sufficient_records)}")
    print(f"PDF required total: {len(pdf_required_records)}")
    print(f"Top PDF-required manual downloads: {len(pdf_required_top_records)}")
    print(f"Use this CSV for manual downloading: {pdf_required_top_csv}")
    print(f"Abstract-sufficient sources: {abstract_sufficient_csv}")
    print(f"All missing full text archived here: {missing_all_csv}")
    print(f"Backward-compatible top CSV: {missing_top_csv}")
    print(f"Metadata: {metadata_path}")
    print(f"Auto evidence folder: {AUTO_DIR}")
    print(f"Archived copy: {archive_sample_dir}")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch papers for a phage score report.")
    parser.add_argument("score_file", help="Path to score.json")
    parser.add_argument("--max-results", type=int, default=8)
    parser.add_argument("--top-missing", type=int, default=5)
    parser.add_argument("--no-reset", action="store_true")

    args = parser.parse_args()

    fetch_for_score(
        score_file=Path(args.score_file),
        max_results_per_query=args.max_results,
        reset=not args.no_reset,
        top_missing=args.top_missing,
    )
