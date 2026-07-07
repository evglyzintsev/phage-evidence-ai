import argparse
import json
import re
import hashlib
import requests
import fitz  # PyMuPDF
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime, timezone


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path.home() / "phage-evidence-ai"
REPORTS_DIR = BASE_DIR / "reports"
PAPERS_DIR = BASE_DIR / "papers"
AUTO_BASE_DIR = BASE_DIR / "papers_auto"
AUTO_CURRENT_DIR = AUTO_BASE_DIR / "current"
AUTO_ARCHIVE_DIR = AUTO_BASE_DIR / "archive"
OUTPUTS_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / "cache"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "mxbai-embed-large"
LLM_JUDGE_MODEL = "llama3.1:8b"
LLM_JUDGE_ENABLED = False
LLM_JUDGE_MAX_CANDIDATES = 4
VERIFY_METADATA_ONLINE = False

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 3
REBUILD_CACHE = False
CHUNK_CACHE_SCHEMA_VERSION = "2"


# ============================================================
# Helpers
# ============================================================

def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def read_text_file(path: Path) -> str:
    if not path or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def path_is_under(path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def get_score_value(obj):
    if isinstance(obj, dict):
        return obj.get("value")
    return obj


def get_host_value(host_evidence):
    if isinstance(host_evidence, dict):
        return host_evidence.get("value")
    return host_evidence


def clean_list(items):
    bad_phrases = [
        "no information is provided about",
        "provided text does not mention",
        "text does not directly address",
        "it is impossible to verify",
    ]

    cleaned = []
    seen = set()

    for item in items or []:
        if not item:
            continue

        text = str(item).strip()
        lower = text.lower()

        if any(bad in lower for bad in bad_phrases):
            continue

        if text not in seen:
            cleaned.append(text)
            seen.add(text)

    return cleaned


# ============================================================
# Ollama embeddings only
# ============================================================

def ollama_embed(text: str) -> np.ndarray:
    text = text[:12000]

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        embeddings = data.get("embeddings")
        if embeddings:
            return np.array(embeddings[0], dtype=np.float32)
    except Exception:
        pass

    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    if "embedding" not in data:
        raise ValueError(f"No embedding returned by Ollama: {data}")

    return np.array(data["embedding"], dtype=np.float32)


# ============================================================
# Report file loading
# ============================================================

def find_supporting_report_files(score_file: Path, sample: str):
    possible_prefixes = [
        sample,
        score_file.stem.replace("_score", ""),
        score_file.stem
    ]

    found = {
        "summary_txt": None,
        "functions_file": None
    }

    for prefix in possible_prefixes:
        txt = REPORTS_DIR / f"{prefix}_summary.txt"
        funcs = REPORTS_DIR / f"{prefix}_summary.functions"

        if txt.exists() and found["summary_txt"] is None:
            found["summary_txt"] = txt

        if funcs.exists() and found["functions_file"] is None:
            found["functions_file"] = funcs

    return found


# ============================================================
# Auto-evidence directory resolution
# ============================================================

def read_metadata_sample(folder: Path):
    """
    Read papers_auto/<folder>/metadata.json and return the sample name.
    Returns None if metadata is missing, invalid, or incomplete.
    """
    metadata_file = folder / "metadata.json"

    if not metadata_file.exists():
        return None

    try:
        data = json.loads(metadata_file.read_text(encoding="utf-8"))
        return data.get("sample")
    except Exception:
        return None


def sample_name_matches(a, b):
    """
    Conservative sample-name comparison.
    Allows safe_filename variants but avoids broad fuzzy matching.
    """
    if not a or not b:
        return False

    return safe_filename(str(a)).lower() == safe_filename(str(b)).lower()


def resolve_auto_evidence_dir(sample: str):
    """
    Prefer sample-specific archived evidence:

        papers_auto/archive/<sample>/

    Fallback to papers_auto/current/ only if its metadata.json confirms
    it belongs to the same sample.

    This prevents cross-phage contamination when users fetch several phages
    before running audits.
    """
    sample_safe = safe_filename(sample)

    archive_dir = AUTO_ARCHIVE_DIR / sample_safe
    archive_sample = read_metadata_sample(archive_dir)

    if archive_dir.exists() and sample_name_matches(archive_sample, sample):
        print(f"Using archived auto evidence: {archive_dir}")
        return archive_dir

    current_sample = read_metadata_sample(AUTO_CURRENT_DIR)

    if AUTO_CURRENT_DIR.exists() and sample_name_matches(current_sample, sample):
        print(f"Using current auto evidence: {AUTO_CURRENT_DIR}")
        return AUTO_CURRENT_DIR

    print(
        f"Warning: no matching auto evidence folder found for {sample}. "
        f"archive_sample={archive_sample}, current_sample={current_sample}. "
        "Audit will use manual papers only plus score.json."
    )

    return None


def iter_evidence_files_from_dirs(search_dirs):
    """
    Yield PDF/TXT evidence files from the given directories.

    Important behavior:
    - papers/ is scanned recursively, so manual PDFs can be placed in subfolders.
    - auto evidence folders are also scanned recursively, including fulltexts/.
    - hidden files and cache-like files are ignored.
    """
    seen = set()

    for folder in search_dirs:
        if folder is None or not folder.exists():
            continue

        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue

            if path.name.startswith("."):
                continue

            if path.suffix.lower() not in {".pdf", ".txt"}:
                continue

            key = str(path.resolve())
            if key in seen:
                continue

            seen.add(key)
            yield path


def classify_evidence_path(path: Path, auto_evidence_dir=None):
    """
    Convert a path into source_type/evidence_scope.
    This makes the audit distinguish real full text from abstract metadata.
    """
    suffix = path.suffix.lower()
    path_str = str(path)
    parts = {part.lower() for part in path.parts}

    if suffix == ".pdf":
        return "pdf_full_text", "manual_or_auto_pdf"

    if "fulltexts" in parts:
        return "retrieved_full_text", "auto_full_text"

    if "abstracts" in parts:
        return "abstract_or_metadata_text", None

    if str(PAPERS_DIR) in path_str:
        return "manual_text", "manual_text"

    return "abstract_or_metadata_text", None


# ============================================================
# Evidence files + cache
# ============================================================

def evidence_file_inventory(auto_evidence_dir=None, include_manual_papers=True):
    files = []
    search_dirs = []

    if include_manual_papers:
        search_dirs.append(PAPERS_DIR)

    if auto_evidence_dir is not None:
        # Scan the whole sample archive recursively, including pdfs/, abstracts/, and fulltexts/.
        search_dirs.append(auto_evidence_dir)

    for path in iter_evidence_files_from_dirs(search_dirs):
        stat = path.stat()
        source_type, evidence_scope = classify_evidence_path(path, auto_evidence_dir=auto_evidence_dir)
        files.append({
            "name": path.name,
            "path": str(path),
            "suffix": path.suffix.lower(),
            "source_type": source_type,
            "evidence_scope": evidence_scope,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns
        })

    return files


def make_cache_key(auto_evidence_dir=None, include_manual_papers=True):
    key_obj = {
        "auto_evidence_dir": str(auto_evidence_dir) if auto_evidence_dir else None,
        "evidence_file_inventory": evidence_file_inventory(
            auto_evidence_dir=auto_evidence_dir,
            include_manual_papers=include_manual_papers
        ),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embed_model": EMBED_MODEL,
        "chunk_cache_schema_version": CHUNK_CACHE_SCHEMA_VERSION
    }
    raw = json.dumps(key_obj, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    pages = []

    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)

    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if len(chunk.strip()) > 100:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def infer_evidence_scope(text: str):
    lower = text.lower()

    if "evidence scope: sample_specific" in lower:
        return "sample_specific"

    if "evidence scope: shared_general" in lower:
        return "shared_general"

    return "unknown"


def load_or_build_evidence_chunks(auto_evidence_dir=None, include_manual_papers=True):
    cache_key = make_cache_key(
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers
    )
    chunk_cache_file = CACHE_DIR / f"evidence_chunks_{cache_key}.json"

    if not REBUILD_CACHE and chunk_cache_file.exists():
        print("Using cached evidence chunks.")
        return json.loads(chunk_cache_file.read_text(encoding="utf-8"))

    search_dirs = []

    if include_manual_papers:
        search_dirs.append(PAPERS_DIR)

    if auto_evidence_dir is not None:
        # Scan the whole archive recursively: pdfs/, abstracts/, fulltexts/.
        search_dirs.append(auto_evidence_dir)

    evidence_files = list(iter_evidence_files_from_dirs(search_dirs))

    if not evidence_files:
        print("No PDFs, full-text TXT/XML exports, or abstracts found. Audit will rely only on score.json.")
        return []

    print(f"Evidence files loaded for chunking: {len(evidence_files)}")
    if include_manual_papers and PAPERS_DIR.exists():
        manual_count = sum(1 for p in evidence_files if path_is_under(p, PAPERS_DIR))
        print(f"Manual papers/text files detected under {PAPERS_DIR}: {manual_count}")
    if auto_evidence_dir:
        auto_count = sum(1 for p in evidence_files if path_is_under(p, auto_evidence_dir))
        print(f"Auto evidence files detected under {auto_evidence_dir}: {auto_count}")

    all_chunks = []

    for path in evidence_files:
        source_type, path_scope = classify_evidence_path(path, auto_evidence_dir=auto_evidence_dir)

        if path.suffix.lower() == ".pdf":
            print(f"Reading PDF: {path}")
            text = extract_pdf_text(path)
            evidence_scope = path_scope
        else:
            print(f"Reading text evidence: {path}")
            text = read_text_file(path)
            evidence_scope = path_scope or infer_evidence_scope(text)

        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source_type": source_type,
                "source": path.name,
                "source_path": str(path),
                "chunk_id": i,
                "citation": f"{path.name} | chunk {i}",
                "evidence_scope": evidence_scope,
                "auto_evidence_dir": str(auto_evidence_dir) if auto_evidence_dir else None,
                "text": chunk
            })

    chunk_cache_file.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Saved evidence chunk cache.")
    return all_chunks


def build_or_load_index(chunks, auto_evidence_dir=None, include_manual_papers=True):
    if not chunks:
        return None

    cache_key = make_cache_key(
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers
    )
    embed_cache_file = CACHE_DIR / f"evidence_embeddings_{cache_key}.npz"

    if not REBUILD_CACHE and embed_cache_file.exists():
        print("Using cached evidence embeddings.")
        data = np.load(embed_cache_file)
        return data["embeddings"]

    print("Embedding evidence chunks...")
    vectors = []

    for chunk in tqdm(chunks):
        emb = ollama_embed(chunk["text"])
        vectors.append(emb)

    matrix = np.vstack(vectors)
    np.savez_compressed(embed_cache_file, embeddings=matrix)

    print("Saved embedding cache.")
    return matrix


def cosine_similarity(query_vector, matrix):
    query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return np.dot(matrix_norm, query_norm)


def retrieve_evidence(claim_text, chunks, matrix, top_k=TOP_K):
    if matrix is None or not chunks:
        return []

    claim_emb = ollama_embed(claim_text)
    scores = cosine_similarity(claim_emb, matrix)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "similarity": float(scores[idx]),
            "source_type": chunks[idx]["source_type"],
            "source": chunks[idx]["source"],
            "chunk_id": chunks[idx]["chunk_id"],
            "citation": chunks[idx]["citation"],
            "evidence_scope": chunks[idx].get("evidence_scope", "unknown"),
            "text": chunks[idx]["text"]
        })

    return results


# ============================================================
# Evidence status
# ============================================================

def evidence_status_from_chunks(chunks):
    full_text_types = {"pdf_full_text", "retrieved_full_text", "manual_text"}

    pdfs = sorted({c["source"] for c in chunks if c["source_type"] == "pdf_full_text"})
    retrieved_fulltexts = sorted({c["source"] for c in chunks if c["source_type"] == "retrieved_full_text"})
    manual_texts = sorted({c["source"] for c in chunks if c["source_type"] == "manual_text"})
    abstracts = sorted({c["source"] for c in chunks if c["source_type"] == "abstract_or_metadata_text"})

    sample_specific_abstracts = sorted({
        c["source"] for c in chunks
        if c["source_type"] == "abstract_or_metadata_text"
        and c.get("evidence_scope") == "sample_specific"
    })

    shared_general_abstracts = sorted({
        c["source"] for c in chunks
        if c["source_type"] == "abstract_or_metadata_text"
        and c.get("evidence_scope") == "shared_general"
    })

    full_text_sources = sorted({
        c["source"] for c in chunks
        if c.get("source_type") in full_text_types
    })

    manual_sources = sorted({
        c["source"] for c in chunks
        if path_is_under(c.get("source_path", ""), PAPERS_DIR)
    })

    auto_sources = sorted({
        c["source"] for c in chunks
        if c.get("auto_evidence_dir")
    })

    return {
        "full_text_pdf_count": len(pdfs),
        "retrieved_full_text_count": len(retrieved_fulltexts),
        "manual_text_count": len(manual_texts),
        "total_full_text_source_count": len(full_text_sources),
        "abstract_text_count": len(abstracts),
        "sample_specific_abstract_count": len(sample_specific_abstracts),
        "shared_general_abstract_count": len(shared_general_abstracts),
        "manual_evidence_source_count": len(manual_sources),
        "auto_evidence_source_count": len(auto_sources),
        "full_text_pdfs": pdfs,
        "retrieved_fulltexts": retrieved_fulltexts,
        "manual_texts": manual_texts,
        "abstract_texts": abstracts,
        "sample_specific_abstracts": sample_specific_abstracts,
        "shared_general_abstracts": shared_general_abstracts,
        "manual_evidence_sources": manual_sources,
        "auto_evidence_sources": auto_sources,
    }


# ============================================================
# Score audit + paper-vs-JSON consistency
# ============================================================

def normalize_for_search(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def phrase_in_text(phrase: str, text: str) -> bool:
    phrase = normalize_for_search(phrase)
    text = normalize_for_search(text)

    if not phrase or not text:
        return False

    if len(phrase) <= 3 and phrase.isalnum():
        return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None

    return phrase in text


def chunk_excerpt(text: str, words: int = 55) -> str:
    return " ".join(str(text or "").split()[:words])


def compact_text(text: str, limit: int = 220) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 3)] + "..."


def parse_evidence_header(text: str) -> dict:
    """
    Parse the small metadata header written by fetch_papers.py.
    Missing or imperfect metadata is common, so this returns best-effort fields.
    """
    metadata = {}
    raw_text = str(text or "")
    lines = raw_text.splitlines()[:40]

    for line in lines:
        if not line.strip():
            continue
        if line.strip().lower() in {"abstract:", "full text:", "body:"}:
            break
        if ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = normalize_for_search(key).replace(" ", "_")
        value = value.strip()

        if key:
            metadata[key] = value

    if len(metadata) <= 1:
        collapsed = " ".join(raw_text.split())
        keys = [
            "Evidence scope", "Full text source", "Database", "Title", "Journal",
            "Year", "DOI", "PMID", "PMCID", "Source", "Query label", "Query",
            "Claim roles", "Abstract sufficiency", "PDF required", "PDF reason",
            "Abstract",
        ]
        key_pattern = "|".join(re.escape(k) for k in keys)
        matches = list(re.finditer(rf"({key_pattern}):", collapsed, flags=re.IGNORECASE))

        parsed = {}
        for idx, match in enumerate(matches):
            key = normalize_for_search(match.group(1)).replace(" ", "_")
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(collapsed)
            value = collapsed[start:end].strip()
            if key and value:
                parsed[key] = value

        if parsed:
            metadata = parsed

    return metadata


def evidence_search_text(chunk: dict) -> str:
    metadata = parse_evidence_header(chunk.get("text", ""))
    fields = [
        chunk.get("source", ""),
        chunk.get("source_path", ""),
        metadata.get("title", ""),
        metadata.get("journal", ""),
        metadata.get("abstract", ""),
        metadata.get("query_label", ""),
        metadata.get("query", ""),
        chunk.get("text", ""),
    ]
    return " ".join(str(x or "") for x in fields)


def evidence_content_text(chunk: dict, metadata: dict = None) -> str:
    metadata = metadata or parse_evidence_header(chunk.get("text", ""))

    if metadata:
        fields = [
            metadata.get("title", ""),
            metadata.get("journal", ""),
            metadata.get("abstract", ""),
            evidence_body_text(chunk.get("text", "")),
        ]
        return " ".join(str(x or "") for x in fields)

    return str(chunk.get("text", "") or "")


def evidence_body_text(text: str) -> str:
    raw_text = str(text or "")
    markers = ["\nAbstract:", "\nFull text:", "\nBody:", "\nText:"]
    starts = [raw_text.lower().find(marker.lower()) for marker in markers]
    starts = [idx for idx in starts if idx >= 0]

    if not starts:
        flattened_marker = re.search(r"\b(Abstract|Full text|Body|Text):\s*", raw_text, flags=re.IGNORECASE)
        if flattened_marker:
            return raw_text[flattened_marker.end():].strip()
        return raw_text

    start = min(starts)
    body = raw_text[start:]
    body = re.sub(r"^\s*(Abstract|Full text|Body|Text):\s*", "", body, flags=re.IGNORECASE)
    return body.strip()


def phage_match_profile(sample: str) -> dict:
    sample = str(sample or "").strip()
    lower = sample.lower()

    aliases = sample_terms_for_matching(sample) if "sample_terms_for_matching" in globals() else [
        sample,
        f"phage {sample}",
        f"bacteriophage {sample}",
    ]

    phage_context_terms = [
        "phage", "bacteriophage", "coliphage", "salmonella", "escherichia",
        "e. coli", "enterobacteria", "capsid", "tailspike", "host range",
        "lysis", "lysogeny", "prophage", "transduction", "integrase",
        "repressor", "genome", "virion", "plaque",
    ]
    related_terms = [f"{sample}-like", f"{sample} like", f"{sample}/", f"{sample}-"]
    negative_terms = []

    known = {
        "p22": {
            "phage_context_terms": [
                "phage", "bacteriophage", "salmonella", "salmonella typhimurium",
                "tailspike", "lysogeny", "prophage", "transduction",
                "integrase", "repressor", "capsid", "virion",
            ],
            "negative_terms": [
                "african swine fever", "tax1bp1", "jak-stat", "asfv p22",
                "viral protein p22",
            ],
        },
        "t3": {
            "phage_context_terms": [
                "phage", "bacteriophage", "coliphage", "escherichia",
                "e. coli", "capsid", "lysis", "host range", "tail fiber",
                "samase", "dna packaging",
            ],
            "negative_terms": [
                "thyroid", "triiodothyronine", "low t3 syndrome",
                "t3-induced osteogenesis", "gper1", "glycolysis in osteoblast",
                "osteoblast", "osteogenesis", "t3ss", "type iii secretion",
                "p. aeruginosa review", "pseudomonas aeruginosa review",
            ],
        },
        "t7": {
            "phage_context_terms": [
                "phage", "bacteriophage", "coliphage", "escherichia",
                "e. coli", "capsid", "lysis", "host range", "rna polymerase",
                "dna packaging",
            ],
            "negative_terms": [
                "t7 promoter system", "t7 expression system", "t7 rna polymerase promoter",
            ],
        },
    }

    if lower in known:
        phage_context_terms = known[lower]["phage_context_terms"]
        negative_terms = known[lower]["negative_terms"]

    return {
        "aliases": aliases,
        "phage_context_terms": phage_context_terms,
        "related_terms": related_terms,
        "negative_terms": negative_terms,
    }


def assess_metadata_consistency(chunk: dict, sample: str, metadata: dict, search_text: str) -> list:
    warnings = []
    title = metadata.get("title", "")
    query = " ".join([metadata.get("query_label", ""), metadata.get("query", "")])
    doi = metadata.get("doi")
    pmid = metadata.get("pmid")
    pmcid = metadata.get("pmcid")
    profile = phage_match_profile(sample)

    query_mentions_sample = any(phrase_in_text(alias, query) for alias in profile["aliases"])
    title_mentions_sample = any(phrase_in_text(alias, title) for alias in profile["aliases"])
    title_has_related = any(phrase_in_text(term, title) for term in profile["related_terms"])

    if query_mentions_sample and title and not title_mentions_sample and not title_has_related:
        warnings.append("query_title_target_mismatch")
        warnings.append("query_only_sample_match")

    if doi and doi != "None" and not normalize_for_search(doi).startswith("10."):
        warnings.append("doi_format_suspicious")

    if pmid and pmid != "None" and not re.fullmatch(r"\d+", str(pmid).strip()):
        warnings.append("pmid_format_suspicious")

    if pmcid and pmcid != "None" and not re.fullmatch(r"PMC?\d+|\d+", str(pmcid).strip(), flags=re.IGNORECASE):
        warnings.append("pmcid_format_suspicious")

    if any(phrase_in_text(term, search_text) for term in profile["negative_terms"]):
        warnings.append("known_non_target_context")

    return warnings


def target_context_present(text: str, sample: str) -> bool:
    profile = phage_match_profile(sample)
    normalized = normalize_for_search(text)
    alias_hit = any(phrase_in_text(alias, normalized) for alias in profile["aliases"])
    context_hit = any(phrase_in_text(term, normalized) for term in profile["phage_context_terms"])
    return alias_hit and context_hit


def detect_content_header_mismatch(chunk: dict, sample: str, metadata: dict = None) -> list:
    """
    Detect cases where retrieval metadata mentions the target, but the actual
    title/abstract/body does not cleanly support that target or topic.
    """
    metadata = metadata or parse_evidence_header(chunk.get("text", ""))
    profile = phage_match_profile(sample)
    title = metadata.get("title", "")
    abstract = metadata.get("abstract", "")
    query = " ".join([metadata.get("query_label", ""), metadata.get("query", "")])
    source = " ".join([chunk.get("source", ""), chunk.get("source_path", "")])
    body = evidence_body_text(chunk.get("text", ""))

    title_abstract_body = " ".join([title, abstract, body])
    actual = normalize_for_search(title_abstract_body)
    body_norm = normalize_for_search(body)
    header_or_source = normalize_for_search(" ".join([query, source]))

    actual_alias_hit = any(phrase_in_text(alias, actual) for alias in profile["aliases"])
    actual_context_hit = any(phrase_in_text(term, actual) for term in profile["phage_context_terms"])
    header_alias_hit = any(phrase_in_text(alias, header_or_source) for alias in profile["aliases"])
    source_alias_hit = any(phrase_in_text(alias, source) for alias in profile["aliases"])

    warnings = []

    if header_alias_hit and not actual_alias_hit:
        warnings.append("query_only_sample_match")

    if source_alias_hit and not actual_alias_hit:
        warnings.append("source_filename_only_sample_match")

    if actual_alias_hit and not actual_context_hit:
        warnings.append("body_lacks_target_phage")

    reference_markers = [
        "references", "bibliography", "doi:", "pubmed", "et al.", "journal of",
        "copyright", "all rights reserved",
    ]
    citation_hits = sum(1 for marker in reference_markers if marker in body_norm)
    if citation_hits >= 3 and not target_context_present(body[:2500], sample):
        warnings.append("reference_list_or_citation_contamination")
        warnings.append("likely_reference_or_background_contamination")

    unrelated_title_like = [
        "thyroid hormone", "t3-induced osteogenesis", "gper1 contributes",
        "glycolysis in osteoblast", "type iii secretion", "t3ss",
        "dalbavancin for treatment", "intensive care and emergency medicine",
        "covid-19", "antitumor immune response",
        "challenge of efflux-mediated antibiotic resistance",
        "efflux-mediated antibiotic resistance in gram-negative bacteria",
    ]
    if any(phrase in body_norm for phrase in unrelated_title_like) and not target_context_present(body[:2500], sample):
        warnings.append("title_body_topic_mismatch")

    if normalize_for_search(sample) == "t3":
        t3_negative = [
            "thyroid", "triiodothyronine", "t3-induced osteogenesis", "gper1",
            "glycolysis in osteoblast", "osteoblast", "osteogenesis",
            "t3ss", "type iii secretion", "p. aeruginosa review",
            "pseudomonas aeruginosa review",
        ]
        has_non_phage_t3 = any(phrase in body_norm or phrase in actual for phrase in t3_negative)
        clear_phage_t3 = any(
            phrase_in_text(term, actual)
            for term in [
                "bacteriophage t3", "phage t3", "coliphage t3",
                "escherichia coli phage t3", "phage t3 and t7",
            ]
        )
        if "unrelated to bacteriophage t3" in actual or "not about bacteriophage t3" in actual:
            clear_phage_t3 = False
        if has_non_phage_t3 and not clear_phage_t3:
            warnings.append("non_phage_T3_context")

    if not actual_alias_hit and not actual_context_hit:
        warnings.append("body_lacks_target_phage")

    return sorted(set(warnings))


def assess_evidence_quality(chunk: dict, sample: str, claim_type: str = None) -> dict:
    """
    Classify one chunk before it can support a phage-specific claim.

    The tier is intentionally separate from the claim verdict:
    direct_sample can support sample claims; related/general/weak context can
    inform the audit but should not inflate sample-specific literature confidence.
    """
    metadata = parse_evidence_header(chunk.get("text", ""))
    search_text = evidence_search_text(chunk)
    content_text = evidence_content_text(chunk, metadata=metadata)
    normalized = normalize_for_search(content_text)
    full_normalized = normalize_for_search(search_text)
    title = metadata.get("title", "")
    scope = chunk.get("evidence_scope") or metadata.get("evidence_scope") or "unknown"
    source = chunk.get("source", "")
    profile = phage_match_profile(sample)

    alias_hit = any(phrase_in_text(alias, normalized) for alias in profile["aliases"])
    title_alias_hit = any(phrase_in_text(alias, title) for alias in profile["aliases"])
    context_hit = any(phrase_in_text(term, normalized) for term in profile["phage_context_terms"])
    title_context_hit = any(phrase_in_text(term, title) for term in profile["phage_context_terms"])
    related_hit = any(phrase_in_text(term, normalized) for term in profile["related_terms"])
    source_alias_hit = any(phrase_in_text(alias, source) for alias in profile["aliases"])
    query_or_header_alias_hit = any(phrase_in_text(alias, full_normalized) for alias in profile["aliases"])
    related_language_hit = any(phrase_in_text(term, normalized) for term in [
        "similarity to", "similar to", "related to", "relative of", "derived from",
        "p22-like", "t3-like", "t7-like", "lambda-like",
    ])
    general_hit = any(phrase_in_text(term, normalized) for term in [
        "phage therapy", "bacteriophage therapy", "quality and safety",
        "safety requirements", "therapeutic bacteriophage",
    ])

    metadata_warnings = assess_metadata_consistency(chunk, sample, metadata, search_text)
    metadata_warnings.extend(detect_content_header_mismatch(chunk, sample, metadata=metadata))
    metadata_warnings = sorted(set(metadata_warnings))
    downgrade_reasons = []

    hard_mismatch_warnings = {
        "known_non_target_context",
        "non_phage_T3_context",
        "query_only_sample_match",
        "source_filename_only_sample_match",
    }
    contamination_warnings = {
        "title_body_topic_mismatch",
        "reference_list_or_citation_contamination",
        "likely_reference_or_background_contamination",
        "body_lacks_target_phage",
    }

    if hard_mismatch_warnings & set(metadata_warnings):
        tier = "not_relevant"
        downgrade_reasons.append("known non-target or query-only biological context")
    elif related_language_hit and alias_hit:
        tier = "related_context"
        downgrade_reasons.append("paper discusses similarity/relationship to the target phage")
    elif (title_alias_hit and title_context_hit) or (source_alias_hit and alias_hit and context_hit):
        tier = "direct_sample"
    elif related_hit and context_hit:
        tier = "related_context"
        downgrade_reasons.append("related phage/context rather than exact target evidence")
    elif general_hit or scope == "shared_general":
        tier = "general_context"
        downgrade_reasons.append("general background evidence")
    elif alias_hit or source_alias_hit or (scope == "sample_specific" and query_or_header_alias_hit):
        tier = "weak_context"
        downgrade_reasons.append("sample mention without strong title/abstract phage context")
    else:
        tier = "not_relevant"
        downgrade_reasons.append("target phage not evident in title/abstract/chunk")

    if contamination_warnings & set(metadata_warnings):
        if tier == "direct_sample":
            tier = "weak_context"
            downgrade_reasons.append("content/header mismatch downgraded direct evidence")
        elif tier == "related_context":
            tier = "weak_context"
            downgrade_reasons.append("content/header mismatch downgraded related evidence")
    elif metadata_warnings and tier in {"direct_sample", "related_context"}:
        tier = "weak_context"
        downgrade_reasons.append("metadata consistency warning downgraded evidence")

    quality_rank = {
        "direct_sample": 4,
        "related_context": 3,
        "general_context": 2,
        "weak_context": 1,
        "not_relevant": 0,
    }[tier]

    return {
        "quality_tier": tier,
        "quality_rank": quality_rank,
        "metadata": metadata,
        "metadata_warnings": metadata_warnings,
        "downgrade_reasons": downgrade_reasons,
        "has_target_alias": alias_hit,
        "has_phage_context": context_hit,
    }


def evidence_is_paper_like(ev: dict) -> bool:
    """
    Evidence that came from a real paper source or manually supplied text.
    This intentionally excludes score.json pipeline evidence.
    """
    return ev.get("source_type") in {
        "pdf_full_text",
        "retrieved_full_text",
        "manual_text",
        "abstract_or_metadata_text",
    }


def source_to_evidence_type(ev: dict) -> str:
    source_type = ev.get("source_type")
    if source_type in {
        "pdf_full_text",
        "retrieved_full_text",
        "manual_text",
        "abstract_or_metadata_text",
    }:
        return source_type
    return source_type or "retrieved_evidence"


def find_keyword_matches(
    chunks,
    include_any=None,
    include_all=None,
    exclude_any=None,
    limit=3,
    sample=None,
    claim_type=None,
    min_quality_rank=None,
):
    """
    Lightweight literature matcher. It deliberately avoids LLM calls:
    - include_any: at least one of these terms must appear.
    - include_all: every term/group must appear. A group can be a list meaning OR inside the group.
    - exclude_any: reject chunks with these terms.
    """
    include_any = [normalize_for_search(x) for x in (include_any or [])]
    exclude_any = [normalize_for_search(x) for x in (exclude_any or [])]
    include_all = include_all or []

    matches = []

    for chunk in chunks or []:
        if not evidence_is_paper_like(chunk):
            continue

        text = normalize_for_search(chunk.get("text"))

        if exclude_any and any(term in text for term in exclude_any):
            continue

        if include_any and not any(term in text for term in include_any):
            continue

        all_ok = True
        for requirement in include_all:
            if isinstance(requirement, (list, tuple, set)):
                terms = [normalize_for_search(x) for x in requirement]
                if not any(term in text for term in terms):
                    all_ok = False
                    break
            else:
                if normalize_for_search(requirement) not in text:
                    all_ok = False
                    break

        if not all_ok:
            continue

        score = 0
        scope = chunk.get("evidence_scope")
        source_type = chunk.get("source_type")

        if scope == "sample_specific":
            score += 20
        elif scope == "manual_or_auto_pdf":
            score += 15
        elif scope == "shared_general":
            score += 8

        if source_type in {"pdf_full_text", "retrieved_full_text", "manual_text"}:
            score += 12
        elif source_type == "abstract_or_metadata_text":
            score += 4

        for term in include_any:
            if term in text:
                score += 2

        quality = None
        if sample:
            quality = assess_evidence_quality(chunk, sample, claim_type=claim_type)
            score += quality["quality_rank"] * 10

            if min_quality_rank is not None and quality["quality_rank"] < min_quality_rank:
                continue

        item = {
            "source": chunk.get("source"),
            "source_path": chunk.get("source_path"),
            "auto_evidence_dir": chunk.get("auto_evidence_dir"),
            "source_type": source_type,
            "evidence_scope": scope or "unknown",
            "citation": chunk.get("citation"),
            "chunk_id": chunk.get("chunk_id"),
            "match_score": score,
            "excerpt": chunk_excerpt(chunk.get("text")),
            "text": chunk.get("text", ""),
        }

        if quality:
            item.update({
                "evidence_quality": quality["quality_tier"],
                "quality_rank": quality["quality_rank"],
                "metadata": quality["metadata"],
                "metadata_warnings": quality["metadata_warnings"],
                "downgrade_reasons": quality["downgrade_reasons"],
            })

        matches.append(item)

    matches.sort(key=lambda x: (x.get("quality_rank", 0), x.get("match_score", 0)), reverse=True)
    return matches[:limit]


def filter_sample_scoped_matches(matches, sample: str):
    """
    Keep matches that are genuinely scoped to this sample.

    This prevents general PDFs or unrelated manual papers from becoming false
    sample-specific contradictions just because the phage name appears in a
    reference list or background sentence.
    """
    sample_key = normalize_for_search(sample)
    sample_token = re.sub(r"[^a-z0-9]+", "", sample_key)
    kept = []

    for match in matches or []:
        if match.get("evidence_quality") == "not_relevant":
            continue

        if match.get("evidence_quality") in {"direct_sample", "related_context"}:
            kept.append(match)
            continue

        scope = match.get("evidence_scope")
        source = normalize_for_search(match.get("source"))
        source_token = re.sub(r"[^a-z0-9]+", "", source)
        source_path = normalize_for_search(match.get("source_path"))

        if scope == "sample_specific" and match.get("evidence_quality") != "not_relevant":
            kept.append(match)
            continue

        if sample_token and sample_token in source_token:
            kept.append(match)
            continue

        if f"/archive/{sample_key.lower()}/" in source_path:
            kept.append(match)
            continue

    return kept


def recompute_genomic_safety_from_raw(raw: dict):
    """
    Conservative recomputation of the current heuristic genomic safety score.
    This does NOT replace score.json. It only checks whether the reported score
    is plausible under the known penalty scheme used in this prototype.

    Known inferred penalties:
    - integrase: -0.30
    - lysogeny/repressor marker: -0.25
    - recombinase: -0.15
    - transposase: -0.10
    - AMR: -0.35
    - virulence: -0.35
    """
    if not isinstance(raw, dict):
        return None, ["raw_fields missing"]

    penalties = {
        "integrase": 0.30,
        "lysogeny": 0.25,
        "recombinase": 0.15,
        "transposase": 0.10,
        "amr": 0.35,
        "virulence": 0.35,
    }

    score = 1.0
    reasons = []

    for key, penalty in penalties.items():
        if raw.get(key) is True:
            score -= penalty
            reasons.append(f"{key} (-{penalty:.2f})")

    return round(max(0.0, min(1.0, score)), 3), reasons


def infer_literature_consistency(score_json: dict, chunks):
    """
    Compares available paper/abstract/full-text chunks to the main score.json assumptions.
    It does not claim validation from vague papers; it classifies consistency.
    """
    sample = score_json.get("sample", "unknown_sample")
    raw = score_json.get("raw_fields", {})

    evidence_status = evidence_status_from_chunks(chunks)
    if (
        evidence_status.get("total_full_text_source_count", 0) == 0
        and evidence_status.get("abstract_text_count", 0) == 0
    ):
        return {
            "status": "missing",
            "summary": "No full-text sources or abstracts were loaded, so literature consistency could not be checked.",
            "supporting_risk_evidence": [],
            "contradicting_evidence": [],
            "notes": [],
        }

    notes = []
    supporting_risk = []
    contradicting = []

    sample_terms = [sample, f"phage {sample}", f"bacteriophage {sample}"]
    lifestyle_terms = ["integrase", "lysogeny", "lysogenic", "temperate", "prophage", "repressor"]
    transduction_terms = ["transduction", "generalized transduction", "horizontal gene transfer"]

    lifestyle_matches = find_keyword_matches(
        chunks,
        include_any=lifestyle_terms + transduction_terms,
        include_all=[sample_terms],
        limit=4,
    )

    general_safety_matches = find_keyword_matches(
        chunks,
        include_any=["temperate", "lysogenic", "integrase", "transduction", "virulence", "antibiotic resistance"],
        include_all=[["phage therapy", "bacteriophage therapy", "therapeutic bacteriophage", "safety"]],
        limit=3,
    )

    has_lifestyle_marker = any(raw.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase"])

    if has_lifestyle_marker:
        if lifestyle_matches:
            supporting_risk.extend(lifestyle_matches)
            notes.append(
                "Literature mentions lifestyle/transduction-related terms for this sample; this supports the reason for caution, not therapeutic priority."
            )
            status = "supports_risk_penalty"
        elif general_safety_matches:
            supporting_risk.extend(general_safety_matches[:2])
            notes.append(
                "General phage-safety literature supports caution around temperate/transducing phages, but sample-specific support was not found."
            )
            status = "partially_supported"
        else:
            notes.append(
                "Pipeline reports temperate/lifestyle markers, but loaded literature did not directly address them."
            )
            status = "not_addressed"
    else:
        if lifestyle_matches:
            contradicting.extend(lifestyle_matches)
            notes.append(
                "Pipeline reports no lifestyle markers, but loaded literature appears to mention lifestyle/transduction terms for this sample. Manual review is required."
            )
            status = "contradicted"
        else:
            notes.append(
                "Loaded literature did not contradict the pipeline lifestyle-marker interpretation."
            )
            status = "not_contradicted"

    return {
        "status": status,
        "summary": " ".join(notes),
        "supporting_risk_evidence": supporting_risk,
        "contradicting_evidence": contradicting,
        "notes": notes,
    }


def audit_score_reliability(score_json: dict, chunks, claim_results):
    raw = score_json.get("raw_fields", {})
    reported = get_score_value(score_json.get("genomic_safety_score"))
    recomputed, penalty_reasons = recompute_genomic_safety_from_raw(raw)

    required_inputs = ["integrase", "lysogeny", "recombinase", "transposase", "amr", "virulence"]
    missing_inputs = [key for key in required_inputs if key not in raw]

    if recomputed is None or reported is None:
        arithmetic_status = "cannot_recompute"
    elif abs(float(reported) - float(recomputed)) <= 0.011:
        arithmetic_status = "verified"
    else:
        arithmetic_status = "mismatch"

    if missing_inputs:
        input_status = "missing_inputs"
    elif arithmetic_status == "mismatch":
        input_status = "questionable_inputs"
    else:
        input_status = "supported_by_pipeline"

    literature_consistency_details = infer_literature_consistency(score_json, chunks)
    claim_consistency_statuses = [
        c.get("paper_json_consistency", {}).get("status") or c.get("literature_consistency")
        for c in claim_results
    ]
    route_totals = {route: 0 for route in PAPER_JSON_ROUTES}
    clean_direct_safety_routes = 0
    for claim in claim_results:
        routes = claim.get("paper_json_consistency", {}).get("routes", {})
        for route, count in routes.items():
            route_totals[route] = route_totals.get(route, 0) + count
        if claim.get("claim_type") in {"lifestyle_safety", "amr_virulence", "host_evidence", "therapeutic_interpretation"}:
            for ev in claim.get("paper_json_consistency", {}).get("evidence", []):
                if (
                    ev.get("claim_support_quality") == "direct_support"
                    and ev.get("paper_json_route") == "supports_score_claim"
                    and not ev.get("metadata_warnings")
                ):
                    clean_direct_safety_routes += 1

    has_hard_risk_marker = any(raw.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase", "amr", "virulence"])

    if route_totals.get("contradicts_score_claim", 0) or route_totals.get("weakens_score_claim", 0) or any(status == "contradicts" for status in claim_consistency_statuses):
        score_literature_consistency = "contradicted"
    elif clean_direct_safety_routes > 0:
        score_literature_consistency = "supported"
    elif has_hard_risk_marker and route_totals.get("supports_risk_penalty", 0):
        score_literature_consistency = "supported"
    elif route_totals.get("partially_supports_score_claim", 0) or route_totals.get("requires_full_text_for_score_claim", 0):
        score_literature_consistency = "partially_supported"
    elif (
        route_totals.get("supports_context_only", 0)
        or route_totals.get("supports_therapeutic_context_only", 0)
        or any(status in {"general_context", "weak_context", "related_context", "does_not_address"} for status in claim_consistency_statuses)
    ):
        score_literature_consistency = "not_contradicted" if reported is not None and reported >= 0.75 else "context_only"
    elif any(status in {"general_context", "weak_context"} for status in claim_consistency_statuses):
        score_literature_consistency = "context_only"
    elif any(status == "missing" for status in claim_consistency_statuses):
        score_literature_consistency = "missing"
    else:
        score_literature_consistency = "missing"

    if reported == 1.0:
        score_interpretation = (
            "The reported genomic safety score is the pipeline maximum: no penalty-triggering markers were detected "
            "under the current score fields. This does not prove biological safety or therapeutic readiness."
        )
    elif penalty_reasons:
        score_interpretation = (
            "The reported genomic safety score reflects penalties from detected risk markers: "
            + "; ".join(penalty_reasons)
            + "."
        )
    else:
        score_interpretation = (
            "The reported genomic safety score could not be fully explained by the known penalty checks."
        )

    if score_literature_consistency == "contradicted":
        reliability_label = "needs_manual_review"
    elif arithmetic_status == "verified" and input_status == "supported_by_pipeline":
        reliability_label = "internally_verified"
    elif arithmetic_status == "mismatch":
        reliability_label = "score_mismatch"
    else:
        reliability_label = "partial"

    therapeutic_verdict = next(
        (
            c.get("verdict")
            for c in claim_results
            if c.get("claim_type") == "therapeutic_interpretation"
        ),
        "unknown",
    )

    score_reliability = {
        "reported_score": reported,
        "recomputed_score": recomputed,
        "score_arithmetic_status": arithmetic_status,
        "input_support_status": input_status,
        "literature_consistency": score_literature_consistency,
        "interpretation": score_interpretation,
        "penalty_reasons": penalty_reasons,
        "missing_inputs": missing_inputs,
        "paper_json_route_counts": route_totals,
    }

    return {
        "reported_scores": {
            "genomic_safety_score": reported,
            "phage_quality_score": score_json.get("phage_quality_score"),
            "safety_gate": score_json.get("safety_gate"),
        },
        "score_reliability": score_reliability,
        "score_audit": {
            "reported_genomic_safety_score": reported,
            "recomputed_genomic_safety_score": recomputed,
            "penalty_reasons": penalty_reasons,
            "arithmetic_status": arithmetic_status,
            "score_arithmetic_status": arithmetic_status,
            "pipeline_input_status": input_status,
            "input_support_status": input_status,
            "missing_inputs": missing_inputs,
            "literature_consistency": score_literature_consistency,
            "literature_consistency_summary": literature_consistency_details["summary"],
            "reliability_label": reliability_label,
            "score_interpretation": score_interpretation,
            "paper_json_route_counts": route_totals,
        },
        "literature_consistency_details": literature_consistency_details,
        "evidence_adjusted_interpretation": {
            "genomic_candidate_status": (
                "high_genomic_safety" if reported is not None and reported >= 0.75
                else "medium_genomic_safety" if reported is not None and reported >= 0.45
                else "low_genomic_safety" if reported is not None
                else "unknown"
            ),
            "literature_validation_status": score_literature_consistency,
            "therapeutic_readiness": therapeutic_verdict,
        },
    }


# ============================================================
# Claims
# ============================================================

def extract_claims_from_score(score_json: dict):
    sample = score_json.get("sample", "unknown_sample")
    raw = score_json.get("raw_fields", {})
    core = score_json.get("core_proteins_detected", {})
    host_evidence = score_json.get("host_evidence_score")
    host_value = get_host_value(host_evidence)

    has_lifestyle_markers = any([
        raw.get("integrase") is True,
        raw.get("lysogeny") is True,
        raw.get("recombinase") is True,
        raw.get("transposase") is True
    ])

    has_amr_or_virulence = any([
        raw.get("amr") is True,
        raw.get("virulence") is True
    ])

    if has_lifestyle_markers:
        lifestyle_claim = (
            f"{sample} has detected integrase, lysogeny, recombinase, or transposase markers "
            f"that justify safety review or penalty."
        )
    else:
        lifestyle_claim = (
            f"{sample} lacks detected integrase, lysogeny, recombinase, and transposase markers "
            f"according to the genome annotation."
        )

    if has_amr_or_virulence:
        amr_claim = (
            f"{sample} has detected antimicrobial resistance or virulence factor markers "
            f"that require safety review."
        )
    else:
        amr_claim = (
            f"{sample} has no detected antimicrobial resistance genes or virulence factor genes "
            f"according to the annotation pipeline."
        )

    if host_value is None:
        host_claim = (
            f"Host-range evidence for {sample} is missing or insufficient, limiting therapeutic prioritisation."
        )
    else:
        host_claim = (
            f"{sample} has host-range evidence that can contribute to therapeutic prioritisation."
        )

    return [
        {
            "claim_id": f"{sample}_GENOME_QUALITY",
            "claim_type": "genome_quality",
            "sample": sample,
            "claim": f"The genome assembly for {sample} is complete or high-quality with low contamination.",
            "report_values": {
                "checkv_quality": raw.get("checkv_quality"),
                "completeness": raw.get("completeness"),
                "contamination": raw.get("contamination"),
                "n_contigs": raw.get("n_contigs"),
                "genome_length": raw.get("genome_length"),
                "gc_percent": raw.get("gc_percent"),
                "cds_count": raw.get("cds_count")
            }
        },
        {
            "claim_id": f"{sample}_LYSOGENY_MARKERS",
            "claim_type": "lifestyle_safety",
            "sample": sample,
            "claim": lifestyle_claim,
            "report_values": {
                "integrase": raw.get("integrase"),
                "lysogeny": raw.get("lysogeny"),
                "recombinase": raw.get("recombinase"),
                "transposase": raw.get("transposase")
            }
        },
        {
            "claim_id": f"{sample}_AMR_VIRULENCE",
            "claim_type": "amr_virulence",
            "sample": sample,
            "claim": amr_claim,
            "report_values": {
                "amr": raw.get("amr"),
                "virulence": raw.get("virulence"),
                "anti_crispr": raw.get("anti_crispr"),
                "defense": raw.get("defense")
            }
        },
        {
            "claim_id": f"{sample}_ANNOTATION_COMPLETENESS",
            "claim_type": "annotation_completeness",
            "sample": sample,
            "claim": (
                f"The annotation for {sample} is sufficiently complete to support confidence "
                f"in the genomic safety interpretation."
            ),
            "report_values": {
                "hypothetical_pct": raw.get("hypothetical_pct"),
                "cds_count": raw.get("cds_count"),
                "core_proteins_detected": core
            }
        },
        {
            "claim_id": f"{sample}_CORE_PROTEINS",
            "claim_type": "core_phage_biology",
            "sample": sample,
            "claim": (
                f"The detected core protein profile for {sample} is biologically consistent "
                f"with a complete phage genome."
            ),
            "report_values": core
        },
        {
            "claim_id": f"{sample}_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": sample,
            "claim": host_claim,
            "report_values": {
                "host_evidence_score": host_evidence
            }
        },
        {
            "claim_id": f"{sample}_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": sample,
            "claim": (
                f"The current evidence is sufficient to treat {sample} as a therapeutically "
                f"validated phage candidate."
            ),
            "report_values": {
                "phage_quality_score": score_json.get("phage_quality_score"),
                "safety_gate": score_json.get("safety_gate"),
                "genomic_safety_score": score_json.get("genomic_safety_score"),
                "genome_quality_score": score_json.get("genome_quality_score"),
                "annotation_confidence_score": score_json.get("annotation_confidence_score"),
                "host_evidence_score": host_evidence
            }
        }
    ]


# ============================================================
# Internal warnings
# ============================================================

def internal_consistency_checks(score_json: dict):
    warnings = []
    raw = score_json.get("raw_fields", {})
    core = score_json.get("core_proteins_detected", {})
    host_evidence = score_json.get("host_evidence_score")
    host_value = get_host_value(host_evidence)
    phage_quality = score_json.get("phage_quality_score")

    if host_value is None and phage_quality == 1.0:
        warnings.append({
            "warning_type": "overconfidence_risk",
            "severity": "medium",
            "scope": "therapeutic_prioritisation",
            "message": (
                "Host evidence is missing, but phage_quality_score is 1.0. "
                "Interpret this as an intrinsic genomic score only, not therapeutic readiness."
            )
        })

    if core.get("portal") is False:
        warnings.append({
            "warning_type": "missing_expected_core_protein",
            "severity": "medium",
            "scope": "annotation_quality",
            "message": (
                "Portal/connector protein was not detected. This may be an annotation issue "
                "and should trigger manual review."
            )
        })

    if raw.get("integrase") is True or raw.get("lysogeny") is True:
        warnings.append({
            "warning_type": "temperate_phage_risk",
            "severity": "high",
            "scope": "therapeutic_suitability",
            "message": (
                "Integrase or lysogeny markers were detected. Natural therapeutic use should "
                "require strong manual review or exclusion."
            )
        })

    if raw.get("amr") is True or raw.get("virulence") is True:
        warnings.append({
            "warning_type": "safety_red_flag",
            "severity": "high",
            "scope": "therapeutic_suitability",
            "message": (
                "AMR or virulence markers were detected. Safety gate should not pass without "
                "manual expert review."
            )
        })

    hypothetical_pct = raw.get("hypothetical_pct")
    if hypothetical_pct is not None and hypothetical_pct > 35:
        warnings.append({
            "warning_type": "annotation_uncertainty",
            "severity": "medium",
            "scope": "annotation_quality",
            "message": (
                f"Hypothetical protein percentage is high ({hypothetical_pct}%). "
                "Safety confidence should be limited."
            )
        })

    return warnings


# ============================================================
# Therapeutic evidence detection
# ============================================================

def detect_therapeutic_evidence(evidence_chunks, sample=None):
    categories = {
        "host_range": [
            "host range", "host-range", "efficiency of plating", "eop",
            "plaque assay", "bacterial strain", "clinical isolate", "susceptibility",
            "receptor binding", "receptor-binding"
        ],
        "killing_assay": [
            "killing assay", "time-kill", "time kill", "bacterial reduction",
            "cfu reduction", "log reduction", "lysis curve", "growth inhibition",
            "biofilm reduction"
        ],
        "preclinical_in_vivo": [
            "mouse model", "murine model", "galleria", "zebrafish",
            "animal model", "in vivo", "survival", "bacterial burden"
        ],
        "clinical_evidence": [
            "clinical trial", "patient", "case report", "compassionate use",
            "phase i", "phase ii"
        ],
        "safety_toxicity": [
            "toxicity", "safety", "adverse", "immune response",
            "endotoxin", "purity", "sterility", "pharmacokinetic",
            "pharmacodynamics"
        ],
        "transduction_risk": [
            "transduction", "generalized transduction", "specialized transduction",
            "horizontal gene transfer"
        ]
    }

    matches = []
    llm_candidate_count = 0

    for ev in evidence_chunks:
        text = ev.get("text", "")
        lower = text.lower()

        matched_categories = []

        for category, keywords in categories.items():
            if any(keyword in lower for keyword in keywords):
                matched_categories.append(category)

        if matched_categories:
            quality = None
            if sample:
                quality = assess_evidence_quality(ev, sample, claim_type="therapeutic_interpretation")
                if quality["quality_tier"] == "not_relevant":
                    continue

            excerpt = " ".join(text.split()[:80])

            item = {
                "source": ev.get("source"),
                "source_type": ev.get("source_type"),
                "evidence_scope": ev.get("evidence_scope"),
                "chunk_id": ev.get("chunk_id"),
                "similarity": ev.get("similarity"),
                "matched_categories": matched_categories,
                "citation": ev.get("citation"),
                "excerpt": excerpt
            }
            if quality:
                claim_support = assess_claim_support_quality(
                    {
                        "text": text,
                        "source": ev.get("source"),
                        "citation": ev.get("citation"),
                        "evidence_quality": quality["quality_tier"],
                        "metadata_warnings": quality["metadata_warnings"],
                    },
                    sample,
                    "therapeutic_interpretation",
                )
                item.update({
                    "evidence_quality": quality["quality_tier"],
                    "claim_support_quality": claim_support["claim_support_quality"],
                    "claim_support_reasons": claim_support["claim_support_reasons"],
                    "paper_json_route": claim_support.get("paper_json_route", "does_not_address_score_claim"),
                    "route_reason": claim_support.get("route_reason", ""),
                    "deterministic_claim_support_quality": claim_support["claim_support_quality"],
                    "deterministic_paper_json_route": claim_support.get("paper_json_route", "does_not_address_score_claim"),
                    "deterministic_route_reason": claim_support.get("route_reason", ""),
                    "metadata_warnings": quality["metadata_warnings"],
                    "downgrade_reasons": quality["downgrade_reasons"],
                })
                if LLM_JUDGE_ENABLED and llm_candidate_count < LLM_JUDGE_MAX_CANDIDATES:
                    item = apply_optional_llm_judge(
                        item,
                        sample,
                        "therapeutic_interpretation",
                        {},
                        model=LLM_JUDGE_MODEL,
                    )
                    llm_candidate_count += 1
                else:
                    item.setdefault("llm_judge_used", False)
            matches.append(item)

    matches.sort(
        key=lambda m: (
            {"direct_sample": 4, "related_context": 3, "general_context": 2, "weak_context": 1}.get(m.get("evidence_quality"), 0),
            1 if m.get("source_type") in {"pdf_full_text", "retrieved_full_text", "manual_text"} else 0,
        ),
        reverse=True,
    )
    return matches[:8]


# ============================================================
# Claim results
# ============================================================

def make_result(claim_obj):
    return {
        "claim_id": claim_obj["claim_id"],
        "claim_type": claim_obj["claim_type"],
        "claim_text": claim_obj["claim"],
        "verdict": "NEEDS_MANUAL_REVIEW",
        "confidence": "low",
        "evidence_level": "E_weak_or_missing",
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "missing_evidence": [],
        "cautions": [],
        "manual_review_required": True,
        "reasoning_summary": ""
    }


def score_json_evidence(summary, evidence_type="pipeline"):
    return {
        "source": "score.json",
        "evidence_type": evidence_type,
        "citation": "score.json",
        "summary": summary
    }


def final_cleanup(result):
    result["missing_evidence"] = clean_list(result.get("missing_evidence", []))
    result["cautions"] = clean_list(result.get("cautions", []))

    # Keep therapeutic red flags out of unrelated contradiction fields.
    if result.get("claim_type") != "therapeutic_interpretation":
        cleaned_contradictions = []

        for ev in result.get("contradicting_evidence", []):
            text = json.dumps(ev, ensure_ascii=False).lower()

            if "integrase" in text or "lysogeny" in text or "temperate" in text:
                result.setdefault("cautions", []).append(
                    "Temperate-phage markers affect therapeutic suitability, not this claim directly."
                )
                continue

            cleaned_contradictions.append(ev)

        result["contradicting_evidence"] = cleaned_contradictions

    return result



def sample_terms_for_matching(sample: str):
    sample = str(sample or "").strip()
    lower = sample.lower()

    terms = [sample, f"phage {sample}", f"bacteriophage {sample}"]
    known = {
        "p22": ["P22", "Salmonella P22", "Salmonella bacteriophage P22", "phage P22"],
        "t7": ["T7", "bacteriophage T7", "phage T7", "Escherichia coli phage T7"],
        "t3": ["T3", "bacteriophage T3", "phage T3", "Escherichia coli phage T3"],
        "lambda": ["lambda phage", "phage lambda", "bacteriophage lambda"],
        "lambda_phage": ["lambda phage", "phage lambda", "bacteriophage lambda"],
    }
    terms.extend(known.get(lower, []))

    seen = set()
    unique = []
    for term in terms:
        key = normalize_for_search(term)
        if key and key not in seen:
            unique.append(term)
            seen.add(key)

    return unique


def matches_to_paper_evidence(matches):
    evidence = []
    seen = set()

    for match in matches or []:
        source = match.get("source")
        citation = match.get("citation") or source
        key = (source, citation)

        if not source or key in seen:
            continue

        seen.add(key)
        evidence.append({
            "source": source,
            "evidence_type": match.get("source_type", "retrieved_text"),
            "citation": citation,
            "evidence_scope": match.get("evidence_scope", "unknown"),
            "summary": match.get("excerpt", ""),
            "evidence_quality": match.get("evidence_quality", "unknown"),
            "claim_support_quality": match.get("claim_support_quality", "unknown"),
            "claim_support_reasons": match.get("claim_support_reasons", []),
            "paper_json_route": match.get("paper_json_route", "does_not_address_score_claim"),
            "route_reason": match.get("route_reason", ""),
            "deterministic_claim_support_quality": match.get("deterministic_claim_support_quality", match.get("claim_support_quality", "unknown")),
            "deterministic_paper_json_route": match.get("deterministic_paper_json_route", match.get("paper_json_route", "does_not_address_score_claim")),
            "deterministic_route_reason": match.get("deterministic_route_reason", match.get("route_reason", "")),
            "llm_judge_used": match.get("llm_judge_used", False),
            "llm_judge_model": match.get("llm_judge_model"),
            "llm_claim_support_quality": match.get("llm_claim_support_quality"),
            "llm_paper_json_route": match.get("llm_paper_json_route"),
            "llm_route_reason": match.get("llm_route_reason"),
            "llm_paper_fact_used": match.get("llm_paper_fact_used"),
            "llm_score_json_fact_used": match.get("llm_score_json_fact_used"),
            "llm_quoted_trigger": match.get("llm_quoted_trigger"),
            "llm_confidence": match.get("llm_confidence"),
            "llm_judge_error": match.get("llm_judge_error"),
            "llm_merge_rejected": match.get("llm_merge_rejected", False),
            "metadata_warnings": match.get("metadata_warnings", []),
            "downgrade_reasons": match.get("downgrade_reasons", []),
        })

    return evidence


def only_abstract_level(matches):
    if not matches:
        return False
    return all(m.get("source_type") == "abstract_or_metadata_text" for m in matches)


def select_quality_matches(matches, allowed_tiers, limit=4):
    allowed = set(allowed_tiers)
    return [m for m in matches or [] if m.get("evidence_quality") in allowed][:limit]


def text_has_any(text: str, terms) -> bool:
    normalized = normalize_for_search(text)
    return any(normalize_for_search(term) in normalized for term in terms)


PAPER_JSON_ROUTES = [
    "supports_score_claim",
    "partially_supports_score_claim",
    "contradicts_score_claim",
    "weakens_score_claim",
    "does_not_address_score_claim",
    "requires_full_text_for_score_claim",
    "supports_risk_penalty",
    "supports_context_only",
    "supports_therapeutic_context_only",
    "rejected_for_this_claim",
]

CLAIM_SUPPORT_QUALITIES = [
    "direct_support",
    "partial_support",
    "risk_context",
    "technical_context",
    "engineering_context",
    "related_context",
    "general_context",
    "weak_context",
    "content_mismatch",
    "metadata_contaminated",
    "non_target",
    "does_not_support_claim",
]

CLAIM_SUPPORT_STRENGTH = {
    "direct_support": 9,
    "partial_support": 7,
    "risk_context": 6,
    "technical_context": 5,
    "engineering_context": 5,
    "related_context": 4,
    "general_context": 3,
    "weak_context": 2,
    "content_mismatch": 1,
    "metadata_contaminated": 1,
    "non_target": 0,
    "does_not_support_claim": 0,
    "unknown": 0,
}


def claim_support_response(quality: str, reason: str, route: str, extra_reasons=None) -> dict:
    reasons = []
    if reason:
        reasons.append(reason)
    reasons.extend(extra_reasons or [])
    if route not in PAPER_JSON_ROUTES:
        route = "does_not_address_score_claim"
    return {
        "claim_support_quality": quality,
        "claim_support_reasons": reasons,
        "paper_json_route": route,
        "route_reason": reason or "No claim-specific route reason was generated.",
    }


def extract_json_object(text: str) -> dict:
    raw = str(text or "").strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        parsed = json.loads(raw[start:end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No JSON object found in LLM response")


def validate_llm_judge_response(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("LLM judge response is not a JSON object")

    quality = data.get("claim_support_quality")
    route = data.get("paper_json_route")
    confidence = data.get("confidence")

    if quality not in CLAIM_SUPPORT_QUALITIES:
        raise ValueError(f"Invalid claim_support_quality: {quality}")
    if route not in PAPER_JSON_ROUTES:
        raise ValueError(f"Invalid paper_json_route: {route}")
    if confidence not in {"high", "medium", "low"}:
        raise ValueError(f"Invalid confidence: {confidence}")
    if not isinstance(data.get("manual_review_required"), bool):
        raise ValueError("manual_review_required must be boolean")

    return {
        "claim_support_quality": quality,
        "paper_json_route": route,
        "manual_review_required": data["manual_review_required"],
        "confidence": confidence,
        "route_reason": str(data.get("route_reason") or "").strip()[:600],
        "paper_fact_used": str(data.get("paper_fact_used") or "").strip()[:360],
        "score_json_fact_used": str(data.get("score_json_fact_used") or "").strip()[:360],
        "quoted_trigger": str(data.get("quoted_trigger") or "").strip()[:240],
    }


def pipeline_fact_terms_absent_from_paper(llm_result: dict, evidence_text: str) -> list:
    """
    Catch LLM explanations that smuggle score.json/pipeline facts into paper evidence.
    The guard is string-based by design: it is deterministic and errs toward review.
    """
    paper_text = normalize_for_search(evidence_text)
    llm_text = normalize_for_search(
        " ".join([
            llm_result.get("route_reason", ""),
            llm_result.get("paper_fact_used", ""),
            llm_result.get("quoted_trigger", ""),
        ])
    )
    guarded_terms = {
        "checkv": ["checkv"],
        "completeness": ["completeness", "complete genome"],
        "contamination": ["contamination"],
        "n_contigs": ["n_contigs", "contig", "contigs"],
        "hypothetical": ["hypothetical"],
        "core proteins": ["core proteins", "terminase", "portal", "capsid", "tail", "lysin", "holin"],
    }
    absent = []

    for label, paper_needles in guarded_terms.items():
        if label in llm_text and not any(needle in paper_text for needle in paper_needles):
            absent.append(label)

    return absent


def build_llm_judge_prompt(item: dict, sample: str, claim_type: str, report_values: dict) -> str:
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    metadata = item.get("metadata") or parse_evidence_header(evidence_text)
    score_json_claim = {
        "sample": sample,
        "claim_id": item.get("claim_id"),
        "claim_type": claim_type,
        "deterministic_before_llm": {
            "claim_support_quality": item.get("claim_support_quality"),
            "paper_json_route": item.get("paper_json_route"),
            "route_reason": item.get("route_reason"),
            "evidence_quality": item.get("evidence_quality"),
            "metadata_warnings": item.get("metadata_warnings", []),
            "downgrade_reasons": item.get("downgrade_reasons", []),
        },
    }
    paper_evidence = {
        "title": metadata.get("title", ""),
        "abstract": metadata.get("abstract", ""),
        "excerpt": chunk_excerpt(evidence_text, words=120),
        "source": item.get("source"),
        "source_type": item.get("source_type"),
        "evidence_scope": item.get("evidence_scope"),
        "evidence_quality": item.get("evidence_quality"),
    }
    payload = {
        "SCORE_JSON_CLAIM": score_json_claim,
        "PIPELINE_VALUES": {
            "score_json_report_values": report_values or {},
        },
        "PAPER_EVIDENCE": paper_evidence,
        "allowed_claim_support_quality": CLAIM_SUPPORT_QUALITIES,
        "allowed_paper_json_route": PAPER_JSON_ROUTES,
    }
    return (
        "You are a conservative Paper-vs-JSON evidence routing judge for a phage evidence audit.\n"
        "Return strict JSON only. Do not decide phage safety, score arithmetic, safety tier, ranking, or therapeutic readiness.\n"
        "Classify only whether this evidence supports, weakens, contradicts, or does not address the specific score.json-derived claim.\n\n"
        "Rules:\n"
        "1. If evidence does not directly address the claim, use does_not_address_score_claim or supports_context_only.\n"
        "2. Do not infer AMR/virulence absence unless exact-phage genome screening is explicit.\n"
        "3. Lysogeny broth, LB medium, LB agar, and reagent/methods text are not phage lysogeny evidence.\n"
        "4. Engineering/vector/packaging papers are not natural lifestyle evidence.\n"
        "5. P22 lysogeny/prophage/transduction supports risk penalty only, not therapeutic priority.\n"
        "6. If host_evidence_score is null, paper host context does not fill structured host metadata.\n"
        "7. Therapeutic readiness requires direct exact-phage therapeutic evaluation.\n"
        "8. Do not say PAPER_EVIDENCE provides CheckV, completeness, contamination, n_contigs, hypothetical percentage, or core-protein detections unless those exact facts occur in PAPER_EVIDENCE.\n"
        "9. Distinguish score.json facts from paper facts. Broad phage/genome context is partial/context only, not direct_support.\n"
        "10. If uncertain, set manual_review_required=true and choose a weaker route.\n\n"
        "Return this JSON shape exactly:\n"
        "{"
        "\"claim_support_quality\":\"...\","
        "\"paper_json_route\":\"...\","
        "\"manual_review_required\":true,"
        "\"confidence\":\"high|medium|low\","
        "\"route_reason\":\"...\","
        "\"paper_fact_used\":\"...\","
        "\"score_json_fact_used\":\"...\","
        "\"quoted_trigger\":\"...\""
        "}\n\n"
        "SCORE_JSON_CLAIM, PIPELINE_VALUES, and PAPER_EVIDENCE are intentionally separate:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def llm_judge_paper_json_route(item: dict, sample: str, claim_type: str, report_values: dict, model: str = None) -> dict:
    model = model or LLM_JUDGE_MODEL
    prompt = build_llm_judge_prompt(item, sample, claim_type, report_values)

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        },
        timeout=60,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text[:500] if getattr(response, "text", None) else ""
        raise RuntimeError(f"Ollama judge request failed for model {model}: {exc}. {detail}") from exc
    body = response.json()
    return validate_llm_judge_response(extract_json_object(body.get("response", "")))


def merge_llm_judge_result(item: dict, llm_result: dict, model: str) -> dict:
    merged = dict(item)
    deterministic_quality = item.get("claim_support_quality", "unknown")
    deterministic_route = item.get("paper_json_route", "does_not_address_score_claim")
    deterministic_reason = item.get("route_reason", "")
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    warnings = list(item.get("metadata_warnings", []) or [])
    pipeline_fact_warnings = pipeline_fact_terms_absent_from_paper(llm_result, evidence_text)
    if pipeline_fact_warnings:
        warnings.append("llm_attributed_pipeline_fact_to_paper")
        llm_result = dict(llm_result)
        if llm_result.get("paper_json_route") == "supports_score_claim":
            llm_result["paper_json_route"] = "partially_supports_score_claim"
        if llm_result.get("claim_support_quality") == "direct_support":
            llm_result["claim_support_quality"] = "partial_support"
        reason = llm_result.get("route_reason") or deterministic_reason
        llm_result["route_reason"] = (
            f"{reason} Downgraded because LLM attributed pipeline-only term(s) "
            f"to paper evidence: {', '.join(sorted(set(pipeline_fact_warnings)))}."
        ).strip()

    merged.update({
        "metadata_warnings": sorted(set(warnings)),
        "deterministic_claim_support_quality": deterministic_quality,
        "deterministic_paper_json_route": deterministic_route,
        "deterministic_route_reason": deterministic_reason,
        "llm_judge_used": True,
        "llm_judge_model": model,
        "llm_claim_support_quality": llm_result["claim_support_quality"],
        "llm_paper_json_route": llm_result["paper_json_route"],
        "llm_manual_review_required": llm_result["manual_review_required"],
        "llm_confidence": llm_result["confidence"],
        "llm_route_reason": llm_result["route_reason"],
        "llm_paper_fact_used": llm_result.get("paper_fact_used"),
        "llm_score_json_fact_used": llm_result.get("score_json_fact_used"),
        "llm_quoted_trigger": llm_result["quoted_trigger"],
    })

    det_strength = CLAIM_SUPPORT_STRENGTH.get(deterministic_quality, 0)
    llm_strength = CLAIM_SUPPORT_STRENGTH.get(llm_result["claim_support_quality"], 0)
    hard_blocked = (
        deterministic_quality in {"content_mismatch", "metadata_contaminated", "non_target"}
        or deterministic_route == "rejected_for_this_claim"
        or bool(merged.get("metadata_warnings"))
    )

    accept_llm = False
    if llm_strength <= det_strength:
        accept_llm = True
    elif llm_result["claim_support_quality"] == "direct_support":
        accept_llm = (
            item.get("evidence_quality") in {"direct_sample", "related_context"}
            and not hard_blocked
            and llm_result["paper_json_route"] in {"supports_score_claim", "supports_risk_penalty"}
        )
    elif not hard_blocked and llm_result["paper_json_route"] in {
        "does_not_address_score_claim",
        "requires_full_text_for_score_claim",
        "supports_context_only",
        "supports_therapeutic_context_only",
        "weakens_score_claim",
        "contradicts_score_claim",
        "rejected_for_this_claim",
    }:
        accept_llm = True

    if accept_llm:
        merged["claim_support_quality"] = llm_result["claim_support_quality"]
        merged["paper_json_route"] = llm_result["paper_json_route"]
        merged["route_reason"] = llm_result["route_reason"] or deterministic_reason
        if llm_result["manual_review_required"]:
            merged["llm_requested_manual_review"] = True
    else:
        merged["llm_merge_rejected"] = True
        merged.setdefault("llm_merge_rejection_reason", "LLM upgrade was not accepted by conservative merge policy.")

    return merged


def apply_optional_llm_judge(item: dict, sample: str, claim_type: str, report_values: dict, model: str = None, enabled=None) -> dict:
    if enabled is None:
        enabled = LLM_JUDGE_ENABLED
    if not enabled:
        item.setdefault("llm_judge_used", False)
        return item

    model = model or LLM_JUDGE_MODEL
    item.setdefault("deterministic_claim_support_quality", item.get("claim_support_quality", "unknown"))
    item.setdefault("deterministic_paper_json_route", item.get("paper_json_route", "does_not_address_score_claim"))
    item.setdefault("deterministic_route_reason", item.get("route_reason", ""))

    try:
        llm_result = llm_judge_paper_json_route(item, sample, claim_type, report_values, model=model)
    except Exception as exc:
        item["llm_judge_used"] = False
        item["llm_judge_model"] = model
        item["llm_judge_error"] = str(exc)
        return item

    return merge_llm_judge_result(item, llm_result, model)


def looks_like_methods_reagent_context(text: str) -> bool:
    normalized = normalize_for_search(text)
    method_terms = [
        "materials and methods", "methods", "chemicals", "reagents",
        "sigma-aldrich", "thermo fisher", "culture medium", "lb medium",
        "lb agar", "lb broth", "lysogeny broth", "buffer", "microscope",
        "camera", "objective lens", "water purification", "preparation",
        "incubated", "centrifuged",
    ]
    result_terms = [
        "result", "results", "we found", "we observed", "we demonstrate",
        "host range", "efficiency of plating", "no lysogen", "strictly lytic",
        "no antibiotic resistance genes", "no virulence genes",
    ]
    method_hits = sum(1 for term in method_terms if phrase_in_text(term, normalized))
    result_hits = sum(1 for term in result_terms if phrase_in_text(term, normalized))
    return method_hits >= 2 and result_hits == 0


def is_false_lifestyle_context(text: str) -> bool:
    normalized = normalize_for_search(text)
    false_terms = [
        "lysogeny broth", "lysogeny broth lb", "lb medium", "lb agar",
        "lb culture", "lb broth", "poly-l-lysine", "poly l lysine",
    ]
    if any(phrase_in_text(term, normalized) for term in false_terms):
        real_lifestyle_terms = [
            "forms lysogens", "form lysogens", "lysogenic conversion",
            "temperate phage", "prophage", "integrase gene", "repressor gene",
            "att site", "lysogenic lifecycle", "lysogenic life cycle",
        ]
        return not any(phrase_in_text(term, normalized) for term in real_lifestyle_terms)
    return False


def is_packaging_or_engineering_context(text: str) -> bool:
    terms = [
        "plasmid transduction assay", "dna packaging sequences",
        "packaging non-phage dna", "packaging non phage dna",
        "genome integration of exogenous dna", "exogenous dna integration",
        "engineering t7 as vector", "dna vaccine delivery vector",
        "genetic engineering", "recombineering", "delivery vector",
        "t7-based vector", "t7 based vector", "packaging signal",
    ]
    return text_has_any(text, terms)


def has_direct_lytic_absence_text(text: str) -> bool:
    terms = [
        "strictly lytic", "obligately lytic", "obligate lytic",
        "virulent phage", "lytic lifecycle", "lytic life cycle",
        "no lysogeny", "no lysogen formation", "does not form lysogens",
        "do not form lysogens", "lacks integrase", "lack integrase",
        "no integrase", "no repressor", "no prophage genes",
        "no integrase/repressor/prophage genes", "absence of lysogeny genes",
    ]
    return text_has_any(text, terms)


def has_direct_lifestyle_risk_text(text: str) -> bool:
    terms = [
        "forms lysogens", "form lysogens", "establishes lysogeny",
        "lysogenic conversion", "temperate phage", "prophage",
        "integrase gene", "site-specific integrase", "repressor gene",
        "att site", "generalized transduction", "specialized transduction",
        "lateral transduction", "transducing dna",
    ]
    return text_has_any(text, terms)


def has_direct_amr_virulence_screening_text(text: str) -> bool:
    terms = [
        "screened for amr genes", "screened for arg", "screened for args",
        "screened for antibiotic resistance genes",
        "screened for antimicrobial resistance genes",
        "screened for virulence genes", "screened for virulence factors",
        "genome analysis found no amr genes",
        "genome analysis found no antibiotic resistance genes",
        "genome analysis found no antimicrobial resistance genes",
        "genome analysis found no virulence genes",
        "found no antibiotic resistance genes",
        "found no antimicrobial resistance genes",
        "found no virulence factors",
        "found no toxin genes",
        "no antibiotic resistance genes detected",
        "no antimicrobial resistance genes detected",
        "no known antibiotic resistance genes",
        "no amr genes", "no args", "no virulence factors detected",
        "no virulence genes detected", "no toxin genes detected",
        "no known antibiotic resistance or virulence genes detected",
        "safety evaluation of this phage genome",
        "safety evaluation of the phage genome",
        "abricate", "amrfinder", "resfinder", "card database", "vfdb",
        "virulencefinder",
    ]
    return text_has_any(text, terms)


def has_direct_host_result_text(text: str) -> bool:
    terms = [
        "host range", "host-range", "efficiency of plating", " eop ",
        "plaque assay results", "susceptible strains", "resistant strains",
        "clinical isolates tested", "infects", "lyses", "lysed",
        "adsorption to", "adsorbed to", "receptor specificity",
        "receptor binding", "binding to named host",
    ]
    return text_has_any(f" {text} ", terms)


def has_direct_therapeutic_validation_text(text: str) -> bool:
    """
    Therapeutic readiness needs more than generic biomedical words.
    Host-range/assay terms can be direct; generic in vivo/safety wording must
    also be tied to treatment, infection, burden, pharmacology, or phage therapy.
    """
    normalized = f" {normalize_for_search(text)} "

    context_only_terms = [
        "vaccine platform", "vaccine development", "dna vaccine",
        "delivery vector", "phage display", "nanobiomaterial",
        "diagnosis", "diagnostic", "orthogonal t7 replisome",
        "continuous hypermutation", "synthetic biology", "expression system",
        "rna polymerase", "immunization of mice", "tumor volume",
    ]
    if any(term in normalized for term in context_only_terms):
        return False

    direct_assay_terms = [
        "host range", "host-range", "efficiency of plating", " eop ",
        "receptor", "clinical isolate", "susceptibility", "killing assay",
        "time-kill", "time kill", "cfu reduction", "lysis curve",
        "growth inhibition",
    ]
    therapeutic_framing_terms = [
        "phage therapy", "therapeutic evaluation", "therapeutic candidate",
        "therapy", "treatment", "preclinical", "clinical trial",
        "case report", "compassionate use", "patient treated",
        "bacterial burden", "survival after infection",
    ]
    if (
        any(term in normalized for term in direct_assay_terms)
        and any(term in normalized for term in therapeutic_framing_terms)
    ):
        return True

    in_vivo_or_safety_terms = [
        "mouse model", "murine model", "galleria", "zebrafish",
        "animal model", " in vivo ", "toxicity", "endotoxin", "purity",
        "sterility", "pharmacokinetic", "pharmacodynamics",
    ]
    therapeutic_context_terms = [
        "phage therapy", "therapeutic", "therapy", "treatment",
        "bacterial burden", "survival", "blood persistence", "clearance",
        "dose", "adverse", "safety",
    ]
    return (
        any(term in normalized for term in in_vivo_or_safety_terms)
        and any(term in normalized for term in therapeutic_context_terms)
    )


def has_direct_genome_quality_text(text: str) -> bool:
    terms = [
        "complete genome sequence", "complete genome", "complete genomic sequence",
        "high-quality genome assembly", "high quality genome assembly",
        "sequenced and assembled", "genome was sequenced", "genome sequence of",
        "whole-genome sequencing", "genome length", "genome size", "gc content",
        "gc percentage", "coding sequences", "cds", "single contig",
        "assembled into one contig",
    ]
    return text_has_any(text, terms)


def has_direct_annotation_text(text: str) -> bool:
    terms = [
        "annotated genome", "genome annotation", "orf annotation", "orfs were annotated",
        "cds annotation", "coding sequence annotation", "functional annotation",
        "protein coding genes", "gene map", "genome map", "comparative genome analysis",
        "comparison to reference genome", "reference genome comparison",
        "predicted open reading frames", "predicted orfs",
    ]
    return text_has_any(text, terms)


def has_direct_core_phage_biology_text(text: str) -> bool:
    core_groups = [
        ["terminase", "large terminase", "small terminase", "packaging machinery"],
        ["portal", "connector"],
        ["capsid", "head protein", "major capsid"],
        ["tail", "tail fiber", "tailspike", "tail fibre"],
        ["lysis", "lysin", "holin", "endolysin"],
    ]
    normalized = normalize_for_search(text)
    hits = sum(1 for group in core_groups if any(term in normalized for term in group))
    return hits >= 2


def assess_claim_support_quality(item: dict, sample: str, claim_type: str, report_values=None) -> dict:
    report_values = report_values or {}
    evidence_quality = item.get("evidence_quality") or item.get("quality_tier") or "unknown"
    warnings = item.get("metadata_warnings", []) or []
    raw_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    metadata = parse_evidence_header(raw_text)
    if metadata:
        text = " ".join([
            metadata.get("title", ""),
            metadata.get("abstract", ""),
            evidence_body_text(raw_text),
        ])
    else:
        text = raw_text

    reasons = []
    warning_set = set(warnings)

    if evidence_quality == "not_relevant" or "non_phage_T3_context" in warning_set:
        return claim_support_response(
            "non_target",
            "Evidence is not target-phage content.",
            "rejected_for_this_claim",
        )
    if {"query_only_sample_match", "body_lacks_target_phage"} & warning_set:
        return claim_support_response(
            "metadata_contaminated",
            "Target match appears to come from metadata/query/source rather than paper content.",
            "rejected_for_this_claim",
        )
    if {"title_body_topic_mismatch", "reference_list_or_citation_contamination"} & warning_set:
        return claim_support_response(
            "content_mismatch",
            "Title/header/body or citation contamination weakens claim support.",
            "rejected_for_this_claim",
        )

    transduction_terms = [
        "transduction", "generalized transduction", "specialized transduction",
        "horizontal gene transfer", "gene transfer", "transducing dna",
        "prophage-mediated gene transfer",
    ]
    lifestyle_terms = [
        "integrase", "lysogeny", "lysogenic", "temperate", "prophage",
        "repressor", "att site",
    ]
    generic_therapy_terms = [
        "clinical", "in vivo", "therapeutic", "safety", "phage therapy",
        "review", "quality and safety", "nanobiomaterial", "vaccine",
        "diagnosis", "phage display",
    ]

    has_transduction = text_has_any(text, transduction_terms)
    has_lifestyle = text_has_any(text, lifestyle_terms)
    has_false_lifestyle = is_false_lifestyle_context(text)
    has_method_context = looks_like_methods_reagent_context(text)
    has_packaging_engineering = is_packaging_or_engineering_context(text)
    has_direct_lifestyle_risk = has_direct_lifestyle_risk_text(text)
    has_direct_lytic_absence = has_direct_lytic_absence_text(text)
    has_direct_amr = has_direct_amr_virulence_screening_text(text)
    has_direct_host = has_direct_host_result_text(text)
    has_direct_therapy = has_direct_therapeutic_validation_text(text)
    has_direct_genome_quality = has_direct_genome_quality_text(text)
    has_direct_annotation = has_direct_annotation_text(text)
    has_direct_core_biology = has_direct_core_phage_biology_text(text)
    has_generic_therapy = text_has_any(text, generic_therapy_terms)

    if claim_type == "amr_virulence":
        pipeline_has_marker = any(report_values.get(k) is True for k in ["amr", "virulence"])
        if not pipeline_has_marker:
            if has_transduction:
                return claim_support_response(
                    "risk_context",
                    "Transduction/gene-transfer risk context does not validate AMR/virulence gene absence.",
                    "supports_context_only",
                )
            if has_direct_amr and evidence_quality == "direct_sample":
                return claim_support_response(
                    "direct_support",
                    "Direct AMR/virulence screening evidence for this exact phage validates the absence claim.",
                    "supports_score_claim",
                )
            return claim_support_response(
                "does_not_support_claim",
                "Paper does not directly validate AMR/virulence absence for this exact phage genome.",
                "does_not_address_score_claim",
            )
        if evidence_quality == "direct_sample" and has_direct_amr:
            return claim_support_response(
                "direct_support",
                "Direct AMR/virulence screening context supports the detected safety marker.",
                "supports_risk_penalty",
            )
        if has_transduction:
            return claim_support_response(
                "risk_context",
                "Gene-transfer/transduction evidence is cautionary risk context.",
                "supports_risk_penalty",
            )

    if claim_type == "therapeutic_interpretation":
        if has_transduction or has_lifestyle:
            return claim_support_response(
                "risk_context",
                "Risk evidence informs caution but does not support therapeutic readiness.",
                "supports_risk_penalty",
            )
        if evidence_quality == "direct_sample" and has_direct_therapy:
            return claim_support_response(
                "direct_support",
                "Direct sample-specific therapeutic, host-range, killing, in vivo, purity, or safety evidence.",
                "supports_score_claim",
            )
        if has_generic_therapy:
            return claim_support_response(
                "general_context",
                "Generic therapeutic or application context without clean target-phage therapeutic validation.",
                "supports_therapeutic_context_only",
            )
        return claim_support_response(
            "does_not_support_claim",
            "Does not provide therapeutic-readiness evidence for this exact phage.",
            "does_not_address_score_claim",
        )

    if claim_type == "lifestyle_safety":
        pipeline_has_marker = any(report_values.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase"])
        if has_false_lifestyle:
            return claim_support_response(
                "does_not_support_claim",
                "Lifestyle hit is a false-positive methods/reagent phrase such as Lysogeny broth, LB medium, LB agar, LB culture, or poly-L-lysine.",
                "rejected_for_this_claim",
            )
        if has_method_context and not (has_direct_lifestyle_risk or has_direct_lytic_absence):
            return claim_support_response(
                "weak_context",
                "Methods/reagent context does not directly support lifestyle-marker interpretation.",
                "does_not_address_score_claim",
            )
        if has_packaging_engineering:
            return claim_support_response(
                "technical_context",
                "DNA packaging, vector, plasmid transduction assay, or genetic-engineering context does not directly support natural lysogeny-marker presence or absence.",
                "does_not_address_score_claim",
            )
        if pipeline_has_marker and evidence_quality == "direct_sample" and (has_direct_lifestyle_risk or has_transduction):
            return claim_support_response(
                "direct_support",
                "Direct sample-specific lifestyle/transduction evidence supports the pipeline risk penalty.",
                "supports_risk_penalty",
            )
        if not pipeline_has_marker and evidence_quality == "direct_sample" and has_direct_lytic_absence:
            return claim_support_response(
                "direct_support",
                "Direct lytic/no-lysogeny/no-integrase language supports the score.json lifestyle-marker absence claim.",
                "supports_score_claim",
            )
        if not pipeline_has_marker and evidence_quality == "direct_sample" and has_direct_lifestyle_risk:
            return claim_support_response(
                "risk_context",
                "Direct lifestyle-risk language weakens the score.json absence claim and requires manual/full-text review.",
                "weakens_score_claim",
            )
        if has_lifestyle or has_transduction:
            route = "supports_risk_penalty" if pipeline_has_marker else "requires_full_text_for_score_claim"
            return claim_support_response(
                "risk_context",
                "Related lifestyle/transduction context is not direct support for the exact score claim.",
                route,
            )

    if claim_type == "host_evidence":
        score_missing = get_host_value(report_values.get("host_evidence_score")) is None
        if has_method_context and not has_direct_host:
            return claim_support_response(
                "weak_context",
                "Methods or infection-cycle context lacks clear host-range, receptor, EOP, strain, or susceptibility results.",
                "does_not_address_score_claim",
            )
        if evidence_quality == "direct_sample" and has_direct_host:
            if score_missing:
                return claim_support_response(
                    "partial_support",
                    "Paper gives host-range or infection context, but score.json host_evidence_score remains missing until structured host metadata is extracted.",
                    "partially_supports_score_claim",
                )
            return claim_support_response(
                "direct_support",
                "Direct host-range, receptor, strain, adsorption, plaque, or susceptibility evidence supports the host evidence claim.",
                "supports_score_claim",
            )
        if has_direct_host:
            return claim_support_response(
                "related_context",
                "Host evidence appears contextual or not cleanly sample-specific.",
                "supports_context_only",
            )
        return claim_support_response(
            "does_not_support_claim",
            "Paper does not provide host-range, receptor, EOP, strain, adsorption, plaque, or susceptibility result evidence.",
            "does_not_address_score_claim",
        )

    if claim_type == "genome_quality":
        if evidence_quality == "direct_sample" and has_direct_genome_quality:
            return claim_support_response(
                "direct_support",
                "Direct sample-specific genome sequencing/assembly/length/GC/CDS evidence supports genome-quality interpretation.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "direct_sample":
            return claim_support_response(
                "partial_support",
                "Sample-specific genome context is present, but the paper does not directly provide the score.json quality metrics.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "related_context":
            return claim_support_response(
                "related_context",
                "Related genome context supports interpretation only.",
                "supports_context_only",
            )

    if claim_type == "annotation_completeness":
        if evidence_quality == "direct_sample" and has_direct_annotation:
            return claim_support_response(
                "direct_support",
                "Direct annotation, ORF/CDS, functional annotation, gene-map, or reference-comparison evidence supports annotation interpretation.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "direct_sample":
            return claim_support_response(
                "partial_support",
                "Sample-specific genome context is present, but direct annotation-completeness evidence was not identified.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "related_context":
            return claim_support_response(
                "related_context",
                "Related annotation/genome context supports interpretation only.",
                "supports_context_only",
            )

    if claim_type == "core_phage_biology":
        if evidence_quality == "direct_sample" and has_direct_core_biology:
            return claim_support_response(
                "direct_support",
                "Direct evidence names multiple expected core phage proteins or genes.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "direct_sample":
            return claim_support_response(
                "partial_support",
                "Sample-specific phage-biology context is present, but expected core proteins/genes are not explicit.",
                "partially_supports_score_claim",
            )
        if evidence_quality == "related_context":
            return claim_support_response(
                "related_context",
                "Related core-phage-biology context supports interpretation only.",
                "supports_context_only",
            )

    if evidence_quality == "related_context":
        return claim_support_response(
            "related_context",
            "Related evidence provides context but does not directly support the exact score claim.",
            "supports_context_only",
        )
    if evidence_quality == "general_context":
        return claim_support_response(
            "general_context",
            "General background context does not directly support the exact score claim.",
            "supports_context_only",
        )
    if evidence_quality == "weak_context":
        return claim_support_response(
            "weak_context",
            "Weak context is insufficient for claim support.",
            "does_not_address_score_claim",
        )

    return claim_support_response(
        "does_not_support_claim",
        "No claim-specific support identified.",
        "does_not_address_score_claim",
    )


def annotate_claim_support(matches, sample: str, claim_type: str, report_values=None, use_llm_judge=None, llm_model=None):
    if use_llm_judge is None:
        use_llm_judge = LLM_JUDGE_ENABLED
    llm_model = llm_model or LLM_JUDGE_MODEL
    annotated = []
    for idx, match in enumerate(matches or []):
        item = dict(match)
        item.update(assess_claim_support_quality(item, sample, claim_type, report_values=report_values))
        item.setdefault("deterministic_claim_support_quality", item.get("claim_support_quality", "unknown"))
        item.setdefault("deterministic_paper_json_route", item.get("paper_json_route", "does_not_address_score_claim"))
        item.setdefault("deterministic_route_reason", item.get("route_reason", ""))
        if use_llm_judge and idx < LLM_JUDGE_MAX_CANDIDATES:
            item = apply_optional_llm_judge(
                item,
                sample,
                claim_type,
                report_values or {},
                model=llm_model,
                enabled=use_llm_judge,
            )
        else:
            item.setdefault("llm_judge_used", False)
        annotated.append(item)
    return annotated


def select_claim_support_matches(matches, allowed_support, limit=4):
    allowed = set(allowed_support)
    return [m for m in matches or [] if m.get("claim_support_quality") in allowed][:limit]


def best_context_status(matches):
    support_tiers = {m.get("claim_support_quality") for m in matches or []}

    if "direct_support" in support_tiers:
        return "partially_supports"
    if "partial_support" in support_tiers:
        return "partially_supports"
    if "risk_context" in support_tiers:
        return "related_context"
    if "technical_context" in support_tiers or "engineering_context" in support_tiers:
        return "related_context"
    if "related_context" in support_tiers:
        return "related_context"
    if "general_context" in support_tiers:
        return "general_context"
    if "weak_context" in support_tiers:
        return "weak_context"

    tiers = {m.get("evidence_quality") for m in matches or []}
    if "direct_sample" in tiers:
        return "partially_supports"
    if "related_context" in tiers:
        return "related_context"
    if "general_context" in tiers:
        return "general_context"
    if "weak_context" in tiers:
        return "weak_context"
    return "does_not_address"


def paper_json_route_counts(evidence) -> dict:
    counts = {route: 0 for route in PAPER_JSON_ROUTES}
    for ev in evidence or []:
        route = ev.get("paper_json_route") or "does_not_address_score_claim"
        if route not in counts:
            counts[route] = 0
        counts[route] += 1
    return counts


def summarize_paper_json_routes(status, summary, evidence) -> str:
    counts = paper_json_route_counts(evidence)
    active = [f"{route}={count}" for route, count in counts.items() if count]
    if active:
        return f"{summary} Route counts: {', '.join(active)}."
    return summary


def add_paper_json_consistency(result, status, summary, evidence=None, manual_review=None):
    evidence = evidence or []

    if manual_review is None:
        manual_review = status in {
            "contradicts",
            "requires_full_text",
            "partially_supports",
            "related_context",
            "weak_context",
        }

    if manual_review:
        result["manual_review_required"] = True

    result["literature_consistency"] = status
    result["literature_consistency_summary"] = summary
    result["paper_evidence_used"] = evidence
    route_counts = paper_json_route_counts(evidence)
    result["paper_json_consistency"] = {
        "status": status,
        "summary": summary,
        "route_summary": summarize_paper_json_routes(status, summary, evidence),
        "routes": route_counts,
        "evidence": evidence,
        "manual_review_required": manual_review,
    }
    return result


def apply_literature_consistency_to_claim(result, claim_obj, evidence_chunks):
    """
    Adds conservative paper-vs-score.json consistency.

    Status vocabulary:
    - supports: paper evidence supports the pipeline claim/penalty.
    - partially_supports: paper evidence is relevant but not enough for validation.
    - contradicts: paper evidence appears to conflict with score.json.
    - does_not_address: loaded papers do not address the claim.
    - requires_full_text: abstracts hint at relevant evidence, but full text is needed.
    - missing: no paper chunks were loaded.
    """

    claim_type = claim_obj.get("claim_type")
    values = claim_obj.get("report_values", {}) or {}
    sample = claim_obj.get("sample") or "unknown_sample"
    sample_terms = sample_terms_for_matching(sample)

    result.setdefault("cautions", [])

    if not evidence_chunks:
        return add_paper_json_consistency(
            result,
            "missing",
            "No retrieved paper/abstract/full-text chunks were available for this claim.",
            [],
            manual_review=claim_type in {"host_evidence", "therapeutic_interpretation", "lifestyle_safety", "amr_virulence"},
        )

    lifestyle_terms = [
        "integrase", "lysogeny", "lysogenic", "temperate", "prophage",
        "repressor", "transduction", "generalized transduction",
    ]
    amr_terms = [
        "antibiotic resistance", "antimicrobial resistance", "resistance gene",
        "resistance genes", " antibiotic resistance gene", " antimicrobial resistance gene",
        "arg packaging", "args", "virulence gene", "virulence genes",
        "virulence factor", "virulence factors", "toxin gene", "toxin genes",
    ]
    host_terms = [
        "host range", "host-range", "efficiency of plating", " eop ",
        "plaque assay", "susceptibility", "clinical isolate", "receptor binding",
        "receptor", "tailspike",
    ]
    therapy_terms = [
        "phage therapy", "therapeutic", "preclinical", "clinical trial",
        "mouse model", "murine model", "in vivo", "killing assay", "time-kill",
        "time kill", "cfu reduction", "biofilm", "toxicity", "endotoxin",
        "purity", "sterility",
    ]
    genome_terms = ["complete genome", "genome sequence", "sequencing", "annotation"]

    if claim_type == "lifestyle_safety":
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=lifestyle_terms,
            include_all=[sample_terms],
            limit=50,
            sample=sample,
            claim_type=claim_type,
        )
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values)[:4]
        direct_matches = select_claim_support_matches(matches, {"direct_support"}, limit=4)
        risk_review_matches = [
            m for m in matches
            if m.get("paper_json_route") in {"weakens_score_claim", "requires_full_text_for_score_claim"}
        ][:4]
        context_matches = select_claim_support_matches(
            matches,
            {"risk_context", "technical_context", "engineering_context", "related_context", "general_context", "weak_context", "does_not_support_claim"},
            limit=4,
        )
        evidence = matches_to_paper_evidence(matches)
        pipeline_has_marker = any(values.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase"])

        if pipeline_has_marker and direct_matches:
            return add_paper_json_consistency(
                result,
                "supports",
                "Retrieved literature is consistent with the pipeline lifestyle/temperate-risk marker interpretation. This supports the risk penalty, not therapeutic priority.",
                matches_to_paper_evidence(direct_matches),
            )
        if pipeline_has_marker and context_matches:
            return add_paper_json_consistency(
                result,
                best_context_status(context_matches),
                "Retrieved literature provides related/contextual risk evidence, but direct sample-specific support for the marker should still be manually reviewed.",
                matches_to_paper_evidence(context_matches),
            )
        if (not pipeline_has_marker) and direct_matches:
            return add_paper_json_consistency(
                result,
                "supports",
                "Retrieved direct lytic/no-lysogeny/no-integrase literature is consistent with the score.json lifestyle-marker absence claim.",
                matches_to_paper_evidence(direct_matches),
                manual_review=False,
            )
        if (not pipeline_has_marker) and risk_review_matches:
            return add_paper_json_consistency(
                result,
                "requires_full_text",
                "Pipeline reports no lifestyle-risk markers, but retrieved sample-scoped literature mentions integration, lysogeny, or transduction-related terms. Treat this as a manual/full-text review trigger, not a contradiction by itself.",
                matches_to_paper_evidence(risk_review_matches),
                manual_review=True,
            )
        if (not pipeline_has_marker) and context_matches:
            return add_paper_json_consistency(
                result,
                "does_not_address",
                "Retrieved lifestyle-looking literature was methods, packaging, engineering, or weak context and did not directly validate natural lysogeny-marker absence.",
                matches_to_paper_evidence(context_matches),
                manual_review=True,
            )
        return add_paper_json_consistency(
            result,
            "does_not_address",
            "Loaded literature did not clearly address lifestyle/temperate marker consistency for this sample.",
        )

    if claim_type == "amr_virulence":
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=amr_terms,
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values)[:4]
        direct_matches = select_claim_support_matches(matches, {"direct_support"}, limit=4)
        context_matches = select_claim_support_matches(matches, {"risk_context", "related_context", "general_context", "weak_context"}, limit=4)
        rejected_matches = select_claim_support_matches(matches, {"does_not_support_claim", "content_mismatch", "metadata_contaminated", "non_target"}, limit=4)
        pipeline_has_marker = any(values.get(k) is True for k in ["amr", "virulence"])

        if pipeline_has_marker and direct_matches:
            status = "requires_full_text" if only_abstract_level(direct_matches) else "supports"
            return add_paper_json_consistency(
                result,
                status,
                "Retrieved sample-specific literature mentions AMR/virulence context consistent with the pipeline warning; full methods should be reviewed before interpretation.",
                matches_to_paper_evidence(direct_matches),
            )
        if pipeline_has_marker and context_matches:
            return add_paper_json_consistency(
                result,
                best_context_status(context_matches),
                "Retrieved literature provides related/contextual AMR/virulence evidence, but direct sample-specific support for the marker was not established.",
                matches_to_paper_evidence(context_matches),
            )
        if (not pipeline_has_marker) and direct_matches:
            result.setdefault("cautions", []).append(
                "Paper evidence directly addresses AMR/virulence screening, but score.json remains the source of the pipeline absence call."
            )
            return add_paper_json_consistency(
                result,
                "supports",
                "Retrieved direct screening/method evidence is consistent with the pipeline AMR/virulence absence claim.",
                matches_to_paper_evidence(direct_matches),
                manual_review=True,
            )
        if (not pipeline_has_marker) and matches:
            transduction_context = [
                m for m in matches
                if "transduction" in normalize_for_search(m.get("text", ""))
                or "gene transfer" in normalize_for_search(m.get("text", ""))
            ]
            if transduction_context:
                result.setdefault("cautions", []).append(
                    "Related risk context: transduction/gene-transfer evidence may increase caution, but it does not validate AMR/virulence gene absence."
                )
            return add_paper_json_consistency(
                result,
                "does_not_address",
                "Pipeline reports no AMR/virulence markers. Retrieved literature did not directly validate AMR/virulence screening for this exact phage; transduction/gene-transfer context is retained only as cautionary risk context.",
                matches_to_paper_evidence(rejected_matches or context_matches or matches),
                manual_review=True,
            )
        return add_paper_json_consistency(
            result,
            "does_not_address",
            "Loaded literature did not validate the pipeline AMR/virulence absence claim; treat it as pipeline-supported only.",
        )

    if claim_type == "host_evidence":
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=host_terms,
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values)[:4]
        direct_matches = select_claim_support_matches(matches, {"direct_support", "partial_support"}, limit=4)
        context_matches = select_claim_support_matches(matches, {"related_context", "general_context", "weak_context", "does_not_support_claim"}, limit=4)
        evidence = matches_to_paper_evidence(matches)

        if direct_matches:
            if any(m.get("claim_support_quality") == "partial_support" for m in direct_matches):
                status = "partially_supports"
            else:
                status = "requires_full_text" if only_abstract_level(direct_matches) else "partially_supports"
            result.setdefault("cautions", []).append(
                "Host evidence in papers does not automatically fill score.json host_evidence_score; target-strain applicability still needs extraction."
            )
            return add_paper_json_consistency(
                result,
                status,
                "Retrieved literature mentions host-range, receptor, or strain context for this sample, but exact host/target-strain support must be manually validated.",
                matches_to_paper_evidence(direct_matches),
            )
        if context_matches:
            return add_paper_json_consistency(
                result,
                best_context_status(context_matches),
                "Retrieved literature contains host-range context, but not enough direct sample-specific evidence to validate host range.",
                matches_to_paper_evidence(context_matches),
            )
        return add_paper_json_consistency(
            result,
            "missing",
            "Loaded literature did not clearly provide host-range or target-strain evidence.",
        )

    if claim_type == "therapeutic_interpretation":
        risk_matches = find_keyword_matches(
            evidence_chunks,
            include_any=lifestyle_terms,
            include_all=[sample_terms],
            limit=50,
            sample=sample,
            claim_type=claim_type,
        )
        risk_matches = annotate_claim_support(filter_sample_scoped_matches(risk_matches, sample), sample, claim_type, values)[:4]
        therapy_matches = find_keyword_matches(
            evidence_chunks,
            include_any=therapy_terms,
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        therapy_matches = annotate_claim_support(filter_sample_scoped_matches(therapy_matches, sample), sample, claim_type, values)[:4]
        general_safety_matches = find_keyword_matches(
            evidence_chunks,
            include_any=["quality and safety", "phage therapy", "safety requirements", "temperate", "transduction"],
            include_all=[["phage therapy", "bacteriophage therapy", "therapeutic bacteriophage", "safety"]],
            limit=2,
            sample=sample,
            claim_type=claim_type,
        )
        general_safety_matches = annotate_claim_support(general_safety_matches, sample, claim_type, values)
        direct_risk = select_claim_support_matches(risk_matches, {"direct_support", "risk_context"}, limit=4)
        direct_therapy = select_claim_support_matches(therapy_matches, {"direct_support"}, limit=4)
        context_therapy = select_claim_support_matches(therapy_matches, {"risk_context", "related_context", "general_context", "weak_context"}, limit=4)
        rejected_therapy = select_claim_support_matches(therapy_matches, {"does_not_support_claim", "content_mismatch", "metadata_contaminated", "non_target"}, limit=4)

        if result.get("verdict") == "CONTRADICTED" and direct_risk:
            return add_paper_json_consistency(
                result,
                "supports",
                "Retrieved literature supports the risk reason for manual review/exclusion. It does not support therapeutic suitability.",
                matches_to_paper_evidence(direct_risk),
            )
        if direct_therapy:
            status = "requires_full_text" if only_abstract_level(direct_therapy) else "partially_supports"
            return add_paper_json_consistency(
                result,
                status,
                "Retrieved sample-specific literature contains therapeutic-style evidence, but exact phage/host/assay validation is still incomplete.",
                matches_to_paper_evidence(direct_therapy),
            )
        if context_therapy:
            result.setdefault("cautions", []).append(
                "Therapeutic evidence contained contextual or risk-only chunks; these were not used as direct therapeutic-readiness support."
            )
            return add_paper_json_consistency(
                result,
                best_context_status(context_therapy),
                "Retrieved literature contains therapeutic context, but it is not direct validation for this exact phage.",
                matches_to_paper_evidence(context_therapy),
            )
        if rejected_therapy:
            result.setdefault("cautions", []).append(
                "Therapeutic evidence contained non-target or metadata-contaminated chunks; downgraded."
            )
            return add_paper_json_consistency(
                result,
                "does_not_address",
                "Retrieved therapeutic-looking chunks did not provide clean target-phage therapeutic support after claim routing.",
                matches_to_paper_evidence(rejected_therapy),
            )
        if general_safety_matches:
            return add_paper_json_consistency(
                result,
                "general_context",
                "Loaded general safety literature supports cautious interpretation of therapeutic readiness, but does not validate this phage as therapeutic.",
                matches_to_paper_evidence(general_safety_matches),
            )
        return add_paper_json_consistency(
            result,
            "missing",
            "Retrieved literature did not provide enough therapeutic-validation evidence.",
        )

    if claim_type in {"genome_quality", "annotation_completeness", "core_phage_biology"}:
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=genome_terms,
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values)[:3]
        direct_matches = select_claim_support_matches(matches, {"direct_support", "partial_support"}, limit=3)
        context_matches = select_claim_support_matches(matches, {"related_context", "general_context", "weak_context"}, limit=3)
        if direct_matches:
            return add_paper_json_consistency(
                result,
                "partially_supports",
                "Retrieved sample-specific literature provides genome/annotation/core context, but the primary verdict remains based on score.json metrics.",
                matches_to_paper_evidence(direct_matches),
                manual_review=False,
            )
        if context_matches:
            return add_paper_json_consistency(
                result,
                best_context_status(context_matches),
                "Retrieved literature provides genome/annotation context, but direct target-phage support was not established.",
                matches_to_paper_evidence(context_matches),
                manual_review=False,
            )
        return add_paper_json_consistency(
            result,
            "does_not_address",
            "This claim is primarily assessed from score.json / annotation-pipeline fields; loaded literature did not materially address it.",
            manual_review=False,
        )

    return add_paper_json_consistency(
        result,
        "does_not_address",
        "No claim-specific paper-vs-JSON consistency rule was available.",
        manual_review=False,
    )


def judge_claim_deterministically(claim_obj, internal_warnings, evidence_chunks):
    result = make_result(claim_obj)

    claim_type = claim_obj["claim_type"]
    values = claim_obj.get("report_values", {})
    warning_types = {w.get("warning_type") for w in internal_warnings}

    if claim_type == "genome_quality":
        completeness = values.get("completeness")
        contamination = values.get("contamination")
        n_contigs = values.get("n_contigs")

        if completeness == 100.0 and contamination == 0.0 and n_contigs == 1:
            result.update({
                "verdict": "SUPPORTED",
                "confidence": "high",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": False,
                "reasoning_summary": "Genome-quality metrics support a complete, low-contamination assembly.",
                "supporting_evidence": [
                    score_json_evidence(
                        "n_contigs=1, completeness=100.0%, contamination=0.0%."
                    )
                ]
            })
        else:
            result.update({
                "verdict": "PARTIALLY_SUPPORTED",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Genome quality is partially supported by pipeline metrics but requires review.",
                "supporting_evidence": [
                    score_json_evidence(f"Genome-quality values: {values}")
                ]
            })

    elif claim_type == "lifestyle_safety":
        has_marker = any([
            values.get("integrase") is True,
            values.get("lysogeny") is True,
            values.get("recombinase") is True,
            values.get("transposase") is True
        ])

        if has_marker:
            result.update({
                "verdict": "SUPPORTED",
                "confidence": "high",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Lifestyle-risk marker detection is supported by the pipeline and justifies manual review.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported lifestyle-marker values: {values}")
                ],
                "cautions": [
                    "This supports manual review or exclusion for natural therapeutic use; it does not imply poor assembly quality."
                ]
            })
        else:
            result.update({
                "verdict": "PIPELINE_SUPPORTED_ONLY",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": False,
                "reasoning_summary": "No lifestyle-risk markers were detected by the pipeline, but this is not absolute proof of absence.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported lifestyle-marker values: {values}")
                ]
            })

    elif claim_type == "amr_virulence":
        has_marker = any([
            values.get("amr") is True,
            values.get("virulence") is True
        ])

        if has_marker:
            result.update({
                "verdict": "SUPPORTED",
                "confidence": "high",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "AMR or virulence markers were detected by the pipeline.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported AMR/virulence values: {values}")
                ]
            })
        else:
            result.update({
                "verdict": "PIPELINE_SUPPORTED_ONLY",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "No AMR/virulence markers were detected by the pipeline, but this depends on database coverage and thresholds.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported AMR/virulence values: {values}")
                ],
                "missing_evidence": [
                    "AMR/virulence database names",
                    "database versions",
                    "search thresholds",
                    "manual review of borderline or hypothetical hits"
                ]
            })

    elif claim_type == "annotation_completeness":
        hypothetical_pct = values.get("hypothetical_pct")
        core = values.get("core_proteins_detected", {})

        if hypothetical_pct is not None and hypothetical_pct <= 35:
            result.update({
                "verdict": "PARTIALLY_SUPPORTED",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Annotation completeness is reasonable but still needs manual/database review.",
                "supporting_evidence": [
                    score_json_evidence(
                        f"Hypothetical protein percentage: {hypothetical_pct}; core proteins: {core}"
                    )
                ],
                "missing_evidence": [
                    "function-level review of hypothetical proteins",
                    "database versions and search thresholds"
                ]
            })
        else:
            result.update({
                "verdict": "NEEDS_MANUAL_REVIEW",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Annotation completeness requires manual review due to high or unavailable hypothetical-protein percentage.",
                "supporting_evidence": [
                    score_json_evidence(
                        f"Hypothetical protein percentage: {hypothetical_pct}; core proteins: {core}"
                    )
                ],
                "missing_evidence": [
                    "manual annotation review",
                    "reference-genome comparison"
                ]
            })

    elif claim_type == "core_phage_biology":
        all_core_present = all([
            values.get("terminase") is True,
            values.get("portal") is True,
            values.get("capsid_head") is True,
            values.get("tail") is True,
            values.get("lysis") is True
        ])

        if all_core_present:
            result.update({
                "verdict": "PARTIALLY_SUPPORTED",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Core proteins are detected, supporting biological consistency, but reference comparison is still needed.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported core-protein detections: {values}")
                ],
                "missing_evidence": [
                    "function-level validation of core protein annotations",
                    "reference-genome comparison"
                ]
            })
        else:
            result.update({
                "verdict": "NEEDS_MANUAL_REVIEW",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "One or more expected core proteins were not detected.",
                "supporting_evidence": [
                    score_json_evidence(f"Reported core-protein detections: {values}")
                ],
                "missing_evidence": [
                    "manual review of missing core proteins",
                    "BLAST/HMM search for missing expected proteins",
                    "reference-genome comparison"
                ]
            })

        if "temperate_phage_risk" in warning_types:
            result["cautions"].append(
                "Integrase/lysogeny markers affect therapeutic suitability, not the presence of core structural genes."
            )

    elif claim_type == "host_evidence":
        host_evidence_score = values.get("host_evidence_score")
        host_value = get_host_value(host_evidence_score)

        if host_value is None:
            result.update({
                "verdict": "DATA_GAP_CONFIRMED",
                "confidence": "high",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "The report confirms that host-range evidence is missing.",
                "supporting_evidence": [
                    score_json_evidence("host_evidence_score is null/missing.")
                ],
                "missing_evidence": [
                    "host metadata",
                    "strain-level host-range data",
                    "phenotypic killing assays"
                ]
            })
        else:
            result.update({
                "verdict": "PARTIALLY_SUPPORTED",
                "confidence": "medium",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Host evidence score is present but needs underlying metadata review.",
                "supporting_evidence": [
                    score_json_evidence(f"host_evidence_score: {host_evidence_score}")
                ],
                "missing_evidence": [
                    "manual review of host metadata",
                    "target-strain specificity"
                ]
            })

    elif claim_type == "therapeutic_interpretation":
        if "temperate_phage_risk" in warning_types or "safety_red_flag" in warning_types:
            result.update({
                "verdict": "CONTRADICTED",
                "confidence": "high",
                "evidence_level": "C_pipeline_report",
                "manual_review_required": True,
                "reasoning_summary": "Therapeutic readiness is contradicted/manual-review because genomic risk markers were detected.",
                "supporting_evidence": [
                    score_json_evidence(
                        "Therapeutic readiness is contradicted by detected safety red flags or temperate-phage markers."
                    )
                ],
                "missing_evidence": [
                    "manual review of temperate-phage markers",
                    "evidence of genetic engineering/removal of lysogeny functions if therapeutic use is considered",
                    "host-range evidence",
                    "phenotypic killing assays",
                    "transduction-risk assessment",
                    "production/purity evidence"
                ]
            })
        else:
            therapeutic_matches = detect_therapeutic_evidence(
                evidence_chunks,
                sample=claim_obj.get("sample")
            )
            direct_therapeutic_matches = [
                match for match in therapeutic_matches
                if match.get("claim_support_quality") == "direct_support"
                and match.get("paper_json_route") == "supports_score_claim"
            ]

            if direct_therapeutic_matches:
                result.update({
                    "verdict": "PARTIALLY_SUPPORTED",
                    "confidence": "medium",
                    "evidence_level": "B_full_text_or_abstract_indirect",
                    "manual_review_required": True,
                    "reasoning_summary": "Therapeutic relevance is partially supported by retrieved evidence, but not fully validated.",
                    "supporting_evidence": [
                        {
                            "source": match["source"],
                            "evidence_type": match["source_type"],
                            "citation": match["citation"],
                            "evidence_quality": match.get("evidence_quality", "unknown"),
                            "claim_support_quality": match.get("claim_support_quality", "unknown"),
                            "claim_support_reasons": match.get("claim_support_reasons", []),
                            "paper_json_route": match.get("paper_json_route", "does_not_address_score_claim"),
                            "route_reason": match.get("route_reason", ""),
                            "deterministic_claim_support_quality": match.get("deterministic_claim_support_quality", match.get("claim_support_quality", "unknown")),
                            "deterministic_paper_json_route": match.get("deterministic_paper_json_route", match.get("paper_json_route", "does_not_address_score_claim")),
                            "deterministic_route_reason": match.get("deterministic_route_reason", match.get("route_reason", "")),
                            "llm_judge_used": match.get("llm_judge_used", False),
                            "llm_judge_model": match.get("llm_judge_model"),
                            "llm_claim_support_quality": match.get("llm_claim_support_quality"),
                            "llm_paper_json_route": match.get("llm_paper_json_route"),
                            "llm_route_reason": match.get("llm_route_reason"),
                            "llm_paper_fact_used": match.get("llm_paper_fact_used"),
                            "llm_score_json_fact_used": match.get("llm_score_json_fact_used"),
                            "llm_quoted_trigger": match.get("llm_quoted_trigger"),
                            "llm_confidence": match.get("llm_confidence"),
                            "llm_judge_error": match.get("llm_judge_error"),
                            "llm_merge_rejected": match.get("llm_merge_rejected", False),
                            "metadata_warnings": match.get("metadata_warnings", []),
                            "downgrade_reasons": match.get("downgrade_reasons", []),
                            "summary": (
                                f"Matched categories: {', '.join(match['matched_categories'])}. "
                                f"Excerpt: {match['excerpt']}"
                            )
                        }
                        for match in direct_therapeutic_matches
                    ],
                    "missing_evidence": [
                        "manual confirmation that evidence refers to this exact phage",
                        "target-strain host-range evidence",
                        "phenotypic killing assays",
                        "transduction-risk assessment",
                        "production/purity evidence",
                        "preclinical or clinical validation if making therapy claims"
                    ]
                })
            else:
                if therapeutic_matches:
                    result.setdefault("cautions", []).append(
                        "Therapeutic-looking literature was retrieved, but it lacked clean direct target-phage therapeutic support after claim routing."
                    )
                result.update({
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "confidence": "high",
                    "evidence_level": "E_weak_or_missing",
                    "manual_review_required": True,
                    "reasoning_summary": "Therapeutic readiness cannot be concluded from genome annotation alone.",
                    "missing_evidence": [
                        "host-range evidence",
                        "phenotypic killing assays",
                        "transduction-risk assessment",
                        "preclinical or clinical validation",
                        "production/purity evidence"
                    ]
                })

    result = apply_literature_consistency_to_claim(result, claim_obj, evidence_chunks)
    return final_cleanup(result)


# ============================================================
# Confidence/profile
# ============================================================

def label_from_score(score):
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    if score > 0:
        return "low"
    return "none"


def evidence_quality_summary_from_claims(claim_results):
    buckets = {
        "direct_sample": [],
        "related_context": [],
        "general_context": [],
        "weak_context": [],
        "not_relevant": [],
        "unknown": [],
    }
    metadata_warnings = []
    downgraded = []

    for claim in claim_results:
        claim_id = claim.get("claim_id")
        claim_type = claim.get("claim_type")
        for ev in claim.get("paper_evidence_used", []):
            tier = ev.get("evidence_quality") or "unknown"
            item = {
                "claim_id": claim_id,
                "claim_type": claim_type,
                "source": ev.get("source"),
                "citation": ev.get("citation"),
                "evidence_type": ev.get("evidence_type"),
                "summary": ev.get("summary"),
                "metadata_warnings": ev.get("metadata_warnings", []),
                "downgrade_reasons": ev.get("downgrade_reasons", []),
                "claim_support_quality": ev.get("claim_support_quality", "unknown"),
                "claim_support_reasons": ev.get("claim_support_reasons", []),
                "paper_json_route": ev.get("paper_json_route", "does_not_address_score_claim"),
                "route_reason": ev.get("route_reason", ""),
                "deterministic_paper_json_route": ev.get("deterministic_paper_json_route", ev.get("paper_json_route", "does_not_address_score_claim")),
                "deterministic_claim_support_quality": ev.get("deterministic_claim_support_quality", ev.get("claim_support_quality", "unknown")),
                "llm_judge_used": ev.get("llm_judge_used", False),
                "llm_judge_model": ev.get("llm_judge_model"),
                "llm_paper_json_route": ev.get("llm_paper_json_route"),
                "llm_claim_support_quality": ev.get("llm_claim_support_quality"),
                "llm_route_reason": ev.get("llm_route_reason"),
                "llm_paper_fact_used": ev.get("llm_paper_fact_used"),
                "llm_score_json_fact_used": ev.get("llm_score_json_fact_used"),
                "llm_judge_error": ev.get("llm_judge_error"),
                "llm_merge_rejected": ev.get("llm_merge_rejected", False),
            }
            buckets.setdefault(tier, []).append(item)

            if item["metadata_warnings"]:
                metadata_warnings.append(item)
            if (
                tier in {"weak_context", "not_relevant"}
                or item["downgrade_reasons"]
                or item["claim_support_quality"] in {
                    "weak_context", "metadata_contaminated", "content_mismatch",
                    "non_target", "does_not_support_claim", "technical_context",
                    "engineering_context",
                }
            ):
                downgraded.append(item)

        for ev in claim.get("supporting_evidence", []):
            if ev.get("source") == "score.json":
                continue
            tier = ev.get("evidence_quality") or "unknown"
            item = {
                "claim_id": claim_id,
                "claim_type": claim_type,
                "source": ev.get("source"),
                "citation": ev.get("citation"),
                "evidence_type": ev.get("evidence_type"),
                "summary": ev.get("summary"),
                "metadata_warnings": ev.get("metadata_warnings", []),
                "downgrade_reasons": ev.get("downgrade_reasons", []),
                "claim_support_quality": ev.get("claim_support_quality", "unknown"),
                "claim_support_reasons": ev.get("claim_support_reasons", []),
                "paper_json_route": ev.get("paper_json_route", "does_not_address_score_claim"),
                "route_reason": ev.get("route_reason", ""),
                "deterministic_paper_json_route": ev.get("deterministic_paper_json_route", ev.get("paper_json_route", "does_not_address_score_claim")),
                "deterministic_claim_support_quality": ev.get("deterministic_claim_support_quality", ev.get("claim_support_quality", "unknown")),
                "llm_judge_used": ev.get("llm_judge_used", False),
                "llm_judge_model": ev.get("llm_judge_model"),
                "llm_paper_json_route": ev.get("llm_paper_json_route"),
                "llm_claim_support_quality": ev.get("llm_claim_support_quality"),
                "llm_route_reason": ev.get("llm_route_reason"),
                "llm_paper_fact_used": ev.get("llm_paper_fact_used"),
                "llm_score_json_fact_used": ev.get("llm_score_json_fact_used"),
                "llm_judge_error": ev.get("llm_judge_error"),
                "llm_merge_rejected": ev.get("llm_merge_rejected", False),
            }
            buckets.setdefault(tier, []).append(item)

            if (
                tier in {"weak_context", "not_relevant"}
                or item["downgrade_reasons"]
                or item["claim_support_quality"] in {
                    "weak_context", "metadata_contaminated", "content_mismatch",
                    "non_target", "does_not_support_claim", "technical_context",
                    "engineering_context",
                }
            ):
                downgraded.append(item)

    counts = {tier: len(items) for tier, items in buckets.items()}
    reliability_warnings = []

    if counts.get("weak_context", 0) or counts.get("not_relevant", 0):
        reliability_warnings.append(
            "Some retrieved evidence was downgraded because it was weakly related or mismatched."
        )
    if metadata_warnings:
        reliability_warnings.append(
            "Some evidence metadata looked inconsistent with the target phage or had suspicious identifier formatting."
        )
    if downgraded:
        reliability_warnings.append(
            "Some direct-looking records were reclassified at claim-support level and not used as direct support."
        )

    claim_support_rejected = [
        item for item in downgraded
        if item.get("claim_support_quality") in {
            "metadata_contaminated", "content_mismatch", "non_target",
            "does_not_support_claim", "weak_context", "technical_context",
            "engineering_context",
        }
    ]

    claim_support_counts = {}
    llm_disagreements = []
    llm_errors = []
    for bucket_items in buckets.values():
        for item in bucket_items:
            key = item.get("claim_support_quality") or "unknown"
            claim_support_counts[key] = claim_support_counts.get(key, 0) + 1
            if item.get("llm_judge_error"):
                llm_errors.append(item)
            if (
                item.get("llm_judge_used")
                and item.get("llm_paper_json_route")
                and item.get("deterministic_paper_json_route") != item.get("llm_paper_json_route")
            ):
                llm_disagreements.append(item)

    return {
        "counts": counts,
        "claim_support_counts": claim_support_counts,
        "direct_sample": buckets.get("direct_sample", []),
        "related_context": buckets.get("related_context", []),
        "general_context": buckets.get("general_context", []),
        "weak_context": buckets.get("weak_context", []),
        "not_relevant": buckets.get("not_relevant", []),
        "unknown": buckets.get("unknown", []),
        "metadata_warnings": metadata_warnings,
        "downgraded_evidence": downgraded,
        "claim_support_rejected": claim_support_rejected,
        "llm_disagreements": llm_disagreements,
        "llm_errors": llm_errors,
        "reliability_warnings": reliability_warnings,
    }


def literature_score_from_quality(paper_refs, evidence_status):
    if not paper_refs:
        if evidence_status.get("total_full_text_source_count", 0) > 0:
            return 0.20
        if evidence_status.get("abstract_text_count", 0) > 0:
            return 0.12
        return 0.0

    best_by_source = {}
    tier_weights = {
        "direct_sample": 0.28,
        "related_context": 0.14,
        "general_context": 0.08,
        "weak_context": 0.03,
        "not_relevant": 0.0,
        "unknown": 0.04,
    }
    claim_support_weights = {
        "direct_support": 0.30,
        "partial_support": 0.14,
        "risk_context": 0.10,
        "technical_context": 0.06,
        "engineering_context": 0.05,
        "related_context": 0.08,
        "general_context": 0.04,
        "weak_context": 0.015,
        "metadata_contaminated": 0.0,
        "content_mismatch": 0.0,
        "non_target": 0.0,
        "does_not_support_claim": 0.0,
        "unknown": None,
    }
    route_weights = {
        "supports_score_claim": 0.30,
        "partially_supports_score_claim": 0.16,
        "supports_risk_penalty": 0.14,
        "supports_context_only": 0.05,
        "supports_therapeutic_context_only": 0.04,
        "technical_context": 0.025,
        "engineering_context": 0.025,
        "requires_full_text_for_score_claim": 0.06,
        "does_not_address_score_claim": 0.0,
        "rejected_for_this_claim": 0.0,
        "weakens_score_claim": -0.05,
        "contradicts_score_claim": -0.12,
    }
    type_bonus = {
        "pdf_full_text": 0.07,
        "retrieved_full_text": 0.06,
        "manual_text": 0.05,
        "abstract_or_metadata_text": 0.0,
    }

    for ref in paper_refs:
        source = ref.get("source") or ref.get("citation")
        if not source:
            continue
        tier = ref.get("evidence_quality") or "unknown"
        claim_support = ref.get("claim_support_quality") or "unknown"
        route = ref.get("paper_json_route") or "does_not_address_score_claim"
        claim_weight = claim_support_weights.get(claim_support)
        route_weight = route_weights.get(route, 0.0)
        base = tier_weights.get(tier, 0.0) if claim_weight is None else claim_weight
        if route in {"does_not_address_score_claim", "rejected_for_this_claim"}:
            base = 0.0
        elif route_weight >= 0:
            base = min(base, route_weight) if claim_support != "direct_support" else min(base, route_weight + 0.05)
        else:
            base = route_weight
        score = base + type_bonus.get(ref.get("evidence_type"), 0.0)
        if ref.get("metadata_warnings"):
            score = max(0.0, score - 0.06)
        if ref.get("downgrade_reasons") and tier != "direct_sample":
            score = max(0.0, score - 0.02)
        if claim_support in {"metadata_contaminated", "content_mismatch", "non_target", "does_not_support_claim"}:
            score = 0.0
        if route in {"does_not_address_score_claim", "rejected_for_this_claim"}:
            score = 0.0
        if route in {"weakens_score_claim", "contradicts_score_claim"}:
            score = min(score, 0.0)

        best_by_source[source] = max(best_by_source.get(source, 0.0), score)

    # Prefer a few strong sources; avoid letting dozens of weak hits inflate confidence.
    sorted_scores = sorted(best_by_source.values(), reverse=True)
    literature_score = sum(sorted_scores[:5])

    weak_count = sum(1 for r in paper_refs if (r.get("evidence_quality") or "unknown") in {"weak_context", "not_relevant"})
    metadata_warning_count = sum(1 for r in paper_refs if r.get("metadata_warnings"))
    mismatch_count = sum(
        1 for r in paper_refs
        if r.get("claim_support_quality") in {"metadata_contaminated", "content_mismatch", "non_target"}
        or set(r.get("metadata_warnings", [])) & {
            "title_body_topic_mismatch", "query_only_sample_match",
            "reference_list_or_citation_contamination", "non_phage_T3_context",
            "body_lacks_target_phage",
        }
    )
    direct_support_count = sum(1 for r in paper_refs if r.get("claim_support_quality") == "direct_support")
    direct_non_genome_count = sum(
        1 for r in paper_refs
        if r.get("claim_support_quality") == "direct_support"
        and r.get("claim_type") not in {"genome_quality", "annotation_completeness", "core_phage_biology"}
    )
    clean_direct_safety_count = sum(
        1 for r in paper_refs
        if r.get("claim_support_quality") == "direct_support"
        and r.get("paper_json_route") == "supports_score_claim"
        and r.get("claim_type") in {"lifestyle_safety", "amr_virulence", "host_evidence", "therapeutic_interpretation"}
        and not r.get("metadata_warnings")
    )
    direct_genome_only_count = sum(
        1 for r in paper_refs
        if r.get("claim_support_quality") == "direct_support"
        and r.get("claim_type") in {"genome_quality", "annotation_completeness", "core_phage_biology"}
    )
    rejected_claim_support_count = sum(
        1 for r in paper_refs
        if r.get("claim_support_quality") in {
            "metadata_contaminated", "content_mismatch", "non_target",
            "does_not_support_claim", "weak_context",
        }
    )
    context_or_rejected_count = sum(
        1 for r in paper_refs
        if r.get("paper_json_route") in {
            "does_not_address_score_claim", "rejected_for_this_claim",
            "supports_context_only", "supports_therapeutic_context_only",
        }
        or r.get("claim_support_quality") in {
            "technical_context", "engineering_context", "general_context",
            "weak_context", "does_not_support_claim", "non_target",
            "metadata_contaminated", "content_mismatch",
        }
    )

    penalty = min(0.20, 0.025 * weak_count + 0.035 * metadata_warning_count)
    literature_score = max(0.0, literature_score - penalty)

    if mismatch_count > 0:
        literature_score = min(literature_score, 0.65)
    if rejected_claim_support_count > 0:
        literature_score = min(literature_score, 0.65)
    if paper_refs and context_or_rejected_count / len(paper_refs) >= 0.60:
        literature_score = min(literature_score, 0.45)
    if clean_direct_safety_count == 0:
        literature_score = min(literature_score, 0.60)
    if direct_genome_only_count > 0 and clean_direct_safety_count == 0:
        literature_score = min(literature_score, 0.65)
    if direct_support_count == 0:
        literature_score = min(literature_score, 0.40)
    elif direct_non_genome_count == 0:
        literature_score = min(literature_score, 0.65)

    return min(0.85, literature_score)


def calculate_validation_profile(claim_results, internal_warnings, chunks):
    pipeline_weights = {
        "SUPPORTED": 1.0,
        "PARTIALLY_SUPPORTED": 0.65,
        "PIPELINE_SUPPORTED_ONLY": 0.55,
        "NEEDS_MANUAL_REVIEW": 0.30,
        "CONTRADICTED": 0.30,
        "INSUFFICIENT_EVIDENCE": 0.10,
        "DATA_GAP_CONFIRMED": 0.0,
    }

    pipeline_claim_types = {
        "genome_quality",
        "lifestyle_safety",
        "amr_virulence",
        "annotation_completeness",
        "core_phage_biology",
    }

    pipeline_scores = []

    for item in claim_results:
        if item.get("claim_type") in pipeline_claim_types:
            pipeline_scores.append(pipeline_weights.get(item.get("verdict"), 0.2))

    pipeline_score = sum(pipeline_scores) / len(pipeline_scores) if pipeline_scores else 0.0

    paper_refs = []
    for item in claim_results:
        paper_refs.extend([
            ev
            for ev in item.get("supporting_evidence", [])
            if ev.get("source") != "score.json"
        ])
        paper_refs.extend(item.get("paper_evidence_used", []))

    evidence_status = evidence_status_from_chunks(chunks)
    evidence_quality_summary = evidence_quality_summary_from_claims(claim_results)
    literature_score = literature_score_from_quality(paper_refs, evidence_status)

    therapeutic_claim = next(
        (c for c in claim_results if c.get("claim_type") == "therapeutic_interpretation"),
        None
    )

    if therapeutic_claim:
        tv = therapeutic_claim.get("verdict")
        therapeutic_direct_support = any(
            ev.get("claim_support_quality") == "direct_support"
            for ev in (
                therapeutic_claim.get("supporting_evidence", [])
                + therapeutic_claim.get("paper_evidence_used", [])
            )
            if ev.get("source") != "score.json"
        )
        if tv == "CONTRADICTED":
            therapeutic_status = "contradicted_or_manual_review"
            therapeutic_score = 0.0
        elif tv == "PARTIALLY_SUPPORTED":
            therapeutic_status = "partially_supported"
            therapeutic_score = 0.45
        elif tv == "INSUFFICIENT_EVIDENCE":
            therapeutic_status = "insufficient_evidence"
            therapeutic_score = 0.10
        else:
            therapeutic_status = "manual_review"
            therapeutic_score = 0.20

        if not therapeutic_direct_support and therapeutic_status != "contradicted_or_manual_review":
            therapeutic_score = min(therapeutic_score, 0.10)
            if therapeutic_status == "partially_supported":
                therapeutic_status = "insufficient_evidence"
    else:
        therapeutic_status = "unknown"
        therapeutic_score = 0.0

    if therapeutic_status == "insufficient_evidence":
        literature_score = min(literature_score, 0.60)

    amr_claim = next(
        (c for c in claim_results if c.get("claim_type") == "amr_virulence"),
        None,
    )
    if amr_claim and amr_claim.get("verdict") == "PIPELINE_SUPPORTED_ONLY":
        has_amr_direct_support = any(
            ev.get("claim_support_quality") == "direct_support"
            and ev.get("paper_json_route") == "supports_score_claim"
            for ev in amr_claim.get("paper_evidence_used", [])
        )
        if not has_amr_direct_support:
            literature_score = min(literature_score, 0.60)

    # Legacy combined score used by compare_scores.py.
    # If there is no literature, do not let pipeline-only evidence look like full evidence validation.
    if literature_score == 0:
        combined_score = min(pipeline_score, 0.40)
    else:
        combined_score = 0.55 * pipeline_score + 0.45 * literature_score

    warning_types = {w.get("warning_type") for w in internal_warnings}

    if "safety_red_flag" in warning_types:
        combined_score = min(combined_score, 0.45)
    if "temperate_phage_risk" in warning_types:
        combined_score = min(combined_score, 0.45)

    return {
        "pipeline_confidence": {
            "score": round(pipeline_score, 3),
            "label": label_from_score(pipeline_score),
            "explanation": "Confidence in interpreting score.json / annotation-pipeline outputs."
        },
        "literature_confidence": {
            "score": round(literature_score, 3),
            "label": label_from_score(literature_score),
            "explanation": "Confidence from retrieved abstracts or full-text papers."
        },
        "therapeutic_readiness": {
            "score": round(therapeutic_score, 3),
            "status": therapeutic_status,
            "explanation": "Therapeutic readiness is separate from genome quality and genomic safety."
        },
        "evidence_confidence": {
            "score": round(combined_score, 3),
            "label": label_from_score(combined_score),
            "explanation": (
                "Legacy combined evidence confidence. It is capped when evidence is pipeline-only "
                "or when hard safety/temperate-phage warnings are present."
            )
        },
        "evidence_status": evidence_status,
        "evidence_quality_summary": evidence_quality_summary
    }


def classify_validated_priority(score_json, validation_profile, internal_warnings):
    genomic_safety = get_score_value(score_json.get("genomic_safety_score"))
    evidence_label = validation_profile["evidence_confidence"]["label"]

    if genomic_safety is None:
        genomic_label = "unknown"
    elif genomic_safety >= 0.75:
        genomic_label = "high_genomic_safety"
    elif genomic_safety >= 0.45:
        genomic_label = "medium_genomic_safety"
    else:
        genomic_label = "low_genomic_safety"

    warning_types = {w.get("warning_type") for w in internal_warnings}

    if "safety_red_flag" in warning_types:
        priority = "safety_red_flag_manual_review"
    elif "temperate_phage_risk" in warning_types:
        priority = "temperate_risk_manual_review"
    elif validation_profile.get("therapeutic_readiness", {}).get("status") == "insufficient_evidence" and genomic_label == "high_genomic_safety":
        priority = "promising_but_under_validated"
    elif genomic_label == "high_genomic_safety" and evidence_label == "high":
        priority = "strong_genomic_candidate_high_evidence_confidence"
    elif genomic_label == "high_genomic_safety" and evidence_label in {"medium", "low", "none"}:
        priority = "promising_but_under_validated"
    elif genomic_label == "medium_genomic_safety" and evidence_label == "high":
        priority = "mixed_candidate_requires_review"
    elif genomic_label == "low_genomic_safety":
        priority = "low_genomic_safety_candidate"
    else:
        priority = "insufficient_information"

    return {
        "genomic_safety_label": genomic_label,
        "evidence_confidence_label": evidence_label,
        "validated_priority_class": priority
    }


# ============================================================
# References + report text
# ============================================================

def collect_evidence_references(claim_results):
    refs = []

    for claim in claim_results:
        claim_id = claim.get("claim_id")
        claim_type = claim.get("claim_type")
        verdict = claim.get("verdict")

        for ev in claim.get("supporting_evidence", []):
            source = ev.get("source")
            citation = ev.get("citation")
            summary = ev.get("summary")
            evidence_type = ev.get("evidence_type")

            if source:
                refs.append({
                    "claim_id": claim_id,
                    "claim_type": claim_type,
                    "verdict": verdict,
                    "source": source,
                    "citation": citation or source,
                    "evidence_type": evidence_type,
                    "summary": summary,
                    "evidence_quality": ev.get("evidence_quality", "unknown"),
                    "claim_support_quality": ev.get("claim_support_quality", "unknown"),
                    "claim_support_reasons": ev.get("claim_support_reasons", []),
                    "paper_json_route": ev.get("paper_json_route", "does_not_address_score_claim"),
                    "route_reason": ev.get("route_reason", ""),
                    "deterministic_claim_support_quality": ev.get("deterministic_claim_support_quality", ev.get("claim_support_quality", "unknown")),
                    "deterministic_paper_json_route": ev.get("deterministic_paper_json_route", ev.get("paper_json_route", "does_not_address_score_claim")),
                    "deterministic_route_reason": ev.get("deterministic_route_reason", ev.get("route_reason", "")),
                    "llm_judge_used": ev.get("llm_judge_used", False),
                    "llm_judge_model": ev.get("llm_judge_model"),
                    "llm_claim_support_quality": ev.get("llm_claim_support_quality"),
                    "llm_paper_json_route": ev.get("llm_paper_json_route"),
                    "llm_route_reason": ev.get("llm_route_reason"),
                    "llm_paper_fact_used": ev.get("llm_paper_fact_used"),
                    "llm_score_json_fact_used": ev.get("llm_score_json_fact_used"),
                    "llm_quoted_trigger": ev.get("llm_quoted_trigger"),
                    "llm_confidence": ev.get("llm_confidence"),
                    "llm_judge_error": ev.get("llm_judge_error"),
                    "llm_merge_rejected": ev.get("llm_merge_rejected", False),
                    "metadata_warnings": ev.get("metadata_warnings", []),
                    "downgrade_reasons": ev.get("downgrade_reasons", []),
                })

        for ev in claim.get("paper_evidence_used", []):
            source = ev.get("source")
            citation = ev.get("citation")
            summary = ev.get("summary")
            evidence_type = ev.get("evidence_type")

            if source:
                refs.append({
                    "claim_id": claim_id,
                    "claim_type": claim_type,
                    "verdict": verdict,
                    "source": source,
                    "citation": citation or source,
                    "evidence_type": evidence_type,
                    "summary": summary,
                    "evidence_quality": ev.get("evidence_quality", "unknown"),
                    "claim_support_quality": ev.get("claim_support_quality", "unknown"),
                    "claim_support_reasons": ev.get("claim_support_reasons", []),
                    "paper_json_route": ev.get("paper_json_route", "does_not_address_score_claim"),
                    "route_reason": ev.get("route_reason", ""),
                    "deterministic_claim_support_quality": ev.get("deterministic_claim_support_quality", ev.get("claim_support_quality", "unknown")),
                    "deterministic_paper_json_route": ev.get("deterministic_paper_json_route", ev.get("paper_json_route", "does_not_address_score_claim")),
                    "deterministic_route_reason": ev.get("deterministic_route_reason", ev.get("route_reason", "")),
                    "llm_judge_used": ev.get("llm_judge_used", False),
                    "llm_judge_model": ev.get("llm_judge_model"),
                    "llm_claim_support_quality": ev.get("llm_claim_support_quality"),
                    "llm_paper_json_route": ev.get("llm_paper_json_route"),
                    "llm_route_reason": ev.get("llm_route_reason"),
                    "llm_paper_fact_used": ev.get("llm_paper_fact_used"),
                    "llm_score_json_fact_used": ev.get("llm_score_json_fact_used"),
                    "llm_quoted_trigger": ev.get("llm_quoted_trigger"),
                    "llm_confidence": ev.get("llm_confidence"),
                    "llm_judge_error": ev.get("llm_judge_error"),
                    "llm_merge_rejected": ev.get("llm_merge_rejected", False),
                    "metadata_warnings": ev.get("metadata_warnings", []),
                    "downgrade_reasons": ev.get("downgrade_reasons", []),
                    "reference_role": "paper_json_consistency"
                })

    seen = set()
    unique = []

    for ref in refs:
        key = (ref["claim_id"], ref["citation"], ref["summary"])
        if key not in seen:
            unique.append(ref)
            seen.add(key)

    return unique


def paper_refs_only(refs):
    return [r for r in refs if r.get("source") != "score.json"]


def generate_short_description(sample, score_json, validation_profile, classification, warnings, refs, score_audit):
    raw = score_json.get("raw_fields", {})
    warning_types = [w.get("warning_type") for w in warnings]
    paper_refs = paper_refs_only(refs)
    evidence_status = validation_profile["evidence_status"]
    score_info = score_audit.get("score_audit", {})

    if raw.get("integrase") is True or raw.get("lysogeny") is True:
        safety_phrase = "temperate-phage markers were detected"
    else:
        safety_phrase = "no integrase/lysogeny markers were detected by the pipeline"

    if raw.get("amr") is True or raw.get("virulence") is True:
        amr_phrase = "AMR/virulence markers were detected"
    else:
        amr_phrase = "no AMR/virulence markers were detected by the pipeline"

    literature_status = score_info.get("literature_consistency", "unknown")
    arithmetic_status = score_info.get("arithmetic_status", "unknown")

    if paper_refs:
        paper_phrase = f"{len(paper_refs)} paper/abstract-based evidence reference(s) were linked to claim interpretation"
    else:
        paper_phrase = (
            f"no paper-based claim support was used; evidence loaded was "
            f"{evidence_status.get('total_full_text_source_count', evidence_status['full_text_pdf_count'])} full-text source(s) and "
            f"{evidence_status['abstract_text_count']} abstract/text file(s)"
        )

    summary = (
        f"{sample} has a {classification.get('genomic_safety_label')} classification and is assigned "
        f"'{classification.get('validated_priority_class')}'. The reported genomic score is "
        f"{score_info.get('reported_genomic_safety_score')} and the score arithmetic is "
        f"{arithmetic_status}. Literature consistency is {literature_status}. "
        f"Key point: {safety_phrase}; {amr_phrase}; {paper_phrase}."
    )

    if score_info.get("score_interpretation"):
        summary += " " + score_info["score_interpretation"]

    if "temperate_phage_risk" in warning_types:
        summary += (
            " It is not ranked low because the assembly is poor; it is ranked low because "
            "the genome contains temperate/lysogeny-associated markers."
        )

    return summary


# ============================================================
# Markdown writer
# ============================================================

def write_markdown_report(out_md: Path, backend_payload: dict):
    sample = backend_payload["phage_id"]
    claim_results = backend_payload["claim_audits"]
    classification = backend_payload["classification"]
    validation_profile = backend_payload["evidence_validation"]["validation_profile"]
    refs = backend_payload["evidence_validation"]["evidence_references"]
    paper_refs = paper_refs_only(refs)

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# Evidence Audit: {sample}\n\n")

        f.write("## Summary\n\n")
        f.write(backend_payload["human_readable"]["text_description"])
        f.write("\n\n")

        f.write("## Validation Profile\n\n")
        f.write(f"- **Priority class:** {classification.get('validated_priority_class')}\n")
        f.write(f"- **Genomic safety:** {classification.get('genomic_safety_label')}\n")
        f.write(
            f"- **Pipeline confidence:** {validation_profile['pipeline_confidence']['label']} "
            f"({validation_profile['pipeline_confidence']['score']})\n"
        )
        f.write(
            f"- **Literature confidence:** {validation_profile['literature_confidence']['label']} "
            f"({validation_profile['literature_confidence']['score']})\n"
        )
        f.write(
            f"- **Therapeutic readiness:** {validation_profile['therapeutic_readiness']['status']} "
            f"({validation_profile['therapeutic_readiness']['score']})\n"
        )
        f.write(
            f"- **Combined evidence confidence:** {validation_profile['evidence_confidence']['label']} "
            f"({validation_profile['evidence_confidence']['score']})\n\n"
        )

        f.write("## Score Reliability\n\n")
        score_reliability = backend_payload.get("score_reliability", {})
        f.write(f"- **Reported genomic score:** {score_reliability.get('reported_score')}\n")
        f.write(f"- **Recomputed genomic score:** {score_reliability.get('recomputed_score')}\n")
        f.write(f"- **Arithmetic status:** {score_reliability.get('score_arithmetic_status')}\n")
        f.write(f"- **Pipeline input status:** {score_reliability.get('input_support_status')}\n")
        f.write(f"- **Literature consistency:** {score_reliability.get('literature_consistency')}\n")
        f.write(f"- **Interpretation:** {score_reliability.get('interpretation')}\n\n")

        f.write("## Evidence Loaded\n\n")
        status = validation_profile["evidence_status"]
        f.write(f"- Full-text PDFs loaded: {status['full_text_pdf_count']}\n")
        f.write(f"- Retrieved full-text TXT/XML files loaded: {status.get('retrieved_full_text_count', 0)}\n")
        f.write(f"- Manual text files loaded: {status.get('manual_text_count', 0)}\n")
        f.write(f"- Total full-text sources loaded: {status.get('total_full_text_source_count', status['full_text_pdf_count'])}\n")
        f.write(f"- Abstract/text files loaded: {status['abstract_text_count']}\n")
        f.write(f"- Manual evidence sources from papers/: {status.get('manual_evidence_source_count', 0)}\n")
        f.write(f"- Sample-specific abstracts: {status['sample_specific_abstract_count']}\n")
        f.write(f"- Shared/general abstracts: {status['shared_general_abstract_count']}\n")
        f.write(f"- Paper-based claim references used: {len(paper_refs)}\n\n")

        if not paper_refs:
            f.write("> No paper-based evidence was used to support claim-level conclusions in this run. This report is mainly a pipeline interpretation, not a literature-validated audit.\n\n")

        quality_summary = validation_profile.get("evidence_quality_summary", {})
        reliability_warnings = quality_summary.get("reliability_warnings", [])
        if reliability_warnings:
            f.write("## Evidence Reliability Warnings\n\n")
            for warning in reliability_warnings:
                f.write(f"- {warning}\n")
            counts = quality_summary.get("counts", {})
            claim_support_counts = quality_summary.get("claim_support_counts", {})
            f.write(
                f"- Evidence quality counts: direct={counts.get('direct_sample', 0)}, "
                f"related={counts.get('related_context', 0)}, general={counts.get('general_context', 0)}, "
                f"weak={counts.get('weak_context', 0)}, rejected={counts.get('not_relevant', 0)}.\n\n"
            )
            f.write("### Claim-routing warnings\n\n")
            if claim_support_counts.get("does_not_support_claim", 0):
                f.write("- Some records did not support the specific claim they were retrieved for and were not used as direct support.\n")
            if claim_support_counts.get("risk_context", 0):
                f.write("- AMR/virulence or therapeutic evidence contained transduction-risk context; it was routed as cautionary risk context, not AMR/virulence absence or therapeutic-readiness support.\n")
            if (
                claim_support_counts.get("metadata_contaminated", 0)
                or claim_support_counts.get("content_mismatch", 0)
                or claim_support_counts.get("non_target", 0)
            ):
                f.write("- Therapeutic evidence contained non-target or metadata-contaminated chunks; downgraded.\n")
            if quality_summary.get("claim_support_rejected"):
                f.write("- Some direct_sample records were reclassified at claim-support level.\n")
            f.write("\n")

        llm_disagreements = quality_summary.get("llm_disagreements", [])
        llm_errors = quality_summary.get("llm_errors", [])
        if llm_disagreements or llm_errors:
            f.write("## Evidence Routing Warnings\n\n")
            if llm_disagreements:
                f.write("### LLM / deterministic disagreements\n\n")
                for item in llm_disagreements[:12]:
                    f.write(
                        f"- **{item.get('claim_id')}** — deterministic_route={item.get('deterministic_paper_json_route')} — "
                        f"llm_route={item.get('llm_paper_json_route')} — final_route={item.get('paper_json_route')} — "
                        f"{item.get('citation') or item.get('source')}: {compact_text(item.get('llm_route_reason') or item.get('route_reason'))}\n"
                    )
                if len(llm_disagreements) > 12:
                    f.write(f"- ... {len(llm_disagreements) - 12} more omitted from Markdown.\n")
                f.write("\n")
            if llm_errors:
                f.write("### LLM fallback events\n\n")
                f.write(f"- LLM judge fell back to deterministic routing for {len(llm_errors)} item(s); full exception details are stored in backend JSON.\n")
                sample_sources = [item.get("citation") or item.get("source") for item in llm_errors[:6]]
                sample_sources = [src for src in sample_sources if src]
                if sample_sources:
                    f.write(f"- Affected sources: {', '.join(compact_text(src, 80) for src in sample_sources)}.\n")
                f.write("\n")

        f.write("## Internal Warnings\n\n")
        warnings = backend_payload["internal_consistency_warnings"]
        if warnings:
            for w in warnings:
                f.write(f"- **{w.get('warning_type')}** ({w.get('severity')}): {w.get('message')}\n")
        else:
            f.write("- No internal consistency warnings generated.\n")

        f.write("\n## Claim Results\n\n")
        f.write("| Claim | Verdict | Paper-vs-JSON | Confidence | Manual review | Reason |\n")
        f.write("|---|---|---|---|---|---|\n")

        for item in claim_results:
            reason = item.get("reasoning_summary", "").replace("\n", " ")
            if len(reason) > 160:
                reason = reason[:157] + "..."
            paper_consistency = item.get("paper_json_consistency", {})
            paper_status = paper_consistency.get("status", item.get("literature_consistency"))
            route_counts = paper_consistency.get("routes", {})
            active_routes = [f"{route}:{count}" for route, count in route_counts.items() if count]
            if active_routes:
                paper_status = f"{paper_status} ({', '.join(active_routes)})"

            f.write(
                f"| {item.get('claim_id')} | {item.get('verdict')} | "
                f"{paper_status} | {item.get('confidence')} | {item.get('manual_review_required')} | {reason} |\n"
            )

        f.write("\n## Paper Evidence References\n\n")
        if paper_refs:
            for ref in paper_refs:
                reasons = []
                reasons.extend(ref.get("downgrade_reasons", []))
                reasons.extend(ref.get("metadata_warnings", []))
                reasons.extend(ref.get("claim_support_reasons", []))
                reason_text = f" Reasons: {'; '.join(reasons)}." if reasons else ""
                route_reason = ref.get("route_reason") or ""
                route_text = f" — paper_json_route={ref.get('paper_json_route', 'does_not_address_score_claim')}"
                route_text += f" — llm_judge_used={str(bool(ref.get('llm_judge_used'))).lower()}"
                if ref.get("llm_judge_used"):
                    route_text += (
                        f" — deterministic_route={ref.get('deterministic_paper_json_route')} "
                        f"— llm_route={ref.get('llm_paper_json_route')}"
                    )
                if route_reason:
                    route_text += f" — Route reason: {compact_text(route_reason)}"
                f.write(
                    f"- **{ref['claim_id']}** — evidence_quality={ref.get('evidence_quality', 'unknown')} — "
                    f"claim_support_quality={ref.get('claim_support_quality', 'unknown')} — "
                    f"{route_text} — {ref['evidence_type']} — {ref['citation']}: {compact_text(ref['summary'])}{reason_text}\n"
                )
        else:
            f.write("- No paper/abstract evidence references were used for claim support.\n")

        f.write("\n## Evidence Quality Breakdown\n\n")
        sections = [
            ("Direct sample-specific evidence", "direct_sample"),
            ("Related/contextual evidence", "related_context"),
            ("General background evidence", "general_context"),
            ("Rejected or downgraded evidence", "weak_context"),
            ("Rejected as not relevant", "not_relevant"),
            ("Claim-support rejected/downgraded evidence", "claim_support_rejected"),
        ]
        for title, key in sections:
            items = quality_summary.get(key, [])
            f.write(f"### {title}\n\n")
            if not items:
                f.write("- None.\n\n")
                continue

            for item in items[:12]:
                reasons = []
                reasons.extend(item.get("downgrade_reasons", []))
                reasons.extend(item.get("metadata_warnings", []))
                reasons.extend(item.get("claim_support_reasons", []))
                reason_text = f" Reason: {'; '.join(reasons)}." if reasons else ""
                route_text = f"paper_json_route={item.get('paper_json_route', 'does_not_address_score_claim')}"
                route_text += f" — llm_judge_used={str(bool(item.get('llm_judge_used'))).lower()}"
                if item.get("llm_judge_used"):
                    route_text += (
                        f" — deterministic_route={item.get('deterministic_paper_json_route')} "
                        f"— llm_route={item.get('llm_paper_json_route')}"
                    )
                if item.get("route_reason"):
                    route_text += f" — Route reason: {compact_text(item.get('route_reason'))}"
                f.write(
                    f"- **{item.get('claim_id')}** — claim_support_quality={item.get('claim_support_quality', 'unknown')} — {route_text} — {item.get('evidence_type')} — "
                    f"{item.get('citation') or item.get('source')}: {compact_text(item.get('summary'))}{reason_text}\n"
                )
            if len(items) > 12:
                f.write(f"- ... {len(items) - 12} more omitted from Markdown.\n")
            f.write("\n")

        f.write("\n## Pipeline Evidence References\n\n")
        pipeline_refs = [r for r in refs if r.get("source") == "score.json"]

        for ref in pipeline_refs:
            f.write(
                f"- **{ref['claim_id']}** — {ref['citation']}: {ref['summary']}\n"
            )

        f.write("\n## Missing Evidence / Cautions\n\n")
        any_items = False

        for item in claim_results:
            missing = item.get("missing_evidence", [])
            cautions = item.get("cautions", [])

            if missing or cautions:
                any_items = True
                f.write(f"### {item.get('claim_id')}\n\n")

                for m in missing:
                    f.write(f"- Missing: {m}\n")

                for c in cautions:
                    f.write(f"- Caution: {c}\n")

                f.write("\n")

        if not any_items:
            f.write("- No major missing evidence or cautions listed.\n")


# ============================================================
# Main runner
# ============================================================

def run_audit(score_file: Path, include_manual_papers=True, use_rag=False, use_llm_judge=False, llm_judge_model=None, verify_metadata_online=False):
    ensure_dirs()

    global LLM_JUDGE_ENABLED, LLM_JUDGE_MODEL, VERIFY_METADATA_ONLINE
    LLM_JUDGE_ENABLED = bool(use_llm_judge)
    VERIFY_METADATA_ONLINE = bool(verify_metadata_online)
    if llm_judge_model:
        LLM_JUDGE_MODEL = llm_judge_model

    with open(score_file, "r", encoding="utf-8") as f:
        score_json = json.load(f)

    sample = score_json.get("sample", score_file.stem.replace("_score", ""))
    sample_safe = safe_filename(sample)
    auto_evidence_dir = resolve_auto_evidence_dir(sample)

    supporting_files = find_supporting_report_files(score_file, sample)
    summary_text = read_text_file(supporting_files["summary_txt"])
    functions_text = read_text_file(supporting_files["functions_file"])

    report_context = {
        "score_json": score_json,
        "summary_txt_file": str(supporting_files["summary_txt"]) if supporting_files["summary_txt"] else None,
        "functions_file": str(supporting_files["functions_file"]) if supporting_files["functions_file"] else None,
        "summary_txt_excerpt": summary_text[:5000],
        "functions_excerpt": functions_text[:10000]
    }

    internal_warnings = internal_consistency_checks(score_json)
    if VERIFY_METADATA_ONLINE:
        # TODO: add PubMed/Crossref/OpenAlex identifier/title verification here.
        # Normal audit runs stay deterministic and offline.
        internal_warnings.append({
            "warning_type": "metadata_online_verification_not_implemented",
            "severity": "low",
            "scope": "metadata_validation",
            "message": (
                "--verify-metadata-online was requested, but this build currently uses "
                "deterministic local metadata checks only."
            )
        })
    warning_types = {w.get("warning_type") for w in internal_warnings}

    claims = extract_claims_from_score(score_json)

    chunks = load_or_build_evidence_chunks(
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers
    )

    # Speed rule:
    # If the phage already has hard therapeutic red flags, do not waste time embedding papers
    # for therapeutic readiness. Pipeline evidence is enough to flag it.
    hard_therapeutic_redflag = bool(
        {"temperate_phage_risk", "safety_red_flag"} & warning_types
    )

    if use_rag and not hard_therapeutic_redflag:
        matrix = build_or_load_index(
            chunks,
            auto_evidence_dir=auto_evidence_dir,
            include_manual_papers=include_manual_papers
        )
    else:
        if hard_therapeutic_redflag:
            print("Hard therapeutic red flag detected. Skipping embedding/RAG step for speed.")
        else:
            print("RAG disabled by default. Using deterministic paper-vs-JSON consistency checks.")
        matrix = None

    if LLM_JUDGE_ENABLED:
        print(f"LLM Paper-vs-JSON judge enabled with model: {LLM_JUDGE_MODEL}")
    else:
        print("LLM Paper-vs-JSON judge disabled. Deterministic routing remains the default.")

    claim_results = []

    for claim in claims:
        print(f"\nJudging claim: {claim['claim_id']}")

        # For speed and reliability, claim-level paper-vs-JSON consistency uses
        # deterministic keyword matching over loaded abstracts/PDF chunks.
        # Optional RAG retrieval is only used to narrow therapeutic evidence when enabled.
        if claim["claim_type"] == "therapeutic_interpretation" and matrix is not None:
            evidence = retrieve_evidence(claim["claim"], chunks, matrix, top_k=TOP_K)
        else:
            evidence = chunks

        judged = judge_claim_deterministically(claim, internal_warnings, evidence)
        claim_results.append(judged)

    score_audit = audit_score_reliability(score_json, chunks, claim_results)
    validation_profile = calculate_validation_profile(claim_results, internal_warnings, chunks)
    classification = classify_validated_priority(score_json, validation_profile, internal_warnings)
    refs = collect_evidence_references(claim_results)

    if LLM_JUDGE_ENABLED:
        llm_used_count = sum(1 for ref in refs if ref.get("llm_judge_used"))
        llm_error_count = sum(1 for ref in refs if ref.get("llm_judge_error"))
        print(
            f"LLM judge summary: used={llm_used_count}, "
            f"fallback_errors={llm_error_count}, model={LLM_JUDGE_MODEL}"
        )
        if llm_used_count == 0 and llm_error_count:
            sample_error = next(
                (ref.get("llm_judge_error") for ref in refs if ref.get("llm_judge_error")),
                "unknown error",
            )
            print(
                "Warning: LLM judge was enabled, but every attempted judgment fell back "
                f"to deterministic routing. First error: {sample_error}"
            )

    description = generate_short_description(
        sample=sample,
        score_json=score_json,
        validation_profile=validation_profile,
        classification=classification,
        warnings=internal_warnings,
        refs=refs,
        score_audit=score_audit
    )

    backend_payload = {
        "schema_version": "0.9.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phage_id": sample,

        "input_files": {
            "score_file": str(score_file),
            "summary_txt_file": str(supporting_files["summary_txt"]) if supporting_files["summary_txt"] else None,
            "functions_file": str(supporting_files["functions_file"]) if supporting_files["functions_file"] else None,
            "manual_papers_dir": str(PAPERS_DIR) if include_manual_papers else None,
            "auto_papers_dir": str(auto_evidence_dir) if auto_evidence_dir else None
        },

        "models": {
            "embedding_model": EMBED_MODEL,
            "ollama_url": OLLAMA_URL,
            "llm_judge_enabled": LLM_JUDGE_ENABLED,
            "llm_judge_model": LLM_JUDGE_MODEL if LLM_JUDGE_ENABLED else None,
            "verify_metadata_online": VERIFY_METADATA_ONLINE,
            "claim_judging_mode": (
                "deterministic_rules_with_optional_llm_paper_json_judge"
                if LLM_JUDGE_ENABLED
                else "deterministic_rules_with_optional_rag_for_therapeutic_claims"
            )
        },

        "genomic_prediction": {
            "phage_quality_score": score_json.get("phage_quality_score"),
            "quality_data_completeness": score_json.get("quality_data_completeness"),
            "safety_gate": score_json.get("safety_gate"),
            "genomic_safety_score": score_json.get("genomic_safety_score"),
            "genome_quality_score": score_json.get("genome_quality_score"),
            "annotation_confidence_score": score_json.get("annotation_confidence_score"),
            "host_evidence_score": score_json.get("host_evidence_score"),
            "raw_fields": score_json.get("raw_fields", {}),
            "core_proteins_detected": score_json.get("core_proteins_detected", {})
        },

        "evidence_validation": {
            "validation_profile": validation_profile,
            "evidence_confidence": validation_profile["evidence_confidence"],
            "evidence_references": refs,
            "important_rule": (
                "Pipeline confidence, literature confidence, and therapeutic readiness are separate. "
                "A complete genome is not the same as a therapeutically validated phage."
            )
        },

        "score_audit": score_audit,
        "score_reliability": score_audit.get("score_reliability", {}),

        "classification": classification,
        "internal_consistency_warnings": internal_warnings,
        "claim_audits": claim_results,

        "human_readable": {
            "text_description": description
        },

        "debug_context": {
            "report_context": report_context,
            "hard_therapeutic_redflag": hard_therapeutic_redflag,
            "llm_judge_enabled": LLM_JUDGE_ENABLED,
            "llm_judge_model": LLM_JUDGE_MODEL if LLM_JUDGE_ENABLED else None,
            "verify_metadata_online": VERIFY_METADATA_ONLINE,
            "auto_evidence_dir": str(auto_evidence_dir) if auto_evidence_dir else None
        },

        "backend_notes": {
            "recommended_frontend_fields": [
                "phage_id",
                "classification.validated_priority_class",
                "classification.genomic_safety_label",
                "evidence_validation.validation_profile",
                "evidence_validation.evidence_references",
                "score_audit",
                "genomic_prediction.safety_gate",
                "internal_consistency_warnings",
                "claim_audits",
                "human_readable.text_description"
            ],
            "recommended_database_tables": [
                "phage_evidence_audits",
                "phage_claim_audits",
                "phage_audit_warnings",
                "phage_audit_sources"
            ]
        }
    }

    out_json = OUTPUTS_DIR / f"{sample_safe}_evidence_audit_backend.json"
    out_md = OUTPUTS_DIR / f"{sample_safe}_evidence_audit.md"
    out_txt = OUTPUTS_DIR / f"{sample_safe}_short_description.txt"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(backend_payload, f, indent=2, ensure_ascii=False)

    write_markdown_report(out_md, backend_payload)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(description)

    print("\nSaved outputs:")
    print(out_json)
    print(out_md)
    print(out_txt)


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run phage evidence audit.")
    parser.add_argument("score_file", help="Path to score.json")

    parser.add_argument("--embed-model", default=EMBED_MODEL)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--ignore-manual-papers", action="store_true")
    parser.add_argument("--use-rag", action="store_true", help="Use Ollama embeddings/RAG for therapeutic evidence retrieval. Off by default for speed.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Use optional local Ollama Paper-vs-JSON route judge after deterministic routing. Off by default.")
    parser.add_argument("--llm-judge-model", default=LLM_JUDGE_MODEL, help="Local Ollama model name for --use-llm-judge.")
    parser.add_argument("--verify-metadata-online", action="store_true", help="Reserved optional metadata verification flag. Current default audit remains deterministic/offline.")

    args = parser.parse_args()

    EMBED_MODEL = args.embed_model
    TOP_K = args.top_k
    REBUILD_CACHE = args.rebuild_cache

    run_audit(
        Path(args.score_file),
        include_manual_papers=not args.ignore_manual_papers,
        use_rag=args.use_rag,
        use_llm_judge=args.use_llm_judge,
        llm_judge_model=args.llm_judge_model,
        verify_metadata_online=args.verify_metadata_online,
    )
