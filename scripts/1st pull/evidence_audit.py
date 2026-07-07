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

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 3
REBUILD_CACHE = False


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


# ============================================================
# Evidence files + cache
# ============================================================

def evidence_file_inventory(auto_evidence_dir=None, include_manual_papers=True):
    files = []
    search_dirs = []

    if include_manual_papers:
        search_dirs.append(PAPERS_DIR)

    if auto_evidence_dir is not None:
        search_dirs.extend([
            auto_evidence_dir / "pdfs",
            auto_evidence_dir / "abstracts",
        ])

    for folder in search_dirs:
        if not folder.exists():
            continue

        for path in sorted(folder.glob("*")):
            if path.suffix.lower() not in {".pdf", ".txt"}:
                continue

            stat = path.stat()
            files.append({
                "name": path.name,
                "path": str(path),
                "suffix": path.suffix.lower(),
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
        "embed_model": EMBED_MODEL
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

    evidence_files = []
    search_dirs = []

    if include_manual_papers:
        search_dirs.append(PAPERS_DIR)

    if auto_evidence_dir is not None:
        search_dirs.extend([
            auto_evidence_dir / "pdfs",
            auto_evidence_dir / "abstracts",
        ])

    for folder in search_dirs:
        if not folder.exists():
            continue

        for path in sorted(folder.glob("*")):
            if path.suffix.lower() in {".pdf", ".txt"}:
                evidence_files.append(path)

    if not evidence_files:
        print("No PDFs or abstracts found. Audit will rely only on score.json.")
        return []

    all_chunks = []

    for path in evidence_files:
        if path.suffix.lower() == ".pdf":
            print(f"Reading PDF: {path.name}")
            text = extract_pdf_text(path)
            source_type = "pdf_full_text"
            evidence_scope = "manual_or_auto_pdf"
        else:
            print(f"Reading abstract/text: {path.name}")
            text = read_text_file(path)
            source_type = "abstract_or_metadata_text"
            evidence_scope = infer_evidence_scope(text)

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
    pdfs = sorted({c["source"] for c in chunks if c["source_type"] == "pdf_full_text"})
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

    return {
        "full_text_pdf_count": len(pdfs),
        "abstract_text_count": len(abstracts),
        "sample_specific_abstract_count": len(sample_specific_abstracts),
        "shared_general_abstract_count": len(shared_general_abstracts),
        "full_text_pdfs": pdfs,
        "abstract_texts": abstracts,
        "sample_specific_abstracts": sample_specific_abstracts,
        "shared_general_abstracts": shared_general_abstracts
    }


# ============================================================
# Score audit + paper-vs-JSON consistency
# ============================================================

def normalize_for_search(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def chunk_excerpt(text: str, words: int = 55) -> str:
    return " ".join(str(text or "").split()[:words])


def evidence_is_paper_like(ev: dict) -> bool:
    return ev.get("source_type") in {"pdf_full_text", "abstract_or_metadata_text"}


def source_to_evidence_type(ev: dict) -> str:
    if ev.get("source_type") == "pdf_full_text":
        return "pdf_full_text"
    if ev.get("source_type") == "abstract_or_metadata_text":
        return "abstract_or_metadata_text"
    return ev.get("source_type", "retrieved_evidence")


def find_keyword_matches(chunks, include_any=None, include_all=None, exclude_any=None, limit=3):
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
        if scope == "sample_specific":
            score += 20
        elif scope == "manual_or_auto_pdf":
            score += 15
        elif scope == "shared_general":
            score += 8

        if chunk.get("source_type") == "pdf_full_text":
            score += 10
        elif chunk.get("source_type") == "abstract_or_metadata_text":
            score += 4

        for term in include_any:
            if term in text:
                score += 2

        matches.append({
            "source": chunk.get("source"),
            "source_type": chunk.get("source_type"),
            "evidence_scope": chunk.get("evidence_scope", "unknown"),
            "citation": chunk.get("citation"),
            "chunk_id": chunk.get("chunk_id"),
            "match_score": score,
            "excerpt": chunk_excerpt(chunk.get("text"))
        })

    matches.sort(key=lambda x: x.get("match_score", 0), reverse=True)
    return matches[:limit]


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
    Compares available paper/abstract chunks to the main score.json assumptions.
    It does not claim validation from vague papers; it classifies consistency.
    """
    sample = score_json.get("sample", "unknown_sample")
    raw = score_json.get("raw_fields", {})

    evidence_status = evidence_status_from_chunks(chunks)
    if evidence_status["full_text_pdf_count"] == 0 and evidence_status["abstract_text_count"] == 0:
        return {
            "status": "missing",
            "summary": "No full-text PDFs or abstracts were loaded, so literature consistency could not be checked.",
            "supporting_risk_evidence": [],
            "contradicting_evidence": [],
            "notes": []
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
        limit=4
    )

    general_safety_matches = find_keyword_matches(
        chunks,
        include_any=["temperate", "lysogenic", "integrase", "transduction", "virulence", "antibiotic resistance"],
        include_all=[["phage therapy", "bacteriophage therapy", "therapeutic bacteriophage", "safety"]],
        limit=3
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
        "notes": notes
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
        input_status = "incomplete"
    elif arithmetic_status == "mismatch":
        input_status = "questionable_inputs_or_formula_change"
    else:
        input_status = "sufficient_for_current_formula"

    literature_consistency = infer_literature_consistency(score_json, chunks)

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

    if literature_consistency["status"] == "contradicted":
        reliability_label = "needs_manual_review"
    elif arithmetic_status == "verified" and input_status == "sufficient_for_current_formula":
        reliability_label = "internally_verified"
    elif arithmetic_status == "mismatch":
        reliability_label = "score_mismatch"
    else:
        reliability_label = "partial"

    return {
        "reported_scores": {
            "genomic_safety_score": reported,
            "phage_quality_score": score_json.get("phage_quality_score"),
            "safety_gate": score_json.get("safety_gate")
        },
        "score_audit": {
            "reported_genomic_safety_score": reported,
            "recomputed_genomic_safety_score": recomputed,
            "penalty_reasons": penalty_reasons,
            "arithmetic_status": arithmetic_status,
            "pipeline_input_status": input_status,
            "missing_inputs": missing_inputs,
            "literature_consistency": literature_consistency["status"],
            "literature_consistency_summary": literature_consistency["summary"],
            "reliability_label": reliability_label,
            "score_interpretation": score_interpretation
        },
        "literature_consistency_details": literature_consistency,
        "evidence_adjusted_interpretation": {
            "genomic_candidate_status": (
                "high_genomic_safety" if reported is not None and reported >= 0.75
                else "medium_genomic_safety" if reported is not None and reported >= 0.45
                else "low_genomic_safety" if reported is not None
                else "unknown"
            ),
            "literature_validation_status": literature_consistency["status"],
            "therapeutic_readiness": next(
                (
                    c.get("verdict")
                    for c in claim_results
                    if c.get("claim_type") == "therapeutic_interpretation"
                ),
                "unknown"
            )
        }
    }


def apply_literature_consistency_to_claim(result: dict, claim_obj: dict, evidence_chunks):
    """
    Adds lightweight paper-vs-json evidence to relevant claims.
    This is intentionally conservative: papers can support/contradict specific assumptions,
    but they do not automatically make a phage therapeutically validated.
    """
    claim_type = claim_obj.get("claim_type")
    values = claim_obj.get("report_values", {})

    if not evidence_chunks:
        return result

    if claim_type == "lifestyle_safety":
        has_marker = any(values.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase"])
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=["integrase", "lysogeny", "lysogenic", "temperate", "prophage", "repressor", "transduction"],
            limit=3
        )

        if matches:
            evidence_items = [
                {
                    "source": m["source"],
                    "evidence_type": source_to_evidence_type(m),
                    "citation": m["citation"],
                    "summary": (
                        "Retrieved literature/abstract mentions lifestyle or transduction-related terms. "
                        f"Excerpt: {m['excerpt']}"
                    )
                }
                for m in matches
            ]

            if has_marker:
                result["supporting_evidence"].extend(evidence_items)
                result["cautions"].append(
                    "Literature support for lysogeny/transduction increases confidence in the risk penalty, not therapeutic priority."
                )
            else:
                result["contradicting_evidence"].extend(evidence_items)
                result["manual_review_required"] = True
                result["verdict"] = "NEEDS_MANUAL_REVIEW"
                result["reasoning_summary"] += " Retrieved literature may contradict the no-lifestyle-marker interpretation."

    elif claim_type == "amr_virulence":
        has_marker = any(values.get(k) is True for k in ["amr", "virulence"])
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=["virulence gene", "virulence factor", "antibiotic resistance", "antimicrobial resistance", "resistance gene"],
            limit=3
        )

        if matches and not has_marker:
            result["cautions"].append(
                "Loaded literature contains AMR/virulence-related wording. This may be general context, but the pipeline-negative call should be manually checked against database hits."
            )
            result["manual_review_required"] = True

    elif claim_type == "host_evidence":
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=["host range", "host-range", "efficiency of plating", "eop", "receptor binding", "tailspike", "susceptibility"],
            limit=3
        )

        if matches:
            result["cautions"].append(
                "Some loaded literature mentions host-range/receptor-related evidence, but score.json host_evidence_score is missing. Manual linking to the exact target strain is required."
            )
            result["supporting_evidence"].extend([
                {
                    "source": m["source"],
                    "evidence_type": source_to_evidence_type(m),
                    "citation": m["citation"],
                    "summary": f"Potential host-range/receptor evidence found. Excerpt: {m['excerpt']}"
                }
                for m in matches
            ])

    return result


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
            "claim": (
                f"The detected core protein profile for {sample} is biologically consistent "
                f"with a complete phage genome."
            ),
            "report_values": core
        },
        {
            "claim_id": f"{sample}_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "claim": host_claim,
            "report_values": {
                "host_evidence_score": host_evidence
            }
        },
        {
            "claim_id": f"{sample}_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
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

def detect_therapeutic_evidence(evidence_chunks):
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

    for ev in evidence_chunks:
        text = ev.get("text", "")
        lower = text.lower()

        matched_categories = []

        for category, keywords in categories.items():
            if any(keyword in lower for keyword in keywords):
                matched_categories.append(category)

        if matched_categories:
            excerpt = " ".join(text.split()[:80])

            matches.append({
                "source": ev.get("source"),
                "source_type": ev.get("source_type"),
                "evidence_scope": ev.get("evidence_scope"),
                "chunk_id": ev.get("chunk_id"),
                "similarity": ev.get("similarity"),
                "matched_categories": matched_categories,
                "citation": ev.get("citation"),
                "excerpt": excerpt
            })

    return matches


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
            therapeutic_matches = detect_therapeutic_evidence(evidence_chunks)

            if therapeutic_matches:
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
                            "summary": (
                                f"Matched categories: {', '.join(match['matched_categories'])}. "
                                f"Excerpt: {match['excerpt']}"
                            )
                        }
                        for match in therapeutic_matches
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

    paper_refs = [
        ev
        for item in claim_results
        for ev in item.get("supporting_evidence", [])
        if ev.get("source") != "score.json"
    ]

    full_pdf_refs = [r for r in paper_refs if r.get("evidence_type") == "pdf_full_text"]
    abstract_refs = [r for r in paper_refs if r.get("evidence_type") == "abstract_or_metadata_text"]

    evidence_status = evidence_status_from_chunks(chunks)

    if full_pdf_refs:
        literature_score = min(0.80, 0.55 + 0.08 * len(full_pdf_refs))
    elif abstract_refs:
        literature_score = min(0.50, 0.25 + 0.05 * len(abstract_refs))
    elif evidence_status["full_text_pdf_count"] > 0:
        literature_score = 0.35
    elif evidence_status["abstract_text_count"] > 0:
        literature_score = 0.25
    else:
        literature_score = 0.0

    therapeutic_claim = next(
        (c for c in claim_results if c.get("claim_type") == "therapeutic_interpretation"),
        None
    )

    if therapeutic_claim:
        tv = therapeutic_claim.get("verdict")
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
    else:
        therapeutic_status = "unknown"
        therapeutic_score = 0.0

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
        "evidence_status": evidence_status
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
        verdict = claim.get("verdict")

        for ev in claim.get("supporting_evidence", []):
            source = ev.get("source")
            citation = ev.get("citation")
            summary = ev.get("summary")
            evidence_type = ev.get("evidence_type")

            if source:
                refs.append({
                    "claim_id": claim_id,
                    "verdict": verdict,
                    "source": source,
                    "citation": citation or source,
                    "evidence_type": evidence_type,
                    "summary": summary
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
            f"{evidence_status['full_text_pdf_count']} full-text PDF(s) and "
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
        score_audit = backend_payload.get("score_audit", {}).get("score_audit", {})
        f.write(f"- **Reported genomic score:** {score_audit.get('reported_genomic_safety_score')}\n")
        f.write(f"- **Recomputed genomic score:** {score_audit.get('recomputed_genomic_safety_score')}\n")
        f.write(f"- **Arithmetic status:** {score_audit.get('arithmetic_status')}\n")
        f.write(f"- **Pipeline input status:** {score_audit.get('pipeline_input_status')}\n")
        f.write(f"- **Literature consistency:** {score_audit.get('literature_consistency')}\n")
        f.write(f"- **Interpretation:** {score_audit.get('score_interpretation')}\n\n")

        f.write("## Evidence Loaded\n\n")
        status = validation_profile["evidence_status"]
        f.write(f"- Full-text PDFs loaded: {status['full_text_pdf_count']}\n")
        f.write(f"- Abstract/text files loaded: {status['abstract_text_count']}\n")
        f.write(f"- Sample-specific abstracts: {status['sample_specific_abstract_count']}\n")
        f.write(f"- Shared/general abstracts: {status['shared_general_abstract_count']}\n")
        f.write(f"- Paper-based claim references used: {len(paper_refs)}\n\n")

        if not paper_refs:
            f.write("> No paper-based evidence was used to support claim-level conclusions in this run. This report is mainly a pipeline interpretation, not a literature-validated audit.\n\n")

        f.write("## Internal Warnings\n\n")
        warnings = backend_payload["internal_consistency_warnings"]
        if warnings:
            for w in warnings:
                f.write(f"- **{w.get('warning_type')}** ({w.get('severity')}): {w.get('message')}\n")
        else:
            f.write("- No internal consistency warnings generated.\n")

        f.write("\n## Claim Results\n\n")
        f.write("| Claim | Verdict | Confidence | Manual review | Reason |\n")
        f.write("|---|---|---|---|---|\n")

        for item in claim_results:
            reason = item.get("reasoning_summary", "").replace("\n", " ")
            if len(reason) > 160:
                reason = reason[:157] + "..."

            f.write(
                f"| {item.get('claim_id')} | {item.get('verdict')} | "
                f"{item.get('confidence')} | {item.get('manual_review_required')} | {reason} |\n"
            )

        f.write("\n## Paper Evidence References\n\n")
        if paper_refs:
            for ref in paper_refs:
                f.write(
                    f"- **{ref['claim_id']}** — {ref['evidence_type']} — "
                    f"{ref['citation']}: {ref['summary']}\n"
                )
        else:
            f.write("- No paper/abstract evidence references were used for claim support.\n")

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

def run_audit(score_file: Path, include_manual_papers=True, use_rag=False):
    ensure_dirs()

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
        "schema_version": "0.8.1",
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
            "claim_judging_mode": "deterministic_rules_with_optional_rag_for_therapeutic_claims"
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

        "classification": classification,
        "internal_consistency_warnings": internal_warnings,
        "claim_audits": claim_results,

        "human_readable": {
            "text_description": description
        },

        "debug_context": {
            "report_context": report_context,
            "hard_therapeutic_redflag": hard_therapeutic_redflag,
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

    args = parser.parse_args()

    EMBED_MODEL = args.embed_model
    TOP_K = args.top_k
    REBUILD_CACHE = args.rebuild_cache

    run_audit(
        Path(args.score_file),
        include_manual_papers=not args.ignore_manual_papers,
        use_rag=args.use_rag
    )