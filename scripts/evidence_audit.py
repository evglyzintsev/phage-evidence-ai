import argparse
import json
import os
import re
import hashlib
import time
import requests
import fitz  # PyMuPDF
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime, timezone

import evidence_policy
import claim_spec


# ============================================================
# Configuration
# ============================================================

def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


BASE_DIR = Path.home() / "phage-evidence-ai"
REPORTS_DIR = BASE_DIR / "reports"
PAPERS_DIR = BASE_DIR / "papers"
AUTO_BASE_DIR = BASE_DIR / "papers_auto"
AUTO_CURRENT_DIR = AUTO_BASE_DIR / "current"
AUTO_ARCHIVE_DIR = AUTO_BASE_DIR / "archive"
AUTO_COMPAT_CURRENT_DIRS = []
AUTO_COMPAT_ARCHIVE_DIRS = []
OUTPUTS_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / "cache"
LLM_JUDGE_CACHE_DIR = BASE_DIR / ".cache" / "llm_judge"

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "mxbai-embed-large"
LLM_JUDGE_MODEL = "llama3.1:8b"
LLM_JUDGE_ENABLED = False
LLM_JUDGE_FINALISTS_ONLY = False
LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG = False
LLM_JUDGE_MAX_CANDIDATES = 4
LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE = {
    "safety": 4,
    "pipeline": 4,
    "host": 2,
    "therapy": 3,
    "ranking": 2,
    "contradiction": 4,
}
LLM_JUDGE_CACHE_ENABLED = True
LLM_JUDGE_REFRESH_CACHE = False
LLM_JUDGE_PROMPT_VERSION = "paper-json-route-v4"
LLM_JUDGE_ELIGIBILITY_SCHEMA_VERSION = "2026-08-02.material-ambiguity-v1"
LLM_JUDGE_MAX_LIVE_CALLS_TOTAL = None
LLM_JUDGE_MAX_TIMEOUTS_PER_RUN = 3
LLM_JUDGE_DISABLE_AFTER_TIMEOUT_RATE = 0.75
LLM_JUDGE_TIMEOUT_RATE_MIN_ATTEMPTS = 4
LLM_JUDGE_RETRY_COUNT = 1
LLM_JUDGE_WARMUP_TIMEOUT_SECONDS = env_float("PHAGE_AI_LLM_WARMUP_TIMEOUT", 180.0)
LLM_JUDGE_RETRY_TIMEOUT_SECONDS = env_float("PHAGE_AI_LLM_RETRY_TIMEOUT", 240.0)
AUDIT_SCHEMA_VERSION = "0.9.1"
EVIDENCE_INDEX_SCHEMA_VERSION = "2026-07-08.evidence-index-v1"
LLM_JUDGE_TIMEOUT_SECONDS = env_float("PHAGE_AI_LLM_TIMEOUT", 120.0)
VERIFY_METADATA_ONLINE = False
STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS = 3
STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM = 5

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 3
REBUILD_CACHE = False
INCREMENTAL_CACHE = True
FORCE_FULL_CACHE_REBUILD = False
CHUNK_CACHE_SCHEMA_VERSION = "2"
EMBEDDING_PREPROCESSING_VERSION = "2026-07-18.normalized-text-and-metadata-screen-v2"
EMBEDDING_CACHE_SCHEMA_VERSION = "2026-07-18.global-text-vector-v2"
EMBED_MODEL_REVISION = os.environ.get("PHAGE_AI_EMBED_MODEL_REVISION", "unspecified")
EMBEDDING_BATCH_SIZE = 16
_OLLAMA_SESSION = None
_OLLAMA_SESSION_INITIALIZATION_COUNT = 0
_LLM_JUDGE_READY_MODELS = set()
_LLM_RUN_LIVE_CALLS = 0
_LLM_JUDGE_RUN_ID = None
_LLM_JUDGE_RUN_RESULTS = {}
LLM_JUDGE_ATTEMPT_EVENTS = []
LLM_JUDGE_PLAN_EVENTS = []


# ============================================================
# Helpers
# ============================================================

def ensure_dirs():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LLM_JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "evidence_index").mkdir(parents=True, exist_ok=True)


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

def normalized_embedding_text(text: str) -> str:
    """Canonicalize text before hashing or sending it to the embedding model."""
    return " ".join(str(text or "").split())[:12000]


def embedding_text_hash(text: str) -> str:
    return hashlib.sha256(normalized_embedding_text(text).encode("utf-8")).hexdigest()


def embedding_cache_key(text: str, model=None, model_revision=None) -> str:
    payload = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "model_id": model or EMBED_MODEL,
        "model_revision": model_revision or EMBED_MODEL_REVISION,
        "preprocessing_version": EMBEDDING_PREPROCESSING_VERSION,
        "text_hash": embedding_text_hash(text),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def ollama_session():
    """Keep one HTTP client lifecycle for a complete embedding preparation run."""
    global _OLLAMA_SESSION, _OLLAMA_SESSION_INITIALIZATION_COUNT
    if _OLLAMA_SESSION is None:
        _OLLAMA_SESSION = requests.Session()
        _OLLAMA_SESSION_INITIALIZATION_COUNT += 1
    return _OLLAMA_SESSION


def ollama_embed_batch(texts, batch_size=None) -> list[np.ndarray]:
    """Embed normalized texts in bounded batches, with a legacy Ollama fallback."""
    normalized = [normalized_embedding_text(text) for text in texts]
    if not normalized:
        return []
    batch_size = max(1, int(batch_size or EMBEDDING_BATCH_SIZE))
    vectors = []
    session = ollama_session()
    for start in range(0, len(normalized), batch_size):
        batch = normalized[start:start + batch_size]
        try:
            response = session.post(
                f"{OLLAMA_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": batch},
                timeout=120,
            )
            response.raise_for_status()
            embeddings = response.json().get("embeddings") or []
            if len(embeddings) == len(batch):
                vectors.extend(np.array(item, dtype=np.float32) for item in embeddings)
                continue
        except Exception:
            # Older Ollama builds expose only the single-prompt endpoint.
            pass
        for text in batch:
            response = session.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": text},
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            if "embedding" not in data:
                raise ValueError(f"No embedding returned by Ollama: {data}")
            vectors.append(np.array(data["embedding"], dtype=np.float32))
    return vectors


def ollama_embed(text: str) -> np.ndarray:
    """Single-text compatibility wrapper used for ad-hoc retrieval queries."""
    vectors = ollama_embed_batch([text], batch_size=1)
    if vectors:
        return vectors[0]
    raise ValueError("No embedding returned by Ollama")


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

    archive_dirs = list(dict.fromkeys(
        Path(root) for root in [AUTO_ARCHIVE_DIR, *AUTO_COMPAT_ARCHIVE_DIRS]
    ))
    current_dirs = list(dict.fromkeys(
        Path(root) for root in [AUTO_CURRENT_DIR, *AUTO_COMPAT_CURRENT_DIRS]
    ))
    archive_samples = []
    for archive_root in archive_dirs:
        archive_dir = archive_root / sample_safe
        archive_sample = read_metadata_sample(archive_dir)
        archive_samples.append(archive_sample)
        if archive_dir.exists() and sample_name_matches(archive_sample, sample):
            print(f"Using archived auto evidence: {archive_dir}")
            return archive_dir

    current_samples = []
    for current_dir in current_dirs:
        current_sample = read_metadata_sample(current_dir)
        current_samples.append(current_sample)
        if current_dir.exists() and sample_name_matches(current_sample, sample):
            print(f"Using current auto evidence: {current_dir}")
            return current_dir

    print(
        f"Warning: no matching auto evidence folder found for {sample}. "
        f"archive_samples={archive_samples}, current_samples={current_samples}. "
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
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(path),
        })

    return files


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_chunk_manifest(evidence_files, chunks):
    # CACHE_DIR is rebound by the pipeline to the run's explicit cache root.
    # Keeping the manifest beneath it prevents an otherwise-contained run
    # from writing a hidden cache into the repository root.
    manifest_dir = CACHE_DIR / "evidence_chunks"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    chunks_by_path = {}
    for chunk in chunks:
        chunks_by_path.setdefault(chunk.get("source_path"), []).append(chunk.get("chunk_id"))

    files = []
    for path in evidence_files:
        stat = path.stat()
        files.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "chunk_ids": chunks_by_path.get(str(path), []),
            "embedding_model": EMBED_MODEL,
            "chunking_version": CHUNK_CACHE_SCHEMA_VERSION,
        })

    manifest = {
        "schema_version": "2026-07-07.incremental-cache-manifest-v1",
        "incremental_cache": INCREMENTAL_CACHE,
        "force_full_cache_rebuild": FORCE_FULL_CACHE_REBUILD,
        "files": files,
    }
    path = manifest_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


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
    manifest_path = write_chunk_manifest(evidence_files, all_chunks)

    print("Saved evidence chunk cache.")
    print(f"Saved evidence chunk manifest: {manifest_path}")
    return all_chunks


def evidence_index_path(sample: str) -> Path:
    return OUTPUTS_DIR / "evidence_index" / f"{safe_filename(sample)}_evidence_index.json"


def evidence_index_fingerprint(score_file: Path, auto_evidence_dir=None, include_manual_papers=True):
    inventory = evidence_file_inventory(
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers,
    )
    manual_files = [item for item in inventory if path_is_under(item.get("path"), PAPERS_DIR)]
    fetched_files = [
        item for item in inventory
        if auto_evidence_dir is not None and path_is_under(item.get("path"), auto_evidence_dir)
    ]
    payload = {
        "schema_version": EVIDENCE_INDEX_SCHEMA_VERSION,
        "parser_version": CHUNK_CACHE_SCHEMA_VERSION,
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "score_file": str(score_file),
        "score_file_sha256": sha256_file(score_file) if Path(score_file).exists() else None,
        "manual_evidence_files": manual_files,
        "fetched_evidence_files": fetched_files,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "include_manual_papers": include_manual_papers,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["cache_key"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return payload


def load_or_build_evidence_index(sample: str, score_file: Path, auto_evidence_dir=None, include_manual_papers=True):
    path = evidence_index_path(sample)
    fingerprint = evidence_index_fingerprint(
        score_file=score_file,
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers,
    )
    if not REBUILD_CACHE and path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("cache_key") == fingerprint.get("cache_key"):
                print(f"Using cached normalized evidence index: {path}")
                return cached.get("chunks", []), {
                    "path": str(path),
                    "status": "hit",
                    "cache_key": fingerprint.get("cache_key"),
                    "chunk_count": len(cached.get("chunks", []) or []),
                }
        except Exception as exc:
            print(f"Evidence index cache ignored for {sample}: {exc}")

    chunks = load_or_build_evidence_chunks(
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers,
    )
    payload = {
        **fingerprint,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample": sample,
        "auto_evidence_dir": str(auto_evidence_dir) if auto_evidence_dir else None,
        "chunks": chunks,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved normalized evidence index: {path}")
    return chunks, {
        "path": str(path),
        "status": "rebuilt",
        "cache_key": fingerprint.get("cache_key"),
        "chunk_count": len(chunks),
    }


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
    vectors = ollama_embed_batch(
        [chunk["text"] for chunk in chunks],
        batch_size=EMBEDDING_BATCH_SIZE,
    )

    matrix = np.vstack(vectors)
    np.savez_compressed(embed_cache_file, embeddings=matrix)

    print("Saved embedding cache.")
    return matrix


def global_embedding_cache_paths(model=None, model_revision=None):
    """Return durable vector-cache paths scoped to embedding model semantics."""
    identity = {
        "schema_version": EMBEDDING_CACHE_SCHEMA_VERSION,
        "model_id": model or EMBED_MODEL,
        "model_revision": model_revision or EMBED_MODEL_REVISION,
        "preprocessing_version": EMBEDDING_PREPROCESSING_VERSION,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    directory = CACHE_DIR / "global_embeddings"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{digest}.json", directory / f"{digest}.npz", identity


def _load_global_embedding_cache(model=None, model_revision=None, preserve_during_rebuild=False):
    metadata_path, vectors_path, identity = global_embedding_cache_paths(model, model_revision)
    empty = {**identity, "entries": {}}
    if (REBUILD_CACHE and not preserve_during_rebuild) or not metadata_path.exists() or not vectors_path.exists():
        return empty, np.empty((0, 0), dtype=np.float32), metadata_path, vectors_path
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in identity.items()):
            return empty, np.empty((0, 0), dtype=np.float32), metadata_path, vectors_path
        vectors = np.load(vectors_path)["embeddings"]
        entries = metadata.get("entries") or {}
        if any(
            not isinstance(item, dict)
            or int(item.get("vector_index", -1)) >= len(vectors)
            or int(item.get("vector_index", -1)) < 0
            for item in entries.values()
        ):
            raise ValueError("vector cache metadata indices are invalid")
        metadata["entries"] = entries
        return metadata, vectors.astype(np.float32), metadata_path, vectors_path
    except Exception as exc:
        print(f"Ignoring stale global embedding cache: {exc}")
        return empty, np.empty((0, 0), dtype=np.float32), metadata_path, vectors_path


def _chunk_source_content_hash(chunk, file_hashes):
    source_path = str(chunk.get("source_path") or "")
    if source_path not in file_hashes:
        path = Path(source_path) if source_path else None
        file_hashes[source_path] = sha256_file(path) if path and path.exists() else None
    return file_hashes[source_path] or embedding_text_hash(chunk.get("text"))


def _canonical_embedding_chunk_id(chunk, source_content_hash):
    payload = {
        "source_path": str(chunk.get("source_path") or ""),
        "source_chunk_id": chunk.get("chunk_id"),
        "source_content_hash": source_content_hash,
        "text_hash": embedding_text_hash(chunk.get("text")),
    }
    return "evidence-chunk-" + hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]


RAG_HARD_METADATA_REJECTION_WARNINGS = {
    "known_non_target_context",
    "non_phage_T3_context",
    "query_only_sample_match",
    "source_filename_only_sample_match",
    "title_body_topic_mismatch",
    "body_lacks_target_phage",
}


def rag_embedding_eligibility(chunk: dict, sample: str) -> dict:
    """Exclude deterministic identity/metadata rejects before embedding.

    Embeddings are a semantic-retrieval aid, never a way around exact-candidate
    filtering. Clean metadata survivors are eligible directly. Ambiguous but
    potentially relevant records are retained only as labelled semantic-review
    candidates; clear non-target records never reach the embedding model.
    """
    quality = assess_evidence_quality(chunk, sample)
    warnings = set(quality.get("metadata_warnings") or [])
    tier = quality.get("quality_tier") or "not_relevant"
    pre_pdf = chunk.get("pre_pdf_screen") or {}
    semantic_review = bool(
        chunk.get("semantic_review_required")
        or chunk.get("semantic_review_status") in {"pending", "required", "approved"}
        or pre_pdf.get("semantic_review_required")
        or pre_pdf.get("manual_review_possible")
    )
    if warnings & RAG_HARD_METADATA_REJECTION_WARNINGS or tier == "not_relevant":
        return {
            "eligible": False,
            "status": "rejected_deterministic_metadata_or_identity",
            "reason": "hard_metadata_identity_rejection" if warnings else "not_relevant_to_candidate",
            "quality": quality,
        }
    if pre_pdf and pre_pdf.get("metadata_identity_pass") is False:
        return {
            "eligible": False,
            "status": "rejected_deterministic_metadata_or_identity",
            "reason": "pre_pdf_metadata_identity_rejected",
            "quality": quality,
        }
    if not warnings and tier in {"direct_sample", "related_context", "general_context"}:
        return {
            "eligible": True,
            "status": "metadata_survived",
            "reason": "metadata_identity_and_content_screen_passed",
            "quality": quality,
        }
    if semantic_review or tier == "weak_context":
        return {
            "eligible": True,
            "status": "semantic_review_candidate",
            "reason": "ambiguous_candidate_context_requires_semantic_review",
            "quality": quality,
        }
    return {
        "eligible": False,
        "status": "rejected_deterministic_metadata_or_identity",
        "reason": "metadata_screen_not_sufficient_for_embedding",
        "quality": quality,
    }


def prepare_global_rag_context(
    score_files,
    outputs_dir: Path,
    candidate_claim_ids: dict,
    include_manual_papers=True,
    embedding_batch_size=None,
    model_revision=None,
    preserve_embedding_cache=True,
    reuse_embedding_cache=True,
):
    """Prepare one batched, lineage-preserving RAG index for scheduled consumers.

    Vectors are keyed solely by normalized text plus explicit model semantics;
    evidence identities and candidate/claim eligibility remain separate mappings.
    """
    started = time.perf_counter()
    output_index_dir = Path(outputs_dir) / "evidence_index"
    output_index_dir.mkdir(parents=True, exist_ok=True)
    context_path = output_index_dir / "global_rag_context.json"
    lineage_path = output_index_dir / "global_embedding_lineage.json"
    candidate_claim_ids = {
        str(sample): sorted({str(claim_id) for claim_id in claim_ids or []})
        for sample, claim_ids in (candidate_claim_ids or {}).items()
        if claim_ids
    }
    timing = {
        "chunk_preparation_seconds": 0.0,
        "embedding_cache_lookup_seconds": 0.0,
        "embedding_compute_seconds": 0.0,
        "embedding_mapping_seconds": 0.0,
    }
    if not candidate_claim_ids:
        return {
            "prepared": False,
            "context_path": None,
            "lineage_path": None,
            "rag_execution_required": False,
            "rag_executed": False,
            "rag_skip_reason": "no_rag_consuming_stage_scheduled",
            "timing": timing,
            "chunks": 0,
            "unique_texts": 0,
            "fresh_vectors": 0,
            "cache_vectors": 0,
        }

    preparation_started = time.perf_counter()
    chunk_mappings = []
    query_mappings = []
    screening_rows = []
    file_hashes = {}
    for score_file in score_files:
        score_file = Path(score_file)
        try:
            score_json = json.loads(score_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        sample = str(score_json.get("sample") or score_file.stem.replace("_score", ""))
        leaf_claim_ids = candidate_claim_ids.get(sample)
        if not leaf_claim_ids:
            continue
        auto_evidence_dir = resolve_auto_evidence_dir(sample)
        chunks, _metadata = load_or_build_evidence_index(
            sample=sample,
            score_file=score_file,
            auto_evidence_dir=auto_evidence_dir,
            include_manual_papers=include_manual_papers,
        )
        for chunk in chunks:
            eligibility = rag_embedding_eligibility(chunk, sample)
            screening_rows.append({
                "sample": sample,
                "source": chunk.get("source"),
                "citation": chunk.get("citation"),
                "source_chunk_id": chunk.get("chunk_id"),
                "text_hash": embedding_text_hash(chunk.get("text")),
                "eligible": eligibility["eligible"],
                "status": eligibility["status"],
                "reason": eligibility["reason"],
                "quality_tier": eligibility["quality"].get("quality_tier"),
                "metadata_warnings": eligibility["quality"].get("metadata_warnings") or [],
            })
            if not eligibility["eligible"]:
                continue
            source_content_hash = _chunk_source_content_hash(chunk, file_hashes)
            text_hash = embedding_text_hash(chunk.get("text"))
            chunk_mappings.append({
                "sample": sample,
                "chunk": dict(chunk),
                "chunk_id": _canonical_embedding_chunk_id(chunk, source_content_hash),
                "canonical_evidence_id": _canonical_embedding_chunk_id(chunk, source_content_hash),
                "source_chunk_id": chunk.get("chunk_id"),
                "text_hash": text_hash,
                "source_content_hash": source_content_hash,
                "eligible_candidate_ids": [sample],
                "eligible_leaf_claim_ids": leaf_claim_ids,
            })
        for claim in extract_claims_from_score(score_json):
            if claim.get("claim_id") not in leaf_claim_ids:
                continue
            query_mappings.append({
                "sample": sample,
                "claim_id": claim.get("claim_id"),
                "text": claim.get("claim") or "",
                "text_hash": embedding_text_hash(claim.get("claim") or ""),
                "source_content_hash": hashlib.sha256(
                    json.dumps(claim, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
            })
    timing["chunk_preparation_seconds"] = round(time.perf_counter() - preparation_started, 3)

    cache_started = time.perf_counter()
    cache_metadata, cache_vectors, metadata_path, vectors_path = _load_global_embedding_cache(
        model_revision=model_revision,
        preserve_during_rebuild=bool(preserve_embedding_cache),
    )
    unique_texts = {}
    for mapping in chunk_mappings:
        unique_texts.setdefault(mapping["text_hash"], mapping["chunk"].get("text") or "")
    for mapping in query_mappings:
        unique_texts.setdefault(mapping["text_hash"], mapping["text"])
    cache_entries = cache_metadata.setdefault("entries", {})
    missing_hashes = [
        text_hash for text_hash, text in unique_texts.items()
        if not reuse_embedding_cache
        or text_hash not in cache_entries
        or cache_entries[text_hash].get("embedding_cache_key") != embedding_cache_key(
            text, model_revision=model_revision,
        )
    ]
    timing["embedding_cache_lookup_seconds"] = round(time.perf_counter() - cache_started, 3)

    compute_started = time.perf_counter()
    fresh_vectors = ollama_embed_batch(
        [unique_texts[text_hash] for text_hash in missing_hashes],
        batch_size=embedding_batch_size,
    ) if missing_hashes else []
    timing["embedding_compute_seconds"] = round(time.perf_counter() - compute_started, 3)
    if missing_hashes and len(fresh_vectors) != len(missing_hashes):
        raise RuntimeError("global embedding preparation returned an unexpected vector count")
    existing_vectors = [row for row in cache_vectors] if len(cache_vectors) else []
    created_at = datetime.now(timezone.utc).isoformat()
    for text_hash, vector in zip(missing_hashes, fresh_vectors):
        existing_entry = cache_entries.get(text_hash) or {}
        vector_index = int(existing_entry.get("vector_index", -1))
        if 0 <= vector_index < len(existing_vectors):
            # An explicit cold validation recomputes this vector, but retains
            # the keyed cache entry so unrelated valid vectors are not purged.
            existing_vectors[vector_index] = np.asarray(vector, dtype=np.float32)
        else:
            vector_index = len(existing_vectors)
            existing_vectors.append(np.asarray(vector, dtype=np.float32))
        cache_entries[text_hash] = {
            "embedding_cache_key": embedding_cache_key(
                unique_texts[text_hash], model_revision=model_revision,
            ),
            "text_hash": text_hash,
            "vector_index": vector_index,
            "vector_dimension": int(len(vector)),
            "created_at_utc": created_at,
            "source_content_hashes": [],
        }
    for mapping in chunk_mappings + query_mappings:
        entry = cache_entries[mapping["text_hash"]]
        hashes = set(entry.get("source_content_hashes") or [])
        hashes.add(mapping["source_content_hash"])
        entry["source_content_hashes"] = sorted(hashes)

    if existing_vectors:
        dimensions = {len(vector) for vector in existing_vectors}
        if len(dimensions) != 1:
            raise RuntimeError("global embedding cache contains incompatible vector dimensions")
        cache_vectors = np.vstack(existing_vectors).astype(np.float32)
        np.savez_compressed(vectors_path, embeddings=cache_vectors)
    cache_metadata.update({
        "generated_at_utc": created_at,
        "entry_count": len(cache_entries),
    })
    metadata_path.write_text(json.dumps(cache_metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    mapping_started = time.perf_counter()
    lineage = []
    candidates = {}
    fresh_hashes = set(missing_hashes)
    for mapping in chunk_mappings:
        entry = cache_entries[mapping["text_hash"]]
        vector_source = "fresh" if mapping["text_hash"] in fresh_hashes else "cache"
        lineage_row = {
            "chunk_id": mapping["chunk_id"],
            "canonical_evidence_id": mapping["canonical_evidence_id"],
            "text_hash": mapping["text_hash"],
            "embedding_cache_key": entry["embedding_cache_key"],
            "eligible_candidate_ids": mapping["eligible_candidate_ids"],
            "eligible_leaf_claim_ids": mapping["eligible_leaf_claim_ids"],
            "vector_source": vector_source,
            "source_content_hash": mapping["source_content_hash"],
            "source_chunk_id": mapping["source_chunk_id"],
        }
        lineage.append(lineage_row)
        candidates.setdefault(mapping["sample"], {"chunks": [], "query_vectors": {}})["chunks"].append({
            **mapping["chunk"],
            **lineage_row,
            "embedding_vector_index": entry["vector_index"],
        })
    for mapping in query_mappings:
        entry = cache_entries[mapping["text_hash"]]
        candidates.setdefault(mapping["sample"], {"chunks": [], "query_vectors": {}})["query_vectors"][mapping["claim_id"]] = {
            "text_hash": mapping["text_hash"],
            "embedding_cache_key": entry["embedding_cache_key"],
            "embedding_vector_index": entry["vector_index"],
            "vector_source": "fresh" if mapping["text_hash"] in fresh_hashes else "cache",
        }
    timing["embedding_mapping_seconds"] = round(time.perf_counter() - mapping_started, 3)
    screening_path = output_index_dir / "global_rag_embedding_screen.json"
    context = {
        "schema_version": "2026-07-18.global-rag-context-v2",
        "generated_at_utc": created_at,
        "model_id": EMBED_MODEL,
        "model_revision": model_revision or EMBED_MODEL_REVISION,
        "preprocessing_version": EMBEDDING_PREPROCESSING_VERSION,
        "embedding_batch_size": max(1, int(embedding_batch_size or EMBEDDING_BATCH_SIZE)),
        "embedding_batch_count": (
            (len(missing_hashes) + max(1, int(embedding_batch_size or EMBEDDING_BATCH_SIZE)) - 1)
            // max(1, int(embedding_batch_size or EMBEDDING_BATCH_SIZE))
            if missing_hashes else 0
        ),
        "embedding_http_session_initializations": _OLLAMA_SESSION_INITIALIZATION_COUNT,
        "embedding_model_initialization_count": None,
        "embedding_model_initialization_count_reason": "not_exposed_by_ollama_embedding_api",
        "embedding_cache_reuse_policy": (
            "reuse_valid_keyed_vectors" if reuse_embedding_cache
            else "recompute_without_embedding_cache_reuse"
        ),
        "vector_cache_metadata_path": str(metadata_path),
        "vector_cache_path": str(vectors_path),
        "lineage_path": str(lineage_path),
        "screening_path": str(screening_path),
        "screening_summary": {
            "records_seen": len(screening_rows),
            "records_embedded": sum(1 for row in screening_rows if row["eligible"]),
            "records_rejected_before_embedding": sum(1 for row in screening_rows if not row["eligible"]),
            "metadata_survived": sum(1 for row in screening_rows if row["status"] == "metadata_survived"),
            "semantic_review_candidates": sum(1 for row in screening_rows if row["status"] == "semantic_review_candidate"),
        },
        "candidates": candidates,
    }
    lineage_path.write_text(json.dumps({
        "schema_version": context["schema_version"],
        "generated_at_utc": created_at,
        "chunks": lineage,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    screening_path.write_text(json.dumps({
        "schema_version": context["schema_version"],
        "generated_at_utc": created_at,
        "rows": screening_rows,
        "summary": context["screening_summary"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    context_path.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
    batch_size = max(1, int(embedding_batch_size or EMBEDDING_BATCH_SIZE))
    print(
        "Embedding preparation: "
        f"chunks={len(chunk_mappings)} unique={len(unique_texts)} "
        f"cache={len(unique_texts) - len(missing_hashes)} fresh={len(missing_hashes)} "
        f"batches={(len(missing_hashes) + batch_size - 1) // batch_size if missing_hashes else 0}"
    )
    return {
        "prepared": True,
        "context_path": str(context_path),
        "lineage_path": str(lineage_path),
        "screening_path": str(screening_path),
        "rag_execution_required": True,
        "rag_executed": bool(unique_texts),
        "rag_skip_reason": None,
        "timing": timing,
        "chunks": len(chunk_mappings),
        "screened_out_chunks": sum(1 for row in screening_rows if not row["eligible"]),
        "unique_texts": len(unique_texts),
        "fresh_vectors": len(missing_hashes),
        "cache_vectors": len(unique_texts) - len(missing_hashes),
        "embedding_batch_size": batch_size,
        "embedding_batch_count": (len(missing_hashes) + batch_size - 1) // batch_size if missing_hashes else 0,
        "embedding_http_session_initializations": _OLLAMA_SESSION_INITIALIZATION_COUNT,
        "embedding_model_initialization_count": None,
        "embedding_model_initialization_count_reason": "not_exposed_by_ollama_embedding_api",
        "embedding_cache_reuse_policy": (
            "reuse_valid_keyed_vectors" if reuse_embedding_cache
            else "recompute_without_embedding_cache_reuse"
        ),
        "total_seconds": round(time.perf_counter() - started, 3),
    }


def load_global_rag_context_for_sample(context_path, sample: str):
    """Load a candidate slice of the single global vector store without re-embedding."""
    if not context_path:
        return None
    try:
        context = json.loads(Path(context_path).read_text(encoding="utf-8"))
        candidate = (context.get("candidates") or {}).get(str(sample))
        if not candidate:
            return None
        vector_store = np.load(context["vector_cache_path"])["embeddings"]
        chunks = list(candidate.get("chunks") or [])
        indices = [int(chunk["embedding_vector_index"]) for chunk in chunks]
        matrix = vector_store[indices] if indices else None
        query_vectors = {
            claim_id: vector_store[int(item["embedding_vector_index"])]
            for claim_id, item in (candidate.get("query_vectors") or {}).items()
        }
        return {"chunks": chunks, "matrix": matrix, "query_vectors": query_vectors}
    except Exception as exc:
        raise RuntimeError(f"Unable to load prepared global RAG context for {sample}: {exc}") from exc


def scheduled_rag_claim_ids_for_audit(claims, rag_claim_ids=None):
    """Resolve standalone RAG defaults without overriding a pipeline plan."""
    if rag_claim_ids is None:
        return {
            claim.get("claim_id")
            for claim in claims or []
            if claim.get("claim_type") == "therapeutic_interpretation" and claim.get("claim_id")
        }
    return {str(claim_id) for claim_id in rag_claim_ids or []}


def cosine_similarity(query_vector, matrix):
    query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return np.dot(matrix_norm, query_norm)


def retrieve_evidence(claim_text, chunks, matrix, top_k=TOP_K, query_vector=None):
    if matrix is None or not chunks:
        return []

    claim_emb = query_vector if query_vector is not None else ollama_embed(claim_text)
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
    return re.sub(
        r"\s+",
        " ",
        str(text or "").lower().replace("φ", "phi"),
    ).strip()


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
            # Chunk normalization may collapse the blank line separating a
            # metadata header from full text.  Identifier fields are scalar;
            # never let the following article body become part of an ID.
            if key in {"year", "doi", "pmid", "pmcid"}:
                value = value.split()[0] if value else value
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
        evidence_body_text(chunk.get("text", "")),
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
        flattened_marker = re.search(
            r"\bAbstract(?!\s+sufficiency)\s*:?\s+",
            raw_text,
            flags=re.IGNORECASE,
        )
        if not flattened_marker:
            flattened_marker = re.search(
                r"\b(Full text|Body|Text):\s*",
                raw_text,
                flags=re.IGNORECASE,
            )
        if flattened_marker:
            return raw_text[flattened_marker.end():].strip()
        if "full text source:" in raw_text.lower():
            # Retrieved full-text chunks can be flattened and may not retain
            # an ABSTRACT label.  The fetcher header ends at its last scalar
            # article identifier; start scientific text immediately after it.
            header_prefix = raw_text[:1000]
            identifier_matches = list(re.finditer(
                r"\b(?:PMCID|PMID|DOI):\s*\S+",
                header_prefix,
                flags=re.IGNORECASE,
            ))
            if identifier_matches:
                return raw_text[identifier_matches[-1].end():].strip()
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
    body_alias_hit = any(phrase_in_text(alias, body_norm) for alias in profile["aliases"])
    header_alias_hit = any(phrase_in_text(alias, header_or_source) for alias in profile["aliases"])
    source_alias_hit = any(phrase_in_text(alias, source) for alias in profile["aliases"])

    warnings = []

    if header_alias_hit and not actual_alias_hit:
        warnings.append("query_only_sample_match")

    if source_alias_hit and not actual_alias_hit:
        warnings.append("source_filename_only_sample_match")

    if actual_alias_hit and not actual_context_hit:
        warnings.append("body_lacks_target_phage")

    # A target-bearing title/query must not smuggle a different named phage
    # through the exact-candidate route.  This is intentionally narrow: it
    # triggers only when the body/abstract names a recognised other phage and
    # never names the requested candidate itself.
    foreign_phage_patterns = {
        "p22": ["bacteriophage p22", "phage p22", "salmonella phage p22"],
        "t3": ["bacteriophage t3", "phage t3", "coliphage t3"],
        "t7": ["bacteriophage t7", "phage t7", "coliphage t7"],
        "phi29": ["bacteriophage phi29", "phage phi29"],
        "lambda": ["bacteriophage lambda", "phage lambda", "lambda phage"],
    }
    target_key = normalize_for_search(sample)
    foreign_named = any(
        any(pattern in body_norm for pattern in patterns)
        for key, patterns in foreign_phage_patterns.items()
        if key != target_key
    )
    if foreign_named and not body_alias_hit:
        warnings.append("known_non_target_context")
        warnings.append("title_body_topic_mismatch")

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
    normalized_sentences = re.split(r"(?<=[.!?])\s+", normalized)
    related_language_hit = any(
        any(phrase_in_text(alias, sentence) for alias in profile["aliases"])
        and any(phrase_in_text(term, sentence) for term in [
            "similarity to", "similar to", "related to", "relative of",
            "derived from", "p22-like", "t3-like", "t7-like", "lambda-like",
        ])
        for sentence in normalized_sentences
    )
    sample_phage_subject_hit = any(
        any(phrase_in_text(alias, sentence) for alias in profile["aliases"])
        and any(
            phrase_in_text(term, sentence)
            for term in profile["phage_context_terms"]
        )
        for sentence in normalized_sentences
    )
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
    elif (
        (title_alias_hit and title_context_hit)
        or (source_alias_hit and alias_hit and context_hit)
        or (alias_hit and context_hit and sample_phage_subject_hit)
    ):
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
        "judgment_status": status,
        "attempt_statuses": [],
        "summary": " ".join(notes),
        "supporting_risk_evidence": supporting_risk,
        "contradicting_evidence": contradicting,
        "notes": notes,
    }


def summarize_llm_evidence_consumption(claim_results, counters=None):
    """Expose the judge's terminal consumption state instead of hiding it in evidence rows."""
    verdict_rows = []
    for claim in claim_results or []:
        consistency = claim.get("paper_json_consistency") or {}
        for evidence in consistency.get("evidence", []) or []:
            if not evidence.get("llm_judge_used") and not evidence.get("llm_response_parsed"):
                continue
            verdict_rows.append({
                "claim_id": evidence.get("claim_id") or claim.get("claim_id"),
                "claim_text": evidence.get("claim_text") or claim.get("claim"),
                "candidate": claim.get("sample"),
                "evidence_id": evidence.get("citation") or evidence.get("source"),
                "evidence_verdict": evidence.get("llm_evidence_verdict"),
                "identity_scope": evidence.get("llm_identity_scope"),
                "required_domain": evidence.get("llm_required_domain"),
                "evidence_spans": evidence.get("llm_evidence_spans") or [],
                "verdict_consumed": bool(evidence.get("llm_verdict_consumed")),
                "consumption_status": evidence.get("llm_consumption_status"),
                "expected_effect": evidence.get("llm_expected_effect"),
                "more_fetching_needed": bool(evidence.get("llm_more_fetching_needed")),
                "suggested_next_query": evidence.get("llm_suggested_next_query") or "",
            })
    counters = dict(counters or LLM_JUDGE_COUNTERS)
    calls = int(counters.get("llm_judge_calls") or 0)
    cache_hits = int(counters.get("llm_judge_cache_hits") or 0)
    return {
        "calls_attempted": calls + cache_hits,
        "live_calls_attempted": calls,
        "cached_results_loaded": cache_hits,
        "responses_parsed": int(counters.get("llm_judge_responses_parsed") or 0),
        "verdicts_consumed": int(counters.get("llm_judge_verdicts_consumed") or 0),
        "verdicts_unconsumed": int(counters.get("llm_judge_verdicts_unconsumed") or 0),
        "claims_supported": int(counters.get("llm_judge_claims_supported") or 0),
        "claims_weakened": int(counters.get("llm_judge_claims_weakened") or 0),
        "claims_contradicted": int(counters.get("llm_judge_claims_contradicted") or 0),
        "claims_unresolved": int(counters.get("llm_judge_claims_unresolved") or 0),
        "follow_up_fetches_triggered": int(counters.get("llm_judge_follow_up_fetches_triggered") or 0),
        "claim_verdicts": verdict_rows,
    }


def audit_score_reliability(score_json: dict, chunks, claim_results, llm_counters=None):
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
    metadata_warning_severities = []
    metadata_warning_on_support = False
    for claim in claim_results:
        routes = claim.get("paper_json_consistency", {}).get("routes", {})
        for route, count in routes.items():
            route_totals[route] = route_totals.get(route, 0) + count
        if claim.get("claim_type") in {"lifestyle_safety", "amr_virulence", "host_evidence", "therapeutic_interpretation"}:
            for ev in claim.get("paper_json_consistency", {}).get("evidence", []):
                severity = ev.get("metadata_warning_severity") or metadata_warning_severity(ev.get("metadata_warnings", []))
                if severity != "none":
                    metadata_warning_severities.append(severity)
                if ev.get("paper_json_route") in {
                    "supports_score_claim",
                    "partially_supports_score_claim",
                    "supports_risk_penalty",
                    "supports_risk_penalty_not_priority",
                    "supports_manual_review_decision",
                } and severity in {"medium", "high"}:
                    metadata_warning_on_support = True
                if (
                    ev.get("claim_support_quality") == "direct_support"
                    and ev.get("paper_json_route") == "supports_score_claim"
                    and not ev.get("metadata_warnings")
                ):
                    clean_direct_safety_routes += 1

    has_hard_risk_marker = any(raw.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase", "amr", "virulence"])
    high_metadata_warning = "high" in metadata_warning_severities
    medium_or_high_metadata_warning = any(s in {"medium", "high"} for s in metadata_warning_severities)
    risk_penalty_support = (
        route_totals.get("supports_risk_penalty", 0)
        + route_totals.get("supports_risk_penalty_not_priority", 0)
        + route_totals.get("supports_manual_review_decision", 0)
        + route_totals.get("supports_negative_interpretation", 0)
        + route_totals.get("supports_exclusion_reason", 0)
    )

    if route_totals.get("contradicts_score_claim", 0) or route_totals.get("weakens_score_claim", 0) or any(status == "contradicts" for status in claim_consistency_statuses):
        score_literature_consistency = "contradicted"
    elif has_hard_risk_marker and risk_penalty_support:
        score_literature_consistency = "risk_penalty_supported"
    elif clean_direct_safety_routes > 0 and not high_metadata_warning:
        score_literature_consistency = "supported"
    elif route_totals.get("partially_supports_score_claim", 0) or route_totals.get("requires_full_text_for_score_claim", 0):
        score_literature_consistency = "partially_supported"
    elif (
        route_totals.get("supports_context_only", 0)
        or route_totals.get("supports_therapeutic_context_only", 0)
        or route_totals.get("supports_external_context_not_score_field", 0)
        or route_totals.get("external_host_context_only", 0)
        or any(status in {"general_context", "weak_context", "related_context", "does_not_address"} for status in claim_consistency_statuses)
    ):
        score_literature_consistency = "not_contradicted" if reported is not None and reported >= 0.75 else "context_only"
    elif any(status in {"general_context", "weak_context"} for status in claim_consistency_statuses):
        score_literature_consistency = "context_only"
    elif any(status == "missing" for status in claim_consistency_statuses):
        score_literature_consistency = "missing"
    else:
        score_literature_consistency = "missing"

    if score_literature_consistency == "supported" and metadata_warning_on_support:
        score_literature_consistency = "partially_supported_with_metadata_warnings"
    elif score_literature_consistency == "partially_supported" and medium_or_high_metadata_warning:
        score_literature_consistency = "partially_supported_with_metadata_warnings"
    elif score_literature_consistency in {"not_contradicted", "context_only"} and medium_or_high_metadata_warning:
        score_literature_consistency = "not_contradicted_with_metadata_warnings"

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

    # JSON arithmetic is diagnostic only.  The reliability label below is
    # driven by external evidence status, never by a clean reconstruction.
    if score_literature_consistency == "contradicted":
        reliability_label = "needs_manual_review"
    elif score_literature_consistency in {"supported", "risk_penalty_supported"}:
        reliability_label = "externally_supported"
    elif score_literature_consistency in {"partially_supported", "partially_supported_with_metadata_warnings"}:
        reliability_label = "externally_partially_supported"
    else:
        reliability_label = "externally_unresolved"

    therapeutic_verdict = next(
        (
            c.get("verdict")
            for c in claim_results
            if c.get("claim_type") == "therapeutic_interpretation"
        ),
        "unknown",
    )
    llm_evidence_consumption = summarize_llm_evidence_consumption(claim_results, llm_counters)

    score_reliability = {
        "reported_score": reported,
        "recomputed_score": recomputed,
        "score_arithmetic_status": arithmetic_status,
        "input_support_status": input_status,
        "literature_consistency": score_literature_consistency,
        "interpretation": score_interpretation,
        "penalty_reasons": penalty_reasons,
        "missing_inputs": missing_inputs,
        "score_json_consistency_confidence": 1.0 if arithmetic_status == "verified" else 0.0,
        "score_json_consistency_is_diagnostic_only": True,
        "external_claim_validation_confidence": (
            0.90 if score_literature_consistency == "supported" else 0.0
        ),
        "score_reliability": reliability_label,
        "ranking_reliability_effect": (
            "external_contradiction_requires_ranking_reconsideration"
            if score_literature_consistency == "contradicted"
            else "external_validation_required_no_ranking_reliability_increase"
        ),
        "llm_evidence_consumption": llm_evidence_consumption,
        "paper_json_route_counts": route_totals,
        "metadata_warning_severity_counts": {
            "high": metadata_warning_severities.count("high"),
            "medium": metadata_warning_severities.count("medium"),
            "low": metadata_warning_severities.count("low"),
        },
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
            "score_json_consistency_confidence": 1.0 if arithmetic_status == "verified" else 0.0,
            "score_json_consistency_is_diagnostic_only": True,
            "external_claim_validation_confidence": (
                0.90 if score_literature_consistency == "supported" else 0.0
            ),
            "score_reliability": reliability_label,
            "ranking_reliability_effect": (
                "external_contradiction_requires_ranking_reconsideration"
                if score_literature_consistency == "contradicted"
                else "external_validation_required_no_ranking_reliability_increase"
            ),
            "llm_evidence_consumption": llm_evidence_consumption,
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
    contract = claim_spec.extract_material_claim_specs(score_json)
    sample = contract["candidate_id"]
    candidate_identity = dict(score_json.get("_scientific_candidate_identity") or {})
    claims = []
    type_by_domain = {
        "amr_virulence": "amr_virulence",
        "lysogeny_lifestyle": "lifestyle_safety",
        "transduction_safety": "transduction_safety",
        "genome_quality": "genome_quality",
        "annotation": "annotation_completeness",
        "score_component": "material_score_component",
        "unmapped_material": "unmapped_material_claim",
    }
    for spec in contract.get("material_claim_specs") or []:
        reported = spec.get("reported_value")
        if isinstance(reported, dict) and isinstance(reported.get("reported_inputs"), dict):
            report_values = {**reported["reported_inputs"], "reported_score_component": reported.get("score")}
        elif isinstance(reported, dict):
            report_values = dict(reported)
        else:
            report_values = {"reported_value": reported}
        if candidate_identity:
            report_values["_scientific_candidate_identity"] = candidate_identity
        claims.append({
            **spec,
            "leaf_claim_id": spec["claim_id"],
            "claim_type": type_by_domain.get(spec.get("semantic_domain"), "material_score_component"),
            "sample": sample,
            "claim": spec["claim_text"],
            "report_values": report_values,
            "schema_claim_spec": True,
            "completion_blocking": spec.get("semantic_domain") == "unmapped_material",
        })
    host_evidence = score_json.get("host_evidence_score")
    host_value = get_host_value(host_evidence)
    claims.extend([
        {
            "claim_id": f"{sample}_HOST_EVIDENCE",
            "claim_type": "host_evidence",
            "sample": sample,
            "claim": (
                f"Host-range evidence for {sample} is missing or insufficient, limiting therapeutic prioritisation."
                if host_value is None else
                f"{sample} has host-range evidence that can contribute to therapeutic prioritisation."
            ),
            "report_values": {"host_evidence_score": host_evidence},
            "score_materiality": "nonmaterial_product_context",
            "ranking_materiality": False,
            "completion_blocking": False,
        },
        {
            "claim_id": f"{sample}_THERAPEUTIC_READINESS",
            "claim_type": "therapeutic_interpretation",
            "sample": sample,
            "claim": (
                f"The current evidence is sufficient to treat {sample} as a therapeutically validated phage candidate."
            ),
            "report_values": {
                "phage_quality_score": score_json.get("phage_quality_score"),
                "safety_gate": score_json.get("safety_gate"),
                "genomic_safety_score": score_json.get("genomic_safety_score"),
                "host_evidence_score": host_evidence,
            },
            "score_materiality": "nonmaterial_product_context",
            "ranking_materiality": False,
            "completion_blocking": False,
        },
    ])
    return claims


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
                "and should trigger automated adjudication."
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
                item = apply_metadata_warning_downgrade(item, "therapeutic_interpretation")
                candidate_limit = llm_judge_candidate_limit("therapeutic_interpretation")
                if LLM_JUDGE_ENABLED and llm_candidate_count < candidate_limit:
                    record_llm_candidate("therapeutic_interpretation")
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
                    if LLM_JUDGE_ENABLED and llm_candidate_count >= candidate_limit:
                        item["llm_judge_skipped_reason"] = "claim_type_candidate_limit_reached"
                        LLM_JUDGE_COUNTERS["llm_judge_skipped_stop_early"] += 1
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
    policy = evidence_policy.get_claim_policy(claim_obj["claim_type"])
    return {
        "sample": claim_obj.get("sample") or "unknown_sample",
        "claim_id": claim_obj["claim_id"],
        "leaf_claim_id": claim_obj.get("leaf_claim_id") or claim_obj["claim_id"],
        "claim_type": claim_obj["claim_type"],
        "canonical_claim_type": policy["canonical_claim_type"],
        "primary_evidence_layer": policy["primary_evidence_layer"],
        "literature_required_for_raw_claim": policy["literature_required_for_raw_claim"],
        "literature_role": (
            "direct_validation_required"
            if policy["literature_required_for_raw_claim"]
            else "interpretation_or_contradiction_only"
        ),
        "llm_judge_useful": policy["llm_judge_useful"],
        "affects_ranking": bool(claim_obj.get("ranking_materiality", policy["affects_ranking"])),
        "claim_text": claim_obj["claim"],
        "report_values": claim_obj.get("report_values", {}),
        "verdict": "NEEDS_MANUAL_REVIEW",
        "confidence": "low",
        "evidence_level": "E_weak_or_missing",
        "supporting_evidence": [],
        "contradicting_evidence": [],
        "missing_evidence": [],
        "cautions": [],
        "manual_review_required": True,
        "reasoning_summary": "",
        **{
            field: claim_obj.get(field)
            for field in (
                "source_json_path", "reported_value", "claim_text", "semantic_domain",
                "claim_direction", "score_materiality", "reported_score_effect",
                "ranking_materiality", "required_evidence_source_types",
                "resolving_evidence_source_types", "synonyms", "deterministic_rules",
                "llm_judge_allowed", "parent_claim_id", "schema_adapter_version",
                "schema_claim_spec", "completion_blocking",
            )
            if field in claim_obj
        },
    }


def score_json_evidence(summary, evidence_type="pipeline"):
    return {
        "source": "score.json",
        "evidence_type": evidence_type,
        "citation": "score.json",
        "summary": summary
    }


def final_cleanup(result):
    claim_type = result.get("claim_type")
    values = result.get("report_values", {}) or {}
    if claim_type == "lifestyle_safety":
        marker_detected = any(values.get(k) is True for k in ["integrase", "lysogeny", "recombinase", "transposase"])
        result["pipeline_status"] = "detected_red_flag" if marker_detected else "no_marker_detected"
        if marker_detected:
            result["verdict_detail"] = "pipeline_supported_hard_safety_penalty"
        else:
            result["verdict_detail"] = "pipeline_supported_no_marker_detected"
    elif claim_type == "amr_virulence":
        marker_detected = any(values.get(k) is True for k in ["amr", "virulence"])
        result["pipeline_status"] = "detected_red_flag" if marker_detected else "no_marker_detected"
        result["verdict_detail"] = "pipeline_supported_hard_safety_penalty" if marker_detected else "pipeline_supported_no_marker_detected"
    elif evidence_policy.is_pipeline_claim(claim_type):
        result["pipeline_status"] = "supported_by_score_json"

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


def primary_query_alias(sample: str):
    terms = sample_terms_for_matching(sample)
    for term in terms:
        if "bacteriophage" in term.lower():
            return term
    return terms[0] if terms else str(sample)


def quoted_query(alias: str, suffix: str):
    return f'"{alias}" {suffix}'


def claim_specific_queries(sample: str, claim_type: str, report_values=None):
    if not evidence_policy.should_trigger_online_fetch(claim_type):
        return []

    alias = primary_query_alias(sample)
    values = report_values or {}
    lifestyle_positive = bool(values.get("integrase") or values.get("lysogeny"))

    templates = {
        "lifestyle_safety_negative": [
            "strictly lytic",
            "virulent phage",
            "lytic lifecycle",
            "integrase",
            "lysogeny",
            "prophage",
            "transduction",
        ],
        "lifestyle_safety_positive": [
            "lysogeny",
            "prophage",
            "integrase",
            "generalized transduction",
            "repressor",
        ],
        "amr_virulence": [
            "complete genome genome characterization",
            "lytic virulent temperate lysogenic",
            "integrase recombinase transduction",
            "antibiotic resistance virulence toxin report",
            "citation chaining exact candidate safety",
        ],
        "host_evidence": [
            "host range",
            "EOP",
            "efficiency of plating",
            "receptor",
            "adsorption",
            "susceptible strains",
            "clinical isolates",
        ],
        "therapeutic_interpretation": [
            "phage therapy",
            "time-kill",
            "CFU reduction",
            "biofilm",
            "mouse infection",
            "in vivo",
            "safety toxicity endotoxin purity",
        ],
        "annotation_core": [
            "complete genome",
            "genome annotation",
            "portal protein",
            "terminase",
            "capsid",
            "tail fiber",
            "lysis genes",
        ],
    }

    if claim_type == "lifestyle_safety":
        key = "lifestyle_safety_positive" if lifestyle_positive else "lifestyle_safety_negative"
    elif claim_type in {"annotation_completeness", "core_phage_biology", "genome_quality"}:
        key = "annotation_core"
    else:
        key = claim_type

    return [quoted_query(alias, suffix) for suffix in templates.get(key, [])]


def needed_evidence_types_for_claim(claim_type: str, report_values=None):
    policy_types = evidence_policy.needed_evidence_types(claim_type, report_values)
    if policy_types:
        return policy_types

    if claim_type == "lifestyle_safety":
        values = report_values or {}
        if values.get("integrase") or values.get("lysogeny"):
            return ["lysogeny", "prophage", "integrase", "generalized_transduction", "repressor"]
        return ["strictly_lytic", "virulent_lifecycle", "integrase_absence", "lysogeny_absence", "prophage_absence"]
    if claim_type == "amr_virulence":
        return ["genome_safety", "amr_screening", "virulence_gene_screening", "toxin_gene_screening"]
    if claim_type == "transduction_safety":
        return ["generalized_transduction", "horizontal_gene_transfer", "transducing_particles"]

    if claim_type == "host_evidence":
        return ["host_range", "EOP", "receptor", "adsorption", "susceptible_strains", "clinical_isolates"]
    if claim_type == "therapeutic_interpretation":
        return ["host_range", "EOP", "time_kill", "CFU_reduction", "biofilm_reduction", "in_vivo", "safety_purity"]
    if claim_type in {"annotation_completeness", "core_phage_biology", "genome_quality"}:
        return ["complete_genome", "genome_annotation", "portal_protein", "terminase", "capsid", "tail_fiber", "lysis_genes"]
    return ["claim_specific_direct_evidence"]


def has_clean_direct_claim_support(claim_result: dict):
    for bucket in ("supporting_evidence", "paper_evidence_used"):
        for ev in claim_result.get(bucket, []) or []:
            if (
                ev.get("claim_support_quality") == "direct_support"
                and ev.get("paper_json_route") == "supports_score_claim"
                and not ev.get("metadata_warnings")
            ):
                return True
    return False


def direct_support_requires_resolving_source_upgrade(claim_result: dict) -> bool:
    """Detect research-grade lifecycle support that still needs acquisition.

    An abstract can establish a useful exact-phage lifecycle observation, but
    the material lifecycle leaf explicitly asks for peer-reviewed full text or
    exact experimental characterization.  Treating the abstract as a reason
    not to schedule that configured route left a customer-facing leaf pending
    with no executable request.
    """
    if claim_result.get("claim_type") != "lifestyle_safety":
        return False
    resolving_types = set(
        claim_result.get("resolving_evidence_source_types") or []
    )
    if not resolving_types:
        return False
    direct_rows = [
        ev
        for bucket in ("supporting_evidence", "paper_evidence_used")
        for ev in claim_result.get(bucket, []) or []
        if ev.get("claim_support_quality") == "direct_support"
        and ev.get("paper_json_route") == "supports_score_claim"
        and not ev.get("metadata_warnings")
    ]
    if not direct_rows:
        return False
    return not any(
        str(ev.get("source_type") or ev.get("evidence_type") or "")
        in resolving_types
        for ev in direct_rows
    )


def claim_needs_missing_evidence_request(claim_result: dict):
    if (
        claim_result.get("stop_early_reason") == "blocked_by_hard_safety_flags_or_manual_review"
        and claim_result.get("claim_type") not in {"lifestyle_safety", "amr_virulence", "transduction_safety"}
    ):
        return False

    if (
        has_clean_direct_claim_support(claim_result)
        and not direct_support_requires_resolving_source_upgrade(claim_result)
    ):
        return False

    if not evidence_policy.should_trigger_online_fetch(claim_result.get("claim_type")):
        return bool(claim_result.get("missing_evidence"))

    verdict = str(claim_result.get("verdict") or "").lower()
    if verdict in {
        "missing",
        "insufficient_evidence",
        "data_gap_confirmed",
        "needs_manual_review",
        "pipeline_supported_only",
    }:
        return True

    paper_consistency = claim_result.get("paper_json_consistency", {}) or {}
    status = str(paper_consistency.get("status") or claim_result.get("literature_consistency") or "").lower()
    if status in {
        "missing",
        "weak",
        "weak_context",
        "does_not_address",
        "requires_full_text",
        "not_addressed",
        "context_only",
        "general_context",
    }:
        return True

    routes = paper_consistency.get("routes", {}) or {}
    weak_routes = {
        "does_not_address_score_claim",
        "requires_full_text_for_score_claim",
        "supports_context_only",
        "external_host_context_only",
        "rejected_for_this_claim",
    }
    if any(routes.get(route, 0) for route in weak_routes):
        return True

    if claim_result.get("missing_evidence"):
        return True

    for bucket in ("supporting_evidence", "paper_evidence_used"):
        for ev in claim_result.get(bucket, []) or []:
            if ev.get("metadata_warnings"):
                return True

    return False


def request_priority_for_claim(claim_result: dict):
    claim_type = claim_result.get("claim_type")
    if claim_type in {"therapeutic_interpretation", "host_evidence", "lifestyle_safety", "amr_virulence", "transduction_safety"}:
        return "high"
    if not evidence_policy.should_trigger_online_fetch(claim_type):
        return "medium"
    if claim_result.get("verdict") in {"CONTRADICTED", "DATA_GAP_CONFIRMED", "INSUFFICIENT_EVIDENCE"}:
        return "high"
    return "medium"


def request_reason_for_claim(claim_result: dict):
    claim_type = claim_result.get("claim_type")
    verdict = claim_result.get("verdict", "UNKNOWN")
    missing = claim_result.get("missing_evidence", []) or []
    policy_reason = evidence_policy.missing_request_reason(claim_type)
    if policy_reason:
        return policy_reason
    if claim_type == "therapeutic_interpretation":
        return "Therapeutic readiness is not cleanly supported by direct sample-specific evidence."
    if claim_type == "host_evidence":
        return "Host evidence is missing, weak, or needs strain-level validation."
    if claim_type == "lifestyle_safety":
        return "Lifestyle safety evidence is missing, weak, or affected by metadata/claim-routing uncertainty."
    if claim_type == "amr_virulence":
        return "AMR/virulence safety evidence is missing, weak, or requires direct genome-safety validation."
    if claim_type == "transduction_safety":
        return "Exact-phage natural-infection transduction or horizontal-gene-transfer evidence is required for this score-material safety claim."
    if claim_type in {"annotation_completeness", "core_phage_biology", "genome_quality"}:
        return "Annotation/core-genome evidence remains weak enough to affect audit confidence."
    if missing:
        return f"{verdict}; missing evidence: {', '.join(missing[:3])}."
    return f"{verdict}; additional direct claim-specific evidence is needed."


def missing_evidence_request_type(claim_result: dict, queries=None):
    claim_type = claim_result.get("claim_type")
    missing_text = " ".join(str(item or "") for item in claim_result.get("missing_evidence", []) or []).lower()
    reason_text = request_reason_for_claim(claim_result).lower()
    needed_text = " ".join(needed_evidence_types_for_claim(claim_type, claim_result.get("report_values"))).lower()
    combined = " ".join([claim_type or "", missing_text, reason_text, needed_text])

    if claim_type in {"lifestyle_safety", "amr_virulence", "transduction_safety"} and queries:
        return "fetchable_literature_gap"
    if any(term in combined for term in ["manual review", "hypothetical protein", "borderline"]):
        return "manual_review_gap"
    if (
        claim_type in {"genome_quality", "lifestyle_safety", "amr_virulence", "annotation_completeness", "core_phage_biology", "ranking_claim"}
        or any(term in combined for term in [
            "database names",
            "database versions",
            "search thresholds",
            "annotation provenance",
            "annotation tool versions",
            "pipeline provenance",
        ])
    ):
        return "pipeline_provenance_gap"
    if claim_type in {"host_evidence", "therapeutic_interpretation"} and queries:
        return "fetchable_literature_gap"
    return "non_fetchable_metadata_gap"


def schema_claim_queries(sample: str, claim: dict) -> list:
    """Generate candidate-agnostic queries from CandidateIdentity + ClaimSpec.

    Absence claims deliberately search for the positive hazard as a
    contradiction strategy; absence of search results never becomes support.
    """
    if claim.get("claim_type") == "unmapped_material_claim":
        return []
    domain = str(claim.get("semantic_domain") or "score_component")
    direction = str(claim.get("claim_direction") or "")
    synonyms = [str(term).strip() for term in claim.get("synonyms") or [] if str(term).strip()]
    if not synonyms:
        synonyms = [domain.replace("_", " ")]
    identity = f'"bacteriophage {sample}"'
    queries = []
    claim_scope = str(claim.get("claim_scope") or "")
    if claim_scope == "genomic_marker_screen":
        # Stage marker retrieval: first retrieve the exact genome analysis,
        # then search explicit hazard-marker terminology. Do not overload the
        # marker claim with an observed-lifecycle-only query.
        queries.append(
            f'{identity} ("complete genome" OR "genome sequence" OR "genome annotation")'
        )
        if domain == "amr_virulence":
            queries.append(
                f"{identity} "
                "(antibiotic resistance OR virulence OR toxin) detected present risk"
            )
        else:
            queries.append(
                f'{identity} (integrase OR repressor OR lysogeny OR prophage)'
            )
        return list(dict.fromkeys(queries))
    if domain == "lysogeny_lifestyle":
        # Stage observed-lifecycle retrieval separately from genomic-marker
        # retrieval.  The first query intentionally matches ordinary wording
        # such as "the lytic cycle of phi29" instead of requiring the paper to
        # use a narrow phrase such as "obligately lytic".  Backend field
        # syntax is explicit so PubMed and Europe PMC do not have to interpret
        # one overconstrained cross-backend query.
        phage_alias = f"phage {sample}"
        bacteriophage_alias = f"bacteriophage {sample}"
        return [
            {
                "label": "exact-candidate-lifecycle-terminology",
                "europe_pmc_query": (
                    f'(TITLE:"{phage_alias}" OR ABSTRACT:"{phage_alias}") AND '
                    '(TITLE:"lytic cycle" OR ABSTRACT:"lytic cycle" OR '
                    'TITLE:lysogeny OR ABSTRACT:lysogeny OR '
                    'TITLE:lysogenic OR ABSTRACT:lysogenic)'
                ),
                "pubmed_query": (
                    f'("{phage_alias}"[Title/Abstract]) AND '
                    '("lytic cycle"[Title/Abstract] OR '
                    'lysogeny[Title/Abstract] OR lysogenic[Title/Abstract])'
                ),
                "identity_filter_mode": "already_scoped",
                "strategy_class": "exact_candidate_lifecycle_terminology",
            },
            {
                "label": "exact-candidate-lifecycle-direction",
                "europe_pmc_query": (
                    f'(TITLE:"{bacteriophage_alias}" OR '
                    f'ABSTRACT:"{bacteriophage_alias}" OR '
                    f'TITLE:"{sample}" OR ABSTRACT:"{sample}") AND '
                    '(TITLE:virulent OR ABSTRACT:virulent OR '
                    'TITLE:"lytic phage" OR ABSTRACT:"lytic phage" OR '
                    'TITLE:temperate OR ABSTRACT:temperate)'
                ),
                "pubmed_query": (
                    f'("{bacteriophage_alias}"[Title/Abstract] OR '
                    f'"{sample}"[Title/Abstract]) AND '
                    '(virulent[Title/Abstract] OR '
                    '"lytic phage"[Title/Abstract] OR '
                    'temperate[Title/Abstract])'
                ),
                "identity_filter_mode": "already_scoped",
                "strategy_class": "exact_candidate_lifecycle_direction",
            },
        ]

    domain_terms = {
        "amr_virulence": "genome antibiotic resistance virulence toxin",
        "transduction_safety": "generalized transduction horizontal gene transfer packaging",
        "genome_quality": "complete genome assembly annotation",
        "annotation": "published genome annotation coding sequences",
        "score_component": "experimental characterization genome annotation",
    }.get(domain, domain.replace("_", " "))
    queries.append(f"{identity} {domain_terms}")
    if direction == "absence":
        queries.append(f"{identity} ({' OR '.join(synonyms[:4])}) detected present risk")
    else:
        queries.append(f"{identity} ({' OR '.join(synonyms[:4])}) characterization")
    return list(dict.fromkeys(queries))


def generate_missing_evidence_requests(sample: str, score_file: Path, claim_results):
    requests_out = []

    for claim in claim_results:
        if not claim_needs_missing_evidence_request(claim):
            continue

        claim_type = claim.get("claim_type")
        queries = (
            schema_claim_queries(sample, claim)
            if claim.get("schema_claim_spec") else
            claim_specific_queries(sample, claim_type, claim.get("report_values"))
        )
        request_type = missing_evidence_request_type(claim, queries=queries)
        if claim_type == "material_score_component" and queries:
            request_type = "fetchable_literature_gap"
        if claim_type == "unmapped_material_claim":
            request_type = "schema_adapter_gap"
        fetch_allowed = request_type == "fetchable_literature_gap"

        requests_out.append({
            "claim_id": claim.get("claim_id"),
            "leaf_claim_id": claim.get("leaf_claim_id") or claim.get("claim_id"),
            "claim_type": claim_type,
            "candidate_id": claim.get("sample") or sample,
            "semantic_domain": claim.get("semantic_domain"),
            "claim_direction": claim.get("claim_direction"),
            "score_materiality": claim.get("score_materiality"),
            "reported_score_effect": claim.get("reported_score_effect"),
            "ranking_materiality": claim.get("ranking_materiality"),
            "required_evidence_source_types": list(claim.get("required_evidence_source_types") or []),
            "resolving_evidence_source_types": list(claim.get("resolving_evidence_source_types") or []),
            "synonyms": list(claim.get("synonyms") or []),
            "schema_adapter_version": claim.get("schema_adapter_version"),
            "completion_blocking": bool(claim.get("completion_blocking")),
            "request_type": request_type,
            "fetch_allowed": fetch_allowed,
            "fetch_exclusion_reason": None if fetch_allowed else f"{request_type}_is_not_a_literature_fetch_gap",
            "priority": request_priority_for_claim(claim),
            "reason": request_reason_for_claim(claim),
            "needed_evidence_types": needed_evidence_types_for_claim(claim_type, claim.get("report_values")),
            "suggested_queries": queries if fetch_allowed else [],
            "stop_condition": (
                "At least one clean direct sample-specific evidence item is found for this claim, "
                "or no relevant records are returned."
            ),
            "status": "open",
        })

    return {
        "sample": sample,
        "score_file": str(score_file),
        "requests": requests_out,
    }


def write_missing_evidence_requests(sample: str, score_file: Path, claim_results):
    request_payload = generate_missing_evidence_requests(sample, score_file, claim_results)
    path = OUTPUTS_DIR / f"{safe_filename(sample)}_missing_evidence_requests.json"
    path.write_text(json.dumps(request_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, request_payload


def matches_to_paper_evidence(matches):
    evidence = []
    seen = set()

    ordered_matches = sorted(
        matches or [],
        key=lambda match: 0 if match.get("source_type") in {
            "pdf_full_text", "retrieved_full_text", "manual_text",
        } else 1,
    )
    for match in ordered_matches:
        source = match.get("source")
        citation = match.get("citation") or source
        metadata = match.get("metadata") or parse_evidence_header(match.get("text", ""))
        key = (
            str(metadata.get("pmid") or "").casefold(),
            str(metadata.get("doi") or "").casefold(),
            str(metadata.get("pmcid") or "").casefold(),
            normalize_for_search(metadata.get("title") or source or citation or ""),
        )
        if not source or key in seen:
            continue
        # The generic chunk excerpt starts with the retrieval header.  Retain
        # a small, deterministic, claim-addressing passage as the actual
        # score-judgment text so metadata and search-query wording cannot
        # become the apparent scientific finding.
        passage = claim_addressing_passage(
            match.get("text", ""),
            match.get("claim_type"),
            match.get("sample"),
        )
        snippet = passage or match.get("excerpt") or chunk_excerpt(match.get("text", ""))
        seen.add(key)
        evidence.append({
            "source": source,
            "source_path": match.get("source_path"),
            "source_title": metadata.get("title"),
            "source_type": match.get("source_type", "retrieved_text"),
            "evidence_type": match.get("source_type", "retrieved_text"),
            "citation": citation,
            "pmid": metadata.get("pmid"),
            "doi": metadata.get("doi"),
            "pmcid": metadata.get("pmcid"),
            "year": metadata.get("year"),
            "evidence_scope": match.get("evidence_scope", "unknown"),
            "canonical_reference_accession": match.get(
                "canonical_reference_accession"
            ),
            "candidate_accession": match.get("candidate_accession"),
            "exact_delfi_input_identity_proven": bool(
                match.get("exact_delfi_input_identity_proven")
            ),
            "exact_delfi_input_hash": match.get("exact_delfi_input_hash"),
            "identity_precision": match.get("identity_precision"),
            "claim_relevance": match.get("claim_relevance"),
            "manual_review_required": bool(
                match.get("manual_review_required")
            ),
            "summary": snippet,
            "snippet": snippet,
            "snippet_or_finding": snippet,
            "evidence_text": match.get("text", ""),
            "judgment_passage": passage,
            "fulltext_checked": match.get("source_type") in {"pdf_full_text", "retrieved_full_text", "manual_text"},
            "pdf_or_fulltext_checked": match.get("source_type") in {"pdf_full_text", "retrieved_full_text", "manual_text"},
            "local_fulltext_path": match.get("source_path") if match.get("source_type") in {"pdf_full_text", "retrieved_full_text", "manual_text"} else None,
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
            "llm_response_parsed": match.get("llm_response_parsed", False),
            "llm_evidence_verdict": match.get("llm_evidence_verdict"),
            "llm_identity_scope": match.get("llm_identity_scope"),
            "llm_required_domain": match.get("llm_required_domain"),
            "llm_evidence_spans": match.get("llm_evidence_spans", []),
            "llm_verdict_consumed": match.get("llm_verdict_consumed", False),
            "llm_consumption_status": match.get("llm_consumption_status"),
            "llm_expected_effect": match.get("llm_expected_effect"),
            "llm_more_fetching_needed": match.get("llm_more_fetching_needed", False),
            "llm_suggested_next_query": match.get("llm_suggested_next_query", ""),
            "applicability_judgment_id": match.get("applicability_judgment_id"),
            "applicability_target_claim_id": match.get("applicability_target_claim_id"),
            "applicability_judgment_method": match.get("applicability_judgment_method"),
            "applicability_judgment_status": match.get("applicability_judgment_status"),
            "candidate_system": match.get("candidate_system"),
            "lifecycle_phenomenon": match.get("lifecycle_phenomenon"),
            "score_effect_scope": match.get("score_effect_scope"),
            "stable_lysogeny_supported": bool(match.get("stable_lysogeny_supported")),
            "genomic_marker_implication": bool(match.get("genomic_marker_implication")),
            "ambiguous_material_applicability": bool(match.get("ambiguous_material_applicability")),
            "judgment_pending": bool(match.get("judgment_pending")),
            "full_text_review_required": bool(match.get("full_text_review_required")),
            "abstract_sufficient_for_applicability": bool(match.get("abstract_sufficient_for_applicability")),
            "claim_id": match.get("claim_id"),
            "leaf_claim_id": match.get("leaf_claim_id") or match.get("claim_id"),
            "primary_leaf_claim_id": (
                match.get("primary_leaf_claim_id")
                or match.get("leaf_claim_id")
                or match.get("claim_id")
            ),
            "target_leaf_claim_ids": list(dict.fromkeys(
                match.get("target_leaf_claim_ids")
                or [match.get("leaf_claim_id") or match.get("claim_id")]
            )),
            "claim_text": match.get("claim_text") or match.get("claim"),
            "metadata_warnings": match.get("metadata_warnings", []),
            "metadata_warning_severity": match.get("metadata_warning_severity", metadata_warning_severity(match.get("metadata_warnings", []))),
            "downgrade_reasons": match.get("downgrade_reasons", []),
        })

    return evidence


def claim_addressing_passage(text: str, claim_type: str | None, sample: str | None):
    """Return one reproducible scientific passage for a deterministic route.

    This is deliberately narrow: it selects only a sentence bearing the
    decisive term for the claim type.  It does not infer a result from an
    article title, a query header, or the absence of a hit.
    """
    metadata = parse_evidence_header(text)
    body = " ".join([
        metadata.get("abstract", ""),
        evidence_body_text(text),
    ])
    sentences = [
        " ".join(sentence.split())
        for sentence in re.split(r"(?<=[.!?])\s+", body)
        if len(sentence.split()) >= 5
    ]
    lifestyle_terms = [
            "strictly lytic", "obligately lytic", "virulent phage",
            "lytic cycle", "lytic-cycle", "lytic lifecycle", "lytic life cycle",
            "no known lysogenic cycle", "no lysogeny", "does not form lysogens",
            # A reported ability to enter a lysogenic state directly weakens
            # a DELFI no-temperate-risk claim, even when the paper does not
            # use the noun "lysogeny".  Preserve this exact sentence rather
            # than falling back to the retrieval header.
            "lysogenic infection", "transient lysogenic", "lysogenic state",
            "integrase", "temperate phage", "prophage",
    ]
    terms_by_claim = {
        "lifestyle_safety": lifestyle_terms,
        "temperate_lifestyle_risk": lifestyle_terms,
        "temperate_lifestyle_risk_absence": lifestyle_terms,
        "amr_virulence": [
            "antibiotic resistance genes", "antimicrobial resistance genes",
            "virulence genes", "virulence factors", "toxin genes", "amrfinder",
        ],
        "amr_virulence_absence": [
            "antibiotic resistance genes", "antimicrobial resistance genes",
            "virulence genes", "virulence factors", "toxin genes", "amrfinder",
        ],
        "transduction_safety": [
            "generalized transduction", "transduction", "horizontal gene transfer",
            "gene transfer", "transducing particles",
        ],
        "transduction_safety_absence": [
            "generalized transduction", "transduction", "horizontal gene transfer",
            "gene transfer", "transducing particles",
        ],
    }
    terms = terms_by_claim.get(str(claim_type or ""), [])
    sample_value = str(sample or "").strip()
    sample_terms = [
        normalize_for_search(value)
        for value in sample_terms_for_matching(sample_value)
        if normalize_for_search(value)
    ] if sample_value else []
    for sentence in sentences:
        normalized = normalize_for_search(sentence)
        if terms and not any(normalize_for_search(term) in normalized for term in terms):
            continue
        if sample_terms and not any(term in normalized for term in sample_terms):
            continue
        return sentence
    if str(claim_type or "") in {
        "lifestyle_safety",
        "temperate_lifestyle_risk",
        "temperate_lifestyle_risk_absence",
    }:
        # Some papers declare the virulent class in one sentence and name the
        # natural wild-type candidate in the immediately following sentence.
        # Preserve both sentences as one evidence passage rather than
        # inferring direction from a retrieval header.
        for index, sentence in enumerate(sentences):
            normalized = normalize_for_search(sentence)
            if not (
                "wild-type" in normalized
                and "phage" in normalized
                and any(term in normalized for term in sample_terms)
            ):
                continue
            if index == 0:
                continue
            prior = normalize_for_search(sentences[index - 1])
            if any(normalize_for_search(term) in prior for term in lifestyle_terms):
                return f"{sentences[index - 1]} {sentence}"
    return None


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
    "supports_negative_interpretation",
    "supports_manual_review_decision",
    "supports_exclusion_reason",
    "supports_risk_penalty_not_priority",
    "supports_external_context_not_score_field",
    "external_host_context_only",
    "supports_context_only",
    "supports_therapeutic_context_only",
    "rejected_for_this_claim",
]

LLM_EVIDENCE_VERDICTS = {
    "supports_reported_claim",
    "weakens_reported_claim",
    "contradicts_reported_claim",
    "does_not_validate_reported_claim",
    "insufficient_text",
    "wrong_candidate",
    "wrong_domain",
}

LLM_EVIDENCE_EFFECTS = {
    "supports_reported_claim": ("increase_within_confidence_cap", "may_support_separator_within_cap"),
    "weakens_reported_claim": ("decrease_score_reliability", "reconsider_ranking"),
    "contradicts_reported_claim": ("strongly_decrease_score_reliability", "recalculate_and_manual_review"),
    "does_not_validate_reported_claim": ("unchanged", "unresolved_no_ranking_change"),
    "insufficient_text": ("unchanged", "unresolved_fetch_full_text_or_manual_review"),
    "wrong_candidate": ("unchanged", "exclude_evidence_and_requery_exact_candidate"),
    "wrong_domain": ("unchanged", "exclude_evidence_and_requery_required_domain"),
}

def llm_evidence_verdict_from_route(route: str, quality: str) -> str:
    if route == "contradicts_score_claim":
        return "contradicts_reported_claim"
    if route == "weakens_score_claim":
        return "weakens_reported_claim"
    if route == "requires_full_text_for_score_claim":
        return "insufficient_text"
    if route == "supports_score_claim" and quality == "direct_support":
        return "supports_reported_claim"
    if route in {"rejected_for_this_claim"} or quality in {"non_target", "content_mismatch"}:
        return "wrong_candidate" if quality == "non_target" else "wrong_domain"
    return "does_not_validate_reported_claim"


def llm_route_for_evidence_verdict(verdict: str) -> tuple[str, str]:
    mapping = {
        "supports_reported_claim": ("direct_support", "supports_score_claim"),
        "weakens_reported_claim": ("partial_support", "weakens_score_claim"),
        "contradicts_reported_claim": ("partial_support", "contradicts_score_claim"),
        "does_not_validate_reported_claim": ("does_not_support_claim", "does_not_address_score_claim"),
        "insufficient_text": ("weak_context", "requires_full_text_for_score_claim"),
        "wrong_candidate": ("non_target", "rejected_for_this_claim"),
        "wrong_domain": ("content_mismatch", "rejected_for_this_claim"),
    }
    return mapping[verdict]


def required_evidence_domain(claim_type: str) -> str:
    return {
        "amr_virulence": "amr_virulence",
        "lifestyle_safety": "lysogeny_lifestyle",
        "host_evidence": "host_range",
        "therapeutic_interpretation": "therapeutic_efficacy",
        "ranking_claim": "ranking_separator",
        "genome_quality": "genome_quality",
        "annotation_completeness": "annotation",
        "core_phage_biology": "genome_quality",
    }.get(claim_type, "unknown")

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

LLM_JUDGE_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "evidence_verdict",
        "identity_scope",
        "required_domain",
        "claim_support_quality",
        "paper_json_route",
        "manual_review_required",
        "confidence",
        "route_reason",
        "paper_fact_used",
        "score_json_fact_used",
        "quoted_trigger",
        "exact_evidence_spans",
        "more_fetching_needed",
        "suggested_next_query",
    ],
    "properties": {
        "evidence_verdict": {
            "type": "string",
            "enum": sorted(LLM_EVIDENCE_VERDICTS),
        },
        "identity_scope": {"type": "string"},
        "required_domain": {"type": "string"},
        "claim_support_quality": {
            "type": "string",
            "enum": CLAIM_SUPPORT_QUALITIES,
        },
        "paper_json_route": {
            "type": "string",
            "enum": PAPER_JSON_ROUTES,
        },
        "manual_review_required": {"type": "boolean"},
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "route_reason": {"type": "string"},
        "paper_fact_used": {"type": "string"},
        "score_json_fact_used": {"type": "string"},
        "quoted_trigger": {"type": "string"},
        "exact_evidence_spans": {
            "type": "array",
            "items": {"type": "string"},
        },
        "more_fetching_needed": {"type": "boolean"},
        "suggested_next_query": {"type": "string"},
    },
}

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


def claim_support_response(
    quality: str,
    reason: str,
    route: str,
    extra_reasons=None,
    applicability=None,
) -> dict:
    reasons = []
    if reason:
        reasons.append(reason)
    reasons.extend(extra_reasons or [])
    if route not in PAPER_JSON_ROUTES:
        route = "does_not_address_score_claim"
    response = {
        "claim_support_quality": quality,
        "claim_support_reasons": reasons,
        "paper_json_route": route,
        "route_reason": reason or "No claim-specific route reason was generated.",
    }
    if applicability:
        response.update(applicability)
    return response


def metadata_warning_severity(warnings) -> str:
    warning_set = set(warnings or [])
    high = {
        "doi_title_mismatch",
        "pmid_title_mismatch",
        "pmcid_title_mismatch",
        "title_body_topic_mismatch",
        "known_non_target_context",
        "body_lacks_target_phage",
        "query_only_sample_match",
        "non_phage_T3_context",
    }
    medium = {
        "pmcid_format_suspicious",
        "query_title_target_mismatch",
        "source_filename_only_sample_match",
        "likely_reference_or_background_contamination",
        "reference_list_or_citation_contamination",
        "doi_format_suspicious",
        "pmid_format_suspicious",
    }
    if warning_set & high:
        return "high"
    if warning_set & medium:
        return "medium"
    if warning_set:
        return "low"
    return "none"


def apply_metadata_warning_downgrade(item: dict, claim_type: str) -> dict:
    severity = metadata_warning_severity(item.get("metadata_warnings", []))
    item["metadata_warning_severity"] = severity
    if severity not in {"medium", "high"}:
        return item

    route = item.get("paper_json_route")
    quality = item.get("claim_support_quality")
    if quality != "direct_support" and route != "supports_score_claim":
        return item

    downgraded = dict(item)
    if claim_type == "therapeutic_interpretation":
        downgraded["claim_support_quality"] = "general_context"
        downgraded["paper_json_route"] = "supports_therapeutic_context_only"
    elif claim_type == "host_evidence":
        downgraded["claim_support_quality"] = "related_context"
        downgraded["paper_json_route"] = "supports_external_context_not_score_field"
    elif claim_type in {"lifestyle_safety", "amr_virulence"}:
        downgraded["claim_support_quality"] = "partial_support" if severity == "medium" else "metadata_contaminated"
        downgraded["paper_json_route"] = "partially_supports_score_claim" if severity == "medium" else "rejected_for_this_claim"
    else:
        downgraded["claim_support_quality"] = "partial_support"
        downgraded["paper_json_route"] = "partially_supports_score_claim"

    reason = (
        f"Metadata warning severity={severity} blocks direct score support; "
        "evidence was downgraded from direct support."
    )
    downgraded.setdefault("claim_support_reasons", []).append(reason)
    downgraded["route_reason"] = f"{downgraded.get('route_reason', '')} {reason}".strip()
    downgraded.setdefault("downgrade_reasons", []).append("metadata warning downgraded claim route")
    return downgraded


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

    evidence_verdict = data.get("evidence_verdict") or data.get("verdict")
    quality = data.get("claim_support_quality")
    route = data.get("paper_json_route")
    # The public judge contract uses supports|weakens|contradicts|
    # does_not_address, while the internal route schema carries the more
    # explicit *_reported_claim names.  Accept both forms (and a route placed
    # in evidence_verdict by a local model) before validating the response.
    verdict_aliases = {
        "supports": "supports_reported_claim",
        "supports_score_claim": "supports_reported_claim",
        "partially_supports_score_claim": "supports_reported_claim",
        "weakens": "weakens_reported_claim",
        "weakens_score_claim": "weakens_reported_claim",
        "contradicts": "contradicts_reported_claim",
        "contradicts_score_claim": "contradicts_reported_claim",
        "does_not_address": "does_not_validate_reported_claim",
        "does_not_address_score_claim": "does_not_validate_reported_claim",
        "does_not_support_claim": "does_not_validate_reported_claim",
        "direct_support": "supports_reported_claim",
        "requires_full_text_for_score_claim": "insufficient_text",
    }
    if isinstance(evidence_verdict, str):
        evidence_verdict = verdict_aliases.get(evidence_verdict.strip(), evidence_verdict.strip())
    if evidence_verdict:
        if evidence_verdict not in LLM_EVIDENCE_VERDICTS:
            raise ValueError(f"Invalid evidence_verdict: {evidence_verdict}")
        derived_quality, derived_route = llm_route_for_evidence_verdict(evidence_verdict)
        quality = quality or derived_quality
        route = route or derived_route
    evidence_verdict = evidence_verdict or llm_evidence_verdict_from_route(route, quality)
    confidence = data.get("confidence")
    if isinstance(confidence, (int, float)):
        confidence = "high" if confidence >= 0.9 else "medium" if confidence >= 0.6 else "low"

    if quality not in CLAIM_SUPPORT_QUALITIES:
        raise ValueError(f"Invalid claim_support_quality: {quality}")
    if route not in PAPER_JSON_ROUTES:
        raise ValueError(f"Invalid paper_json_route: {route}")
    if confidence not in {"high", "medium", "low"}:
        raise ValueError(f"Invalid confidence: {confidence}")
    if not isinstance(data.get("manual_review_required"), bool):
        manual_review_required = evidence_verdict in {
            "contradicts_reported_claim", "insufficient_text", "wrong_candidate", "wrong_domain",
        }
    else:
        manual_review_required = data["manual_review_required"]

    spans = data.get("evidence_spans") or data.get("exact_evidence_spans") or []
    if isinstance(spans, str):
        spans = [spans]
    if not isinstance(spans, list):
        raise ValueError("evidence_spans must be an array")
    normalized_spans = []
    for span in spans:
        if isinstance(span, dict):
            text = str(span.get("text") or span.get("span") or "").strip()
            if text:
                normalized_spans.append({
                    "text": text[:500],
                    "start": span.get("start"),
                    "end": span.get("end"),
                })
        elif str(span).strip():
            normalized_spans.append({"text": str(span).strip()[:500], "start": None, "end": None})
    quoted_trigger = str(data.get("quoted_trigger") or "").strip()[:240]
    if quoted_trigger and not normalized_spans:
        normalized_spans.append({"text": quoted_trigger, "start": None, "end": None})

    expected_effects = LLM_EVIDENCE_EFFECTS[evidence_verdict]
    validated = {
        "claim_support_quality": quality,
        "paper_json_route": route,
        "evidence_verdict": evidence_verdict,
        "identity_scope": str(data.get("identity_scope") or "unknown").strip()[:160],
        "required_domain": str(data.get("required_domain") or "unknown").strip()[:120],
        "manual_review_required": manual_review_required,
        "confidence": confidence,
        "route_reason": str(data.get("route_reason") or "").strip()[:600],
        "paper_fact_used": str(data.get("paper_fact_used") or "").strip()[:360],
        "score_json_fact_used": str(data.get("score_json_fact_used") or "").strip()[:360],
        "quoted_trigger": quoted_trigger,
        "evidence_spans": normalized_spans,
        "expected_score_reliability_effect": expected_effects[0],
        "expected_ranking_reliability_effect": expected_effects[1],
        "more_fetching_needed": bool(data.get("more_fetching_needed", False)),
        "suggested_next_query": str(data.get("suggested_next_query") or "").strip()[:500],
    }
    if data.get("llm_status"):
        validated["llm_status"] = str(data.get("llm_status"))
    if data.get("llm_error"):
        validated["llm_error"] = str(data.get("llm_error"))[:600]
    if data.get("judgement"):
        validated["judgement"] = str(data.get("judgement"))
    return validated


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
        "canonical_record_id": (
            item.get("canonical_record_id")
            or item.get("canonical_paper_record_id")
            or item.get("paper_registry_id")
            or item.get("source")
        ),
        "exact_delphi_claim": item.get("claim_text") or item.get("claim") or item.get("claim_id"),
        "claim_type": claim_type,
        "required_domain": required_evidence_domain(claim_type),
        "required_identity_scope": "exact_candidate",
        "reported_score_implication": (
            "This DELFI/score.json claim is part of the reported genomic-safety interpretation; "
            "judge external evidence against this claim, not the genome independently."
        ),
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
        "allowed_evidence_verdict": sorted(LLM_EVIDENCE_VERDICTS),
    }
    expected_domain = score_json_claim["required_domain"]
    exact_claim = str(score_json_claim["exact_delphi_claim"] or "the reported claim")
    return (
        "You are a conservative Paper-vs-JSON evidence routing judge for a phage evidence audit.\n"
        "Return strict JSON only. Do not decide phage safety, score arithmetic, safety tier, ranking, or therapeutic readiness.\n"
        "Classify only whether this evidence supports, weakens, contradicts, or does not address the specific score.json-derived claim.\n\n"
        "Rules:\n"
        "1. If evidence does not directly address the claim, use evidence_verdict=does_not_validate_reported_claim "
        "and paper_json_route=does_not_address_score_claim.\n"
        "2. Do not infer AMR/virulence absence unless exact-phage genome screening is explicit.\n"
        "3. Lysogeny broth, LB medium, LB agar, and reagent/methods text are not phage lysogeny evidence.\n"
        "4. Engineering/vector/packaging papers are not natural lifestyle evidence.\n"
        "5. P22 lysogeny/prophage/transduction supports risk penalty only, not therapeutic priority.\n"
        "6. If host_evidence_score is null, paper host context does not fill structured host metadata.\n"
        "7. Therapeutic readiness requires direct exact-phage therapeutic evaluation.\n"
        "8. Do not say PAPER_EVIDENCE provides CheckV, completeness, contamination, n_contigs, hypothetical percentage, or core-protein detections unless those exact facts occur in PAPER_EVIDENCE.\n"
        "9. Distinguish score.json facts from paper facts. Broad phage/genome context is partial/context only, not direct_support.\n"
        "10. If uncertain, set manual_review_required=true and choose a weaker route.\n\n"
        "11. Only exact-candidate evidence in the required domain can support the reported claim. "
        "Return identity_scope and required_domain explicitly.\n"
        "12. Return evidence_verdict using the allowed vocabulary. Include exact_evidence_spans as an array; "
        "a request is not consumed unless a claim-linked verdict and evidence span are stored. "
        "Set more_fetching_needed and suggested_next_query when the claim remains unresolved.\n"
        "13. Return every key below with a real value. Never write ellipses, angle-bracket placeholders, "
        "or pipe-delimited option lists as a value.\n\n"
        "14. Compare PAPER_EVIDENCE to exact_delphi_claim as a proposition. If the claim says an attribute "
        "is absent or poses no risk and the evidence says that attribute exists, the evidence weakens or "
        "contradicts the claim; it does not support it.\n"
        "15. required_domain must repeat SCORE_JSON_CLAIM.required_domain exactly. Do not invent a synonym. "
        "evidence_verdict and paper_json_route are different fields and must use their respective vocabularies.\n\n"
        "Return JSON with these keys. This is only a concrete shape example; choose values from the "
        "allowed vocabularies in the input:\n"
        "{"
        "\"evidence_verdict\":\"does_not_validate_reported_claim\","
        "\"identity_scope\":\"exact_candidate\","
        f"\"required_domain\":{json.dumps(expected_domain)},"
        "\"claim_support_quality\":\"does_not_support_claim\","
        "\"paper_json_route\":\"does_not_address_score_claim\","
        "\"manual_review_required\":false,"
        "\"confidence\":\"low\","
        "\"route_reason\":\"The cited passage names the candidate but does not assess the score claim.\","
        "\"paper_fact_used\":\"The cited passage names the candidate.\","
        f"\"score_json_fact_used\":{json.dumps(exact_claim)},"
        "\"quoted_trigger\":\"candidate name\","
        "\"exact_evidence_spans\":[],"
        "\"more_fetching_needed\":true,"
        "\"suggested_next_query\":\"exact candidate host range study\""
        "}\n\n"
        "SCORE_JSON_CLAIM, PIPELINE_VALUES, and PAPER_EVIDENCE are intentionally separate:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def new_llm_judge_counters() -> dict:
    return {
        "llm_judge_calls": 0,
        "llm_judge_seconds": 0.0,
        "llm_judge_cache_lookup_seconds": 0.0,
        "llm_judge_timeouts": 0,
        "llm_judge_errors": 0,
        "llm_judge_cached_timeouts": 0,
        "llm_judge_cached_errors": 0,
        "llm_judge_skipped_pipeline_claims": 0,
        "llm_judge_skipped_clear_claims": 0,
        "llm_judge_skipped_ineligible": 0,
        "llm_judge_scientifically_eligible": 0,
        "llm_judge_skipped_duplicate_evidence": 0,
        "llm_judge_skipped_finalist_gate": 0,
        "llm_judge_skipped_stop_early": 0,
        "llm_judge_skipped_runtime_budget": 0,
        "llm_judge_consecutive_timeouts": 0,
        "llm_judge_consecutive_technical_failures": 0,
        "llm_judge_focused_retries": 0,
        "llm_judge_parse_repairs": 0,
        "llm_judge_timeout_retryable": 0,
        "llm_judge_timeout_exhausted": 0,
        "llm_judge_live_disabled_reason": None,
        "llm_judge_cache_hits": 0,
        "llm_judge_run_reuses": 0,
        "llm_judge_cache_misses": 0,
        "llm_judge_candidates_by_claim_type": {},
        "llm_judge_responses_parsed": 0,
        "llm_judge_verdicts_consumed": 0,
        "llm_judge_verdicts_unconsumed": 0,
        "llm_judge_claims_supported": 0,
        "llm_judge_claims_weakened": 0,
        "llm_judge_claims_contradicted": 0,
        "llm_judge_claims_unresolved": 0,
        "llm_judge_follow_up_fetches_triggered": 0,
    }


LLM_JUDGE_COUNTERS = new_llm_judge_counters()
_LLM_JUDGE_SEEN_KEYS = set()
# Each completed or failed judge request needs its own durable record.  The
# aggregate counters are useful for timing, but cannot show which exact
# candidate/claim/evidence item consumed a bounded live-call budget.
LLM_JUDGE_EVENTS = []


def llm_judge_bucket_for_claim_type(claim_type: str) -> str:
    if claim_type in {"genome_quality", "annotation_completeness", "core_phage_biology", "amr_virulence"}:
        return "pipeline"
    if claim_type == "lifestyle_safety":
        return "safety"
    if claim_type == "host_evidence":
        return "host"
    if claim_type == "therapeutic_interpretation":
        return "therapy"
    if claim_type == "ranking_claim":
        return "ranking"
    return "contradiction"


def llm_judge_candidate_limit(claim_type: str) -> int:
    bucket = llm_judge_bucket_for_claim_type(claim_type)
    if bucket in LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE:
        return max(0, int(LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE[bucket]))
    return max(0, int(LLM_JUDGE_MAX_CANDIDATES))


def configure_llm_judge_candidate_limits(
    global_limit=None,
    safety=None,
    pipeline=None,
    host=None,
    therapy=None,
    ranking=None,
    contradiction=None,
):
    global LLM_JUDGE_MAX_CANDIDATES, LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE
    if global_limit is not None:
        LLM_JUDGE_MAX_CANDIDATES = max(0, int(global_limit))
    updates = {
        "safety": safety,
        "pipeline": pipeline,
        "host": host,
        "therapy": therapy,
        "ranking": ranking,
        "contradiction": contradiction,
    }
    # An unprovided category inherits the global research allocation.  This is
    # resolved afresh for every audit worker so historical zero-valued module
    # defaults cannot silently disable material score domains.
    configured = {
        key: max(0, int(LLM_JUDGE_MAX_CANDIDATES))
        for key in ("safety", "pipeline", "host", "therapy", "ranking", "contradiction")
    }
    for key, value in updates.items():
        if value is not None:
            configured[key] = max(0, int(value))
    LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE = configured


def configure_llm_judge_runtime_limits(
    max_live_calls_total=None,
    max_timeouts=None,
    disable_after_timeout_rate=None,
):
    global LLM_JUDGE_MAX_LIVE_CALLS_TOTAL, LLM_JUDGE_MAX_TIMEOUTS_PER_RUN, LLM_JUDGE_DISABLE_AFTER_TIMEOUT_RATE
    LLM_JUDGE_MAX_LIVE_CALLS_TOTAL = None if max_live_calls_total is None else max(0, int(max_live_calls_total))
    if max_timeouts is not None:
        LLM_JUDGE_MAX_TIMEOUTS_PER_RUN = max(0, int(max_timeouts))
    if disable_after_timeout_rate is not None:
        LLM_JUDGE_DISABLE_AFTER_TIMEOUT_RATE = max(0.0, float(disable_after_timeout_rate))


def reset_llm_run_resource_state(run_id=None):
    global _LLM_RUN_LIVE_CALLS, _LLM_JUDGE_RUN_ID, _LLM_JUDGE_RUN_RESULTS
    global LLM_JUDGE_COUNTERS, LLM_JUDGE_EVENTS, LLM_JUDGE_ATTEMPT_EVENTS, LLM_JUDGE_PLAN_EVENTS
    global _LLM_JUDGE_SEEN_KEYS, _LLM_JUDGE_READY_MODELS
    _LLM_RUN_LIVE_CALLS = 0
    _LLM_JUDGE_RUN_ID = run_id
    _LLM_JUDGE_RUN_RESULTS = {}
    LLM_JUDGE_COUNTERS = new_llm_judge_counters()
    LLM_JUDGE_EVENTS = []
    LLM_JUDGE_ATTEMPT_EVENTS = []
    LLM_JUDGE_PLAN_EVENTS = []
    _LLM_JUDGE_SEEN_KEYS = set()
    _LLM_JUDGE_READY_MODELS = set()


def llm_judge_counter_snapshot() -> dict:
    return json.loads(json.dumps(LLM_JUDGE_COUNTERS))


def llm_judge_counter_delta(before: dict) -> dict:
    delta = {}
    for key, value in LLM_JUDGE_COUNTERS.items():
        prior = before.get(key)
        if isinstance(value, bool):
            delta[key] = value
        elif isinstance(value, (int, float)) and isinstance(prior, (int, float)):
            delta[key] = round(value - prior, 3) if isinstance(value, float) else value - prior
        elif isinstance(value, dict):
            prior = prior if isinstance(prior, dict) else {}
            delta[key] = {
                child: int(count or 0) - int(prior.get(child) or 0)
                for child, count in value.items()
                if int(count or 0) - int(prior.get(child) or 0)
            }
        else:
            delta[key] = value
    return delta


def reserve_llm_live_call() -> bool:
    global _LLM_RUN_LIVE_CALLS
    if LLM_JUDGE_MAX_LIVE_CALLS_TOTAL is not None and _LLM_RUN_LIVE_CALLS >= LLM_JUDGE_MAX_LIVE_CALLS_TOTAL:
        return False
    _LLM_RUN_LIVE_CALLS += 1
    return True


def live_llm_budget_stop_reason() -> str | None:
    disabled = LLM_JUDGE_COUNTERS.get("llm_judge_live_disabled_reason")
    if disabled:
        return disabled
    calls = int(LLM_JUDGE_COUNTERS.get("llm_judge_calls") or 0)
    timeouts = int(LLM_JUDGE_COUNTERS.get("llm_judge_timeouts") or 0)
    consecutive_timeouts = int(LLM_JUDGE_COUNTERS.get("llm_judge_consecutive_timeouts") or 0)
    consecutive_failures = int(LLM_JUDGE_COUNTERS.get("llm_judge_consecutive_technical_failures") or 0)
    if LLM_JUDGE_MAX_LIVE_CALLS_TOTAL is not None and _LLM_RUN_LIVE_CALLS >= LLM_JUDGE_MAX_LIVE_CALLS_TOTAL:
        return "max_live_llm_calls_total_exceeded"
    if LLM_JUDGE_MAX_TIMEOUTS_PER_RUN is not None and timeouts >= LLM_JUDGE_MAX_TIMEOUTS_PER_RUN:
        return "llm_timeout_hard_stop_reached"
    if LLM_JUDGE_MAX_TIMEOUTS_PER_RUN is not None and consecutive_failures >= LLM_JUDGE_MAX_TIMEOUTS_PER_RUN:
        return "consecutive_llm_technical_failures_exceeded"
    if calls >= LLM_JUDGE_TIMEOUT_RATE_MIN_ATTEMPTS and LLM_JUDGE_DISABLE_AFTER_TIMEOUT_RATE > 0:
        timeout_rate = float(timeouts) / calls
        if timeout_rate > LLM_JUDGE_DISABLE_AFTER_TIMEOUT_RATE:
            return "llm_timeout_rate_exceeded"
    return None


def record_llm_candidate(claim_type: str):
    bucket = llm_judge_bucket_for_claim_type(claim_type)
    counts = LLM_JUDGE_COUNTERS.setdefault("llm_judge_candidates_by_claim_type", {})
    counts[bucket] = counts.get(bucket, 0) + 1


def llm_judge_cache_key(item: dict, sample: str, claim_type: str, report_values: dict, model: str) -> str:
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    evidence_hash = hashlib.sha256(str(evidence_text).encode("utf-8")).hexdigest()
    metadata = {
        "source": item.get("source"),
        "source_path": item.get("source_path"),
        "source_type": item.get("source_type"),
        "citation": item.get("citation"),
        "evidence_scope": item.get("evidence_scope"),
        "evidence_quality": item.get("evidence_quality"),
        "chunk_id": item.get("chunk_id"),
    }
    metadata_hash = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    payload = {
        "prompt_version": LLM_JUDGE_PROMPT_VERSION,
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "model": model,
        "sample": sample,
        "claim_id": item.get("claim_id"),
        "claim_type": claim_type,
        "normalized_claim_text": normalize_for_search(item.get("claim_text") or item.get("claim") or ""),
        "deterministic_claim_support_quality": item.get("claim_support_quality"),
        "deterministic_paper_json_route": item.get("paper_json_route"),
        "deterministic_route_reason": normalize_for_search(item.get("route_reason") or ""),
        "report_values": report_values or {},
        "llm_timeout_seconds": LLM_JUDGE_TIMEOUT_SECONDS,
        "evidence_hash": evidence_hash,
        "metadata_hash": metadata_hash,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def llm_judge_cache_path(cache_key: str) -> Path:
    LLM_JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return LLM_JUDGE_CACHE_DIR / f"{cache_key}.json"


def llm_judge_input_hashes(item: dict, report_values: dict) -> dict:
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    metadata = {
        "source": item.get("source"),
        "source_path": item.get("source_path"),
        "source_type": item.get("source_type"),
        "citation": item.get("citation"),
        "evidence_scope": item.get("evidence_scope"),
        "evidence_quality": item.get("evidence_quality"),
        "chunk_id": item.get("chunk_id"),
    }
    claim_side = {
        "claim_id": item.get("claim_id"),
        "claim_text": normalize_for_search(item.get("claim_text") or item.get("claim") or ""),
        "deterministic_claim_support_quality": item.get("claim_support_quality"),
        "deterministic_paper_json_route": item.get("paper_json_route"),
        "deterministic_route_reason": normalize_for_search(item.get("route_reason") or ""),
    }
    return {
        "evidence_text_sha256": hashlib.sha256(str(evidence_text).encode("utf-8")).hexdigest(),
        "evidence_metadata_sha256": hashlib.sha256(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "claim_side_sha256": hashlib.sha256(
            json.dumps(claim_side, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "report_values_sha256": hashlib.sha256(
            json.dumps(report_values or {}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }


def timeout_llm_judge_result(reason: str, exhausted: bool = True) -> dict:
    return {
        "manual_review_required": True,
        "confidence": "low",
        "route_reason": (
            "LLM judge timed out; deterministic audit result retained. "
            + str(reason or "").strip()[:360]
        ).strip(),
        "paper_fact_used": "",
        "score_json_fact_used": "",
        "quoted_trigger": "",
        "llm_status": "timeout_exhausted" if exhausted else "timeout_retryable",
        "judgment_status": "timeout_exhausted" if exhausted else "timeout_retryable",
        "judgement": "not_validated",
        "scientific_verdict": None,
        "llm_error": str(reason or "").strip()[:600],
    }


def error_llm_judge_result(reason: str) -> dict:
    return {
        "manual_review_required": True,
        "confidence": "low",
        "route_reason": (
            "LLM judge failed; deterministic audit result retained. "
            + str(reason or "").strip()[:360]
        ).strip(),
        "paper_fact_used": "",
        "score_json_fact_used": "",
        "quoted_trigger": "",
        "llm_status": "technical_error",
        "judgment_status": "technical_error",
        "judgement": "not_validated",
        "scientific_verdict": None,
        "llm_error": str(reason or "").strip()[:600],
    }


def skipped_llm_judge_result(reason: str) -> dict:
    return {
        "claim_support_quality": "does_not_support_claim",
        "paper_json_route": "does_not_address_score_claim",
        "manual_review_required": True,
        "confidence": "low",
        "route_reason": (
            "Live LLM judge was skipped by the configured runtime budget; deterministic audit result retained. "
            + str(reason or "").strip()[:360]
        ).strip(),
        "paper_fact_used": "",
        "score_json_fact_used": "",
        "quoted_trigger": "",
        "llm_status": "skipped_runtime_budget",
        "judgement": "not_validated",
        "llm_error": str(reason or "").strip()[:600],
    }


def write_llm_judge_cache_record(cache_path: Path, cache_key: str, model: str, result: dict, status: str, input_hashes=None):
    if not LLM_JUDGE_CACHE_ENABLED:
        return
    cache_path.write_text(
        json.dumps({
            "cache_key": cache_key,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "prompt_version": LLM_JUDGE_PROMPT_VERSION,
            "audit_schema_version": AUDIT_SCHEMA_VERSION,
            "llm_timeout_seconds": LLM_JUDGE_TIMEOUT_SECONDS,
            "input_hashes": input_hashes or {},
            "status": status,
            "parse_status": "parsed" if status == "ok" else "not_applicable",
            "result": result,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def llm_judge_request_payload(model: str, prompt: str) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": LLM_JUDGE_RESPONSE_SCHEMA,
        "think": False,
        "options": {
            "temperature": 0,
            "num_predict": 700,
        },
    }


def llm_judge_http_post(url: str, *, json: dict, timeout: float):
    return ollama_session().post(url, json=json, timeout=timeout)


def record_llm_judge_attempt(
    *,
    stage: str = "final_judge",
    sample: str,
    claim_type: str,
    item: dict,
    cache_key: str,
    model: str,
    attempt: int,
    timeout_seconds: float,
    status: str,
    elapsed_seconds: float,
    error=None,
    structured_result=None,
) -> str:
    call_id = f"{_LLM_JUDGE_RUN_ID or 'run-unscoped'}:llm-call-{len(LLM_JUDGE_ATTEMPT_EVENTS) + 1:06d}"
    LLM_JUDGE_ATTEMPT_EVENTS.append({
        "call_id": call_id,
        "run_id": _LLM_JUDGE_RUN_ID,
        "stage": stage,
        "candidate_id": sample,
        "claim_id": item.get("claim_id"),
        "claim_type": claim_type,
        "plan_event_id": item.get("llm_plan_event_id"),
        "cache_key": cache_key,
        "model": model,
        "attempt_number": attempt + 1,
        "timeout_seconds": timeout_seconds,
        "status": status,
        "timeout": status in {"timeout_retryable", "timeout_exhausted"},
        "parse_failure": status in {"parse_error_retryable", "parse_error_exhausted"},
        "technical_failure": status in {
            "timeout_retryable",
            "timeout_exhausted",
            "parse_error_retryable",
            "parse_error_exhausted",
            "request_error",
        },
        "transport_succeeded": status in {"completed", "completed_after_retry"},
        "structured_output_parsed": status in {"completed", "completed_after_retry"},
        "response_parsed": status in {"completed", "completed_after_retry"},
        # Terminalized by ``record_llm_judge_event`` only after applicability,
        # direction, merge-policy, and durable-consumer checks.
        "scientific_judgment_accepted": False,
        "scientific_work_completed": False,
        "durable_consumer": None,
        "elapsed_seconds": round(float(elapsed_seconds or 0.0), 3),
        "error": str(error or "")[:600] or None,
        # Routing stages must retain the exact parsed proposal on the
        # canonical attempt event.  Otherwise a later projection can prove
        # that a call happened, but cannot prove which queries it produced.
        "structured_result": (
            dict(structured_result)
            if isinstance(structured_result, dict)
            else None
        ),
    })
    return call_id


def record_llm_judge_plan_event(
    item: dict,
    sample: str,
    claim_type: str,
    report_values: dict,
    model: str,
    *,
    should_judge: bool = True,
    skip_reason: str = None,
    eligibility: dict = None,
) -> str:
    """Persist the selected evidence/claim operation before any live call."""
    cache_key = llm_judge_cache_key(item, sample, claim_type, report_values, model)
    plan_event_id = (
        f"{_LLM_JUDGE_RUN_ID or 'run-unscoped'}:"
        f"llm-plan-{len(LLM_JUDGE_PLAN_EVENTS) + 1:06d}"
    )
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    evidence_id = "llm-screen-" + hashlib.sha256(json.dumps({
        "source": item.get("source") or item.get("source_path") or item.get("citation"),
        "chunk_id": item.get("chunk_id"),
        "text": str(evidence_text)[:1000],
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    LLM_JUDGE_PLAN_EVENTS.append({
        "plan_event_id": plan_event_id,
        "run_id": _LLM_JUDGE_RUN_ID,
        "candidate_id": sample,
        "claim_id": item.get("claim_id"),
        "claim_type": claim_type,
        "evidence_id": evidence_id,
        "target_type": "automated_ambiguity",
        "identity_tier": item.get("identity_scope") or item.get("evidence_quality") or "unknown",
        "evidence_domain": item.get("required_domain") or required_evidence_domain(claim_type),
        "claim_domain": claim_type,
        "directness": (
            "ambiguous_exact_candidate_screen"
            if should_judge else
            (eligibility or {}).get("directness") or "deterministically_terminal"
        ),
        "rejection_status": (
            "accepted_ambiguity_candidate"
            if should_judge else "deterministically_terminalized"
        ),
        "should_judge": bool(should_judge),
        "skip_reason": skip_reason,
        "source_selection_path": (
            "evidence_audit.automated_ambiguity_adjudication"
        ),
        "cache_key": cache_key,
        "model": model,
        "canonical_record_id": (
            item.get("canonical_record_id")
            or item.get("canonical_paper_record_id")
            or item.get("paper_registry_id")
            or item.get("source")
        ),
        "passage_sha256": hashlib.sha256(
            str(evidence_text).encode("utf-8")
        ).hexdigest(),
        "judgment_schema_version": AUDIT_SCHEMA_VERSION,
        "eligibility_schema_version": LLM_JUDGE_ELIGIBILITY_SCHEMA_VERSION,
        "eligibility": dict(eligibility or {}),
        "planned_before_execution": True,
    })
    return plan_event_id


def run_scoped_llm_json_call(
    *,
    stage: str,
    sample: str,
    claim_id: str,
    claim_type: str,
    model: str,
    prompt: str,
    response_schema: dict,
    validator,
    cache_path: Path = None,
    refresh_cache: bool = False,
    timeout_seconds: float = None,
    num_predict: int = 500,
    request_key: str = None,
    cache_metadata: dict = None,
    plan_event_id: str = None,
) -> dict:
    """Execute an auxiliary JSON call through the run's one LLM lifecycle."""
    request_key = request_key or hashlib.sha256(json.dumps({
        "stage": stage,
        "model": model,
        "prompt": prompt,
        "schema": response_schema,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    memo_key = f"aux:{request_key}"
    if memo_key in _LLM_JUDGE_RUN_RESULTS:
        LLM_JUDGE_COUNTERS["llm_judge_run_reuses"] += 1
        return {
            "status": "ok",
            "result": dict(_LLM_JUDGE_RUN_RESULTS[memo_key]),
            "cache_hit": False,
            "run_reuse": True,
            "live_call_attempted": False,
            "attempt_ids": [],
            "attempt_statuses": ["completed_run_reuse"],
        }

    cache_lookup_start = time.time()
    if cache_path and LLM_JUDGE_CACHE_ENABLED and not refresh_cache and cache_path.exists():
        try:
            cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached_payload.get("status") == "timeout":
                LLM_JUDGE_COUNTERS["llm_judge_cached_timeouts"] += 1
                raise ValueError("cached timeout is not reusable")
            if cached_payload.get("status") == "error":
                LLM_JUDGE_COUNTERS["llm_judge_cached_errors"] += 1
                raise ValueError("cached error is not reusable")
            cached_result = cached_payload.get("result", cached_payload)
            result = validator(cached_result)
            LLM_JUDGE_COUNTERS["llm_judge_cache_hits"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_cache_lookup_seconds"] = round(
                LLM_JUDGE_COUNTERS.get("llm_judge_cache_lookup_seconds", 0.0)
                + (time.time() - cache_lookup_start),
                3,
            )
            _LLM_JUDGE_RUN_RESULTS[memo_key] = dict(result)
            return {
                "status": "ok",
                "result": result,
                "cache_hit": True,
                "run_reuse": False,
                "live_call_attempted": False,
                "attempt_ids": [],
                "attempt_statuses": ["completed_cached"],
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    LLM_JUDGE_COUNTERS["llm_judge_cache_lookup_seconds"] = round(
        LLM_JUDGE_COUNTERS.get("llm_judge_cache_lookup_seconds", 0.0)
        + (time.time() - cache_lookup_start),
        3,
    )
    if cache_path and LLM_JUDGE_CACHE_ENABLED:
        LLM_JUDGE_COUNTERS["llm_judge_cache_misses"] += 1

    stop_reason = live_llm_budget_stop_reason()
    if stop_reason:
        LLM_JUDGE_COUNTERS["llm_judge_skipped_runtime_budget"] += 1
        LLM_JUDGE_COUNTERS["llm_judge_live_disabled_reason"] = stop_reason
        return {
            "status": "skipped_runtime_budget",
            "result": None,
            "error": stop_reason,
            "cache_hit": False,
            "run_reuse": False,
            "live_call_attempted": False,
            "attempt_ids": [],
            "attempt_statuses": [],
        }

    item = {
        "claim_id": claim_id,
        "llm_plan_event_id": plan_event_id,
    }
    attempt_ids = []
    attempt_statuses = []
    working_prompt = prompt
    for attempt in range(LLM_JUDGE_RETRY_COUNT + 1):
        stop_reason = live_llm_budget_stop_reason()
        if stop_reason or not reserve_llm_live_call():
            reason = stop_reason or "max_live_llm_calls_total_exceeded"
            LLM_JUDGE_COUNTERS["llm_judge_skipped_runtime_budget"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_live_disabled_reason"] = reason
            return {
                "status": "skipped_runtime_budget",
                "result": None,
                "error": reason,
                "cache_hit": False,
                "run_reuse": False,
                "live_call_attempted": bool(attempt_ids),
                "attempt_ids": attempt_ids,
                "attempt_statuses": attempt_statuses,
            }
        timeout = (
            LLM_JUDGE_RETRY_TIMEOUT_SECONDS
            if attempt else
            LLM_JUDGE_WARMUP_TIMEOUT_SECONDS
            if model not in _LLM_JUDGE_READY_MODELS else
            float(timeout_seconds or LLM_JUDGE_TIMEOUT_SECONDS)
        )
        LLM_JUDGE_COUNTERS["llm_judge_calls"] += 1
        if attempt:
            LLM_JUDGE_COUNTERS["llm_judge_focused_retries"] += 1
        started = time.time()
        try:
            response = llm_judge_http_post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": working_prompt,
                    "stream": False,
                    "format": response_schema,
                    "think": False,
                    "options": {"temperature": 0, "num_predict": int(num_predict)},
                },
                timeout=timeout,
            )
            response.raise_for_status()
            _LLM_JUDGE_READY_MODELS.add(model)
            result = validator(extract_json_object(response.json().get("response", "")))
            elapsed = time.time() - started
            status = "completed_after_retry" if attempt else "completed"
            attempt_statuses.append(status)
            attempt_ids.append(record_llm_judge_attempt(
                stage=stage,
                sample=sample,
                claim_type=claim_type,
                item=item,
                cache_key=request_key,
                model=model,
                attempt=attempt,
                timeout_seconds=timeout,
                status=status,
                elapsed_seconds=elapsed,
                structured_result=result,
            ))
            LLM_JUDGE_COUNTERS["llm_judge_seconds"] = round(
                LLM_JUDGE_COUNTERS.get("llm_judge_seconds", 0.0) + elapsed,
                3,
            )
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_timeouts"] = 0
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] = 0
            _LLM_JUDGE_RUN_RESULTS[memo_key] = dict(result)
            if cache_path and LLM_JUDGE_CACHE_ENABLED:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps({
                        "status": "ok",
                        "result": result,
                        **(cache_metadata or {}),
                    }, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            return {
                "status": "ok",
                "result": result,
                "cache_hit": False,
                "run_reuse": False,
                "live_call_attempted": True,
                "attempt_ids": attempt_ids,
                "attempt_statuses": attempt_statuses,
            }
        except requests.Timeout as exc:
            elapsed = time.time() - started
            LLM_JUDGE_COUNTERS["llm_judge_timeouts"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_timeouts"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_seconds"] = round(
                LLM_JUDGE_COUNTERS.get("llm_judge_seconds", 0.0) + elapsed,
                3,
            )
            retry_allowed = attempt < LLM_JUDGE_RETRY_COUNT and live_llm_budget_stop_reason() is None
            status = "timeout_retryable" if retry_allowed else "timeout_exhausted"
            attempt_statuses.append(status)
            attempt_ids.append(record_llm_judge_attempt(
                stage=stage,
                sample=sample,
                claim_type=claim_type,
                item=item,
                cache_key=request_key,
                model=model,
                attempt=attempt,
                timeout_seconds=timeout,
                status=status,
                elapsed_seconds=elapsed,
                error=exc,
            ))
            if retry_allowed:
                LLM_JUDGE_COUNTERS["llm_judge_timeout_retryable"] += 1
                continue
            LLM_JUDGE_COUNTERS["llm_judge_timeout_exhausted"] += 1
            reason = live_llm_budget_stop_reason()
            if reason:
                LLM_JUDGE_COUNTERS["llm_judge_live_disabled_reason"] = reason
            return {
                "status": "timeout_exhausted",
                "result": None,
                "error": str(exc),
                "cache_hit": False,
                "run_reuse": False,
                "live_call_attempted": True,
                "attempt_ids": attempt_ids,
                "attempt_statuses": attempt_statuses,
            }
        except requests.RequestException as exc:
            elapsed = time.time() - started
            LLM_JUDGE_COUNTERS["llm_judge_errors"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_timeouts"] = 0
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_seconds"] = round(
                LLM_JUDGE_COUNTERS.get("llm_judge_seconds", 0.0) + elapsed,
                3,
            )
            attempt_statuses.append("request_error")
            attempt_ids.append(record_llm_judge_attempt(
                stage=stage,
                sample=sample,
                claim_type=claim_type,
                item=item,
                cache_key=request_key,
                model=model,
                attempt=attempt,
                timeout_seconds=timeout,
                status="request_error",
                elapsed_seconds=elapsed,
                error=exc,
            ))
            return {
                "status": "technical_error",
                "result": None,
                "error": str(exc),
                "cache_hit": False,
                "run_reuse": False,
                "live_call_attempted": True,
                "attempt_ids": attempt_ids,
                "attempt_statuses": attempt_statuses,
            }
        except Exception as exc:
            elapsed = time.time() - started
            LLM_JUDGE_COUNTERS["llm_judge_errors"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_timeouts"] = 0
            LLM_JUDGE_COUNTERS["llm_judge_consecutive_technical_failures"] += 1
            LLM_JUDGE_COUNTERS["llm_judge_seconds"] = round(
                LLM_JUDGE_COUNTERS.get("llm_judge_seconds", 0.0) + elapsed,
                3,
            )
            retry_allowed = attempt < LLM_JUDGE_RETRY_COUNT and live_llm_budget_stop_reason() is None
            status = "parse_error_retryable" if retry_allowed else "parse_error_exhausted"
            attempt_statuses.append(status)
            attempt_ids.append(record_llm_judge_attempt(
                stage=stage,
                sample=sample,
                claim_type=claim_type,
                item=item,
                cache_key=request_key,
                model=model,
                attempt=attempt,
                timeout_seconds=timeout,
                status=status,
                elapsed_seconds=elapsed,
                error=exc,
            ))
            if retry_allowed:
                LLM_JUDGE_COUNTERS["llm_judge_parse_repairs"] += 1
                working_prompt += (
                    "\n\nREPAIR: The previous response violated the JSON contract: "
                    f"{str(exc)[:240]}. Return only one object matching the supplied JSON Schema."
                )
                continue
            return {
                "status": "technical_error",
                "result": None,
                "error": str(exc),
                "cache_hit": False,
                "run_reuse": False,
                "live_call_attempted": True,
                "attempt_ids": attempt_ids,
                "attempt_statuses": attempt_statuses,
            }

    raise RuntimeError("Run-scoped auxiliary LLM retry loop ended without a result")


def llm_judge_paper_json_route(item: dict, sample: str, claim_type: str, report_values: dict, model: str = None) -> dict:
    model = model or LLM_JUDGE_MODEL
    if not item.get("llm_plan_event_id"):
        item["llm_plan_event_id"] = record_llm_judge_plan_event(
            item,
            sample,
            claim_type,
            report_values,
            model,
            should_judge=True,
            eligibility=item.get("llm_judge_eligibility"),
        )
    cache_key = llm_judge_cache_key(item, sample, claim_type, report_values, model)
    cache_path = llm_judge_cache_path(cache_key)
    outcome = run_scoped_llm_json_call(
        stage="final_judge",
        sample=sample,
        claim_id=item.get("claim_id"),
        claim_type=claim_type,
        model=model,
        prompt=build_llm_judge_prompt(item, sample, claim_type, report_values),
        response_schema=LLM_JUDGE_RESPONSE_SCHEMA,
        validator=validate_llm_judge_response,
        cache_path=cache_path,
        refresh_cache=LLM_JUDGE_REFRESH_CACHE,
        timeout_seconds=LLM_JUDGE_TIMEOUT_SECONDS,
        num_predict=700,
        request_key=cache_key,
        plan_event_id=item.get("llm_plan_event_id"),
        cache_metadata={
            "cache_key": cache_key,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "prompt_version": LLM_JUDGE_PROMPT_VERSION,
            "audit_schema_version": AUDIT_SCHEMA_VERSION,
            "llm_timeout_seconds": LLM_JUDGE_TIMEOUT_SECONDS,
            "input_hashes": llm_judge_input_hashes(item, report_values),
            "parse_status": "parsed",
        },
    )
    if outcome["status"] == "ok":
        result = dict(outcome["result"])
        result["llm_cache_hit"] = bool(outcome.get("cache_hit"))
        result["llm_run_reuse"] = bool(outcome.get("run_reuse"))
        result["attempt_statuses"] = list(outcome.get("attempt_statuses") or [])
        result["attempt_ids"] = list(outcome.get("attempt_ids") or [])
        result["judgment_status"] = (
            "completed_cached" if outcome.get("cache_hit")
            else "completed_run_reuse" if outcome.get("run_reuse")
            else result["attempt_statuses"][-1] if result["attempt_statuses"]
            else "completed"
        )
        return result
    if outcome["status"] == "skipped_runtime_budget":
        result = skipped_llm_judge_result(outcome.get("error"))
    elif outcome["status"] == "timeout_exhausted":
        result = timeout_llm_judge_result(outcome.get("error"), exhausted=True)
    else:
        result = error_llm_judge_result(outcome.get("error"))
    result["llm_cache_hit"] = False
    result["llm_run_reuse"] = False
    result["attempt_statuses"] = list(outcome.get("attempt_statuses") or [])
    result["attempt_ids"] = list(outcome.get("attempt_ids") or [])
    return result


def deterministic_material_conflict_verdict(item: dict) -> tuple[str | None, str | None]:
    """Catch a narrow, high-certainty polarity inversion in material safety claims.

    This is intentionally not a general semantic judge.  It only fires when
    the reported proposition explicitly says a material hazard is absent and
    the evidence explicitly says that same hazard is present.  Conditional or
    transient lifestyle observations weaken the absence claim; unqualified
    observations contradict it.
    """
    claim = normalize_for_search(item.get("claim_text") or item.get("claim") or "")
    evidence = normalize_for_search(item.get("text") or item.get("excerpt") or item.get("summary") or "")
    claim_type = str(item.get("claim_type") or "")
    if not re.search(r"\b(?:no|not|without|lack|lacks|absent|absence|undetected)\b", claim):
        return None, None

    lifestyle_positive = any(phrase_in_text(term, evidence) for term in (
        "lysogenic infection", "enters lysogeny", "enter lysogeny", "forms lysogens",
        "form lysogens", "temperate phage", "prophage integration", "integrase gene present",
    ))
    transduction_positive = any(phrase_in_text(term, evidence) for term in (
        "generalized transduction", "specialized transduction", "transducing phage",
        "mediates transduction", "mediated transduction",
    ))
    amr_positive = bool(re.search(
        r"\b(?:antibiotic|antimicrobial) resistance (?:gene|genes|determinant|determinants)\b",
        evidence,
    )) and bool(re.search(r"\b(?:contains?|carries|carried|detected|present|encodes?|identified)\b", evidence))
    virulence_positive = bool(re.search(
        r"\bvirulence (?:gene|genes|factor|factors|determinant|determinants)\b",
        evidence,
    )) and bool(re.search(r"\b(?:contains?|carries|carried|detected|present|encodes?|identified)\b", evidence))

    relevant_conflict = (
        claim_type == "lifestyle_safety" and (lifestyle_positive or transduction_positive)
        or claim_type == "transduction_safety" and transduction_positive
        or claim_type == "amr_virulence" and (amr_positive or virulence_positive)
    )
    if not relevant_conflict:
        return None, None
    conditional = any(phrase_in_text(term, evidence) for term in (
        "transient", "conditional", "under starvation", "under glucose starvation",
        "under specific conditions", "under certain conditions",
    ))
    verdict = "weakens_reported_claim" if conditional else "contradicts_reported_claim"
    return verdict, (
        "Deterministic material-claim polarity guard: the DELFI claim asserts absence of a hazard, "
        "while the exact evidence passage explicitly reports that hazard."
    )


def merge_llm_judge_result(item: dict, llm_result: dict, model: str) -> dict:
    merged = dict(item)
    deterministic_quality = item.get("claim_support_quality", "unknown")
    deterministic_route = item.get("paper_json_route", "does_not_address_score_claim")
    deterministic_reason = item.get("route_reason", "")
    evidence_text = item.get("text") or item.get("excerpt") or item.get("summary") or ""
    evidence_verdict = llm_result.get("evidence_verdict") or llm_evidence_verdict_from_route(
        llm_result.get("paper_json_route"), llm_result.get("claim_support_quality")
    )
    raw_llm_evidence_verdict = evidence_verdict
    deterministic_override, deterministic_override_reason = deterministic_material_conflict_verdict(item)
    if deterministic_override and evidence_verdict not in {"wrong_candidate", "wrong_domain"}:
        evidence_verdict = deterministic_override
        quality, route = llm_route_for_evidence_verdict(evidence_verdict)
        llm_result = dict(llm_result)
        llm_result.update({
            "evidence_verdict": evidence_verdict,
            "claim_support_quality": quality,
            "paper_json_route": route,
            "route_reason": deterministic_override_reason,
        })
    identity_scope = llm_result.get("identity_scope") or "unknown"
    if identity_scope == "unknown" and item.get("evidence_quality") in {"direct_sample", "direct"}:
        identity_scope = "exact_candidate"
    expected_domain = item.get("required_domain") or required_evidence_domain(item.get("claim_type"))
    reported_domain = llm_result.get("required_domain")
    if not reported_domain or reported_domain == "unknown":
        reported_domain = expected_domain
    warnings = list(item.get("metadata_warnings", []) or [])
    if evidence_verdict == "supports_reported_claim" and identity_scope != "exact_candidate":
        llm_result = dict(llm_result)
        evidence_verdict = "wrong_candidate"
        quality, route = llm_route_for_evidence_verdict(evidence_verdict)
        llm_result.update({
            "evidence_verdict": evidence_verdict,
            "claim_support_quality": quality,
            "paper_json_route": route,
            "route_reason": f"Support rejected because identity_scope={identity_scope}, not exact_candidate.",
        })
        warnings.append("llm_support_not_exact_candidate")
    elif evidence_verdict == "supports_reported_claim" and expected_domain != "unknown" and reported_domain != expected_domain:
        llm_result = dict(llm_result)
        evidence_verdict = "wrong_domain"
        quality, route = llm_route_for_evidence_verdict(evidence_verdict)
        llm_result.update({
            "evidence_verdict": evidence_verdict,
            "claim_support_quality": quality,
            "paper_json_route": route,
            "route_reason": f"Support rejected because required_domain={reported_domain}, expected {expected_domain}.",
        })
        warnings.append("llm_support_wrong_required_domain")
    evidence_spans = list(llm_result.get("evidence_spans") or [])
    normalized_evidence_text = normalize_for_search(evidence_text)
    invalid_span_markers = {
        "verbatim passage from paper evidence",
        "exact passage from paper evidence",
        "candidate name",
        "quoted trigger",
    }
    valid_evidence_spans = []
    invalid_evidence_spans = []
    for span in evidence_spans:
        span_text = str(
            span.get("text") if isinstance(span, dict) else span
        ).strip()
        normalized_span = normalize_for_search(span_text)
        if (
            len(normalized_span) >= 8
            and normalized_span not in invalid_span_markers
            and normalized_span in normalized_evidence_text
        ):
            valid_evidence_spans.append(span)
        else:
            invalid_evidence_spans.append(span)
    verdict_has_scientific_direction = evidence_verdict in {
        "supports_reported_claim",
        "weakens_reported_claim",
        "contradicts_reported_claim",
    }
    verdict_consumable = bool(
        item.get("claim_id")
        and verdict_has_scientific_direction
        and valid_evidence_spans
    )
    default_effects = LLM_EVIDENCE_EFFECTS.get(evidence_verdict, ("unchanged", "unresolved_manual_review"))
    pipeline_fact_warnings = pipeline_fact_terms_absent_from_paper(llm_result, evidence_text)
    if pipeline_fact_warnings:
        warnings.append("llm_attributed_pipeline_fact_to_paper")
        llm_result = dict(llm_result)
        if evidence_verdict == "supports_reported_claim":
            evidence_verdict = "does_not_validate_reported_claim"
            llm_result["evidence_verdict"] = evidence_verdict
        if llm_result.get("paper_json_route") == "supports_score_claim":
            llm_result["paper_json_route"] = "partially_supports_score_claim"
        if llm_result.get("claim_support_quality") == "direct_support":
            llm_result["claim_support_quality"] = "partial_support"
        reason = llm_result.get("route_reason") or deterministic_reason
        llm_result["route_reason"] = (
            f"{reason} Downgraded because LLM attributed pipeline-only term(s) "
            f"to paper evidence: {', '.join(sorted(set(pipeline_fact_warnings)))}."
        ).strip()
    default_effects = LLM_EVIDENCE_EFFECTS.get(evidence_verdict, ("unchanged", "unresolved_manual_review"))

    merged.update({
        "metadata_warnings": sorted(set(warnings)),
        "deterministic_claim_support_quality": deterministic_quality,
        "deterministic_paper_json_route": deterministic_route,
        "deterministic_route_reason": deterministic_reason,
        "llm_judge_used": True,
        "llm_judge_model": model,
        "llm_status": llm_result.get("llm_status") or (
            "run_reuse" if llm_result.get("llm_run_reuse")
            else "cached" if llm_result.get("llm_cache_hit")
            else "ok"
        ),
        "llm_cache_hit": bool(llm_result.get("llm_cache_hit")),
        "llm_run_reuse": bool(llm_result.get("llm_run_reuse")),
        "llm_attempt_ids": list(
            llm_result.get("attempt_ids") or item.get("llm_attempt_ids") or []
        ),
        "llm_attempt_statuses": list(
            llm_result.get("attempt_statuses")
            or item.get("llm_attempt_statuses")
            or []
        ),
        "llm_claim_support_quality": llm_result["claim_support_quality"],
        "llm_paper_json_route": llm_result["paper_json_route"],
        "llm_manual_review_required": llm_result["manual_review_required"],
        "llm_confidence": llm_result["confidence"],
        "llm_route_reason": llm_result["route_reason"],
        "llm_paper_fact_used": llm_result.get("paper_fact_used"),
        "llm_score_json_fact_used": llm_result.get("score_json_fact_used"),
        "llm_quoted_trigger": llm_result["quoted_trigger"],
        "llm_response_parsed": True,
        "llm_raw_evidence_verdict": raw_llm_evidence_verdict,
        "llm_evidence_verdict": evidence_verdict,
        "llm_identity_scope": identity_scope,
        "llm_required_domain": reported_domain,
        "llm_evidence_spans": valid_evidence_spans,
        "llm_invalid_evidence_spans": invalid_evidence_spans,
        "llm_verdict_consumed": False,
        "llm_consumption_status": "pending_conservative_merge",
        "llm_expected_effect": {
            "score_reliability": default_effects[0],
            "ranking_reliability": default_effects[1],
        },
        "llm_more_fetching_needed": bool(llm_result.get("more_fetching_needed", False)),
        "llm_suggested_next_query": llm_result.get("suggested_next_query", ""),
        "deterministic_material_conflict_guard_triggered": bool(deterministic_override),
        "deterministic_material_conflict_verdict": deterministic_override,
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
        "supports_negative_interpretation",
        "supports_manual_review_decision",
        "supports_exclusion_reason",
        "supports_risk_penalty_not_priority",
        "supports_external_context_not_score_field",
        "external_host_context_only",
        "weakens_score_claim",
        "contradicts_score_claim",
        "rejected_for_this_claim",
    }:
        accept_llm = True

    scientific_acceptance = bool(accept_llm and verdict_consumable)
    if scientific_acceptance:
        merged["claim_support_quality"] = llm_result["claim_support_quality"]
        merged["paper_json_route"] = llm_result["paper_json_route"]
        merged["route_reason"] = llm_result["route_reason"] or deterministic_reason
        if llm_result["manual_review_required"]:
            merged["llm_requested_manual_review"] = True
    else:
        merged["llm_merge_rejected"] = True
        merged.setdefault(
            "llm_merge_rejection_reason",
            "LLM verdict was not consumed because it lacked a material direction, claim link, or verbatim evidence span."
            if not verdict_consumable
            else "LLM upgrade was not accepted by conservative merge policy.",
        )
        if not verdict_consumable:
            merged["llm_requested_manual_review"] = True

    merged["llm_verdict_consumed"] = scientific_acceptance
    merged["llm_consumption_status"] = (
        "consumed_by_material_claim"
        if scientific_acceptance else
        "unconsumed_non_material_verdict"
        if not verdict_has_scientific_direction else
        "unconsumed_invalid_or_missing_evidence_span"
        if not valid_evidence_spans else
        "unconsumed_conservative_merge_rejected"
    )
    merged["llm_scientific_judgment_accepted"] = scientific_acceptance
    merged["llm_durable_consumer"] = (
        {
            "consumer_type": "material_leaf",
            "consumer_id": item.get("claim_id"),
        }
        if scientific_acceptance else None
    )

    LLM_JUDGE_COUNTERS["llm_judge_responses_parsed"] += 1
    if scientific_acceptance:
        LLM_JUDGE_COUNTERS["llm_judge_verdicts_consumed"] += 1
        if evidence_verdict == "supports_reported_claim":
            LLM_JUDGE_COUNTERS["llm_judge_claims_supported"] += 1
        elif evidence_verdict == "weakens_reported_claim":
            LLM_JUDGE_COUNTERS["llm_judge_claims_weakened"] += 1
        elif evidence_verdict == "contradicts_reported_claim":
            LLM_JUDGE_COUNTERS["llm_judge_claims_contradicted"] += 1
    else:
        LLM_JUDGE_COUNTERS["llm_judge_verdicts_unconsumed"] += 1
    if merged["llm_more_fetching_needed"]:
        # A non-directional verdict can legitimately request more evidence.
        # That operational follow-up is not scientific consumption.
        LLM_JUDGE_COUNTERS["llm_judge_follow_up_fetches_triggered"] += 1

    return merged


def record_llm_judge_event(item: dict, sample: str, claim_type: str) -> None:
    """Persist an auditable per-call screen record without granting score effect.

    A paper/claim screen can legitimately conclude ``does_not_address``.  It
    is still an actual LLM operation and must be traceable separately from a
    resolving EvidenceClaimLink; otherwise aggregate counters make a valid
    manual-review screen look like unplanned finalist judging.
    """
    status = str(item.get("llm_status") or "ok")
    cache_hit = bool(item.get("llm_cache_hit"))
    run_reuse = bool(item.get("llm_run_reuse"))
    attempted = status != "skipped_runtime_budget"
    live = attempted and not cache_hit and not run_reuse
    evidence_key = {
        "source": item.get("source") or item.get("source_path") or item.get("citation"),
        "chunk_id": item.get("chunk_id"),
        "text": (item.get("text") or item.get("excerpt") or item.get("summary") or "")[:1000],
    }
    evidence_id = "llm-screen-" + hashlib.sha256(
        json.dumps(evidence_key, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]
    scientific_judgment_accepted = bool(item.get("llm_scientific_judgment_accepted"))
    durable_consumer = item.get("llm_durable_consumer") if scientific_judgment_accepted else None
    for attempt_id in item.get("llm_attempt_ids") or []:
        attempt = next(
            (
                row for row in LLM_JUDGE_ATTEMPT_EVENTS
                if row.get("call_id") == attempt_id
            ),
            None,
        )
        if attempt is None:
            continue
        attempt.update({
            "evidence_id": evidence_id,
            "scientific_judgment_accepted": scientific_judgment_accepted,
            "scientific_work_completed": bool(
                scientific_judgment_accepted and durable_consumer
            ),
            "durable_consumer": durable_consumer,
            "scientific_verdict": item.get("llm_evidence_verdict"),
            "consumption_status": item.get("llm_consumption_status"),
            "evidence_spans": list(item.get("llm_evidence_spans") or []),
        })
    index = len(LLM_JUDGE_EVENTS) + 1
    LLM_JUDGE_EVENTS.append({
        "event_id": f"llm-screen-{index:04d}",
        "candidate_id": sample,
        "claim_id": item.get("claim_id"),
        "claim_type": claim_type,
        "plan_event_id": item.get("llm_plan_event_id"),
        "evidence_id": evidence_id,
        "evidence_source": evidence_key["source"],
        "target_type": "automated_ambiguity",
        "screening_only": True,
        "attempted": attempted,
        "live": live,
        "cache_hit": cache_hit,
        "run_reuse": run_reuse,
        "status": status,
        "judgment_status": item.get("judgment_status") or status,
        "attempt_ids": list(item.get("llm_attempt_ids") or []),
        "attempt_statuses": list(item.get("llm_attempt_statuses") or []),
        "timeout": status in {"timeout_retryable", "timeout_exhausted"},
        "technical_failure": status in {
            "timeout_retryable",
            "timeout_exhausted",
            "technical_error",
            "error",
        },
        "response_parsed": bool(item.get("llm_response_parsed")),
        "transport_succeeded": attempted and not bool(item.get("llm_judge_error")),
        "structured_output_parsed": bool(item.get("llm_response_parsed")),
        "scientific_judgment_accepted": scientific_judgment_accepted,
        "scientific_work_completed": bool(
            scientific_judgment_accepted and durable_consumer
        ),
        "durable_consumer": durable_consumer,
        "verdict_consumed": scientific_judgment_accepted,
        "consumption_status": item.get("llm_consumption_status"),
        "evidence_verdict": item.get("llm_evidence_verdict"),
        "paper_json_route": item.get("llm_paper_json_route"),
        "identity_scope": item.get("llm_identity_scope"),
        "required_domain": item.get("llm_required_domain"),
        "evidence_spans": list(item.get("llm_evidence_spans") or []),
        "error": item.get("llm_judge_error"),
    })


def llm_final_judge_eligibility(
    item: dict,
    sample: str,
    claim_type: str,
    model: str = None,
) -> dict:
    """Classify scientific ambiguity without making a scientific judgment."""
    text = str(
        item.get("judgment_passage")
        or item.get("text")
        or item.get("excerpt")
        or item.get("summary")
        or ""
    ).strip()
    identity = str(item.get("identity_scope") or item.get("evidence_quality") or "")
    exact_identity = bool(
        identity in {
            "direct_sample", "exact_candidate", "canonical_reference_entity",
            "canonical_reference",
        }
        or item.get("canonical_reference_accession")
        or item.get("identity_match") == "exact"
    )
    route = str(item.get("paper_json_route") or "")
    quality = str(item.get("claim_support_quality") or "")
    applicability = str(item.get("applicability_judgment_status") or "")
    ambiguous = bool(
        item.get("ambiguous_material_applicability")
        or item.get("judgment_pending")
        or applicability == "pending"
        or item.get("conflicting_evidence_requires_synthesis")
        or item.get("scientific_ambiguity_requires_llm")
    )
    material_routes = {
        "supports_score_claim", "partially_supports_score_claim",
        "supports_risk_penalty", "weakens_score_claim",
        "contradicts_score_claim", "requires_full_text_for_score_claim",
        "supports_manual_review_decision", "supports_negative_interpretation",
    }
    wrong_domain_or_context = bool(
        route in {
            "does_not_address_score_claim", "rejected_for_this_claim",
            "supports_context_only", "supports_therapeutic_context_only",
            "supports_external_context_not_score_field",
            "external_host_context_only",
        }
        or quality in {
            "non_target", "content_mismatch", "metadata_contaminated",
            "general_context", "weak_context", "technical_context",
            "engineering_context",
        }
    )
    if route in {"does_not_address_score_claim", "rejected_for_this_claim"} and quality in {
        "does_not_support_claim", "non_target", "content_mismatch",
        "metadata_contaminated",
    }:
        eligible, reason = False, "deterministic_clear_rejection"
    elif not exact_identity:
        eligible, reason = False, "deterministic_wrong_or_unproven_identity"
    elif wrong_domain_or_context:
        eligible, reason = False, "deterministic_wrong_domain_or_context_only"
    elif not text:
        eligible, reason = False, "no_potentially_claim_addressing_passage"
    elif route not in material_routes:
        eligible, reason = False, "record_cannot_change_selected_leaf"
    elif ambiguous:
        eligible, reason = True, "material_scientific_ambiguity"
    elif route == "requires_full_text_for_score_claim":
        eligible, reason = True, "material_direction_or_strength_unresolved"
    elif applicability in {"resolved", "does_not_apply"} and route in material_routes:
        eligible, reason = False, "deterministically_resolved_material_passage"
    elif quality in {"direct_support", "partial_support"} and route in material_routes:
        eligible, reason = (
            True,
            "material_applicability_direction_or_strength_unresolved",
        )
    else:
        eligible, reason = False, "deterministically_terminal_or_nonmaterial"
    stable_key = hashlib.sha256(json.dumps({
        "candidate": sample,
        "claim": item.get("claim_id"),
        "canonical_record": (
            item.get("canonical_record_id")
            or item.get("canonical_paper_record_id")
            or item.get("paper_registry_id")
            or item.get("source")
        ),
        "passage_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "judgment_schema_version": AUDIT_SCHEMA_VERSION,
        "eligibility_schema_version": LLM_JUDGE_ELIGIBILITY_SCHEMA_VERSION,
        "model_revision": model or LLM_JUDGE_MODEL,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {
        "schema_version": LLM_JUDGE_ELIGIBILITY_SCHEMA_VERSION,
        "eligible": eligible,
        "reason": reason,
        "candidate_identity_exact": exact_identity,
        "scientific_domain_correct": not wrong_domain_or_context,
        "passage_present": bool(text),
        "material_to_selected_leaf": route in material_routes,
        "deterministically_resolvable": not eligible,
        "could_change_leaf_or_parent": bool(route in material_routes),
        "stable_judgment_eligibility_key": stable_key,
        "directness": "material_ambiguity" if eligible else "deterministically_terminal",
    }


def apply_llm_judge_if_eligible(
    item: dict,
    sample: str,
    claim_type: str,
    report_values: dict,
    *,
    model: str = None,
    enabled: bool = True,
) -> dict:
    eligibility = llm_final_judge_eligibility(
        item, sample, claim_type, model=model,
    )
    item["llm_judge_eligibility"] = eligibility
    if not enabled or eligibility["eligible"]:
        if eligibility["eligible"]:
            LLM_JUDGE_COUNTERS["llm_judge_scientifically_eligible"] += 1
        return apply_optional_llm_judge(
            item, sample, claim_type, report_values,
            model=model, enabled=enabled,
        )
    LLM_JUDGE_COUNTERS["llm_judge_skipped_ineligible"] += 1
    item["llm_judge_used"] = False
    item["llm_judge_skipped_reason"] = eligibility["reason"]
    item["llm_plan_event_id"] = record_llm_judge_plan_event(
        item,
        sample,
        claim_type,
        report_values,
        model or LLM_JUDGE_MODEL,
        should_judge=False,
        skip_reason=eligibility["reason"],
        eligibility=eligibility,
    )
    return item


def apply_optional_llm_judge(item: dict, sample: str, claim_type: str, report_values: dict, model: str = None, enabled=None) -> dict:
    if enabled is None:
        enabled = LLM_JUDGE_ENABLED
    if not enabled:
        item.setdefault("llm_judge_used", False)
        return item

    # ``annotate_claim_support`` receives the deterministic finalists in
    # ranked order and applies the per-claim candidate limit before calling
    # this function.  Do not turn a finalists-only policy into a global LLM
    # kill switch here: that previously made --use-llm-judge incapable of
    # judging any valid borderline/direct paper.

    if evidence_policy.should_skip_llm_judge(claim_type):
        LLM_JUDGE_COUNTERS["llm_judge_skipped_pipeline_claims"] += 1
        item.setdefault("llm_judge_used", False)
        item["llm_judge_skipped_reason"] = "claim_type_policy_skips_llm"
        return item

    model = model or LLM_JUDGE_MODEL
    item.setdefault("deterministic_claim_support_quality", item.get("claim_support_quality", "unknown"))
    item.setdefault("deterministic_paper_json_route", item.get("paper_json_route", "does_not_address_score_claim"))
    item.setdefault("deterministic_route_reason", item.get("route_reason", ""))

    route = item.get("paper_json_route")
    quality = item.get("claim_support_quality")
    if route in {"does_not_address_score_claim", "rejected_for_this_claim"} and quality in {"does_not_support_claim", "non_target", "content_mismatch", "metadata_contaminated"}:
        LLM_JUDGE_COUNTERS["llm_judge_skipped_clear_claims"] += 1
        item.setdefault("llm_judge_used", False)
        item["llm_judge_skipped_reason"] = "deterministic_clear_rejection"
        return item

    try:
        llm_result = llm_judge_paper_json_route(item, sample, claim_type, report_values, model=model)
    except Exception as exc:
        item["llm_judge_used"] = False
        item["llm_judge_model"] = model
        item["llm_judge_error"] = str(exc)
        item["llm_response_parsed"] = False
        item["llm_verdict_consumed"] = False
        item["llm_consumption_status"] = "unconsumed_llm_request_error"
        item["llm_status"] = "error"
        item["llm_cache_hit"] = False
        record_llm_judge_event(item, sample, claim_type)
        return item

    if llm_result.get("llm_status") in {
        "timeout_retryable", "timeout_exhausted", "technical_error", "skipped_runtime_budget",
    }:
        item["llm_judge_used"] = False
        item["llm_judge_model"] = model
        item["llm_status"] = llm_result.get("llm_status")
        item["judgment_status"] = llm_result.get("judgment_status") or llm_result.get("llm_status")
        item["llm_attempt_statuses"] = list(llm_result.get("attempt_statuses") or [])
        item["llm_attempt_ids"] = list(llm_result.get("attempt_ids") or [])
        item["llm_judgement"] = llm_result.get("judgement", "not_validated")
        item["judgement"] = llm_result.get("judgement", "not_validated")
        item["llm_confidence"] = llm_result.get("confidence", "low")
        item["confidence"] = llm_result.get("confidence", "low")
        item["llm_route_reason"] = llm_result.get("route_reason")
        item["llm_judge_error"] = llm_result.get("llm_error") or llm_result.get("route_reason")
        item["llm_judge_skipped_reason"] = f"llm_judge_{llm_result.get('llm_status')}"
        item["llm_response_parsed"] = False
        item["llm_evidence_verdict"] = None
        item["llm_evidence_spans"] = []
        item["llm_verdict_consumed"] = False
        item["llm_consumption_status"] = "unconsumed_no_parsed_verdict"
        item["llm_expected_effect"] = {
            "score_reliability": "unchanged",
            "ranking_reliability": "unresolved_fetch_or_manual_review",
        }
        # Preserve the deterministic route.  Technical execution state is not
        # a paper-vs-claim verdict and must never become does_not_address,
        # support, weakening, or contradiction.
        item["claim_support_quality"] = item.get("deterministic_claim_support_quality", item.get("claim_support_quality"))
        item["paper_json_route"] = item.get("deterministic_paper_json_route", item.get("paper_json_route"))
        item["llm_cache_hit"] = bool(llm_result.get("llm_cache_hit"))
        item["llm_run_reuse"] = bool(llm_result.get("llm_run_reuse"))
        record_llm_judge_event(item, sample, claim_type)
        return item

    merged = merge_llm_judge_result(item, llm_result, model)
    record_llm_judge_event(merged, sample, claim_type)
    return merged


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
        "packaging and transduction", "non-t3 dna", "non t3 dna",
        "t3 dna packaging", "bacteriophage t3 dna packaging",
        "genome integration of exogenous dna", "exogenous dna integration",
        "engineering t7 as vector", "dna vaccine delivery vector",
        "genetic engineering", "recombineering", "delivery vector",
        "t7-based vector", "t7 based vector", "packaging signal",
    ]
    return text_has_any(text, terms)


def has_direct_lytic_absence_text(text: str) -> bool:
    strong_terms = [
        "strictly lytic", "obligately lytic", "obligate lytic",
        "virulent phage",
        "no lysogeny", "no lysogen formation", "does not form lysogens",
        "do not form lysogens", "lacks integrase", "lack integrase",
        "no integrase", "no repressor", "no prophage genes",
        "no integrase/repressor/prophage genes", "absence of lysogeny genes",
    ]
    if text_has_any(text, strong_terms):
        return True
    normalized = normalize_for_search(text)
    generic_lytic_terms = [
        "lytic cycle", "lytic-cycle", "lytic lifecycle", "lytic life cycle",
    ]
    physiological_arrest_terms = [
        "lytic cycle is suppressed", "lytic cycle was suppressed",
        "infection is suppressed", "infection was suppressed",
        "genome becomes trapped", "genome is trapped", "trapped into the spore",
        "trapped in the spore", "dormant infection", "quiescent infection",
        "shift from a lytic infection",
    ]
    return (
        any(term in normalized for term in generic_lytic_terms)
        and not any(term in normalized for term in physiological_arrest_terms)
    )


def has_explicit_lifecycle_exclusion_text(text: str) -> bool:
    """Return true only when the passage supports the full exclusion claim.

    ``Virulent`` describes observed lifecycle behaviour, but by itself does
    not state absence of lysogeny machinery, integrase, or prophage markers.
    Those stronger facts need their own explicit language (and genomic-marker
    absence remains independently owned by the sequence screen).
    """
    return text_has_any(text, [
        "strictly lytic", "obligately lytic", "obligate lytic",
        "no known lysogenic cycle", "no lysogenic cycle", "no lysogeny",
        "no lysogen formation", "does not form lysogens",
        "do not form lysogens", "lacks integrase", "lack integrase",
        "no integrase", "no repressor", "no prophage genes",
        "no integrase/repressor/prophage genes",
        "absence of lysogeny genes",
    ])


def has_direct_lifestyle_risk_text(text: str) -> bool:
    terms = [
        "forms lysogens", "form lysogens", "establishes lysogeny",
        "lysogen formation", "lysogenic conversion", "lysogenic",
        "temperate phage", "temperate bacteriophage", "prophage",
        "integrase gene", "site-specific integrase", "repressor gene",
        "excisionase", "att site",
    ]
    if text_has_any(text, terms):
        return True

    normalized = normalize_for_search(text)
    recombinase_terms = ["recombinase", "transposase"]
    lifestyle_context_terms = [
        "lysogen", "lysogenic", "temperate", "prophage", "integrase",
        "repressor", "excisionase", "att site", "lifestyle",
    ]
    return (
        any(term in normalized for term in recombinase_terms)
        and any(term in normalized for term in lifestyle_context_terms)
    )


def has_sample_scoped_lifestyle_risk_text(text: str, sample: str) -> bool:
    normalized = normalize_for_search(text)
    aliases = [normalize_for_search(a) for a in sample_terms_for_matching(sample)]
    risk_terms = [
        "forms lysogens", "form lysogens", "establishes lysogeny",
        "lysogen formation",
        "lysogenic conversion", "lysogenic infection", "transient lysogenic infection",
        "pseudolysogenic", "pseudolysogeny", "carrier state", "carrier-state",
        "temperate phage", "prophage", "integrase gene", "site-specific integrase",
        "repressor gene", "excisionase", "att site",
    ]
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    for sentence in sentences:
        if not any(alias and alias in sentence for alias in aliases):
            continue
        has_named_risk = any(term in sentence for term in risk_terms)
        has_contextual_recombinase = (
            any(term in sentence for term in ["recombinase", "transposase"])
            and any(term in sentence for term in [
                "lysogen", "lysogenic", "temperate", "prophage",
                "integrase", "repressor", "excisionase", "att site",
                "lifestyle",
            ])
        )
        if not (has_named_risk or has_contextual_recombinase):
            continue
        if (
            normalize_for_search(sample) == "t3"
            and "lysogenic phages lambda and p22" in sentence
        ):
            continue
        return True
    return False


def has_explicit_sample_scoped_lifestyle_transition(text: str, sample: str) -> bool:
    """Return true only for an abstract-level, named-phage lifestyle fact.

    A bare mention of lysogeny, a lysogenic host, or a hypothetical mechanism
    is not enough.  This narrow rule permits an already explicit experimental
    conclusion (for example, "T3 ... shift[s] ... to a transient lysogenic
    infection") to be judged directly, rather than indefinitely blocking the
    score audit on unavailable full text.
    """
    normalized = normalize_for_search(text)
    aliases = [normalize_for_search(alias) for alias in sample_terms_for_matching(sample)]
    explicit_terms = {
        "forms lysogens",
        "form lysogens",
        "establishes lysogeny",
        "lysogen formation",
        "lysogenic conversion",
        "transient lysogenic infection",
    }
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        if not any(alias and alias in sentence for alias in aliases):
            continue
        if any(term in sentence for term in explicit_terms):
            return True
    return False


def classify_lifecycle_applicability(text: str, sample: str, claim_id: str | None = None) -> dict:
    """Classify what an exact-phage lifecycle passage can legitimately judge.

    Lifecycle physiology, stable lysogeny, and genomic marker evidence are
    different scientific propositions.  This classifier keeps one passage
    from silently crossing those boundaries and records a separate,
    auditable applicability decision for every claim attachment.
    """
    normalized = normalize_for_search(text)
    aliases = [normalize_for_search(alias) for alias in sample_terms_for_matching(sample)]
    sentences = [
        sentence for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if any(alias and alias in sentence for alias in aliases)
    ]
    scoped = " ".join(sentences)
    judgment_id = "applicability-" + hashlib.sha256(
        f"{sample}|{claim_id or 'unscoped'}|{scoped}".encode("utf-8")
    ).hexdigest()[:20]
    base = {
        "applicability_judgment_id": judgment_id,
        "applicability_target_claim_id": claim_id,
        "applicability_judgment_method": "deterministic",
        "applicability_judgment_status": "resolved",
        "candidate_system": "natural_wild_type",
        "lifecycle_phenomenon": "broader_lifestyle_only",
        "score_effect_scope": "broader_lifestyle_safety_interpretation",
        "stable_lysogeny_supported": False,
        "genomic_marker_implication": False,
        "ambiguous_material_applicability": False,
        "judgment_pending": False,
        "full_text_review_required": False,
        "abstract_sufficient_for_applicability": True,
    }
    if not scoped:
        return {
            **base,
            "applicability_judgment_status": "does_not_apply",
            "candidate_system": "wrong_or_unresolved_identity",
            "score_effect_scope": "none",
            "abstract_sufficient_for_applicability": False,
        }

    derivative_terms = [
        "engineered", "recombinant", "display vector", "phage display",
        "packaging vector", "cloning vector", "synthetic derivative",
    ]

    def explicitly_names_virulent_or_lytic_candidate(sentence):
        """Recognize list grammar such as ``virulent ΦX174 and T7 phages``."""
        if not any(alias and alias in sentence for alias in aliases):
            return False
        direction_terms = (
            r"virulent|strictly\s+lytic|obligately\s+lytic|"
            r"lytic\s+(?:life\s*cycle|cycle)"
        )
        for alias in aliases:
            if not alias:
                continue
            escaped = re.escape(alias)
            if re.search(
                rf"\b(?:{direction_terms})\b.{{0,80}}\b{escaped}\b"
                rf"(?:.{{0,24}}\b(?:bacterio)?phages?\b)?",
                sentence,
            ):
                return True
            if re.search(
                rf"\b{escaped}\b.{{0,40}}\b(?:bacterio)?phages?\b"
                rf".{{0,60}}\b(?:{direction_terms})\b",
                sentence,
            ):
                return True
        return False

    physiological_persistence_terms = [
        "transient lysogenic infection", "transient lysogenic state",
        "transient persistence", "glucose starvation", "starvation",
        "lytic cycle is suppressed", "lytic cycle was suppressed",
        "infection is suppressed", "infection was suppressed",
        "genome becomes trapped", "genome is trapped", "trapped into the spore",
        "trapped in the spore", "dormant infection", "quiescent infection",
    ]

    def is_physiological_persistence_sentence(sentence):
        return (
            any(term in sentence for term in physiological_persistence_terms)
            or bool(
                re.search(
                    r"\blytic\s+cycle\b.{0,60}\b(?:is|was|becomes?)\s+"
                    r"(?:suppressed|arrested|dormant)\b",
                    sentence,
                )
            )
        )

    natural_lytic_sentences = [
        sentence for sentence in sentences
        if (
            has_direct_lytic_absence_text(sentence)
            or explicitly_names_virulent_or_lytic_candidate(sentence)
        )
        and not is_physiological_persistence_sentence(sentence)
        and not any(term in sentence for term in derivative_terms)
        and not any(
            re.search(rf"\b{re.escape(alias)}(?:[- ]\w+)?\s+mutant\b", sentence)
            for alias in aliases if alias
        )
    ]
    if natural_lytic_sentences:
        return {
            **base,
            "lifecycle_phenomenon": "strictly_lytic_or_virulent",
            "score_effect_scope": "observed_lifecycle_behavior_claim",
        }
    if any(term in scoped for term in physiological_persistence_terms):
        return {
            **base,
            "lifecycle_phenomenon": "transient_physiological_persistence",
        }

    metadata = parse_evidence_header(text)
    title = normalize_for_search(metadata.get("title", ""))
    title_or_lead = title or normalized[:300]
    title_declares_virulent_phage_scope = bool(
        "virulent phage" in title_or_lead
        or "virulent bacteriophage" in title_or_lead
    )
    named_wild_type_subject = any(
        "wild-type" in sentence
        and "phage" in sentence
        and any(alias and alias in sentence for alias in aliases)
        for sentence in sentences
    )
    if title_declares_virulent_phage_scope and named_wild_type_subject:
        return {
            **base,
            "lifecycle_phenomenon": "strictly_lytic_or_virulent",
            "score_effect_scope": "observed_lifecycle_behavior_claim",
        }

    sample_mutant = any(
        re.search(rf"\b{re.escape(alias)}(?:[- ]\w+)?\s+mutant\b", sentence)
        for alias in aliases for sentence in sentences if alias
    )
    if any(term in scoped for term in derivative_terms) or sample_mutant:
        return {
            **base,
            "applicability_judgment_status": "does_not_apply",
            "candidate_system": "engineered_or_mutant",
            "score_effect_scope": "none",
        }

    if any(term in scoped for term in [
        "pseudolysogen", "pseudo lysogen", "carrier state", "carrier-state",
    ]):
        return {**base, "lifecycle_phenomenon": "pseudolysogeny_or_carrier_state"}

    marker_terms = [
        "integrase gene", "site specific integrase", "repressor gene",
        "encodes integrase", "encodes an integrase",
        "encodes repressor", "encodes a repressor", "integrase/repressor",
        "excisionase", " att site", "attachment site", "prophage integration",
    ]
    if any(term in f" {scoped}" for term in marker_terms):
        return {
            **base,
            "lifecycle_phenomenon": "genomic_marker_implication",
            "score_effect_scope": "genomic_lifestyle_marker_claim",
            "stable_lysogeny_supported": "prophage integration" in scoped,
            "genomic_marker_implication": True,
        }

    stable_terms = [
        "forms lysogens", "form lysogens", "establishes lysogeny",
        "lysogen formation", "stable lysogen", "isolated lysogens",
        "lysogenic conversion", "integrates into the chromosome",
    ]
    if any(term in scoped for term in stable_terms):
        return {
            **base,
            "lifecycle_phenomenon": "stable_lysogeny",
            "score_effect_scope": "stable_lifestyle_claim",
            "stable_lysogeny_supported": True,
        }

    ambiguous_terms = ["lysogenic", "lysogeny", "temperate", "prophage"]
    if any(term in scoped for term in ambiguous_terms):
        return {
            **base,
            "applicability_judgment_method": None,
            "applicability_judgment_status": "pending",
            "candidate_system": "natural_or_unresolved_system",
            "lifecycle_phenomenon": "ambiguous_lifecycle_phenomenon",
            "score_effect_scope": "unresolved",
            "ambiguous_material_applicability": True,
            "judgment_pending": True,
            "full_text_review_required": True,
            "abstract_sufficient_for_applicability": False,
        }
    return {**base, "applicability_judgment_status": "does_not_apply", "score_effect_scope": "none"}


def has_sample_scoped_natural_transduction_text(text: str, sample: str) -> bool:
    """Detect a natural-phage transfer observation, excluding engineered systems."""
    normalized = normalize_for_search(text)
    aliases = [normalize_for_search(alias) for alias in sample_terms_for_matching(sample)]
    excluded_context = {
        "in vitro", "plasmid", "recombinant", "vector", "mutant", "engineered",
        "artificially", "packaging system", "packaged dna",
    }
    evidence_terms = {
        "generalized transduction", "horizontal gene transfer", "transducing particles",
        "transduces host dna", "transduces bacterial dna",
    }
    for sentence in re.split(r"(?<=[.!?])\s+", normalized):
        if not any(alias and alias in sentence for alias in aliases):
            continue
        if any(term in sentence for term in excluded_context):
            continue
        if any(term in sentence for term in evidence_terms):
            return True
    return False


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
        "host range to target protein receptors", "guide bacterial evolution",
        "target protein receptors", "receptor targeting platform",
        "host-range engineering", "host range engineering",
        "suggested strategy",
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


def has_false_genome_quality_context(text: str) -> bool:
    normalized = normalize_for_search(text)
    false_terms = [
        "chromosomal dna", "bacterial chromosome", "host dna",
        "yersinia pestis chromosomal", "y. pestis chromosomal",
        "kanamycin cassette", "antibiotic cassette", "pcr primer",
        "pcr primers", "primers", "oligonucleotide", "mutagenesis plasmid",
        "cloning vector", "restriction enzyme",
    ]
    direct_terms = [
        "complete genome sequence", "complete genome", "genome length",
        "genome size", "gc content", "gc percentage", "coding sequences",
        "cds count", "n_contigs", "contamination", "completeness",
        "sequenced and assembled", "genome was sequenced",
    ]
    return (
        any(term in normalized for term in false_terms)
        and not any(term in normalized for term in direct_terms)
    )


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
        body_or_abstract_text = " ".join([
            metadata.get("abstract", ""),
            evidence_body_text(raw_text),
        ])
        text = " ".join([
            metadata.get("title", ""),
            metadata.get("abstract", ""),
            evidence_body_text(raw_text),
        ])
    else:
        body_or_abstract_text = raw_text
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
    neutral_lifestyle_context_terms = [
        "samase", "s-adenosylmethionine", "methionine s-adenosyltransferase",
        "host restriction", "restriction", "transcription", "rna polymerase",
        "packaging", "adsorption", "capsid", "tail fiber", "tail fibre",
        "general molecular biology",
    ]

    has_transduction = text_has_any(text, transduction_terms)
    has_lifestyle = text_has_any(text, lifestyle_terms)
    has_false_lifestyle = is_false_lifestyle_context(text)
    has_method_context = looks_like_methods_reagent_context(text)
    has_packaging_engineering = is_packaging_or_engineering_context(text)
    has_direct_lifestyle_risk = has_direct_lifestyle_risk_text(text)
    has_sample_scoped_lifestyle_risk = has_sample_scoped_lifestyle_risk_text(text, sample)
    has_direct_lytic_absence = has_direct_lytic_absence_text(text)
    has_direct_amr = has_direct_amr_virulence_screening_text(text)
    has_direct_host = has_direct_host_result_text(text)
    has_direct_therapy = has_direct_therapeutic_validation_text(text)
    has_direct_genome_quality = has_direct_genome_quality_text(body_or_abstract_text)
    has_false_genome_quality = has_false_genome_quality_context(body_or_abstract_text)
    has_direct_annotation = has_direct_annotation_text(text)
    has_direct_core_biology = has_direct_core_phage_biology_text(text)
    has_generic_therapy = text_has_any(text, generic_therapy_terms)
    lifecycle_applicability = classify_lifecycle_applicability(
        text,
        sample,
        item.get("claim_id") or item.get("leaf_claim_id"),
    ) if (
        claim_type == "lifestyle_safety"
        or has_lifestyle
        or has_direct_lytic_absence
    ) else None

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

    if claim_type == "transduction_safety":
        if has_packaging_engineering:
            return claim_support_response(
                "engineering_context",
                "Engineered, vector, mutant, plasmid, or in-vitro packaging evidence cannot be generalized to natural-phage transduction safety.",
                "does_not_address_score_claim",
            )
        if evidence_quality == "direct_sample" and has_sample_scoped_natural_transduction_text(text, sample):
            return claim_support_response(
                "risk_context",
                "Exact-phage natural-infection evidence reports transduction or horizontal gene transfer and weakens the reported safety claim.",
                "weakens_score_claim",
            )
        return claim_support_response(
            "does_not_support_claim",
            "Paper does not directly establish natural-phage transduction safety or risk for this exact candidate.",
            "does_not_address_score_claim",
        )

    if claim_type == "therapeutic_interpretation":
        if has_transduction or has_lifestyle:
            return claim_support_response(
                "risk_context",
                "Risk evidence supports manual-review or exclusion rationale, not therapeutic readiness.",
                "supports_risk_penalty_not_priority",
            )
        if evidence_quality == "direct_sample" and has_direct_therapy:
            return claim_support_response(
                "direct_support",
                "Direct sample-specific therapeutic, host-range, killing, in vivo, purity, or safety evidence.",
                "supports_score_claim",
            )
        if has_direct_host or has_packaging_engineering:
            return claim_support_response(
                "engineering_context",
                "Host-range or engineering context is useful background but lacks actual therapeutic validation.",
                "supports_therapeutic_context_only",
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
        claim_identifier = normalize_for_search(
            item.get("claim_id") or item.get("leaf_claim_id") or item.get("claim_text") or ""
        ).replace("_", " ")
        genomic_marker_claim = any(term in claim_identifier for term in [
            "genomic lysogeny marker", "lysogeny marker", "integrase marker",
            "genomic marker", "temperate marker",
        ])
        natural_candidate_lifecycle = bool(
            lifecycle_applicability
            and lifecycle_applicability.get("applicability_judgment_status") == "resolved"
            and lifecycle_applicability.get("candidate_system") == "natural_wild_type"
            and lifecycle_applicability.get("score_effect_scope")
            == "observed_lifecycle_behavior_claim"
        )
        if has_false_lifestyle:
            return claim_support_response(
                "does_not_support_claim",
                "Lifestyle hit is a false-positive methods/reagent phrase such as Lysogeny broth, LB medium, LB agar, LB culture, or poly-L-lysine.",
                "rejected_for_this_claim",
            )
        if (
            has_method_context
            and not natural_candidate_lifecycle
            and not (has_direct_lifestyle_risk or has_direct_lytic_absence)
        ):
            return claim_support_response(
                "weak_context",
                "Methods/reagent context does not directly support lifestyle-marker interpretation.",
                "does_not_address_score_claim",
            )
        if has_packaging_engineering and not natural_candidate_lifecycle:
            return claim_support_response(
                "technical_context",
                "DNA packaging, vector, plasmid transduction assay, or genetic-engineering context does not directly support natural lysogeny-marker presence or absence.",
                "does_not_address_score_claim",
                applicability=lifecycle_applicability,
            )
        if lifecycle_applicability and lifecycle_applicability.get("candidate_system") == "engineered_or_mutant":
            return claim_support_response(
                "engineering_context",
                "The lifecycle finding concerns an engineered derivative or mutant and cannot be generalized to the natural wild-type candidate.",
                "does_not_address_score_claim",
                applicability=lifecycle_applicability,
            )
        if (
            genomic_marker_claim
            and lifecycle_applicability
            and lifecycle_applicability.get("score_effect_scope") != "genomic_lifestyle_marker_claim"
        ):
            return claim_support_response(
                "related_context",
                "The exact-phage passage addresses lifecycle physiology, not the separate genomic-marker claim.",
                "does_not_address_score_claim",
                applicability=lifecycle_applicability,
            )
        if pipeline_has_marker and evidence_quality == "direct_sample" and has_sample_scoped_lifestyle_risk:
            return claim_support_response(
                "direct_support",
                "Direct sample-specific natural lifestyle-risk evidence supports the pipeline risk penalty.",
                "supports_risk_penalty",
            )
        if (
            not pipeline_has_marker
            and evidence_quality == "direct_sample"
            and (
                has_direct_lytic_absence
                or (
                    lifecycle_applicability
                    and lifecycle_applicability.get("candidate_system")
                    == "natural_wild_type"
                    and lifecycle_applicability.get("score_effect_scope")
                    == "observed_lifecycle_behavior_claim"
                )
            )
        ):
            if (
                natural_candidate_lifecycle
                and not has_explicit_lifecycle_exclusion_text(text)
            ):
                scoped_applicability = {
                    **(lifecycle_applicability or {}),
                    "evidence_assertion_scope": (
                        "virulent_lifecycle_behavior_only"
                    ),
                    "genomic_marker_implication": False,
                }
                return claim_support_response(
                    "partial_support",
                    "The passage identifies the wild-type candidate as a virulent phage, supporting only virulent/lytic lifecycle behavior; it does not establish absence of lysogeny, integrase, repressor, or prophage markers.",
                    "partially_supports_score_claim",
                    applicability=scoped_applicability,
                )
            return claim_support_response(
                "direct_support",
                "Explicit strictly lytic or no-lysogeny language supports the observed lifecycle-behaviour claim; genomic-marker absence remains independently owned by the sequence screen.",
                "supports_score_claim",
                applicability=lifecycle_applicability,
            )
        if not pipeline_has_marker and evidence_quality == "direct_sample" and has_sample_scoped_lifestyle_risk:
            if lifecycle_applicability and lifecycle_applicability.get("applicability_judgment_status") == "resolved":
                phenomenon = lifecycle_applicability.get("lifecycle_phenomenon")
                if phenomenon in {"transient_physiological_persistence", "pseudolysogeny_or_carrier_state"}:
                    reason = (
                        "Exact-phage evidence reports a transient physiological or pseudolysogenic state. "
                        "It weakens only the broader lifestyle-safety interpretation; it does not prove stable lysogeny or a genomic marker."
                    )
                else:
                    reason = "Exact-phage evidence directly reports a lifecycle fact applicable to the reported lifestyle-safety claim."
                return claim_support_response(
                    "risk_context",
                    reason,
                    "weakens_score_claim",
                    applicability=lifecycle_applicability,
                )
            return claim_support_response(
                "risk_context",
                "Direct natural lifestyle-risk language is materially ambiguous until full text or a claim-level judgment resolves whether it describes stable lysogeny, transient physiology, or marker evidence.",
                "requires_full_text_for_score_claim",
                applicability=lifecycle_applicability,
            )
        if not pipeline_has_marker and evidence_quality == "direct_sample" and (has_lifestyle or has_transduction):
            return claim_support_response(
                "related_context",
                "Lifestyle/transduction terms appear in comparator, background, molecular-biology, or non-sample-specific context and do not trigger full-text review for marker absence.",
                "does_not_address_score_claim",
            )
        if has_lifestyle or has_transduction:
            route = "supports_risk_penalty" if pipeline_has_marker else "does_not_address_score_claim"
            return claim_support_response(
                "risk_context",
                "Related lifestyle/transduction context is not direct support for the exact score claim.",
                route,
            )
        if evidence_quality == "direct_sample":
            quality = "technical_context" if text_has_any(text, neutral_lifestyle_context_terms) else "related_context"
            return claim_support_response(
                quality,
                "Target-phage molecular-biology context lacks explicit natural lifestyle-risk or lytic-absence terms.",
                "does_not_address_score_claim",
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
                    "related_context",
                    "Paper gives host-range or infection context, but score.json host_evidence_score remains missing until structured host metadata is extracted.",
                    "supports_external_context_not_score_field",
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
        if evidence_quality == "direct_sample" and has_false_genome_quality:
            return claim_support_response(
                "content_mismatch",
                "Methods, primer/cassette, bacterial chromosomal-DNA, or host-genetics text does not directly validate target-phage genome-quality metrics.",
                "does_not_address_score_claim",
            )
        if evidence_quality == "direct_sample":
            return claim_support_response(
                "weak_context",
                "Sample-specific title or broad genome context is present, but the body does not directly provide target-phage genome-quality metrics.",
                "does_not_address_score_claim",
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
                "does_not_support_claim",
                "Exact-phage identity alone does not address annotation completeness; a separate annotation-specific passage is required.",
                "does_not_address_score_claim",
                applicability=lifecycle_applicability,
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
                "does_not_support_claim",
                "Exact-phage identity alone does not address core-gene completeness; a separate core-biology passage is required.",
                "does_not_address_score_claim",
                applicability=lifecycle_applicability,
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


def annotate_claim_support(
    matches,
    sample: str,
    claim_type: str,
    report_values=None,
    use_llm_judge=None,
    llm_model=None,
    claim_id=None,
    claim_text=None,
):
    # Retrieval routing must be fully deterministic.  The optional model is
    # applied only after the claim branch selects the evidence rows it will
    # persist, so a counted model decision cannot disappear before reaching a
    # candidate verdict.
    if use_llm_judge is None:
        use_llm_judge = False
    llm_model = llm_model or LLM_JUDGE_MODEL
    annotated = []
    candidate_limit = llm_judge_candidate_limit(claim_type)
    for idx, match in enumerate(matches or []):
        item = dict(match)
        # Preserve candidate context through evidence serialization.  The
        # later passage extractor must continue to verify that a decisive
        # sentence names this candidate, rather than treating a matching term
        # from another phage as score evidence.
        item.setdefault("sample", sample)
        item.setdefault("claim_id", claim_id or f"{sample}_{claim_type}")
        item.setdefault("leaf_claim_id", item.get("claim_id"))
        item.setdefault("claim_text", claim_text or item.get("claim") or f"{sample} {claim_type} reported claim")
        item.setdefault("claim_type", claim_type)
        item.setdefault("required_domain", required_evidence_domain(claim_type))
        item.update(assess_claim_support_quality(item, sample, claim_type, report_values=report_values))
        candidate_identity = dict(
            (report_values or {}).get("_scientific_candidate_identity") or {}
        )
        if (
            candidate_identity.get("status")
            == "resolved_canonical_reference_entity"
            and candidate_identity.get("canonical_reference_accession")
            and item.get("evidence_quality") == "direct_sample"
        ):
            item.setdefault(
                "canonical_reference_accession",
                candidate_identity["canonical_reference_accession"],
            )
            item["evidence_scope"] = "canonical_reference_entity"
            item["exact_delfi_input_identity_proven"] = False
        item = apply_metadata_warning_downgrade(item, claim_type)
        item.setdefault("deterministic_claim_support_quality", item.get("claim_support_quality", "unknown"))
        item.setdefault("deterministic_paper_json_route", item.get("paper_json_route", "does_not_address_score_claim"))
        item.setdefault("deterministic_route_reason", item.get("route_reason", ""))
        if use_llm_judge and evidence_policy.should_skip_llm_judge(claim_type):
            item = apply_llm_judge_if_eligible(
                item,
                sample,
                claim_type,
                report_values or {},
                model=llm_model,
                enabled=use_llm_judge,
            )
        elif use_llm_judge and idx < candidate_limit:
            record_llm_candidate(claim_type)
            item = apply_llm_judge_if_eligible(
                item,
                sample,
                claim_type,
                report_values or {},
                model=llm_model,
                enabled=use_llm_judge,
            )
        else:
            item.setdefault("llm_judge_used", False)
            if use_llm_judge and idx >= candidate_limit:
                item["llm_judge_skipped_reason"] = "claim_type_candidate_limit_reached"
                LLM_JUDGE_COUNTERS["llm_judge_skipped_stop_early"] += 1
        if (
            item.get("applicability_judgment_status") == "pending"
            and item.get("llm_verdict_consumed") is True
        ):
            item["applicability_judgment_status"] = "resolved"
            item["applicability_judgment_method"] = "llm"
            item["judgment_pending"] = False
            item["ambiguous_material_applicability"] = False
            item["full_text_review_required"] = False
        annotated.append(item)
    return annotated


def select_claim_support_matches(matches, allowed_support, limit=4):
    allowed = set(allowed_support)
    return [m for m in matches or [] if m.get("claim_support_quality") in allowed][:limit]


CONFLICT_SYNTHESIS_SCHEMA_VERSION = "2026-08-02.conflicting-evidence-synthesis-v1"
CONFLICT_SYNTHESIS_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "compatibility", "conclusion", "reason", "scope_conditions",
        "considered_evidence_ids",
    ],
    "properties": {
        "compatibility": {
            "type": "string",
            "enum": ["compatible", "conditionally_compatible", "conflicting", "unresolved"],
        },
        "conclusion": {
            "type": "string",
            "enum": ["supports", "weakens", "contradicts", "not_externally_validated"],
        },
        "reason": {"type": "string"},
        "scope_conditions": {"type": "array", "items": {"type": "string"}},
        "considered_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
}


def evidence_direction_for_synthesis(row: dict) -> str | None:
    verdict = row.get("llm_evidence_verdict") or row.get("evidence_verdict")
    if verdict in {"supports_reported_claim", "weakens_reported_claim", "contradicts_reported_claim"}:
        return verdict.split("_reported_claim")[0]
    route = row.get("paper_json_route")
    if route in {"supports_score_claim", "partially_supports_score_claim"}:
        return "supports"
    if route in {"supports_risk_penalty", "weakens_score_claim"}:
        return "weakens"
    if route == "contradicts_score_claim":
        return "contradicts"
    return None


def accepted_conflicting_evidence(evidence: list[dict]) -> list[dict]:
    directional = []
    for index, row in enumerate(evidence or [], start=1):
        direction = evidence_direction_for_synthesis(row)
        accepted = bool(
            row.get("strict_evidence_validated")
            or row.get("llm_verdict_consumed")
            or row.get("accepted_evidence")
            or row.get("claim_support_quality") in {"direct_support", "partial_support"}
        )
        if not direction or not accepted:
            continue
        directional.append({
            "evidence_id": (
                row.get("evidence_id")
                or row.get("canonical_record_id")
                or row.get("paper_registry_id")
                or f"evidence-{index}"
            ),
            "direction": direction,
            "source": row.get("source") or row.get("citation"),
            "source_type": row.get("source_type"),
            "candidate_system": row.get("candidate_system"),
            "lifecycle_phenomenon": row.get("lifecycle_phenomenon"),
            "score_effect_scope": row.get("score_effect_scope"),
            "evidence_strength": row.get("claim_support_quality"),
            "passage": str(
                row.get("judgment_passage") or row.get("text")
                or row.get("excerpt") or ""
            )[:1600],
        })
    return directional if len({row["direction"] for row in directional}) > 1 else []


def validate_conflict_synthesis_response(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("conflict synthesis must be an object")
    for field in CONFLICT_SYNTHESIS_RESPONSE_SCHEMA["required"]:
        if field not in data:
            raise ValueError(f"conflict synthesis missing {field}")
    if data["compatibility"] not in CONFLICT_SYNTHESIS_RESPONSE_SCHEMA["properties"]["compatibility"]["enum"]:
        raise ValueError("invalid conflict compatibility")
    if data["conclusion"] not in CONFLICT_SYNTHESIS_RESPONSE_SCHEMA["properties"]["conclusion"]["enum"]:
        raise ValueError("invalid conflict conclusion")
    if not str(data.get("reason") or "").strip():
        raise ValueError("conflict synthesis reason is empty")
    if not isinstance(data.get("scope_conditions"), list) or not isinstance(data.get("considered_evidence_ids"), list):
        raise ValueError("conflict synthesis lists are malformed")
    return dict(data)


def synthesize_conflicting_evidence(
    evidence: list[dict],
    sample: str,
    claim_id: str,
    claim_type: str,
    report_values: dict,
    *,
    enabled: bool,
    model: str = None,
) -> dict:
    conflicts = accepted_conflicting_evidence(evidence)
    if not conflicts:
        return {
            "schema_version": CONFLICT_SYNTHESIS_SCHEMA_VERSION,
            "required": False,
            "executed": False,
            "status": "not_required_compatible_directions",
        }
    base = {
        "schema_version": CONFLICT_SYNTHESIS_SCHEMA_VERSION,
        "required": True,
        "executed": False,
        "status": "pending_required_llm_synthesis" if enabled else "blocked_llm_judge_disabled",
        "candidate_id": sample,
        "claim_id": claim_id,
        "evidence": conflicts,
    }
    if not enabled:
        return base
    model = model or LLM_JUDGE_MODEL
    prompt = (
        "Synthesize only the accepted evidence for one candidate and one claim. "
        "Consider identity/directness, primary versus secondary source, experimental system, "
        "natural versus engineered phage, host/environmental conditions, evidence strength, "
        "reproducibility, and whether apparently conflicting results can coexist. "
        "Do not infer support from search absence. Return only the required JSON object.\n\n"
        + json.dumps({
            "candidate_id": sample,
            "claim_id": claim_id,
            "claim_type": claim_type,
            "reported_claim": report_values or {},
            "accepted_evidence": conflicts,
        }, ensure_ascii=False, indent=2)
    )
    request_key = hashlib.sha256(json.dumps({
        "schema": CONFLICT_SYNTHESIS_SCHEMA_VERSION,
        "model": model,
        "candidate": sample,
        "claim": claim_id,
        "evidence": conflicts,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    response = run_scoped_llm_json_call(
        stage="conflicting_evidence_synthesis",
        sample=sample,
        claim_id=claim_id,
        claim_type=claim_type,
        model=model,
        prompt=prompt,
        response_schema=CONFLICT_SYNTHESIS_RESPONSE_SCHEMA,
        validator=validate_conflict_synthesis_response,
        request_key=request_key,
        timeout_seconds=LLM_JUDGE_TIMEOUT_SECONDS,
        num_predict=500,
    )
    if response.get("status") != "ok" or not response.get("result"):
        return {
            **base,
            "status": response.get("status") or "technical_error",
            "attempt_ids": list(response.get("attempt_ids") or []),
        }
    return {
        **base,
        "executed": True,
        "status": "completed",
        "result": dict(response["result"]),
        "attempt_ids": list(response.get("attempt_ids") or []),
        "cache_hit": bool(response.get("cache_hit")),
        "run_reuse": bool(response.get("run_reuse")),
    }


def best_context_status(matches):
    support_tiers = {m.get("claim_support_quality") for m in matches or []}
    routes = {m.get("paper_json_route") for m in matches or []}

    if routes & {"supports_external_context_not_score_field", "external_host_context_only"}:
        return "external_context_only"
    if routes & {"supports_risk_penalty_not_priority", "supports_manual_review_decision", "supports_negative_interpretation"}:
        return "supports_manual_review"
    if routes & {"supports_therapeutic_context_only"}:
        return "general_context"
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


def judge_final_paper_evidence(result: dict, evidence: list[dict]) -> list[dict]:
    """Apply the optional judge only to evidence that this claim will retain.

    Deterministic identity/domain routing and claim-specific selection happen
    before this point.  This keeps the bounded local-model work focused on
    real finalists and guarantees every parsed/consumed decision is present
    in the serialized candidate claim record.
    """
    if not LLM_JUDGE_ENABLED or not evidence:
        return evidence

    claim_type = result.get("claim_type") or "unknown"
    sample = result.get("sample") or "unknown_sample"
    report_values = result.get("report_values") or {}
    candidate_limit = llm_judge_candidate_limit(claim_type)
    judged = []
    for index, row in enumerate(evidence):
        item = dict(row)
        item.setdefault("claim_id", result.get("claim_id"))
        item.setdefault("leaf_claim_id", result.get("leaf_claim_id") or result.get("claim_id"))
        item.setdefault("claim_text", result.get("claim_text") or result.get("claim_id"))
        item.setdefault("claim_type", claim_type)
        item.setdefault("required_domain", required_evidence_domain(claim_type))
        item.setdefault("text", item.get("snippet") or item.get("summary") or "")

        if evidence_policy.should_skip_llm_judge(claim_type):
            item = apply_llm_judge_if_eligible(
                item, sample, claim_type, report_values, model=LLM_JUDGE_MODEL, enabled=True,
            )
        elif index < candidate_limit:
            record_llm_candidate(claim_type)
            item = apply_llm_judge_if_eligible(
                item, sample, claim_type, report_values, model=LLM_JUDGE_MODEL, enabled=True,
            )
        else:
            item.setdefault("llm_judge_used", False)
            item["llm_judge_skipped_reason"] = "claim_type_candidate_limit_reached"
            LLM_JUDGE_COUNTERS["llm_judge_skipped_stop_early"] += 1
        judged.append(item)
    result["conflicting_evidence_synthesis"] = synthesize_conflicting_evidence(
        judged,
        sample,
        result.get("claim_id") or result.get("leaf_claim_id"),
        claim_type,
        report_values,
        enabled=bool(LLM_JUDGE_ENABLED),
        model=LLM_JUDGE_MODEL,
    )
    return judged


def apply_consumed_llm_verdict_to_literature_status(status: str, summary: str, evidence: list[dict]) -> tuple[str, str, bool]:
    """Let a final consumed LLM decision constrain, never inflate, the route."""
    consumed = [row for row in evidence if row.get("llm_verdict_consumed")]
    if not consumed:
        return status, summary, False

    routes = {row.get("paper_json_route") for row in consumed}
    if "contradicts_score_claim" in routes:
        return (
            "contradicts",
            f"{summary} A final exact-evidence LLM judgment contradicted the reported claim; manual review is required.",
            True,
        )
    if "weakens_score_claim" in routes:
        return (
            "partially_supports",
            f"{summary} A final exact-evidence LLM judgment weakened the reported claim; confidence is not increased.",
            True,
        )
    support_routes = {"supports_score_claim", "supports_risk_penalty"}
    if status in {"supports", "partially_supports"} and not any(
        row.get("paper_json_route") in support_routes for row in evidence
    ):
        return (
            "does_not_address",
            f"{summary} The final LLM judgment did not validate the reported claim, so this literature route is unresolved.",
            True,
        )
    return status, summary, False


def add_paper_json_consistency(result, status, summary, evidence=None, manual_review=None):
    evidence = judge_final_paper_evidence(result, evidence or [])
    status, summary, llm_requires_manual_review = apply_consumed_llm_verdict_to_literature_status(
        status, summary, evidence,
    )

    if manual_review is None:
        manual_review = status in {
            "contradicts",
            "requires_full_text",
            "partially_supports",
            "related_context",
            "weak_context",
            "supports_manual_review",
            "supports_contradiction",
            "external_context_only",
        }
    manual_review = bool(manual_review or llm_requires_manual_review)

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
        "receptor", "tailspike", "infects", "infection", "host",
    ]
    therapy_terms = [
        "phage therapy", "therapeutic", "preclinical", "clinical trial",
        "mouse model", "murine model", "in vivo", "killing assay", "time-kill",
        "time kill", "cfu reduction", "biofilm", "toxicity", "endotoxin",
        "purity", "sterility", "host range", "host-range", "receptor",
        "protein receptors", "guide bacterial evolution",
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
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:4]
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
        explicit_weakening_matches = [
            match for match in risk_review_matches
            if match.get("paper_json_route") == "weakens_score_claim"
        ]
        if (not pipeline_has_marker) and explicit_weakening_matches:
            applicability_resolved = all(
                match.get("applicability_judgment_status") == "resolved"
                and not match.get("judgment_pending")
                for match in explicit_weakening_matches
            )
            return add_paper_json_consistency(
                result,
                "contradicts",
                "Exact-phage evidence weakens the applicable lifestyle interpretation; transient or pseudolysogenic evidence is not promoted to stable lysogeny or genomic-marker proof.",
                matches_to_paper_evidence(explicit_weakening_matches),
                manual_review=not applicability_resolved,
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
                manual_review=False,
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
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:4]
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

    if claim_type == "transduction_safety":
        matches = find_keyword_matches(
            evidence_chunks,
            include_any=["generalized transduction", "transduction", "horizontal gene transfer", "gene transfer", "transducing particles"],
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        matches = annotate_claim_support(
            filter_sample_scoped_matches(matches, sample), sample, claim_type, values,
            claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"),
        )[:4]
        weakening = [match for match in matches if match.get("paper_json_route") == "weakens_score_claim"]
        if weakening:
            return add_paper_json_consistency(
                result,
                "contradicts",
                "Exact-phage natural-infection evidence weakens the reported transduction-safety claim.",
                matches_to_paper_evidence(weakening),
                manual_review=True,
            )
        if matches:
            return add_paper_json_consistency(
                result,
                "does_not_address",
                "Retrieved transduction-looking evidence was not a natural exact-phage result suitable for this safety claim.",
                matches_to_paper_evidence(matches),
                manual_review=True,
            )
        return add_paper_json_consistency(
            result,
            "does_not_address",
            "No retrieved exact-phage natural-infection evidence addressed transduction safety.",
            [],
            manual_review=True,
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
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:4]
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
        risk_matches = annotate_claim_support(filter_sample_scoped_matches(risk_matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:4]
        therapy_matches = find_keyword_matches(
            evidence_chunks,
            include_any=therapy_terms,
            include_all=[sample_terms],
            limit=12,
            sample=sample,
            claim_type=claim_type,
        )
        therapy_matches = annotate_claim_support(filter_sample_scoped_matches(therapy_matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:4]
        general_safety_matches = find_keyword_matches(
            evidence_chunks,
            include_any=["quality and safety", "phage therapy", "safety requirements", "temperate", "transduction"],
            include_all=[["phage therapy", "bacteriophage therapy", "therapeutic bacteriophage", "safety"]],
            limit=2,
            sample=sample,
            claim_type=claim_type,
        )
        general_safety_matches = annotate_claim_support(general_safety_matches, sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))
        direct_risk = select_claim_support_matches(risk_matches, {"direct_support", "risk_context"}, limit=4)
        direct_therapy = select_claim_support_matches(therapy_matches, {"direct_support"}, limit=4)
        context_therapy = select_claim_support_matches(therapy_matches, {"risk_context", "engineering_context", "related_context", "general_context", "weak_context"}, limit=4)
        rejected_therapy = select_claim_support_matches(therapy_matches, {"does_not_support_claim", "content_mismatch", "metadata_contaminated", "non_target"}, limit=4)

        if result.get("verdict") == "CONTRADICTED" and direct_risk:
            return add_paper_json_consistency(
                result,
                "supports_manual_review",
                "Retrieved literature supports the risk/manual-review reason for contradiction. It does not support therapeutic readiness.",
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
        matches = annotate_claim_support(filter_sample_scoped_matches(matches, sample), sample, claim_type, values, claim_id=claim_obj.get("claim_id"), claim_text=claim_obj.get("claim"))[:3]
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
                    "automated adjudication of borderline or hypothetical hits"
                ]
            })

    elif claim_type == "transduction_safety":
        result.update({
            "verdict": "PIPELINE_SUPPORTED_ONLY",
            "confidence": "low",
            "evidence_level": "C_pipeline_report",
            "manual_review_required": True,
            "reasoning_summary": "The DELFI output reports no transduction-safety penalty, but exact-phage external evidence is required before that absence claim can be relied on.",
            "supporting_evidence": [
                score_json_evidence(f"Reported transduction-safety basis: {values}")
            ],
            "missing_evidence": [
                "exact-candidate generalized-transduction evidence",
                "exact-candidate horizontal-gene-transfer evidence",
            ],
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
                "stop_early_reason": "blocked_by_hard_safety_flags_or_manual_review",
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
                and not match.get("metadata_warnings")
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

    elif claim_type == "unmapped_material_claim":
        result.update({
            "verdict": "UNMAPPED_MATERIAL_CLAIM",
            "confidence": "none",
            "evidence_level": "E_schema_mapping_required",
            "manual_review_required": True,
            "completion_blocking": True,
            "audit_complete": False,
            "client_publishable": False,
            "reasoning_summary": (
                "The active versioned DELFI adapter does not map this material field; "
                "the claim cannot silently default to non-ranking or does-not-address."
            ),
            "missing_evidence": ["schema adapter mapping for this material field"],
            "stop_early_reason": "unmapped_material_claim",
        })

    elif claim_type == "material_score_component":
        result.update({
            "verdict": "INSUFFICIENT_EVIDENCE",
            "confidence": "low",
            "evidence_level": "E_external_validation_required",
            "manual_review_required": True,
            "reasoning_summary": (
                "This material score component was extracted from the active DELFI schema, "
                "but only consumed exact-candidate external evidence can resolve it."
            ),
            "missing_evidence": list(
                claim_obj.get("required_evidence_source_types")
                or ["exact-candidate claim-specific external evidence"]
            ),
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
        "supports_negative_interpretation": 0.12,
        "supports_manual_review_decision": 0.12,
        "supports_exclusion_reason": 0.12,
        "supports_risk_penalty_not_priority": 0.12,
        "supports_external_context_not_score_field": 0.05,
        "external_host_context_only": 0.05,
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
            "supports_external_context_not_score_field", "external_host_context_only",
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
            and ev.get("paper_json_route") == "supports_score_claim"
            and not ev.get("metadata_warnings")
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
                    "leaf_claim_id": claim.get("leaf_claim_id") or claim_id,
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
                    "leaf_claim_id": claim.get("leaf_claim_id") or claim_id,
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


def literature_consistency_phrase(status: str) -> str:
    phrases = {
        "supported": "Literature consistency is supported by clean direct claim-relevant evidence.",
        "partially_supported_with_metadata_warnings": "Literature consistency is partially supported but affected by metadata warnings.",
        "not_contradicted_with_metadata_warnings": "Loaded literature did not contradict the pipeline interpretation, but direct validation of key safety assumptions remains incomplete and metadata warnings remain.",
        "risk_penalty_supported": "Literature supports the risk penalty/manual-review reason, not therapeutic readiness.",
        "partially_supported": "Literature consistency is partially supported, with direct validation still incomplete.",
        "not_contradicted": "Loaded literature did not contradict the pipeline interpretation, but direct validation of key safety assumptions remains incomplete.",
        "context_only": "Loaded literature provides context only and does not directly validate score-level claims.",
        "missing": "Literature validation is missing or insufficient for score-level support.",
        "contradicted": "Loaded literature may contradict a score-level assumption and requires manual review.",
    }
    return phrases.get(status, f"Literature consistency is {status}.")


LITERATURE_DIRECT_CLAIM_TYPES = {"host_evidence", "therapeutic_interpretation", "ranking_claim"}
TOOL_OR_COMPONENT_TERMS = {
    "prna",
    "nanoparticle",
    "nanobiomaterial",
    "phage display",
    "anti-tnf",
    "copper hybrid",
    "targeted delivery",
    "artificial microrna",
    "expression system",
}


def _ref_text(ref):
    return " ".join(
        str(ref.get(field) or "").lower()
        for field in ("source", "citation", "summary", "claim_id", "claim_type")
    )


def ref_is_tool_or_component_context(ref):
    text = _ref_text(ref)
    return any(term in text for term in TOOL_OR_COMPONENT_TERMS)


def ref_is_paper_evidence(ref):
    return ref.get("source") != "score.json"


def ref_claim_domain(ref):
    claim_type = ref.get("claim_type") or ""
    return {
        "host_evidence": "host evidence",
        "therapeutic_interpretation": "therapeutic readiness",
        "ranking_claim": "ranking separator",
        "lifestyle_safety": "lifestyle / lysogeny",
        "amr_virulence": "AMR / virulence",
        "genome_quality": "genome quality",
        "annotation_completeness": "annotation completeness",
        "core_phage_biology": "core phage biology",
    }.get(claim_type, claim_type or "unknown")


def ref_counts_as_direct_exact_support(ref):
    if not ref_is_paper_evidence(ref):
        return False
    if ref.get("claim_type") not in LITERATURE_DIRECT_CLAIM_TYPES:
        return False
    if ref.get("claim_support_quality") != "direct_support":
        return False
    if ref.get("paper_json_route") not in {"supports_score_claim", "supports_external_context_not_score_field"}:
        return False
    if ref.get("metadata_warnings") or ref.get("downgrade_reasons"):
        return False
    if ref_is_tool_or_component_context(ref):
        return False
    return True


def ref_counts_as_weakening(ref):
    return ref.get("paper_json_route") in {"weakens_score_claim", "contradicts_score_claim"} or ref.get("claim_support_quality") in {"contradiction", "weakening"}


def ref_counts_as_context_only(ref):
    route = ref.get("paper_json_route") or ""
    quality = ref.get("claim_support_quality") or ""
    return "context" in route or "context" in quality


def ref_counts_as_rejected(ref):
    route = ref.get("paper_json_route") or ""
    quality = ref.get("claim_support_quality") or ""
    return (
        route in {"does_not_address_score_claim", "rejected_for_this_claim"}
        or quality in {"does_not_support_claim", "weak_context", "technical_context", "general_context"}
        or bool(ref.get("metadata_warnings"))
        or bool(ref.get("downgrade_reasons"))
        or ref_is_tool_or_component_context(ref)
    )


def build_candidate_evidence_signature(sample, refs, score_audit):
    paper_refs = [ref for ref in refs if ref_is_paper_evidence(ref)]
    direct_support = [ref for ref in paper_refs if ref_counts_as_direct_exact_support(ref)]
    weakening = [ref for ref in paper_refs if ref_counts_as_weakening(ref)]
    context_only = [ref for ref in paper_refs if ref_counts_as_context_only(ref)]
    rejected = [ref for ref in paper_refs if ref_counts_as_rejected(ref)]
    manual_review = [
        ref for ref in paper_refs
        if ref.get("paper_json_route") == "supports_manual_review_decision"
        or "manual" in str(ref.get("claim_support_quality") or "").lower()
    ]
    score_info = score_audit.get("score_reliability", {}) or score_audit.get("score_audit", {})
    score_status = score_info.get("input_support_status") or score_info.get("pipeline_input_status") or "unknown"
    direct_domains = sorted({ref_claim_domain(ref) for ref in direct_support})
    context_domains = sorted({ref_claim_domain(ref) for ref in context_only})
    rejected_domains = sorted({ref_claim_domain(ref) for ref in rejected})
    strongest_domain = direct_domains[0] if direct_domains else (context_domains[0] if context_domains else "none")
    if not direct_support:
        main_blocker = "no direct exact domain-matched support source passed strict filters"
    elif score_status != "supported_by_pipeline":
        main_blocker = "score provenance remains incomplete"
    else:
        main_blocker = "direct support is present but product readiness still requires separate validation"
    if "host evidence" not in direct_domains:
        weakest_domain = "host evidence"
    elif "therapeutic readiness" not in direct_domains:
        weakest_domain = "therapeutic readiness"
    else:
        weakest_domain = "structured marker provenance"
    top_positive = direct_support[0].get("citation") if direct_support else None
    top_weakening = weakening[0].get("citation") if weakening else None
    mostly_context = bool(context_only and len(context_only) >= max(1, len(direct_support)))
    return {
        "candidate": sample,
        "score_provenance_status": score_status,
        "structured_marker_provenance_quality": "pipeline_reported_marker_absence_requires_raw_provenance",
        "direct_exact_support_count": len(direct_support),
        "direct_exact_support_sources": [ref.get("citation") for ref in direct_support[:5]],
        "direct_exact_weakening_count": len(weakening),
        "direct_exact_weakening_sources": [ref.get("citation") for ref in weakening[:5]],
        "contradiction_count": sum(1 for ref in weakening if ref.get("paper_json_route") == "contradicts_score_claim"),
        "manual_review_trigger_count": len(manual_review),
        "context_only_count": len(context_only),
        "context_only_sources": [ref.get("citation") for ref in context_only[:5]],
        "rejected_wrong_domain_count": len(rejected),
        "rejected_sources": [ref.get("citation") for ref in rejected[:5]],
        "strongest_source_tier": "direct_exact_literature" if direct_support else ("context_only_or_rejected_literature" if paper_refs else "score_json_only"),
        "strongest_domain_supported": strongest_domain,
        "weakest_or_missing_domain": weakest_domain,
        "main_specific_blocker": main_blocker,
        "ranking_effect": "no_candidate_specific_separator_found" if not direct_support else "candidate_specific_evidence_present_but_ranking_requires_pairwise_separator",
        "top_positive_evidence": top_positive,
        "top_weakening_evidence": top_weakening,
        "top_missing_proof": weakest_domain,
        "literature_mostly_context_only": mostly_context,
        "provenance_not_literature_blocker": True,
        "paper_count_used_for_support": False,
    }


def generate_short_description(sample, score_json, validation_profile, classification, warnings, refs, score_audit, candidate_evidence_signature=None):
    raw = score_json.get("raw_fields", {})
    warning_types = [w.get("warning_type") for w in warnings]
    signature = candidate_evidence_signature or build_candidate_evidence_signature(sample, refs, score_audit)
    score_info = score_audit.get("score_audit", {}) or score_audit.get("score_reliability", {})

    if raw.get("integrase") is True or raw.get("lysogeny") is True:
        safety_phrase = "temperate-phage markers were detected"
    else:
        safety_phrase = "no integrase/lysogeny markers were detected by the pipeline"

    if raw.get("amr") is True or raw.get("virulence") is True:
        amr_phrase = "AMR/virulence markers were detected"
    else:
        amr_phrase = "no AMR/virulence markers were detected by the pipeline"

    arithmetic_status = score_info.get("arithmetic_status", "unknown")
    direct_count = int(signature.get("direct_exact_support_count") or 0)
    context_count = int(signature.get("context_only_count") or 0)
    rejected_count = int(signature.get("rejected_wrong_domain_count") or 0)
    manual_count = int(signature.get("manual_review_trigger_count") or 0)
    weakening_count = int(signature.get("direct_exact_weakening_count") or 0)
    support_phrase = (
        f"{direct_count} strict direct exact support source(s), "
        f"{weakening_count} weakening/contradiction source(s), "
        f"{manual_count} manual-review trigger source(s), "
        f"{context_count} context-only source(s), and "
        f"{rejected_count} rejected or wrong-domain source(s)"
    )

    summary = (
        f"{sample} has a {classification.get('genomic_safety_label')} classification and is assigned "
        f"'{classification.get('validated_priority_class')}'. The reported genomic score is "
        f"{score_info.get('reported_genomic_safety_score')} and the score arithmetic is "
        f"{arithmetic_status}. Evidence signature: {support_phrase}. "
        f"Strongest supported domain: {signature.get('strongest_domain_supported')}; weakest or missing domain: "
        f"{signature.get('weakest_or_missing_domain')}. Main blocker: {signature.get('main_specific_blocker')}. "
        f"Ranking effect: {signature.get('ranking_effect')}. Key point: {safety_phrase}; {amr_phrase}."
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

        f.write("## Layered Evidence Interpretation\n\n")
        f.write("- **Pipeline evidence:** score.json is primary evidence for raw marker calls, score arithmetic, genome quality, annotation confidence, core protein detection, and structured host metadata status.\n")
        f.write("- **Direct literature evidence:** papers are used for sample-specific biology, host range, killing assays, therapeutic studies, contradictions, and comparative support.\n")
        f.write("- **Reference-rule evidence:** reviews/guidelines explain why markers and evidence standards matter; they do not validate sample-specific therapeutic priority by themselves.\n")
        f.write("- **Ranking evidence:** hard safety tier and genomic safety are primary; literature confidence cannot rescue hard safety red flags.\n\n")

        f.write("## Score Reliability\n\n")
        score_reliability = backend_payload.get("score_reliability", {})
        f.write(f"- **Reported genomic score:** {score_reliability.get('reported_score')}\n")
        f.write(f"- **Diagnostic JSON reconstruction (not validation):** {score_reliability.get('recomputed_score')}\n")
        f.write(f"- **Diagnostic arithmetic status:** {score_reliability.get('score_arithmetic_status')}\n")
        f.write("- **Diagnostic-layer effect:** none; external literature/database evidence is the only validation layer.\n")
        f.write(f"- **Pipeline input status:** {score_reliability.get('input_support_status')}\n")
        f.write(f"- **Literature consistency:** {score_reliability.get('literature_consistency')}\n")
        f.write(f"- **Literature interpretation:** {literature_consistency_phrase(score_reliability.get('literature_consistency'))}\n")
        f.write(f"- **Interpretation:** {score_reliability.get('interpretation')}\n\n")

        f.write("## Iterative Evidence Requests\n\n")
        request_payload = backend_payload.get("iterative_evidence_requests", {})
        requests_out = request_payload.get("requests", [])
        if requests_out:
            for request in requests_out:
                f.write(
                    f"### {request.get('claim_id')} ({request.get('priority')}, {request.get('status', 'open')})\n\n"
                )
                f.write(f"- Claim type: {request.get('claim_type')}\n")
                f.write(f"- Reason: {request.get('reason')}\n")
                needed = ", ".join(request.get("needed_evidence_types", []))
                f.write(f"- Needed evidence: {needed}\n")
                f.write("- Suggested queries:\n")
                for query in request.get("suggested_queries", []):
                    f.write(f"  - `{query}`\n")
                f.write(f"- Stop condition: {request.get('stop_condition')}\n\n")
        else:
            f.write("- No targeted missing-evidence requests generated.\n\n")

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
                for item in llm_disagreements[:STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS]:
                    f.write(
                        f"- **{item.get('claim_id')}** — deterministic_route={item.get('deterministic_paper_json_route')} — "
                        f"llm_route={item.get('llm_paper_json_route')} — final_route={item.get('paper_json_route')} — "
                        f"{item.get('citation') or item.get('source')}: {compact_text(item.get('llm_route_reason') or item.get('route_reason'))}\n"
                    )
                if len(llm_disagreements) > STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS:
                    f.write(f"- ... {len(llm_disagreements) - STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS} more omitted from Markdown; full rows remain in backend JSON.\n")
                f.write("\n")
            if llm_errors:
                f.write("### LLM fallback events\n\n")
                used_count = sum(1 for bucket_items in [
                    quality_summary.get("direct_sample", []),
                    quality_summary.get("related_context", []),
                    quality_summary.get("general_context", []),
                    quality_summary.get("weak_context", []),
                    quality_summary.get("not_relevant", []),
                ] for item in bucket_items if item.get("llm_judge_used"))
                if used_count == 0:
                    f.write(f"- LLM judge was unavailable for all {len(llm_errors)} candidate item(s); deterministic routing was used. Full exception details are stored in backend JSON.\n")
                else:
                    f.write(f"- LLM judge fell back to deterministic routing for {len(llm_errors)} item(s); full exception details are stored in backend JSON.\n")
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
            for ref in paper_refs[:STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS]:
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
            if len(paper_refs) > STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS:
                f.write(
                    f"- ... {len(paper_refs) - STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS} more evidence reference(s) omitted from Markdown; full rows remain in backend JSON.\n"
                )
        else:
            f.write("- No paper/abstract evidence references were used for claim support.\n")

        f.write("\n## Evidence Quality Breakdown\n\n")
        sections = [
            ("Direct sample-specific evidence", "direct_sample"),
            ("Related/contextual evidence", "related_context"),
            ("General background evidence", "general_context"),
            ("Claim-support context-only / risk-only evidence", "context_or_risk_only"),
            ("Rejected or downgraded evidence", "weak_context"),
            ("Rejected as not relevant", "not_relevant"),
            ("Claim-support rejected/downgraded evidence", "claim_support_rejected"),
        ]
        for title, key in sections:
            if key == "context_or_risk_only":
                routes = {
                    "supports_context_only",
                    "supports_risk_penalty_not_priority",
                    "supports_manual_review_decision",
                    "supports_external_context_not_score_field",
                    "external_host_context_only",
                }
                items = [
                    item
                    for bucket in ["direct_sample", "related_context", "general_context", "weak_context", "claim_support_rejected"]
                    for item in quality_summary.get(bucket, [])
                    if item.get("claim_support_quality") == "risk_context" or item.get("paper_json_route") in routes
                ]
            else:
                items = quality_summary.get(key, [])
            f.write(f"### {title}\n\n")
            if not items:
                f.write("- None.\n\n")
                continue

            for item in items[:STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS]:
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
            if len(items) > STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS:
                f.write(f"- ... {len(items) - STANDARD_MARKDOWN_MAX_EVIDENCE_ROWS} more omitted from Markdown; full rows remain in backend JSON.\n")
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

                for m in missing[:STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM]:
                    f.write(f"- Missing: {m}\n")
                if len(missing) > STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM:
                    f.write(
                        f"- Missing: {len(missing) - STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM} more item(s) omitted from Markdown; full list remains in backend JSON.\n"
                    )

                for c in cautions[:STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM]:
                    f.write(f"- Caution: {c}\n")
                if len(cautions) > STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM:
                    f.write(
                        f"- Caution: {len(cautions) - STANDARD_MARKDOWN_MAX_MISSING_ROWS_PER_CLAIM} more item(s) omitted from Markdown; full list remains in backend JSON.\n"
                    )

                f.write("\n")

        if not any_items:
            f.write("- No major missing evidence or cautions listed.\n")


# ============================================================
# Main runner
# ============================================================

def run_audit(
    score_file: Path,
    include_manual_papers=True,
    use_rag=False,
    use_llm_judge=False,
    llm_judge_model=None,
    llm_timeout=None,
    verify_metadata_online=False,
    refresh_llm_judge_cache=False,
    no_llm_judge_cache=False,
    judge_finalists_only=False,
    allow_non_finalist_llm_debug_judging=False,
    audit_mode="full",
    affected_claim_ids=None,
    rag_context_path=None,
    rag_claim_ids=None,
    reuse_llm_run_service=False,
    candidate_identity=None,
):
    ensure_dirs()
    audit_mode = audit_mode or "full"
    affected_claim_ids = set(affected_claim_ids or [])
    sub_timers = {
        "load_score_seconds": 0.0,
        "load_evidence_seconds": 0.0,
        "parse_evidence_seconds": 0.0,
        "evidence_index_seconds": 0.0,
        "rag_seconds": 0.0,
        "deterministic_checks_seconds": 0.0,
        "evidence_request_generation_seconds": 0.0,
        "llm_cache_lookup_seconds": 0.0,
        "llm_live_seconds": 0.0,
        "markdown_render_seconds": 0.0,
        "json_write_seconds": 0.0,
    }

    global LLM_JUDGE_ENABLED, LLM_JUDGE_MODEL, LLM_JUDGE_TIMEOUT_SECONDS, VERIFY_METADATA_ONLINE
    global LLM_JUDGE_FINALISTS_ONLY, LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG
    global LLM_JUDGE_CACHE_ENABLED, LLM_JUDGE_REFRESH_CACHE
    LLM_JUDGE_ENABLED = bool(use_llm_judge) and audit_mode != "plan_only"
    LLM_JUDGE_FINALISTS_ONLY = bool(judge_finalists_only)
    LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG = bool(allow_non_finalist_llm_debug_judging)
    LLM_JUDGE_CACHE_ENABLED = not bool(no_llm_judge_cache)
    LLM_JUDGE_REFRESH_CACHE = bool(refresh_llm_judge_cache)
    if not reuse_llm_run_service:
        reset_llm_run_resource_state()
    llm_counter_start = llm_judge_counter_snapshot()
    llm_screen_event_start = len(LLM_JUDGE_EVENTS)
    llm_attempt_event_start = len(LLM_JUDGE_ATTEMPT_EVENTS)
    VERIFY_METADATA_ONLINE = bool(verify_metadata_online)
    if llm_judge_model:
        LLM_JUDGE_MODEL = llm_judge_model
    if llm_timeout is not None:
        LLM_JUDGE_TIMEOUT_SECONDS = max(1.0, float(llm_timeout))

    load_score_start = time.time()
    with open(score_file, "r", encoding="utf-8") as f:
        score_json = json.load(f)
    if candidate_identity:
        score_json["_scientific_candidate_identity"] = dict(candidate_identity)
    sub_timers["load_score_seconds"] = round(time.time() - load_score_start, 3)

    sample = score_json.get("sample", score_file.stem.replace("_score", ""))
    sample_safe = safe_filename(sample)
    auto_evidence_dir = resolve_auto_evidence_dir(sample)

    supporting_start = time.time()
    supporting_files = find_supporting_report_files(score_file, sample)
    summary_text = read_text_file(supporting_files["summary_txt"])
    functions_text = read_text_file(supporting_files["functions_file"])
    sub_timers["load_evidence_seconds"] = round(
        sub_timers["load_evidence_seconds"] + (time.time() - supporting_start),
        3,
    )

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

    claim_spec_contract = claim_spec.extract_material_claim_specs(score_json)
    claims = extract_claims_from_score(score_json)
    if affected_claim_ids:
        claims = [claim for claim in claims if claim.get("claim_id") in affected_claim_ids]
    # ``None`` means a standalone audit chose ad-hoc RAG.  An explicit empty
    # list comes from the pipeline execution plan and means no consumer was
    # scheduled, even when no global context file was needed.
    scheduled_rag_claim_ids = scheduled_rag_claim_ids_for_audit(claims, rag_claim_ids)
    rag_execution = {
        "rag_requested": bool(use_rag),
        "rag_enabled": bool(use_rag),
        "rag_execution_required": bool(use_rag and scheduled_rag_claim_ids),
        "rag_executed": False,
        "rag_consuming_stages": ["therapeutic_evidence_retrieval"] if scheduled_rag_claim_ids else [],
        "rag_skip_reason": None,
        "rag_context_path": str(rag_context_path) if rag_context_path else None,
        "rag_screened_out_chunks": 0,
    }

    if audit_mode == "plan_only":
        deterministic_start = time.time()
        claim_results = [
            judge_claim_deterministically(claim, internal_warnings, [])
            for claim in claims
        ]
        sub_timers["deterministic_checks_seconds"] = round(time.time() - deterministic_start, 3)
        request_start = time.time()
        missing_requests_path, missing_requests_payload = write_missing_evidence_requests(
            sample,
            score_file,
            claim_results,
        )
        sub_timers["evidence_request_generation_seconds"] = round(time.time() - request_start, 3)
        backend_payload = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "audit_mode": "plan_only",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "phage_id": sample,
            "input_files": {
                "score_file": str(score_file),
                "summary_txt_file": str(supporting_files["summary_txt"]) if supporting_files["summary_txt"] else None,
                "functions_file": str(supporting_files["functions_file"]) if supporting_files["functions_file"] else None,
            },
            "claim_audits": claim_results,
            "claim_spec_contract": claim_spec_contract,
            "performance_counters": {
                "llm_judge": llm_judge_counter_delta(llm_counter_start),
                "llm_judge_events": list(LLM_JUDGE_EVENTS[llm_screen_event_start:]),
                "llm_judge_attempt_events": list(LLM_JUDGE_ATTEMPT_EVENTS[llm_attempt_event_start:]),
                "audit_subtimers": dict(sub_timers),
            },
            "iterative_evidence_requests": missing_requests_payload,
            "iterative_audit": {
                "request_file": str(missing_requests_path),
                "open_request_count": len(missing_requests_payload.get("requests", [])),
                "high_priority_open_request_count": sum(
                    1 for request in missing_requests_payload.get("requests", [])
                    if request.get("priority") == "high"
                ),
            },
            "backend_notes": {
                "plan_only": (
                    "Cheap evidence-gap planning mode: no paper fetch, no LLM judge, "
                    "no RAG embeddings, no markdown report, and no full source-level validation."
                )
            },
        }
        out_json = OUTPUTS_DIR / f"{sample_safe}_plan_only_audit_backend.json"
        write_start = time.time()
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(backend_payload, f, indent=2, ensure_ascii=False)
        sub_timers["json_write_seconds"] = round(time.time() - write_start, 3)
        backend_payload["performance_counters"]["audit_subtimers"] = dict(sub_timers)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(backend_payload, f, indent=2, ensure_ascii=False)
        print(f"Plan-only evidence requests: {missing_requests_path}")
        print(f"Plan-only backend: {out_json}")
        return backend_payload

    index_start = time.time()
    chunks, evidence_index_metadata = load_or_build_evidence_index(
        sample=sample,
        score_file=score_file,
        auto_evidence_dir=auto_evidence_dir,
        include_manual_papers=include_manual_papers,
    )
    index_elapsed = time.time() - index_start
    sub_timers["evidence_index_seconds"] = round(index_elapsed, 3)
    sub_timers["parse_evidence_seconds"] = round(index_elapsed if evidence_index_metadata.get("status") == "rebuilt" else 0.0, 3)
    sub_timers["load_evidence_seconds"] = round(
        sub_timers["load_evidence_seconds"] + (0.0 if evidence_index_metadata.get("status") == "rebuilt" else index_elapsed),
        3,
    )

    # Speed rule:
    # If the phage already has hard therapeutic red flags, do not waste time embedding papers
    # for therapeutic readiness. Pipeline evidence is enough to flag it.
    hard_therapeutic_redflag = bool(
        {"temperate_phage_risk", "safety_red_flag"} & warning_types
    )

    rag_started = time.time()
    rag_chunks = chunks
    rag_query_vectors = {}
    if use_rag and scheduled_rag_claim_ids and not hard_therapeutic_redflag and rag_context_path:
        prepared = load_global_rag_context_for_sample(rag_context_path, sample)
        if prepared is None:
            raise RuntimeError(f"Global RAG context has no scheduled candidate slice for {sample}")
        rag_chunks = prepared["chunks"]
        matrix = prepared["matrix"]
        rag_query_vectors = prepared.get("query_vectors") or {}
        rag_execution["rag_executed"] = bool(matrix is not None)
    elif use_rag and scheduled_rag_claim_ids and not hard_therapeutic_redflag:
        standalone_screening = [rag_embedding_eligibility(chunk, sample) for chunk in chunks]
        rag_chunks = [
            chunk for chunk, eligibility in zip(chunks, standalone_screening)
            if eligibility["eligible"]
        ]
        rag_execution["rag_screened_out_chunks"] = len(chunks) - len(rag_chunks)
        matrix = build_or_load_index(
            rag_chunks,
            auto_evidence_dir=auto_evidence_dir,
            include_manual_papers=include_manual_papers
        )
        rag_execution["rag_executed"] = bool(matrix is not None)
    else:
        if hard_therapeutic_redflag:
            print("Hard therapeutic red flag detected. Skipping embedding/RAG step for speed.")
            rag_execution["rag_skip_reason"] = "hard_therapeutic_redflag"
        elif use_rag and not scheduled_rag_claim_ids:
            print("No scheduled RAG-consuming stage. Skipping embedding/RAG step for speed.")
            rag_execution["rag_skip_reason"] = "no_rag_consuming_stage_scheduled"
        else:
            print("RAG disabled by default. Using deterministic paper-vs-JSON consistency checks.")
            rag_execution["rag_skip_reason"] = "not_requested"
        matrix = None
    sub_timers["rag_seconds"] = round(time.time() - rag_started, 3)

    if LLM_JUDGE_ENABLED:
        print(f"LLM Paper-vs-JSON judge enabled with model: {LLM_JUDGE_MODEL}")
        print(
            "LLM judge cache: "
            f"enabled={LLM_JUDGE_CACHE_ENABLED}, refresh={LLM_JUDGE_REFRESH_CACHE}, "
            f"timeout={LLM_JUDGE_TIMEOUT_SECONDS}s"
        )
    else:
        print("LLM Paper-vs-JSON judge disabled. Deterministic routing remains the default.")

    claim_results = []

    deterministic_start = time.time()
    for claim in claims:
        print(f"\nJudging claim: {claim['claim_id']}")

        # For speed and reliability, claim-level paper-vs-JSON consistency uses
        # deterministic keyword matching over loaded abstracts/PDF chunks.
        # Optional RAG retrieval is only used to narrow therapeutic evidence when enabled.
        if (
            claim["claim_type"] == "therapeutic_interpretation"
            and claim.get("claim_id") in scheduled_rag_claim_ids
            and matrix is not None
        ):
            evidence = retrieve_evidence(
                claim["claim"],
                rag_chunks,
                matrix,
                top_k=TOP_K,
                query_vector=rag_query_vectors.get(claim.get("claim_id")),
            )
        else:
            evidence = chunks

        judged = judge_claim_deterministically(claim, internal_warnings, evidence)
        claim_results.append(judged)
    deterministic_elapsed = time.time() - deterministic_start
    audit_llm_counters = llm_judge_counter_delta(llm_counter_start)
    llm_live_elapsed = float(audit_llm_counters.get("llm_judge_seconds", 0.0) or 0.0)
    llm_cache_lookup_elapsed = float(audit_llm_counters.get("llm_judge_cache_lookup_seconds", 0.0) or 0.0)
    sub_timers["deterministic_checks_seconds"] = round(
        max(0.0, deterministic_elapsed - llm_live_elapsed - llm_cache_lookup_elapsed),
        3,
    )

    score_audit = audit_score_reliability(
        score_json,
        chunks,
        claim_results,
        llm_counters=audit_llm_counters,
    )
    validation_profile = calculate_validation_profile(claim_results, internal_warnings, chunks)
    classification = classify_validated_priority(score_json, validation_profile, internal_warnings)
    refs = collect_evidence_references(claim_results)
    request_start = time.time()
    missing_requests_path, missing_requests_payload = write_missing_evidence_requests(
        sample,
        score_file,
        claim_results,
    )
    sub_timers["evidence_request_generation_seconds"] = round(time.time() - request_start, 3)
    sub_timers["llm_live_seconds"] = audit_llm_counters.get("llm_judge_seconds", 0.0)
    sub_timers["llm_cache_lookup_seconds"] = audit_llm_counters.get("llm_judge_cache_lookup_seconds", 0.0)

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

    candidate_evidence_signature = build_candidate_evidence_signature(sample, refs, score_audit)
    description = generate_short_description(
        sample=sample,
        score_json=score_json,
        validation_profile=validation_profile,
        classification=classification,
        warnings=internal_warnings,
        refs=refs,
        score_audit=score_audit,
        candidate_evidence_signature=candidate_evidence_signature,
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
            "llm_judge_requested": bool(use_llm_judge),
            "judge_finalists_only_requested": LLM_JUDGE_FINALISTS_ONLY,
            "allow_non_finalist_llm_debug_judging": LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG,
            "llm_judge_model": LLM_JUDGE_MODEL if LLM_JUDGE_ENABLED else None,
            "llm_judge_cache_enabled": LLM_JUDGE_CACHE_ENABLED if LLM_JUDGE_ENABLED else None,
            "llm_judge_cache_dir": str(LLM_JUDGE_CACHE_DIR) if LLM_JUDGE_ENABLED and LLM_JUDGE_CACHE_ENABLED else None,
            "llm_judge_prompt_version": LLM_JUDGE_PROMPT_VERSION if LLM_JUDGE_ENABLED else None,
            "llm_judge_timeout_seconds": LLM_JUDGE_TIMEOUT_SECONDS if LLM_JUDGE_ENABLED else None,
            "llm_judge_max_candidates_global": LLM_JUDGE_MAX_CANDIDATES if LLM_JUDGE_ENABLED else None,
            "llm_judge_max_candidates_by_claim_type": dict(LLM_JUDGE_MAX_CANDIDATES_BY_CLAIM_TYPE) if LLM_JUDGE_ENABLED else None,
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
            "candidate_evidence_signature": candidate_evidence_signature,
            "evidence_policy_version": evidence_policy.POLICY_VERSION,
            "important_rule": (
                "Pipeline confidence, literature confidence, and therapeutic readiness are separate. "
                "A complete genome is not the same as a therapeutically validated phage."
            )
        },

        "score_audit": score_audit,
        "score_reliability": score_audit.get("score_reliability", {}),
        "evidence_layers": {
            "pipeline_score_evidence": {
                "source": str(score_file),
                "uses": [
                    "raw marker presence/absence",
                    "score arithmetic",
                    "safety penalties",
                    "genome quality",
                    "annotation confidence",
                    "host metadata status",
                ],
            },
            "direct_literature_evidence": {
                "source": "papers_auto/archive, papers, abstracts, full texts",
                "uses": [
                    "sample-specific biology",
                    "host range",
                    "killing assays",
                    "therapeutic studies",
                    "known contradictions",
                ],
            },
            "reference_rule_evidence": {
                "source": "reviews, guidelines, general phage safety literature",
                "uses": [
                    "why safety markers matter",
                    "what therapeutic-readiness evidence requires",
                ],
            },
        },

        "classification": classification,
        "internal_consistency_warnings": internal_warnings,
        "claim_audits": claim_results,
        "claim_spec_contract": claim_spec_contract,
        "performance_counters": {
            "llm_judge": audit_llm_counters,
            "llm_judge_events": list(LLM_JUDGE_EVENTS[llm_screen_event_start:]),
            "llm_judge_attempt_events": list(LLM_JUDGE_ATTEMPT_EVENTS[llm_attempt_event_start:]),
            "audit_subtimers": dict(sub_timers),
            "rag_execution": rag_execution,
        },
        "iterative_evidence_requests": missing_requests_payload,
        "iterative_audit": {
            "request_file": str(missing_requests_path),
            "open_request_count": len(missing_requests_payload.get("requests", [])),
            "high_priority_open_request_count": sum(
                1 for request in missing_requests_payload.get("requests", [])
                if request.get("priority") == "high"
            ),
            "persistent_missing_claims": [
                request.get("claim_id")
                for request in missing_requests_payload.get("requests", [])
                if request.get("status") == "persistent_missing"
            ],
        },

        "human_readable": {
            "text_description": description
        },

        "debug_context": {
            "report_context": report_context,
            "hard_therapeutic_redflag": hard_therapeutic_redflag,
            "llm_judge_enabled": LLM_JUDGE_ENABLED,
            "llm_judge_requested": bool(use_llm_judge),
            "judge_finalists_only_requested": LLM_JUDGE_FINALISTS_ONLY,
            "allow_non_finalist_llm_debug_judging": LLM_JUDGE_ALLOW_NON_FINALIST_DEBUG,
            "llm_judge_model": LLM_JUDGE_MODEL if LLM_JUDGE_ENABLED else None,
            "llm_judge_timeout_seconds": LLM_JUDGE_TIMEOUT_SECONDS if LLM_JUDGE_ENABLED else None,
            "llm_judge_counters": audit_llm_counters,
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

    write_start = time.time()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(backend_payload, f, indent=2, ensure_ascii=False)
    sub_timers["json_write_seconds"] = round(time.time() - write_start, 3)

    markdown_start = time.time()
    write_markdown_report(out_md, backend_payload)
    sub_timers["markdown_render_seconds"] = round(time.time() - markdown_start, 3)
    backend_payload["performance_counters"]["audit_subtimers"] = dict(sub_timers)
    write_start = time.time()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(backend_payload, f, indent=2, ensure_ascii=False)
    sub_timers["json_write_seconds"] = round(
        sub_timers["json_write_seconds"] + (time.time() - write_start),
        3,
    )

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(description)

    print("\nSaved outputs:")
    print(out_json)
    print(out_md)
    print(out_txt)
    return backend_payload


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run phage evidence audit.")
    parser.add_argument("score_file", help="Path to score.json")

    parser.add_argument("--embed-model", default=EMBED_MODEL, help=f"Ollama embedding model for --use-rag. Default: {EMBED_MODEL}.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"Number of retrieved chunks for RAG therapeutic review. Default: {TOP_K}.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild cached evidence chunks/embeddings instead of reusing cache files.")
    parser.add_argument("--incremental-cache", action="store_true", default=True, help="Prefer unchanged evidence chunk/cache reuse when safe. Default: enabled.")
    parser.add_argument("--force-full-cache-rebuild", action="store_true", help="Force a full chunk/embedding cache rebuild.")
    parser.add_argument("--ignore-manual-papers", action="store_true", help="Audit only papers_auto evidence; exclude manual PDFs/text files under papers/.")
    parser.add_argument("--use-rag", action="store_true", help="Use Ollama embeddings/RAG for therapeutic evidence retrieval. Off by default for speed.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Use optional local Ollama Paper-vs-JSON route judge after deterministic routing. Off by default.")
    parser.add_argument("--llm-judge-model", default=LLM_JUDGE_MODEL, help="Local Ollama model name for --use-llm-judge.")
    parser.add_argument("--llm-timeout", type=float, default=LLM_JUDGE_TIMEOUT_SECONDS, help=f"Seconds before an optional LLM judge call times out. Default: {LLM_JUDGE_TIMEOUT_SECONDS}.")
    parser.add_argument("--llm-judge-max-candidates", type=int, default=None, help="Global fallback maximum evidence items per claim to send to the optional LLM judge.")
    parser.add_argument("--llm-judge-max-candidates-safety", type=int, default=None, help="Maximum LLM candidates for safety claims. Default: 0.")
    parser.add_argument("--llm-judge-max-candidates-pipeline", type=int, default=None, help="Maximum LLM candidates for raw pipeline claims. Default: 0.")
    parser.add_argument("--llm-judge-max-candidates-host", type=int, default=None, help="Maximum LLM candidates for host-evidence claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-therapy", type=int, default=None, help="Maximum LLM candidates for therapeutic-readiness claims. Default: 3.")
    parser.add_argument("--llm-judge-max-candidates-ranking", type=int, default=None, help="Maximum LLM candidates for ranking tie-break claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-contradiction", type=int, default=None, help="Maximum LLM candidates for contradiction candidates. Default: 3.")
    parser.add_argument("--refresh-llm-judge-cache", action="store_true", help="Refresh exact-match LLM judge cache entries instead of reusing them.")
    parser.add_argument("--no-llm-judge-cache", action="store_true", help="Disable exact-match LLM judge cache for this run.")
    parser.add_argument("--verify-metadata-online", action="store_true", help="Reserved optional metadata verification flag. Current default audit remains deterministic/offline.")

    args = parser.parse_args()

    EMBED_MODEL = args.embed_model
    TOP_K = args.top_k
    INCREMENTAL_CACHE = bool(args.incremental_cache)
    FORCE_FULL_CACHE_REBUILD = bool(args.force_full_cache_rebuild)
    REBUILD_CACHE = args.rebuild_cache or args.force_full_cache_rebuild
    configure_llm_judge_candidate_limits(
        global_limit=args.llm_judge_max_candidates,
        safety=args.llm_judge_max_candidates_safety,
        pipeline=args.llm_judge_max_candidates_pipeline,
        host=args.llm_judge_max_candidates_host,
        therapy=args.llm_judge_max_candidates_therapy,
        ranking=args.llm_judge_max_candidates_ranking,
        contradiction=args.llm_judge_max_candidates_contradiction,
    )

    run_audit(
        Path(args.score_file),
        include_manual_papers=not args.ignore_manual_papers,
        use_rag=args.use_rag,
        use_llm_judge=args.use_llm_judge,
        llm_judge_model=args.llm_judge_model,
        llm_timeout=args.llm_timeout,
        verify_metadata_online=args.verify_metadata_online,
        refresh_llm_judge_cache=args.refresh_llm_judge_cache,
        no_llm_judge_cache=args.no_llm_judge_cache,
    )
