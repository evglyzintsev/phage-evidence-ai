import hashlib
import json
import re
from pathlib import Path


REGISTRY_VERSION = "2026-07-07.paper-registry-v1"


def safe_filename(text: str, max_len: int = 140) -> str:
    text = text or "untitled"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:max_len].strip("_")


def normalize_identifier(prefix: str, value: str) -> str | None:
    if not value:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return f"{prefix}_{safe_filename(cleaned.lower())}"


def canonical_paper_id(record: dict) -> str:
    for prefix, field in (("pmcid", "pmcid"), ("pmid", "pmid"), ("doi", "doi")):
        identifier = normalize_identifier(prefix, record.get(field))
        if identifier:
            return identifier
    title = " ".join(str(record.get("title") or "").lower().split())
    if title:
        digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:24]
        return f"title_{digest}"
    return "unknown_" + hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def ensure_registry_dirs(base_dir: Path):
    base_dir.mkdir(parents=True, exist_ok=True)
    for name in ("records", "abstracts", "fulltexts"):
        (base_dir / name).mkdir(parents=True, exist_ok=True)


def registry_paths(base_dir: Path, paper_id: str) -> dict:
    ensure_registry_dirs(base_dir)
    safe_id = safe_filename(paper_id)
    return {
        "index": base_dir / "index.json",
        "record": base_dir / "records" / f"{safe_id}.json",
        "abstract": base_dir / "abstracts" / f"{safe_id}.txt",
        "fulltext": base_dir / "fulltexts" / f"{safe_id}.txt",
    }


def load_index(base_dir: Path) -> dict:
    path = base_dir / "index.json"
    if not path.exists():
        return {"registry_version": REGISTRY_VERSION, "papers": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"registry_version": REGISTRY_VERSION, "papers": {}}


def write_index(base_dir: Path, index: dict):
    ensure_registry_dirs(base_dir)
    payload = {
        "registry_version": REGISTRY_VERSION,
        "papers": index.get("papers", {}),
    }
    (base_dir / "index.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_record(base_dir: Path, paper_id: str) -> dict | None:
    path = registry_paths(base_dir, paper_id)["record"]
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def store_record(base_dir: Path, record: dict, abstract_text: str = None, fulltext_text: str = None) -> dict:
    paper_id = canonical_paper_id(record)
    paths = registry_paths(base_dir, paper_id)
    payload = {
        "registry_version": REGISTRY_VERSION,
        "paper_id": paper_id,
        "record": record,
        "abstract_path": str(paths["abstract"]) if abstract_text else None,
        "fulltext_path": str(paths["fulltext"]) if fulltext_text else None,
    }
    paths["record"].write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if abstract_text:
        paths["abstract"].write_text(abstract_text, encoding="utf-8")
    if fulltext_text:
        paths["fulltext"].write_text(fulltext_text, encoding="utf-8")

    index = load_index(base_dir)
    index.setdefault("papers", {})[paper_id] = {
        "record": str(paths["record"]),
        "abstract": str(paths["abstract"]) if abstract_text else None,
        "fulltext": str(paths["fulltext"]) if fulltext_text else None,
        "title": record.get("title"),
        "doi": record.get("doi"),
        "pmid": record.get("pmid"),
        "pmcid": record.get("pmcid"),
    }
    write_index(base_dir, index)
    return payload
