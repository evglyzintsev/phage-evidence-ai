import argparse
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import evidence_audit
import fetch_papers


# Project root = parent of scripts/, so any checkout location works.
BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"
AUTO_CURRENT_DIR = BASE_DIR / "papers_auto" / "current"
AUTO_ARCHIVE_DIR = BASE_DIR / "papers_auto" / "archive"


def safe_filename(name: str):
    return evidence_audit.safe_filename(name)


def load_score(score_file: Path):
    with open(score_file, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_from_score(score_file: Path):
    score_json = load_score(score_file)
    return score_json.get("sample", score_file.stem.replace("_score", ""))


def auto_evidence_exists(sample: str):
    sample_safe = safe_filename(sample)
    archive_metadata = AUTO_ARCHIVE_DIR / sample_safe / "metadata.json"
    current_metadata = AUTO_CURRENT_DIR / "metadata.json"
    if archive_metadata.exists():
        return True
    if current_metadata.exists():
        try:
            data = json.loads(current_metadata.read_text(encoding="utf-8"))
            return data.get("sample") == sample
        except Exception:
            return False
    return False


def prepare_current_evidence(sample: str):
    sample_safe = safe_filename(sample)
    archive_dir = AUTO_ARCHIVE_DIR / sample_safe
    current_metadata = AUTO_CURRENT_DIR / "metadata.json"

    if current_metadata.exists():
        try:
            data = json.loads(current_metadata.read_text(encoding="utf-8"))
            if data.get("sample") == sample:
                return
        except Exception:
            pass

    if not archive_dir.exists():
        return

    if AUTO_CURRENT_DIR.exists():
        shutil.rmtree(AUTO_CURRENT_DIR)
    shutil.copytree(archive_dir, AUTO_CURRENT_DIR)


def request_file_for_sample(sample: str):
    return OUTPUTS_DIR / f"{safe_filename(sample)}_missing_evidence_requests.json"


def backend_file_for_sample(sample: str):
    return OUTPUTS_DIR / f"{safe_filename(sample)}_evidence_audit_backend.json"


def markdown_file_for_sample(sample: str):
    return OUTPUTS_DIR / f"{safe_filename(sample)}_evidence_audit.md"


def load_requests(sample: str):
    path = request_file_for_sample(sample)
    if not path.exists():
        return {"sample": sample, "requests": []}
    return json.loads(path.read_text(encoding="utf-8"))


def high_priority_requests(request_payload):
    return [
        request for request in request_payload.get("requests", [])
        if request.get("priority") == "high" and request.get("status", "open") in {"open", "persistent_missing"}
    ]


def write_filtered_query_plan(sample: str, iteration: int, requests):
    path = OUTPUTS_DIR / f"{safe_filename(sample)}_missing_evidence_requests_iter{iteration}.json"
    payload = {
        "sample": sample,
        "iteration": iteration,
        "requests": requests,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_state(sample: str, state: dict):
    path = OUTPUTS_DIR / f"{safe_filename(sample)}_iterative_audit_state.json"
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def apply_state_to_outputs(sample: str, state: dict):
    backend_path = backend_file_for_sample(sample)
    md_path = markdown_file_for_sample(sample)
    persistent = set(state.get("persistent_missing_claims", []))

    if backend_path.exists():
        backend = json.loads(backend_path.read_text(encoding="utf-8"))
        backend["iterative_audit"] = {
            **backend.get("iterative_audit", {}),
            **state,
        }
        for request in backend.get("iterative_evidence_requests", {}).get("requests", []):
            if request.get("claim_id") in persistent:
                request["status"] = "persistent_missing"
        for claim in backend.get("claim_audits", []):
            if claim.get("claim_id") in persistent:
                claim.setdefault("cautions", []).append("persistent_missing_evidence")
                claim.setdefault("missing_evidence", []).append("persistent_missing_evidence")
        backend_path.write_text(json.dumps(backend, indent=2, ensure_ascii=False), encoding="utf-8")

    if md_path.exists() and persistent:
        with open(md_path, "a", encoding="utf-8") as f:
            f.write("\n## Iterative Final Report\n\n")
            f.write(f"- Stop reason: {state.get('stop_reason')}\n")
            for claim_id in sorted(persistent):
                f.write(f"- **{claim_id}**: persistent_missing_evidence after iterative targeted fetch/audit.\n")


def run_audit_once(score_file: Path, args):
    evidence_audit.REBUILD_CACHE = bool(getattr(args, "rebuild_cache", False) or getattr(args, "force_full_cache_rebuild", False))
    evidence_audit.INCREMENTAL_CACHE = bool(getattr(args, "incremental_cache", True))
    evidence_audit.FORCE_FULL_CACHE_REBUILD = bool(getattr(args, "force_full_cache_rebuild", False))
    evidence_audit.configure_llm_judge_candidate_limits(
        global_limit=getattr(args, "llm_judge_max_candidates", None),
        safety=getattr(args, "llm_judge_max_candidates_safety", None),
        pipeline=getattr(args, "llm_judge_max_candidates_pipeline", None),
        host=getattr(args, "llm_judge_max_candidates_host", None),
        therapy=getattr(args, "llm_judge_max_candidates_therapy", None),
        ranking=getattr(args, "llm_judge_max_candidates_ranking", None),
        contradiction=getattr(args, "llm_judge_max_candidates_contradiction", None),
    )
    evidence_audit.run_audit(
        score_file,
        include_manual_papers=not args.ignore_manual_papers,
        use_rag=args.use_rag,
        use_llm_judge=args.use_llm_judge,
        llm_judge_model=args.llm_judge_model,
        verify_metadata_online=args.verify_metadata_online,
        refresh_llm_judge_cache=getattr(args, "refresh_llm_judge_cache", False),
        no_llm_judge_cache=getattr(args, "no_llm_judge_cache", False),
    )


def run_iterative_audit(score_file: Path, args):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sample = sample_from_score(score_file)

    state = {
        "sample": sample,
        "score_file": str(score_file),
        "iterations_run": 0,
        "new_records_per_iteration": [],
        "claims_reaudited": [],
        "unresolved_requests": [],
        "persistent_missing_claims": [],
        "stop_reason": None,
    }

    if args.refetch or not auto_evidence_exists(sample):
        fetch_papers.fetch_for_score(
            score_file=score_file,
            max_results_per_query=args.max_results_per_query,
            reset=True,
            top_missing=args.top_missing,
            refresh_literature_cache=getattr(args, "refresh_literature_cache", False),
            no_literature_cache=getattr(args, "no_literature_cache", False),
        )
    else:
        prepare_current_evidence(sample)

    run_audit_once(score_file, args)

    previous_request_ids = None
    for iteration in range(1, args.max_iterations + 1):
        request_payload = load_requests(sample)
        high_requests = high_priority_requests(request_payload)
        state["unresolved_requests"] = high_requests

        if not high_requests:
            state["stop_reason"] = "no_high_priority_missing_evidence"
            break

        request_ids = sorted(request.get("claim_id") for request in high_requests)
        if previous_request_ids == request_ids:
            state["stop_reason"] = "confidence_reliability_stopped_changing"
            break
        previous_request_ids = request_ids

        query_plan = write_filtered_query_plan(sample, iteration, high_requests)
        summary = fetch_papers.fetch_for_score(
            score_file=score_file,
            max_results_per_query=args.max_results_per_query,
            reset=False,
            top_missing=args.top_missing,
            query_plan=query_plan,
            targeted_only=True,
            max_queries_per_claim=args.max_queries_per_claim,
            refresh_literature_cache=getattr(args, "refresh_literature_cache", False),
            no_literature_cache=getattr(args, "no_literature_cache", False),
        )
        new_records = summary.get("accepted_count", 0)
        state["iterations_run"] = iteration
        state["new_records_per_iteration"].append({
            "iteration": iteration,
            "accepted_records": new_records,
            "query_plan": str(query_plan),
        })
        state["claims_reaudited"] = sorted(set(request_ids))

        if new_records <= 0:
            state["stop_reason"] = "no_new_evidence"
            break

        run_audit_once(score_file, args)

    if state["stop_reason"] is None:
        state["stop_reason"] = "max_iterations_reached"

    final_requests = high_priority_requests(load_requests(sample))
    if state["stop_reason"] in {"max_iterations_reached", "no_new_evidence", "confidence_reliability_stopped_changing"}:
        state["persistent_missing_claims"] = sorted(
            request.get("claim_id") for request in final_requests if request.get("claim_id")
        )
        state["unresolved_requests"] = final_requests

    state_path = write_state(sample, state)
    apply_state_to_outputs(sample, state)
    print(f"Saved iterative state: {state_path}")
    print(f"Stop reason: {state['stop_reason']}")
    return state


def parse_args():
    parser = argparse.ArgumentParser(description="Run iterative fetch-audit-fetch evidence auditing.")
    parser.add_argument("score_file", help="Path to score.json")
    parser.add_argument("--max-iterations", type=int, default=2, help="Maximum targeted fetch/audit loops after the initial audit. Default: 2.")
    parser.add_argument("--max-queries-per-claim", type=int, default=5, help="Maximum suggested targeted queries to run for each unresolved claim. Default: 5.")
    parser.add_argument("--max-results-per-query", type=int, default=8, help="Maximum Europe PMC/PubMed results to inspect per targeted query. Default: 8.")
    parser.add_argument("--top-missing", type=int, default=5, help="Maximum PDF-required records to put in the actionable top CSV during fetches. Default: 5.")
    parser.add_argument("--refetch", action="store_true", help="Run a fresh broad fetch before the initial audit even if archived auto evidence exists.")
    parser.add_argument("--ignore-manual-papers", action="store_true", help="Audit only papers_auto evidence; exclude manual PDFs/text files under papers/.")
    parser.add_argument("--use-rag", action="store_true", help="Enable Ollama embedding/RAG during each audit pass. Off by default for speed.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Enable optional local Ollama paper-vs-JSON judge during each audit pass.")
    parser.add_argument("--llm-judge-model", default=evidence_audit.LLM_JUDGE_MODEL, help=f"Local Ollama model for --use-llm-judge. Default: {evidence_audit.LLM_JUDGE_MODEL}.")
    parser.add_argument("--llm-judge-max-candidates", type=int, default=None, help="Global fallback maximum evidence items per claim to send to the optional LLM judge.")
    parser.add_argument("--llm-judge-max-candidates-safety", type=int, default=None, help="Maximum LLM candidates for safety claims. Default: 0.")
    parser.add_argument("--llm-judge-max-candidates-pipeline", type=int, default=None, help="Maximum LLM candidates for raw pipeline claims. Default: 0.")
    parser.add_argument("--llm-judge-max-candidates-host", type=int, default=None, help="Maximum LLM candidates for host-evidence claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-therapy", type=int, default=None, help="Maximum LLM candidates for therapeutic-readiness claims. Default: 3.")
    parser.add_argument("--llm-judge-max-candidates-ranking", type=int, default=None, help="Maximum LLM candidates for ranking tie-break claims. Default: 2.")
    parser.add_argument("--llm-judge-max-candidates-contradiction", type=int, default=None, help="Maximum LLM candidates for contradiction candidates. Default: 3.")
    parser.add_argument("--refresh-llm-judge-cache", action="store_true", help="Refresh exact-match LLM judge cache entries.")
    parser.add_argument("--no-llm-judge-cache", action="store_true", help="Disable exact-match LLM judge cache.")
    parser.add_argument("--refresh-literature-cache", action="store_true", help="Refresh cached PubMed/Europe PMC query results.")
    parser.add_argument("--no-literature-cache", action="store_true", help="Disable PubMed/Europe PMC search-result cache.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild cached evidence chunks/embeddings during audit.")
    parser.add_argument("--incremental-cache", action="store_true", default=True, help="Prefer unchanged evidence chunk/cache reuse when safe. Default: enabled.")
    parser.add_argument("--force-full-cache-rebuild", action="store_true", help="Force a full chunk/embedding cache rebuild.")
    parser.add_argument("--verify-metadata-online", action="store_true", help="Reserved flag; current audit uses deterministic local metadata checks only.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_iterative_audit(Path(cli_args.score_file), cli_args)
