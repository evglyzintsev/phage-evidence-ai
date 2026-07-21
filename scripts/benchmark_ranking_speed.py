#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_DIR = ROOT / "outputs"


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def rate(numerator, denominator):
    return round(float(numerator) / denominator, 3) if denominator else 0.0


def slowest_stage(timing_rows):
    if not timing_rows:
        return {"stage": None, "seconds": 0.0}
    row = max(timing_rows, key=lambda item: float(item.get("seconds") or 0.0))
    return {
        "stage": row.get("stage"),
        "sample": row.get("sample"),
        "seconds": round(float(row.get("seconds") or 0.0), 3),
    }


def status_under(value, limit):
    if value is None:
        return "not_measured"
    return "pass" if float(value) <= float(limit) else "above_target"


def build_benchmark(outputs_dir: Path):
    started = time.time()
    runtime = load_json(outputs_dir / "runtime_profile.json", {})
    timing = load_json(outputs_dir / "pipeline_timing_report.json", {})
    report = load_json(outputs_dir / "ranking_validation_report.json", {})
    plan = load_json(outputs_dir / "evidence_need_plan.json", {})
    quality = load_json(outputs_dir / "ranking_quality_metrics.json", {})
    timing_rows = timing.get("rows", []) or []

    counters = runtime.get("counters") or {}
    candidate_count = int(counters.get("number_of_candidates") or len((report.get("ranking_scope") or {}).get("included_phages") or []))
    pair_count = int(counters.get("number_of_pairs") or len(report.get("pairwise_ranking_matrix") or []))
    total_runtime = float(runtime.get("total_runtime_seconds") or timing.get("pipeline_elapsed_seconds") or 0.0)
    runtime_per_candidate = rate(total_runtime, candidate_count)
    runtime_per_pair = rate(total_runtime, pair_count)
    query_count = int(
        counters.get("number_of_logical_queries_executed")
        or counters.get("logical_queries_executed")
        or runtime.get("queries_attempted")
        or 0
    )
    record_count = int(counters.get("records_after_dedup") or runtime.get("records_accepted") or 0)
    llm_live_calls = int(counters.get("live_llm_calls") or runtime.get("llm_calls") or 0)
    llm_cache_hits = int(counters.get("llm_judge_cache_hits") or 0)
    llm_total = llm_live_calls + llm_cache_hits

    metrics = {
        "total_runtime_seconds": round(total_runtime, 3),
        "runtime_per_candidate_seconds": runtime_per_candidate,
        "runtime_per_pair_seconds": runtime_per_pair,
        "queries_per_candidate": rate(query_count, candidate_count),
        "records_per_candidate": rate(record_count, candidate_count),
        "llm_live_calls": llm_live_calls,
        "llm_cache_hit_rate": rate(llm_cache_hits, llm_total),
        "query_cache_hit_rate": rate(counters.get("query_cache_hits") or 0, query_count + int(counters.get("query_cache_hits") or 0)),
        "slowest_stage": slowest_stage(timing_rows),
        "unaccounted_runtime_seconds": round(float(runtime.get("unaccounted_runtime_seconds") or 0.0), 3),
        "unaccounted_runtime_fraction": round(float(runtime.get("unaccounted_runtime_fraction") or 0.0), 4),
        "pairwise_accuracy": quality.get("pairwise_accuracy"),
        "false_exact_order_rate": quality.get("false_exact_order_rate"),
    }

    targeted_required = int(plan.get("targeted_fetch_required_count") or 0)
    current_profile = runtime.get("speed_profile") or report.get("speed_profile") or "unknown"
    benchmarks = [
        {
            "name": "cached_report_benchmark",
            "execution_mode": "artifact_snapshot",
            "target_seconds": 30,
            "measured_runtime_seconds": metrics["total_runtime_seconds"],
            "status": status_under(metrics["total_runtime_seconds"], 30),
            "notes": "Measures the latest cached/reused ranking report artifact path when the current run used reused artifacts.",
        },
        {
            "name": "current_batch_benchmark",
            "execution_mode": "artifact_snapshot",
            "candidate_count": candidate_count,
            "pair_count": pair_count,
            "targeted_fetch_required_count": targeted_required,
            "runtime_per_candidate_seconds": runtime_per_candidate,
            "runtime_per_pair_seconds": runtime_per_pair,
            "status": "measured",
        },
        {
            "name": "one_new_phage_benchmark",
            "execution_mode": "not_measured_without_new_input",
            "target_seconds_per_candidate": "60-120",
            "measured_runtime_seconds": None,
            "status": "not_measured",
            "notes": "Run the standard client command on a genuinely new score JSON to populate this benchmark.",
        },
        {
            "name": "standard_vs_deep_speed_profile_comparison",
            "execution_mode": "policy_snapshot",
            "current_speed_profile": current_profile,
            "standard_policy": {
                "broad_fetch": "disabled",
                "fetch_scope": "missing ranking-critical evidence only",
                "judge_scope": "finalists only",
                "cache_refresh": "disabled unless explicitly requested",
            },
            "deep_policy": {
                "broad_fetch": "still ranking-first, larger bounded search",
                "fetch_scope": "larger bounded targeted search",
                "judge_scope": "more finalist judging",
                "cache_refresh": "not full-clean unless explicitly requested",
            },
            "status": "profile_policy_recorded",
        },
    ]

    return {
        "schema_version": "2026-07-09.ranking-speed-benchmark-v1",
        "generated_at_epoch_seconds": round(time.time(), 3),
        "elapsed_seconds": round(time.time() - started, 3),
        "outputs_dir": str(outputs_dir),
        "metrics": metrics,
        "benchmarks": benchmarks,
        "acceptance_targets": {
            "cached_report_under_seconds": 30,
            "new_small_batch_target_minutes": "3-5",
            "per_new_phage_target_minutes": "1-2",
            "standard_profile_avoids_broad_per_phage_fetch": True,
            "full_clean_marked_expensive": True,
        },
    }


def write_markdown(path: Path, payload: dict):
    lines = [
        "# Ranking Speed Benchmark",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in payload["metrics"].items():
        lines.append(f"| {key} | {json.dumps(value, ensure_ascii=False)} |")
    lines.extend(["", "## Benchmarks", ""])
    for bench in payload["benchmarks"]:
        lines.append(f"- {bench['name']}: {bench['status']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark ranking-reliability speed from the latest generated artifacts.")
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR))
    args = parser.parse_args(argv)

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    payload = build_benchmark(outputs_dir)
    json_path = outputs_dir / "speed_benchmark.json"
    md_path = outputs_dir / "speed_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(md_path, payload)
    print(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
