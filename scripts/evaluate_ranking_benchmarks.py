#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_DIR = ROOT / "tests" / "fixtures" / "ranking_benchmarks"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs"


def load_cases(fixture_dir):
    cases = []
    for path in sorted(Path(fixture_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            for case in payload:
                case["_fixture_path"] = str(path)
                cases.append(case)
        else:
            payload["_fixture_path"] = str(path)
            cases.append(payload)
    return cases


def relation_key(row):
    return " vs ".join(row.get("pair") or [])


def as_set_of_tuples(groups):
    return {tuple(group) for group in groups or []}


def rate(numerator, denominator):
    return round(float(numerator) / denominator, 3) if denominator else 0.0


def evaluate_case(case):
    expected_relations = {relation_key(row): row for row in case.get("expected_pairwise_relations", [])}
    predicted_relations = {relation_key(row): row for row in case.get("predicted_pairwise_relations", [])}
    relation_total = len(expected_relations)
    relation_correct = sum(
        1 for key, expected in expected_relations.items()
        if predicted_relations.get(key, {}).get("validated_relation") == expected.get("validated_relation")
    )
    expected_soft_ties = as_set_of_tuples(case.get("expected_soft_tie_groups"))
    predicted_soft_ties = as_set_of_tuples(case.get("predicted_soft_tie_groups"))
    true_soft_ties = len(expected_soft_ties & predicted_soft_ties)
    false_exact_order = sum(
        1 for key, expected in expected_relations.items()
        if expected.get("validated_relation") == "soft_tie"
        and predicted_relations.get(key, {}).get("validated_relation") in {"validated_order", "weakly_supported_order"}
    )
    false_supported = sum(
        1 for row in case.get("predicted_evidence_verdicts", [])
        if row.get("verdict") == "supported" and not row.get("expected_direct_support_allowed", False)
    )
    false_separator = sum(
        1 for row in predicted_relations.values()
        if row.get("direct_separator_found") and not row.get("expected_direct_separator_allowed", False)
    )
    rejected = case.get("predicted_rejected_evidence", [])
    return {
        "case_id": case.get("case_id"),
        "description": case.get("description"),
        "pairwise_total": relation_total,
        "pairwise_correct": relation_correct,
        "soft_tie_expected": len(expected_soft_ties),
        "soft_tie_predicted": len(predicted_soft_ties),
        "soft_tie_true_positive": true_soft_ties,
        "false_exact_order_count": false_exact_order,
        "false_supported_count": false_supported,
        "false_separator_count": false_separator,
        "wrong_domain_rejected_count": sum(1 for row in rejected if row.get("reason") == "wrong_domain"),
        "wrong_identity_rejected_count": sum(1 for row in rejected if row.get("reason") == "wrong_identity"),
        "tool_component_rejected_count": sum(1 for row in rejected if row.get("reason") == "tool_component_only"),
        "runtime_seconds": float(case.get("runtime_seconds") or 0.0),
        "query_count": int(case.get("query_count") or 0),
        "llm_call_count": int(case.get("llm_call_count") or 0),
    }


def aggregate(results, elapsed):
    pairwise_total = sum(row["pairwise_total"] for row in results)
    pairwise_correct = sum(row["pairwise_correct"] for row in results)
    expected_soft = sum(row["soft_tie_expected"] for row in results)
    predicted_soft = sum(row["soft_tie_predicted"] for row in results)
    true_soft = sum(row["soft_tie_true_positive"] for row in results)
    case_count = len(results)
    return {
        "case_count": case_count,
        "pairwise_accuracy": rate(pairwise_correct, pairwise_total),
        "soft_tie_precision": rate(true_soft, predicted_soft),
        "soft_tie_recall": rate(true_soft, expected_soft),
        "false_exact_order_rate": rate(sum(row["false_exact_order_count"] for row in results), pairwise_total),
        "false_supported_rate": rate(sum(row["false_supported_count"] for row in results), max(1, case_count)),
        "false_separator_rate": rate(sum(row["false_separator_count"] for row in results), pairwise_total),
        "wrong_domain_evidence_rate": rate(sum(row["wrong_domain_rejected_count"] for row in results), max(1, case_count)),
        "wrong_identity_evidence_rate": rate(sum(row["wrong_identity_rejected_count"] for row in results), max(1, case_count)),
        "average_runtime_per_benchmark": round(sum(row["runtime_seconds"] for row in results) / case_count, 3) if case_count else 0.0,
        "average_queries_per_ranking": round(sum(row["query_count"] for row in results) / case_count, 3) if case_count else 0.0,
        "average_llm_calls_per_ranking": round(sum(row["llm_call_count"] for row in results) / case_count, 3) if case_count else 0.0,
        "wall_time_seconds": round(elapsed, 3),
    }


def write_markdown(path, payload):
    metrics = payload["metrics"]
    lines = [
        "# Ranking Benchmark Evaluation",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in metrics.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "## Cases", ""])
    for row in payload["cases"]:
        lines.append(f"- {row.get('case_id')}: pairwise {row['pairwise_correct']}/{row['pairwise_total']}, false exact orders {row['false_exact_order_count']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate ranking-reliability behavior against benchmark fixtures.")
    parser.add_argument("--fixtures-dir", default=str(DEFAULT_FIXTURE_DIR))
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR))
    args = parser.parse_args(argv)

    started = time.time()
    cases = load_cases(args.fixtures_dir)
    results = [evaluate_case(case) for case in cases]
    payload = {
        "schema_version": "2026-07-09.ranking-benchmark-evaluation-v1",
        "fixtures_dir": str(args.fixtures_dir),
        "metrics": aggregate(results, time.time() - started),
        "cases": results,
    }
    outputs = Path(args.outputs_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    json_path = outputs / "ranking_benchmark_evaluation.json"
    md_path = outputs / "ranking_benchmark_evaluation.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(md_path, payload)
    print(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
