"""Small deterministic scaling benchmark for the issue-119 hot path."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import claim_spec
import evidence_audit


def synthetic_score(index: int) -> dict:
    return {
        "sample": f"BenchmarkPhage{index}",
        "genomic_safety_score": {"value": 1.0},
        "raw_fields": {
            "integrase": False,
            "lysogeny": False,
            "recombinase": False,
            "transposase": False,
            "amr": False,
            "virulence": False,
            "transduction": False,
        },
    }


def run_benchmark(candidate_counts=(1, 3, 10)) -> dict:
    rows = []
    for count in candidate_counts:
        payloads = [synthetic_score(index) for index in range(count)]
        started = time.perf_counter()
        material_claims = 0
        deterministic_claims = 0
        for payload in payloads:
            contract = claim_spec.extract_material_claim_specs(payload)
            material_claims += len(contract.get("material_claim_specs") or [])
            claims = evidence_audit.extract_claims_from_score(payload)
            deterministic_claims += len([
                claim for claim in claims if claim.get("score_materiality") == "material"
            ])
        elapsed = time.perf_counter() - started
        all_pairs = count * (count - 1) // 2
        rows.append({
            "candidate_count": count,
            "material_claim_count": material_claims,
            "deterministic_material_claim_count": deterministic_claims,
            "candidate_audits_completed_first": True,
            "all_pair_count": all_pairs,
            "dedicated_pairwise_search_upper_bound": max(0, count - 1),
            "elapsed_seconds": round(elapsed, 6),
            "candidates_per_second": round(count / elapsed, 2) if elapsed else None,
        })
    return {
        "schema_version": "2026-07-21.issue119-scaling-benchmark-v1",
        "network_calls": 0,
        "rag_model_calls": 0,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_benchmark()
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
