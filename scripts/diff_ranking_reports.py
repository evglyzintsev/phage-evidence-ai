#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


DEFAULT_OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pair_map(report):
    return {
        " vs ".join(row.get("pair") or []): row
        for row in report.get("pairwise_ranking_matrix", []) or []
    }


def candidate_map(report, field):
    value = report.get(field) or {}
    if isinstance(value, dict):
        return value
    return {}


def set_from_rows(rows, key):
    return {str(row.get(key)) for row in rows or [] if row.get(key)}


def compare_values(old, new, path):
    if old != new:
        return {"path": path, "old": old, "new": new}
    return None


def diff_reports(old, new):
    old_pairs = pair_map(old)
    new_pairs = pair_map(new)
    pairwise_changes = []
    confidence_changes = []
    for key in sorted(set(old_pairs) | set(new_pairs)):
        old_row = old_pairs.get(key, {})
        new_row = new_pairs.get(key, {})
        for field in ("validated_relation", "relation_status", "direct_separator_found"):
            change = compare_values(old_row.get(field), new_row.get(field), f"pairwise.{key}.{field}")
            if change:
                pairwise_changes.append(change)
        for field in ("confidence_in_exact_order", "confidence_in_soft_tie", "ranking_relation_confidence"):
            change = compare_values(old_row.get(field), new_row.get(field), f"pairwise.{key}.{field}")
            if change:
                confidence_changes.append(change)

    old_user = old.get("user_test_summary") or {}
    new_user = new.get("user_test_summary") or {}
    old_manual = set_from_rows(old_user.get("manual_review_summary"), "candidate")
    new_manual = set_from_rows(new_user.get("manual_review_summary"), "candidate")
    old_evidence = set_from_rows(old.get("literature_database_proof_rows"), "source_title")
    new_evidence = set_from_rows(new.get("literature_database_proof_rows"), "source_title")
    old_rejected = set_from_rows(old.get("rejected_evidence_links"), "source_title")
    new_rejected = set_from_rows(new.get("rejected_evidence_links"), "source_title")

    return {
        "schema_version": "2026-07-09.ranking-report-diff-v1",
        "changed_pairwise_relations": pairwise_changes,
        "changed_soft_tie_groups": compare_values(
            old.get("soft_tie_groups"),
            new.get("soft_tie_groups"),
            "soft_tie_groups",
        ),
        "changed_exact_order_confidence": [
            row for row in confidence_changes if row["path"].endswith("confidence_in_exact_order")
        ],
        "changed_score_reliability": compare_values(
            candidate_map(old, "score_reliability_by_candidate"),
            candidate_map(new, "score_reliability_by_candidate"),
            "score_reliability_by_candidate",
        ),
        "new_manual_review_triggers": sorted(new_manual - old_manual),
        "resolved_manual_review_triggers": sorted(old_manual - new_manual),
        "new_evidence_accepted": sorted(new_evidence - old_evidence),
        "evidence_rejected": sorted(new_rejected - old_rejected),
        "confidence_changes": confidence_changes,
        "runtime_changes": compare_values(
            (old.get("evidence_improvement_run_summary") or {}).get("total_runtime_seconds"),
            (new.get("evidence_improvement_run_summary") or {}).get("total_runtime_seconds"),
            "evidence_improvement_run_summary.total_runtime_seconds",
        ),
        "verifier_status_changes": compare_values(
            (old.get("audit_integrity_verification") or {}).get("passed"),
            (new.get("audit_integrity_verification") or {}).get("passed"),
            "audit_integrity_verification.passed",
        ),
    }


def write_markdown(path, diff):
    lines = ["# Ranking Report Diff", ""]
    sections = [
        ("Changed Pairwise Relations", diff["changed_pairwise_relations"]),
        ("Changed Exact-Order Confidence", diff["changed_exact_order_confidence"]),
        ("New Manual-Review Triggers", diff["new_manual_review_triggers"]),
        ("Resolved Manual-Review Triggers", diff["resolved_manual_review_triggers"]),
        ("New Evidence Accepted", diff["new_evidence_accepted"]),
        ("Evidence Rejected", diff["evidence_rejected"]),
        ("Confidence Changes", diff["confidence_changes"]),
    ]
    for title, rows in sections:
        lines.extend([f"## {title}", ""])
        if rows:
            for row in rows:
                lines.append(f"- {row}")
        else:
            lines.append("- None")
        lines.append("")
    for key in ("changed_soft_tie_groups", "changed_score_reliability", "runtime_changes", "verifier_status_changes"):
        lines.extend([f"## {key}", ""])
        lines.append(f"- {diff[key] if diff[key] else 'None'}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diff two ranking_validation_report.json files.")
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR))
    args = parser.parse_args(argv)

    diff = diff_reports(load_json(args.old), load_json(args.new))
    outputs = Path(args.outputs_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    json_path = outputs / "ranking_report_diff.json"
    md_path = outputs / "ranking_report_diff.md"
    json_path.write_text(json.dumps(diff, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(md_path, diff)
    print(json.dumps(diff, indent=2, ensure_ascii=False))
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
