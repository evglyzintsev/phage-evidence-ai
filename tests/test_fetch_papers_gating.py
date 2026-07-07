import sys
import json
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import Future
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_papers  # noqa: E402


def record(title, abstract="", **extra):
    data = {
        "title": title,
        "abstract": abstract,
        "journal": extra.pop("journal", "Journal of phage biology"),
        "database": "test",
    }
    data.update(extra)
    return data


class FetchPapersGatingTests(unittest.TestCase):
    def test_simple_risk_context_does_not_request_pdf_by_default(self):
        rec = record(
            "Replication and lysogeny with phage P22 in Salmonella typhimurium",
            "Bacteriophage P22 establishes lysogeny and prophage biology in Salmonella.",
            evidence_scope="sample_specific",
        )
        score = {"sample": "P22", "raw_fields": {"integrase": True, "lysogeny": True}}

        classified = fetch_papers.classify_abstract_sufficiency(rec, "P22", score)

        self.assertFalse(classified["pdf_required"])
        self.assertEqual(classified["abstract_sufficiency"], "sufficient_for_screening")
        self.assertIn("temperate_or_transduction_risk_context", classified["claim_roles"])

    def test_detailed_host_eop_context_requests_pdf(self):
        rec = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range, EOP, plaque assay, and clinical isolate susceptibility were measured.",
            evidence_scope="sample_specific",
        )
        score = {"sample": "T7", "raw_fields": {}}

        classified = fetch_papers.classify_abstract_sufficiency(rec, "T7", score)

        self.assertTrue(classified["pdf_required"])
        self.assertEqual(classified["abstract_sufficiency"], "insufficient_needs_pdf")
        self.assertIn("host_range_or_receptor_context", classified["claim_roles"])

    def test_existing_full_text_clears_manual_pdf_request(self):
        rec = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range, EOP, plaque assay, and clinical isolate susceptibility were measured.",
            evidence_scope="sample_specific",
            full_text_downloaded=True,
        )
        score = {"sample": "T7", "raw_fields": {}}

        classified = fetch_papers.classify_abstract_sufficiency(rec, "T7", score)

        self.assertFalse(classified["pdf_required"])
        self.assertEqual(classified["abstract_sufficiency"], "full_text_downloaded")

    def test_download_is_skipped_when_abstract_is_sufficient(self):
        rec = record(
            "Replication and lysogeny with phage P22 in Salmonella typhimurium",
            "Bacteriophage P22 establishes lysogeny and prophage biology in Salmonella.",
            evidence_scope="sample_specific",
            pdf_required=False,
            abstract_sufficiency="sufficient_for_screening",
        )

        with patch.object(fetch_papers, "fetch_pmc_fulltext", side_effect=AssertionError("should not fetch")):
            result = fetch_papers.try_download_for_record(rec, None, 1)

        self.assertFalse(result["full_text_downloaded"])
        self.assertFalse(result["download_attempts"][0]["manual_pdf_needed"])
        self.assertIn("Skipped full-text/PDF/HTML download", result["download_attempts"][0]["message"])

    def test_pdf_required_top_is_limited_to_actionable_subset(self):
        records = []
        for idx in range(8):
            records.append(
                record(
                    f"T7 host range record {idx}",
                    "Bacteriophage T7 host range EOP plaque assay clinical isolate susceptibility.",
                    evidence_scope="sample_specific" if idx < 6 else "shared_general",
                    pdf_required=True,
                    year="2024",
                )
            )

        selected = fetch_papers.select_top_pdf_required(records, sample="T7", limit=5)

        self.assertEqual(len(selected), 5)
        self.assertTrue(all(r["pdf_required"] for r in selected))

    def test_claim_roles_do_not_use_query_text_as_evidence(self):
        rec = record(
            "Unrelated bacterial expression system",
            "This abstract discusses protein expression in bacteria without phage lifecycle or host-assay evidence.",
            evidence_scope="sample_specific",
            query="T7 host range EOP lysogeny integrase antimicrobial resistance",
            query_label="T7 fielded: noisy query",
        )
        score = {"sample": "T7", "raw_fields": {}}

        roles, reasons = fetch_papers.infer_claim_roles(rec, "T7", score)

        self.assertNotIn("host_range_or_receptor_context", roles)
        self.assertNotIn("temperate_or_transduction_risk_context", roles)
        self.assertTrue(all("query" not in reason.lower() for reason in reasons))

    def test_query_plan_loading_tags_targeted_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({
                "sample": "T3",
                "iteration": 2,
                "requests": [{
                    "claim_id": "T3_THERAPEUTIC_READINESS",
                    "claim_type": "therapeutic_interpretation",
                    "priority": "high",
                    "reason": "missing therapeutic evidence",
                    "needed_evidence_types": ["time_kill", "CFU_reduction"],
                    "suggested_queries": ['"Bacteriophage T3" "time-kill"', '"Bacteriophage T3" "CFU reduction"'],
                }],
            }), encoding="utf-8")

            queries = fetch_papers.load_query_plan(plan, max_queries_per_claim=2)

        self.assertEqual(len(queries), 2)
        self.assertEqual(queries[0]["triggered_by_claim_id"], "T3_THERAPEUTIC_READINESS")
        self.assertEqual(queries[0]["triggered_by_claim_type"], "therapeutic_interpretation")
        self.assertEqual(queries[0]["query_iteration"], 2)
        self.assertIn("time_kill", queries[0]["evidence_need"])

    def test_literature_search_cache_reuses_same_query_settings(self):
        class FakeResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"resultList": {"result": [{"title": "Cached T7 record"}]}}

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(fetch_papers, "LITERATURE_CACHE_DIR", Path(tmp)),
                patch.object(fetch_papers, "LITERATURE_CACHE_ENABLED", True),
                patch.object(fetch_papers, "LITERATURE_REFRESH_CACHE", False),
                patch.object(fetch_papers.requests, "get", return_value=FakeResponse()) as get,
            ):
                first = fetch_papers.search_europe_pmc('"bacteriophage T7"', page_size=3)
                second = fetch_papers.search_europe_pmc('"bacteriophage T7"', page_size=3)

        self.assertEqual(first, second)
        self.assertEqual(get.call_count, 1)

    def test_discover_report_score_files_finds_score_json_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp)
            (reports / "T7_score.json").write_text("{}", encoding="utf-8")
            (reports / "P22_score.json").write_text("{}", encoding="utf-8")
            (reports / "notes.json").write_text("{}", encoding="utf-8")

            found = fetch_papers.discover_report_score_files(reports)

        self.assertEqual([p.name for p in found], ["P22_score.json", "T7_score.json"])

    def test_fetch_all_reports_dispatches_each_score_to_separate_batch_dir(self):
        submitted = []

        class ImmediateExecutor:
            def __init__(self, max_workers):
                self.max_workers = max_workers

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def submit(self, fn, job):
                submitted.append(job)
                future = Future()
                sample = Path(job[4]).name
                future.set_result({
                    "sample": sample,
                    "score_file": job[0],
                    "auto_evidence_dir": job[4],
                    "archive_dir": f"/archive/{sample}",
                    "accepted_count": 1,
                    "rejected_count": 0,
                    "missing_full_text_count": 0,
                    "abstract_sufficient_count": 1,
                    "pdf_required_count": 0,
                    "pdf_required_top_count": 0,
                })
                return future

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            reports = base / "reports"
            reports.mkdir()
            (reports / "T7_score.json").write_text(json.dumps({"sample": "T7"}), encoding="utf-8")
            (reports / "P22_score.json").write_text(json.dumps({"sample": "P22"}), encoding="utf-8")
            batch_runs = base / "batch_runs"

            with patch.object(fetch_papers, "BATCH_RUNS_DIR", batch_runs), patch.object(fetch_papers, "ProcessPoolExecutor", ImmediateExecutor):
                summary = fetch_papers.fetch_all_reports(
                    reports_dir=reports,
                    max_results_per_query=2,
                    reset=True,
                    top_missing=3,
                    workers=8,
                )

            summary_json = json.loads((batch_runs / "batch_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["workers"], 2)
        self.assertEqual(summary["completed_count"], 2)
        self.assertEqual(summary_json["failed_count"], 0)
        self.assertEqual(len(submitted), 2)
        self.assertEqual({Path(job[4]).name for job in submitted}, {"P22", "T7"})


if __name__ == "__main__":
    unittest.main()
