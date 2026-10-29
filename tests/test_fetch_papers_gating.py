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
    def setUp(self):
        # Fake routes and search results must never land in the real caches.
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        for name in ("PAPERS_CACHE_DIR", "LITERATURE_CACHE_DIR"):
            patcher = patch.object(fetch_papers, name, Path(cache.name) / name.lower())
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_pre_pdf_records(self, records):
        counters = fetch_papers.new_pre_pdf_counters()
        accepted = []
        rejected = []
        missing = []
        seen = set()

        def fake_download(record, raw_europe_pmc_record, record_index):
            record["full_text_downloaded"] = False
            record["full_text_available"] = False
            record["full_text_kind"] = None
            return record

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto"
            cache_dir = Path(tmp) / "cache"
            with (
                patch.object(fetch_papers, "AUTO_DIR", auto_dir),
                patch.object(fetch_papers, "PAPERS_CACHE_DIR", cache_dir),
                patch.object(fetch_papers.evidence_registry, "load_record", return_value=None),
                patch.object(fetch_papers.evidence_registry, "store_record", return_value={"paper_id": "test"}),
                patch.object(fetch_papers, "try_download_for_record", side_effect=fake_download) as downloader,
            ):
                fetch_papers.ensure_dirs(auto_dir)
                index = 1
                for item in records:
                    index = fetch_papers.process_record(
                        item,
                        None,
                        "T7",
                        {"sample": "T7", "raw_fields": {}},
                        index,
                        seen,
                        accepted,
                        rejected,
                        missing,
                        counters,
                    )
        return counters, accepted, rejected, downloader.call_count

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

    def test_successful_structured_fulltext_is_recorded_as_an_attempt(self):
        rec = record(
            "Genome annotation of bacteriophage T7",
            "Full text is required for score-claim adjudication.",
            pdf_required=True,
        )
        with (
            patch.object(fetch_papers, "fetch_pmc_fulltext", return_value=(("PMC XML", "full text"), "ok")),
            patch.object(fetch_papers, "save_fulltext", return_value=Path("/tmp/t7.txt")),
        ):
            result = fetch_papers.try_download_for_record(rec, None, 1)

        self.assertTrue(result["full_text_downloaded"])
        self.assertEqual(result["fulltext_attempts"], [{
            "source": "PMC XML",
            "ok": True,
            "message": "Structured full text obtained.",
            "terminal_technical_fate": "obtained_structured_text",
        }])

    def test_structured_fulltext_with_wrong_article_title_is_rejected(self):
        record = {
            "title": "Molecular basis of virulent phage phi29",
        }
        wrong_text = (
            "Spo0A controls sporulation-specific transcription in Bacillus subtilis. "
            "This unrelated article contains sufficient text to resemble a full paper."
        )

        matches, reason = fetch_papers.structured_fulltext_matches_record(
            wrong_text, record,
        )

        self.assertFalse(matches)
        self.assertIn("title mismatch", reason)

    def test_malformed_bibliographic_metadata_is_blocked_for_manual_review(self):
        rec = record(
            "Host range and efficiency of plating of bacteriophage T3",
            "Bacteriophage T3 host range and EOP were measured.",
            doi="10.1234/t3-malformed",
            year="not-a-year",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )
        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0]["metadata_conflict"])
        self.assertTrue(rejected[0]["metadata_blocked"])
        self.assertTrue(rejected[0]["metadata_manual_review"])
        self.assertIn("year_invalid", rejected[0]["metadata_conflict_fields"])
        self.assertEqual(counters["fresh_records_metadata_conflict"], 1)

    def test_cross_backend_metadata_conflict_blocks_both_records(self):
        first = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range and EOP were measured.",
            doi="10.1234/shared-record",
            pmid="777",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )
        second = dict(first)
        second["title"] = "A conflicting title for the same PMID"
        second["database"] = "PubMed"
        counters = fetch_papers.new_pre_pdf_counters()
        accepted, rejected, missing, seen = [], [], [], set()
        metadata_registry = {}
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(fetch_papers, "AUTO_DIR", Path(tmp) / "auto"),
                patch.object(fetch_papers, "PAPERS_CACHE_DIR", Path(tmp) / "cache"),
                patch.object(fetch_papers.evidence_registry, "load_record", return_value=None),
                patch.object(fetch_papers.evidence_registry, "store_record", return_value={"paper_id": "test"}),
                patch.object(fetch_papers, "try_download_for_record", side_effect=lambda record, raw_europe_pmc_record, record_index: record),
            ):
                fetch_papers.ensure_dirs(Path(tmp) / "auto")
                index = fetch_papers.process_record(
                    first, None, "T7", {"sample": "T7", "raw_fields": {}}, 1,
                    seen, accepted, rejected, missing, counters, metadata_registry,
                )
                fetch_papers.process_record(
                    second, None, "T7", {"sample": "T7", "raw_fields": {}}, index,
                    seen, accepted, rejected, missing, counters, metadata_registry,
                )

        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(row["metadata_conflict"] for row in rejected))
        self.assertTrue(all(row["metadata_blocked"] for row in rejected))
        self.assertTrue(all(row["metadata_manual_review"] for row in rejected))
        self.assertEqual(counters["fresh_records_metadata_conflict"], 1)

    def test_identical_cross_query_duplicate_is_not_metadata_conflict(self):
        first = record(
            "High murine blood persistence of phage T3",
            "The infectivity of lytic podophage T3 was measured.",
            doi="10.1234/t3-duplicate",
            pmid="31488211",
            pmcid="PMC6729040",
            year="2019",
            triggered_by_claim_type="temperate_lifestyle_risk",
            expected_confidence_gain=0.05,
        )
        second = dict(first)
        second["database"] = "PubMed"
        counters = fetch_papers.new_pre_pdf_counters()
        accepted, rejected, missing, seen = [], [], [], set()
        metadata_registry = {}
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(fetch_papers, "AUTO_DIR", Path(tmp) / "auto"),
                patch.object(fetch_papers, "PAPERS_CACHE_DIR", Path(tmp) / "cache"),
                patch.object(fetch_papers.evidence_registry, "load_record", return_value=None),
                patch.object(fetch_papers.evidence_registry, "store_record", return_value={"paper_id": "test"}),
                patch.object(fetch_papers, "try_download_for_record", side_effect=lambda record, raw_europe_pmc_record, record_index: record),
            ):
                fetch_papers.ensure_dirs(Path(tmp) / "auto")
                index = fetch_papers.process_record(
                    first, None, "T3", {"sample": "T3", "raw_fields": {}}, 1,
                    seen, accepted, rejected, missing, counters, metadata_registry,
                )
                fetch_papers.process_record(
                    second, None, "T3", {"sample": "T3", "raw_fields": {}}, index,
                    seen, accepted, rejected, missing, counters, metadata_registry,
                )

        self.assertFalse(first["metadata_conflict"])
        self.assertFalse(second["metadata_conflict"])
        self.assertFalse(first["metadata_blocked"])
        self.assertNotEqual(
            (first.get("pre_pdf_screen") or {}).get("skip_reason"),
            "metadata_conflict",
        )
        self.assertEqual(counters["fresh_records_metadata_conflict"], 0)
        self.assertEqual(counters["fresh_records_duplicate"], 1)

    def test_wrong_domain_record_does_not_trigger_pdf_download(self):
        rec = record(
            "Bacteriophage T7 production purity and endotoxin control",
            "Bacteriophage T7 production purity, sterility, and endotoxin were measured.",
            doi="10.1/wrong-domain",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(counters["pdfs_skipped_wrong_domain"], 1)

    def test_context_only_record_does_not_trigger_pdf_download(self):
        rec = record(
            "Review of bacteriophage T7 host range",
            "This review discusses bacteriophage T7 host range and receptor context.",
            doi="10.1/context-only",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(counters["records_after_directness_prefilter"], 0)
        self.assertEqual(counters["pdfs_skipped_no_directness"], 1)

    def test_direct_candidate_is_only_record_sent_to_download_path(self):
        context = record(
            "Review of bacteriophage T7 host range",
            "This review discusses bacteriophage T7 host range context.",
            doi="10.1/context",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )
        direct = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range, EOP, plaque assay, and restrictive strain susceptibility were measured.",
            doi="10.1/direct",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([context, direct])

        self.assertEqual(download_calls, 1)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(counters["records_selected_for_pdf"], 1)
        self.assertEqual(counters["fresh_records_direct_candidates"], 1)
        self.assertEqual(
            counters["fresh_records_after_dedup"],
            counters["fresh_records_rejected_metadata"]
            + counters["fresh_records_context_only"]
            + counters["fresh_records_wrong_domain"]
            + counters["fresh_records_direct_candidates"],
        )

    def test_engineered_derivative_is_not_accepted_as_exact_candidate(self):
        rec = record(
            "Bacteriophage T7-derived host-range variants",
            "The T7-derived variants use altered receptor-binding proteins.",
            doi="10.1/component",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        screen = rejected[0]["pre_pdf_screen"]
        self.assertEqual(screen["candidate_identity_tier"], "engineered_or_recombinant_derivative")
        self.assertFalse(screen["metadata_identity_pass"])
        self.assertEqual(counters["pdfs_skipped_identity_not_exact"], 1)

    def test_tool_component_identity_has_its_own_fate(self):
        rec = record(
            "Bacteriophage T7 RNA polymerase expression system",
            "The T7 RNA polymerase tool is used for protein expression.",
            doi="10.1/tool-component",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(counters["fresh_records_tool_component"], 1)
        self.assertEqual(counters["pdfs_skipped_tool_component"], 1)

    def test_abstract_only_name_match_is_retained_as_judgment_candidate(self):
        rec = record(
            "Learning from antibodies: phage host-range principles",
            "The paper discusses bacteriophage T7 host range and receptor specificity.",
            doi="10.1/abstract-only-identity",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 1)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 0)
        self.assertTrue(accepted[0]["pre_pdf_screen"]["llm_judgment_candidate"])
        self.assertFalse(accepted[0]["pre_pdf_screen"]["exact_identity_pass"])

    def test_zero_expected_confidence_gain_does_not_trigger_download(self):
        rec = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range and EOP were measured across restrictive strains.",
            doi="10.1/no-gain",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.0,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([rec])

        self.assertEqual(download_calls, 0)
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(counters["fresh_records_rejected_metadata"], 1)
        self.assertEqual(counters["fresh_records_low_expected_gain"], 1)

    def test_terminal_fate_taxonomy_reconciles_duplicates(self):
        direct = record(
            "Host range and efficiency of plating of bacteriophage T7",
            "Bacteriophage T7 host range and EOP were measured across restrictive strains.",
            doi="10.1/duplicate-direct",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )
        duplicate = dict(direct)
        context = record(
            "Review of bacteriophage T7 host range",
            "This review discusses bacteriophage T7 host range context.",
            doi="10.1/context-fate",
            triggered_by_claim_type="host_evidence",
            expected_confidence_gain=0.05,
        )

        counters, accepted, rejected, download_calls = self.run_pre_pdf_records([direct, duplicate, context])
        counters["raw_records_found"] = 3
        fates = fetch_papers.terminal_fresh_record_fate_counts(counters)

        self.assertEqual(download_calls, 1)
        self.assertNotIn("selected_for_pdf", fates)
        self.assertEqual(counters["fresh_records_selected_for_pdf"], 1)
        self.assertEqual(fates["direct_candidate"], 1)
        self.assertEqual(fates["context_only"], 1)
        self.assertEqual(fates["duplicate"], 1)
        self.assertEqual(sum(fates.values()), counters["raw_records_found"])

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
        self.assertEqual(queries[0]["refinement_trigger"], "unresolved_score_leaf")
        self.assertEqual(queries[0]["query_diff_reason"], "score_leaf_refinement_strategy")

    def test_query_plan_carries_expected_confidence_gain_to_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({
                "requests": [{
                    "claim_id": "T7_HOST_EVIDENCE",
                    "claim_type": "host_evidence",
                    "priority": "high",
                    "expected_confidence_gain": 0.08,
                    "suggested_queries": ["T7 host range"],
                }],
            }), encoding="utf-8")

            queries = fetch_papers.load_query_plan(plan, max_queries_per_claim=1)

        self.assertEqual(queries[0]["expected_confidence_gain"], 0.08)

    def test_query_plan_preserves_live_proposal_lineage_through_identity_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({
                "sample": "Phi29",
                "candidate_identity": {
                    "candidate_aliases": ["Bacillus phage phi29"],
                },
                "requests": [{
                    "claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                    "leaf_claim_id": "Phi29_LIFECYCLE_BEHAVIOUR",
                    "claim_type": "temperate_lifestyle_risk",
                    "candidate_id": "Phi29",
                    "suggested_queries": [{
                        "slot_id": "phi29-live-slot",
                        "europe_pmc_query": '"Phi29" lifecycle behaviour',
                        "pubmed_query": '"Phi29" lifecycle behaviour',
                        "proposal_source": "live_llm",
                        "live_call_id": "run-test:llm-call-000001",
                        "accepted_query_or_action_id": "accepted-query-1",
                    }],
                }],
            }), encoding="utf-8")

            queries = fetch_papers.load_query_plan(
                plan,
                max_queries_per_claim=1,
                identity_bootstrap={
                    "status": "resolved",
                    "candidate_aliases": ["Bacillus phage phi29"],
                },
            )

        self.assertEqual(queries[0]["proposal_source"], "live_llm")
        self.assertEqual(
            queries[0]["live_call_id"], "run-test:llm-call-000001"
        )
        self.assertEqual(
            queries[0]["proposal_query_text"], '"Phi29" lifecycle behaviour'
        )
        self.assertIn("Bacillus phage phi29", queries[0]["europe_pmc_query"])


    def test_failed_backend_query_is_logged_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            score = base / "T7_score.json"
            score.write_text(json.dumps({"sample": "T7", "raw_fields": {}}), encoding="utf-8")
            plan = base / "plan.json"
            plan.write_text(json.dumps({
                "requests": [{
                    "claim_id": "T7_HOST_EVIDENCE",
                    "claim_type": "host_evidence",
                    "priority": "high",
                    "expected_confidence_gain": 0.05,
                    "suggested_queries": ["T7 host range"],
                }],
            }), encoding="utf-8")
            auto_dir = base / "auto"
            archive_dir = base / "archive"
            with (
                patch.object(fetch_papers, "ARCHIVE_DIR", archive_dir),
                patch.object(fetch_papers, "search_europe_pmc", side_effect=RuntimeError("epmc failed")),
                patch.object(fetch_papers, "pubmed_search_and_fetch", side_effect=RuntimeError("pubmed failed")),
                patch.object(fetch_papers.time, "sleep", return_value=None),
            ):
                fetch_papers.fetch_for_score(
                    score_file=score,
                    max_results_per_query=2,
                    reset=True,
                    top_missing=1,
                    auto_dir=auto_dir,
                    query_plan=plan,
                    targeted_only=True,
                    max_queries_per_claim=1,
                    no_literature_cache=True,
                )
            metadata = json.loads((auto_dir / "metadata.json").read_text(encoding="utf-8"))

        self.assertEqual(len(metadata["fetch_log"]), 2)
        self.assertEqual({row["status"] for row in metadata["fetch_log"]}, {"search_failed"})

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
                patch.object(fetch_papers, "get_http_session") as session_factory,
            ):
                session_factory.return_value.get.return_value = FakeResponse()
                first = fetch_papers.search_europe_pmc('"bacteriophage T7"', page_size=3)
                second = fetch_papers.search_europe_pmc('"bacteriophage T7"', page_size=3)

        self.assertEqual(first, second)
        self.assertEqual(session_factory.return_value.get.call_count, 1)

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
