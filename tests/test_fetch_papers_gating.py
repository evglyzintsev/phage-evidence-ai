import sys
import unittest
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
