import sys
import unittest

sys.path.insert(0, "scripts")

import evidence_audit  # noqa: E402


class OllamaResultConsumptionTests(unittest.TestCase):
    def setUp(self):
        evidence_audit.LLM_JUDGE_COUNTERS = evidence_audit.new_llm_judge_counters()

    def item(self):
        return {
            "claim_id": "T7_AMR_VIRULENCE",
            "claim_text": "T7 has no detected antimicrobial resistance genes.",
            "claim_type": "amr_virulence",
            "required_domain": "amr_virulence",
            "claim_support_quality": "partial_support",
            "paper_json_route": "partially_supports_score_claim",
            "evidence_quality": "direct_sample",
            "text": "The T7 genome contained no antimicrobial resistance genes.",
        }

    def response(self, verdict, spans=None, more_fetching_needed=False, identity_scope=None, required_domain=None):
        if spans is None:
            spans = ["The T7 genome contained no antimicrobial resistance genes."]
        payload = {
            "evidence_verdict": verdict,
            "confidence": 0.95,
            "route_reason": "The exact candidate claim is addressed.",
            "exact_evidence_spans": spans,
            "more_fetching_needed": more_fetching_needed,
        }
        if identity_scope is not None:
            payload["identity_scope"] = identity_scope
        if required_domain is not None:
            payload["required_domain"] = required_domain
        return evidence_audit.validate_llm_judge_response(payload)

    def test_support_verdict_is_linked_and_consumed(self):
        result = evidence_audit.merge_llm_judge_result(
            self.item(), self.response("supports_reported_claim"), "qwen3:8b"
        )
        self.assertEqual(result["llm_evidence_verdict"], "supports_reported_claim")
        self.assertTrue(result["llm_verdict_consumed"])
        self.assertEqual(result["llm_consumption_status"], "consumed_by_material_claim")
        self.assertEqual(result["llm_expected_effect"]["score_reliability"], "increase_within_confidence_cap")
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_verdicts_consumed"], 1)
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_claims_supported"], 1)

    def test_contradiction_is_consumed_with_downstream_effect(self):
        result = evidence_audit.merge_llm_judge_result(
            self.item(), self.response("contradicts_reported_claim"), "qwen3:8b"
        )
        self.assertTrue(result["llm_verdict_consumed"])
        self.assertEqual(result["llm_expected_effect"]["score_reliability"], "strongly_decrease_score_reliability")
        self.assertEqual(result["llm_expected_effect"]["ranking_reliability"], "recalculate_and_manual_review")
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_claims_contradicted"], 1)

    def test_missing_span_cannot_be_consumed(self):
        result = evidence_audit.merge_llm_judge_result(
            self.item(), self.response("supports_reported_claim", spans=[]), "qwen3:8b"
        )
        self.assertFalse(result["llm_verdict_consumed"])
        self.assertEqual(result["llm_consumption_status"], "unconsumed_invalid_or_missing_evidence_span")
        self.assertTrue(result["llm_merge_rejected"])
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_verdicts_unconsumed"], 1)

    def test_unresolved_verdict_records_follow_up_action(self):
        result = evidence_audit.merge_llm_judge_result(
            self.item(), self.response("insufficient_text", more_fetching_needed=True), "qwen3:8b"
        )
        self.assertFalse(result["llm_verdict_consumed"])
        self.assertEqual(result["llm_consumption_status"], "unconsumed_non_material_verdict")
        self.assertEqual(
            result["llm_expected_effect"]["ranking_reliability"],
            "unresolved_fetch_full_text_or_manual_review",
        )
        self.assertEqual(evidence_audit.LLM_JUDGE_COUNTERS["llm_judge_follow_up_fetches_triggered"], 1)

    def test_support_from_wrong_domain_is_not_allowed_to_raise_confidence(self):
        result = evidence_audit.merge_llm_judge_result(
            self.item(),
            self.response("supports_reported_claim", required_domain="host_range"),
            "qwen3:8b",
        )
        self.assertEqual(result["llm_evidence_verdict"], "wrong_domain")
        self.assertEqual(result["llm_expected_effect"]["score_reliability"], "unchanged")
        self.assertNotEqual(result.get("claim_support_quality"), "direct_support")

    def test_amr_queries_do_not_drift_into_host_or_therapy_domains(self):
        queries = evidence_audit.claim_specific_queries("T7", "amr_virulence")
        joined = " ".join(queries).lower()
        self.assertIn("antibiotic resistance", joined)
        self.assertIn("virulence", joined)
        self.assertNotIn("host range", joined)
        self.assertNotIn("phage therapy", joined)
        self.assertNotIn("time-kill", joined)


if __name__ == "__main__":
    unittest.main()
