import json
from pathlib import Path
import sys
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evidence_audit


FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "llm_judge_contract"
    / "saved_run_failed_outputs.json"
)
CLAIM_ID = "Phi29_LIFECYCLE_BEHAVIOUR"
PASSAGE = (
    "Thus, the lytic cycle of phi29 is suppressed when cells are infected "
    "during the early stages of sporulation."
)


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"response": json.dumps(self._payload)}


class LiveLlmContractAndLedgerTest(unittest.TestCase):
    def setUp(self):
        self.outputs = json.loads(FIXTURE.read_text(encoding="utf-8"))
        evidence_audit.reset_llm_run_resource_state("contract-test")
        evidence_audit.configure_llm_judge_runtime_limits(max_live_calls_total=4)

    def item(self):
        return {
            "claim_id": CLAIM_ID,
            "claim_type": "lifestyle_safety",
            "claim_support_quality": "direct_support",
            "paper_json_route": "supports_score_claim",
            "route_reason": "Deterministic lifecycle passage.",
            "evidence_quality": "direct_sample",
            "required_domain": "lysogeny_lifestyle",
            "source": "PubMed PMID 19207565",
            "text": PASSAGE,
        }

    def test_saved_placeholder_and_non_addressing_outputs_are_parsed_not_consumed(self):
        for payload in self.outputs.values():
            parsed = evidence_audit.validate_llm_judge_response(payload)
            merged = evidence_audit.merge_llm_judge_result(
                self.item(), parsed, "contract-model"
            )
            self.assertTrue(merged["llm_response_parsed"])
            self.assertFalse(merged["llm_scientific_judgment_accepted"])
            self.assertFalse(merged["llm_verdict_consumed"])
            self.assertIsNone(merged["llm_durable_consumer"])

    def test_live_compatible_response_terminalizes_attempt_only_after_consumer(self):
        payload = dict(self.outputs["placeholder_support"])
        payload["quoted_trigger"] = PASSAGE
        payload["exact_evidence_spans"] = [PASSAGE]
        with mock.patch.object(
            evidence_audit,
            "llm_judge_http_post",
            return_value=_Response(payload),
        ):
            outcome = evidence_audit.run_scoped_llm_json_call(
                stage="final_judge",
                sample="Phi29",
                claim_id=CLAIM_ID,
                claim_type="lifestyle_safety",
                model="contract-model",
                prompt="contract test",
                response_schema=evidence_audit.LLM_JUDGE_RESPONSE_SCHEMA,
                validator=evidence_audit.validate_llm_judge_response,
                refresh_cache=True,
                timeout_seconds=1,
                request_key="live-compatible-contract",
                plan_event_id="contract-plan-1",
            )
        self.assertEqual(outcome["status"], "ok")
        item = self.item()
        item["llm_attempt_ids"] = outcome["attempt_ids"]
        item["llm_attempt_statuses"] = outcome["attempt_statuses"]
        merged = evidence_audit.merge_llm_judge_result(
            item, outcome["result"], "contract-model"
        )
        evidence_audit.record_llm_judge_event(
            merged, "Phi29", "lifestyle_safety"
        )
        attempt = evidence_audit.LLM_JUDGE_ATTEMPT_EVENTS[0]
        self.assertTrue(attempt["transport_succeeded"])
        self.assertTrue(attempt["structured_output_parsed"])
        self.assertTrue(attempt["scientific_judgment_accepted"])
        self.assertTrue(attempt["scientific_work_completed"])
        self.assertEqual(
            attempt["durable_consumer"],
            {"consumer_type": "material_leaf", "consumer_id": CLAIM_ID},
        )


if __name__ == "__main__":
    unittest.main()
