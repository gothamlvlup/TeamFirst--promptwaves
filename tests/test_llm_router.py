"""Unit tests for LLM router JSON parsing, local endpoint retry, and error reporting."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from backend.agents.debate import _validate_judge_payload, _validate_specialist_payload
from backend.llm_router import TieredLLMRouter, extract_json_payload


class FakePostResponse:
    """Minimal mock HTTP POST response."""

    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class LLMRouterTests(unittest.TestCase):
    """Verify markdown JSON fence stripping, local Ollama retry, and schema normalization."""

    def test_extract_json_payload_handles_fences_and_prose(self) -> None:
        fenced = 'Here is the result:\n```json\n{"stance": "bullish", "claims": []}\n```'
        parsed = extract_json_payload(fenced)
        self.assertEqual(parsed["stance"], "bullish")

    def test_local_endpoint_retries_without_response_format_on_500(self) -> None:
        call_bodies: list[dict] = []

        def fake_post(url: str, headers=None, json=None, timeout=None):
            del url, headers, timeout
            call_bodies.append(dict(json or {}))
            if len(call_bodies) == 1:
                return FakePostResponse(
                    status_code=500,
                    text='{"error":{"message":"json_object format failed"}}',
                )
            return FakePostResponse(
                status_code=200,
                payload={"choices": [{"message": {"content": '{"is_injection": false}'}}]},
            )

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "ollama",
                "OPENAI_BASE_URL": "http://127.0.0.1:11434/v1",
            },
        ), patch("backend.llm_router.requests.post", side_effect=fake_post):
            router = TieredLLMRouter(
                cheap_model="qwen2.5:7b",
                debate_model="qwen2.5:7b",
                provider="openai",
            )
            self.assertTrue(router.is_local_endpoint)
            result = router.complete_json(
                tier="cheap",
                task_name="test_retry",
                system_prompt="sys",
                user_prompt="usr",
            )
            self.assertFalse(result["is_injection"])
            self.assertEqual(len(call_bodies), 2)
            self.assertIn("response_format", call_bodies[0])
            self.assertNotIn("response_format", call_bodies[1])

    def test_surfaces_server_error_body_when_500_persists(self) -> None:
        def always_500(url: str, headers=None, json=None, timeout=None):
            del url, headers, json, timeout
            return FakePostResponse(
                status_code=500,
                text='{"error":{"message":"model runner has unexpectedly stopped due to memory"}}',
            )

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "ollama",
                "OPENAI_BASE_URL": "http://127.0.0.1:11434/v1",
            },
        ), patch("backend.llm_router.requests.post", side_effect=always_500):
            router = TieredLLMRouter(
                cheap_model="qwen2.5:7b",
                debate_model="qwen2.5:7b",
                provider="openai",
            )
            with self.assertRaises(RuntimeError) as context:
                router.complete_json("cheap", "test_err", "sys", "usr")
            self.assertIn("model runner has unexpectedly stopped", str(context.exception))

    def test_normalizes_llm_payload_quirks(self) -> None:
        specialist = _validate_specialist_payload(
            {
                "stance": "BULLISH",
                "summary": "Margin expanded strongly.",
                "claims": [{"claim": "Margin rose", "doc_id": "D1", "verbatim_quote": "Margin expanded 140 bps.", "trust_tier": "tier 1"}],
            },
            agent_role="fundamental_bull",
            company_code="RELIANCE.NS",
        )
        self.assertEqual(specialist.stance, "bullish")
        self.assertEqual(specialist.claims[0].trust_tier.value, "TIER_1")

        judge = _validate_judge_payload(
            {"conviction_score": "+2", "directional_thesis": "Constructive thesis supported by filings."},
            company_code="RELIANCE.NS",
        )
        self.assertEqual(judge.conviction_score, 2)


if __name__ == "__main__":
    unittest.main()
