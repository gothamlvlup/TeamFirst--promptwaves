"""Tiered LLM router separating cheap ingestion/translation calls from strong debate calls."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import threading
import time
import requests

JSON_BLOCK_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ModelUsageEntry:
    """Single LLM call telemetry for routing and cost audit."""

    tier: str
    provider: str
    model_name: str
    task_name: str
    input_chars: int
    output_chars: int
    estimated_cost_usd: float
    latency_ms: float


@dataclass
class CostLedger:
    """Tracks tiered model routing usage and estimated cost across a run."""

    entries: list[ModelUsageEntry] = field(default_factory=list)

    def record(self, entry: ModelUsageEntry) -> None:
        self.entries.append(entry)

    def summary(self) -> dict[str, object]:
        total_cost = sum(item.estimated_cost_usd for item in self.entries)
        cheap_calls = sum(1 for item in self.entries if item.tier == "cheap")
        strong_calls = sum(1 for item in self.entries if item.tier == "strong")
        return {
            "total_calls": len(self.entries),
            "cheap_tier_calls": cheap_calls,
            "strong_tier_calls": strong_calls,
            "estimated_total_cost_usd": round(total_cost, 6),
        }


def extract_json_payload(raw_text: str) -> dict[str, object]:
    """Parse JSON from raw LLM output, stripping markdown code fences if present."""
    stripped = raw_text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced_match = JSON_BLOCK_PATTERN.search(stripped)
    if fenced_match:
        parsed = json.loads(fenced_match.group(1))
        if isinstance(parsed, dict):
            return parsed

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        parsed = json.loads(stripped[first_brace : last_brace + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Model output did not contain a valid JSON object: {stripped[:200]}")


class TieredLLMRouter:
    """Routes cheap vs. strong reasoning requests with safe offline mock fallback."""

    def __init__(
        self,
        cheap_model: str = "gemini-2.5-flash",
        debate_model: str = "gemini-2.5-pro",
        provider: str = "auto",
        timeout_seconds: int | None = None,
    ) -> None:
        self.cheap_model = cheap_model
        self.debate_model = debate_model
        self.ledger = CostLedger()
        self.provider = self._resolve_provider(provider)
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().lower()
        self.is_local_endpoint = self.provider == "openai" and (
            "127.0.0.1" in base_url or "localhost" in base_url
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else (120 if self.is_local_endpoint else 45)
        )
        self._local_lock = threading.Lock()

    def _resolve_provider(self, requested_provider: str) -> str:
        normalized = requested_provider.strip().lower()
        if normalized != "auto":
            return normalized
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return "mock"

    def model_for_tier(self, tier: str) -> str:
        """Select model identifier based on routing tier."""
        if tier == "cheap":
            return self.cheap_model
        if tier == "strong":
            return self.debate_model
        raise ValueError(f"Unknown model tier: {tier}")

    def complete_json(
        self,
        tier: str,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        mock_response_fn: callable | None = None,
    ) -> dict[str, object]:
        """Execute a structured JSON completion using the appropriate routing tier."""
        model_name = self.model_for_tier(tier)
        start_time = time.perf_counter()

        if self.provider == "mock":
            payload = mock_response_fn() if mock_response_fn is not None else {}
            serialized = json.dumps(payload)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            self.ledger.record(
                ModelUsageEntry(
                    tier=tier,
                    provider="mock",
                    model_name=f"mock-{tier}",
                    task_name=task_name,
                    input_chars=len(system_prompt) + len(user_prompt),
                    output_chars=len(serialized),
                    estimated_cost_usd=0.0,
                    latency_ms=round(elapsed_ms, 2),
                )
            )
            return payload

        raw_text = self._dispatch_completion(
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expect_json=True,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        cost_per_million_chars = 0.0 if self.is_local_endpoint else (0.08 if tier == "cheap" else 1.25)
        estimated_cost = (
            (len(system_prompt) + len(user_prompt) + len(raw_text)) / 1_000_000.0
        ) * cost_per_million_chars
        self.ledger.record(
            ModelUsageEntry(
                tier=tier,
                provider=self.provider,
                model_name=model_name,
                task_name=task_name,
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=len(raw_text),
                estimated_cost_usd=round(estimated_cost, 6),
                latency_ms=round(elapsed_ms, 2),
            )
        )
        return extract_json_payload(raw_text)

    def complete_text(
        self,
        tier: str,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        mock_response_fn: callable | None = None,
    ) -> str:
        """Execute a plain-text completion (for summaries/translations) via routing tier."""
        model_name = self.model_for_tier(tier)
        start_time = time.perf_counter()

        if self.provider == "mock":
            result_text = mock_response_fn() if mock_response_fn is not None else ""
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            self.ledger.record(
                ModelUsageEntry(
                    tier=tier,
                    provider="mock",
                    model_name=f"mock-{tier}",
                    task_name=task_name,
                    input_chars=len(system_prompt) + len(user_prompt),
                    output_chars=len(result_text),
                    estimated_cost_usd=0.0,
                    latency_ms=round(elapsed_ms, 2),
                )
            )
            return result_text

        result_text = self._dispatch_completion(
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expect_json=False,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        cost_per_million_chars = 0.0 if self.is_local_endpoint else (0.08 if tier == "cheap" else 1.25)
        estimated_cost = (
            (len(system_prompt) + len(user_prompt) + len(result_text)) / 1_000_000.0
        ) * cost_per_million_chars
        self.ledger.record(
            ModelUsageEntry(
                tier=tier,
                provider=self.provider,
                model_name=model_name,
                task_name=task_name,
                input_chars=len(system_prompt) + len(user_prompt),
                output_chars=len(result_text),
                estimated_cost_usd=round(estimated_cost, 6),
                latency_ms=round(elapsed_ms, 2),
            )
        )
        return result_text

    def _dispatch_completion(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
    ) -> str:
        if self.provider == "gemini":
            return self._call_gemini(model_name, system_prompt, user_prompt, expect_json)
        if self.provider == "openai":
            if self.is_local_endpoint:
                # Serialize local model runner calls (e.g. Ollama) so parallel agents don't OOM/500 it
                with self._local_lock:
                    return self._call_openai(model_name, system_prompt, user_prompt, expect_json)
            return self._call_openai(model_name, system_prompt, user_prompt, expect_json)
        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
    ) -> str:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        generation_config: dict[str, object] = {"temperature": 0.1}
        if expect_json:
            generation_config["responseMimeType"] = "application/json"

        request_body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        response = requests.post(
            endpoint,
            json=request_body,
            timeout=self.timeout_seconds,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Gemini HTTP {response.status_code}: {response.text[:400]}"
            )
        payload = response.json()
        return str(payload["candidates"][0]["content"]["parts"][0]["text"]).strip()

    def _call_openai(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
    ) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        endpoint = f"{base_url}/chat/completions"

        def post_once(include_json_format: bool) -> requests.Response:
            request_body: dict[str, object] = {
                "model": model_name,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if include_json_format:
                request_body["response_format"] = {"type": "json_object"}
            return requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                json=request_body,
                timeout=self.timeout_seconds,
            )

        response = post_once(include_json_format=expect_json)
        if response.status_code == 500 and self.is_local_endpoint:
            # Retry once without response_format in case local Ollama runner choked on JSON grammar
            time.sleep(0.5)
            response = post_once(include_json_format=False)

        if response.status_code >= 400:
            raise RuntimeError(
                f"LLM HTTP {response.status_code} ({endpoint}, model={model_name}): "
                f"{response.text[:400]}"
            )
        payload = response.json()
        return str(payload["choices"][0]["message"]["content"]).strip()
