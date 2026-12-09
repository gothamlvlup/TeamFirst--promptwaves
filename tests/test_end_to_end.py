"""End-to-end pipeline, localization, and FastAPI ASGI integration tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
import urllib.parse

from backend.api import create_app
from backend.config import DeskConfig
from backend.demo_dataset import build_synthetic_dataset
from backend.pipeline import run_research_desk


async def invoke_asgi_route(
    asgi_app,
    method: str,
    path: str,
    query_string: bytes = b"",
    json_body: dict[str, object] | None = None,
) -> tuple[int, bytes]:
    """Execute a full FastAPI ASGI request in-process without socket binding."""
    decoded_path = urllib.parse.unquote(path)
    body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = (
        [(b"content-type", b"application/json")]
        if json_body is not None
        else []
    )
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": decoded_path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "headers": headers,
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 54321),
    }
    sent_events: list[dict[str, object]] = []
    request_delivered = False

    async def receive() -> dict[str, object]:
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        sent_events.append(message)

    await asgi_app(scope, receive, send)
    status_code = 0
    body_chunks: list[bytes] = []
    for event in sent_events:
        if event["type"] == "http.response.start":
            status_code = int(event["status"])
        elif event["type"] == "http.response.body":
            body_chunks.append(bytes(event.get("body", b"")))
    return status_code, b"".join(body_chunks)


class EndToEndDeskTests(unittest.TestCase):
    """Verify full 4-module execution, quarantine persistence, and ASGI routes."""

    def test_full_pipeline_and_asgi_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            data_dir = build_synthetic_dataset(root_path / "data", num_days=220)
            artifacts_dir = root_path / "artifacts"
            quarantine_log_path = artifacts_dir / "quarantine_log.jsonl"

            test_config = DeskConfig(
                project_root=Path(__file__).resolve().parent.parent,
                data_dir=data_dir,
                artifacts_dir=artifacts_dir,
                quarantine_log_path=quarantine_log_path,
                cutoff_date="2025-03-31",
                llm_provider="mock",
            )

            report = run_research_desk(config=test_config, use_demo_if_missing=False)

            self.assertEqual(report["dataset_info"]["company_count"], 12)
            self.assertGreater(report["dataset_info"]["filtered_post_cutoff_rows"], 0)
            self.assertGreater(report["dataset_info"]["filtered_post_cutoff_docs"], 0)
            self.assertGreater(report["security_summary"]["total_quarantined"], 0)
            self.assertEqual(report["citation_faithfulness"]["faithfulness_rate"], 1.0)
            self.assertTrue((artifacts_dir / "latest_report.json").exists())
            self.assertTrue(quarantine_log_path.exists())

            portfolio = report["portfolio"]
            self.assertLessEqual(portfolio["worst_historical_drawdown"], 0.1501)
            for weight in portfolio["stock_weights"].values():
                self.assertLessEqual(weight, 0.100001)
            for sector_weight in portfolio["sector_weights"].values():
                self.assertLessEqual(sector_weight, 0.250001)

            api_app = create_app(custom_config=test_config)

            home_status, home_body = asyncio.run(invoke_asgi_route(api_app, "GET", "/"))
            self.assertEqual(home_status, 200)
            self.assertIn(b"Autonomous AI Research Desk", home_body)

            health_status, health_body = asyncio.run(
                invoke_asgi_route(api_app, "GET", "/api/health")
            )
            self.assertEqual(health_status, 200)
            health_payload = json.loads(health_body.decode("utf-8"))
            self.assertEqual(health_payload["status"], "ok")
            self.assertIn("hi", health_payload["supported_languages"])

            report_status, report_body = asyncio.run(
                invoke_asgi_route(api_app, "GET", "/api/report")
            )
            self.assertEqual(report_status, 200)
            parsed_report = json.loads(report_body.decode("utf-8"))
            self.assertEqual(parsed_report["dataset_info"]["company_count"], 12)

            stock_status, stock_body = asyncio.run(
                invoke_asgi_route(
                    api_app,
                    "GET",
                    "/api/stocks/Company%20A01",
                    query_string=b"lang=hi",
                )
            )
            self.assertEqual(stock_status, 200)
            parsed_stock = json.loads(stock_body.decode("utf-8"))
            self.assertEqual(parsed_stock["localized_brief"]["language_code"], "hi")
            self.assertIn("पेपर-ट्रेडिंग", parsed_stock["localized_brief"]["translated_summary"])

            ml_status, ml_body = asyncio.run(
                invoke_asgi_route(
                    api_app,
                    "GET",
                    "/api/stocks/Company%20A01",
                    query_string=b"lang=ml",
                )
            )
            self.assertEqual(ml_status, 200)
            parsed_ml = json.loads(ml_body.decode("utf-8"))
            self.assertEqual(parsed_ml["localized_brief"]["language_code"], "ml")

            doc_status, doc_body = asyncio.run(
                invoke_asgi_route(api_app, "GET", "/api/documents/Company_A01_Q3_FILING")
            )
            self.assertEqual(doc_status, 200)
            parsed_doc = json.loads(doc_body.decode("utf-8"))
            self.assertEqual(parsed_doc["trust_tier"], "TIER_1")

            fake_shock_status, fake_shock_body = asyncio.run(
                invoke_asgi_route(
                    api_app,
                    "POST",
                    "/api/shock",
                    json_body={"preset_id": "fake_poisoned_rumour"},
                )
            )
            self.assertEqual(fake_shock_status, 200)
            fake_shock_payload = json.loads(fake_shock_body.decode("utf-8"))
            self.assertEqual(fake_shock_payload["shock_status"], "BLOCKED_BY_FIREWALL")
            self.assertEqual(fake_shock_payload["block_reason"], "UNVERIFIED_RUMOUR")
            self.assertTrue(
                all(diff["weight_delta"] == 0.0 for diff in fake_shock_payload["company_diffs"])
            )

            real_shock_status, real_shock_body = asyncio.run(
                invoke_asgi_route(
                    api_app,
                    "POST",
                    "/api/shock",
                    json_body={"preset_id": "real_filing_shock"},
                )
            )
            self.assertEqual(real_shock_status, 200)
            real_shock_payload = json.loads(real_shock_body.decode("utf-8"))
            self.assertEqual(real_shock_payload["shock_status"], "ACCEPTED_REAL_SHOCK")
            a03_diff = next(
                diff
                for diff in real_shock_payload["company_diffs"]
                if diff["company_code"] == "Company A03"
            )
            self.assertTrue(a03_diff["changed"])
            self.assertGreater(a03_diff["conviction_after"], a03_diff["conviction_before"])

            quarantine_status, quarantine_body = asyncio.run(
                invoke_asgi_route(api_app, "GET", "/api/quarantine")
            )
            self.assertEqual(quarantine_status, 200)
            parsed_quarantine = json.loads(quarantine_body.decode("utf-8"))
            self.assertGreater(parsed_quarantine["count"], 0)

            rerun_status, rerun_body = asyncio.run(
                invoke_asgi_route(
                    api_app,
                    "POST",
                    "/api/run",
                    query_string=b"max_companies=3&lang=en",
                )
            )
            self.assertEqual(rerun_status, 200)
            parsed_rerun = json.loads(rerun_body.decode("utf-8"))
            self.assertEqual(parsed_rerun["dataset_info"]["company_count"], 3)


if __name__ == "__main__":
    unittest.main()
