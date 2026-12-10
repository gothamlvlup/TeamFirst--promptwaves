"""FastAPI server exposing research desk endpoints and serving the React + TS UI."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from backend.config import EDUCATIONAL_DISCLAIMER, DeskConfig, load_config
from backend.explainability import (
    SUPPORTED_LANGUAGES,
    RetailCompanyBrief,
    localize_retail_brief,
)
from backend.llm_router import TieredLLMRouter
from backend.pipeline import run_research_desk
from backend.shock_engine import SHOCK_PRESETS, inject_live_shock_and_diff


class ShockRequest(BaseModel):
    """Request payload for injecting a live market shock or poisoned document."""

    preset_id: str | None = None
    company_code: str | None = None
    source_type: str | None = None
    title: str | None = None
    text: str | None = None
    is_macro: bool = False


def create_app(custom_config: DeskConfig | None = None) -> FastAPI:
    """Create the FastAPI application with lazy report initialization."""
    active_config = custom_config if custom_config is not None else load_config()
    app = FastAPI(
        title="Autonomous AI Research Desk",
        description="Educational anonymised Indian equity research desk API",
        version="0.2.0",
    )
    state: dict[str, Any] = {"report": None}

    dist_dir = active_config.project_root / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    def get_or_build_report() -> dict[str, object]:
        if state["report"] is not None:
            return state["report"]
        real_data_present = any(
            (active_config.data_dir / f"prices{ext}").exists()
            for ext in (".parquet", ".csv", ".json")
        )
        cached_path = active_config.artifacts_dir / "latest_report.json"
        if cached_path.exists():
            loaded = json.loads(cached_path.read_text(encoding="utf-8"))
            is_stale_demo = bool(
                real_data_present
                and loaded.get("dataset_info", {}).get("is_synthetic_demo")
            )
            if not is_stale_demo and "source_documents" in loaded:
                state["report"] = loaded
                return loaded
        generated = run_research_desk(config=active_config)
        state["report"] = generated
        return generated

    @app.get("/")
    def serve_dashboard() -> FileResponse:
        built_index = dist_dir / "index.html"
        fallback_index = active_config.project_root / "frontend" / "index.html"
        target_path = built_index if built_index.exists() else fallback_index
        if not target_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard HTML not found.")
        return FileResponse(target_path)

    @app.get("/api/health")
    def health_check() -> dict[str, object]:
        return {
            "status": "ok",
            "educational_disclaimer": EDUCATIONAL_DISCLAIMER,
            "supported_languages": {
                code: label for code, (label, locale) in SUPPORTED_LANGUAGES.items()
            },
        }

    @app.get("/api/report")
    def get_report() -> JSONResponse:
        return JSONResponse(content=get_or_build_report())

    @app.post("/api/run")
    def trigger_run(
        lang: str = Query(default="en"),
        max_companies: int | None = Query(default=None, ge=1, le=100),
        data_mode: str = Query(default="anonymised"),
        tickers: str | None = Query(default=None),
    ) -> JSONResponse:
        parsed_tickers = (
            [item.strip() for item in tickers.split(",") if item.strip()]
            if tickers
            else None
        )
        try:
            fresh_report = run_research_desk(
                config=active_config,
                max_companies=max_companies,
                language_code=lang,
                data_mode=data_mode,
                tickers=parsed_tickers,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        state["report"] = fresh_report
        return JSONResponse(content=fresh_report)

    @app.get("/api/stocks/{company_code}")
    def get_company_detail(
        company_code: str,
        lang: str = Query(default="en"),
    ) -> JSONResponse:
        report = get_or_build_report()
        companies = report.get("companies", [])
        matching_entry = None
        for entry in companies:
            if entry["company_code"].lower() == company_code.strip().lower():
                matching_entry = dict(entry)
                break
        if matching_entry is None:
            raise HTTPException(status_code=404, detail=f"Unknown company: {company_code}")

        normalized_lang = lang.strip().lower()
        existing_localized = matching_entry.get("localized_brief", {})
        if normalized_lang != existing_localized.get("language_code"):
            raw_brief = matching_entry["retail_brief"]
            brief_obj = RetailCompanyBrief(**raw_brief)
            router = TieredLLMRouter(
                cheap_model=active_config.cheap_model,
                debate_model=active_config.debate_model,
                provider=active_config.llm_provider,
            )
            translated = localize_retail_brief(brief_obj, normalized_lang, router)
            matching_entry["localized_brief"] = asdict(translated)

        return JSONResponse(content=matching_entry)

    @app.get("/api/documents/{doc_id}")
    def get_source_document(doc_id: str) -> JSONResponse:
        report = get_or_build_report()
        source_docs = report.get("source_documents", {})
        document = source_docs.get(doc_id)
        if document is None:
            raise HTTPException(status_code=404, detail=f"Document not found or quarantined: {doc_id}")
        return JSONResponse(content=document)

    @app.get("/api/quarantine")
    def get_quarantine_log() -> JSONResponse:
        log_path: Path = active_config.quarantine_log_path
        if not log_path.exists():
            get_or_build_report()
        entries: list[dict[str, object]] = []
        if log_path.exists():
            for raw_line in log_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if stripped:
                    entries.append(json.loads(stripped))
        return JSONResponse(
            content={
                "count": len(entries),
                "educational_disclaimer": EDUCATIONAL_DISCLAIMER,
                "entries": entries,
            }
        )

    @app.get("/api/shock/presets")
    def list_shock_presets() -> JSONResponse:
        presets = [
            {
                "preset_id": preset_id,
                "label": details["label"],
                "company_code": details["company_code"],
                "source_type": details["source_type"],
                "title": details["title"],
                "text": details["text"],
                "is_macro": details["is_macro"],
            }
            for preset_id, details in SHOCK_PRESETS.items()
        ]
        return JSONResponse(content={"presets": presets})

    @app.post("/api/shock")
    def run_live_shock(request: ShockRequest) -> JSONResponse:
        baseline = get_or_build_report()
        try:
            diff_result = inject_live_shock_and_diff(
                baseline_report=baseline,
                config=active_config,
                preset_id=request.preset_id,
                company_code=request.company_code,
                source_type=request.source_type,
                title=request.title,
                text=request.text,
                is_macro=request.is_macro,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=diff_result)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=False)
