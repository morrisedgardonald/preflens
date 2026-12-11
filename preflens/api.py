"""Optional FastAPI service.  Imports cleanly without fastapi installed.

Run with: ``uvicorn preflens.api:app`` (requires the ``api`` extra).
"""
from __future__ import annotations

from typing import Any

from .audit import run_audit
from .records import RecordError, records_from_dicts

try:  # pragma: no cover - exercised only when fastapi is installed
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class AuditRequest(BaseModel):
        records: list[dict[str, Any]]

    app = FastAPI(title="PrefLens", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/audit")
    def audit(request: AuditRequest) -> dict[str, Any]:
        try:
            records = records_from_dicts(request.records)
        except RecordError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return run_audit(records).to_dict()

except ImportError:  # fastapi / pydantic not installed
    app = None  # type: ignore[assignment]
    UNAVAILABLE_MESSAGE = (
        "FastAPI is not installed; install the api extra "
        "(pip install 'preflens[api]') to serve preflens.api:app. "
        "The library and CLI work without it.")
else:
    UNAVAILABLE_MESSAGE = ""
