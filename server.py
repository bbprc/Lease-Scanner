import os
from typing import Optional, Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, HttpUrl

load_dotenv()

from lease_scanner import process_single_link, head_ok

app = FastAPI(title="Lease Scanner API", version="1.0.0")

allow_origins = os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allow_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ScanRequest(BaseModel):
    url: HttpUrl
    format: Optional[str] = "json"
    skip_precheck: Optional[bool] = False
    refresh_cache: Optional[bool] = False
    verify_iffy: Optional[bool] = False

@app.get("/health")
def health():
    """Basic liveness probe."""
    return {"ok": True}

@app.post("/api/scan")
def scan(req: ScanRequest):
    """
    Body: { url, format?: 'json'|'csv', skip_precheck?, refresh_cache?, verify_iffy? }
    Returns: JSON row or single-row CSV of the analysis.
    """

    if not req.skip_precheck and not head_ok(str(req.url)):
        raise HTTPException(status_code=400, detail="Precheck failed or URL not reachable.")

    row: Dict[str, Any] = process_single_link(
        url=str(req.url),
        skip_precheck=True,
        refresh_cache=bool(req.refresh_cache),
        verify_iffy=bool(req.verify_iffy),
    )

    if row.get("status") == "error":
        raise HTTPException(status_code=422, detail=row.get("error_message") or "Processing error")

    fmt = (req.format or "json").lower()
    if fmt == "csv":
        import pandas as pd
        csv_text = pd.DataFrame([row]).to_csv(index=False)

        try:
            from urllib.parse import urlparse
            host = urlparse(str(req.url)).netloc or "result"
        except Exception:
            host = "result"

        headers = {
            "Content-Disposition": f'attachment; filename="{host}.csv"'
        }
        return Response(content=csv_text, media_type="text/csv; charset=utf-8", headers=headers)

    return JSONResponse(row)