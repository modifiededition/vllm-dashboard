"""FastAPI application serving the vLLM dashboard UI and metrics API."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from typing import Optional

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, Response

from collector import VLLMCollector

# Populated by main.py before uvicorn starts
collector: VLLMCollector = None  # type: ignore[assignment]

TEMPLATES_DIR = Path(__file__).parent / "templates"


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(collector.start())
    yield
    await collector.stop()
    task.cancel()


app = FastAPI(title="vLLM Dashboard", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html = (TEMPLATES_DIR / "dashboard.html").read_text()
    return HTMLResponse(html)


@app.get("/api/data")
async def get_data():
    return collector.get_current_data()


@app.get("/api/export/csv")
async def export_csv(
    start: Optional[float] = Query(None, description="Start unix timestamp"),
    end: Optional[float] = Query(None, description="End unix timestamp"),
):
    csv_data = collector.export_csv(start_ts=start, end_ts=end)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="vllm_metrics_{ts}.csv"'},
    )
