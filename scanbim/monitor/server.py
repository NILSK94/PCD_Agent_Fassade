"""HTTP API + static GUI of the evaluation monitor (read-only with respect to runs)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

WEB = Path(__file__).resolve().parent / "web"


def create_app(monitor):
    app = FastAPI(title="ScanBIM Evaluation Monitor")

    @app.middleware("http")
    async def local_only(request, call_next):
        if request.url.hostname not in ("127.0.0.1", "localhost", "::1"):
            return JSONResponse({"detail": "local service"}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "read-only service"}, status_code=405)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/status")
    def status():
        return {"version": monitor.version, "queue": monitor.queue_info, "runs": len(monitor.runs),
                "results_export": monitor.export_info}

    @app.get("/api/datasets")
    def datasets():
        return monitor.datasets()

    @app.get("/api/dataset/{name}")
    def dataset(name: str):
        return monitor.dataset(None if name == "__all__" else name)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        try:
            return monitor.timeline(run_id)
        except KeyError:
            raise HTTPException(404, "run not found")

    @app.get("/api/runs/{run_id}/analysis")
    def run_analysis(run_id: str):
        try:
            return monitor.analysis(run_id)
        except KeyError:
            raise HTTPException(404, "run not found")

    @app.get("/api/overview")
    def overview(dataset: str | None = None):
        return monitor.overview(None if dataset in (None, "__all__") else dataset)

    @app.get("/api/results")
    def results(experiment: str | None = None):
        return JSONResponse(json.loads(json.dumps(monitor.results(experiment or None), default=float)))

    @app.get("/api/results/export.csv")
    def results_csv(table: str = "geometry", experiment: str | None = None):
        from .results import csv_export
        text = csv_export(monitor.results(experiment or None), table)
        if text is None:
            raise HTTPException(404, "unknown table")
        return StreamingResponse(iter([text]), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="results_{table}.csv"'})

    @app.get("/api/knowledge/analysis")
    def knowledge_analysis(experiment: str | None = None):
        return JSONResponse(json.loads(json.dumps(monitor.kg_analysis(experiment or None), default=float)))

    @app.get("/api/knowledge")
    def knowledge():
        kb = monitor.knowledge()
        index = monitor.knowledge_dir / "checkpoints" / "index.json"
        files = json.loads(index.read_text(encoding="utf-8"))["checkpoints"] if index.is_file() else []
        return {**kb, "checkpoint_files": files}

    @app.get("/api/knowledge/source")
    def knowledge_source(tool: str, version: str | None = None):
        from .knowledge import tool_source
        out = tool_source(monitor.knowledge(), tool, version)
        if out is None:
            raise HTTPException(404, "tool not in the knowledge base")
        return out

    @app.get("/api/knowledge/checkpoints/{name}")
    def knowledge_checkpoint(name: str):
        path = monitor.knowledge_dir / "checkpoints" / name
        if Path(name).name != name or not name.endswith(".json") or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/json")

    @app.get("/api/runs/{run_id}/views/{name}")
    def view(run_id: str, name: str):
        path = monitor.view_file(run_id, name)
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png")

    @app.get("/api/stream")
    async def stream(request: Request):
        async def events():
            seen = -1
            while not await request.is_disconnected():
                if monitor.version != seen:
                    seen = monitor.version
                    yield f"data: {json.dumps({'version': seen, 'queue': monitor.queue_info, 'export': monitor.export_info})}\n\n"
                else:
                    yield ": keepalive\n\n"
                await asyncio.sleep(1.0)
        return StreamingResponse(events(), media_type="text/event-stream")

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
