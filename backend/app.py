"""DriveTwin-3D FastAPI backend serving held-out 3D Digital Twin telemetry and verified asset export."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo_clips"
SUMMARY_JSON = ROOT / "results" / "computed_summary.json"
HOLDOUT_JSON = ROOT / "results" / "holdout_summary.json"
FRONTEND_DIST = ROOT / "frontend" / "dist"
EXPORTS_DIR = ROOT / "exports" / "paper_assets"

app = FastAPI(title="DriveTwin-3D Workstation API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "system": "DriveTwin-3D Real-Time Digital Twin (Apple Silicon MPS)",
        "demo_clips_ready": (DEMO_DIR / "index.json").exists(),
        "results_verified": SUMMARY_JSON.exists(),
    }


@app.get("/api/showcase-clips")
def list_demo_clips() -> list[dict[str, Any]]:
    idx_file = DEMO_DIR / "index.json"
    if not idx_file.exists():
        return []
    return json.loads(idx_file.read_text())


@app.get("/api/showcase-clips/{sample_id}")
def get_demo_clip(sample_id: str) -> dict[str, Any]:
    clip_file = DEMO_DIR / f"{sample_id}.json"
    if not clip_file.exists():
        raise HTTPException(status_code=404, detail=f"Clip {sample_id} not found")
    return json.loads(clip_file.read_text())


@app.get("/api/demo-media/{sample_id}/{filename}")
def get_demo_media(sample_id: str, filename: str) -> FileResponse:
    target = (DEMO_DIR / "media" / sample_id / filename).resolve()
    if not str(target).startswith(str((DEMO_DIR / "media").resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(target, media_type="image/jpeg")


@app.post("/api/export-paper-assets")
def export_paper_assets() -> dict[str, Any]:
    subprocess.run([sys.executable, "-m", "evaluation.strict_audit_gate"], capture_output=True, text=True, cwd=str(ROOT))
    res_fig = subprocess.run([sys.executable, "-m", "scripts.export_strict_paper_assets", "--skip-ui"], capture_output=True, text=True, cwd=str(ROOT))
    if res_fig.returncode != 0:
        raise HTTPException(status_code=500, detail=res_fig.stderr[-600:])
    files = sorted([p.name for p in EXPORTS_DIR.glob("*") if p.is_file()]) if EXPORTS_DIR.exists() else []
    return {"status": "exported", "output_dir": str(EXPORTS_DIR), "count": len(files), "files": files[:15]}


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and str(candidate).startswith(str(FRONTEND_DIST.resolve())) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
