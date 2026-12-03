"""HTTP API for the auto-tune agent.

    POST /jobs          start a job, returns {"id": ...}
    GET  /jobs/{id}     status + step history so far
    GET  /health

    uvicorn wsagent.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .harness import SpecError, validate
from .loop import run_job


class JobRequest(BaseModel):
    source: str = Field(..., max_length=64_000)
    kernel_name: str = Field(..., pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    kernel_file: str = Field("kernel.cu", pattern=r"^[A-Za-z0-9_\-]+\.cuh?$")
    launch: dict[str, Any]
    findings: list[dict[str, Any]] = []
    trace_summary: dict[str, Any] | None = None
    gpu: dict[str, Any] | None = None
    max_steps: int = Field(5, ge=1, le=10)
    min_severity: int = Field(30, ge=0, le=100)
    retrace_baseline: bool = False


def default_proposer():
    from .llm import AnthropicProposer

    return AnthropicProposer()


def default_runner(job: dict):
    from .runner import SandboxRunner

    root = Path(os.environ.get("WSCOPE_WORK", tempfile.gettempdir())) / "wscope-jobs" / job["id"]
    return SandboxRunner(root, job["kernel_file"], job["kernel_name"], job["launch"])


def create_app(proposer_factory: Callable = default_proposer,
               runner_factory: Callable = default_runner, run_inline: bool = False) -> FastAPI:
    app = FastAPI(title="Warpscope agent", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("WSCOPE_CORS", "*").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    jobs: dict[str, dict] = {}
    lock = threading.Lock()
    app.state.jobs = jobs

    def work(job_id: str):
        job = jobs[job_id]
        try:
            result = run_job(
                job["request"] | {"id": job_id},
                proposer_factory(),
                runner_factory(job["request"] | {"id": job_id}),
                max_steps=job["request"]["max_steps"],
                min_severity=job["request"]["min_severity"],
                on_step=lambda s: job["steps"].append(s),
            )
            with lock:
                job.update(state="done", result={k: v for k, v in result.items() if k != "steps"})
        except Exception as e:  # surfaced to the UI, never swallowed
            with lock:
                job.update(state="error", error=f"{type(e).__name__}: {e}")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/jobs", status_code=202)
    def create(req: JobRequest):
        try:
            validate(req.launch)
        except SpecError as e:
            raise HTTPException(422, str(e))
        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {"id": job_id, "state": "running", "request": req.model_dump(), "steps": []}
        if run_inline:
            work(job_id)
        else:
            threading.Thread(target=work, args=(job_id,), daemon=True).start()
        return {"id": job_id}

    @app.get("/jobs/{job_id}")
    def get(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return {k: v for k, v in job.items() if k != "request"}

    return app


app = create_app()
