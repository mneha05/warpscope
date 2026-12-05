"""HTTP API for Kernel Golf.

    GET  /golf/challenges                 the course: sizes, signatures, blurbs
    GET  /golf/{challenge}/leaderboard    best run per player, fastest first
    POST /golf/{challenge}/submit         check, time and rank a kernel (blocking)
    GET  /golf/entries/{id}               one entry with its source
    GET  /golf/entries/{id}/trace         the entry's .wscope replay

    uvicorn api:app --app-dir golf --host 0.0.0.0 --port 8001

Submissions run one at a time so timings never share the GPU.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checker import Result, check, load_challenges  # noqa: E402
from leaderboard import Leaderboard  # noqa: E402


class Submission(BaseModel):
    name: str = Field(..., min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_.\- ]+$")
    source: str = Field(..., max_length=64_000)


def create_app(checker: Callable[[str, str], Result] = check,
               board: Leaderboard | None = None) -> FastAPI:
    app = FastAPI(title="Warpscope Kernel Golf", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("WSCOPE_CORS", "*").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    lb = board or Leaderboard(os.environ.get("WSCOPE_GOLF_DB", HERE / "leaderboard.sqlite"))
    challenges = load_challenges()
    gpu = threading.Lock()

    def course(name: str) -> dict:
        if name not in challenges:
            raise HTTPException(404, f"no challenge named {name!r}")
        return challenges[name]

    @app.get("/golf/challenges")
    def list_challenges():
        return [{"id": k, "title": c["title"], "blurb": c["blurb"], "signature": c["signature"],
                 "grid": c["launch"]["grid"], "block": c["launch"]["block"]} for k, c in challenges.items()]

    @app.get("/golf/{challenge}/leaderboard")
    def leaderboard(challenge: str, limit: int = 50):
        course(challenge)
        return [e.to_dict() for e in lb.top(challenge, min(max(limit, 1), 200))]

    @app.post("/golf/{challenge}/submit")
    def submit(challenge: str, sub: Submission):
        course(challenge)
        with gpu:
            r = checker(challenge, sub.source)
        if not r.ok:
            raise HTTPException(422, r.detail)
        rank = lb.submit(challenge, sub.name, sub.source, r.time_ms, r.spread_ms, r.speedup_vs_ref, r.trace)
        return {"rank": rank, "time_ms": r.time_ms, "spread_ms": r.spread_ms, "speedup_vs_ref": r.speedup_vs_ref,
                "percentile": lb.percentile(challenge, r.time_ms), "has_trace": r.trace is not None}

    @app.get("/golf/entries/{entry_id}")
    def entry(entry_id: int):
        got = lb.get(entry_id)
        if got is None:
            raise HTTPException(404, "no such entry")
        e, source = got
        return e.to_dict() | {"source": source, "trace": f"/golf/entries/{e.id}/trace" if e.trace else None}

    @app.get("/golf/entries/{entry_id}/trace")
    def trace(entry_id: int):
        got = lb.get(entry_id)
        if got is None or not got[0].trace or not Path(got[0].trace).is_file():
            raise HTTPException(404, "no replay for this entry")
        return FileResponse(got[0].trace, media_type="application/octet-stream",
                            filename=f"golf-{got[0].challenge}-{entry_id}.wscope")

    return app


if os.environ.get("WSCOPE_GOLF_NOAPP") != "1":  # tests build their own app
    app = create_app()
