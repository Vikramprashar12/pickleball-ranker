"""The web server: takes uploads from the phone and serves results."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi import Path as UrlPath
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .court import Court
from .ranking import leaderboard
from .store import MAX_PARTS, NotFound, Store
from .worker import Worker, rally_clip, rescore

WEB = Path(__file__).resolve().parents[2] / "web"
MAX_CHUNK = 64 * 1024 * 1024
# Chrome calls its H.264 recordings Matroska, even when asked for WebM.
KINDS = {"video/webm": "webm", "video/mp4": "mp4", "video/x-matroska": "mkv"}

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class CourtIn(BaseModel):
    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class FinishIn(BaseModel):
    chunks: list[Annotated[int, Field(ge=0, le=100_000)]] = Field(
        min_length=1, max_length=MAX_PARTS, description="Number of chunks in each part"
    )


class TrackIn(BaseModel):
    name: Name | None


class VerdictIn(BaseModel):
    ending: Literal["pass", "fail", "void"] | None


def create_app(store: Store, worker: Worker) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker.start()
        yield

    app = FastAPI(title="Pickleball ranker", lifespan=lifespan)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, __: NotFound):
        return JSONResponse({"detail": "No such session"}, 404)

    def require(session_id: str, *statuses: str) -> dict:
        state = store.get(session_id)
        if state["status"] not in statuses:
            raise HTTPException(409, f"The session is already {state['status']}")
        return state

    def video_kind(content_type: str | None) -> str:
        kind = KINDS.get((content_type or "").split(";")[0])
        if not kind:
            raise HTTPException(415, "Send WebM or MP4 video")
        return kind

    async def read_video(request: Request) -> tuple[bytes, str]:
        kind = video_kind(request.headers.get("content-type"))
        data = bytearray()
        async for piece in request.stream():
            data += piece
            if len(data) > MAX_CHUNK:
                raise HTTPException(413, "That piece of video is too large")
        if not data:
            raise HTTPException(400, "The upload was empty")
        return bytes(data), kind

    @app.post("/api/sessions", status_code=201)
    def create():
        return store.create()

    @app.get("/api/sessions")
    def sessions():
        return [
            {k: s[k] for k in ("id", "created", "status")} | {"players": len(s["players"])}
            for s in reversed(store.all())
        ]

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        return store.get(session_id) | {"report": store.report(session_id)}

    @app.post("/api/sessions/{session_id}/players", status_code=201)
    def add_player(
        session_id: str,
        name: Annotated[Name, Form()],
        consent: Annotated[Literal["yes"], Form()],
        clip: UploadFile,
    ):
        """`consent` records that the player agreed to be filmed. There's no way to skip it."""
        require(session_id, "setup")
        kind = video_kind(clip.content_type)
        data = clip.file.read(MAX_CHUNK + 1)
        if not 0 < len(data) <= MAX_CHUNK:
            raise HTTPException(413, "That clip is empty or too large")
        state = store.add_player(session_id, name, data, kind)
        return {"players": [p["name"] for p in state["players"]]}

    @app.put("/api/sessions/{session_id}/court")
    def set_court(session_id: str, body: CourtIn):
        require(session_id, "setup")
        try:
            Court.from_corners(body.corners)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        store.update(session_id, corners=body.corners, frame_size=[body.width, body.height])
        return {"ok": True}

    @app.put("/api/sessions/{session_id}/parts/{part}/chunks/{index}")
    async def chunk(
        session_id: str,
        part: Annotated[int, UrlPath(ge=0, lt=MAX_PARTS)],
        index: Annotated[int, UrlPath(ge=0, le=100_000)],
        request: Request,
    ):
        """Safe to retry: sending a chunk twice just replaces it."""
        require(session_id, "setup")
        data, kind = await read_video(request)
        await run_in_threadpool(store.save_chunk, session_id, part, index, kind, data)
        return {"received": len(data)}

    @app.post("/api/sessions/{session_id}/finish", status_code=202)
    def finish(session_id: str, body: FinishIn):
        state = require(session_id, "setup", "failed")
        if not state["corners"]:
            raise HTTPException(409, "Mark the court corners first")
        if state["status"] == "setup":
            missing = store.missing_chunks(session_id, body.chunks)
            if missing:
                raise HTTPException(409, {"missing": missing[:100]})
        worker.submit(session_id)
        return {"status": "queued"}

    @app.put("/api/sessions/{session_id}/tracks/{track}")
    def name_track(session_id: str, track: int, body: TrackIn):
        names = require(session_id, "done")["names"]
        names.pop(str(track), None)
        if body.name:
            names[str(track)] = body.name
        store.update(session_id, names=names)
        return rescore(store, session_id)

    @app.put("/api/sessions/{session_id}/rallies/{rally}")
    def rule_on_rally(session_id: str, rally: str, body: VerdictIn):
        verdicts = require(session_id, "done")["verdicts"]
        if rally not in {r["id"] for r in store.report(session_id)["rallies"]}:
            raise HTTPException(404, "No such rally")
        verdicts.pop(rally, None)
        if body.ending:
            verdicts[rally] = body.ending
        store.update(session_id, verdicts=verdicts)
        return rescore(store, session_id)

    @app.get("/api/sessions/{session_id}/rallies/{rally}/clip.mp4")
    def clip(session_id: str, rally: str):
        report = store.report(session_id) or {"rallies": []}
        found = next((r for r in report["rallies"] if r["id"] == rally), None)
        if not found:
            raise HTTPException(404, "No such rally")
        return FileResponse(rally_clip(store, session_id, found), media_type="video/mp4")

    @app.get("/api/sessions/{session_id}/tracks/{track}.jpg")
    def thumbnail(session_id: str, track: int):
        path = store.folder(session_id) / "tracks" / f"{track}.jpg"
        if not path.exists():
            raise HTTPException(404, "No picture of that player")
        return FileResponse(path)

    @app.get("/api/leaderboard")
    def ranking():
        reports = [store.report(s["id"]) for s in store.all() if s["status"] == "done"]
        return leaderboard(
            [{p["name"]: p["score"] for p in r["players"] if p["rallies"]} for r in reports if r]
        )

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
