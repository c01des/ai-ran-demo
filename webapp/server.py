"""
Web server of the demo.

    GET  /                                   the page
    GET  /api/config                         gNBs, limits, sleep modes, scenarios, settings
    GET  /api/results                        the measured benchmark
    POST /api/sessions                       start a simulation for this visitor
    GET  /api/sessions/{id}/stream           state and new history, 4 times per second (SSE)
    GET  /api/sessions/{id}/decisions/{n}    one energy decision
    GET  /api/sessions/{id}/policies/{n}     one policy with its complete chain
    GET  /api/sessions/{id}/outages/{n}      one outage with its scores and signal maps
    PUT  /api/sessions/{id}/clock            play, pause, speed
    POST /api/sessions/{id}/skip             calculate forward
    POST /api/sessions/{id}/reset            start again, choose the scenario

Operator:
    POST   /api/sessions/{id}/failures       take a gNB out of service
    POST   /api/sessions/{id}/mode-requests  ask for a mode, through the Safety Guard
    PUT    /api/sessions/{id}/loops          energy loop and healing loop, on or off
    POST   /api/sessions/{id}/intent         an intent in English
    DELETE /api/sessions/{id}/intent         back to the limits of the configuration

Every input is a number or a value from a short list. The only free text is the
intent: at most 200 characters, read by the parser, never stored and never sent back.
"""

import asyncio
import json
from typing import Annotated, Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, StrictInt

from webapp.demo_session import DayFinished, DemoSession
from webapp.models import Models
from webapp.page_data import ROOT, describe_config, read_results
from webapp.session_store import NoFreeSession, SessionStore
from webapp.simulated_day import NotPossible, SimulatedDay

STATIC = ROOT / "webapp" / "static"
LONGEST_BODY = 2000  # bytes. The longest correct request has about 250
STREAM_INTERVAL_S = 0.25
KEEP_ALIVE_S = 15  # a proxy closes a silent connection

Scenario = Literal["normal_day", "single_failure", "stress_day"]
GnbNumber = Annotated[StrictInt, Field(ge=0, le=99)]


class ScenarioChoice(BaseModel):
    scenario: Scenario


class ClockChoice(BaseModel):
    running: StrictBool
    speed: Literal[1, 10, 60]


class SkipChoice(BaseModel):
    to: Literal["next_hour", "end_of_day"]


class FailureRequest(BaseModel):
    gnb: GnbNumber
    type: Literal["HARDWARE", "INTERFERENCE", "OVERLOAD"]
    duration_ticks: Literal[1, 3, 6, 30, 72]


class ModeRequest(BaseModel):
    gnbs: set[GnbNumber] = Field(min_length=1, max_length=6)
    mode: Literal["active", "shallow_sleep", "deep_sleep", "extreme_deep_sleep"]


class LoopChoice(BaseModel):
    energy: StrictBool
    healing: StrictBool


class IntentText(BaseModel):
    text: str = Field(min_length=1, max_length=200)


def create_app(models: Models, max_sessions: int = 8) -> FastAPI:
    """Build the web application."""
    app = FastAPI(title="AI-RAN Autonomous Operations", docs_url=None, redoc_url=None, openapi_url=None)
    store = SessionStore(models, max_sessions)
    page_config, results = describe_config(models.config, models.facts), read_results()

    def find(session_id: str) -> DemoSession:
        try:
            return store.get(session_id)
        except KeyError:
            raise HTTPException(404, "This simulation does not exist any more.")

    def read(session_id: str, question: Callable[[SimulatedDay], Any]) -> Any:
        try:
            return find(session_id).read(question)
        except IndexError:
            raise HTTPException(404, "There is no entry with this number.")

    def act(session_id: str, action: Callable[[SimulatedDay], Any]) -> Any:
        try:
            return find(session_id).act(action)
        except NotPossible as problem:
            raise HTTPException(409, str(problem))
        except DayFinished:
            raise HTTPException(409, "The day is finished. Press Reset to start it again.")

    @app.middleware("http")
    async def protect(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers or not length.isdigit() or int(length) > LONGEST_BODY:
            if length.isdigit() and int(length) < 50 * LONGEST_BODY:
                await request.body()  # not read = the browser sees a broken connection, not the answer
            response = JSONResponse({"detail": "The request is too long."}, 413)
        else:
            response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config")
    def get_config():
        return page_config

    @app.get("/api/results")
    def get_results():
        return results

    @app.post("/api/sessions", status_code=201)
    def start_session(choice: ScenarioChoice):
        try:
            return {"id": store.create(choice.scenario)}
        except NoFreeSession:
            raise HTTPException(
                503, f"The server is full. Its limit is {store.max_sessions} at the same time. Try again later."
            )

    @app.get("/api/sessions/{session_id}/stream")
    async def stream(session_id: str):
        find(session_id)

        async def messages():
            last, silence = None, 0.0
            while True:
                try:
                    demo = store.get(session_id)
                except KeyError:
                    yield "event: ended\ndata: {}\n\n"
                    return
                await asyncio.to_thread(demo.catch_up)
                message = demo.message(after=last)
                if message:
                    yield f"data: {json.dumps(message, separators=(',', ':'))}\n\n"
                    last, silence = message, 0.0
                elif silence >= KEEP_ALIVE_S:
                    yield ": waiting\n\n"
                    silence = 0.0
                await asyncio.sleep(0.02 if demo.skipping else STREAM_INTERVAL_S)
                silence += STREAM_INTERVAL_S

        return StreamingResponse(
            messages(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/sessions/{session_id}/decisions/{index}")
    def get_decision(session_id: str, index: int):
        return read(session_id, lambda day: day.decision(index))

    @app.get("/api/sessions/{session_id}/policies/{index}")
    def get_policy(session_id: str, index: int):
        return read(session_id, lambda day: day.policy(index))

    @app.get("/api/sessions/{session_id}/outages/{index}")
    def get_outage(session_id: str, index: int):
        return read(session_id, lambda day: day.outage(index))

    @app.post("/api/sessions/{session_id}/failures")
    def inject_failure(session_id: str, wanted: FailureRequest):
        return act(session_id, lambda day: day.inject_failure(
            wanted.gnb, wanted.type, wanted.duration_ticks))

    @app.post("/api/sessions/{session_id}/mode-requests")
    def request_mode(session_id: str, wanted: ModeRequest):
        return act(session_id, lambda day: day.request_mode(sorted(wanted.gnbs), wanted.mode))

    @app.put("/api/sessions/{session_id}/loops", status_code=204)
    def set_loops(session_id: str, choice: LoopChoice):
        act(session_id, lambda day: day.set_loops(choice.energy, choice.healing))
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/intent")
    def submit_intent(session_id: str, intent: IntentText):
        return act(session_id, lambda day: day.submit_intent(intent.text))

    @app.delete("/api/sessions/{session_id}/intent", status_code=204)
    def remove_intents(session_id: str):
        act(session_id, lambda day: day.remove_intents())
        return Response(status_code=204)

    @app.put("/api/sessions/{session_id}/clock", status_code=204)
    def set_clock(session_id: str, choice: ClockChoice):
        find(session_id).set_clock(choice.running, choice.speed)
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/skip", status_code=204)
    def skip(session_id: str, choice: SkipChoice):
        demo = find(session_id)
        demo.skip_to_next_hour() if choice.to == "next_hour" else demo.skip_to_end_of_day()
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/reset", status_code=204)
    def reset(session_id: str, choice: ScenarioChoice):
        find(session_id).reset(choice.scenario)
        return Response(status_code=204)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
