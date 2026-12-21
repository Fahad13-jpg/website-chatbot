"""Web app. Run: python -m uvicorn app:app"""
import hmac
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field

from bot.agent import answer
from bot.crawl import CannotRead
from bot.desk import Desk
from bot.knowledge import Knowledge
from bot.sites import Sites

ROOT = Path(__file__).parent
WEB = ROOT / "web"
LIMITS = {"chat": (10, 60), "learn": (4, 600)}  # how many, in how many seconds, for each visitor
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env")
    # On Vercel only /tmp can be written, and it is erased when the app restarts: fine for a demo only.
    database = "/tmp/desk.db" if os.getenv("VERCEL") else ROOT / "data" / "desk.db"
    app.state.desk = Desk(database, json.loads((ROOT / "settings.json").read_text(encoding="utf-8")))
    app.state.sites = Sites(Knowledge())
    yield


app = FastAPI(title="Website Chatbot", lifespan=lifespan)
recent: dict[tuple, deque] = defaultdict(deque)
lock = Lock()


class Address(BaseModel):
    url: str = Field(min_length=4, max_length=300)


class Turn(BaseModel):
    role: Literal["visitor", "bot"]
    text: str = Field(min_length=1, max_length=1500)


class Conversation(BaseModel):
    site: str = Field(max_length=300)
    messages: list[Turn] = Field(min_length=1, max_length=20)


def visitor_address(request: Request) -> str:
    """On Vercel every request comes from its proxy, which puts the real address in a header.

    Elsewhere that header is ignored, because visitors could fake it.
    """
    if os.getenv("VERCEL"):
        return request.headers.get("x-real-ip", "unknown")
    return request.client.host if request.client else "unknown"


def limit(request: Request, action: str) -> None:
    count, seconds = LIMITS[action]
    now = time.monotonic()
    with lock:
        times = recent[action, visitor_address(request)]
        while times and now - times[0] > seconds:
            times.popleft()
        if len(times) >= count:
            raise HTTPException(429, "That is a lot at once. Please wait a few minutes and try again.")
        times.append(now)


def find_site(request: Request, address: str) -> dict:
    try:
        return request.app.state.sites.get(address)
    except CannotRead as error:
        raise HTTPException(422, str(error))


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/chat")
def chat_window() -> FileResponse:
    """The chat itself, shown in a frame on the customer's website."""
    return FileResponse(WEB / "chat.html")


@app.get("/widget.js")
def widget() -> FileResponse:
    return FileResponse(WEB / "widget.js", media_type="text/javascript", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/demo")
def demo_home() -> RedirectResponse:
    return RedirectResponse("/demo/index.html")


@app.get("/demo/{name}")
def demo_page(name: str) -> FileResponse:
    pages = {file.name: file for file in (WEB / "demo").iterdir()}
    if name not in pages:
        raise HTTPException(404, "No such page.")
    return FileResponse(pages[name])


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/site")
def known_site(url: str, request: Request) -> dict:
    """Name and example questions of a website that was already read. This never reads a new one."""
    site = request.app.state.sites.peek(url)
    if not site:
        raise HTTPException(404, "Not read yet.")
    return site


@app.post("/api/learn")
def learn(body: Address, request: Request) -> dict:
    limit(request, "learn")
    return find_site(request, body.url)


@app.post("/api/chat")
def chat(body: Conversation, request: Request) -> dict:
    if body.messages[-1].role != "visitor":
        raise HTTPException(422, "The last message must be the visitor's.")
    limit(request, "chat")
    site = find_site(request, body.site)
    state, start = request.app.state, time.perf_counter()
    try:
        result = answer(site, [turn.model_dump() for turn in body.messages], state.sites.knowledge, state.desk)
    except Exception as error:  # LangChain raises many types when every model fails
        log.error("No answer: %s: %s", type(error).__name__, str(error)[:300])
        raise HTTPException(503, "The assistant is busy or its free daily limit is used up. Please try again later.")
    return {**result, "seconds": round(time.perf_counter() - start, 1)}


@app.get("/api/events")
def events(request: Request, authorization: str = Header(default="")) -> list[dict]:
    """Every lead and booking, for the owner only."""
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected or not hmac.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
        raise HTTPException(401, "Wrong or missing admin password.")
    return request.app.state.desk.events()
