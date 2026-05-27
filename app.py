import threading

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from services.capture_store import list_recent_captures
from services.config import settings
from services.event_repository import count_events, init_db, list_events
from services.monitoring_agent import AGENT_PROFILE, build_event_context
from services.ollama_client import (
    ask_ollama,
    get_ollama_status,
    stream_ollama,
    warmup_ollama,
)
from services.schemas import ChatRequest, ChatResponse
from services.scraping_service import get_weather_alert
from services.video_monitor import video_monitor


app = FastAPI(title="AgroVision AI")
app.mount("/static", StaticFiles(directory=str(settings.project_root / "static")), name="static")
templates = Jinja2Templates(directory=str(settings.project_root / "templates"))


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    video_monitor.start()
    threading.Thread(target=warmup_ollama, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    events = list_events(20)
    captures = list_recent_captures(limit=12)
    camera_status = video_monitor.status()
    ollama_status = get_ollama_status()
    total = count_events()
    latest_event = events[0] if events else None

    weather = get_weather_alert()

    context = {
        "request": request,
        "events": events,
        "captures": captures,
        "camera_status": camera_status,
        "camera_online": camera_status.get("online", False),
        "ollama_status": ollama_status,
        "total_events": total,
        "latest_event": latest_event,
        "agent_profile": AGENT_PROFILE,
        "weather": weather.to_dict() if weather else None,
    }
    return templates.TemplateResponse("index.html", context)


@app.get("/health")
def health():
    return {"status": "ok", "service": "AgroVision AI"}


@app.get("/events")
def get_events(limit: int = Query(default=50, ge=1, le=200)):
    return JSONResponse(content=list_events(limit))


@app.get("/frame")
def get_frame():
    jpeg = video_monitor.get_jpeg_frame()
    if jpeg is None:
        return JSONResponse(
            content={"message": "Ainda sem frame disponivel."},
            status_code=503,
        )
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        video_monitor.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/camera/status")
def camera_status():
    return JSONResponse(content=video_monitor.status())


@app.get("/agent/status")
def agent_status():
    events = list_events(limit=settings.agent_event_limit)
    context_preview = build_event_context(events)
    return {
        "name": AGENT_PROFILE.name,
        "role": AGENT_PROFILE.role,
        "goal": AGENT_PROFILE.goal,
        "model": settings.ollama_model,
        "event_limit": settings.agent_event_limit,
        "events_in_context": len(events),
        "context_preview": context_preview[:800],
    }


@app.get("/ollama/status")
def ollama_status():
    return JSONResponse(content=get_ollama_status())


@app.get("/weather/alerts")
def weather_alerts():
    alert = get_weather_alert()
    if alert is None:
        return JSONResponse(
            content={"error": "Nao foi possivel obter dados climaticos no momento."},
            status_code=503,
        )
    return JSONResponse(content=alert.to_dict())


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    import time

    started = time.perf_counter()
    try:
        answer, _ = ask_ollama(payload.message, payload.history)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(
        answer=answer,
        agent=AGENT_PROFILE.name,
        elapsed_seconds=round(time.perf_counter() - started, 2),
    )


@app.post("/chat/stream")
def chat_stream(payload: ChatRequest):
    return StreamingResponse(
        stream_ollama(payload.message, payload.history),
        media_type="application/x-ndjson",
    )
