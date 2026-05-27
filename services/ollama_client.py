import json
import threading
import time
from contextlib import contextmanager
from typing import Iterable

import requests

from services.config import settings
from services.event_repository import list_events
from services.monitoring_agent import AGENT_PROFILE, build_agent_messages, try_answer_fact_question
from services.schemas import Message


_chat_requests_in_flight = 0
_chat_requests_lock = threading.Lock()


@contextmanager
def chat_request_scope():
    global _chat_requests_in_flight

    with _chat_requests_lock:
        _chat_requests_in_flight += 1

    try:
        yield
    finally:
        with _chat_requests_lock:
            _chat_requests_in_flight = max(0, _chat_requests_in_flight - 1)


def has_active_chat_requests() -> bool:
    with _chat_requests_lock:
        return _chat_requests_in_flight > 0


def _message_to_dict(message: Message) -> dict:
    if hasattr(message, "model_dump"):
        return message.model_dump()
    return message.dict()


def build_chat_messages(message: str, history: list[Message]) -> list[dict[str, str]]:
    events = list_events(limit=settings.agent_event_limit)
    history_items = [_message_to_dict(item) for item in history]
    return build_agent_messages(message, history_items, events)


def _build_payload(messages: list[dict[str, str]], stream: bool) -> dict:
    return {
        "model": settings.ollama_model,
        "messages": messages,
        "stream": stream,
        "keep_alive": settings.ollama_keep_alive,
        "options": {
            "temperature": settings.ollama_temperature,
            "num_predict": settings.ollama_num_predict,
        },
    }


def get_ollama_status() -> dict:
    base_url = settings.ollama_url.rsplit("/api/", 1)[0]
    tags_url = f"{base_url}/api/tags"

    try:
        response = requests.get(tags_url, timeout=3)
        response.raise_for_status()
        data = response.json()
        model_names = [model.get("name") for model in data.get("models", []) if model.get("name")]
        return {
            "ok": True,
            "url": base_url,
            "model": settings.ollama_model,
            "available_models": model_names,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "url": base_url,
            "model": settings.ollama_model,
            "error": str(exc),
        }


def ask_ollama(message: str, history: list[Message]) -> tuple[str, list[dict[str, str]]]:
    events = list_events(limit=settings.agent_event_limit)
    direct_answer = try_answer_fact_question(message, events)
    messages = build_agent_messages(message, [_message_to_dict(item) for item in history], events)

    if direct_answer:
        return direct_answer, messages

    payload = _build_payload(messages, stream=False)

    try:
        with chat_request_scope():
            response = requests.post(
                settings.ollama_url,
                json=payload,
                timeout=(10, settings.ollama_timeout),
            )
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", ""), messages
    except requests.Timeout as exc:
        raise RuntimeError(
            f"O Ollama demorou mais que {settings.ollama_timeout}s para responder. "
            f"Modelo configurado: {settings.ollama_model}. "
            "Para aula e maquinas mais fracas, prefira `llama3.2:1b`."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Falha ao consultar o Ollama em {settings.ollama_url}. "
            "Verifique se o servico esta ativo com `ollama serve`."
        ) from exc


def stream_ollama(message: str, history: list[Message]) -> Iterable[str]:
    events = list_events(limit=settings.agent_event_limit)
    direct_answer = try_answer_fact_question(message, events)
    messages = build_agent_messages(message, [_message_to_dict(item) for item in history], events)

    if direct_answer:
        yield json.dumps({"type": "token", "content": direct_answer}) + "\n"
        yield json.dumps({
            "type": "done",
            "answer": direct_answer,
            "elapsed_seconds": 0.0,
            "agent": AGENT_PROFILE.name,
        }) + "\n"
        return

    payload = _build_payload(messages, stream=True)

    full_answer = ""
    started_at = time.perf_counter()

    try:
        with chat_request_scope():
            with requests.post(
                settings.ollama_url,
                json=payload,
                stream=True,
                timeout=(10, settings.ollama_timeout),
            ) as response:
                response.raise_for_status()

                for raw_line in response.iter_lines():
                    if not raw_line:
                        continue

                    try:
                        data = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    chunk = data.get("message", {}).get("content", "")
                    if chunk:
                        full_answer += chunk
                        yield json.dumps({"type": "token", "content": chunk}) + "\n"

                elapsed_seconds = round(time.perf_counter() - started_at, 1)
                yield json.dumps({
                    "type": "done",
                    "answer": full_answer,
                    "elapsed_seconds": elapsed_seconds,
                    "agent": AGENT_PROFILE.name,
                }) + "\n"
    except requests.Timeout:
        yield json.dumps({
            "type": "error",
            "error": f"O Ollama demorou mais que {settings.ollama_timeout}s para responder.",
        }) + "\n"
    except requests.RequestException as exc:
        yield json.dumps({
            "type": "error",
            "error": f"Falha ao consultar o Ollama: {exc}",
        }) + "\n"


def warmup_ollama() -> None:
    try:
        ask_ollama("Responda apenas: pronto", [])
        print(f"Ollama aquecido com o modelo {settings.ollama_model}.")
    except Exception as exc:
        print(f"Warmup do Ollama falhou: {exc}")
