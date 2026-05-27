from collections import Counter
from dataclasses import dataclass
from typing import Any
import unicodedata


@dataclass(frozen=True)
class AgentProfile:
    name: str
    role: str
    goal: str


AGENT_PROFILE = AgentProfile(
    name="Agente AgroVision",
    role="triagem operacional de eventos",
    goal="Analisar deteccoes recentes, explicar riscos e sugerir a proxima acao.",
)

MAX_HISTORY_MESSAGES = 8
LABEL_ALIASES = {
    "person": {
        "display": "pessoa",
        "aliases": ("pessoa", "pessoas", "person"),
    },
    "car": {
        "display": "carro",
        "aliases": ("carro", "carros", "car", "veiculo", "veiculos"),
    },
    "truck": {
        "display": "caminhao",
        "aliases": ("caminhao", "caminhoes", "truck"),
    },
    "bus": {
        "display": "onibus",
        "aliases": ("onibus", "bus"),
    },
    "motorcycle": {
        "display": "moto",
        "aliases": ("moto", "motos", "motocicleta", "motorcycle"),
    },
}
LATEST_EVENT_TERMS = (
    "evento mais recente",
    "ultimo evento",
    "ultimo registro",
    "registro mais recente",
)
PRESENCE_TERMS = (
    "houve",
    "teve",
    "tem",
    "ha ",
    "existe",
    "existiu",
    "apareceu",
    "apareceram",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.lower())
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _format_event(event: dict[str, Any]) -> str:
    confidence = _safe_float(event.get("confidence"))
    event_id = event.get("id") or "sem-id"
    return (
        f"- #{event_id} | "
        f"{event.get('event_time', 'sem horario')} | "
        f"{event.get('label', 'desconhecido')} | "
        f"confianca {confidence:.2f} | "
        f"imagem {event.get('image_path', 'sem imagem')}"
    )


def _find_latest_event_by_label(events: list[dict[str, Any]], label: str) -> dict[str, Any] | None:
    for event in events:
        if str(event.get("label", "")).lower() == label:
            return event
    return None


def _count_events_by_label(events: list[dict[str, Any]], label: str) -> int:
    return sum(1 for event in events if str(event.get("label", "")).lower() == label)


def _display_label(label: str) -> str:
    return LABEL_ALIASES.get(label, {}).get("display", label)


def _join_labels(labels: list[str]) -> str:
    names = [_display_label(label) for label in labels]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} e {names[1]}"
    return ", ".join(names[:-1]) + f" e {names[-1]}"


def _format_presence_fact(events: list[dict[str, Any]], label: str) -> str:
    count = sum(1 for event in events if str(event.get("label", "")).lower() == label)
    if count == 0:
        return f"- {label}: nao apareceu nos eventos considerados."

    latest = _find_latest_event_by_label(events, label)
    confidence = _safe_float(latest.get("confidence")) if latest else 0.0
    event_time = latest.get("event_time", "sem horario") if latest else "sem horario"
    return (
        f"- {label}: apareceu {count} vez(es) na janela recente; "
        f"ultimo registro em {event_time} com confianca {confidence:.2f}."
    )


def try_answer_fact_question(question: str, events: list[dict[str, Any]]) -> str | None:
    normalized_question = _normalize_text(question)
    asks_latest_event = any(term in normalized_question for term in LATEST_EVENT_TERMS)
    asks_presence = any(term in normalized_question for term in PRESENCE_TERMS)
    mentioned_labels = [
        label
        for label, config in LABEL_ALIASES.items()
        if any(alias in normalized_question for alias in config["aliases"])
    ]

    if not events or (not asks_latest_event and not (asks_presence and mentioned_labels)):
        return None

    latest_event = events[0]
    latest_label = str(latest_event.get("label", "desconhecido")).lower()
    latest_label_display = _display_label(latest_label)
    latest_event_time = latest_event.get("event_time", "sem horario")
    latest_confidence = _safe_float(latest_event.get("confidence"))

    if asks_latest_event:
        if not mentioned_labels:
            return (
                f"O evento mais recente foi {latest_label_display} em {latest_event_time}, "
                f"com confianca {latest_confidence:.2f}."
            )

        present_in_latest = [label for label in mentioned_labels if label == latest_label]
        absent_in_latest = [label for label in mentioned_labels if label != latest_label]

        if present_in_latest and absent_in_latest:
            summary = (
                f"No evento mais recente houve apenas {_join_labels(present_in_latest)}. "
                f"Nao houve {_join_labels(absent_in_latest)} nesse registro."
            )
        elif present_in_latest:
            summary = f"Sim. No evento mais recente houve {_join_labels(present_in_latest)}."
        else:
            summary = (
                f"Nao. No evento mais recente nao houve {_join_labels(mentioned_labels)}; "
                f"houve {latest_label_display}."
            )

        recent_counts = ", ".join(
            f"{_display_label(label)}: {_count_events_by_label(events, label)}"
            for label in mentioned_labels
        )
        return (
            f"{summary} Registro mais recente em {latest_event_time}, com confianca {latest_confidence:.2f}. "
            f"Na janela recente: {recent_counts}."
        )

    present_in_window = [label for label in mentioned_labels if _count_events_by_label(events, label) > 0]
    absent_in_window = [label for label in mentioned_labels if _count_events_by_label(events, label) == 0]

    if present_in_window and not absent_in_window:
        summary = f"Sim. Na janela recente houve {_join_labels(present_in_window)}."
    elif present_in_window:
        summary = (
            f"Parcialmente. Na janela recente houve {_join_labels(present_in_window)}, "
            f"mas nao houve {_join_labels(absent_in_window)}."
        )
    else:
        summary = f"Nao. Na janela recente nao houve {_join_labels(mentioned_labels)}."

    counts = ", ".join(
        f"{_display_label(label)}: {_count_events_by_label(events, label)}"
        for label in mentioned_labels
    )
    return (
        f"{summary} Resumo: {counts}. "
        f"Evento mais recente: {latest_label_display} em {latest_event_time} com confianca {latest_confidence:.2f}."
    )


def build_event_context(events: list[dict[str, Any]]) -> str:
    if not events:
        return (
            "Contexto operacional: ainda nao ha eventos registrados no banco. "
            "Responda explicando que o agente precisa de deteccoes antes de inferir riscos."
        )

    labels = Counter(str(event.get("label", "desconhecido")) for event in events)
    confidence_values = [_safe_float(event.get("confidence")) for event in events]
    average_confidence = sum(confidence_values) / len(confidence_values)
    latest_event = events[0]
    top_labels = ", ".join(f"{label}: {count}" for label, count in labels.most_common(5))
    labels_present = ", ".join(sorted(labels.keys()))
    recent_events = "\n".join(_format_event(event) for event in events[:6])
    factual_presence = "\n".join([
        _format_presence_fact(events, "person"),
        _format_presence_fact(events, "car"),
        _format_presence_fact(events, "truck"),
        _format_presence_fact(events, "bus"),
        _format_presence_fact(events, "motorcycle"),
    ])

    return "\n".join([
        "Contexto operacional para o agente:",
        f"- Eventos considerados: {len(events)}",
        f"- Rotulos presentes na janela recente: {labels_present}",
        f"- Evento mais recente: {latest_event.get('label', 'desconhecido')} em {latest_event.get('event_time', 'sem horario')}",
        f"- Distribuicao recente: {top_labels}",
        f"- Confianca media: {average_confidence:.2f}",
        "Fatos objetivos por rotulo:",
        factual_presence,
        "Regras de interpretacao:",
        "- 'houve X' significa que X apareceu em algum evento da janela recente.",
        "- 'evento mais recente' significa apenas o primeiro item da lista.",
        "- Se um rotulo aparece na distribuicao ou nos fatos objetivos, nao diga que ele nao apareceu.",
        "Eventos recentes:",
        recent_events,
    ])


def normalize_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []

    for item in history[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()

        if role not in {"user", "assistant"} or not content:
            continue

        normalized.append({"role": role, "content": content})

    return normalized


def build_agent_messages(
    question: str,
    history: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, str]]:
    system_prompt = (
        f"Voce e o {AGENT_PROFILE.name}, um agente de {AGENT_PROFILE.role}. "
        f"Objetivo: {AGENT_PROFILE.goal} "
        "Trate os dados como monitoramento operacional autorizado de ambiente real. "
        "Responda em portugues do Brasil, de forma direta e util. "
        "Use os eventos fornecidos como fonte principal. "
        "Nao invente dados que nao aparecem no contexto. "
        "Nao tente identificar pessoas; fale apenas sobre eventos, riscos e proximas acoes. "
        "Prefira respostas curtas, com no maximo 6 linhas. "
        "Nao defina conceitos de forma academica e nao explique o que e risco operacional em abstrato. "
        "Quando perguntarem sobre risco, severidade ou recomendacao, responda apenas com base no contexto atual dos eventos. "
        "Quando o usuario perguntar se houve pessoa, carro ou outro rotulo, responda primeiro com base em toda a janela recente, e nao apenas no evento mais recente. "
        "Se existir ao menos um evento com o rotulo perguntado, diga claramente que houve esse rotulo. "
        "Quando fizer sentido, organize a resposta em: leitura, risco e recomendacao."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "system", "content": build_event_context(events)},
        *normalize_history(history),
        {"role": "user", "content": question},
    ]
