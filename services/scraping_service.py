import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime

import requests
from bs4 import BeautifulSoup

from services.config import settings

# NWS publica previsoes em HTML para qualquer coordenada geografica dos EUA
_NWS_URL = "https://forecast.weather.gov/MapClick.php"
_CACHE_TTL_SECONDS = 600  # 1 requisicao a cada 10 minutos para nao sobrecarregar a fonte

_ALERT_KEYWORDS: dict[str, list[str]] = {
    "alerta": [
        "thunderstorm", "tornado", "hurricane", "flash flood",
        "blizzard", "heavy rain", "heavy snow", "severe",
    ],
    "atencao": [
        "rain", "drizzle", "fog", "mist", "wind", "haze",
        "snow", "sleet", "freezing", "shower",
    ],
}

_last_fetch: float = 0.0
_cache: dict | None = None


@dataclass
class WeatherAlert:
    location: str
    description: str
    temperature_c: float
    humidity: str
    wind: str
    alert_level: str  # "normal" | "atencao" | "alerta"
    fetched_at: str

    def to_dict(self) -> dict:
        return asdict(self)


def _classify_alert(description: str) -> str:
    lower = description.lower()
    for level, keywords in _ALERT_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return level
    return "normal"


def _parse_temp_c(text: str) -> float:
    # NWS exibe temperatura em Fahrenheit (ex: "64°F") — converte para Celsius
    match = re.search(r"(-?\d+)\s*°F", text)
    if match:
        return round((float(match.group(1)) - 32) * 5 / 9, 1)
    # Fallback: tenta Celsius diretamente caso o formato mude
    match = re.search(r"(-?\d+)\s*°C", text)
    return float(match.group(1)) if match else 0.0


def _fetch_and_parse(lat: float, lon: float) -> dict:
    response = requests.get(
        _NWS_URL,
        params={"lat": lat, "lon": lon},
        timeout=10,
        headers={"User-Agent": "AgroVisionAI/1.0 (academic project)"},
    )
    response.raise_for_status()

    # BeautifulSoup faz o parsing do HTML retornado pelo NWS
    soup = BeautifulSoup(response.content, "html.parser")

    # O NWS tem dois spans no panel-heading: nome da estação e coordenadas.
    # Ignoramos o span que contém "Lat:" para pegar apenas o nome legível.
    location = "San Ysidro, CA"
    heading = soup.select_one("#current-conditions .panel-heading")
    if heading:
        for span in heading.find_all("span"):
            text = span.get_text(strip=True)
            if text and "Lat:" not in text:
                location = text
                break

    desc_tag = soup.select_one(".myforecast-current")
    description = desc_tag.get_text(strip=True) if desc_tag else "N/A"

    # NWS exibe Celsius em .myforecast-current-sm (ex: "19°C")
    temp_tag = soup.select_one(".myforecast-current-sm")
    temperature_c = _parse_temp_c(temp_tag.get_text(strip=True)) if temp_tag else 0.0

    humidity = ""
    wind = ""
    detail = soup.select_one("#current_conditions_detail table")
    if detail:
        for row in detail.find_all("tr"):
            cells = row.find_all("td")
            if len(cells) == 2:
                label = cells[0].get_text(strip=True)
                value = cells[1].get_text(strip=True)
                if "Humidity" in label:
                    humidity = value
                elif "Wind Speed" in label:
                    wind = value

    return {
        "location": location,
        "description": description,
        "temperature_c": temperature_c,
        "humidity": humidity,
        "wind": wind,
    }


def get_weather_alert() -> WeatherAlert | None:
    global _last_fetch, _cache

    now = time.time()
    if _cache and (now - _last_fetch) < _CACHE_TTL_SECONDS:
        return WeatherAlert(**_cache)

    try:
        parsed = _fetch_and_parse(settings.weather_latitude, settings.weather_longitude)

        alert = WeatherAlert(
            location=parsed["location"],
            description=parsed["description"],
            temperature_c=parsed["temperature_c"],
            humidity=parsed["humidity"],
            wind=parsed["wind"],
            alert_level=_classify_alert(parsed["description"]),
            fetched_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        _last_fetch = now
        _cache = alert.to_dict()
        return alert

    except requests.Timeout:
        return None
    except requests.RequestException:
        return None
    except Exception:
        return None
