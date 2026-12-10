import json
import urllib.error
import urllib.parse
import urllib.request

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool

from app.ai.prompts import AGENT_SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.services.knowledge import get_context


def _http_get_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "rag-agent-example/1.0"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


@tool
def search_base(question: str):
    """Ищет дополнительный контекст о проекте исходя из вопроса."""
    with SessionLocal() as db:
        return get_context(db, question)


@tool
def get_weather(region: str):
    """Возвращает прогноз погоды для произвольного региона (город, область, страна)."""
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": region, "count": 1, "language": "ru"})
        )
        geo = _http_get_json(geo_url)
        results = geo.get("results") or []
        if not results:
            return {"error": f"Не удалось найти регион: {region}"}

        place = results[0]
        forecast_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                    "forecast_days": 3,
                    "timezone": "auto",
                }
            )
        )
        forecast = _http_get_json(forecast_url)
        return {
            "region": place.get("name"),
            "country": place.get("country"),
            "admin1": place.get("admin1"),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": forecast.get("current"),
            "daily": forecast.get("daily"),
            "units": {
                "current": forecast.get("current_units"),
                "daily": forecast.get("daily_units"),
            },
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
        return {"error": f"Не удалось получить прогноз: {exc}"}


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base, get_weather],
        system_prompt=AGENT_SYSTEM_PROMPT,
    )
