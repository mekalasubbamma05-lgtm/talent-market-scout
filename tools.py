"""The Adzuna jobs API, exposed as a LangChain tool."""

import os
import time
from pathlib import Path

import requests
from langchain_core.tools import tool

CURRENCIES = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
    "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR",
}


def load_env():
    """Read KEY=value lines from the .env file next to this program."""
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip())


def get_page(url, params):
    """Call the API, retrying on rate limits, server errors and timeouts."""
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=20)
        except requests.RequestException:
            response = None
        if response is not None and response.status_code == 200:
            try:
                return response.json().get("results", [])
            except ValueError:
                raise RuntimeError("Adzuna sent an unreadable reply")
        if response is not None and response.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"Adzuna error {response.status_code}. Check your keys and country.")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("Adzuna did not respond after 3 tries")


@tool
def search_jobs(what: str, country: str, where: str = "", max_days_old: int = 30) -> list:
    """Search real job postings.

    what: job title to search. country: two letter code such as in, us, gb.
    where: city or region, empty for the whole country. max_days_old: how recent.
    """
    if country not in CURRENCIES:
        raise RuntimeError(f"Country '{country}' is not supported by Adzuna")
    jobs = []
    for page in (1, 2):
        params = {
            "app_id": os.environ["ADZUNA_APP_ID"],
            "app_key": os.environ["ADZUNA_APP_KEY"],
            "what": what,
            "results_per_page": 50,
            "max_days_old": max_days_old,
        }
        if where:
            params["where"] = where
        results = get_page(f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}", params)
        for item in results:
            # Adzuna sometimes guesses salaries. A guess is not a disclosed salary.
            guessed = str(item.get("salary_is_predicted", "0")) == "1"
            jobs.append({
                "title": item.get("title") or "",
                "company": (item.get("company") or {}).get("display_name") or "Unknown",
                "location": (item.get("location") or {}).get("display_name") or "",
                "salary_min": None if guessed else item.get("salary_min"),
                "salary_max": None if guessed else item.get("salary_max"),
                "description": item.get("description") or "",
                "created": item.get("created") or "",
                "url": (item.get("redirect_url") or "").split("?")[0],  # "?..." holds your app ID
            })
        if len(results) < 50:
            break
    return jobs
