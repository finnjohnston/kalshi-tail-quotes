"""Small HTTP helper: one session, polite rate limiting, retries with backoff."""
from __future__ import annotations

import time

import requests

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "pm-research/0.1 (academic research script)"})

MIN_INTERVAL = 0.08  # seconds between requests (~12 req/s, under Kalshi's basic read limit)
_last_call = 0.0


def get(url: str, params: dict | None = None, *, retries: int = 5, timeout: float = 30.0) -> requests.Response:
    """GET with throttling. Retries on 429, 5xx and connection errors; raises on other 4xx."""
    global _last_call
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            r = _SESSION.get(url, params=params, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(float(r.headers.get("Retry-After", 2**attempt)))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError("unreachable")


def get_json(url: str, params: dict | None = None) -> dict:
    return get(url, params).json()
