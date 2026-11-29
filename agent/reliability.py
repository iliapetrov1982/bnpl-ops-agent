"""Retry wrappers for every external call the agent makes.

Reads are retried freely, writes only when they carry an idempotency key,
and each attempt is recorded in the journal.
"""
import time
from typing import Any
from urllib.parse import urlparse

import requests

from support import journal

TIMEOUT = 5.0              # seconds to wait for one response
MAX_ATTEMPTS = 3
BASE_DELAY = 0.5           # pause before the second attempt, doubled after that

NO_RESPONSE = "no_response"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def _log_path(url: str) -> str:
    """Path for the local gateway, host + path for any other service."""
    parts = urlparse(url)
    if parts.hostname in LOCAL_HOSTS:
        return parts.path
    return parts.netloc + parts.path


def _attempt(
        method: str,
        url: str,
        params: dict[str, Any] | None,
        body: dict[str, Any] | None,
        headers: dict[str, str] | None,
        attempt: int
) -> tuple[int | str, Any]:
    """One HTTP request: send, time, classify, write to the journal."""
    start = time.monotonic()
    data = None
    try:
        response = requests.request(method, url, params=params, json=body, headers=headers, timeout=TIMEOUT)
        status = response.status_code
        if status == 200:
            data = response.json()
    except requests.exceptions.RequestException:
        # timeout, refused connection or a broken body: no usable answer
        status = NO_RESPONSE
    took = time.monotonic() - start
    journal.log_call(method, _log_path(url), body or params or {}, status, attempt, took)
    return status, data