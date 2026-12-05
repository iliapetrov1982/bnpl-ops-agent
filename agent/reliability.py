"""Retry wrappers for every external call the agent makes.

Reads are retried freely, writes only when they carry an idempotency key,
and each attempt is recorded in the journal.
"""
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import openai
import requests

from support import journal

TIMEOUT = 5.0              # seconds to wait for one response
MAX_ATTEMPTS = 3
BASE_DELAY = 0.5           # pause before the second attempt, doubled after that

NO_RESPONSE = "no_response"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
LLM_PATH = "/v1/chat/completions"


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


def _is_retriable(status: int | str) -> bool:
    """429, any 5xx and a missing response are temporary; the rest is final."""
    if status == NO_RESPONSE or status == 429:
        return True
    return isinstance(status, int) and 500 <= status < 600


def _with_retry(
        method: str,
        url: str,
        params: dict[str, Any] | None,
        body: dict[str, Any] | None,
        headers: dict[str, str] | None,
        max_attempts: int
) -> Any:
    """Repeats the request on temporary failures with a doubling pause."""
    delay = BASE_DELAY
    for attempt in range(1, max_attempts + 1):
        status, data = _attempt(method, url, params, body, headers, attempt)
        if status == 200:
            return data
        if not _is_retriable(status):
            return None
        if attempt < max_attempts:
            time.sleep(delay)
            delay *= 2
    return None


def read_with_retry(
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None
) -> Any:
    """GET with a timeout and up to three attempts. None when all failed."""
    return _with_retry("GET", url, params, None, headers, MAX_ATTEMPTS)


def write_with_check(
        url: str,
        payload: dict[str, Any],
        request_id: str | None = None,
        headers: dict[str, str] | None = None
) -> Any:
    """POST that is repeated only when it carries an idempotency key."""
    body = dict(payload)
    max_attempts = 1
    if request_id is not None:
        # the same key goes into every attempt, so a repeat cannot double the effect
        body["request_id"] = request_id
        max_attempts = MAX_ATTEMPTS
    return _with_retry("POST", url, None, body, headers, max_attempts)


def llm_with_retry(call: Callable[[], Any]) -> Any:
    """Runs a model call, repeating it on 429 and on a lost connection."""
    delay = BASE_DELAY
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.monotonic()
        result = None
        try:
            result = call()
            status = 200
        except openai.APIConnectionError:
            status = NO_RESPONSE
        except openai.APIStatusError as error:
            status = error.status_code
        took = time.monotonic() - start
        journal.log_call("POST", LLM_PATH, {}, status, attempt, took)
        if status == 200:
            return result
        if status != 429 and status != NO_RESPONSE:
            return None
        if attempt < MAX_ATTEMPTS:
            time.sleep(delay)
            delay *= 2
    return None
