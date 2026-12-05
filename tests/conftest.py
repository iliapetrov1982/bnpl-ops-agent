"""Shared fixtures: no test touches the network or really sleeps."""
import time
from typing import Any

import pytest
import requests

from support import journal


class FakeResponse:
    """The two things the retry code reads from an HTTP response."""

    def __init__(self, status_code: int, data: Any = None) -> None:
        self.status_code = status_code
        self._data = data

    def json(self) -> Any:
        return self._data


class FakeHTTP:
    """Stand-in for requests.request: plays queued outcomes, records every call."""

    def __init__(self) -> None:
        self.outcomes: list[FakeResponse | Exception] = []
        self.calls: list[dict[str, Any]] = []

    def respond(self, status: int, data: Any = None) -> None:
        self.outcomes.append(FakeResponse(status, data))

    def fail(self, error: Exception) -> None:
        self.outcomes.append(error)

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self.outcomes:
            raise AssertionError(f"unexpected network call: {method} {url}")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHTTP:
    """Replaces requests.request in every test; an unplanned call fails the test."""
    fake = FakeHTTP()
    monkeypatch.setattr(requests, "request", fake)
    return fake


@pytest.fixture(autouse=True)
def delays(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replaces time.sleep: nothing waits, and the requested pauses are recorded."""
    recorded: list[float] = []
    monkeypatch.setattr(time, "sleep", recorded.append)
    return recorded


@pytest.fixture(autouse=True)
def api_log() -> list[dict[str, Any]]:
    """Journal of external calls, emptied before every test."""
    journal.API_LOG.clear()
    return journal.API_LOG
