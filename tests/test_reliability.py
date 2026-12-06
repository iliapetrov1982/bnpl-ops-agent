"""Tests for the retry wrappers."""
from typing import Any
from unittest.mock import Mock

import httpx
import openai
import pytest
import requests

from agent.reliability import (
    BASE_DELAY,
    LLM_PATH,
    NO_RESPONSE,
    TIMEOUT,
    _is_retriable,
    _log_path,
    llm_with_retry,
    read_with_retry,
    write_with_check,
)
from conftest import FakeHTTP

URL = "http://127.0.0.1:8010/payment_status"
REFUND_URL = "http://127.0.0.1:8010/refund"
LLM_REQUEST = httpx.Request("POST", "http://127.0.0.1:11434/v1/chat/completions")


def llm_error(status: int) -> openai.APIStatusError:
    """Error the model client raises for an HTTP status."""
    return openai.APIStatusError("error", response=httpx.Response(status, request=LLM_REQUEST), body=None)


def test_read_returns_data_on_the_first_success(http: FakeHTTP, delays: list[float]) -> None:
    http.respond(200, {"order_id": "4106", "status": "paid"})
    data = read_with_retry(URL, {"order_id": "4106"}, {"X-Api-Key": "test-key"})
    assert data == {"order_id": "4106", "status": "paid"}
    assert http.calls == [
        {
            "method": "GET",
            "url": URL,
            "params": {"order_id": "4106"},
            "json": None,
            "headers": {"X-Api-Key": "test-key"},
            "timeout": TIMEOUT,
        }
    ]
    assert delays == []


def test_read_retries_temporary_failures_with_a_doubling_pause(
        http: FakeHTTP,
        delays: list[float],
        api_log: list[dict[str, Any]]
) -> None:
    http.respond(503)
    http.respond(429)
    http.respond(200, {"status": "paid"})
    assert read_with_retry(URL) == {"status": "paid"}
    assert delays == [BASE_DELAY, BASE_DELAY * 2]
    assert [(record["attempt"], record["status"]) for record in api_log] == [(1, 503), (2, 429), (3, 200)]


def test_read_treats_a_lost_connection_as_temporary(http: FakeHTTP, api_log: list[dict[str, Any]]) -> None:
    http.fail(requests.exceptions.ConnectionError())
    http.fail(requests.exceptions.Timeout())
    http.respond(200, {"status": "paid"})
    assert read_with_retry(URL) == {"status": "paid"}
    assert [record["status"] for record in api_log] == [NO_RESPONSE, NO_RESPONSE, 200]


def test_read_gives_up_after_three_attempts(http: FakeHTTP, delays: list[float]) -> None:
    for _ in range(3):
        http.respond(503)
    assert read_with_retry(URL) is None
    assert len(http.calls) == 3
    assert delays == [BASE_DELAY, BASE_DELAY * 2]


@pytest.mark.parametrize("status", [400, 401, 404])
def test_read_does_not_repeat_a_final_refusal(http: FakeHTTP, delays: list[float], status: int) -> None:
    http.respond(status)
    assert read_with_retry(URL) is None
    assert len(http.calls) == 1
    assert delays == []


def test_write_without_a_key_is_sent_once(http: FakeHTTP) -> None:
    http.respond(503)
    assert write_with_check(REFUND_URL, {"order_id": "4126", "amount": 3990}) is None
    assert len(http.calls) == 1
    assert http.calls[0]["json"] == {"order_id": "4126", "amount": 3990}


def test_write_with_a_key_repeats_with_the_same_key(http: FakeHTTP, delays: list[float]) -> None:
    http.respond(500)
    http.respond(200, {"order_id": "4126", "duplicate": True})
    data = write_with_check(REFUND_URL, {"order_id": "4126", "amount": 3990}, "refund-4126")
    assert data == {"order_id": "4126", "duplicate": True}
    assert [call["json"]["request_id"] for call in http.calls] == ["refund-4126", "refund-4126"]
    assert [call["method"] for call in http.calls] == ["POST", "POST"]
    assert delays == [BASE_DELAY]


def test_write_does_not_change_the_payload_it_was_given(http: FakeHTTP) -> None:
    http.respond(200, {"refund": "created"})
    payload = {"order_id": "4126", "amount": 3990}
    write_with_check(REFUND_URL, payload, "refund-4126")
    assert payload == {"order_id": "4126", "amount": 3990}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8010/refund", "/refund"),
        ("http://localhost:8010/payment_status", "/payment_status"),
        ("https://isdayoff.ru/20260814", "isdayoff.ru/20260814"),
    ],
    ids=["local_ip", "localhost", "external_host"],
)
def test_log_path_keeps_the_host_only_for_external_services(url: str, expected: str) -> None:
    assert _log_path(url) == expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, True), (500, True), (503, True), (NO_RESPONSE, True), (200, False), (400, False), (404, False)],
)
def test_is_retriable(status: int | str, expected: bool) -> None:
    assert _is_retriable(status) is expected


def test_llm_call_returns_the_result_and_is_journaled(api_log: list[dict[str, Any]]) -> None:
    call = Mock(return_value="model answer")
    assert llm_with_retry(call) == "model answer"
    assert call.call_count == 1
    assert [(record["method"], record["path"], record["status"]) for record in api_log] == [("POST", LLM_PATH, 200)]


def test_llm_call_is_repeated_on_rate_limit_and_lost_connection(delays: list[float]) -> None:
    call = Mock(side_effect=[llm_error(429), openai.APIConnectionError(request=LLM_REQUEST), "model answer"])
    assert llm_with_retry(call) == "model answer"
    assert call.call_count == 3
    assert delays == [BASE_DELAY, BASE_DELAY * 2]


def test_llm_call_gives_up_after_three_attempts(api_log: list[dict[str, Any]]) -> None:
    call = Mock(side_effect=[llm_error(429)] * 3)
    assert llm_with_retry(call) is None
    assert [record["status"] for record in api_log] == [429, 429, 429]


@pytest.mark.parametrize("status", [400, 500])
def test_llm_call_is_not_repeated_on_other_errors(delays: list[float], status: int) -> None:
    call = Mock(side_effect=llm_error(status))
    assert llm_with_retry(call) is None
    assert call.call_count == 1
    assert delays == []
