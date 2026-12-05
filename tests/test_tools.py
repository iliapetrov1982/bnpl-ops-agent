"""Tests for the agent tools; the retry wrappers are replaced with stand-ins."""
from datetime import date
from typing import Any
from unittest.mock import Mock

import pytest

from agent import tools
from support.schemas import TOOL_SCHEMAS

HOLIDAYS = {"20261104"}


def calendar(url: str) -> int:
    """Production calendar stand-in: 1 for a day off, 0 for a working day."""
    return 1 if url.rsplit("/", 1)[-1] in HOLIDAYS else 0


@pytest.fixture
def read(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand-in for read_with_retry inside the tools module."""
    mock = Mock()
    monkeypatch.setattr(tools, "read_with_retry", mock)
    return mock


@pytest.fixture
def write(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand-in for write_with_check inside the tools module."""
    mock = Mock()
    monkeypatch.setattr(tools, "write_with_check", mock)
    return mock


def test_payment_status_asks_the_gateway_with_the_key(read: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARTNER_API_KEY", "test-key")
    read.return_value = {"order_id": "4106", "status": "paid"}
    assert tools.get_payment_status(4106) == {"order_id": "4106", "status": "paid"}
    read.assert_called_once_with(
        tools.GATEWAY_URL + "/payment_status",
        {"order_id": "4106"},
        {"X-Api-Key": "test-key"},
    )


def test_payment_status_reports_an_unreachable_gateway(read: Mock) -> None:
    read.return_value = None
    assert "error" in tools.get_payment_status("4106")


@pytest.mark.parametrize(("code", "expected"), [(1, True), (0, False), (None, None)])
def test_is_day_off_reads_the_calendar_code(read: Mock, code: int | None, expected: bool | None) -> None:
    read.return_value = code
    assert tools._is_day_off(date(2026, 8, 14)) is expected
    read.assert_called_once_with("https://isdayoff.ru/20260814")


@pytest.mark.parametrize(
    ("day", "expected"),
    [(date(2026, 8, 14), "14 августа 2026"), (date(2026, 11, 5), "5 ноября 2026")],
)
def test_date_text(day: date, expected: str) -> None:
    assert tools._date_text(day) == expected


def test_business_days_skip_weekends(read: Mock) -> None:
    read.side_effect = calendar
    assert tools.business_days_after("2026-08-07", 5) == {
        "start_date": "2026-08-07",
        "days": 5,
        "date": "2026-08-14",
        "date_text": "14 августа 2026",
    }
    # the calendar is asked about working days only
    assert read.call_count == 5


def test_business_days_skip_a_holiday_on_a_weekday(read: Mock) -> None:
    read.side_effect = calendar
    assert tools.business_days_after("2026-11-03", 1)["date"] == "2026-11-05"


def test_business_days_fall_back_to_weekends_only_when_the_calendar_is_down(read: Mock) -> None:
    read.return_value = None
    result = tools.business_days_after("2026-11-03", 5)
    assert result["date"] == "2026-11-10"
    assert result["note"] == tools.NO_HOLIDAYS_NOTE
    # one failed call is enough: the calendar is not asked again
    assert read.call_count == 1


def test_business_days_accept_digits_as_days(read: Mock) -> None:
    read.side_effect = calendar
    assert tools.business_days_after("2026-08-07", "5")["days"] == 5


@pytest.mark.parametrize(
    ("start_date", "days"),
    [("14.08.2026", 5), ("2026-08-07", "пять"), (None, 5), ("2026-08-07", 0), ("2026-08-07", 31)],
    ids=["wrong_date_format", "words_as_days", "no_date", "zero_days", "too_many_days"],
)
def test_business_days_reject_bad_input(read: Mock, start_date: Any, days: Any) -> None:
    assert "error" in tools.business_days_after(start_date, days)
    read.assert_not_called()


def test_refund_is_sent_with_an_idempotency_key(write: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARTNER_API_KEY", "test-key")
    write.return_value = {"order_id": "4126", "refund": "created", "amount": 3990}
    assert tools.create_refund(4126, 3990) == {"order_id": "4126", "amount": 3990, "refund": "created"}
    write.assert_called_once_with(
        tools.GATEWAY_URL + "/refund",
        {"order_id": "4126", "amount": 3990},
        "refund-4126",
        {"X-Api-Key": "test-key"},
    )


def test_refund_repeated_by_the_gateway_still_counts_as_created(write: Mock) -> None:
    write.return_value = {"order_id": "4126", "duplicate": True}
    assert tools.create_refund("4126", 3990)["refund"] == "created"


def test_refund_reports_an_unconfirmed_result(write: Mock) -> None:
    write.return_value = None
    assert "error" in tools.create_refund("4126", 3990)


def test_finish_wraps_the_answer() -> None:
    assert tools.finish("Готово") == {"answer": "Готово"}


def test_registry_has_a_function_for_every_tool_in_the_schema() -> None:
    assert list(tools.TOOL_FUNCTIONS) == [tool["function"]["name"] for tool in TOOL_SCHEMAS]
