"""Tools the agent can call: partner gateway, working-day calendar, refunds.

Every network call goes through the retry wrappers, and every tool returns
a dict that goes back to the model as an observation.
"""
import os
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from agent.reliability import read_with_retry, write_with_check
from support.data import MONTHS, get_order, search_regulations

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://127.0.0.1:8010")
CALENDAR_URL = "https://isdayoff.ru"
MAX_DAYS = 30
NO_HOLIDAYS_NOTE = "праздники не учтены"


def _gateway_headers() -> dict[str, str]:
    """Auth header for the partner gateway; the key comes from the environment."""
    return {"X-Api-Key": os.getenv("PARTNER_API_KEY", "")}


def get_payment_status(order_id: str) -> dict[str, Any]:
    """Payment status of an order as the partner gateway reports it."""
    data = read_with_retry(
        GATEWAY_URL + "/payment_status",
        {"order_id": str(order_id)},
        _gateway_headers()
    )
    if data is None:
        return {"error": "не удалось получить статус платежа у партнёра, попробуйте позже"}
    return data


def _is_day_off(day: date) -> bool | None:
    """Asks the production calendar; None when it gave no answer."""
    code = read_with_retry(f"{CALENDAR_URL}/{day:%Y%m%d}")
    if code is None:
        return None
    return code == 1


def _date_text(day: date) -> str:
    """Date the way the operator reads it: day, Russian month name, year."""
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def business_days_after(
        start_date: str,
        days: int
) -> dict[str, Any]:
    """Date N working days after start_date; the start day itself is not counted."""
    try:
        day = date.fromisoformat(start_date)
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "нужны дата в формате ГГГГ-ММ-ДД и целое число дней"}
    if not 1 <= days <= MAX_DAYS:
        return {"error": f"число рабочих дней должно быть от 1 до {MAX_DAYS}"}
    calendar_ok = True
    counted = 0
    while counted < days:
        day += timedelta(days=1)
        if day.weekday() >= 5:
            continue
        if calendar_ok:
            day_off = _is_day_off(day)
            if day_off is None:
                # stop asking after the first failure: each lost call costs three timeouts
                calendar_ok = False
            elif day_off:
                continue
        counted += 1
    result = {
        "start_date": start_date,
        "days": days,
        "date": day.isoformat(),
        "date_text": _date_text(day)
    }
    if not calendar_ok:
        result["note"] = NO_HOLIDAYS_NOTE
    return result

def create_refund(
        order_id: str,
        amount: int
) -> dict[str, Any]:
    """Creates a refund at the partner; a repeat is safe thanks to the idempotency key."""
    payload = {"order_id": str(order_id), "amount": amount}
    data = write_with_check(
        GATEWAY_URL + "/refund",
        payload,
        f"refund-{order_id}",
        _gateway_headers()
    )
    if data is None:
        return {"error": "партнёр не подтвердил возврат, повторите попытку позже"}
    return {"order_id": str(order_id), "amount": amount, "refund": "created"}


def finish(answer: str) -> dict[str, Any]:
    """Final answer; calling it tells the agent loop to stop."""
    return {"answer": answer}


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_regulations": search_regulations,
    "get_order": get_order,
    "get_payment_status": get_payment_status,
    "business_days_after": business_days_after,
    "create_refund": create_refund,
    "finish": finish,
}
