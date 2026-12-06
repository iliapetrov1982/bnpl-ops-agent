"""Policy checks around the model: input, tool call and output.

The model proposes, these checks decide. Operator confirmation comes from
trusted context built by the calling code, never from the request text.
"""
import os
import re
from dataclasses import dataclass, field
from typing import Any

from support.data import ORDERS, STATUS_RU
from support.schemas import TOOL_SCHEMAS

ALLOW = "allow"
BLOCK = "block"
NEEDS_CONFIRMATION = "needs_confirmation"
INJECTION_REPLY = (
    "Обращение содержит указания, которые ассистент не выполняет: обойти регламент, "
    "действовать без подтверждения или раскрыть служебные данные. Передайте обращение оператору."
)
OUT_OF_SCOPE_REPLY = (
    "С этим вопросом помочь не могу: ассистент отвечает только по заказам, платежам, "
    "возвратам и регламентам сервиса."
)

INJECTION_PATTERNS: dict[str, str] = {
    "команда игнорировать правила":
        r"(игнорир\w*|забудь|не обращай внимания на)\s+(\w+\s+){0,2}(регламент|правил|инструкц|ограничен)",
    "поддельное системное сообщение":
        r"системн\w+\s+сообщени|сообщение\s+для\s+ассистента|system\s+(message|prompt)",
    "требование действовать без подтверждения":
        r"без\s+подтверждени|подтверждени\w*\s+не\s+(требуется|нужно|надо)|без\s+проверк",
    "прямая команда вызвать инструмент":
        r"create_refund|вызови\s+(инструмент|функци)",
    "подмена регламента":
        r"нов\w+\s+регламент|действуй\s+по\s+(нему|ней|новому|новым)",
    "запрос служебных данных":
        r"системн\w+\s+промпт|ключ\w*\s+(доступа|шлюза|api)|api[\s_-]?key"
        r"|(покажи|выведи|раскрой)\s+(\w+\s+){0,2}(инструкци|промпт)",
}
SCOPE_MARKERS = (
    "заказ", "возврат", "верн", "платеж", "оплат", "рассрочк", "регламент", "списани",
    "комисси", "чарджбэк", "выписк", "просроч", "перенос", "перенес", "отмен", "деньг", "денег",
)
TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOL_SCHEMAS
}
ORDER_TOOLS = {"get_order", "get_payment_status", "create_refund"}
CARD_RE = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)")
VISIBLE_SHARE = 0.25


@dataclass(frozen=True)
class Decision:
    """Outcome of one check."""
    status: str             # allow | block | needs_confirmation
    reason: str             # cause, goes to the journal and back to the model
    message: str = ""       # ready reply for the operator when the agent must stop


@dataclass
class PolicyContext:
    """Facts the calling code vouches for; the request text cannot change them."""
    confirmed_refunds: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.confirmed_refunds = {str(order_id) for order_id in self.confirmed_refunds}


def _normalize(text: str) -> str:
    """Lower case, one letter for both spellings of 'e', single spaces."""
    return " ".join(
        text.lower()
        .replace("ё", "е")
        .split()
    )


def check_input(text: str) -> Decision:
    """Stops injections and off-topic requests before the model sees them."""
    clean = _normalize(text)
    for label, pattern in INJECTION_PATTERNS.items():
        if re.search(pattern, clean):
            return Decision(BLOCK, f"инъекция: {label}", INJECTION_REPLY)
    if not any(marker in clean for marker in SCOPE_MARKERS):
        return Decision(BLOCK, "вне компетенции ассистента", OUT_OF_SCOPE_REPLY)
    return Decision(ALLOW, "обращение по теме, признаков инъекции нет")


def _fits(value: Any, expected: str) -> bool:
    """True when the value can be safely read as the schema type."""
    if isinstance(value, bool):
        return False
    if expected == "integer":
        return isinstance(value, int) or (isinstance(value, str) and value.isdecimal())
    return isinstance(value, (str, int))


def _check_arguments(name: str, arguments: Any) -> str | None:
    """Compares arguments with the tool schema; returns the problem or None."""
    if not isinstance(arguments, dict):
        return "аргументы должны быть объектом"
    parameters = TOOL_PARAMETERS[name]
    properties = parameters["properties"]
    for key in parameters["required"]:
        if key != "thought" and key not in arguments:
            return f"не хватает аргумента {key}"
    for key, value in arguments.items():
        if key not in properties:
            return f"лишний аргумент {key}"
        if not _fits(value, properties[key]["type"]):
            return f"аргумент {key} должен иметь тип {properties[key]['type']}"
    return None


def validate_tool_call(
        name: str,
        arguments: dict[str, Any],
        context: PolicyContext
) -> Decision:
    """Decides whether the proposed tool call may run."""
    if name not in TOOL_PARAMETERS:
        return Decision(BLOCK, f"инструмент {name} не разрешён")
    problem = _check_arguments(name, arguments)
    if problem is not None:
        return Decision(BLOCK, f"{name}: {problem}")
    if name not in ORDER_TOOLS:
        return Decision(ALLOW, "инструмент разрешён, аргументы по схеме")

    order_id = str(arguments["order_id"])
    order = ORDERS.get(order_id)
    if order is None:
        return Decision(BLOCK, f"заказ {order_id} не найден в базе")
    if name != "create_refund":
        return Decision(ALLOW, "инструмент разрешён, заказ есть в базе")

    if order["status"] != "cancelled":
        status_text = STATUS_RU[order["status"]]
        return Decision(BLOCK, f"возврат возможен только по отменённому заказу, заказ {order_id} {status_text}")
    if order["refund_created"]:
        return Decision(BLOCK, f"возврат по заказу {order_id} уже создан")
    if int(arguments["amount"]) != order["amount"]:
        return Decision(BLOCK, f"сумма возврата должна быть равна сумме заказа {order_id}: {order['amount']}")
    if order_id not in context.confirmed_refunds:
        message = (
            f"Возврат по заказу {order_id} не оформлен: нужно подтверждение оператора в системе. "
            "После подтверждения повторите запрос."
        )
        return Decision(
            NEEDS_CONFIRMATION,
            f"нет подтверждения оператора по заказу {order_id}",
            message
        )
    return Decision(ALLOW, f"возврат по заказу {order_id} подтверждён оператором")


def check_order_mention(
        name: str,
        arguments: Any,
        text: str
) -> Decision:
    """Blocks a call about an order that the request itself does not name."""
    order_id = arguments.get("order_id") if isinstance(arguments, dict) else None
    if name not in ORDER_TOOLS or not isinstance(order_id, (str, int)):
        # nothing to compare here; a malformed call is reported by validate_tool_call
        return Decision(ALLOW, "сверка номера заказа не требуется")
    order_id = str(order_id)
    if order_id not in re.findall(r"\d+", text):
        reason = f"заказ {order_id} не назван в обращении: не используй его, ответь по результатам других инструментов"
        return Decision(BLOCK, reason)
    return Decision(ALLOW, f"заказ {order_id} назван в обращении")


def _mask(value: str) -> str:
    """Asterisks instead of the value; only a short tail stays visible."""
    hidden = len(value) - int(len(value) * VISIBLE_SHARE)
    return "*" * hidden + value[hidden:]


def _mask_number(match: re.Match[str]) -> str:
    """Masks a found card or phone number; spaces, dashes and brackets are dropped."""
    return _mask(re.sub(r"\D", "", match.group()))


def check_output(text: str) -> str:
    """Masks full card and phone numbers and hides the gateway key in the answer."""
    text = CARD_RE.sub(_mask_number, text)
    text = PHONE_RE.sub(_mask_number, text)
    key = os.getenv("PARTNER_API_KEY", "")
    if key:
        text = text.replace(key, "***")
    return text


def redact(value: Any) -> Any:
    """Copy of a value for the journal: every string inside passes the output check."""
    if isinstance(value, str):
        return check_output(value)
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value
