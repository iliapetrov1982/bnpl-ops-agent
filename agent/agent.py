"""Entry point of the agent: one request in, one result out."""
from typing import Any

from agent.graph import AGENT_GRAPH, MAX_STEPS, AgentState
from agent.guardrails import PolicyContext, redact
from support import journal

RESULT_FIELDS = ("answer", "decision", "steps", "tool_calls", "tools_used", "tokens")
# a step is two graph nodes (model, tools); the rest is the input check, the last model visit and the finish
RECURSION_LIMIT = 2 * MAX_STEPS + 5


def run_agent(text: str, context: PolicyContext, request_id: str) -> dict[str, Any]:
    """Runs the agent for one request and returns the answer with run statistics."""
    start: AgentState = {
        "text": text,
        "messages": [],
        "calls": [],
        "steps": 0,
        "tool_calls": 0,
        "tools_used": [],
        "tokens": 0,
        "answer": "",
        "decision": "",
    }
    journal.start_trace(request_id)
    try:
        journal.trace("request", text=redact(text))
        state = AGENT_GRAPH.invoke(start, context=context, config={"recursion_limit": RECURSION_LIMIT})
    finally:
        journal.stop_trace()
    return {field: state[field] for field in RESULT_FIELDS}
