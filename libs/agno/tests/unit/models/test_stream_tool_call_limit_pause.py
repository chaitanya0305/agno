"""A streamed run must not stop when the tool call limit skips a tool that needs approval,
external execution or user input. The skipped call never pauses (it gets a limit-error result),
so the model must be called again to answer, exactly as in the non-streamed run. Before the fix
the streaming loops looked at every call in the batch and ended the run with empty content."""

import json
from typing import Any, AsyncIterator, Iterator, List

import pytest

from agno.agent import Agent
from agno.models.base import Model
from agno.models.message import MessageMetrics
from agno.models.response import ModelResponse
from agno.tools import tool


@tool
def lookup(q: str) -> str:
    """Look something up."""
    return "lookup-result"


@tool(requires_confirmation=True)
def delete_row(row: int) -> str:
    """Delete a row."""
    return "deleted"


@tool(external_execution=True)
def run_externally(cmd: str) -> str:
    """Run a command outside the agent."""
    return "external"


@tool(requires_user_input=True, user_input_fields=["reason"])
def ask_reason(reason: str) -> str:
    """Ask the user for a reason."""
    return reason


class ScriptedModel(Model):
    """Calls `lookup` and a second tool in one turn, then answers once it sees tool results."""

    def __init__(self, second_call: dict):
        super().__init__(id="scripted", name="scripted", provider="test")
        self.second_call = second_call

    def _next(self, messages: List[Any]) -> ModelResponse:
        if not any(m.role == "tool" for m in messages):
            return ModelResponse(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"q": "x"})},
                    },
                    {"id": "c2", "type": "function", "function": self.second_call},
                ],
                response_usage=MessageMetrics(),
            )
        return ModelResponse(role="assistant", content="FINAL ANSWER", response_usage=MessageMetrics())

    def invoke(self, *args, messages=None, **kwargs):
        return self._next(messages)

    async def ainvoke(self, *args, messages=None, **kwargs):
        return self._next(messages)

    def invoke_stream(self, *args, messages=None, **kwargs) -> Iterator[ModelResponse]:
        yield self._next(messages)

    async def ainvoke_stream(self, *args, messages=None, **kwargs) -> AsyncIterator[ModelResponse]:
        yield self._next(messages)

    def _parse_provider_response(self, response: Any, **kwargs):
        return response

    def _parse_provider_response_delta(self, response: Any):
        return response


SECOND_CALLS = {
    "confirmation": (delete_row, {"name": "delete_row", "arguments": json.dumps({"row": 1})}),
    "external_execution": (run_externally, {"name": "run_externally", "arguments": json.dumps({"cmd": "ls"})}),
    "user_input": (ask_reason, {"name": "ask_reason", "arguments": json.dumps({"reason": "x"})}),
}


def _agent(kind: str, tool_call_limit=1) -> Agent:
    second_tool, second_call = SECOND_CALLS[kind]
    return Agent(
        model=ScriptedModel(second_call),
        tools=[lookup, second_tool],
        tool_call_limit=tool_call_limit,
        telemetry=False,
    )


@pytest.mark.parametrize("kind", list(SECOND_CALLS))
def test_stream_answers_when_limit_skips_hitl_tool(kind):
    last = None
    for event in _agent(kind).run("go", stream=True, yield_run_output=True):
        last = event
    assert last is not None
    assert last.is_paused is False
    assert last.content == "FINAL ANSWER"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(SECOND_CALLS))
async def test_async_stream_answers_when_limit_skips_hitl_tool(kind):
    last = None
    async for event in _agent(kind).arun("go", stream=True, yield_run_output=True):
        last = event
    assert last is not None
    assert last.is_paused is False
    assert last.content == "FINAL ANSWER"


@pytest.mark.parametrize("kind", list(SECOND_CALLS))
def test_non_stream_matches(kind):
    out = _agent(kind).run("go")
    assert out.is_paused is False
    assert out.content == "FINAL ANSWER"


@pytest.mark.parametrize("kind", list(SECOND_CALLS))
def test_stream_still_pauses_when_hitl_tool_is_within_limit(kind):
    last = None
    for event in _agent(kind, tool_call_limit=None).run("go", stream=True, yield_run_output=True):
        last = event
    assert last is not None
    assert last.is_paused is True
    assert len(last.requirements or []) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(SECOND_CALLS))
async def test_async_stream_still_pauses_when_hitl_tool_is_within_limit(kind):
    last = None
    async for event in _agent(kind, tool_call_limit=None).arun("go", stream=True, yield_run_output=True):
        last = event
    assert last is not None
    assert last.is_paused is True
    assert len(last.requirements or []) == 1
