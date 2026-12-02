"""Dict content flowing into an agent or team step must reach the model."""

import json
from typing import Any, AsyncIterator, Iterator, List

import pytest
from pydantic import BaseModel

from agno.agent import Agent
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.team import Team
from agno.workflow import Step, Workflow
from agno.workflow.types import StepInput, StepOutput

ORDER = {"order_id": 42, "items": ["apple", "pear"]}


class _RecordingModel(Model):
    """Offline model that records the user messages it is sent."""

    def __init__(self):
        super().__init__(id="recording", name="recording", provider="test")
        self.user_messages: List[Any] = []

    def _respond(self, messages) -> ModelResponse:
        self.user_messages.extend(m.content for m in messages if m.role == "user")
        response = ModelResponse(role="assistant", content="done")
        response.response_usage = MessageMetrics(input_tokens=1, output_tokens=1, total_tokens=2)
        return response

    def invoke(self, *args, messages=None, **kwargs) -> ModelResponse:
        return self._respond(messages)

    async def ainvoke(self, *args, messages=None, **kwargs) -> ModelResponse:
        return self._respond(messages)

    def invoke_stream(self, *args, messages=None, **kwargs) -> Iterator[ModelResponse]:
        yield self._respond(messages)

    async def ainvoke_stream(self, *args, messages=None, **kwargs) -> AsyncIterator[ModelResponse]:
        yield self._respond(messages)

    def _parse_provider_response(self, response: Any, **kwargs) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


def _extract(step_input: StepInput) -> StepOutput:
    return StepOutput(content=ORDER)


def _workflow(model: _RecordingModel) -> Workflow:
    agent = Agent(name="summarizer", model=model)
    return Workflow(name="orders", steps=[Step(name="extract", executor=_extract), Step(name="summarize", agent=agent)])


def _assert_saw_order(model: _RecordingModel) -> None:
    assert len(model.user_messages) == 1
    assert json.loads(model.user_messages[0]) == ORDER


def test_agent_step_receives_dict_from_previous_step():
    model = _RecordingModel()
    _workflow(model).run("go")
    _assert_saw_order(model)


def test_agent_step_receives_dict_from_previous_step_stream():
    model = _RecordingModel()
    for _ in _workflow(model).run("go", stream=True):
        pass
    _assert_saw_order(model)


@pytest.mark.asyncio
async def test_agent_step_receives_dict_from_previous_step_async():
    model = _RecordingModel()
    await _workflow(model).arun("go")
    _assert_saw_order(model)


@pytest.mark.asyncio
async def test_agent_step_receives_dict_from_previous_step_async_stream():
    model = _RecordingModel()
    async for _ in _workflow(model).arun("go", stream=True):
        pass
    _assert_saw_order(model)


def test_agent_step_receives_dict_workflow_input():
    model = _RecordingModel()
    workflow = Workflow(name="orders", steps=[Step(name="summarize", agent=Agent(name="summarizer", model=model))])

    workflow.run(input=ORDER)

    _assert_saw_order(model)


def test_team_step_receives_dict_from_previous_step():
    model = _RecordingModel()
    team = Team(name="reviewers", members=[Agent(name="member", model=_RecordingModel())], model=model)
    workflow = Workflow(name="orders", steps=[Step(name="extract", executor=_extract), Step(name="review", team=team)])

    workflow.run("go")

    _assert_saw_order(model)


def test_agent_step_with_input_schema_still_gets_validated_dict():
    class Order(BaseModel):
        order_id: int
        items: List[str]

    model = _RecordingModel()
    agent = Agent(name="summarizer", model=model, input_schema=Order)
    workflow = Workflow(
        name="orders", steps=[Step(name="extract", executor=_extract), Step(name="summarize", agent=agent)]
    )

    workflow.run("go")

    _assert_saw_order(model)


def test_message_shaped_dict_is_passed_through():
    model = _RecordingModel()
    workflow = Workflow(name="chat", steps=[Step(name="reply", agent=Agent(name="replier", model=model))])

    workflow.run(input={"role": "user", "content": "hello"})

    assert model.user_messages == ["hello"]
