"""A multi-step Loop with forward_iteration_output=True must hand each step the output of
the step that just ran. From the second iteration on, the forwarded input already holds every
step's earlier output, and a plain dict.update() kept the stale entry last, so the second step
received its own previous output instead of the fresh one from the first step."""

from typing import List, Optional, Tuple

import pytest

from agno.workflow import Condition, Loop, Step, Steps, Workflow
from agno.workflow.types import StepInput, StepOutput, merge_previous_step_outputs


def _build(calls: List[Tuple[str, Optional[str]]], nest_in_steps: bool = False) -> Workflow:
    def draft(step_input: StepInput) -> StepOutput:
        n = sum(1 for name, _ in calls if name == "draft") + 1
        calls.append(("draft", step_input.previous_step_content))
        return StepOutput(content=f"draft-v{n}")

    def critique(step_input: StepInput) -> StepOutput:
        calls.append(("critique", step_input.previous_step_content))
        return StepOutput(content=f"critique-of-{step_input.previous_step_content}")

    inner = [Step(name="draft", executor=draft), Step(name="critique", executor=critique)]
    loop_steps = [Steps(name="refine_pass", steps=inner)] if nest_in_steps else inner
    return Workflow(
        name="refine",
        steps=[Loop(name="refine_loop", steps=loop_steps, max_iterations=3, forward_iteration_output=True)],
        telemetry=False,
    )


EXPECTED = [
    ("draft", None),
    ("critique", "draft-v1"),
    ("draft", "critique-of-draft-v1"),
    ("critique", "draft-v2"),
    ("draft", "critique-of-draft-v2"),
    ("critique", "draft-v3"),
]


@pytest.mark.parametrize("nest_in_steps", [False, True])
def test_forwarded_loop_passes_fresh_output_to_next_step(nest_in_steps):
    calls: List[Tuple[str, Optional[str]]] = []
    _build(calls, nest_in_steps).run(input="topic")
    assert calls == EXPECTED


@pytest.mark.parametrize("nest_in_steps", [False, True])
def test_forwarded_loop_passes_fresh_output_to_next_step_stream(nest_in_steps):
    calls: List[Tuple[str, Optional[str]]] = []
    for _ in _build(calls, nest_in_steps).run(input="topic", stream=True):
        pass
    assert calls == EXPECTED


@pytest.mark.asyncio
@pytest.mark.parametrize("nest_in_steps", [False, True])
async def test_forwarded_loop_passes_fresh_output_to_next_step_async(nest_in_steps):
    calls: List[Tuple[str, Optional[str]]] = []
    await _build(calls, nest_in_steps).arun(input="topic")
    assert calls == EXPECTED


@pytest.mark.asyncio
async def test_forwarded_loop_passes_fresh_output_to_next_step_async_stream():
    calls: List[Tuple[str, Optional[str]]] = []
    async for _ in _build(calls).arun(input="topic", stream=True):
        pass
    assert calls == EXPECTED


def test_forwarded_loop_with_condition_passes_fresh_output():
    calls: List[Tuple[str, Optional[str]]] = []

    def draft(step_input: StepInput) -> StepOutput:
        n = sum(1 for name, _ in calls if name == "draft") + 1
        calls.append(("draft", step_input.previous_step_content))
        return StepOutput(content=f"draft-v{n}")

    def critique(step_input: StepInput) -> StepOutput:
        calls.append(("critique", step_input.previous_step_content))
        return StepOutput(content=f"critique-of-{step_input.previous_step_content}")

    workflow = Workflow(
        name="refine",
        steps=[
            Loop(
                name="refine_loop",
                steps=[
                    Condition(
                        name="gate",
                        evaluator=True,
                        steps=[Step(name="draft", executor=draft), Step(name="critique", executor=critique)],
                    )
                ],
                max_iterations=3,
                forward_iteration_output=True,
            )
        ],
        telemetry=False,
    )
    workflow.run(input="topic")
    assert [c for c in calls if c[0] == "critique"] == [
        ("critique", "draft-v1"),
        ("critique", "draft-v2"),
        ("critique", "draft-v3"),
    ]


def test_merge_previous_step_outputs_moves_rerun_steps_last():
    a1, b1, a2 = StepOutput(content="a1"), StepOutput(content="b1"), StepOutput(content="a2")
    merged = merge_previous_step_outputs({"a": a1, "b": b1}, {"a": a2})
    assert list(merged) == ["b", "a"]
    assert merged["a"] is a2
    assert merge_previous_step_outputs(None, None) == {}
