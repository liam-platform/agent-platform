import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelTurn:
    text: str = ""
    calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    completed: bool = True


class ModelSession(Protocol):
    async def next_turn(
        self, results: list[tuple[str, dict[str, Any]]], max_output_tokens: int
    ) -> ModelTurn: ...


class Model(Protocol):
    def session(
        self, task: str, tools: list[dict[str, Any]]
    ) -> ModelSession: ...


class Tools(Protocol):
    def definitions(self) -> list[dict[str, Any]]: ...

    def execute(self, call: ToolCall) -> dict[str, Any]: ...


class RunResult(BaseModel):
    status: str = "failed"
    answer: str | None = None
    sources: list[str] = Field(default_factory=list)
    error: str | None = None
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ModelError(Exception):
    """A provider request failed."""


async def run_agent(
    model: Model,
    tools: Tools,
    task: str,
    *,
    max_steps: int = 6,
    max_tool_calls: int = 5,
    max_output_tokens: int = 2400,
    timeout: float = 45,
) -> RunResult:
    session = model.session(task, tools.definitions())
    result = RunResult()
    tool_results = []
    try:
        async with asyncio.timeout(timeout):
            for _ in range(max_steps):
                remaining = max_output_tokens - result.output_tokens
                if remaining < 16:
                    break
                result.steps += 1
                turn = await session.next_turn(tool_results, remaining)
                result.input_tokens += turn.input_tokens
                result.output_tokens += turn.output_tokens
                if not turn.completed:
                    result.error = "model_response_incomplete"
                    return result
                if not turn.calls:
                    if turn.text.strip():
                        result.status = "completed"
                        result.answer = turn.text
                    else:
                        result.error = "empty_model_response"
                    return result
                if (
                    result.steps == max_steps
                    or result.tool_calls + len(turn.calls) > max_tool_calls
                    or max_output_tokens - result.output_tokens < 16
                ):
                    break
                tool_results = []
                for call in turn.calls:
                    payload = await asyncio.to_thread(tools.execute, call)
                    result.tool_calls += 1
                    tool_results.append((call.id, payload))
                    if call.name == "read_note" and "content" in payload:
                        path = payload["path"]
                        if path not in result.sources:
                            result.sources.append(path)
    except TimeoutError:
        result.error = "run_timeout"
        return result
    except ModelError:
        result.error = "model_request_failed"
        return result
    result.error = "run_budget_exhausted"
    return result
