import asyncio
import json

import httpx
from openai import AsyncOpenAI

from agent_platform.agent import ModelTurn, ToolCall, run_agent
from agent_platform.api import create_app
from agent_platform.notes import NoteTools
from agent_platform.openai_model import OpenAIModel

TOKEN = "test-token-at-least-thirty-two-characters"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


class ScriptedModel:
    def __init__(self, *turns):
        self.turns = turns
        self.results = []

    def session(self, task, tools):
        assert task
        assert [tool["name"] for tool in tools] == ["search_notes", "read_note"]
        self.results = []
        return self

    async def next_turn(self, results, max_output_tokens):
        assert max_output_tokens > 0
        self.results.append(results)
        return self.turns[len(self.results) - 1]


def test_run_api(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "backups.md").write_text("Keep a weekly backup.")
    model = ScriptedModel(
        ModelTurn(calls=(ToolCall("c1", "search_notes", '{"query":"backup"}'),)),
        ModelTurn(calls=(ToolCall("c2", "read_note", '{"path":"backups.md"}'),)),
        ModelTurn(text="Keep a weekly backup (`backups.md`).", input_tokens=42),
    )
    app = create_app(model, NoteTools(notes), tmp_path / "db.sqlite", TOKEN)

    async def execute():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            unauthorized = await client.post("/runs", json={"task": "Backups?"})
            assert unauthorized.status_code == 401
            response = await client.post("/runs", json={"task": "Backups?"}, headers=HEADERS)
            assert response.status_code == 200
            run = response.json()
            assert run["status"] == "completed"
            assert run["sources"] == ["backups.md"]
            assert model.results[1] == [("c1", {"paths": ["backups.md"]})]
            assert model.results[2][0][1]["content"] == "Keep a weekly backup."
            response = await client.get(f"/runs/{run['id']}", headers=HEADERS)
            assert response.status_code == 200
            record = response.json()
            assert record["input_tokens"] == 42
            assert record["tool_calls"] == 2
            assert "answer" not in record

    asyncio.run(execute())


def test_tool_rejects_invalid_names_paths_and_arguments(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("private")
    (notes / "link.md").symlink_to(outside)
    (notes / "dir").symlink_to(tmp_path, target_is_directory=True)
    tools = NoteTools(notes)
    for path in ("../secret.md", str(outside), "link.md", "dir/secret.md", ".hidden.md"):
        assert "error" in tools.execute(ToolCall("1", "read_note", json.dumps({"path": path})))
    assert tools.execute(ToolCall("2", "search_notes", '{"query":"link"}')) == {"paths": []}
    assert tools.execute(ToolCall("3", "read_note", '{"path":4}')) == {"error": "invalid_arguments"}
    assert tools.execute(ToolCall("4", "shell", "{}")) == {"error": "unknown_tool"}


def test_agent_stops_before_a_tool_that_cannot_be_followed_by_a_model_turn(tmp_path):
    model = ScriptedModel(ModelTurn(calls=(ToolCall("c1", "read_note", "{}"),)))
    result = asyncio.run(run_agent(model, NoteTools(tmp_path), "task", max_steps=1))
    assert result.error == "run_budget_exhausted"
    assert result.tool_calls == 0


def test_agent_timeout(tmp_path):
    class SlowModel(ScriptedModel):
        async def next_turn(self, results, max_output_tokens):
            await asyncio.sleep(10)

    result = asyncio.run(run_agent(SlowModel(), NoteTools(tmp_path), "task", timeout=0.01))
    assert result.error == "run_timeout"


def test_openai_round_trip_uses_function_call_id(tmp_path):
    (tmp_path / "note.md").write_text("Sample")
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        output = [{
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read_note", "arguments": '{"path":"note.md"}', "status": "completed",
        }]
        if len(requests) == 2:
            output = [{
                "type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
                "content": [{"type": "output_text", "text": "Sample (`note.md`)", "annotations": []}],
            }]
        return httpx.Response(200, json={"status": "completed", "output": output})

    async def execute():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            async with AsyncOpenAI(api_key="test-key", http_client=http) as client:
                return await run_agent(OpenAIModel(client, "test-model"), NoteTools(tmp_path), "task")

    result = asyncio.run(execute())
    assert result.status == "completed"
    assert result.sources == ["note.md"]
    assert all(body["store"] is False for body in requests)
    assert requests[1]["input"][-2]["id"] == "fc_1"
    output = requests[1]["input"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call_1"
    assert json.loads(output["output"])["content"] == "Sample"
