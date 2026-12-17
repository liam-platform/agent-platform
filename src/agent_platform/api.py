import asyncio
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from openai import AsyncOpenAI
from pydantic import BaseModel, StringConstraints

from .agent import Model, RunResult, run_agent
from .notes import NoteTools
from .openai_model import OpenAIModel


class RunRequest(BaseModel):
    task: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class RunResponse(RunResult):
    id: UUID


class RunRecord(BaseModel):
    id: UUID
    started_at: datetime
    duration_ms: int
    status: str
    error: str | None
    steps: int
    tool_calls: int
    input_tokens: int
    output_tokens: int


def create_app(model: Model, notes: NoteTools, db_path: Path, token: str) -> FastAPI:
    if len(token) < 32:
        raise ValueError("AGENT_API_TOKEN must have at least 32 characters")
    gate = asyncio.Lock()
    bearer = HTTPBearer(auto_error=False)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, started_at TEXT NOT NULL, duration_ms INTEGER NOT NULL,
                    status TEXT NOT NULL, error TEXT, steps INTEGER NOT NULL,
                    tool_calls INTEGER NOT NULL, input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL
                )
            """)
        yield

    def authenticate(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), token.encode()
        ):
            raise HTTPException(401, "Invalid bearer token", headers={"WWW-Authenticate": "Bearer"})

    app = FastAPI(title="Notes Agent", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/runs", dependencies=[Depends(authenticate)])
    async def start_run(request: RunRequest) -> RunResponse:
        if gate.locked():
            raise HTTPException(429, "A run is already in progress")
        async with gate:
            run_id = uuid4()
            started_at = datetime.now(UTC)
            start = monotonic()
            result = await run_agent(model, notes, request.task)
            record = RunRecord(
                id=run_id, started_at=started_at, duration_ms=int((monotonic() - start) * 1000),
                **result.model_dump(exclude={"answer", "sources"}),
            )
            await asyncio.to_thread(save_record, db_path, record)
        return RunResponse(id=run_id, **result.model_dump())

    @app.get("/runs/{run_id}", dependencies=[Depends(authenticate)])
    def get_run(run_id: UUID) -> RunRecord:
        with closing(sqlite3.connect(db_path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM runs WHERE id = ?", (str(run_id),)).fetchone()
        if row is None:
            raise HTTPException(404, "Run not found")
        return RunRecord.model_validate(dict(row))

    return app


def save_record(db_path: Path, record: RunRecord) -> None:
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("""
            INSERT INTO runs (
                id, started_at, duration_ms, status, error, steps,
                tool_calls, input_tokens, output_tokens
            ) VALUES (
                :id, :started_at, :duration_ms, :status, :error, :steps,
                :tool_calls, :input_tokens, :output_tokens
            )
        """, record.model_dump(mode="json"))


def app_from_env() -> FastAPI:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=18, max_retries=1)
    return create_app(
        OpenAIModel(client, os.environ["OPENAI_MODEL"]),
        NoteTools(Path(os.environ["AGENT_NOTES_DIR"])),
        Path(os.getenv("AGENT_DB_PATH", ".data/runs.sqlite3")),
        os.environ["AGENT_API_TOKEN"],
    )
