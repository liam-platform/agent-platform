# Notes agent platform · v1

Run a read-only Markdown assistant on the Mac mini and call it from a MacBook CLI. The mini runs one FastAPI container with an in-process Python agent loop and SQLite for run metadata. OpenAI hosts the model.

## Mac mini

From this directory, copy `.env.example` to `.env`. Set `OPENAI_API_KEY` and `OPENAI_MODEL` to a Responses API model with function calling that your project can access. Generate an `AGENT_API_TOKEN` with `openssl rand -hex 32`. Compose mounts the sample notes by default. To use a different folder, set `AGENT_HOST_NOTES_DIR` to its absolute path.

```sh
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health
```

The service binds to loopback. The notes mount is read-only and SQLite is stored in the named `runs` volume. Use a dedicated notes folder and remember that excerpts returned by tools are sent to OpenAI. The service requests `store=false` and records run counts, timing, token usage and errors in SQLite. It does not persist prompts, tool output or answers there.

## MacBook

Enable Remote Login on the mini for your account if you plan to use an SSH tunnel. In one terminal, keep the tunnel open, replacing `your-user@your-mini` with your mini's SSH login.

```sh
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 your-user@your-mini
```

In another terminal, set `AGENT_API_TOKEN` to the same value as on the mini. The MacBook CLI needs only this token. From this directory, with `uv` installed:

```sh
uv sync --locked
uv run --locked notes-agent "What did I decide about backups?"
uv run --locked pytest -q
```

Use `GET /runs/{id}` with the bearer token to inspect stored run metadata. The CLI prints the run ID to stderr. Adjust the local and remote ports in the tunnel and set `AGENT_URL` when using a different port.

## How the code is divided

- `api.py` owns authentication, admission and run records. One run fits in one HTTP request. Concurrent requests receive HTTP 429. A restart can interrupt an active run.
- `agent.py` owns the tool loop and limits. Each run has up to six model turns, five tool calls, 2,400 generated tokens and a 45-second deadline.
- `openai_model.py` adapts the Responses API to a per-run model session. It keeps the model exchange in memory and hands each result back with its original function call ID.
- `notes.py` owns the tool allowlist and filesystem access. Reads return the first 8 KiB of Markdown and search scans a bounded number of entries. The API returns the actual paths read alongside the model's answer.

Add a model by implementing the `Model` and `ModelSession` interfaces. Add a read-only tool through the tool registry. To experiment with OpenShell later, run the agent loop and its tools in the sandbox behind the existing API. These seams can be exercised with the fake model in the test suite.
