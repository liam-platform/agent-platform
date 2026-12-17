FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5.29 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable \
    && install -d -o 10001 -g 10001 /data
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "agent_platform.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
