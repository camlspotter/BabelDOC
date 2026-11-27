FROM ghcr.io/astral-sh/uv:0.11.2 AS uv
FROM python:3.12-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libglib2.0-0 libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY babeldoc/ ./babeldoc/
COPY babeldoc_gui.py usage.py ./
RUN uv sync --frozen --no-dev
RUN mkdir -p /app/_data /app/_log \
    && ln -s /app/_log/babeldoc_gui.log /app/babeldoc_gui.log \
    && ln -s /app/_log/llm_input_output.log /app/llm_input_output.log

EXPOSE 5006
CMD ["/app/.venv/bin/python", "babeldoc_gui.py", "--server-port", "5006"]
