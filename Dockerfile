# Serving image: the API and the MLflow tooling, CPU-only PyTorch, non-root user.
#   docker build -t engineguard .
# The model is not baked in: mount a bundle (ENGINEGUARD_BUNDLE) or point at an MLflow server.

FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv venv /opt/venv
# CPU wheels first: the default torch wheel pulls in GBs of CUDA libraries
RUN uv pip install torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install .

FROM python:3.11-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
USER app
WORKDIR /home/app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "engineguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
