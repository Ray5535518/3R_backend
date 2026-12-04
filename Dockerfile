FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml setup.cfg README.md ./
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-cache-dir .

EXPOSE 8000

# Default container mode executes the CLI tool.
# compose.yaml overrides entrypoint to launch the FastAPI uvicorn server.
ENTRYPOINT ["iris-predict"]
CMD ["--help"]
