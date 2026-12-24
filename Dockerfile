# NOVA in a container: the Gemini realtime mode and the Groq backup (with the local voices).
# The fully offline mode and local camera vision need MLX on Apple Silicon, so they are not here:
# run `make install && make run` on a Mac for those.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# The voices (Kokoro and Piper, ~260 MB), baked into the image. The downloader is a standalone
# file, so this layer is cached until it changes.
COPY nova_avatar/models.py /tmp/download_models.py
RUN python /tmp/download_models.py --voice-only

COPY main.py README.md LICENSE ./
COPY nova_avatar nova_avatar
COPY frontend frontend
COPY knowledge knowledge
COPY prompts prompts
COPY scripts scripts
RUN uv sync --frozen --no-dev

RUN useradd --create-home nova && mkdir -p data && chown -R nova data
USER nova

ENV NOVA_HOST=0.0.0.0 NOVA_PORT=8765
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health')"
CMD ["python", "main.py"]
