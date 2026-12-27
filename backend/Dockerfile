FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/app/.cache/torch

WORKDIR /app

# Install CPU-only PyTorch and torchvision first to avoid CUDA wheels.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.2,<3" \
    "torchvision>=0.17,<1"

# Copy package metadata and source code (no datasets or artifacts are copied).
COPY pyproject.toml README.md alembic.ini ./
COPY alembic ./alembic
COPY ml ./ml
COPY backend ./backend

# Install InspectFlow and FastAPI/SQLAlchemy/Alembic runtime dependencies.
RUN pip install --no-cache-dir ".[api]"

# Prepare read-only mount points and writable torch weight cache for non-root user.
RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/artifacts/memory_banks /app/artifacts/thresholds /app/.cache/torch \
    && chown -R appuser:appuser /app/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
