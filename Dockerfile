# syntax=docker/dockerfile:1
# ── KrishiAI image ─────────────────────────────────────────────
# Stages:
#   base    → Python + serving dependencies (cached layer)
#   test    → + pytest; runs the MLOps model gate and the test suite
#   runtime → slim, non-root production image (default target)

FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt


FROM base AS test
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY . .
RUN mkdir -p reports
CMD ["sh", "-c", "python scripts/validate_model.py --report reports/model_report.json && pytest --junitxml=reports/junit.xml"]


FROM base AS runtime
ARG APP_VERSION=dev
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.title="krishiai" \
      org.opencontainers.image.description="KrishiAI crop disease detector (EfficientNet-B3 / ONNX / FastAPI)" \
      org.opencontainers.image.source="https://github.com/Sasank671/AgriTech-Crop-Disease-Detector" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.version="${APP_VERSION}"
ENV APP_VERSION=${APP_VERSION}

RUN useradd --create-home --uid 10001 krishi
COPY --chown=krishi main.py app_logging.py treatments.json ./
COPY --chown=krishi krishiai/ krishiai/
COPY --chown=krishi output/model.onnx output/model.onnx.data output/class_names.json output/metrics.json output/
USER krishi

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*"]
