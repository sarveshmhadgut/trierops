FROM python:3.11-slim AS builder

WORKDIR /app

ENV NLTK_DATA=/app/nltk_data

COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /bin/uv

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project --no-cache \
    && /app/.venv/bin/python -m nltk.downloader -d /app/nltk_data stopwords wordnet punkt punkt_tab

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    NLTK_DATA=/app/nltk_data \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/nltk_data /app/nltk_data

RUN touch .project-root

COPY config/params.yml config/params.yml
COPY src/__init__.py src/
COPY src/configuration/ src/configuration/
COPY src/pipeline/ src/pipeline/
COPY src/data/ src/data/
COPY src/features/ src/features/
COPY src/model/ src/model/
COPY src/entity/ src/entity/
COPY src/constants/ src/constants/
COPY src/utils/ src/utils/
COPY src/logger/ src/logger/
COPY src/exception/ src/exception/
COPY files/models/vectorizer.pkl files/models/vectorizer.pkl
COPY app/ app/

RUN addgroup --system --gid 1000 app && adduser --system --uid 1000 --ingroup app appuser \
    && chown -R appuser:app /app \
    && chmod -R go-w /app/nltk_data

USER 1000

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]

CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8080"]
