# The engine as a long-lived service.
#
# Only the Python side ships here: the front end is static and lives on Vercel,
# which proxies /api to this container. So there is no web/dist in the image and
# the SPA catch-all route never mounts -- this process answers /api and nothing
# else.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies resolve from pyproject alone, so they cache across source edits.
COPY pyproject.toml README.md ./
COPY src/cascade/__init__.py src/cascade/__init__.py
RUN pip install --upgrade pip && pip install ".[api]"

COPY src ./src
COPY data/fixtures ./data/fixtures
RUN pip install --no-deps -e .

# Offline is the library default, so an unconfigured checkout runs on fixtures.
# A deployed engine is the opposite case: it exists to be live.
ENV CASCADE_OFFLINE=false \
    COINGECKO_PLAN=pro \
    CASCADE_WARM=1 \
    CASCADE_REFRESH_SECONDS=1800

EXPOSE 8000

# One worker on purpose. The graph is a process-level singleton that costs
# minutes to build; N workers would mean N independent sweeps, N copies in
# memory, and answers that disagree with each other about what the market is.
CMD ["uvicorn", "cascade.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
