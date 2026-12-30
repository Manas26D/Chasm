# Chasm API. Build from the repository root:  docker build -f backend/Dockerfile -t chasm-api .
FROM python:3.12-slim AS runtime

# Set INSTALL_GENERATION=false for a smaller image without SDV/PyTorch (the Generator page then reports it as unavailable).
ARG INSTALL_GENERATION=true

# The service user's home is read-only: library caches (matplotlib, numba via shap, XDG) go to /tmp.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CHASM_DATA_DIR=/srv/chasm/data \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    XDG_CACHE_HOME=/tmp/cache

# libgomp is required by LightGBM and XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/chasm/backend
COPY backend/requirements.txt backend/requirements-generation.txt ./
RUN pip install -r requirements.txt \
    && if [ "$INSTALL_GENERATION" = "true" ]; then \
         pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
         && pip install -r requirements-generation.txt; \
       fi

COPY backend/app ./app
COPY sample_data /srv/chasm/sample_data

# Run as an unprivileged user; uploads, the SQLite database and reports live in the data volume.
RUN useradd --system --uid 10001 --home-dir /srv/chasm chasm \
    && mkdir -p /srv/chasm/data \
    && chown -R chasm:chasm /srv/chasm/data
USER chasm

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

# Exactly one worker process: analysis and generation jobs run in this process's thread pool
# (CHASM_ANALYSIS_WORKERS), and startup marks unfinished jobs as interrupted. A second worker would
# mark the first one's running jobs as failed. Scale with CHASM_ANALYSIS_WORKERS / CHASM_ML_THREADS.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", \
     "--timeout-graceful-shutdown", "20"]
