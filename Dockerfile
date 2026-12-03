# 303f (Azure step 3): the JBG web server as a Linux container for Azure App Service.
#
#   docker build -t jbg:0.21 .                       # without neural networks (default)
#   docker build -t jbg:0.21-neural --build-arg NEURAL=1 .
#
# Without NEURAL=1 the PyTorch, Keras and Flax algorithms show as "not installed
# on this server"; every other algorithm is the same. Settings come from the
# environment (App Service: App Settings), not from a .env file. See
# docs/deployment/azure.md.
FROM python:3.13-slim-bookworm

ARG NEURAL=0

# Microsoft ODBC Driver 18 for SQL Server (pyodbc).
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl gnupg ca-certificates \
 && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
      | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
 && echo "deb [arch=amd64,arm64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
      > /etc/apt/sources.list.d/microsoft-prod.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 unixodbc \
 && apt-get purge -y --auto-remove gnupg \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    JBG_HOST=0.0.0.0 \
    JBG_PORT=8000 \
    JBG_DATA_ROOT=/mnt/jbgdata

WORKDIR /app

# The same requirement files and tested versions as on Windows. Without
# NEURAL=1 the neural-network packages are left out; with it, PyTorch comes
# from its CPU-only index (the default Linux wheel brings GPU libraries).
COPY requirements.txt requirements-fastapi.txt constraints-tested.txt ./
RUN if [ "$NEURAL" = "1" ]; then \
        grep -v -E '^pytest([^A-Za-z0-9_.-]|$)' requirements.txt > /tmp/requirements.txt; \
        set -- --extra-index-url https://download.pytorch.org/whl/cpu; \
    else \
        grep -v -E '^(torch|skorch|scikeras|tensorflow|jax|optax|flax|pytest)([^A-Za-z0-9_.-]|$)' \
            requirements.txt > /tmp/requirements.txt; \
        set --; \
    fi \
 && pip install "$@" -r /tmp/requirements.txt -r requirements-fastapi.txt -c constraints-tested.txt \
 && rm /tmp/requirements.txt

COPY src ./src
COPY docs ./docs
COPY LICENSE README.md CHANGELOG.md ./

# A user without root rights. The engine writes timing calibration and
# checkpoints under src/output; everything else goes to JBG_DATA_ROOT, which
# is the Azure Files share in Azure.
RUN useradd --create-home --uid 1000 jbg \
 && mkdir -p /mnt/jbgdata src/output \
 && chown -R jbg /mnt/jbgdata src/output
USER jbg

EXPOSE 8000
# App Service uses its own health check (/api/health, set in the portal);
# this one serves `docker run` and other hosts.
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)"
CMD ["python", "src/JBGServe.py"]
