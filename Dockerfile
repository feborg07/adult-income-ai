# Runtime only: no training, DVC retrieval, or Ollama server in this image.
FROM python:3.11.14-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser

# XGBoost and scikit-learn require the OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser \
    && mkdir -p /app/models/reference

WORKDIR /app
COPY requirements-runtime.txt ./
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt \
    && python -m pip check

# Preserve module paths required by Joblib and the existing inference loader.
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/llm.yml ./configs/llm.yml
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY docker/verify_reference.py ./docker/verify_reference.py
COPY configs/prompts/v3.0-array-evidence-first.txt ./configs/prompts/v3.0-array-evidence-first.txt

USER 10001:10001
EXPOSE 8501

# This checks the HTTP process, not model or LLM readiness (Task 9.3).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); opener.open('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

# Override only the container bind address; native Streamlit config is unchanged.
CMD ["python", "-m", "streamlit", "run", "src/app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
