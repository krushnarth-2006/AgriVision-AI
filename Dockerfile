# ─────────────────────────────────────────────────────────────
#  AgriVision AI — Backend Production Dockerfile
#  Serves the FastAPI backend on port 8000.
#  Frontend is static (served separately or by a web server).
# ─────────────────────────────────────────────────────────────

FROM python:3.12-slim AS base

# System dependencies (keep minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────
# Runtime dependencies are pinned. Install CPU-only PyTorch separately so the
# production image does not pull CUDA libraries for this CPU inference service.
COPY requirements-runtime.txt ./requirements-runtime.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
    && pip install --no-cache-dir -r requirements-runtime.txt

# ── Copy backend source ───────────────────────────────────────
COPY backend/ ./backend/
# Package runtime metadata and the two registered model artifacts, not datasets.
COPY data/model_registry.json data/plants.json data/disease_taxonomy.json \
     data/disease_knowledge.json data/risk_rules.json data/market.json ./data/
COPY data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/ ./data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/
COPY data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/best_model_bundle/ ./data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/best_model_bundle/
COPY data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/evaluation_report.json ./data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/evaluation_report.json
COPY mlops/    ./mlops/
COPY params.yaml .

# ── Create non-root user (security best practice) ────────────
RUN useradd -m -u 1001 agrivision \
    && mkdir -p /mlruns /var/lib/agrivision \
    && chown -R agrivision:agrivision /app/data /mlruns /var/lib/agrivision
USER agrivision

# ── Environment defaults (override at runtime) ────────────────
# NEVER put real secrets here — pass via -e or docker-compose env_file
ENV AGRIVISION_DEMO=1 \
    AGRIVISION_RUNTIME_DIR=/var/lib/agrivision \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

EXPOSE 8000

# ── Health check ──────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/ready || exit 1

# ── Start the backend ─────────────────────────────────────────
CMD ["python", "-m", "uvicorn", "app:app", \
     "--app-dir", "backend", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
