FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install OS deps needed by numpy/scipy/scikit-learn wheels are already
# manylinux, so we can stay slim. shap pulls in llvmlite which has wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install -r /app/api/requirements.txt

# Copy the application code and the trained artifacts.
COPY src/ /app/src/
COPY api/ /app/api/
COPY models/ /app/models/
COPY data/raw/heart.csv /app/data/raw/heart.csv

EXPOSE 8000

# 1 worker is fine: model is loaded into memory once per process and the
# app is CPU-bound on a tiny prediction. Scale horizontally if needed.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
