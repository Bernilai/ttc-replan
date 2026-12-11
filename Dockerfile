# Reproducible environment for ttc-replan (pytest / reproduce checklist).
FROM python:3.12-slim

WORKDIR /app

# System deps sometimes needed by matplotlib / scipy wheels on slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md LICENSE run_all.py ./
COPY code ./code

RUN python -m pip install --no-cache-dir -U pip \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir -e ".[dev]"

# Default: list reproduce blocks (fast); override with pytest or run_all.py
CMD ["python", "run_all.py", "--list"]
