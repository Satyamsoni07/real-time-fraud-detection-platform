# =========================================================
# BASE PYTHON IMAGE
# =========================================================

FROM python:3.12-slim


# =========================================================
# PYTHON SETTINGS
# =========================================================

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1


# =========================================================
# WORKING DIRECTORY INSIDE CONTAINER
# =========================================================

WORKDIR /app


# =========================================================
# SYSTEM DEPENDENCIES
# LightGBM requires OpenMP runtime
# =========================================================

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*


# =========================================================
# INSTALL PYTHON DEPENDENCIES
# =========================================================

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt


# =========================================================
# COPY APPLICATION FILES
# =========================================================

COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/


# =========================================================
# API PORT
# =========================================================

EXPOSE 8000


# =========================================================
# START FASTAPI
# =========================================================

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]