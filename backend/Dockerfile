# Container for env_service.py (the remote TradingEnv service).
FROM python:3.10-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-env-service.txt .
RUN pip install --no-cache-dir -r requirements-env-service.txt

COPY tradebot/ tradebot/
COPY env_service.py .

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn env_service:app --host 0.0.0.0 --port ${PORT}"]
