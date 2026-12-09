FROM node:24-bookworm-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt ./
COPY backend/requirements-dashboard.txt backend/requirements-replay.txt backend/requirements-live.txt ./backend/
RUN python -m pip install --no-cache-dir -r backend/requirements-dashboard.txt
COPY backend/ ./backend/
COPY src/ ./src/
COPY --from=frontend /app/frontend/dist ./frontend/dist/
RUN mkdir -p /app/data/processed
USER 10001
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn backend.replay_api:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
