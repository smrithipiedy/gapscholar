FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 1000 scholar
COPY --chown=scholar backend/app/ backend/app/
COPY --from=ui /ui/dist/ frontend/dist/
RUN mkdir -p backend/data backend/logs && chown scholar backend/data backend/logs
USER scholar
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-7860}"]
