FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Requires a reachable Ollama instance (OLLAMA_HOST env var) — not bundled in this image.
ENV OLLAMA_HOST=http://host.docker.internal:11434
CMD ["python", "query.py"]
