FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1
ENV HF_HOME=/app/hf_cache
RUN mkdir -p /app/hf_cache /app/data

CMD ["python", "src/pipeline.py", "--demo"]
