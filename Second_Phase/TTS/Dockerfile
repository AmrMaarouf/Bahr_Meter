FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

ENV PYTHONUNBUFFERED=1
ENV TTS_OUT_DIR=/app/tts_out
RUN mkdir -p /app/tts_out

CMD ["python", "src/tts_engine.py", "--demo"]
