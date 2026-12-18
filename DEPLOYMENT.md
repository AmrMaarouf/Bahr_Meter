# Bahr Meter - Cloud Deployment

## Architecture

- AWS EC2: Ubuntu 24.04 LTS, m7i-flex.large
- Docker Engine and Docker Compose
- FastAPI backend with API key authentication
- Separate CPU inference worker
- Whisper ASR and BiLSTM prosody analysis
- Roaa dataset lookup
- Gemini LLM and Text-to-Speech
- Nginx reverse proxy with HTTPS
- Elastic IP and automatic TLS certificate renewal

## Configuration

Create a local `.env` file with:

```env
BAHR_API_KEY=<secure-random-key>
BAHR_GPU_API_KEY=<secure-random-worker-key>
BAHR_GPU_URL=http://worker:8001
GEMINI_API_KEY=<your-gemini-key>
HF_TOKEN=<optional-huggingface-token>
TTS_VOICE=Charon
```

Never commit API keys or private credentials.

The required parquet datasets must be available in `Final_Data/`.

## Running the Application

```bash
docker compose build api
docker compose up -d api worker
docker compose ps
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /session | Create conversation session |
| POST | /analyze/{sid} | Analyze Arabic poetry |
| POST | /analyze-audio/{sid} | Analyze recorded speech |
| POST | /reply/{sid} | Continue conversation |
| GET | /audio/{sid}/{filename} | Download generated WAV |
| DELETE | /session/{sid} | Close conversation |

Protected endpoints require the `X-API-Key` header.

## Deployment Validation

- Text analysis: passed on AWS
- Whisper audio analysis: passed on AWS
- Gemini LLM connectivity: passed
- Text-to-speech generation and download: passed
- External HTTPS API integration: passed
- TLS simulated renewal: passed

## Current Limitations

- The deployed inference worker runs on CPU.
- GPU inference was tested separately on Kaggle.
- Remote GPU hosting and hardware integration remain pending.
- ASR repetition cleanup is temporarily bypassed.
- Sessions are stored in memory and reset on API restart.
