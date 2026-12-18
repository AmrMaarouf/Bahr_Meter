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
BAHR_HF_SPACE=janamahmoudelh/bahr-meter-gpu
BAHR_HF_TOKEN=<your-private-space-read-token>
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

- Prosody analysis runs on CPU. ASR prefers the remote GPU and falls back to the CPU worker.
- Whisper large-v3 GPU inference is deployed on Hugging Face ZeroGPU.
- ESP32 hardware integration remains pending.
- ASR repetition cleanup is temporarily bypassed.
- Sessions are stored in memory and reset on API restart.


## Remote GPU Integration

- Host: Hugging Face Private ZeroGPU Space.
- Device: NVIDIA RTX PRO 6000 Blackwell, 48 GB GPU allocation.
- ASR model: Whisper large-v3.
- Inference precision: FP16.
- Runtime: Faster Whisper with CTranslate2.
- Remote worker source: Second_Phase/TTS/remote_gpu/.
- Authentication: Fine-grained Hugging Face read token.

### Routing and Fault Tolerance

AWS sends audio transcription requests to the authenticated
Hugging Face GPU worker when available.

If GPU inference fails or times out, the application automatically
uses the existing Docker CPU worker.

A five-minute cooldown avoids repeated requests to an unavailable
GPU service.

Prosody analysis, dataset lookup, session management, and API
orchestration remain on AWS.

### Validation

- CUDA computation: passed.
- Whisper large-v3 GPU transcription: passed.
- Authenticated AWS-to-GPU connectivity: passed.
- Public HTTPS end-to-end GPU ASR request: passed.
- CPU fallback under a simulated GPU failure: passed.

### Limitations

- ZeroGPU is shared infrastructure with limited daily GPU quota.
- Queue time and cold starts may affect response latency.
- Audio is sent to the private Hugging Face Space for GPU processing.
- The GPU integration accelerates ASR, not the complete prosody pipeline.
- Physical ESP32 integration remains pending.
- ASR repeat cleanup remains temporarily bypassed.
