import os
import secrets
import base64
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager
from threading import RLock

import torch
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import APIKeyHeader
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from bahr_pipeline import BahrEngine, ProsodyPipeline

DEVICE = os.getenv("BAHR_WORKER_DEVICE", "cuda")
KEY = os.getenv("BAHR_GPU_API_KEY")
security = APIKeyHeader(name="X-API-Key")
lock = RLock()

def auth(key: str = Depends(security)):
    if not KEY or not secrets.compare_digest(key, KEY):
        raise HTTPException(401, "Unauthorized")

@asynccontextmanager
async def lifespan(app):
    if not KEY:
        raise RuntimeError("Missing worker API key")

    app.state.engine = BahrEngine(
        roaa_pipe=None,
        layla_pipe=ProsodyPipeline.from_pretrained(device=DEVICE)
    )
    yield

app = FastAPI(title="Bahr GPU Worker", lifespan=lifespan)

class ScanRequest(BaseModel):
    shatr_1: str
    shatr_2: str = ""
    use_salah: bool = True
    preserve_input_diacritics: bool = False

class PredictRequest(BaseModel):
    text: str

class AudioRequest(BaseModel):
    audio_base64: str

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available()
    }

@app.post("/scan", dependencies=[Depends(auth)])
def scan(req: ScanRequest):
    with lock:
        return jsonable_encoder(
            app.state.engine.scan_bayt(**req.model_dump())
        )

@app.post("/predict", dependencies=[Depends(auth)])
def predict(req: PredictRequest):
    with lock:
        res = app.state.engine.layla.predict(req.text)

    return {
        "diacritized": res.diacritized,
        "arudi": res.arudi,
        "sequence": res.sequence,
        "word_bits": res.word_bits or []
    }

@app.post("/transcribe", dependencies=[Depends(auth)])
def transcribe(req: AudioRequest):
    if len(req.audio_base64) > 24_000_000:
        raise HTTPException(413, "Audio too large")

    try:
        audio = base64.b64decode(req.audio_base64, validate=True)
    except ValueError:
        raise HTTPException(400, "Invalid audio")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "audio"
        path.write_bytes(audio)

        with lock:
            engine = app.state.engine

            if engine.asr_model is None:
                import ASR
                from faster_whisper import WhisperModel

                engine.asr_model = WhisperModel(
                    ASR.MODEL_SIZE,
                    device=DEVICE,
                    compute_type="float16" if DEVICE == "cuda" else "int8"
                )

            s1, s2 = engine.transcribe_audio(path)

    return {"shatr_1": s1, "shatr_2": s2}
