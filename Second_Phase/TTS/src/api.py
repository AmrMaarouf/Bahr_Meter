
import os
import secrets
import base64
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from bahr_pipeline import BahrEngine, BahrSession
from gpu_client import GPUClient


# ==================== Configuration ====================

OUTPUT_DIR = Path(
    os.getenv("TTS_OUT_DIR", "tts_output")
).resolve()

API_KEY = os.getenv("BAHR_API_KEY")
GPU_URL = os.getenv("BAHR_GPU_URL", "").strip()

sessions = {}
lock = RLock()

security = APIKeyHeader(name="X-API-Key")


# ==================== Authentication ====================

def authenticate(key: str = Depends(security)):
    if not API_KEY or not secrets.compare_digest(key, API_KEY):
        raise HTTPException(401, "Invalid API key")


# ==================== Remote Model Adapter ====================

class RemoteLayla:
    def __init__(self, local_pipeline, gpu_client):
        self.local_pipeline = local_pipeline
        self.gpu_client = gpu_client

    def predict(self, text):
        return self.gpu_client.predict(text)

    def __getattr__(self, name):
        return getattr(self.local_pipeline, name)


# ==================== Application Lifecycle ====================

@asynccontextmanager
async def lifespan(app):

    if not API_KEY:
        raise RuntimeError("BAHR_API_KEY is required")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    app.state.engine = BahrEngine.from_local(
        device="cpu",
        with_asr=False,
    )

    app.state.worker_mode = "local"

    # Enable remote inference when configured.
    if GPU_URL:

        if not os.getenv("BAHR_GPU_API_KEY"):
            raise RuntimeError("BAHR_GPU_API_KEY is required")

        gpu = GPUClient()

        engine = app.state.engine

        engine.scan_bayt = gpu.scan_bayt
        engine.transcribe_audio = gpu.transcribe_audio

        engine.layla = RemoteLayla(
            engine.layla,
            gpu,
        )

        app.state.worker_mode = "remote"

        print("Remote worker integration enabled")

    else:
        print("Local CPU inference enabled")

    try:
        yield

    finally:
        sessions.clear()


app = FastAPI(
    title="Bahr Meter API",
    version="0.2.0",
    lifespan=lifespan,
)

protected = [Depends(authenticate)]


# ==================== Request Schemas ====================

class SessionRequest(BaseModel):
    generate_tts: bool = False
    use_llm: bool = True


class AnalyzeRequest(BaseModel):
    shatr_1: str
    shatr_2: str = ""
    generate_tts: bool = False


class ReplyRequest(BaseModel):
    user_input: str | tuple[str, str]
    generate_tts: bool = False


class AudioAnalyzeRequest(BaseModel):
    audio_base64: str = Field(
        min_length=1,
        max_length=24_000_000,
    )
    generate_tts: bool = False


# ==================== Helpers ====================

def get_session(sid):
    if sid not in sessions:
        raise HTTPException(404, "Session not found")

    return sessions[sid]


def audio_options(sid, enabled):
    return {
        "generate_tts": enabled,
        "tts_out_dir": OUTPUT_DIR / sid,
        "audio_filename": f"{uuid4().hex}.wav",
    }


def response(sid, result):

    audio = result.get("audio_path")

    return {
        "session_id": sid,
        "case": result.get("case"),
        "state": result.get("state"),
        "reply_ar": result.get("reply_ar"),
        "schema": result.get("schema"),
        "audio_url": (
            f"/audio/{sid}/{Path(audio).name}"
            if audio else None
        ),
    }


# ==================== Health Endpoint ====================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": "cpu",
        "worker_mode": app.state.worker_mode,
    }


# ==================== Session Endpoint ====================

@app.post("/session", dependencies=protected)
def create_session(req: SessionRequest):

    with lock:

        if len(sessions) >= 64:
            raise HTTPException(
                503,
                "Session capacity reached"
            )

        sid = uuid4().hex

        session = BahrSession(
            engine=app.state.engine,
            use_llm=req.use_llm,
        )

        result = session.greet(
            **audio_options(sid, req.generate_tts)
        )

        sessions[sid] = session

        return response(sid, result)


# ==================== Text Analysis ====================

@app.post("/analyze/{sid}", dependencies=protected)
def analyze(sid: str, req: AnalyzeRequest):

    with lock:

        result = get_session(sid).start(
            req.shatr_1,
            req.shatr_2,
            **audio_options(sid, req.generate_tts)
        )

        return response(sid, result)


# ==================== Audio Analysis ====================

@app.post("/analyze-audio/{sid}", dependencies=protected)
def analyze_audio(sid: str, req: AudioAnalyzeRequest):

    try:
        audio_bytes = base64.b64decode(
            req.audio_base64,
            validate=True,
        )

    except ValueError:
        raise HTTPException(400, "Invalid audio data")

    if not audio_bytes:
        raise HTTPException(400, "Empty audio")

    with tempfile.TemporaryDirectory() as folder:

        audio_path = Path(folder) / "recording"
        audio_path.write_bytes(audio_bytes)

        with lock:

            session = get_session(sid)

            shatr_1, shatr_2 = (
                app.state.engine.transcribe_audio(audio_path)
            )

            if not shatr_1 and not shatr_2:
                raise HTTPException(
                    422,
                    "No speech detected"
                )

            result = session.start(
                shatr_1,
                shatr_2,
                **audio_options(sid, req.generate_tts)
            )

            output = response(sid, result)

            output["transcription"] = {
                "shatr_1": shatr_1,
                "shatr_2": shatr_2,
            }

            return output


# ==================== Conversation Reply ====================

@app.post("/reply/{sid}", dependencies=protected)
def reply(sid: str, req: ReplyRequest):

    with lock:

        result = get_session(sid).reply(
            req.user_input,
            **audio_options(sid, req.generate_tts)
        )

        return response(sid, result)


# ==================== Audio Download ====================

@app.get("/audio/{sid}/{filename}", dependencies=protected)
def audio(sid: str, filename: str):

    with lock:
        get_session(sid)

    directory = (OUTPUT_DIR / sid).resolve()
    path = (directory / filename).resolve()

    if path.parent != directory or not path.is_file():
        raise HTTPException(404, "Audio not found")

    return FileResponse(
        path,
        media_type="audio/wav",
    )


# ==================== Close Session ====================

@app.delete("/session/{sid}", dependencies=protected)
def close(sid: str):

    with lock:
        get_session(sid)
        del sessions[sid]

    return {"status": "closed"}
