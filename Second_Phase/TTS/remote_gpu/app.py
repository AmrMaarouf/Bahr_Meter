import ctypes
import time

from pathlib import Path
from importlib.metadata import distribution

import gradio as gr
import spaces
import torch

from huggingface_hub import snapshot_download


# Configuration

MODEL_ID = "Systran/faster-whisper-large-v3"
PAUSE_SECONDS = 1.5
MAX_AUDIO_BYTES = 18_000_000


def load_cuda_libraries():
    libraries = [
        ("nvidia-cublas-cu12", "libcublasLt.so.12"),
        ("nvidia-cublas-cu12", "libcublas.so.12"),
        ("nvidia-cudnn-cu12", "libcudnn.so.9"),
    ]

    for package, filename in libraries:
        dist = distribution(package)

        for file in dist.files or []:
            if file.name == filename:
                ctypes.CDLL(
                    str(dist.locate_file(file)),
                    mode=ctypes.RTLD_GLOBAL
                )
                break
        else:
            raise RuntimeError(f"Missing {filename}")


# Download model before GPU execution

MODEL_PATH = snapshot_download(MODEL_ID)


# Original ASR pause-based segmentation logic

def split_into_shatrs(words, pause=PAUSE_SECONDS):
    groups, current = [], []

    for word in words:
        if current and word.start - current[-1].end >= pause:
            groups.append(current)
            current = []

        current.append(word)

    if current:
        groups.append(current)

    return [
        {
            "text": " ".join(
                "".join(w.word for w in group).split()
            ),
            "start": float(group[0].start),
            "end": float(group[-1].end)
        }
        for group in groups
    ]


# GPU inference endpoint

@spaces.GPU(duration=60)
def transcribe(audio):
    if not audio:
        return {
            "status": "failed",
            "error": "Audio file required"
        }

    if Path(audio).stat().st_size > MAX_AUDIO_BYTES:
        return {
            "status": "failed",
            "error": "Audio file too large"
        }

    try:
        load_cuda_libraries()

        from faster_whisper import WhisperModel

        start_time = time.perf_counter()

        model = WhisperModel(
            MODEL_PATH,
            device="cuda",
            compute_type="float16"
        )

        load_time = time.perf_counter() - start_time
        inference_start = time.perf_counter()

        segments, info = model.transcribe(
            audio,
            language="ar",
            beam_size=5,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False
        )

        words = [
            word
            for segment in segments
            for word in (segment.words or [])
        ]

        shatrs = split_into_shatrs(words)

        inference_time = (
            time.perf_counter() - inference_start
        )

        return {
            "status": "success",
            "device": "cuda",
            "gpu": torch.cuda.get_device_name(0),
            "model": "large-v3",
            "compute_type": "float16",
            "language": "ar",
            "audio_duration": round(info.duration, 2),
            "model_load_seconds": round(load_time, 2),
            "inference_seconds": round(inference_time, 2),
            "shatrs": shatrs
        }

    except Exception as e:
        return {
            "status": "failed",
            "error_type": type(e).__name__,
            "details": str(e)
        }


# Gradio interface and remote API

with gr.Blocks() as demo:
    gr.Markdown("# Bahr Meter — Remote GPU Worker")

    audio = gr.File(
        label="Upload Arabic Poetry Audio",
        type="filepath"
    )

    button = gr.Button("Transcribe on GPU")

    output = gr.JSON(label="ASR Result")

    button.click(
        fn=transcribe,
        inputs=audio,
        outputs=output,
        api_name="transcribe"
    )


demo.queue(default_concurrency_limit=1).launch()