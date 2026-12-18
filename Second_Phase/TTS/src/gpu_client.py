import os
import json
import base64
import time
import logging

from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from urllib.request import Request, urlopen


logger = logging.getLogger("uvicorn.error")


class GPUClient:
    def __init__(self):
        self.url = os.environ["BAHR_GPU_URL"].rstrip("/")
        self.key = os.environ["BAHR_GPU_API_KEY"]

        self.hf_space = os.getenv("BAHR_HF_SPACE", "").strip()
        self.hf_token = os.getenv("BAHR_HF_TOKEN", "").strip()

        self._remote_client = None
        self._remote_lock = Lock()
        self._disabled_until = 0.0

    def request(self, endpoint, payload):
        req = Request(
            self.url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-API-Key": self.key
            },
            method="POST"
        )

        with urlopen(req, timeout=180) as response:
            return json.load(response)

    def scan_bayt(self, shatr_1, shatr_2, **kwargs):
        from bahr_pipeline import ScanResult

        result = self.request("/scan", {
            "shatr_1": shatr_1,
            "shatr_2": shatr_2,
            **kwargs
        })

        for name in ("word_bits_1", "word_bits_2"):
            result[name] = [
                tuple(x) for x in result[name]
            ]

        return ScanResult(**result)

    def predict(self, text):
        return SimpleNamespace(**self.request(
            "/predict", {"text": text}
        ))

    def _transcribe_on_gpu(self, audio_path):
        from gradio_client import Client, handle_file
        from bahr_pipeline import split_bayt_text

        if self._remote_client is None:
            self._remote_client = Client(
                self.hf_space,
                token=self.hf_token,
                verbose=False,
                analytics_enabled=False,
                max_workers=2,
                httpx_kwargs={"timeout": 20.0}
            )

        job = self._remote_client.submit(
            handle_file(str(audio_path)),
            api_name="/transcribe"
        )

        result = job.result(timeout=45)

        if isinstance(result, str):
            result = json.loads(result)

        if not isinstance(result, dict):
            raise RuntimeError("Invalid GPU response")

        if result.get("status") != "success":
            raise RuntimeError("Remote GPU inference failed")

        raw_shatrs = result.get("shatrs")

        if not isinstance(raw_shatrs, list):
            raise RuntimeError("Invalid ASR response")

        shatrs = [
            str(item.get("text", "")).strip()
            for item in raw_shatrs
        ]

        shatrs = [text for text in shatrs if text]

        logger.info("Remote GPU ASR: SUCCESS")

        if len(shatrs) >= 2:
            return shatrs[0], shatrs[1]

        if len(shatrs) == 1:
            return split_bayt_text(shatrs[0])

        return "", ""

    def _transcribe_on_cpu(self, audio_path):
        logger.info("CPU ASR: ACTIVE")

        audio = Path(audio_path).read_bytes()

        result = self.request("/transcribe", {
            "audio_base64": base64.b64encode(audio).decode("ascii")
        })

        return result["shatr_1"], result["shatr_2"]

    def transcribe_audio(self, audio_path):
        remote_available = (
            self.hf_space
            and self.hf_token
            and time.monotonic() >= self._disabled_until
        )

        if remote_available and self._remote_lock.acquire(
            blocking=False
        ):
            try:
                return self._transcribe_on_gpu(audio_path)

            except Exception as exc:
                logger.warning(
                    "GPU unavailable (%s); switching to CPU",
                    type(exc).__name__
                )

                self._disabled_until = time.monotonic() + 300
                self._remote_client = None

            finally:
                self._remote_lock.release()

        return self._transcribe_on_cpu(audio_path)