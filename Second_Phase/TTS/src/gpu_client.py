import os
import json
import base64

from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen


class GPUClient:
    def __init__(self):
        self.url = os.environ["BAHR_GPU_URL"].rstrip("/")
        self.key = os.environ["BAHR_GPU_API_KEY"]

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
            result[name] = [tuple(x) for x in result[name]]

        return ScanResult(**result)

    def predict(self, text):
        return SimpleNamespace(**self.request(
            "/predict", {"text": text}
        ))

    def transcribe_audio(self, audio_path):
        audio = Path(audio_path).read_bytes()

        result = self.request("/transcribe", {
            "audio_base64": base64.b64encode(audio).decode("ascii")
        })

        return result["shatr_1"], result["shatr_2"]
