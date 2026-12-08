"""Step 1: audio -> text with OpenAI's hosted transcription API (no local Whisper on a 1 GB container).

Note: the audio is sent to OpenAI before PII redaction can run, so the UI says so next to the recorder.
"""
import os

import requests

from ..config import TRANSCRIBE_MODEL

URL = "https://api.openai.com/v1/audio/transcriptions"


def available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def transcribe(audio: bytes, filename: str = "audio.wav", mime: str = "audio/wav") -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set; voice input is disabled.")
    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}"},
        files={"file": (filename, audio, mime)},
        data={"model": TRANSCRIBE_MODEL, "response_format": "json",
              "prompt": "A patient describing their symptoms to a nurse."},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance over words / reference length."""
    r, h = reference.lower().split(), hypothesis.lower().split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)
