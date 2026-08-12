"""Thin OpenRouter client helpers. OpenRouter is OpenAI-compatible, so the model
string in config is itself a hotswap: any provider/model id works unchanged."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

from openai import OpenAI

from .config import openrouter_api_key

BASE_URL = "https://openrouter.ai/api/v1"


def client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key=openrouter_api_key())


def complete(model: str, messages: list[dict], retries: int = 3, **kwargs):
    """chat.completions.create with a guard OpenRouter requires: transient
    provider errors come back as a 200 whose `choices` is None (the error
    rides in the body), which the SDK does not raise on. Retry with backoff;
    raise something actionable instead of a NoneType subscript."""
    last_err = None
    for attempt in range(retries):
        resp = client().chat.completions.create(model=model, messages=messages, **kwargs)
        if resp.choices:
            return resp
        last_err = getattr(resp, "error", None) or "empty choices in response"
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Model call to {model} failed after {retries} attempts: {last_err}")


def chat(model: str, messages: list[dict], temperature: float = 0.0, max_tokens: int = 4096) -> str:
    resp = complete(model, messages, temperature=temperature, max_tokens=max_tokens)
    return resp.choices[0].message.content or ""


def video_part(path: Path) -> dict:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}}


def image_part(path: Path) -> dict:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def extract_json(text: str):
    """Parse a JSON object/array from an LLM reply that may wrap it in prose or fences."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise ValueError(f"No JSON found in model reply: {text[:200]}")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text[start:])
    return obj
