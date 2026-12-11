from __future__ import annotations

import json
import time
from typing import Callable

import requests

from .models import ModelConfig


def _extract_error(response: requests.Response) -> str:
    body = response.text
    response.close()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body[:500]
    error = payload.get("error")
    if isinstance(error, dict):
        return error.get("message", body[:500])
    return body[:500]


def probe_served_model(config: ModelConfig, timeout: float = 10.0) -> str | None:
    """Returns what a single-model endpoint will actually serve, regardless
    of the requested model id — llama.cpp's llama-server ignores the `model`
    field, so two configs pointed at one llama-server silently benchmark the
    same model twice. Returns None for multi-model endpoints (Ollama, vLLM),
    which do route by model id, and None if the probe fails."""
    url = config.base_url.rstrip("/") + "/models"
    headers = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        if not response.ok:
            return None
        data = response.json().get("data", [])
    except (requests.RequestException, ValueError):
        return None
    if len(data) == 1:
        return data[0].get("id")
    return None


def warmup_request(config: ModelConfig, timeout: float = 120.0) -> None:
    """Blocking, non-streamed request to force the server to load the model
    into memory before a timed benchmark starts (so cold-load time doesn't
    eat into the measured window)."""
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    payload = {
        "model": config.model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "stream": False,
        "max_tokens": 8,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()


def _rejects_reasoning(response: requests.Response) -> bool:
    """Ollama answers 400 '"gemma3:4b" does not support thinking' when a
    non-thinking model is sent reasoning_effort."""
    return response.status_code == 400 and any(
        word in response.text.lower() for word in ("thinking", "reasoning")
    )


def _open_stream(url: str, headers: dict, payload: dict, read_timeout: float) -> requests.Response:
    """POSTs the streamed request; retries once without reasoning_effort if
    the model can't think, so non-reasoning models still run."""
    response = requests.post(url, headers=headers, json=payload, stream=True, timeout=(5, read_timeout))
    if not response.ok and "reasoning_effort" in payload and _rejects_reasoning(response):
        response.close()
        payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
        response = requests.post(url, headers=headers, json=payload, stream=True, timeout=(5, read_timeout))
    return response


def stream_completion(
    config: ModelConfig,
    duration_s: float | None,
    on_token: Callable[[dict], None] | None = None,
    on_usage: Callable[[dict], None] | None = None,
    on_finish: Callable[[str], None] | None = None,
) -> list[dict]:
    """Streams a chat completion from an OpenAI-compatible endpoint.

    Each streamed SSE chunk is counted as one token-event (holds for
    llama.cpp server, vLLM and Ollama's OpenAI-compatible endpoint, which
    stream token-by-token). Stops after duration_s even if the model is
    still generating; duration_s=None runs until the model finishes.
    on_usage receives the server's exact token usage, sent only at the end;
    on_finish the finish_reason ("length" = cut off by the context window).
    """
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    payload = {
        "model": config.model,
        "messages": [{"role": "user", "content": config.prompt}],
        "stream": True,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "stream_options": {"include_usage": True},
    }
    if config.reasoning_effort:
        payload["reasoning_effort"] = config.reasoning_effort

    events: list[dict] = []
    start = time.monotonic()
    # Read timeout is the max gap between streamed bytes, not total time.
    read_timeout = duration_s + 15 if duration_s is not None else 600
    response = _open_stream(url, headers, payload, read_timeout)
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {_extract_error(response)}")
    if "event-stream" not in response.headers.get("content-type", ""):
        raise RuntimeError(f"Server did not stream a response: {_extract_error(response)}")
    # SSE is UTF-8 by spec, but servers (Ollama) omit the charset and requests
    # then assumes ISO-8859-1 for text/*, garbling every non-ASCII character.
    response.encoding = "utf-8"
    try:
        for line in response.iter_lines(decode_unicode=True):
            elapsed = time.monotonic() - start
            if duration_s is not None and elapsed >= duration_s:
                break
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage") and on_usage:
                on_usage(chunk["usage"])
            # The final usage chunk carries an empty choices list.
            choice = (chunk.get("choices") or [{}])[0]
            if choice.get("finish_reason") and on_finish:
                on_finish(choice["finish_reason"])
            delta = choice.get("delta") or {}
            # Reasoning models stream thinking tokens under reasoning_content;
            # they cost the same GPU time, so they count toward throughput.
            content = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            text = content or reasoning
            if not text:
                continue
            kind = "content" if content else "reasoning"
            event = {"t": elapsed, "chars": len(text), "kind": kind, "text": text}
            events.append(event)
            if on_token:
                on_token(event)
    finally:
        response.close()
    return events
