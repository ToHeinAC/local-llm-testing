from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str
    base_url: str
    model: str
    api_key: str = ""
    prompt: str = "Write a detailed short story about a lighthouse keeper."
    max_tokens: int = 100_000
    temperature: float = 0.7
    # OpenAI `reasoning_effort`, read by llama-server (passed to the chat
    # template) and Ollama (mapped to `think`). None leaves it unset.
    reasoning_effort: str | None = "low"
    warmup: bool = True
    unload_cmd: str = ""
