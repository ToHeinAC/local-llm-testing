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
    warmup: bool = True
    unload_cmd: str = ""
