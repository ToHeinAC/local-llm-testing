"""Which GPU(s) a llama.cpp model should live on.

Default policy: keep a model on **one** GPU whenever it fits. Splitting layers
across cards does not make single-stream decoding faster — the GPUs run
sequentially, each idling while the other works, and every token pays a
cross-device hop. A split buys capacity, not speed, so it is worth taking only
when one card cannot hold the model.
"""
from __future__ import annotations

import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3

# llama.cpp's KV cache defaults to f16.
KV_BYTES_PER_ELEM = 2
# Compute buffers, the graph, and allocator slack — measured at ~0.6 GiB for
# both models on this box; rounded up because under-estimating means an OOM.
COMPUTE_OVERHEAD_GIB = 1.0
# Used only when the GGUF can't be parsed: assume the KV cache is a third of
# the weights rather than pretending it is free.
UNKNOWN_KV_FRACTION = 0.33

PLACEMENT_MODES = ("auto", "single", "split")

_DEVICE_RE = re.compile(
    r"^\s*(?P<name>\w+\d+):\s*(?P<desc>.*?)\s*\((?P<total>\d+)\s*MiB,\s*(?P<free>\d+)\s*MiB free\)\s*$"
)


@dataclass(frozen=True)
class LlamaDevice:
    name: str           # the token llama.cpp's --device expects, e.g. "Vulkan1"
    description: str
    total_gib: float
    free_gib: float


@dataclass(frozen=True)
class Placement:
    devices: list[str] | None   # None = let llama.cpp use every device it finds
    reason: str

    @property
    def is_pinned(self) -> bool:
        return bool(self.devices)


# --------------------------------------------------------------------------
# device discovery


def parse_device_list(output: str) -> list[LlamaDevice]:
    devices = []
    for line in output.splitlines():
        match = _DEVICE_RE.match(line)
        if match:
            devices.append(
                LlamaDevice(
                    name=match["name"],
                    description=match["desc"],
                    total_gib=int(match["total"]) / 1024,
                    free_gib=int(match["free"]) / 1024,
                )
            )
    return devices


def nvidia_devices() -> list[LlamaDevice]:
    """GPUs named by the index `CUDA_VISIBLE_DEVICES` uses.

    Only valid together with `CUDA_DEVICE_ORDER=PCI_BUS_ID`: CUDA's default
    ordering is fastest-first, which need not match nvidia-smi's PCI order, so
    without it index N here can select a different card there."""
    from .gpu_monitor import query_gpus  # local: nvidia-smi is optional for placement

    try:
        gpus = query_gpus()
    except Exception:  # noqa: BLE001 - placement degrades, it never fails a run
        return []
    devices = []
    for gpu in gpus:
        total, used = gpu.get("mem_total_gb"), gpu.get("mem_used_gb")
        if total is None or used is None:
            continue
        devices.append(
            LlamaDevice(
                name=str(gpu["gpu_index"]),
                description="nvidia-smi",
                total_gib=total,
                free_gib=total - used,
            )
        )
    return devices


def estimate_ollama_vram_gib(blob_gib: float) -> float:
    """Ollama reports a model's on-disk blob size. Residency is usually lower —
    a multimodal bundle's vision/audio towers need not load for a text request —
    so blob + compute overhead is a deliberately conservative bound."""
    return blob_gib + COMPUTE_OVERHEAD_GIB


def list_llama_devices(binary: Path, timeout_s: float = 30.0) -> list[LlamaDevice]:
    """Devices llama.cpp itself can see, with their *current* free memory.

    Asks the binary rather than nvidia-smi so the names and ordering match what
    `--device` expects, and so it works whichever backend the build uses.
    Returns [] on any failure — placement is an optimisation, never a reason to
    fail a run."""
    binary = Path(binary)
    try:
        proc = subprocess.run(
            [str(binary.resolve()), "--list-devices"],
            capture_output=True, text=True, timeout=timeout_s,
            env={**os.environ, "LD_LIBRARY_PATH": str(binary.resolve().parent)},
            cwd=str(binary.resolve().parent),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_device_list(proc.stdout + proc.stderr)


# --------------------------------------------------------------------------
# placement policy


def plan_placement(
    required_gib: float,
    devices: list[LlamaDevice],
    headroom_gib: float = 1.0,
    mode: str = "auto",
) -> Placement:
    """Picks the device(s) for a model needing `required_gib`.

    "auto" pins to the emptiest single device that fits with `headroom_gib` to
    spare, and splits only when none does. "single" and "split" are operator
    overrides that skip the estimate entirely."""
    if mode not in PLACEMENT_MODES:
        raise ValueError(f"unknown placement mode: {mode!r} (expected one of {PLACEMENT_MODES})")

    if mode == "split":
        return Placement(None, "split across all GPUs (requested)")
    if not devices:
        return Placement(None, "could not read the device list — letting llama.cpp choose")
    if len(devices) < 2 and mode != "single":
        return Placement(None, f"only one device ({devices[0].name}); nothing to split across")

    best = max(devices, key=lambda d: d.free_gib)
    if mode == "single":
        return Placement([best.name], f"pinned to {best.name} (requested)")

    if best.free_gib >= required_gib + headroom_gib:
        return Placement(
            [best.name],
            f"fits on {best.name} alone (needs ~{required_gib:.1f} GiB, "
            f"{best.free_gib:.1f} GiB free) — no cross-GPU hop per token",
        )
    return Placement(
        None,
        f"needs ~{required_gib:.1f} GiB but the emptiest card ({best.name}) has only "
        f"{best.free_gib:.1f} GiB free — split across all GPUs",
    )


# --------------------------------------------------------------------------
# GGUF metadata + VRAM estimate

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", "replace")


def _read_value(f):
    (value_type,) = struct.unpack("<I", f.read(4))
    if value_type == _STRING:
        return _read_string(f)
    if value_type == _ARRAY:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if elem_type == _STRING:
            return [_read_string(f) for _ in range(count)]
        if elem_type == _ARRAY:
            return [_read_value(f) for _ in range(count)]
        return list(struct.unpack(f"<{_SCALARS[elem_type] * count}", f.read(_SCALAR_SIZES[elem_type] * count)))
    return struct.unpack(f"<{_SCALARS[value_type]}", f.read(_SCALAR_SIZES[value_type]))[0]


def read_gguf_metadata(path: Path) -> dict | None:
    """The GGUF key/value header only — tensor data is never touched, so this
    is cheap even for a 40 GB file. None if the file isn't readable GGUF."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            return {_read_string(f): _read_value(f) for _ in range(n_kv)}
    except (OSError, struct.error, KeyError, UnicodeDecodeError, MemoryError):
        return None


def _kv_cache_gib(meta: dict, ctx: int) -> float | None:
    """f16 KV cache for `ctx` tokens, or None if the shape can't be derived.

    Deliberately assumes every layer caches the full context: models with
    sliding-window or shared-KV layers use less, and over-estimating only costs
    an unnecessary split, whereas under-estimating costs a failed load."""
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        return None

    def _int(key):
        value = meta.get(f"{arch}.{key}")
        return value if isinstance(value, int) else None

    layers, kv_heads = _int("block_count"), _int("attention.head_count_kv")
    if not layers or not kv_heads:
        return None

    key_len, value_len = _int("attention.key_length"), _int("attention.value_length")
    if not key_len or not value_len:
        embedding, heads = _int("embedding_length"), _int("attention.head_count")
        if not embedding or not heads:
            return None
        key_len = value_len = embedding // heads

    return layers * kv_heads * (key_len + value_len) * ctx * KV_BYTES_PER_ELEM / GIB


def estimate_vram_gib(model_path: Path, ctx: int) -> float:
    """VRAM a fully offloaded llama.cpp model needs: weights + KV cache +
    compute buffers. A heuristic, so callers must tolerate being wrong — but
    biased to over-estimate, which fails safe into a split.

    An unreadable file yields inf, so placement never pins it and the real
    error surfaces from llama-server instead of from this estimate."""
    try:
        weights_gib = Path(model_path).stat().st_size / GIB
    except OSError:
        return float("inf")
    meta = read_gguf_metadata(model_path)
    kv_gib = _kv_cache_gib(meta, ctx) if meta else None
    if kv_gib is None:
        kv_gib = weights_gib * UNKNOWN_KV_FRACTION
    return weights_gib + kv_gib + COMPUTE_OVERHEAD_GIB
