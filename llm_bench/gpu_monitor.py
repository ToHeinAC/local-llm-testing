from __future__ import annotations

import subprocess
import threading
import time
from typing import Callable

GPU_QUERY_FIELDS = [
    "index",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "fan.speed",
    "power.draw",
    "temperature.gpu",
]


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def parse_nvidia_smi_csv(output: str) -> list[dict]:
    samples = []
    for line in output.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        values = dict(zip(GPU_QUERY_FIELDS, parts))
        mem_used = _to_float(values["memory.used"])
        mem_total = _to_float(values["memory.total"])
        samples.append(
            {
                "gpu_index": int(values["index"]),
                "util_pct": _to_float(values["utilization.gpu"]),
                "mem_used_gb": mem_used / 1024 if mem_used is not None else None,
                "mem_total_gb": mem_total / 1024 if mem_total is not None else None,
                "fan_pct": _to_float(values["fan.speed"]),
                "power_w": _to_float(values["power.draw"]),
                "temp_c": _to_float(values["temperature.gpu"]),
            }
        )
    return samples


def query_gpus() -> list[dict]:
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(GPU_QUERY_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout
    return parse_nvidia_smi_csv(out)


class GPUMonitor:
    """Polls nvidia-smi on a background thread until stopped."""

    def __init__(self, poll_interval_s: float = 1.0, on_sample: Callable[[dict], None] | None = None):
        self.poll_interval_s = poll_interval_s
        self.on_sample = on_sample
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time: float | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._start_time = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            t = time.monotonic() - self._start_time
            try:
                for gpu in query_gpus():
                    gpu["t"] = t
                    if self.on_sample:
                        self.on_sample(gpu)
            except (subprocess.SubprocessError, OSError):
                pass
            self._stop_event.wait(self.poll_interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
