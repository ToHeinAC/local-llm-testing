from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .gpu_monitor import GPUMonitor, query_gpus
from .llm_runner import probe_served_model, stream_completion, warmup_request
from .models import ModelConfig

RESULTS_DIR = Path("llm_bench_results")


def _safe_filename(model_name: str) -> str:
    """Ollama tags can be namespaced ("LiquidAI/lfm2.5-1.2b-instruct:latest"),
    which would otherwise write into a subdirectory that doesn't exist."""
    return model_name.replace("/", "_").replace("\\", "_").strip(". ") or "model"


@dataclass
class BenchmarkResult:
    model_name: str
    duration_s: float | None          # None = ran until the model finished
    started_at: float
    gpu_samples: list[dict] = field(default_factory=list)
    token_events: list[dict] = field(default_factory=list)
    error: str | None = None
    served_model: str | None = None
    gpu_cleanup_warning: str | None = None
    gpu_placement: str | None = None   # which GPU(s) llama.cpp actually used
    elapsed_s: float | None = None     # wall time of the timed request
    usage: dict | None = None          # server's exact token usage, if it sent one
    finish_reason: str | None = None   # "stop" = done, "length" = context window full
    metadata: dict | None = None       # date, machine, CPU, GPU(s), memory, backend versions

    @property
    def run_to_completion(self) -> bool:
        return self.duration_s is None

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        if self.metadata is None:
            from .hardware import run_metadata
            self.metadata = run_metadata()
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"{_safe_filename(self.model_name)}_{int(self.started_at)}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def _gpu_mem_used_gb() -> dict[int, float]:
    """Memory in use per GPU. Empty when nvidia-smi can't be read, so callers
    treat GPU memory as unknowable rather than as zero."""
    try:
        gpus = query_gpus()
    except Exception:  # noqa: BLE001 - a transient nvidia-smi failure must not abort a suite
        return {}
    return {g["gpu_index"]: g["mem_used_gb"] for g in gpus if g["mem_used_gb"] is not None}


def _wait_for_gpu_memory_baseline(
    baseline: dict[int, float],
    timeout_s: float = 30.0,
    margin_gb: float = 0.5,
) -> tuple[bool, dict[int, float]]:
    """Waits until *every* GPU is back within margin_gb of its pre-run memory
    use — checking per GPU, since one card freeing more than another still
    holds hides a small model that never unloaded.

    Returns (cleared, last reading) so the caller can report a GPU that never
    freed instead of silently benchmarking the next model on top of it."""
    start = time.monotonic()
    while True:
        used = _gpu_mem_used_gb()
        if not used or all(used.get(i, base) <= base + margin_gb for i, base in baseline.items()):
            return True, used
        if time.monotonic() - start >= timeout_s:
            return False, used
        time.sleep(1.0)


def _cleanup_warning(used: dict[int, float], baseline: dict[int, float], timeout_s: float) -> str:
    held = sum(used.values()) - sum(baseline.values())
    return (
        f"GPU still holding {held:.1f} GB above baseline after {timeout_s:.0f}s — "
        f"the next model shares memory with it"
    )


def run_benchmark(
    config: ModelConfig,
    duration_s: float | None = 30.0,
    poll_interval_s: float = 1.0,
    on_token_update: Callable[[BenchmarkResult], None] | None = None,
) -> BenchmarkResult:
    if config.warmup:
        try:
            warmup_request(config)
        except Exception:  # noqa: BLE001 - real failures resurface in the timed run below
            pass

    result = BenchmarkResult(model_name=config.name, duration_s=duration_s, started_at=time.time())
    result.served_model = probe_served_model(config)

    monitor = GPUMonitor(poll_interval_s=poll_interval_s, on_sample=result.gpu_samples.append)
    monitor.start()
    request_start = time.monotonic()
    try:
        def _on_token(event: dict) -> None:
            result.token_events.append(event)
            if on_token_update:
                on_token_update(result)

        def _on_usage(usage: dict) -> None:
            result.usage = usage

        def _on_finish(reason: str) -> None:
            result.finish_reason = reason

        stream_completion(
            config, duration_s=duration_s, on_token=_on_token, on_usage=_on_usage, on_finish=_on_finish
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in result.error, not raised
        result.error = str(exc)
    finally:
        result.elapsed_s = time.monotonic() - request_start
        monitor.stop()

    return result


def run_managed_suite(
    specs: list,
    duration_s: float | None = 30.0,
    poll_interval_s: float = 1.0,
    clear_timeout_s: float = 60.0,
    llama_binary: Path | None = None,
    log_dir: Path | None = None,
    prompt: str = ModelConfig.prompt,
    on_token_update: Callable[[str, BenchmarkResult], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[BenchmarkResult]:
    """Starts each model's server, benchmarks it alone, then shuts it down
    before the next one — so no model ever shares the GPU with another and
    throughput/memory figures are comparable."""
    from .servers import managed_endpoint, ollama_unload_all  # local import keeps servers optional

    results = []
    # A model left resident by an earlier run (Ollama keeps one loaded for
    # minutes) would inflate the baseline and make every later wait a no-op.
    if any(getattr(spec, "kind", None) == "ollama" for spec in specs):
        ollama_unload_all()
    baseline = _gpu_mem_used_gb()

    for i, spec in enumerate(specs):
        result = BenchmarkResult(model_name=spec.name, duration_s=duration_s, started_at=time.time())
        try:
            if on_status:
                on_status(f"Starting {spec.name}...")
            placement: list[str] = []
            with managed_endpoint(
                spec, llama_binary=llama_binary, log_dir=log_dir, on_status=on_status,
                on_placement=lambda p: placement.append(p.reason),
            ) as (base_url, model_id):
                config = ModelConfig(name=spec.name, base_url=base_url, model=model_id, prompt=prompt)
                if on_status:
                    on_status(f"Benchmarking {spec.name}...")

                def _forward(r: BenchmarkResult, name: str = spec.name) -> None:
                    if on_token_update:
                        on_token_update(name, r)

                result = run_benchmark(config, duration_s, poll_interval_s, _forward)
                result.gpu_placement = placement[0] if placement else None
                if on_status:
                    on_status(f"Stopping {spec.name}...")
        except Exception as exc:  # noqa: BLE001 - reported per model, never aborts the suite
            result.error = str(exc)

        if i < len(specs) - 1:  # nothing follows the last model, so nothing to wait for
            if on_status:
                on_status(f"Waiting for GPU memory to clear after {spec.name}...")
            cleared, used = _wait_for_gpu_memory_baseline(baseline, timeout_s=clear_timeout_s)
            if not cleared:
                result.gpu_cleanup_warning = _cleanup_warning(used, baseline, clear_timeout_s)
                if on_status:
                    on_status(f"{spec.name}: {result.gpu_cleanup_warning}")
            # Ratchet the baseline down: whatever the GPUs actually settle at
            # is a truer floor than the reading taken before the suite began.
            baseline = {g: min(b, used.get(g, b)) for g, b in baseline.items()}

        from .hardware import run_metadata
        result.metadata = run_metadata(llama_binary)
        result.save()
        results.append(result)

    return results


def run_benchmark_suite(
    configs: list[ModelConfig],
    duration_s: float | None = 30.0,
    poll_interval_s: float = 1.0,
    clear_gpu_between_runs: bool = True,
    clear_timeout_s: float = 30.0,
    on_token_update: Callable[[str, BenchmarkResult], None] | None = None,
) -> list[BenchmarkResult]:
    """Runs each model's benchmark sequentially so GPU load isn't shared
    across concurrent runs. Between models, runs each config's unload_cmd
    (if set, e.g. `ollama stop <model>`) and waits for GPU memory to drop
    back near its pre-suite baseline, so a still-loaded previous model
    doesn't contaminate the next model's memory reading."""
    results = []
    baseline = _gpu_mem_used_gb() if clear_gpu_between_runs else None

    for i, config in enumerate(configs):
        def _forward(result: BenchmarkResult, name: str = config.name) -> None:
            if on_token_update:
                on_token_update(name, result)

        result = run_benchmark(config, duration_s, poll_interval_s, _forward)
        results.append(result)

        if config.unload_cmd:
            try:
                subprocess.run(config.unload_cmd, shell=True, timeout=30, capture_output=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

        is_last = i == len(configs) - 1
        if clear_gpu_between_runs and baseline is not None and not is_last:
            cleared, used = _wait_for_gpu_memory_baseline(baseline, timeout_s=clear_timeout_s)
            if not cleared:
                result.gpu_cleanup_warning = _cleanup_warning(used, baseline, clear_timeout_s)
            baseline = {g: min(b, used.get(g, b)) for g, b in baseline.items()}

        result.save()

    return results
