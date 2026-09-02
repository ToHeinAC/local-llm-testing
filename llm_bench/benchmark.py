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
    duration_s: float
    started_at: float
    gpu_samples: list[dict] = field(default_factory=list)
    token_events: list[dict] = field(default_factory=list)
    error: str | None = None
    served_model: str | None = None

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"{_safe_filename(self.model_name)}_{int(self.started_at)}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def _total_gpu_mem_used_gb() -> float:
    return sum(g["mem_used_gb"] for g in query_gpus() if g["mem_used_gb"] is not None)


def _wait_for_gpu_memory_baseline(baseline_gb: float, timeout_s: float = 30.0, margin_gb: float = 1.0) -> None:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if _total_gpu_mem_used_gb() <= baseline_gb + margin_gb:
            return
        time.sleep(1.0)


def run_benchmark(
    config: ModelConfig,
    duration_s: float = 30.0,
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
    try:
        def _on_token(event: dict) -> None:
            result.token_events.append(event)
            if on_token_update:
                on_token_update(result)

        stream_completion(config, duration_s=duration_s, on_token=_on_token)
    except Exception as exc:  # noqa: BLE001 - surfaced in result.error, not raised
        result.error = str(exc)
    finally:
        monitor.stop()

    return result


def run_managed_suite(
    specs: list,
    duration_s: float = 30.0,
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
    from .servers import managed_endpoint  # local import keeps servers optional

    results = []
    baseline_gb = _total_gpu_mem_used_gb()

    for spec in specs:
        result = BenchmarkResult(model_name=spec.name, duration_s=duration_s, started_at=time.time())
        try:
            if on_status:
                on_status(f"Starting {spec.name}...")
            with managed_endpoint(spec, llama_binary=llama_binary, log_dir=log_dir) as (base_url, model_id):
                config = ModelConfig(name=spec.name, base_url=base_url, model=model_id, prompt=prompt)
                if on_status:
                    on_status(f"Benchmarking {spec.name}...")

                def _forward(r: BenchmarkResult, name: str = spec.name) -> None:
                    if on_token_update:
                        on_token_update(name, r)

                result = run_benchmark(config, duration_s, poll_interval_s, _forward)
                if on_status:
                    on_status(f"Stopping {spec.name}...")
        except Exception as exc:  # noqa: BLE001 - reported per model, never aborts the suite
            result.error = str(exc)

        result.save()
        results.append(result)
        _wait_for_gpu_memory_baseline(baseline_gb, timeout_s=clear_timeout_s)

    return results


def run_benchmark_suite(
    configs: list[ModelConfig],
    duration_s: float = 30.0,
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
    baseline_gb = _total_gpu_mem_used_gb() if clear_gpu_between_runs else None

    for i, config in enumerate(configs):
        def _forward(result: BenchmarkResult, name: str = config.name) -> None:
            if on_token_update:
                on_token_update(name, result)

        result = run_benchmark(config, duration_s, poll_interval_s, _forward)
        result.save()
        results.append(result)

        if config.unload_cmd:
            try:
                subprocess.run(config.unload_cmd, shell=True, timeout=30, capture_output=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass

        is_last = i == len(configs) - 1
        if clear_gpu_between_runs and baseline_gb is not None and not is_last:
            _wait_for_gpu_memory_baseline(baseline_gb, timeout_s=clear_timeout_s)

    return results
