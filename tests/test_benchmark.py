import contextlib
import json

import pytest

from llm_bench import benchmark as bench
from llm_bench.benchmark import BenchmarkResult, _wait_for_gpu_memory_baseline, run_managed_suite
from llm_bench.servers import ManagedModelSpec


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)


def _readings(monkeypatch, *snapshots):
    """Feeds the wait loop one per-GPU reading per poll, repeating the last."""
    seq = list(snapshots)
    monkeypatch.setattr(bench, "_gpu_mem_used_gb", lambda: seq.pop(0) if len(seq) > 1 else seq[0])


def test_save_flattens_namespaced_model_names(tmp_path):
    r = BenchmarkResult(model_name="LiquidAI/lfm2.5-1.2b-instruct:latest", duration_s=30, started_at=1788346630)
    path = r.save(tmp_path)

    assert path.parent == tmp_path                       # no accidental subdirectory
    assert "/" not in path.name
    assert json.loads(path.read_text())["model_name"] == "LiquidAI/lfm2.5-1.2b-instruct:latest"


def test_save_keeps_plain_names_unchanged(tmp_path):
    r = BenchmarkResult(model_name="gemma3:4b", duration_s=30, started_at=1788345941)
    assert r.save(tmp_path).name == "gemma3:4b_1788345941.json"


def test_save_creates_missing_results_dir(tmp_path):
    r = BenchmarkResult(model_name="A", duration_s=30, started_at=0)
    assert r.save(tmp_path / "nested" / "results").exists()


# --------------------------------------------------------------------------
# waiting for the GPU to clear between models


def test_wait_returns_once_memory_drops_back(monkeypatch):
    _readings(monkeypatch, {0: 9.0, 1: 1.0}, {0: 5.0, 1: 1.0}, {0: 1.1, 1: 1.0})
    cleared, used = _wait_for_gpu_memory_baseline({0: 1.0, 1: 1.0}, timeout_s=60)
    assert cleared and used == {0: 1.1, 1: 1.0}


def test_wait_reports_failure_instead_of_waiting_forever(monkeypatch):
    _readings(monkeypatch, {0: 9.0, 1: 1.0})
    cleared, used = _wait_for_gpu_memory_baseline({0: 1.0, 1: 1.0}, timeout_s=0)
    assert not cleared, "a GPU that never frees must be reported, not ignored"
    assert used == {0: 9.0, 1: 1.0}


def test_wait_checks_each_gpu_not_just_the_total(monkeypatch):
    # GPU 0 freed more than GPU 1 still holds, so the *sum* looks back at
    # baseline while a small model is still resident on GPU 1.
    _readings(monkeypatch, {0: 0.2, 1: 1.9})
    cleared, _ = _wait_for_gpu_memory_baseline({0: 1.0, 1: 1.0}, timeout_s=0)
    assert not cleared


def test_wait_gives_up_when_nvidia_smi_is_unreadable(monkeypatch):
    monkeypatch.setattr(bench, "query_gpus", lambda: (_ for _ in ()).throw(RuntimeError("no nvidia-smi")))
    cleared, used = _wait_for_gpu_memory_baseline({0: 1.0}, timeout_s=0)
    assert cleared and used == {}, "unknowable memory must not stall or abort a suite"


# --------------------------------------------------------------------------
# suite-level use of the wait


def _fake_suite(monkeypatch, tmp_path, *, cleared=True, specs=None):
    """Runs run_managed_suite with servers and GPU reads stubbed out."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "_gpu_mem_used_gb", lambda: {0: 1.0})
    monkeypatch.setattr(
        bench, "run_benchmark",
        lambda config, *a, **k: BenchmarkResult(model_name=config.name, duration_s=1, started_at=0),
    )

    @contextlib.contextmanager
    def _endpoint(spec, **_kwargs):
        yield "http://localhost:1/v1", spec.ref

    monkeypatch.setattr("llm_bench.servers.managed_endpoint", _endpoint)
    monkeypatch.setattr("llm_bench.servers.ollama_unload_all", lambda *a, **k: None)

    waits = []

    def _wait(baseline, timeout_s=30.0, **_kwargs):
        waits.append(timeout_s)
        return cleared, {0: 1.0 if cleared else 9.0}

    monkeypatch.setattr(bench, "_wait_for_gpu_memory_baseline", _wait)

    statuses = []
    specs = specs or [ManagedModelSpec(name=n, kind="ollama", ref=n) for n in ("a", "b", "c")]
    results = run_managed_suite(specs, duration_s=1, clear_timeout_s=7, on_status=statuses.append)
    return results, waits, statuses


def test_suite_does_not_wait_after_the_last_model(monkeypatch, tmp_path):
    _results, waits, _ = _fake_suite(monkeypatch, tmp_path)
    assert waits == [7, 7], "three models need two gaps, not three"


def test_suite_records_and_reports_a_gpu_that_never_cleared(monkeypatch, tmp_path):
    results, _, statuses = _fake_suite(monkeypatch, tmp_path, cleared=False)
    assert results[0].gpu_cleanup_warning and "8.0 GB" in results[0].gpu_cleanup_warning
    assert results[-1].gpu_cleanup_warning is None, "no wait runs after the last model"
    assert any("8.0 GB" in s for s in statuses), "the user must see it in the UI, not just the JSON"


def test_suite_records_which_gpus_a_model_ran_on(monkeypatch, tmp_path):
    """Placement changes throughput, so a saved result is only comparable to
    another if it says which GPUs it used."""
    from llm_bench.placement import Placement

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "_gpu_mem_used_gb", lambda: {0: 1.0})
    monkeypatch.setattr(bench, "_wait_for_gpu_memory_baseline", lambda *a, **k: (True, {0: 1.0}))
    monkeypatch.setattr(
        bench, "run_benchmark",
        lambda config, *a, **k: BenchmarkResult(model_name=config.name, duration_s=1, started_at=0),
    )

    @contextlib.contextmanager
    def _endpoint(spec, on_placement=None, **_kwargs):
        on_placement(Placement(["Vulkan1"], "fits on Vulkan1 alone"))
        yield "http://localhost:1/v1", spec.ref

    monkeypatch.setattr("llm_bench.servers.managed_endpoint", _endpoint)
    results = run_managed_suite([ManagedModelSpec(name="a", kind="llamacpp", ref="a.gguf")], duration_s=1)

    assert results[0].gpu_placement == "fits on Vulkan1 alone"


def test_suite_measures_baseline_after_evicting_resident_ollama_models(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    events = []
    monkeypatch.setattr("llm_bench.servers.ollama_unload_all", lambda *a, **k: events.append("unload"))
    monkeypatch.setattr(bench, "_gpu_mem_used_gb", lambda: events.append("baseline") or {0: 1.0})
    monkeypatch.setattr(bench, "_wait_for_gpu_memory_baseline", lambda *a, **k: (True, {0: 1.0}))
    monkeypatch.setattr(
        bench, "run_benchmark",
        lambda config, *a, **k: BenchmarkResult(model_name=config.name, duration_s=1, started_at=0),
    )

    @contextlib.contextmanager
    def _endpoint(spec, **_kwargs):
        yield "http://localhost:1/v1", spec.ref

    monkeypatch.setattr("llm_bench.servers.managed_endpoint", _endpoint)
    run_managed_suite([ManagedModelSpec(name="a", kind="ollama", ref="a")], duration_s=1)

    assert events[:2] == ["unload", "baseline"], (
        "a model left resident by an earlier run would otherwise inflate the baseline"
    )


def test_run_benchmark_until_done_records_elapsed_time(monkeypatch):
    """With 'run until final answer', the result carries how long the answer took."""
    from llm_bench.models import ModelConfig

    monkeypatch.setattr(bench, "probe_served_model", lambda _c: None)
    monkeypatch.setattr(bench.GPUMonitor, "start", lambda self: None)
    monkeypatch.setattr(bench.GPUMonitor, "stop", lambda self: None)
    seen = {}

    def fake_stream(config, duration_s, on_token, on_usage=None, on_finish=None):
        on_finish("length")
        seen["duration_s"] = duration_s
        return []

    monkeypatch.setattr(bench, "stream_completion", fake_stream)
    config = ModelConfig(name="m", base_url="http://x", model="m", warmup=False)
    result = bench.run_benchmark(config, duration_s=None)

    assert seen["duration_s"] is None
    assert result.run_to_completion is True
    assert result.elapsed_s is not None and result.elapsed_s >= 0
    assert result.finish_reason == "length"
