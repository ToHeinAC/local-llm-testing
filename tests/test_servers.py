import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_bench.servers import (
    LlamaServer,
    ManagedModelSpec,
    OllamaServer,
    discover_gguf_models,
    discover_ollama_models,
    find_llama_server,
    find_ollama_models_dir,
    managed_endpoint,
)


def test_discover_gguf_skips_mmproj_and_sorts(tmp_path):
    for fname in ["b-model.gguf", "a-model.gguf", "mmproj-F16.gguf", "bge-reranker-v2.gguf", "notes.txt"]:
        (tmp_path / fname).write_bytes(b"x")
    found = [p.name for p in discover_gguf_models(tmp_path)]
    assert found == ["a-model.gguf", "b-model.gguf"], "mmproj companions and rerankers are not chat models"


def test_discover_gguf_missing_dir_is_empty():
    assert discover_gguf_models(Path("/nonexistent/dir")) == []


def test_discover_ollama_handles_daemon_down():
    import requests

    with patch("llm_bench.servers.requests.get", side_effect=requests.RequestException("refused")):
        assert discover_ollama_models() == []


def test_find_llama_server_picks_newest_build(tmp_path):
    for build in ["llama-b10000", "llama-b10754"]:
        d = tmp_path / build
        d.mkdir()
        (d / "llama-server").write_bytes(b"")
    assert find_llama_server(tmp_path).parent.name == "llama-b10754"


def _server(tmp_path, poll_side_effect=None):
    s = LlamaServer(binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf", port=9999)
    proc = MagicMock()
    proc.poll.side_effect = poll_side_effect or (lambda: None)
    s._proc = proc
    return s, proc


def test_start_raises_when_server_dies_during_load(tmp_path):
    """A model too big for VRAM makes llama-server exit while loading; that
    must surface as an error rather than hanging until the ready timeout."""
    (tmp_path / "llama-server").write_bytes(b"")
    (tmp_path / "m.gguf").write_bytes(b"")
    dead = MagicMock()
    dead.poll.return_value = 1
    dead.returncode = 1
    with patch("llm_bench.servers.subprocess.Popen", return_value=dead):
        s = LlamaServer(binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf", port=9999)
        with pytest.raises(RuntimeError, match="exited with code 1"):
            s.start(ready_timeout_s=5)


def test_spawn_uses_absolute_paths(tmp_path, monkeypatch):
    """The child runs with cwd set to the binary's directory, so a relative
    binary/model path would resolve against that directory and fail with
    ENOENT. Both must be absolute before spawning."""
    bin_dir = tmp_path / "llama-cpp-bin" / "llama-b10754"
    bin_dir.mkdir(parents=True)
    (bin_dir / "llama-server").write_bytes(b"")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.gguf").write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    server = LlamaServer(
        binary=Path("llama-cpp-bin/llama-b10754/llama-server"),
        model_path=Path("models/m.gguf"),
        port=9999,
    )
    with patch("llm_bench.servers.subprocess.Popen", side_effect=fake_popen), \
         patch("llm_bench.servers.requests.get") as get:
        get.return_value.ok = True
        server.start(ready_timeout_s=5)

    assert Path(captured["cmd"][0]).is_absolute(), f"binary not absolute: {captured['cmd'][0]}"
    assert Path(captured["cmd"][0]).exists()
    model_arg = captured["cmd"][captured["cmd"].index("-m") + 1]
    assert Path(model_arg).is_absolute(), f"model path not absolute: {model_arg}"
    assert Path(model_arg).exists()


def _spawn_and_capture(server, tmp_path):
    """Starts `server` against a stub Popen and returns the argv it built."""
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with patch("llm_bench.servers.subprocess.Popen", side_effect=fake_popen), \
         patch("llm_bench.servers.requests.get") as get:
        get.return_value.ok = True
        server.start(ready_timeout_s=5)
    return captured["cmd"]


def test_devices_are_passed_to_llama_server(tmp_path):
    """Pinning is expressed with --device, which restricts llama.cpp to that
    card so it never layer-splits."""
    (tmp_path / "llama-server").write_bytes(b"")
    (tmp_path / "m.gguf").write_bytes(b"")
    server = LlamaServer(
        binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf", port=9999,
        devices=["Vulkan1"],
    )
    cmd = _spawn_and_capture(server, tmp_path)
    assert cmd[cmd.index("--device") + 1] == "Vulkan1"


def test_no_device_flag_when_unpinned(tmp_path):
    """Without --device llama.cpp uses every GPU it finds — the split path."""
    (tmp_path / "llama-server").write_bytes(b"")
    (tmp_path / "m.gguf").write_bytes(b"")
    server = LlamaServer(binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf", port=9999)
    assert "--device" not in _spawn_and_capture(server, tmp_path)


def test_stop_escalates_to_kill_when_terminate_hangs(tmp_path):
    s, proc = _server(tmp_path)
    proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 1), None]
    s.stop(timeout_s=0.1)
    assert proc.terminate.called and proc.kill.called


def test_stop_is_idempotent(tmp_path):
    s, proc = _server(tmp_path)
    s.stop()
    s.stop()
    assert proc.terminate.call_count == 1


def test_managed_endpoint_stops_server_even_if_benchmark_raises(tmp_path):
    """The whole point of managing lifecycle is that GPU memory is always
    released — including when the benchmark blows up mid-run."""
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    fake = MagicMock()
    fake.base_url = "http://127.0.0.1:9999/v1"
    with patch("llm_bench.servers.LlamaServer", return_value=fake), \
         patch("llm_bench.servers.free_port", return_value=9999):
        with pytest.raises(ValueError):
            with managed_endpoint(spec, llama_binary=tmp_path / "llama-server"):
                raise ValueError("benchmark exploded")
    assert fake.stop.called, "server must be stopped even on failure"


def test_managed_endpoint_ollama_runs_its_own_daemon_and_stops_it():
    """The shared daemon's env can't be changed without root, so the app spawns
    its own on a spare port — the same lifecycle it already gives llama.cpp."""
    spec = ManagedModelSpec(name="g", kind="ollama", ref="gemma4:e4b")
    daemon = MagicMock()
    daemon.base_url = "http://127.0.0.1:11435/v1"
    with patch("llm_bench.servers.ollama_unload_all") as unload_all, \
         patch("llm_bench.servers.OllamaServer", return_value=daemon), \
         patch("llm_bench.servers.free_port", return_value=11435), \
         patch("llm_bench.servers.nvidia_devices", return_value=[]), \
         patch("llm_bench.servers.ollama_blob_gib", return_value=None):
        with managed_endpoint(spec) as (base_url, model_id):
            assert base_url == "http://127.0.0.1:11435/v1", "must not be the shared daemon"
            assert model_id == "gemma4:e4b"
    unload_all.assert_called_once()   # the shared daemon must release VRAM first
    assert daemon.stop.called


def test_managed_endpoint_ollama_falls_back_to_the_shared_daemon():
    """No `ollama` binary on PATH, or a daemon that won't come up, must not
    cost the run — the shared daemon still works, just unpinned."""
    spec = ManagedModelSpec(name="g", kind="ollama", ref="gemma4:e4b")
    daemon = MagicMock()
    daemon.start.side_effect = FileNotFoundError("ollama not found")
    statuses = []
    with patch("llm_bench.servers.ollama_unload_all"), \
         patch("llm_bench.servers.ollama_unload") as unload, \
         patch("llm_bench.servers.OllamaServer", return_value=daemon), \
         patch("llm_bench.servers.free_port", return_value=11435), \
         patch("llm_bench.servers.nvidia_devices", return_value=[]), \
         patch("llm_bench.servers.ollama_blob_gib", return_value=None):
        with managed_endpoint(spec, on_status=statuses.append) as (base_url, _):
            assert base_url == "http://localhost:11434/v1", "shared daemon"
    unload.assert_called_once_with("gemma4:e4b")
    assert any("shared" in s.lower() for s in statuses), statuses


def test_managed_endpoint_ollama_pins_to_one_gpu_when_it_fits():
    from llm_bench.placement import LlamaDevice

    spec = ManagedModelSpec(name="g", kind="ollama", ref="gemma4:e4b", ctx=8192)
    built = {}

    def build(**kwargs):
        built.update(kwargs)
        daemon = MagicMock()
        daemon.base_url = "http://127.0.0.1:11435/v1"
        return daemon

    devices = [
        LlamaDevice(name="0", description="", total_gib=24.0, free_gib=8.0),
        LlamaDevice(name="1", description="", total_gib=24.0, free_gib=22.0),
    ]
    with patch("llm_bench.servers.ollama_unload_all"), \
         patch("llm_bench.servers.OllamaServer", side_effect=build), \
         patch("llm_bench.servers.free_port", return_value=11435), \
         patch("llm_bench.servers.nvidia_devices", return_value=devices), \
         patch("llm_bench.servers.ollama_blob_gib", return_value=9.6):
        with managed_endpoint(spec):
            pass

    assert built["devices"] == ["1"], "the emptiest card that fits the 9.6 GiB blob"
    assert built["ctx"] == 8192, "context must match llama.cpp's -c or the runs aren't comparable"


# --------------------------------------------------------------------------
# the Ollama daemon we spawn


def test_ollama_env_pins_the_gpu_through_both_device_filters():
    """Hiding a card from CUDA alone is not enough: Ollama then re-discovers it
    through Vulkan and loads there instead. Vulkan must be off so
    CUDA_VISIBLE_DEVICES is the single authoritative filter."""
    env = OllamaServer(port=11435, devices=["1"]).env()
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["OLLAMA_VULKAN"] == "0"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", "else index 1 need not be nvidia-smi's GPU 1"
    assert env["OLLAMA_SCHED_SPREAD"] == "0"
    assert env["OLLAMA_HOST"] == "127.0.0.1:11435"


def test_ollama_env_drops_an_inherited_device_filter_when_unpinned(monkeypatch):
    """A CUDA_VISIBLE_DEVICES in the app's own environment would otherwise
    silently restrict the split we deliberately asked for."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert "CUDA_VISIBLE_DEVICES" not in OllamaServer(port=11435, devices=None).env()


def test_ollama_env_sets_context_and_single_slot(monkeypatch):
    """The shared daemon runs OLLAMA_NUM_PARALLEL=4, which splits the KV cache
    across four slots — not what a single-stream benchmark should measure."""
    env = OllamaServer(port=11435, ctx=8192, models_dir=Path("/srv/models")).env()
    assert env["OLLAMA_CONTEXT_LENGTH"] == "8192"
    assert env["OLLAMA_NUM_PARALLEL"] == "1"
    assert env["OLLAMA_MODELS"] == "/srv/models"


def test_ollama_env_omits_context_when_unset():
    assert "OLLAMA_CONTEXT_LENGTH" not in OllamaServer(port=11435).env()


def test_find_ollama_models_dir_prefers_the_store_that_has_the_models(tmp_path):
    """A user-owned ~/.ollama can exist but be empty while the system daemon's
    store holds everything; picking the empty one would serve no models."""
    empty = tmp_path / "home" / "models"
    (empty / "manifests").mkdir(parents=True)
    real = tmp_path / "system" / "models"
    (real / "manifests" / "registry" / "lib").mkdir(parents=True)
    for name in ("gemma4", "qwen3"):
        (real / "manifests" / "registry" / "lib" / name).write_text("{}")

    assert find_ollama_models_dir([empty, real]) == real


def test_find_ollama_models_dir_none_when_no_store_exists(tmp_path):
    assert find_ollama_models_dir([tmp_path / "nope"]) is None


def test_managed_endpoint_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown backend"):
        with managed_endpoint(ManagedModelSpec(name="x", kind="vllm", ref="r")):
            pass


def test_llamacpp_without_binary_is_a_clear_error(tmp_path):
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    with pytest.raises(RuntimeError, match="no llama-server binary"):
        with managed_endpoint(spec, llama_binary=None):
            pass


# --------------------------------------------------------------------------
# GPU placement


def _two_gpus():
    from llm_bench.placement import LlamaDevice

    return [
        LlamaDevice(name="Vulkan0", description="4090", total_gib=24.0, free_gib=22.4),
        LlamaDevice(name="Vulkan1", description="4090", total_gib=24.0, free_gib=22.6),
    ]


@contextmanager
def _managed(spec, tmp_path, required_gib, servers):
    """Runs managed_endpoint with a stubbed device probe and VRAM estimate,
    recording every LlamaServer built into `servers`."""
    def make_server(**kwargs):
        server = MagicMock()
        server.base_url = f"http://127.0.0.1:{kwargs['port']}/v1"
        server.kwargs = kwargs
        servers.append(server)
        return server

    with patch("llm_bench.servers.LlamaServer", side_effect=make_server), \
         patch("llm_bench.servers.free_port", return_value=9999), \
         patch("llm_bench.servers.list_llama_devices", return_value=_two_gpus()), \
         patch("llm_bench.servers.estimate_vram_gib", return_value=required_gib):
        with managed_endpoint(spec, llama_binary=tmp_path / "llama-server") as endpoint:
            yield endpoint


def test_small_model_is_pinned_to_one_gpu_by_default(tmp_path):
    """The default must not split a model that fits on a single card: a layer
    split makes single-stream decoding slower, not faster."""
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    servers = []
    with _managed(spec, tmp_path, required_gib=6.5, servers=servers):
        pass
    assert servers[0].kwargs["devices"] == ["Vulkan1"], "emptiest card, alone"


def test_model_too_big_for_one_gpu_still_splits(tmp_path):
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    servers = []
    with _managed(spec, tmp_path, required_gib=40.0, servers=servers):
        pass
    assert servers[0].kwargs["devices"] is None


def test_failed_pin_falls_back_to_splitting(tmp_path):
    """The VRAM estimate is a heuristic. When it is too optimistic the pinned
    server dies on load, and that must cost a retry rather than the run."""
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    servers = []
    statuses = []

    def make_server(**kwargs):
        server = MagicMock()
        server.base_url = "http://127.0.0.1:9999/v1"
        server.kwargs = kwargs
        if kwargs["devices"] is not None:
            server.start.side_effect = RuntimeError("exited with code 1")
        servers.append(server)
        return server

    with patch("llm_bench.servers.LlamaServer", side_effect=make_server), \
         patch("llm_bench.servers.free_port", return_value=9999), \
         patch("llm_bench.servers.list_llama_devices", return_value=_two_gpus()), \
         patch("llm_bench.servers.estimate_vram_gib", return_value=6.5):
        with managed_endpoint(spec, llama_binary=tmp_path / "llama-server",
                              on_status=statuses.append) as (base_url, _):
            assert base_url.endswith("/v1")

    assert [s.kwargs["devices"] for s in servers] == [["Vulkan1"], None], "pinned, then split"
    assert servers[-1].stop.called
    assert any("split" in s.lower() for s in statuses), f"fallback must be reported: {statuses}"


def test_placement_mode_split_skips_the_device_probe(tmp_path):
    """An explicit 'split' override should not pay for a --list-devices spawn."""
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"), placement="split")
    servers = []
    with patch("llm_bench.servers.LlamaServer", side_effect=lambda **kw: _record(servers, kw)), \
         patch("llm_bench.servers.free_port", return_value=9999), \
         patch("llm_bench.servers.list_llama_devices") as probe, \
         patch("llm_bench.servers.estimate_vram_gib") as estimate:
        with managed_endpoint(spec, llama_binary=tmp_path / "llama-server"):
            pass
    assert servers[0].kwargs["devices"] is None
    assert not probe.called and not estimate.called


def _record(servers, kwargs):
    server = MagicMock()
    server.base_url = "http://127.0.0.1:9999/v1"
    server.kwargs = kwargs
    servers.append(server)
    return server
