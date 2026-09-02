import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_bench.servers import (
    LlamaServer,
    ManagedModelSpec,
    discover_gguf_models,
    discover_ollama_models,
    find_llama_server,
    managed_endpoint,
)


def test_discover_gguf_skips_mmproj_and_sorts(tmp_path):
    for fname in ["b-model.gguf", "a-model.gguf", "mmproj-F16.gguf", "notes.txt"]:
        (tmp_path / fname).write_bytes(b"x")
    found = [p.name for p in discover_gguf_models(tmp_path)]
    assert found == ["a-model.gguf", "b-model.gguf"], "mmproj companions are not models"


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


def test_managed_endpoint_ollama_unloads_before_and_after():
    spec = ManagedModelSpec(name="g", kind="ollama", ref="gemma4:e4b")
    with patch("llm_bench.servers.ollama_unload_all") as unload_all, \
         patch("llm_bench.servers.ollama_unload") as unload:
        with managed_endpoint(spec) as (base_url, model_id):
            assert base_url.endswith("/v1")
            assert model_id == "gemma4:e4b"
        unload_all.assert_called_once()          # clear other models first
        unload.assert_called_once_with("gemma4:e4b")   # release this one after


def test_managed_endpoint_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown backend"):
        with managed_endpoint(ManagedModelSpec(name="x", kind="vllm", ref="r")):
            pass


def test_llamacpp_without_binary_is_a_clear_error(tmp_path):
    spec = ManagedModelSpec(name="m", kind="llamacpp", ref=str(tmp_path / "m.gguf"))
    with pytest.raises(RuntimeError, match="no llama-server binary"):
        with managed_endpoint(spec, llama_binary=None):
            pass
