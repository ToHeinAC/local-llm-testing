import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_bench import strata
from llm_bench.placement import LlamaDevice
from llm_bench.servers import ManagedModelSpec, managed_endpoint


def _setup(tmp_path, args=(), **extra):
    """A pack plus the run config `strata install` writes for it."""
    pack = tmp_path / "models" / "Nemo-Ultra.strata"
    pack.parent.mkdir()
    pack.write_bytes(b"x")
    configs = tmp_path / "install"
    configs.mkdir()
    config = {"args": ["--model", str(pack), "--ctx", "32768", *args], "gpu": 0, "port": 1, **extra}
    (configs / "strata-nemo.json").write_text(json.dumps(config))
    return pack, configs


def _gpus(free0, free1):
    return [LlamaDevice(name=str(i), description="", total_gib=24.0, free_gib=f)
            for i, f in enumerate((free0, free1))]


def test_discover_skips_companion_shards(tmp_path):
    for name in ["N-Ultra.strata", "N-Vision.strata", "N-DMTP5.strata", "N-Compact.strata.part", "a.gguf"]:
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in strata.discover_strata_packs(tmp_path)] == ["N-Ultra.strata"]
    assert strata.discover_strata_packs(tmp_path / "missing") == []


def test_missing_setup_names_the_install_command(tmp_path):
    with pytest.raises(RuntimeError, match="strata install"):
        strata.find_run_config(tmp_path / "x.strata", tmp_path)


def test_run_config_gets_our_context_port_and_emptiest_gpu(tmp_path):
    pack, configs = _setup(tmp_path)
    before = (configs / "strata-nemo.json").read_text()
    config, reason = strata.build_run_config(pack, ctx=16384, port=9001, gpus=_gpus(4, 22), config_dir=configs)
    assert config["args"] == ["--model", str(pack), "--ctx", "16384"]
    assert (config["gpu"], config["port"]) == (1, 9001)
    assert "GPU 1" in reason and "RAM" in reason
    assert (configs / "strata-nemo.json").read_text() == before, "the user's own config is left alone"


def test_a_two_card_setup_is_kept(tmp_path):
    pack, configs = _setup(tmp_path, args=["--peer-device", "1"])
    config, reason = strata.build_run_config(pack, ctx=8192, port=9001, gpus=_gpus(4, 22), config_dir=configs)
    assert config["gpu"] == 0 and config["args"][-2:] == ["--peer-device", "1"]
    assert "both" in reason


def _start(tmp_path, proc, health):
    pack, configs = _setup(tmp_path)
    server = strata.StrataServer(binary=Path("/bin/strata"), pack=pack, port=9001, config_dir=configs,
                                 log_path=tmp_path / "logs" / "s.log")
    with patch("llm_bench.strata.subprocess.Popen", return_value=proc) as popen, \
         patch("llm_bench.strata.nvidia_devices", return_value=_gpus(4, 22)), \
         patch("llm_bench.strata.requests.get", return_value=health), patch("llm_bench.strata.time.sleep"):
        server.start(ready_timeout_s=5)
    return server, popen


def test_start_serves_locally_and_stop_removes_the_config(tmp_path):
    proc = MagicMock()
    proc.poll.return_value = None
    health = MagicMock(ok=True)
    health.json.return_value = {"status": "ok", "loaded": True}
    server, popen = _start(tmp_path, proc, health)
    cmd = popen.call_args.args[0]
    assert cmd[:2] == ["/bin/strata", "serve"]
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and cmd[cmd.index("--port") + 1] == "9001"
    written = Path(cmd[cmd.index("--profile") + 1])
    assert json.loads(written.read_text())["gpu"] == 1
    server.stop()
    proc.terminate.assert_called_once()
    assert not written.exists()


def test_start_raises_when_the_engine_dies(tmp_path):
    proc = MagicMock(returncode=6)
    proc.poll.return_value = 6
    with pytest.raises(RuntimeError, match="code 6"):
        _start(tmp_path, proc, MagicMock(ok=False))


def test_managed_endpoint_stops_strata_even_if_the_benchmark_raises():
    server = MagicMock(base_url="http://127.0.0.1:9001/v1", placement_reason="GPU 1 + RAM")
    placements = []
    with patch("llm_bench.strata.StrataServer", return_value=server), \
         patch("llm_bench.strata.find_strata", return_value=Path("/bin/strata")):
        with pytest.raises(ValueError):
            with managed_endpoint(ManagedModelSpec(name="n", kind="strata", ref="n.strata"),
                                  on_placement=placements.append) as (url, _):
                assert url == server.base_url
                raise ValueError("boom")
    server.stop.assert_called_once()
    assert placements[0].reason == "GPU 1 + RAM"


def test_managed_endpoint_without_strata_is_a_clear_error():
    with patch("llm_bench.strata.find_strata", return_value=None):
        with pytest.raises(RuntimeError, match="not installed"):
            with managed_endpoint(ManagedModelSpec(name="n", kind="strata", ref="n.strata")):
                pass
