from llm_bench import hardware
from llm_bench.hardware import hardware_summary, memory_info

MAC_CPU = {"model": "Apple M3", "ram_gb": 24.0, "physical_cores": 8}
MAC_GPU = [{"index": 0, "name": "Apple M3", "cores": 10, "memory_type": "unified", "memory_gb": 24.0}]
SERVER_CPU = {"model": "AMD EPYC 7543", "ram_gb": 256.0}
SERVER_GPUS = [{"index": i, "name": "NVIDIA RTX A6000", "memory_type": "dedicated", "memory_gb": 48.0}
               for i in range(2)]


def test_unified_memory_is_one_shared_pool():
    mem = memory_info(MAC_CPU, MAC_GPU)
    assert mem["type"] == "unified" and mem["gpu_memory_gb"] == 24.0 and mem["vram_total_gb"] is None


def test_dedicated_vram_is_summed_separately_from_ram():
    mem = memory_info(SERVER_CPU, SERVER_GPUS)
    assert mem["type"] == "dedicated" and mem["vram_total_gb"] == 96.0 and mem["system_ram_gb"] == 256.0
    assert mem["vram_per_gpu_gb"] == [48.0, 48.0]


def test_no_gpu_is_cpu_only():
    assert memory_info({"model": "x", "ram_gb": 16}, [])["type"] == "cpu_only"


def test_summaries_name_the_memory_layout():
    mac = {"cpu": MAC_CPU, "gpus": MAC_GPU, "memory": memory_info(MAC_CPU, MAC_GPU)}
    server = {"cpu": SERVER_CPU, "gpus": SERVER_GPUS, "memory": memory_info(SERVER_CPU, SERVER_GPUS)}
    assert hardware_summary(mac) == "Apple M3 · 10-core GPU · 24 GB unified memory"
    assert hardware_summary(server) == "AMD EPYC 7543 · 2× NVIDIA RTX A6000 (48 GB VRAM each, 96 GB total) · 256 GB RAM"
    one = {"cpu": SERVER_CPU, "gpus": SERVER_GPUS[:1], "memory": memory_info(SERVER_CPU, SERVER_GPUS[:1])}
    assert "NVIDIA RTX A6000 (48 GB VRAM) · 256 GB RAM" in hardware_summary(one)
    assert hardware_summary(None) == "unknown hardware"


def test_mixed_gpus_are_listed_each(monkeypatch):
    gpus = [{"name": "RTX 4090", "memory_type": "dedicated", "memory_gb": 24.0},
            {"name": "RTX 3060", "memory_type": "dedicated", "memory_gb": 12.0}]
    meta = {"cpu": {"model": "i9", "ram_gb": 64}, "gpus": gpus, "memory": memory_info({"ram_gb": 64}, gpus)}
    assert hardware_summary(meta) == "i9 · RTX 4090 (24 GB VRAM) + RTX 3060 (12 GB VRAM, 36 GB total) · 64 GB RAM"


def test_nvidia_smi_output_is_parsed(monkeypatch):
    def fake_run(cmd, timeout=5):
        if "--query-gpu" in " ".join(cmd):
            return ("0, NVIDIA GeForce RTX 4090, 24564, 550.54, 00000000:01:00.0\n"
                    "1, NVIDIA GeForce RTX 4090, 24564, 550.54, 00000000:02:00.0")
        return "| NVIDIA-SMI 550.54   Driver Version: 550.54   CUDA Version: 12.4 |"
    monkeypatch.setattr(hardware, "_run", fake_run)
    gpus = hardware.nvidia_gpus()
    assert [g["memory_gb"] for g in gpus] == [24.0, 24.0]
    assert gpus[0]["memory_type"] == "dedicated" and gpus[0]["cuda"] == "12.4" and gpus[1]["index"] == 1


def test_missing_tools_leave_fields_empty(monkeypatch):
    monkeypatch.setattr(hardware, "_run", lambda cmd, timeout=5: "")
    assert hardware.nvidia_gpus() == []
    assert hardware.backend_versions() == {"ollama": None}


def test_backend_versions_include_strata_when_installed(monkeypatch):
    out = {"strata": "strata 0.2.37 (build 0.1.89; python 3.12.15)"}
    monkeypatch.setattr(hardware, "_run", lambda cmd, timeout=5: out.get(cmd[0].split("/")[-1], ""))
    assert hardware.backend_versions()["strata"] == "0.2.37 (build 0.1.89)"


def test_run_metadata_has_date_and_hardware():
    meta = hardware.run_metadata()
    assert meta["recorded_at"] and meta["recorded_at_utc"].endswith("+00:00")
    assert {"cpu", "gpus", "memory", "os", "hostname", "backends"} <= set(meta)
    meta["cpu"]["model"] = "changed"
    assert hardware.run_metadata()["cpu"]["model"] != "changed"     # the cached probe is not mutated
