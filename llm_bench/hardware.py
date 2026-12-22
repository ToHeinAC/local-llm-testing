"""What a result was measured on: date, machine, CPU, GPU(s), memory, OS and
backend versions. Written into every result file so runs from different
machines can be compared.

Every probe is best effort: a missing tool (nvidia-smi on a Mac, sysctl on
Linux) leaves its field empty instead of failing the run. Display names and
serial numbers from system_profiler are deliberately not recorded.
"""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

_GB = 1024 ** 3


def _run(cmd: list[str], timeout: float = 5) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _sysctl(name: str) -> str:
    return _run(["sysctl", "-n", name])


def _int(value) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def cpu_info() -> dict:
    """Model, core counts and total RAM."""
    info: dict = {"model": None, "physical_cores": None, "logical_cores": os.cpu_count(), "arch": platform.machine(),
                  "ram_gb": None}
    system = platform.system()
    if system == "Darwin":
        info["model"] = _sysctl("machdep.cpu.brand_string") or None
        info["physical_cores"] = _int(_sysctl("hw.physicalcpu"))
        perf, eff = _int(_sysctl("hw.perflevel0.physicalcpu")), _int(_sysctl("hw.perflevel1.physicalcpu"))
        if perf is not None:
            info["performance_cores"], info["efficiency_cores"] = perf, eff
        mem = _int(_sysctl("hw.memsize"))
        info["ram_gb"] = round(mem / _GB, 1) if mem else None
    elif system == "Linux":
        cpuinfo = _read("/proc/cpuinfo")
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
        info["model"] = match.group(1).strip() if match else None
        cores = {(p, c) for p, c in re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)", cpuinfo, re.S)}
        info["physical_cores"] = len(cores) or None
        match = re.search(r"^MemTotal:\s*(\d+) kB", _read("/proc/meminfo"), re.M)
        info["ram_gb"] = round(int(match.group(1)) * 1024 / _GB, 1) if match else None
    elif system == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores | ConvertTo-Json; "
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], timeout=15)
        lines = out.splitlines()
        try:
            proc = json.loads("\n".join(lines[:-1]))
            info["model"], info["physical_cores"] = proc.get("Name", "").strip() or None, proc.get("NumberOfCores")
        except ValueError:
            pass
        mem = _int(lines[-1]) if lines else None
        info["ram_gb"] = round(mem / _GB, 1) if mem else None
    info["model"] = info["model"] or platform.processor() or None
    return info


def _read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def nvidia_gpus() -> list[dict]:
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,pci.bus_id",
                "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        mem = _int(parts[2])
        gpus.append({"index": _int(parts[0]), "name": parts[1], "vendor": "NVIDIA", "memory_type": "dedicated",
                     "memory_gb": round(mem / 1024, 1) if mem else None, "driver": parts[3], "pci_bus": parts[4]})
    if gpus:
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", _run(["nvidia-smi"]))
        for gpu in gpus:
            gpu["cuda"] = cuda.group(1) if cuda else None
    return gpus


def apple_gpus(ram_gb: float | None) -> list[dict]:
    """Apple silicon GPU: name and core count. Memory is unified with the CPU's."""
    try:
        data = json.loads(_run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=15) or "{}")
    except ValueError:
        return []
    gpus = []
    for i, item in enumerate(data.get("SPDisplaysDataType", [])):
        gpus.append({"index": i, "name": item.get("sppci_model") or item.get("_name"),
                     "vendor": item.get("spdisplays_vendor", "Apple").replace("sppci_vendor_", ""),
                     "cores": _int(item.get("sppci_cores")),
                     "metal": item.get("spdisplays_mtlgpufamilysupport", "").replace("spdisplays_", "") or None,
                     "memory_type": "unified", "memory_gb": ram_gb})
    return gpus


def gpu_info(ram_gb: float | None = None) -> list[dict]:
    gpus = nvidia_gpus()
    if not gpus and platform.system() == "Darwin":
        gpus = apple_gpus(ram_gb)
    return gpus


def backend_versions(llama_binary: Path | str | None = None) -> dict:
    versions = {}
    match = re.search(r"(\d+\.\d+[\w.\-]*)", _run(["ollama", "--version"]))
    versions["ollama"] = match.group(1) if match else None
    for binary in ("strata", str(Path.home() / ".local/bin/strata")):
        match = re.match(r"strata (\S+) \((build [^;)]+)", _run([binary, "--version"]))
        if match:
            versions["strata"] = f"{match.group(1)} ({match.group(2)})"
            break
    if llama_binary:
        out = _run([str(llama_binary), "--version"], timeout=10)
        match = re.search(r"version:\s*(.+)", out)
        versions["llama_server"] = match.group(1).strip() if match else (out.splitlines()[0] if out else None)
    return versions


def memory_info(cpu: dict, gpus: list[dict]) -> dict:
    """How model weights can be held. 'unified': the GPU shares system RAM
    (Apple silicon), so the whole RAM is the budget. 'dedicated': each GPU has
    its own VRAM next to separate system RAM. 'cpu_only': no GPU found."""
    ram = cpu.get("ram_gb")
    if gpus and all(g.get("memory_type") == "unified" for g in gpus):
        return {"type": "unified", "system_ram_gb": ram, "gpu_memory_gb": ram, "vram_total_gb": None}
    dedicated = [g["memory_gb"] for g in gpus if g.get("memory_type") == "dedicated" and g.get("memory_gb")]
    if dedicated:
        return {"type": "dedicated", "system_ram_gb": ram, "gpu_memory_gb": round(sum(dedicated), 1),
                "vram_total_gb": round(sum(dedicated), 1), "vram_per_gpu_gb": dedicated}
    return {"type": "cpu_only", "system_ram_gb": ram, "gpu_memory_gb": None, "vram_total_gb": None}


@lru_cache(maxsize=1)
def _static_hardware() -> dict:
    cpu = cpu_info()
    gpus = gpu_info(cpu.get("ram_gb"))
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "os_detail": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": cpu,
        "gpus": gpus,
        "memory": memory_info(cpu, gpus),
    }


def run_metadata(llama_binary: Path | str | None = None) -> dict:
    """Everything a result file records about when and where it was run.
    Hardware is probed once per process; the date and backend versions are
    read fresh each call."""
    now = datetime.now().astimezone()
    return {
        "recorded_at": now.isoformat(timespec="seconds"),
        "recorded_at_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        **json.loads(json.dumps(_static_hardware())),   # a copy, so callers can't mutate the cache
        "backends": backend_versions(llama_binary),
    }


def hardware_summary(meta: dict | None) -> str:
    """One line for labels and tables, e.g.
    'Apple M3 · 10-core GPU · 24 GB unified memory' or
    'AMD EPYC 7543 · 2× NVIDIA RTX A6000 (48 GB VRAM each, 96 GB total) · 256 GB RAM'."""
    if not meta:
        return "unknown hardware"
    cpu = meta.get("cpu") or {}
    gpus = meta.get("gpus") or []
    memory = meta.get("memory") or {}
    parts = [cpu.get("model") or "unknown CPU"]
    ram = cpu.get("ram_gb")
    if memory.get("type") == "unified":
        gpu = gpus[0]
        if gpu.get("name") and gpu["name"] != cpu.get("model"):
            parts.append(gpu["name"])
        if gpu.get("cores"):
            parts.append(f"{gpu['cores']}-core GPU")
        if ram:
            parts.append(f"{ram:g} GB unified memory")
        return " · ".join(parts)
    if gpus:
        groups: dict[tuple, int] = {}
        for gpu in gpus:
            key = (gpu.get("name") or "GPU", gpu.get("memory_gb"))
            groups[key] = groups.get(key, 0) + 1
        labels = []
        for (name, mem), n in groups.items():
            vram = f" ({mem:g} GB VRAM{' each' if n > 1 else ''})" if mem else ""
            labels.append(f"{n}× {name}{vram}" if n > 1 else f"{name}{vram}")
        total = memory.get("vram_total_gb")
        if len(gpus) > 1 and total:
            labels[-1] = labels[-1].rstrip(")") + f", {total:g} GB total)" if labels[-1].endswith(")") \
                else labels[-1] + f" ({total:g} GB VRAM total)"
        parts.append(" + ".join(labels))
    else:
        parts.append("no GPU detected")
    if ram:
        parts.append(f"{ram:g} GB RAM")
    return " · ".join(parts)


def short_hardware(meta: dict | None) -> str:
    """The distinguishing part of a machine, for series names and filters: the
    GPU on dedicated-VRAM machines, the chip on unified-memory or CPU-only ones."""
    if not meta:
        return "unknown hardware"
    gpus = meta.get("gpus") or []
    if gpus and (meta.get("memory") or {}).get("type") == "dedicated":
        name = gpus[0].get("name") or "GPU"
        return f"{len(gpus)}× {name}" if len(gpus) > 1 else name
    return (meta.get("cpu") or {}).get("model") or meta.get("hostname") or "unknown hardware"
