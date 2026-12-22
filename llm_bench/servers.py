from __future__ import annotations

import atexit
import os
import socket
import subprocess
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

from .placement import (
    Placement,
    estimate_ollama_vram_gib,
    estimate_vram_gib,
    list_llama_devices,
    nvidia_devices,
    plan_placement,
)

OLLAMA_URL = "http://localhost:11434"

# Where an Ollama install keeps its blobs. The system service runs as its own
# user, so its store is usually not the one under $HOME.
OLLAMA_MODEL_DIRS = (
    Path("/usr/share/ollama/.ollama/models"),
    Path("/var/lib/ollama/.ollama/models"),
    Path.home() / ".ollama" / "models",
)

# Every spawned server is tracked so an interpreter exit (or the app's Stop
# button) can never strand one holding GPU memory.
_LIVE_SERVERS: weakref.WeakSet = weakref.WeakSet()


def stop_all_servers() -> None:
    for server in list(_LIVE_SERVERS):
        try:
            server.stop()
        except Exception:  # noqa: BLE001 - best-effort cleanup on the way out
            pass


atexit.register(stop_all_servers)


# --------------------------------------------------------------------------
# discovery


def discover_gguf_models(models_dir: Path) -> list[Path]:
    """GGUF files servable by llama-server. Skips mmproj projector files —
    they are vision/audio companions to a model, not models themselves."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.glob("*.gguf") if not p.name.lower().startswith("mmproj") and "reranker" not in p.name.lower())


def discover_ollama_models(base_url: str = OLLAMA_URL, timeout: float = 5.0) -> list[str]:
    """Tags known to the local Ollama daemon; empty list if it isn't running."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        if not response.ok:
            return []
        return sorted(m["name"] for m in response.json().get("models", []))
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []


def find_llama_server(bin_root: Path) -> Path | None:
    """Newest llama-server binary under e.g. llama-cpp-bin/llama-bNNNNN/."""
    bin_root = Path(bin_root)
    matches = sorted(bin_root.glob("*/llama-server")) + sorted(bin_root.glob("llama-server"))
    return matches[-1] if matches else None


def free_port(start: int = 8090, limit: int = 200) -> int:
    for port in range(start, start + limit):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(f"no free port in {start}-{start + limit}")


# --------------------------------------------------------------------------
# llama.cpp server lifecycle


@dataclass(eq=False)  # identity-hashed so instances can live in _LIVE_SERVERS
class LlamaServer:
    binary: Path
    model_path: Path
    port: int
    ngl: int = 999
    ctx: int = 8192
    log_path: Path | None = None
    # None = offload to every device llama.cpp finds (it layer-splits across
    # them); a list restricts it to exactly those, which is how a model is kept
    # on one GPU.
    devices: list[str] | None = None
    extra_args: list[str] = field(default_factory=list)
    _proc: subprocess.Popen | None = field(default=None, repr=False)
    _log_file: object = field(default=None, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, ready_timeout_s: float = 300.0) -> None:
        # Absolute: the child runs with cwd set to the binary's directory, so
        # relative paths would resolve against that directory, not ours.
        binary = Path(self.binary).resolve()
        model_path = Path(self.model_path).resolve()
        if not binary.exists():
            raise FileNotFoundError(f"llama-server binary not found: {binary}")
        if not model_path.exists():
            raise FileNotFoundError(f"model file not found: {model_path}")

        cmd = [
            str(binary), "-m", str(model_path),
            "-ngl", str(self.ngl), "-c", str(self.ctx),
            *(["--device", ",".join(self.devices)] if self.devices else []),
            "--host", "127.0.0.1", "--port", str(self.port),
            *self.extra_args,
        ]
        env = {**os.environ, "LD_LIBRARY_PATH": str(binary.parent)}
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "w")
            out = self._log_file
        else:
            out = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(binary.parent)
        )
        _LIVE_SERVERS.add(self)
        try:
            self._wait_ready(ready_timeout_s)
        except Exception:
            self.stop()
            raise

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode} while loading "
                    f"{Path(self.model_path).name}" + (f"; see {self.log_path}" if self.log_path else "")
                )
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=2).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"llama-server not ready within {timeout_s:.0f}s")

    def stop(self, timeout_s: float = 30.0) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        _LIVE_SERVERS.discard(self)


# --------------------------------------------------------------------------
# Ollama model lifecycle (the daemon is shared, so manage per-model residency)


def ollama_loaded_models(base_url: str = OLLAMA_URL, timeout: float = 5.0) -> list[str]:
    try:
        response = requests.get(f"{base_url}/api/ps", timeout=timeout)
        if not response.ok:
            return []
        return [m["name"] for m in response.json().get("models", [])]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []


def ollama_unload(tag: str, base_url: str = OLLAMA_URL, timeout: float = 30.0) -> None:
    """Evicts one model from memory (keep_alive=0)."""
    try:
        requests.post(f"{base_url}/api/generate", json={"model": tag, "keep_alive": 0}, timeout=timeout)
    except requests.RequestException:
        pass


def ollama_unload_all(base_url: str = OLLAMA_URL) -> None:
    for tag in ollama_loaded_models(base_url):
        ollama_unload(tag, base_url)


def ollama_blob_gib(tag: str, base_url: str = OLLAMA_URL, timeout: float = 5.0) -> float | None:
    """On-disk size of a tag, per the daemon's own catalogue."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        if not response.ok:
            return None
        for model in response.json().get("models", []):
            if model.get("name") == tag:
                return model["size"] / 1024**3
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
    return None


def find_ollama_models_dir(candidates: tuple | list = OLLAMA_MODEL_DIRS) -> Path | None:
    """The store holding the most manifests. An empty `~/.ollama/models` is
    common alongside a full system store, and pointing our daemon at the empty
    one would serve nothing."""
    best, best_count = None, 0
    for directory in candidates:
        manifests = Path(directory) / "manifests"
        if not manifests.is_dir():
            continue
        count = sum(1 for _ in manifests.rglob("*") if _.is_file())
        if count > best_count:
            best, best_count = Path(directory), count
    return best


@dataclass(eq=False)  # identity-hashed so instances can live in _LIVE_SERVERS
class OllamaServer:
    """Our own `ollama serve`, on a spare port.

    The system daemon runs as another user under systemd, so its environment
    can only be changed with root — and doing so would disrupt everything else
    using it. Spawning a second daemon against the same model store gives the
    benchmark the same control it already has over llama.cpp, and touches
    nothing else."""
    port: int
    models_dir: Path | None = None
    ctx: int | None = None
    devices: list[str] | None = None   # CUDA indices, as CUDA_VISIBLE_DEVICES wants
    log_path: Path | None = None
    _proc: subprocess.Popen | None = field(default=None, repr=False)
    _log_file: object = field(default=None, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def env(self) -> dict:
        env = {
            **os.environ,
            "OLLAMA_HOST": f"127.0.0.1:{self.port}",
            # Prefer the fewest GPUs, and keep one KV cache rather than the
            # shared daemon's four parallel slots.
            "OLLAMA_SCHED_SPREAD": "0",
            "OLLAMA_NUM_PARALLEL": "1",
            # Ollama offers each card through whichever of CUDA/Vulkan it
            # prefers. Hiding one from CUDA alone just makes it reappear as a
            # Vulkan device and load there, so Vulkan is off and
            # CUDA_VISIBLE_DEVICES is the only filter that matters.
            "OLLAMA_VULKAN": "0",
            # CUDA orders devices fastest-first by default, which need not
            # match nvidia-smi's PCI order that our indices come from.
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        }
        if self.models_dir:
            env["OLLAMA_MODELS"] = str(self.models_dir)
        if self.ctx:
            env["OLLAMA_CONTEXT_LENGTH"] = str(self.ctx)
        if self.devices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self.devices)
        else:
            env.pop("CUDA_VISIBLE_DEVICES", None)  # never inherit a stale filter
        return env

    def start(self, ready_timeout_s: float = 120.0) -> None:
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "w")
            out = self._log_file
        else:
            out = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            ["ollama", "serve"], stdout=out, stderr=subprocess.STDOUT, env=self.env()
        )
        _LIVE_SERVERS.add(self)
        try:
            self._wait_ready(ready_timeout_s)
        except Exception:
            self.stop()
            raise

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"ollama serve exited with code {self._proc.returncode}"
                    + (f"; see {self.log_path}" if self.log_path else "")
                )
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/api/tags", timeout=2).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1.0)
        raise TimeoutError(f"ollama serve not ready within {timeout_s:.0f}s")

    def stop(self, timeout_s: float = 30.0) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        _LIVE_SERVERS.discard(self)


# --------------------------------------------------------------------------
# unified spec


@dataclass
class ManagedModelSpec:
    """A model the app starts and stops itself, so each is benchmarked alone
    with the whole GPU to itself."""
    name: str
    kind: str            # "llamacpp" | "ollama" | "strata"
    ref: str             # gguf path (llamacpp), ollama tag or .strata path
    ngl: int = 999
    ctx: int = 8192
    placement: str = "auto"   # "auto" | "single" | "split"; see placement.py
    extra_args: list[str] = field(default_factory=list)   # llama-server only, e.g. ["--jinja"]


def plan_llamacpp_placement(spec: ManagedModelSpec, llama_binary: Path) -> Placement:
    """Where this model should live. Probing costs one `--list-devices` spawn,
    so an explicit "split" (the old behaviour) skips it entirely."""
    if spec.placement == "split":
        return plan_placement(0.0, [], mode="split")
    return plan_placement(
        estimate_vram_gib(Path(spec.ref), spec.ctx),
        list_llama_devices(llama_binary),
        mode=spec.placement,
    )


def _preserve_failed_log(log_path: Path | None) -> None:
    """Keeps the pinned attempt's log; the retry would otherwise truncate it
    and leave no trace of why one GPU wasn't enough."""
    if log_path and Path(log_path).exists():
        Path(log_path).replace(Path(log_path).with_suffix(".pinned-failed.log"))


@contextmanager
def _strata_endpoint(spec: ManagedModelSpec, log_dir: Path | None, report: Callable[[str], None],
                     on_placement: Callable[[Placement], None] | None):
    from . import strata  # local: strata.py imports this module

    binary = strata.find_strata()
    if binary is None:
        raise RuntimeError("Strata is not installed (see bind-models.md, section Strata)")
    log_path = Path(log_dir) / f"{Path(spec.ref).stem}.strata.log" if log_dir else None
    server = strata.StrataServer(binary=binary, pack=Path(spec.ref), port=free_port(), ctx=spec.ctx,
                                 log_path=log_path)
    try:
        server.start()
        report(server.placement_reason)
        if on_placement:
            on_placement(Placement(None, server.placement_reason))
        yield server.base_url, Path(spec.ref).stem
    finally:
        server.stop()


@contextmanager
def managed_endpoint(
    spec: ManagedModelSpec,
    llama_binary: Path | None = None,
    log_dir: Path | None = None,
    on_status: Callable[[str], None] | None = None,
    on_placement: Callable[[Placement], None] | None = None,
):
    """Brings up exactly one model, yields (base_url, model_id), and tears it
    down again — so the next model starts from a clean GPU.

    `on_placement` receives the placement the model actually loaded under,
    which is not the planned one when a pinned start had to fall back."""
    def report(message: str) -> None:
        if on_status:
            on_status(f"{spec.name}: {message}")

    if spec.kind == "llamacpp":
        if llama_binary is None:
            raise RuntimeError("no llama-server binary found (looked under llama-cpp-bin/)")
        log_path = Path(log_dir) / f"{Path(spec.ref).stem}.server.log" if log_dir else None

        placement = plan_llamacpp_placement(spec, Path(llama_binary))
        report(placement.reason)

        def build(devices: list[str] | None) -> LlamaServer:
            return LlamaServer(
                binary=Path(llama_binary), model_path=Path(spec.ref), port=free_port(),
                ngl=spec.ngl, ctx=spec.ctx, log_path=log_path, devices=devices,
                extra_args=list(spec.extra_args),
            )

        server = build(placement.devices)
        try:
            server.start()
        except Exception as exc:  # noqa: BLE001 - a bad estimate costs a retry, not the run
            if not placement.is_pinned:
                raise
            placement = Placement(
                None,
                f"{', '.join(placement.devices)} alone failed to load ({exc}) — "
                f"fell back to a split across all GPUs",
            )
            report(placement.reason)
            _preserve_failed_log(log_path)
            server = build(None)
            server.start()
        if on_placement:
            on_placement(placement)
        try:
            yield server.base_url, str(spec.ref)
        finally:
            server.stop()
    elif spec.kind == "ollama":
        ollama_unload_all()          # the shared daemon must let go of its VRAM first

        blob_gib = ollama_blob_gib(spec.ref)
        placement = plan_placement(
            estimate_ollama_vram_gib(blob_gib) if blob_gib is not None else float("inf"),
            nvidia_devices(),
            mode=spec.placement,
        )
        log_path = Path(log_dir) / f"{spec.name.replace('/', '_')}.ollama.log" if log_dir else None
        daemon = OllamaServer(
            port=free_port(11435), models_dir=find_ollama_models_dir(), ctx=spec.ctx,
            devices=placement.devices, log_path=log_path,
        )
        try:
            daemon.start()
        except Exception as exc:  # noqa: BLE001 - no `ollama` binary, port taken, ...
            report(
                f"could not start our own daemon ({exc}) — using the shared one on "
                f"{OLLAMA_URL}, which chooses its own GPUs"
            )
            if on_placement:
                on_placement(Placement(None, "shared Ollama daemon — GPU choice not ours"))
            try:
                yield f"{OLLAMA_URL}/v1", spec.ref
            finally:
                ollama_unload(spec.ref)
            return

        report(placement.reason)
        if on_placement:
            on_placement(placement)
        try:
            yield daemon.base_url, spec.ref
        finally:
            daemon.stop()
    elif spec.kind == "strata":
        with _strata_endpoint(spec, log_dir, report, on_placement) as endpoint:
            yield endpoint
    else:
        raise ValueError(f"unknown backend kind: {spec.kind!r}")
