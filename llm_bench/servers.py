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

import requests

OLLAMA_URL = "http://localhost:11434"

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
    return sorted(p for p in models_dir.glob("*.gguf") if not p.name.lower().startswith("mmproj"))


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


# --------------------------------------------------------------------------
# unified spec


@dataclass
class ManagedModelSpec:
    """A model the app starts and stops itself, so each is benchmarked alone
    with the whole GPU to itself."""
    name: str
    kind: str            # "llamacpp" | "ollama"
    ref: str             # gguf path (llamacpp) or ollama tag
    ngl: int = 999
    ctx: int = 8192


@contextmanager
def managed_endpoint(spec: ManagedModelSpec, llama_binary: Path | None = None, log_dir: Path | None = None):
    """Brings up exactly one model, yields (base_url, model_id), and tears it
    down again — so the next model starts from a clean GPU."""
    if spec.kind == "llamacpp":
        if llama_binary is None:
            raise RuntimeError("no llama-server binary found (looked under llama-cpp-bin/)")
        log_path = Path(log_dir) / f"{Path(spec.ref).stem}.server.log" if log_dir else None
        server = LlamaServer(
            binary=Path(llama_binary), model_path=Path(spec.ref), port=free_port(),
            ngl=spec.ngl, ctx=spec.ctx, log_path=log_path,
        )
        server.start()
        try:
            yield server.base_url, str(spec.ref)
        finally:
            server.stop()
    elif spec.kind == "ollama":
        ollama_unload_all()          # start from an empty GPU
        try:
            yield f"{OLLAMA_URL}/v1", spec.ref
        finally:
            ollama_unload(spec.ref)
    else:
        raise ValueError(f"unknown backend kind: {spec.kind!r}")
