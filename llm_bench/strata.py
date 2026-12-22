"""Strata backend: serves `.strata` packs with `strata serve`.

`strata install` writes one run config per pack. We never edit that file: each
start gets a temporary copy with our context size, port and GPU."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .placement import LlamaDevice, nvidia_devices
from .servers import _LIVE_SERVERS

CONFIG_DIR = Path.home() / ".local/share/strata/install"
COMPANION_SUFFIXES = ("-vision", "-dmtp5")   # picture reader and draft model, not models themselves


def discover_strata_packs(models_dir: Path) -> list[Path]:
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.glob("*.strata") if not p.stem.lower().endswith(COMPANION_SUFFIXES))


def find_strata() -> Path | None:
    default = Path.home() / ".local/bin/strata"
    found = shutil.which("strata") or (default if default.exists() else None)
    return Path(found) if found else None


def _arg(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def find_run_config(pack: Path, config_dir: Path = CONFIG_DIR) -> dict:
    """The run config `strata install` wrote for exactly this file."""
    pack = Path(pack).resolve()
    for path in sorted(Path(config_dir).glob("strata-*.json")):
        try:
            config = json.loads(path.read_text())
            model = _arg(config["args"], "--model")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if model and Path(model).resolve() == pack:
            return config
    raise RuntimeError(
        f"{pack.name} is not set up in Strata yet. Run `strata install` for it once "
        f"(see bind-models.md, section Strata)"
    )


def build_run_config(pack: Path, ctx: int, port: int, gpus: list[LlamaDevice],
                     config_dir: Path = CONFIG_DIR) -> tuple[dict, str]:
    """Our copy of the pack's config, and a sentence on where it will run.

    Strata uses a second card only when every expert fits in VRAM; its setup
    decides that and writes --peer-device. Otherwise the pack runs on one card
    plus RAM, and we pick the emptiest."""
    config = find_run_config(pack, config_dir)
    args = list(config["args"])
    if "--ctx" in args:
        args[args.index("--ctx") + 1] = str(ctx)
    else:
        args += ["--ctx", str(ctx)]
    config = {**config, "args": args, "port": port, "open_browser": False}
    if "--peer-device" in args:
        return config, "Strata: both GPUs, all experts in VRAM"
    if gpus:
        config["gpu"] = int(max(gpus, key=lambda g: g.free_gib).name)
    return config, f"Strata: GPU {config.get('gpu', 0)}, experts that do not fit in VRAM run from RAM"


@dataclass(eq=False)  # identity-hashed so instances can live in _LIVE_SERVERS
class StrataServer:
    binary: Path
    pack: Path
    port: int
    ctx: int = 8192
    log_path: Path | None = None
    config_dir: Path = CONFIG_DIR
    placement_reason: str = ""
    _proc: subprocess.Popen | None = field(default=None, repr=False)
    _log_file: object = field(default=None, repr=False)
    _run_dir: str | None = field(default=None, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, ready_timeout_s: float = 600.0) -> None:
        config, self.placement_reason = build_run_config(
            self.pack, self.ctx, self.port, nvidia_devices(), self.config_dir)
        self._run_dir = tempfile.mkdtemp(prefix="llm-bench-strata-")
        profile = Path(self._run_dir) / "run.json"
        profile.write_text(json.dumps(config))
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "w")
        cmd = [str(self.binary), "serve", "--profile", str(profile),
               "--host", "127.0.0.1", "--port", str(self.port), "--offline"]
        _LIVE_SERVERS.add(self)
        try:
            self._proc = subprocess.Popen(cmd, stdout=self._log_file or subprocess.DEVNULL,
                                          stderr=subprocess.STDOUT)
            self._wait_ready(ready_timeout_s)
        except Exception:
            self.stop()
            raise

    def _is_ready(self) -> bool:
        try:
            response = requests.get(f"http://127.0.0.1:{self.port}/health", timeout=2)
            return response.ok and bool(response.json().get("loaded"))
        except (requests.RequestException, ValueError):
            return False

    def _wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"strata exited with code {self._proc.returncode} while loading "
                                   f"{Path(self.pack).name}; see {self.log_path or 'its log'}")
            if self._is_ready():
                return
            time.sleep(1.0)
        raise TimeoutError(f"strata not ready within {timeout_s:.0f}s")

    def stop(self, timeout_s: float = 60.0) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()   # strata then shuts its engine process down itself
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._run_dir:
            shutil.rmtree(self._run_dir, ignore_errors=True)
            self._run_dir = None
        _LIVE_SERVERS.discard(self)
