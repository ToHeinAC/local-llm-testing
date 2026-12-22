"""Runs the tool-calling challenges against OpenAI-compatible endpoints.

One challenge = one agent loop: send the conversation plus the tool schemas,
execute every tool call the model makes against the challenge's mock, feed
the results back, and repeat until the model answers in plain text (then the
next scripted follow-up, if any, is sent as the user). The loop stops at the
challenge's time budget or step limit, and the grader inspects the transcript
and the mock's final state.

Requests are not streamed: tool calls only become usable once complete, and
non-streamed responses parse identically on llama-server and Ollama.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, NamedTuple

import requests

from .hardware import hardware_summary, run_metadata, short_hardware
from .benchmark import RESULTS_DIR, _cleanup_warning, _gpu_mem_used_gb, _safe_filename, _wait_for_gpu_memory_baseline
from .llm_runner import _extract_error, _rejects_reasoning, probe_served_model, warmup_request
from .models import ModelConfig
from .tool_challenges import CHALLENGES, Challenge, Check, ToolCall, Transcript

FILE_PREFIX = "toolbench_"          # one per model: full traces
SESSION_PREFIX = "toolsession_"     # one per benchmark run: the summary the app lists
STATUSES = ("passed", "failed", "timeout", "error")


@dataclass
class ToolBenchSettings:
    temperature: float = 0.3
    max_tokens: int = 4096           # per model request (thinking + answer)
    time_scale: float = 1.0          # multiplies every challenge's time budget
    reasoning_effort: str | None = "low"
    seed: int = 42


@dataclass
class ChallengeResult:
    challenge_id: str
    number: int
    title: str
    status: str                      # passed | failed | timeout | error
    checks: list[dict]               # [{"label", "ok", "detail"}]
    elapsed_s: float
    steps: int                       # model requests made
    tool_calls: int
    completion_tokens: int
    trace: list[dict]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    @property
    def checks_passed(self) -> int:
        return sum(1 for c in self.checks if c["ok"])

    @property
    def token_split(self) -> tuple[int, int]:
        """(thinking, answer) completion tokens over all model requests."""
        thinking = answer = 0
        for step in self.trace:
            if step.get("role") == "assistant" and step.get("completion_tokens"):
                t, a = _step_token_split(step)
                thinking, answer = thinking + t, answer + a
        return thinking, answer


def _step_token_split(step: dict) -> tuple[int, int]:
    """Exact when the server reported reasoning tokens; otherwise the
    request's total split by the share of thinking text in what it wrote
    (answer text plus tool-call names and arguments)."""
    total = step["completion_tokens"]
    if step.get("reasoning_tokens") is not None:
        return step["reasoning_tokens"], total - step["reasoning_tokens"]
    thinking_chars = len(step.get("reasoning") or "")
    answer_chars = len(step.get("content") or "") + sum(
        len(c.get("name") or "") + len(c.get("raw_arguments") or "") for c in step.get("tool_calls") or [])
    if not thinking_chars + answer_chars:
        return 0, total
    thinking = round(total * thinking_chars / (thinking_chars + answer_chars))
    return thinking, total - thinking


@dataclass
class ToolBenchRun:
    model_name: str
    started_at: float
    settings: dict
    results: list[ChallengeResult] = field(default_factory=list)
    served_model: str | None = None
    gpu_placement: str | None = None
    error: str | None = None         # the model could not be started at all
    gpu_cleanup_warning: str | None = None
    session_id: str | None = None
    important: bool = False          # same tag as its session file
    metadata: dict | None = None     # date, machine, CPU, GPU(s), memory, backend versions (hardware.run_metadata)

    @property
    def solved(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def total_s(self) -> float:
        return sum(r.elapsed_s for r in self.results)

    @property
    def filename(self) -> str:
        return f"{FILE_PREFIX}{_safe_filename(self.model_name)}_{int(self.started_at)}.json"

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / self.filename
        path.write_text(json.dumps(asdict(self), indent=2, default=str))
        return path

    @classmethod
    def from_dict(cls, data: dict) -> ToolBenchRun:
        results = [ChallengeResult(**r) for r in data.get("results", [])]
        return cls(**{**data, "results": results})


@dataclass
class ToolBenchSession:
    """One click of "Run": its settings and a per-model summary, written as
    toolsession_<id>.json. Only sessions tagged important are offered in the
    app; the others are kept on disk all the same."""
    session_id: str
    started_at: float
    important: bool = False
    label: str = ""
    finished_at: float | None = None
    settings: dict = field(default_factory=dict)
    challenge_ids: list[str] = field(default_factory=list)
    models: list[dict] = field(default_factory=list)   # see summarize_run
    metadata: dict = field(default_factory=dict)       # date and hardware, see hardware.run_metadata

    @property
    def hardware(self) -> str:
        return hardware_summary(self.metadata)

    @classmethod
    def new(cls, important: bool = False, label: str = "", settings: dict | None = None,
            challenge_ids: list[str] | None = None) -> ToolBenchSession:
        now = time.time()
        return cls(session_id=datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S"), started_at=now,
                   important=important, label=label.strip(), settings=settings or {},
                   challenge_ids=challenge_ids or [])

    @property
    def filename(self) -> str:
        return f"{SESSION_PREFIX}{self.session_id}.json"

    @property
    def solved_summary(self) -> str:
        return ", ".join(f"{m['model_name']} {m['solved']}/{m['run']}" for m in self.models)

    def add_run(self, run: ToolBenchRun) -> None:
        self.models = [m for m in self.models if m["model_name"] != run.model_name] + [summarize_run(run)]

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / self.filename
        path.write_text(json.dumps(asdict(self), indent=2, default=str))
        return path

    def load_runs(self, results_dir: Path = RESULTS_DIR) -> dict[str, ToolBenchRun]:
        """The full per-model results (traces included) this session points to."""
        runs = {}
        for model in self.models:
            path = Path(results_dir) / model["detail_file"]
            try:
                runs[model["model_name"]] = ToolBenchRun.from_dict(json.loads(path.read_text()))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return runs

    @classmethod
    def from_dict(cls, data: dict) -> ToolBenchSession:
        return cls(**data)


def summarize_run(run: ToolBenchRun) -> dict:
    """What a session file keeps per model: enough to read the results
    without opening the (large) detail file."""
    return {
        "model_name": run.model_name,
        "detail_file": run.filename,
        "started_at": (run.metadata or {}).get("recorded_at"),
        "backend": run.gpu_placement,
        "solved": run.solved,
        "run": len(run.results),
        "total_s": round(run.total_s, 1),
        "error": run.error,
        "challenges": [
            {"number": r.number, "title": r.title, "status": r.status, "elapsed_s": r.elapsed_s,
             "checks_passed": r.checks_passed, "checks_total": len(r.checks)}
            for r in sorted(run.results, key=lambda r: r.number)
        ],
    }


def load_sessions(results_dir: Path = RESULTS_DIR, important_only: bool = True) -> list[tuple[Path, ToolBenchSession]]:
    """Session summaries, newest first. Unreadable files are skipped."""
    sessions = []
    for path in Path(results_dir).glob(f"{SESSION_PREFIX}*.json"):
        try:
            session = ToolBenchSession.from_dict(json.loads(path.read_text()))
        except (ValueError, TypeError, KeyError):
            continue
        if session.important or not important_only:
            sessions.append((path, session))
    return sorted(sessions, key=lambda item: item[1].started_at, reverse=True)


def latest_runs(results_dir: Path = RESULTS_DIR) -> dict[str, ToolBenchRun]:
    """The newest run with results for every model on disk, from any session
    (tagged important or not). Unreadable files are skipped."""
    latest: dict[str, ToolBenchRun] = {}
    for path in Path(results_dir).glob(f"{FILE_PREFIX}*.json"):
        try:
            run = ToolBenchRun.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        current = latest.get(run.model_name)
        if run.results and (current is None or run.started_at > current.started_at):
            latest[run.model_name] = run
    return dict(sorted(latest.items()))


REASONING_ORDER = ["off", "low", "medium", "high"]
DIMENSIONS = ("model", "hardware", "reasoning")


class RunConfig(NamedTuple):
    """The three dimensions a run is compared along."""
    model: str
    hardware: str
    reasoning: str

    @classmethod
    def of(cls, run: ToolBenchRun) -> RunConfig:
        return cls(run.model_name, short_hardware(run.metadata), run.settings.get("reasoning_effort") or "off")


def _reasoning_rank(level: str) -> int:
    return REASONING_ORDER.index(level) if level in REASONING_ORDER else len(REASONING_ORDER)


def sort_values(dimension: str, values) -> list[str]:
    """Distinct values of one dimension, reasoning in effort order, the rest alphabetical."""
    key = _reasoning_rank if dimension == "reasoning" else str.lower
    return sorted(set(values), key=key)


def latest_runs_by_config(results_dir: Path = RESULTS_DIR) -> dict[RunConfig, ToolBenchRun]:
    """The newest run with results for every model × hardware × reasoning
    combination on disk, from any session. Unreadable files are skipped."""
    latest: dict[RunConfig, ToolBenchRun] = {}
    for path in Path(results_dir).glob(f"{FILE_PREFIX}*.json"):
        try:
            run = ToolBenchRun.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        key = RunConfig.of(run)
        if run.results and (key not in latest or run.started_at > latest[key].started_at):
            latest[key] = run
    return dict(sorted(latest.items(), key=lambda kv: (kv[0].model.lower(), kv[0].hardware.lower(),
                                                       _reasoning_rank(kv[0].reasoning))))


def series_names(configs: list[RunConfig]) -> dict[RunConfig, str]:
    """A chart label per config: the model, plus only those other dimensions
    that differ within the selection."""
    varying = [d for d in DIMENSIONS[1:] if len({getattr(c, d) for c in configs}) > 1]
    names = {}
    for c in configs:
        parts = [c.model] + [c.hardware if d == "hardware" else f"reasoning {c.reasoning}" for d in varying]
        names[c] = " · ".join(parts)
    return names


def set_session_important(path: Path, important: bool) -> ToolBenchSession:
    """Re-tags a session file and every per-model file it lists."""
    path = Path(path)
    session = ToolBenchSession.from_dict(json.loads(path.read_text()))
    session.important = important
    path.write_text(json.dumps(asdict(session), indent=2, default=str))
    for model in session.models:
        detail = path.parent / model["detail_file"]
        try:
            data = json.loads(detail.read_text())
        except (OSError, ValueError):
            continue
        data["important"] = important
        detail.write_text(json.dumps(data, indent=2, default=str))
    return session


# --------------------------------------------------------------------------
# one request


class ToolChatClient:
    """Non-streamed /chat/completions with tools."""

    def __init__(self, base_url: str, model: str, settings: ToolBenchSettings, api_key: str = "") -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.settings = settings
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.send_reasoning = settings.reasoning_effort is not None

    def complete(self, messages: list[dict], tools: list[dict], timeout_s: float, min_max_tokens: int = 0) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": True,     # llama-server defaults to one call per turn
            "stream": False,
            "temperature": self.settings.temperature,
            "max_tokens": max(self.settings.max_tokens, min_max_tokens),
            "seed": self.settings.seed,
        }
        if self.send_reasoning:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        timeout = (5, max(timeout_s, 1.0))
        response = requests.post(self.url, headers=self.headers, json=payload, timeout=timeout)
        if not response.ok and self.send_reasoning and _rejects_reasoning(response):
            response.close()
            self.send_reasoning = False      # this model can't think; stop asking
            payload.pop("reasoning_effort")
            response = requests.post(self.url, headers=self.headers, json=payload, timeout=timeout)
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {_extract_error(response)}")
        return response.json()


_THINK = re.compile(r"<think>(.*?)(</think>|$)", re.DOTALL)
_TEXT_TOOL_CALL = re.compile(r"<tool_call>|<\|tool_call|\"(name|function)\"\s*:\s*\"", re.IGNORECASE)


def split_reasoning(message: dict) -> tuple[str, str]:
    """(content, reasoning). Servers put thinking in reasoning_content
    (llama-server) or reasoning (Ollama); some leave <think> tags in content."""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if "<think>" in content:
        reasoning += "".join(m.group(1) for m in _THINK.finditer(content))
        content = _THINK.sub("", content)
    return content.strip(), reasoning.strip()


def parse_arguments(raw: Any) -> tuple[dict | None, str]:
    """(args, raw as text). args is None when they are not a JSON object."""
    if isinstance(raw, dict):              # some servers send an object, not a string
        return raw, json.dumps(raw)
    text = raw if isinstance(raw, str) else ""
    if not text.strip():
        return {}, text
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None, text
    return (value, text) if isinstance(value, dict) else (None, text)


# --------------------------------------------------------------------------
# one challenge


def run_challenge(client: ToolChatClient, challenge: Challenge, time_scale: float = 1.0) -> ChallengeResult:
    env = challenge.env_factory()
    transcript = Transcript()
    messages: list[dict] = []
    trace: list[dict] = []
    if challenge.system:
        messages.append({"role": "system", "content": challenge.system})
        trace.append({"role": "system", "content": challenge.system})
    messages.append({"role": "user", "content": challenge.prompt})
    trace.append({"role": "user", "content": challenge.prompt, "phase": 0})

    followups = list(challenge.followups)
    budget_s = challenge.time_budget_s * time_scale
    limits = {"min_max_tokens": challenge.min_max_tokens} if challenge.min_max_tokens else {}
    phase, steps, tokens = 0, 0, 0
    status, error = "done", None
    start = time.monotonic()

    while True:
        remaining = budget_s - (time.monotonic() - start)
        if remaining <= 0:
            status, error = "timeout", f"time budget of {budget_s:.0f} s used up"
            break
        if steps >= challenge.max_steps:
            status, error = "failed", f"step limit of {challenge.max_steps} model requests reached"
            break
        steps += 1
        t0 = time.monotonic()
        try:
            data = client.complete(messages, challenge.tools, timeout_s=remaining, **limits)
        except requests.Timeout:
            status, error = "timeout", f"time budget of {budget_s:.0f} s used up during a request"
            break
        except Exception as exc:  # noqa: BLE001 - recorded on the result, never aborts the suite
            status, error = "error", str(exc)
            break

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        tokens += usage.get("completion_tokens") or 0
        content, reasoning = split_reasoning(message)
        raw_calls = message.get("tool_calls") or []
        step: dict[str, Any] = {
            "role": "assistant", "phase": phase, "content": content, "reasoning": reasoning,
            "tool_calls": [], "t_s": round(t0 - start, 2), "elapsed_s": round(time.monotonic() - t0, 2),
            "finish_reason": choice.get("finish_reason"), "completion_tokens": usage.get("completion_tokens"),
        }
        reported = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reported is not None:
            step["reasoning_tokens"] = reported
        trace.append(step)

        if not raw_calls:
            if _TEXT_TOOL_CALL.search(content):
                step["note"] = "Looks like a tool call written as text — the server did not parse it as one."
            transcript.answers.append(content)
            messages.append({"role": "assistant", "content": content})
            if followups:
                phase += 1
                text = followups.pop(0)
                messages.append({"role": "user", "content": text})
                trace.append({"role": "user", "content": text, "phase": phase})
                continue
            break

        assistant_message: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": []}
        tool_messages = []
        for i, raw_call in enumerate(raw_calls):
            function = raw_call.get("function") or {}
            name = function.get("name") or ""
            args, raw_text = parse_arguments(function.get("arguments"))
            call_id = raw_call.get("id") or f"call_{steps}_{i}"
            if args is None:
                result: Any = {"error": "Arguments are not a valid JSON object."}
            else:
                result = env.dispatch(name, args)
            failed = isinstance(result, dict) and "error" in result
            transcript.calls.append(ToolCall(name, args, raw_text, phase, result, failed))
            step["tool_calls"].append({"id": call_id, "name": name, "arguments": args, "raw_arguments": raw_text,
                                       "result": result, "failed": failed})
            assistant_message["tool_calls"].append(
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw_text or "{}"}})
            tool_messages.append({"role": "tool", "tool_call_id": call_id, "name": name,
                                  "content": json.dumps(result)})
        messages.append(assistant_message)
        messages.extend(tool_messages)

    elapsed = time.monotonic() - start
    try:
        checks = challenge.grade(transcript, env)
    except Exception as exc:  # noqa: BLE001 - a grader crash is a failed run, not a crashed app
        checks = [Check("Grader ran", False, f"{type(exc).__name__}: {exc}")]
    all_ok = bool(checks) and all(c.ok for c in checks)
    final = "passed" if status == "done" and all_ok else ("failed" if status == "done" else status)
    return ChallengeResult(
        challenge_id=challenge.id, number=challenge.number, title=challenge.title, status=final,
        checks=[asdict(c) for c in checks], elapsed_s=round(elapsed, 2), steps=steps,
        tool_calls=len(transcript.calls), completion_tokens=tokens, trace=trace, error=error,
    )


def run_challenges(
    client: ToolChatClient,
    challenges: list[Challenge] = CHALLENGES,
    time_scale: float = 1.0,
    on_result: Callable[[ChallengeResult], None] | None = None,
    on_start: Callable[[Challenge], None] | None = None,
) -> list[ChallengeResult]:
    results = []
    for challenge in challenges:
        if on_start:
            on_start(challenge)
        result = run_challenge(client, challenge, time_scale)
        results.append(result)
        if on_result:
            on_result(result)
    return results


# --------------------------------------------------------------------------
# a suite of managed models


def run_tool_suite(
    specs: list,
    challenges: list[Challenge] = CHALLENGES,
    settings: ToolBenchSettings | None = None,
    llama_binary: Path | None = None,
    log_dir: Path | None = None,
    clear_timeout_s: float = 60.0,
    on_status: Callable[[str], None] | None = None,
    on_result: Callable[[str, ChallengeResult], None] | None = None,
    on_start: Callable[[str, Challenge], None] | None = None,
    session: ToolBenchSession | None = None,
    results_dir: Path = RESULTS_DIR,
) -> list[ToolBenchRun]:
    """Starts each model alone (like the throughput benchmark), runs every
    challenge against it, stops it, and waits for the GPU to clear. Model
    load time is excluded: a warm-up request precedes the first challenge.

    Each model's results are saved as they complete, and the session summary
    is rewritten after every model, so an interrupted suite still leaves one."""
    from .servers import managed_endpoint, ollama_unload_all

    settings = settings or ToolBenchSettings()
    min_ctx = max((c.min_ctx for c in challenges), default=0)
    specs = [replace(s, ctx=max(s.ctx, min_ctx)) for s in specs]
    if session is None:
        session = ToolBenchSession.new(settings=asdict(settings), challenge_ids=[c.id for c in challenges])
    if not session.metadata:
        session.metadata = run_metadata(llama_binary)
    session.save(results_dir)
    runs = []
    if any(getattr(spec, "kind", None) == "ollama" for spec in specs):
        ollama_unload_all()
    baseline = _gpu_mem_used_gb()

    def status(message: str) -> None:
        if on_status:
            on_status(message)

    for i, spec in enumerate(specs):
        run = ToolBenchRun(model_name=spec.name, started_at=time.time(), settings=asdict(settings),
                           session_id=session.session_id, important=session.important,
                           metadata=run_metadata(llama_binary))
        try:
            status(f"Starting {spec.name}...")
            placement: list[str] = []
            with managed_endpoint(spec, llama_binary=llama_binary, log_dir=log_dir, on_status=on_status,
                                  on_placement=lambda p: placement.append(p.reason)) as (base_url, model_id):
                run.gpu_placement = placement[0] if placement else None
                config = ModelConfig(name=spec.name, base_url=base_url, model=model_id)
                status(f"{spec.name}: loading the model (warm-up, not timed)...")
                # A model the backend cannot load (e.g. a GGUF newer than the
                # server) would otherwise "fail" all 15 challenges with HTTP 500s.
                try:
                    warmup_request(config, timeout=300)
                except requests.HTTPError as exc:
                    raise RuntimeError(f"the model failed to load: {_extract_error(exc.response)}") from exc
                run.served_model = probe_served_model(config)
                client = ToolChatClient(base_url, model_id, settings)

                def started(c: Challenge, name: str = spec.name) -> None:
                    status(f"{name}: challenge {c.label} (budget {c.time_budget_s * settings.time_scale:.0f} s)")
                    if on_start:
                        on_start(name, c)

                def finished(r: ChallengeResult, name: str = spec.name, run: ToolBenchRun = run) -> None:
                    run.results.append(r)
                    if on_result:
                        on_result(name, r)

                run_challenges(client, challenges, settings.time_scale, on_result=finished, on_start=started)
                status(f"Stopping {spec.name}...")
        except Exception as exc:  # noqa: BLE001 - reported per model, never aborts the suite
            run.error = str(exc)

        if i < len(specs) - 1:
            status(f"Waiting for GPU memory to clear after {spec.name}...")
            cleared, used = _wait_for_gpu_memory_baseline(baseline, timeout_s=clear_timeout_s)
            if not cleared:
                run.gpu_cleanup_warning = _cleanup_warning(used, baseline, clear_timeout_s)
            baseline = {g: min(b, used.get(g, b)) for g, b in baseline.items()}

        run.save(results_dir)
        runs.append(run)
        session.add_run(run)
        session.save(results_dir)
    session.finished_at = time.time()
    session.save(results_dir)
    return runs
