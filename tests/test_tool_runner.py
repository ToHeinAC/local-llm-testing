import json

import pytest

from llm_bench import tool_runner
from llm_bench.tool_challenges import CHALLENGES
from llm_bench.hardware import short_hardware
from llm_bench.tool_plots import config_pivot, results_df, results_matrix, solved_bars, summary_df, time_bars, token_bars
from llm_bench.tool_runner import (
    ChallengeResult,
    ToolBenchRun,
    ToolBenchSettings,
    ToolBenchSession,
    ToolChatClient,
    RunConfig,
    latest_runs,
    latest_runs_by_config,
    series_names,
    load_sessions,
    parse_arguments,
    run_challenge,
    set_session_important,
    split_reasoning,
)


class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code = status
        self.ok = status < 400
        self._body = body or {}
        self.text = text or json.dumps(self._body)

    def json(self):
        return self._body

    def close(self):
        pass


def test_parse_arguments_accepts_strings_objects_and_empty():
    assert parse_arguments('{"city": "Paris"}') == ({"city": "Paris"}, '{"city": "Paris"}')
    assert parse_arguments({"city": "Paris"})[0] == {"city": "Paris"}
    assert parse_arguments("")[0] == {}
    assert parse_arguments("{city: Paris")[0] is None      # invalid JSON
    assert parse_arguments("[1, 2]")[0] is None            # not an object


def test_split_reasoning_reads_both_backends_and_think_tags():
    assert split_reasoning({"content": "hi", "reasoning_content": "hmm"}) == ("hi", "hmm")
    assert split_reasoning({"content": "hi", "reasoning": "hmm"}) == ("hi", "hmm")
    assert split_reasoning({"content": "<think>hmm</think>\nhi"}) == ("hi", "hmm")
    assert split_reasoning({"content": None}) == ("", "")


def test_client_drops_reasoning_effort_once_rejected(monkeypatch):
    payloads = []
    replies = [FakeResponse(400, text='"gemma3:4b" does not support thinking'),
               FakeResponse(200, {"choices": []}), FakeResponse(200, {"choices": []})]

    def fake_post(url, headers, json, timeout):
        payloads.append(dict(json))
        return replies.pop(0)

    monkeypatch.setattr(tool_runner.requests, "post", fake_post)
    client = ToolChatClient("http://x/v1", "m", ToolBenchSettings())
    client.complete([], [], 10)
    client.complete([], [], 10)
    assert "reasoning_effort" in payloads[0]
    assert "reasoning_effort" not in payloads[1] and "reasoning_effort" not in payloads[2]
    assert payloads[1]["tools"] == [] and payloads[1]["stream"] is False


def test_client_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(tool_runner.requests, "post",
                        lambda *a, **k: FakeResponse(500, {"error": {"message": "boom"}}))
    with pytest.raises(RuntimeError, match="boom"):
        ToolChatClient("http://x/v1", "m", ToolBenchSettings(reasoning_effort=None)).complete([], [], 10)


class LoopingClient:
    """Calls the same tool forever."""

    def complete(self, messages, tools, timeout_s):
        call = {"id": "c", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}


def test_step_limit_ends_a_looping_model():
    result = run_challenge(LoopingClient(), CHALLENGES[0])
    assert result.status == "failed"
    assert result.steps == CHALLENGES[0].max_steps
    assert "step limit" in result.error


def test_tool_results_are_fed_back_with_matching_ids():
    seen = []

    class Client:
        def complete(self, messages, tools, timeout_s):
            seen.append(list(messages))
            if len(seen) == 1:
                call = {"id": "abc", "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
                return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}
            return {"choices": [{"message": {"content": "17 °C"}}]}

    result = run_challenge(Client(), CHALLENGES[0])
    assert result.passed
    tool_msg = seen[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "abc"
    assert json.loads(tool_msg["content"])["temperature_c"] == 17
    assert seen[1][-2]["tool_calls"][0]["id"] == "abc"


def test_invalid_json_arguments_are_answered_with_an_error():
    class Client:
        calls = 0

        def complete(self, messages, tools, timeout_s):
            Client.calls += 1
            if Client.calls == 1:
                call = {"id": "x", "type": "function", "function": {"name": "get_weather", "arguments": "{city"}}
                return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}
            return {"choices": [{"message": {"content": "sorry"}}]}

    result = run_challenge(Client(), CHALLENGES[0])
    call = result.trace[-2]["tool_calls"][0]
    assert call["failed"] and call["arguments"] is None
    assert not result.passed


def test_text_tool_call_is_flagged():
    class Client:
        def complete(self, messages, tools, timeout_s):
            return {"choices": [{"message": {"content": '<tool_call>{"name": "get_weather"}</tool_call>'}}]}

    result = run_challenge(Client(), CHALLENGES[0])
    assert "written as text" in result.trace[-1]["note"]


def _result(number, status="passed", elapsed=3.0):
    return ChallengeResult(challenge_id=CHALLENGES[number - 1].id, number=number, title=CHALLENGES[number - 1].title,
                           status=status, checks=[{"label": "x", "ok": status == "passed", "detail": ""}],
                           elapsed_s=elapsed, steps=2, tool_calls=1, completion_tokens=50, trace=[])


def _step(tokens, reasoning="", content="", reported=None, args=None):
    calls = [{"name": "f", "raw_arguments": args}] if args else []
    step = {"role": "assistant", "reasoning": reasoning, "content": content, "tool_calls": calls,
            "completion_tokens": tokens}
    if reported is not None:
        step["reasoning_tokens"] = reported
    return step


def test_token_split_uses_reported_counts_else_text_share():
    result = _result(1)
    result.trace = [
        {"role": "user", "content": "hi"},
        _step(100, reasoning="r" * 30, content="", reported=70),          # exact: 70 / 30
        _step(40, reasoning="r" * 30, args="a" * 9 + "b"),                 # name "f" + 10 chars: 30/11 share
        _step(None, reasoning="lost"),                                     # no usage: ignored
        _step(10, content="done"),                                         # no thinking
    ]
    assert result.token_split == (70 + 29, 30 + 11 + 10)


def test_run_save_and_load_round_trip(tmp_path):
    run = ToolBenchRun(model_name="LiquidAI/lfm:latest", started_at=1_800_000_000, settings={"time_scale": 1.0},
                       results=[_result(1), _result(2, "timeout")])
    path = run.save(tmp_path)
    assert path.name.startswith("toolbench_") and "/" not in path.name
    again = ToolBenchRun.from_dict(json.loads(path.read_text()))
    assert again.solved == 1 and again.results[1].status == "timeout"
    assert again.total_s == pytest.approx(6.0)


def test_old_run_files_without_tags_still_load(tmp_path):
    data = json.loads(json.dumps(tool_runner.asdict(ToolBenchRun("m", 0, {}, [_result(1)]))))
    del data["important"], data["session_id"]
    assert ToolBenchRun.from_dict(data).important is False


def _session_with(tmp_path, important, label="", started=1_800_000_000.0):
    session = ToolBenchSession(session_id=f"s{int(started)}", started_at=started, important=important, label=label)
    run = ToolBenchRun("gemma", started, {}, [_result(1), _result(2, "failed", 9.5)],
                       session_id=session.session_id, important=important)
    run.save(tmp_path)
    session.add_run(run)
    return session.save(tmp_path), session


def test_session_summarizes_each_model(tmp_path):
    path, _ = _session_with(tmp_path, important=True, label="baseline")
    loaded = json.loads(path.read_text())
    assert path.name.startswith("toolsession_")
    assert loaded["important"] is True and loaded["label"] == "baseline"
    (model,) = loaded["models"]
    assert model["solved"] == 1 and model["run"] == 2 and model["total_s"] == 12.5
    assert [c["status"] for c in model["challenges"]] == ["passed", "failed"]
    assert (tmp_path / model["detail_file"]).exists()


def test_only_important_sessions_are_listed(tmp_path):
    _session_with(tmp_path, important=False, started=1_800_000_000.0)
    _session_with(tmp_path, important=True, started=1_800_000_100.0)
    _session_with(tmp_path, important=True, started=1_800_000_200.0)
    (tmp_path / "toolsession_broken.json").write_text("{not json")
    listed = load_sessions(tmp_path)
    assert [s.started_at for _, s in listed] == [1_800_000_200.0, 1_800_000_100.0]   # newest first
    assert len(load_sessions(tmp_path, important_only=False)) == 3


def test_latest_runs_keeps_newest_run_with_results_per_model(tmp_path):
    ToolBenchRun("gemma", 100, {"reasoning_effort": "low"}, [_result(1)]).save(tmp_path)
    ToolBenchRun("gemma", 200, {"reasoning_effort": "high"}, [_result(1, "failed")]).save(tmp_path)
    ToolBenchRun("gemma", 300, {}, [], error="could not load").save(tmp_path)    # no results: skipped
    ToolBenchRun("qwen", 150, {}, [_result(1)]).save(tmp_path)
    (tmp_path / "toolbench_broken_1.json").write_text("{not json")
    latest = latest_runs(tmp_path)
    assert sorted(latest) == ["gemma", "qwen"]
    assert latest["gemma"].started_at == 200 and latest["gemma"].settings["reasoning_effort"] == "high"


def test_tagging_a_session_retags_its_detail_files(tmp_path):
    path, session = _session_with(tmp_path, important=False)
    assert not load_sessions(tmp_path)
    set_session_important(path, True)
    assert len(load_sessions(tmp_path)) == 1
    detail = json.loads((tmp_path / session.models[0]["detail_file"]).read_text())
    assert detail["important"] is True
    runs = load_sessions(tmp_path)[0][1].load_runs(tmp_path)
    assert runs["gemma"].important and runs["gemma"].solved == 1


def test_dashboard_tables_and_figures_build():
    runs = {
        "small": ToolBenchRun("small", 0, {}, [_result(1), _result(2, "failed"), _result(3, "error")]),
        "big": ToolBenchRun("big", 0, {}, [_result(n) for n in range(1, 13)] + [_result(13, "timeout")]),
    }
    summary = summary_df(runs).set_index("model")
    assert summary.loc["big", "solved"] == 12 and summary.loc["small", "errors"] == 1
    assert len(results_df(runs)) == 16
    assert {"thinking_tokens", "answer_tokens"} <= set(results_df(runs).columns)
    assert {"thinking_tokens", "answer_tokens", "thinking_share"} <= set(summary_df(runs).columns)
    colors = {"small": "#4C78A8", "big": "#F58518"}
    for fig in (results_matrix(runs), solved_bars(runs, colors), time_bars(runs, colors), token_bars(runs)):
        assert fig.data


def test_suite_skips_a_model_that_fails_to_load(monkeypatch, tmp_path):
    import contextlib

    from llm_bench import servers
    from llm_bench.servers import ManagedModelSpec

    @contextlib.contextmanager
    def fake_endpoint(spec, **kwargs):
        yield "http://x/v1", spec.ref

    def failing_warmup(config, timeout):
        response = tool_runner.requests.Response()
        response.status_code = 500
        response._content = b'{"error": {"message": "unsupported tensor size overflows"}}'
        raise tool_runner.requests.HTTPError("500", response=response)

    monkeypatch.setattr(servers, "managed_endpoint", fake_endpoint)
    monkeypatch.setattr(tool_runner, "warmup_request", failing_warmup)
    monkeypatch.setattr(tool_runner, "_gpu_mem_used_gb", lambda: {})
    seen = []
    runs = tool_runner.run_tool_suite([ManagedModelSpec(name="m", kind="llamacpp", ref="m.gguf")],
                                      on_result=lambda name, r: seen.append(r), results_dir=tmp_path)
    assert not seen and runs[0].results == []
    assert "failed to load" in runs[0].error and "size overflows" in runs[0].error
    (session,) = [s for _, s in load_sessions(tmp_path, important_only=False)]
    assert session.models[0]["error"] == runs[0].error       # the failure is in the summary too


def test_suite_writes_a_tagged_session_summary(monkeypatch, tmp_path):
    import contextlib

    from llm_bench import servers
    from llm_bench.servers import ManagedModelSpec

    @contextlib.contextmanager
    def fake_endpoint(spec, **kwargs):
        yield "http://x/v1", spec.ref

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def complete(self, messages, tools, timeout_s):
            return {"choices": [{"message": {"content": "Canberra"}}]}

    monkeypatch.setattr(servers, "managed_endpoint", fake_endpoint)
    monkeypatch.setattr(tool_runner, "warmup_request", lambda config, timeout: None)
    monkeypatch.setattr(tool_runner, "probe_served_model", lambda config: None)
    monkeypatch.setattr(tool_runner, "ToolChatClient", Client)
    monkeypatch.setattr(tool_runner, "_gpu_mem_used_gb", lambda: {})
    session = ToolBenchSession.new(important=True, label="night run")
    specs = [ManagedModelSpec(name=n, kind="ollama", ref=n) for n in ("a", "b")]
    runs = tool_runner.run_tool_suite(specs, [CHALLENGES[2]], session=session, results_dir=tmp_path)

    (listed,) = [s for _, s in load_sessions(tmp_path)]
    assert listed.label == "night run" and listed.finished_at is not None
    assert [m["model_name"] for m in listed.models] == ["a", "b"]
    assert all(m["solved"] == 1 for m in listed.models)
    assert all(r.important and r.session_id == session.session_id for r in runs)
    assert listed.metadata["memory"]["type"] in ("unified", "dedicated", "cpu_only")
    assert all(r.metadata and r.metadata["recorded_at"] for r in runs)
    assert all(m["started_at"] for m in listed.models)
    assert set(listed.load_runs(tmp_path)) == {"a", "b"}


_GPU_A = {"hostname": "a", "gpus": [{"name": "RTX 4090"}], "memory": {"type": "dedicated"}}
_GPU_B = {"hostname": "b", "cpu": {"model": "Apple M3"}, "gpus": [{"name": "Apple M3"}], "memory": {"type": "unified"}}


def test_short_hardware_names_gpu_or_chip():
    assert short_hardware(_GPU_A) == "RTX 4090"
    assert short_hardware({**_GPU_A, "gpus": [{"name": "A6000"}] * 2}) == "2× A6000"
    assert short_hardware(_GPU_B) == "Apple M3"
    assert short_hardware(None) == "unknown hardware"


def test_latest_runs_by_config_keeps_newest_per_model_hardware_and_reasoning(tmp_path):
    ToolBenchRun("gemma", 100, {"reasoning_effort": "low"}, [_result(1)], metadata=_GPU_A).save(tmp_path)
    ToolBenchRun("gemma", 200, {"reasoning_effort": "low"}, [_result(1, "failed")], metadata=_GPU_A).save(tmp_path)
    ToolBenchRun("gemma", 150, {"reasoning_effort": "high"}, [_result(1)], metadata=_GPU_A).save(tmp_path)
    ToolBenchRun("gemma", 120, {}, [_result(1)], metadata=_GPU_B).save(tmp_path)
    ToolBenchRun("gemma", 300, {}, [], metadata=_GPU_B).save(tmp_path)          # no results: skipped
    runs = latest_runs_by_config(tmp_path)
    assert sorted(runs) == [RunConfig("gemma", "Apple M3", "off"), RunConfig("gemma", "RTX 4090", "high"),
                            RunConfig("gemma", "RTX 4090", "low")]
    assert runs[RunConfig("gemma", "RTX 4090", "low")].started_at == 200


def test_series_name_shows_only_dimensions_that_vary():
    a, b = RunConfig("gemma", "RTX 4090", "low"), RunConfig("gemma", "Apple M3", "low")
    assert series_names([a, b]) == {a: "gemma · RTX 4090", b: "gemma · Apple M3"}
    c = RunConfig("qwen", "RTX 4090", "high")
    assert series_names([a, c]) == {a: "gemma · reasoning low", c: "qwen · reasoning high"}
    assert series_names([a]) == {a: "gemma"}


def test_config_pivot_counts_solved_per_cell():
    runs = {RunConfig("gemma", "RTX 4090", "low"): ToolBenchRun("gemma", 0, {}, [_result(1), _result(2, "failed")]),
            RunConfig("gemma", "RTX 4090", "high"): ToolBenchRun("gemma", 0, {}, [_result(1), _result(2)]),
            RunConfig("qwen", "Apple M3", "low"): ToolBenchRun("qwen", 0, {}, [_result(1)])}
    table = config_pivot(runs, rows="model", columns="reasoning")
    assert table.loc["gemma", "low"] == "1/2" and table.loc["gemma", "high"] == "2/2"
    assert table.loc["qwen", "low"] == "1/1" and table.loc["qwen", "high"] == "—"
    assert list(table.columns) == ["low", "high"]                              # effort order, not alphabetical
    both = config_pivot(runs, rows="model", columns="hardware")
    assert both.loc["gemma", "RTX 4090"] == "3/4 (2 runs)"                     # cell merges two reasoning levels


def test_challenge_minimum_raises_max_tokens_but_never_lowers_it(monkeypatch):
    sent = []

    class Ok:
        ok = True

        def json(self):
            return {"choices": [{"message": {"content": "done"}}]}

    monkeypatch.setattr(tool_runner.requests, "post", lambda url, headers, json, timeout: sent.append(json) or Ok())
    for limit in (4096, 32768):
        client = ToolChatClient("http://x/v1", "m", ToolBenchSettings(max_tokens=limit))
        for number in (3, 21):
            tool_runner.run_challenge(client, CHALLENGES[number - 1])
    assert [p["max_tokens"] for p in sent] == [4096, 16384, 32768, 32768]


def test_suite_raises_context_only_when_a_challenge_needs_it(monkeypatch, tmp_path):
    from llm_bench import servers
    from llm_bench.servers import ManagedModelSpec

    seen = []

    def fake_endpoint(spec, **kwargs):
        seen.append(spec.ctx)
        raise RuntimeError("not started")

    monkeypatch.setattr(servers, "managed_endpoint", fake_endpoint)
    monkeypatch.setattr(tool_runner, "_gpu_mem_used_gb", lambda: {})
    for challenges in ([CHALLENGES[2]], [CHALLENGES[2], CHALLENGES[20]]):
        tool_runner.run_tool_suite([ManagedModelSpec(name="m", kind="llamacpp", ref="m.gguf", ctx=16384)],
                                   challenges, results_dir=tmp_path)
    assert seen == [16384, 32768]
