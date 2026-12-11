import io
from unittest.mock import MagicMock, patch

import pytest
import requests

from llm_bench.llm_runner import stream_completion
from llm_bench.models import ModelConfig


def test_stream_completion_raises_on_non_stream_error_body():
    """Reproduces the bug where a backend crash returns a plain JSON error
    body with HTTP 200 instead of an SSE stream (seen with Ollama when its
    internal llama-server process dies mid-request) — previously this was
    silently swallowed as zero token events instead of a visible error."""
    fake_response = MagicMock()
    fake_response.ok = True
    fake_response.headers = {"content-type": "application/json"}
    fake_response.text = '{"error": {"message": "llama-server process has terminated"}}'

    with patch("llm_bench.llm_runner.requests.post", return_value=fake_response):
        with pytest.raises(RuntimeError, match="llama-server process has terminated"):
            stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)


def test_stream_completion_raises_with_body_on_http_error():
    """The Ollama crash sometimes surfaces as a real HTTP 500 instead of a
    200-with-error-body — the error message (with the actual backend crash
    detail) must survive, not collapse to a generic 'raise_for_status'
    string that loses the response body."""
    fake_response = MagicMock()
    fake_response.ok = False
    fake_response.status_code = 500
    fake_response.text = '{"error": {"message": "llama-server process has terminated: GGML_ASSERT"}}'

    with patch("llm_bench.llm_runner.requests.post", return_value=fake_response):
        with pytest.raises(RuntimeError, match="GGML_ASSERT"):
            stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)


def test_stream_completion_counts_reasoning_tokens():
    """Reasoning models (qwen3.8) stream thinking tokens as
    `delta.reasoning_content`, not `delta.content`. Those are real generated
    tokens burning GPU time, so they must count toward throughput —
    otherwise a thinking model reports 0 tok/s with no error at all."""
    fake_response = MagicMock()
    fake_response.ok = True
    fake_response.headers = {"content-type": "text/event-stream"}
    fake_response.iter_lines.return_value = iter([
        'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"We"}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":" need"}}]}',
        'data: {"choices":[{"delta":{"content":"Once"}}]}',
        "data: [DONE]",
    ])

    with patch("llm_bench.llm_runner.requests.post", return_value=fake_response):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)

    assert len(events) == 3, "2 reasoning + 1 content token expected"
    assert [e["kind"] for e in events] == ["reasoning", "reasoning", "content"]
    assert [e["chars"] for e in events] == [2, 5, 4]


def test_stream_completion_accepts_real_event_stream():
    fake_response = MagicMock()
    fake_response.ok = True
    fake_response.headers = {"content-type": "text/event-stream"}
    fake_response.iter_lines.return_value = iter(
        [
            'data: {"choices":[{"delta":{"content":"Hi"}}]}',
            "data: [DONE]",
        ]
    )

    with patch("llm_bench.llm_runner.requests.post", return_value=fake_response):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)

    assert len(events) == 1
    assert events[0]["chars"] == 2


def _fake_stream(lines):
    fake_response = MagicMock()
    fake_response.ok = True
    fake_response.headers = {"content-type": "text/event-stream"}
    fake_response.iter_lines.return_value = iter(lines)
    return fake_response


def test_stream_completion_keeps_streamed_text():
    """The GUI shows the answer (or the reasoning so far), so each event
    must carry its text, not only its length."""
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Think"}}]}',
        'data: {"choices":[{"delta":{"content":"Answer"}}]}',
        "data: [DONE]",
    ]
    with patch("llm_bench.llm_runner.requests.post", return_value=_fake_stream(lines)):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)
    assert [e["text"] for e in events] == ["Think", "Answer"]


def test_stream_completion_accepts_reasoning_field():
    """Some OpenAI-compatible servers name the thinking delta `reasoning`
    instead of `reasoning_content`; dropping it hides the whole thought."""
    lines = ['data: {"choices":[{"delta":{"reasoning":"Hmm"}}]}', "data: [DONE]"]
    with patch("llm_bench.llm_runner.requests.post", return_value=_fake_stream(lines)):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)
    assert [(e["kind"], e["text"]) for e in events] == [("reasoning", "Hmm")]


def _real_sse_response(body: bytes) -> requests.Response:
    """A genuine requests.Response, so its own charset handling is exercised:
    a text/* type without charset makes requests assume ISO-8859-1."""
    response = requests.Response()
    response.status_code = 200
    response.headers["content-type"] = "text/event-stream"
    response.encoding = requests.utils.get_encoding_from_headers(response.headers)
    response.raw = io.BytesIO(body)
    return response


def test_stream_completion_decodes_utf8_without_charset_header():
    """Ollama sends `text/event-stream` with no charset. Decoding it as
    Latin-1 turns U+2011 (non-breaking hyphen) into 'â\\x80\\x91' mojibake."""
    text = "co‑rotating — θ ✓"
    body = ('data: {"choices":[{"delta":{"content":"%s"}}]}\n\ndata: [DONE]\n\n' % text).encode("utf-8")
    with patch("llm_bench.llm_runner.requests.post", return_value=_real_sse_response(body)):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)
    assert [e["text"] for e in events] == [text]


def _sse_response(lines):
    response = MagicMock()
    response.ok = True
    response.headers = {"content-type": "text/event-stream"}
    response.iter_lines.return_value = iter(lines)
    return response


def test_stream_completion_requests_low_reasoning_effort_by_default():
    """Reasoning models (Qwen, Gemma 4) must think, but only at low effort —
    both llama-server and Ollama read the OpenAI `reasoning_effort` field."""
    with patch("llm_bench.llm_runner.requests.post", return_value=_sse_response(["data: [DONE]"])) as post:
        stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)

    assert post.call_args.kwargs["json"]["reasoning_effort"] == "low"


def test_stream_completion_retries_without_effort_for_non_thinking_models():
    """Ollama rejects reasoning_effort on models without thinking
    (`"gemma3:4b" does not support thinking`) — those must still run."""
    rejected = MagicMock()
    rejected.ok = False
    rejected.status_code = 400
    rejected.text = '{"error": {"message": "\\"gemma3:4b\\" does not support thinking"}}'
    ok = _sse_response(['data: {"choices":[{"delta":{"content":"Hi"}}]}', "data: [DONE]"])

    with patch("llm_bench.llm_runner.requests.post", side_effect=[rejected, ok]) as post:
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=5)

    assert len(events) == 1
    assert "reasoning_effort" not in post.call_args_list[1].kwargs["json"]


def test_stream_completion_without_duration_reads_until_done():
    """duration_s=None means 'run until the final answer' — no time cutoff."""
    lines = ['data: {"choices":[{"delta":{"content":"a"}}]}'] * 3 + ["data: [DONE]"]
    with patch("llm_bench.llm_runner.requests.post", return_value=_sse_response(lines)):
        events = stream_completion(ModelConfig(name="x", base_url="http://x", model="m"), duration_s=None)

    assert len(events) == 3


def test_stream_completion_reports_server_token_usage():
    """Ollama packs several tokens into some chunks, so the exact count comes
    from the final usage chunk (whose `choices` list is empty)."""
    lines = [
        'data: {"choices":[{"delta":{"content":"a"}}]}',
        'data: {"choices":[],"usage":{"completion_tokens":7}}',
        "data: [DONE]",
    ]
    usages = []
    with patch("llm_bench.llm_runner.requests.post", return_value=_sse_response(lines)) as post:
        events = stream_completion(
            ModelConfig(name="x", base_url="http://x", model="m"), duration_s=None, on_usage=usages.append
        )

    assert post.call_args.kwargs["json"]["stream_options"] == {"include_usage": True}
    assert len(events) == 1
    assert usages == [{"completion_tokens": 7}]


def test_stream_completion_reports_finish_reason():
    """finish_reason "length" means the context window filled up — the model
    was cut off mid-thought, not finished (qwen4 at ctx 8192)."""
    lines = [
        'data: {"choices":[{"delta":{"reasoning":"hm"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        "data: [DONE]",
    ]
    reasons = []
    with patch("llm_bench.llm_runner.requests.post", return_value=_sse_response(lines)):
        stream_completion(
            ModelConfig(name="x", base_url="http://x", model="m"), duration_s=None, on_finish=reasons.append
        )

    assert reasons == ["length"]
