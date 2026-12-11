from llm_bench.analysis import assign_color, gpu_samples_to_df, token_events_to_df
from llm_bench.gpu_monitor import parse_nvidia_smi_csv


def test_parse_nvidia_smi_csv_basic():
    output = "0, 45, 8192, 24576, 60, 210.5, 65\n1, 10, 512, 24576, [N/A], 40.0, 40\n"
    samples = parse_nvidia_smi_csv(output)
    assert len(samples) == 2
    assert samples[0]["gpu_index"] == 0
    assert samples[0]["util_pct"] == 45.0
    assert round(samples[0]["mem_used_gb"], 2) == 8.0
    assert samples[1]["fan_pct"] is None


def test_parse_nvidia_smi_csv_empty():
    assert parse_nvidia_smi_csv("") == []


def test_token_events_to_df_buckets_and_rates():
    events = [{"t": 0.1, "chars": 4}, {"t": 0.9, "chars": 4}, {"t": 1.2, "chars": 4}]
    df = token_events_to_df(events, bucket_s=1.0)
    assert list(df["bucket"]) == [0.0, 1.0]
    assert df.iloc[0]["tokens"] == 2
    assert df.iloc[0]["tokens_per_s"] == 2.0
    assert df["cum_tokens"].iloc[-1] == 3


def test_token_events_to_df_empty():
    df = token_events_to_df([])
    assert df.empty


def test_gpu_samples_to_df_empty_has_columns():
    df = gpu_samples_to_df([])
    assert df.empty
    assert "util_pct" in df.columns


def test_assign_color_stable_and_distinct():
    colors = {}
    first = assign_color(colors, "gemma4:e4b")
    second = assign_color(colors, "qwen3.8-27b")
    assert assign_color(colors, "gemma4:e4b") == first
    assert first != second


def test_assign_color_wraps_palette():
    colors = {}
    palette = ["red", "blue"]
    assert assign_color(colors, "a", palette) == "red"
    assert assign_color(colors, "b", palette) == "blue"
    assert assign_color(colors, "c", palette) == "red"


def test_transcript_splits_reasoning_from_answer():
    from llm_bench.analysis import transcript

    events = [
        {"kind": "reasoning", "text": "Let "},
        {"kind": "reasoning", "text": "me think."},
        {"kind": "content", "text": "It is "},
        {"kind": "content", "text": "21978."},
    ]
    assert transcript(events) == ("Let me think.", "It is 21978.")


def test_transcript_tolerates_events_without_text():
    """Result files saved before text was recorded have no `text` key."""
    from llm_bench.analysis import transcript

    assert transcript([{"kind": "content", "chars": 3}]) == ("", "")


def test_answer_footer_splits_thinking_and_answer_tokens():
    from llm_bench.analysis import answer_footer

    events = [{"kind": "reasoning"}] * 3 + [{"kind": "content"}]
    footer = answer_footer(events, elapsed_s=None)

    assert "Thinking: 3 tokens (75%)" in footer
    assert "Answer: 1 tokens (25%)" in footer
    assert "Time elapsed" not in footer


def test_answer_footer_adds_elapsed_time_when_given():
    from llm_bench.analysis import answer_footer

    footer = answer_footer([{"kind": "content"}], elapsed_s=42.31)

    assert "Thinking: 0 tokens (0%)" in footer
    assert "Time elapsed: 42.3 s" in footer


def test_answer_footer_uses_exact_server_total_split_by_chunk_share():
    from llm_bench.analysis import answer_footer

    events = [{"kind": "reasoning"}] * 3 + [{"kind": "content"}]
    footer = answer_footer(events, elapsed_s=None, usage={"completion_tokens": 400})

    assert "Thinking: ~300 tokens (75%)" in footer
    assert "Answer: ~100 tokens (25%)" in footer


def test_answer_footer_prefers_reported_reasoning_tokens():
    from llm_bench.analysis import answer_footer

    usage = {"completion_tokens": 400, "completion_tokens_details": {"reasoning_tokens": 100}}
    footer = answer_footer([{"kind": "content"}], elapsed_s=None, usage=usage)

    assert "Thinking: 100 tokens (25%)" in footer
    assert "Answer: 300 tokens (75%)" in footer
