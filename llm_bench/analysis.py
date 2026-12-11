from __future__ import annotations

import pandas as pd

GPU_COLUMNS = ["t", "gpu_index", "util_pct", "mem_used_gb", "mem_total_gb", "fan_pct", "power_w", "temp_c"]
TOKEN_COLUMNS = ["bucket", "tokens", "chars", "tokens_per_s", "cum_tokens"]

DEFAULT_COLOR_PALETTE = [
    "#4C78A8", "#F58518", "#54A24B", "#B279A2",
    "#E45756", "#72B7B2", "#EECA3B", "#FF9DA6",
]


def reasoning_share(events: list[dict]) -> float:
    """Fraction of streamed tokens that were thinking tokens. 1.0 means the
    model spent the whole window reasoning and never reached its answer."""
    if not events:
        return 0.0
    reasoning = sum(1 for e in events if e.get("kind") == "reasoning")
    return reasoning / len(events)


def _token_split(events: list[dict], usage: dict | None) -> tuple[int, int, str]:
    """(thinking, answer, prefix). Exact when the server reports reasoning
    tokens; else the server's exact total split by the streamed-chunk share
    ("~"); else raw chunk counts (stream cut before usage arrived)."""
    chunks = len(events)
    thinking_chunks = sum(1 for e in events if e.get("kind") == "reasoning")
    total = (usage or {}).get("completion_tokens")
    if not total:
        return thinking_chunks, chunks - thinking_chunks, ""
    reported = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reported is not None:
        return reported, total - reported, ""
    thinking = round(total * thinking_chunks / chunks) if chunks else 0
    return thinking, total - thinking, "~"


def answer_footer(events: list[dict], elapsed_s: float | None, usage: dict | None = None) -> str:
    """Markdown line closing an answer: thinking vs answer tokens, plus the
    generation time when the model ran to completion."""
    thinking, answer, approx = _token_split(events, usage)
    total = (thinking + answer) or 1
    parts = [
        f"Thinking: {approx}{thinking:,} tokens ({thinking / total:.0%})",
        f"Answer: {approx}{answer:,} tokens ({answer / total:.0%})",
    ]
    if elapsed_s is not None:
        parts.append(f"Time elapsed: {elapsed_s:.1f} s")
    return "*" + " · ".join(parts) + "*"


def transcript(events: list[dict]) -> tuple[str, str]:
    """(reasoning, answer) text streamed so far, rebuilt from token events."""
    reasoning = "".join(e.get("text", "") for e in events if e.get("kind") == "reasoning")
    answer = "".join(e.get("text", "") for e in events if e.get("kind") == "content")
    return reasoning, answer


def assign_color(colors: dict[str, str], name: str, palette: list[str] = DEFAULT_COLOR_PALETTE) -> str:
    """Assigns `name` a stable color from `palette` on first sight, recorded
    into `colors` (mutated in place) so repeat calls and future benchmark
    runs in the same session reuse the same color per model name."""
    if name not in colors:
        colors[name] = palette[len(colors) % len(palette)]
    return colors[name]


def gpu_samples_to_df(samples: list[dict]) -> pd.DataFrame:
    if not samples:
        return pd.DataFrame(columns=GPU_COLUMNS)
    return pd.DataFrame(samples)


def token_events_to_df(events: list[dict], bucket_s: float = 1.0) -> pd.DataFrame:
    """Buckets token events into fixed-width time windows and computes
    per-bucket and cumulative throughput. "tokens" counts streamed chunks,
    an approximation of real token count."""
    if not events:
        return pd.DataFrame(columns=TOKEN_COLUMNS)
    df = pd.DataFrame(events)
    df["bucket"] = (df["t"] // bucket_s) * bucket_s
    per_bucket = df.groupby("bucket").agg(tokens=("chars", "size"), chars=("chars", "sum")).reset_index()
    per_bucket["tokens_per_s"] = per_bucket["tokens"] / bucket_s
    per_bucket["cum_tokens"] = per_bucket["tokens"].cumsum()
    return per_bucket
