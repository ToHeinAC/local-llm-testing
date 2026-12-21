"""Tables and figures for the tool-calling dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .hardware import hardware_summary
from .tool_challenges import CHALLENGES
from .tool_runner import RunConfig, ToolBenchRun, sort_values

# Reserved status colors, always paired with an icon and a label.
STATUS_STYLE = {
    "passed": {"color": "#0aac23", "icon": "✓", "label": "Solved", "ink": "#ffffff"},
    "failed": {"color": "#dc3c3d", "icon": "✗", "label": "Wrong", "ink": "#ffffff"},
    "timeout": {"color": "#fbb315", "icon": "⏱", "label": "Timed out", "ink": "#0b0b0b"},
    "error": {"color": "#f18a59", "icon": "!", "label": "Error", "ink": "#0b0b0b"},
}
_NOT_RUN = {"color": "rgba(128,128,128,0.15)", "icon": "·", "label": "Not run", "ink": "#888888"}

RESULT_COLUMNS = ["model", "number", "challenge", "status", "solved", "checks", "elapsed_s", "steps",
                  "tool_calls", "completion_tokens", "thinking_tokens", "answer_tokens", "error", "run_at", "hardware", "memory_type"]


def results_df(runs: dict[str, ToolBenchRun]) -> pd.DataFrame:
    """One row per (model, challenge) that was run."""
    rows = [
        {
            "model": name, "number": r.number, "challenge": f"#{r.number:02d} {r.title}", "status": r.status,
            "solved": r.passed, "checks": f"{r.checks_passed}/{len(r.checks)}", "elapsed_s": r.elapsed_s,
            "steps": r.steps, "tool_calls": r.tool_calls, "completion_tokens": r.completion_tokens,
            "thinking_tokens": r.token_split[0], "answer_tokens": r.token_split[1],
            "error": r.error or "",
            "run_at": (run.metadata or {}).get("recorded_at", ""),
            "hardware": hardware_summary(run.metadata) if run.metadata else "",
            "memory_type": ((run.metadata or {}).get("memory") or {}).get("type", ""),
        }
        for name, run in runs.items() for r in run.results
    ]
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def summary_df(runs: dict[str, ToolBenchRun]) -> pd.DataFrame:
    rows = []
    for name, run in runs.items():
        n = len(run.results)
        thinking = sum(r.token_split[0] for r in run.results)
        answer = sum(r.token_split[1] for r in run.results)
        rows.append({
            "model": name, "solved": run.solved, "run": n,
            "solve_rate": run.solved / n if n else 0.0,
            "total_min": run.total_s / 60, "avg_s": run.total_s / n if n else 0.0,
            "timeouts": sum(r.status == "timeout" for r in run.results),
            "errors": sum(r.status == "error" for r in run.results),
            "thinking_tokens": thinking, "answer_tokens": answer,
            "thinking_share": thinking / (thinking + answer) if thinking + answer else 0.0,
        })
    return pd.DataFrame(rows)


def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), **kw)
    return fig


def results_matrix(runs: dict[str, ToolBenchRun]) -> go.Figure:
    """Challenges (rows, easiest on top) × models (columns); each cell shows
    status icon + time, colored by status."""
    models = list(runs)
    challenges = CHALLENGES
    by_key = {(name, r.number): r for name, run in runs.items() for r in run.results}
    fig = go.Figure()
    xs, ys, colors, texts, inks, hovers = [], [], [], [], [], []
    for name in models:
        for c in challenges:
            r = by_key.get((name, c.number))
            style = STATUS_STYLE.get(r.status, _NOT_RUN) if r else _NOT_RUN
            xs.append(name)
            ys.append(c.label)
            colors.append(style["color"])
            inks.append(style["ink"])
            texts.append(f"{style['icon']} {r.elapsed_s:.0f}s" if r else style["icon"])
            hovers.append(
                f"<b>{name}</b><br>{c.label}<br>{style['icon']} {style['label']}"
                + (f"<br>checks {r.checks_passed}/{len(r.checks)} · {r.elapsed_s:.1f} s · "
                   f"{r.steps} requests · {r.tool_calls} tool calls" if r else "")
                + (f"<br>{r.error}" if r and r.error else "")
            )
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=texts, textfont=dict(color=inks, size=12),
        marker=dict(symbol="square", size=34, color=colors, line=dict(width=2, color="rgba(255,255,255,0.9)")),
        hovertext=hovers, hoverinfo="text", showlegend=False,
    ))
    # Legend entries: status is never color alone (icon + label).
    for style in STATUS_STYLE.values():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{style['icon']} {style['label']}",
                                 marker=dict(symbol="square", size=12, color=style["color"])))
    fig.update_yaxes(categoryorder="array", categoryarray=[c.label for c in reversed(challenges)],
                     showgrid=False, zeroline=False)
    fig.update_xaxes(side="top", showgrid=False, zeroline=False, categoryorder="array", categoryarray=models)
    width_hint = dict(xaxis_range=[-0.6, len(models) - 0.4]) if models else {}
    return _layout(fig, 40 * len(challenges) + 110, title="Results by challenge (easiest at the top)",
                   legend=dict(orientation="h", y=-0.02, yanchor="top"), **width_hint)


def solved_bars(runs: dict[str, ToolBenchRun], colors: dict[str, str]) -> go.Figure:
    summary = summary_df(runs)
    fig = go.Figure(go.Bar(
        y=summary["model"], x=summary["solved"], orientation="h",
        marker=dict(color=[colors.get(m, "#4C78A8") for m in summary["model"]], cornerradius=4),
        text=[f"{s}/{n}" for s, n in zip(summary["solved"], summary["run"])], textposition="outside",
        hovertemplate="%{y}: %{x} solved<extra></extra>",
    ))
    fig.update_xaxes(range=[0, len(CHALLENGES) + 1], dtick=3, title="challenges solved")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 70 + 44 * max(len(runs), 1), title="Challenges solved", showlegend=False)


def time_bars(runs: dict[str, ToolBenchRun], colors: dict[str, str]) -> go.Figure:
    """Seconds per challenge, one bar per model; hatched bars were not solved."""
    fig = go.Figure()
    for name, run in runs.items():
        results = sorted(run.results, key=lambda r: r.number)
        fig.add_trace(go.Bar(
            name=name, x=[f"#{r.number:02d}" for r in results], y=[r.elapsed_s for r in results],
            marker=dict(color=colors.get(name, "#4C78A8"), cornerradius=4,
                        pattern=dict(shape=["" if r.passed else "/" for r in results], solidity=0.5)),
            customdata=[[r.title, STATUS_STYLE[r.status]["icon"] + " " + STATUS_STYLE[r.status]["label"]]
                        for r in results],
            hovertemplate="<b>" + name + "</b><br>%{x} %{customdata[0]}<br>%{y:.1f} s · %{customdata[1]}<extra></extra>",
        ))
    fig.update_yaxes(title="seconds")
    fig.update_xaxes(categoryorder="array", categoryarray=[f"#{c.number:02d}" for c in CHALLENGES])
    return _layout(fig, 360, barmode="group", bargap=0.25, bargroupgap=0.08,
                   title="Time per challenge (hatched = not solved)",
                   legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"))


TOKEN_KINDS = {"thinking_tokens": ("Thinking", "#B279A2"), "answer_tokens": ("Answer", "#72B7B2")}


def token_bars(runs: dict[str, ToolBenchRun]) -> go.Figure:
    """Completion tokens per model over all challenges, stacked thinking +
    answer; the label gives the total and the thinking share."""
    summary = summary_df(runs)
    fig = go.Figure()
    for column, (label, color) in TOKEN_KINDS.items():
        fig.add_trace(go.Bar(
            name=label, y=summary["model"], x=summary[column], orientation="h",
            marker=dict(color=color, cornerradius=4),
            hovertemplate="%{y}<br>" + label + ": %{x:,} tokens<extra></extra>",
        ))
    totals = summary["thinking_tokens"] + summary["answer_tokens"]
    fig.add_trace(go.Scatter(
        y=summary["model"], x=totals, mode="text", textposition="middle right", showlegend=False,
        text=[f"  {t:,} · {s:.1%} thinking" for t, s in zip(totals, summary["thinking_share"])],
        hoverinfo="skip",
    ))
    fig.update_xaxes(title="completion tokens (all challenges)", range=[0, (totals.max() or 1) * 1.35])
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 90 + 44 * max(len(runs), 1), barmode="stack", title="Thinking vs answer tokens",
                   legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"))


def config_pivot(runs: dict[RunConfig, ToolBenchRun], rows: str, columns: str) -> pd.DataFrame:
    """Solved/run per cell, one dimension down, another across. The third
    dimension is summed; a cell holding several runs says how many."""
    cells: dict[tuple[str, str], list[ToolBenchRun]] = {}
    for config, run in runs.items():
        cells.setdefault((getattr(config, rows), getattr(config, columns)), []).append(run)
    row_values = sort_values(rows, (r for r, _ in cells))
    col_values = sort_values(columns, (c for _, c in cells))
    table = pd.DataFrame("—", index=pd.Index(row_values, name=rows), columns=col_values)
    for (r, c), cell in cells.items():
        solved, total = sum(x.solved for x in cell), sum(len(x.results) for x in cell)
        table.loc[r, c] = f"{solved}/{total}" + (f" ({len(cell)} runs)" if len(cell) > 1 else "")
    return table
