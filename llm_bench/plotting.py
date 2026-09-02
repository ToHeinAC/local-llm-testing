from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .analysis import assign_color, gpu_samples_to_df, token_events_to_df

GPU_DASH = {0: "solid", 1: "dash", 2: "dot", 3: "dashdot"}

SUBPLOT_TITLES = (
    "Tokens/s (approx., 1 streamed chunk ~= 1 token)",
    "GPU utilization (%)",
    "GPU memory used (GB)",
    "Fan speed (%)",
)


def make_figure(results: dict, colors: dict[str, str]) -> go.Figure:
    """One figure comparing every model. Each model keeps a single color and
    a single legend entry (traces share a legendgroup); GPUs are told apart
    by line style. Percentage axes are pinned to 0-100 and the others to
    0 - 1.1x the observed max, so curves stay comparable across runs instead
    of auto-zooming into noise."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=SUBPLOT_TITLES, vertical_spacing=0.06)
    max_tokens_per_s = 0.0
    max_mem_gb = 0.0

    for name, result in results.items():
        color = assign_color(colors, name)
        needs_legend = [True]

        def add(trace_kwargs: dict, row: int, _name: str = name) -> None:
            if needs_legend[0]:
                trace_kwargs = {**trace_kwargs, "name": _name}
            fig.add_trace(
                go.Scatter(legendgroup=_name, showlegend=needs_legend[0], **trace_kwargs),
                row=row,
                col=1,
            )
            needs_legend[0] = False

        token_df = token_events_to_df(result.token_events)
        if not token_df.empty:
            max_tokens_per_s = max(max_tokens_per_s, float(token_df["tokens_per_s"].max()))
            add(
                dict(x=token_df["bucket"], y=token_df["tokens_per_s"], name=f"{name} tok/s",
                     mode="lines+markers", line=dict(color=color)),
                row=1,
            )

        gpu_df = gpu_samples_to_df(result.gpu_samples)
        if not gpu_df.empty:
            if gpu_df["mem_used_gb"].notna().any():
                max_mem_gb = max(max_mem_gb, float(gpu_df["mem_used_gb"].max()))
            for gpu_index, gdf in gpu_df.groupby("gpu_index"):
                line = dict(color=color, dash=GPU_DASH.get(gpu_index, "solid"))
                label = f"{name} GPU{gpu_index}"
                add(dict(x=gdf["t"], y=gdf["util_pct"], name=f"{label} util", mode="lines", line=line), row=2)
                add(dict(x=gdf["t"], y=gdf["mem_used_gb"], name=f"{label} mem", mode="lines", line=line), row=3)
                add(dict(x=gdf["t"], y=gdf["fan_pct"], name=f"{label} fan", mode="lines", line=line), row=4)

    fig.update_layout(height=950, legend=dict(orientation="h", yanchor="bottom", y=1.05))
    fig.update_xaxes(title_text="seconds", row=4, col=1)
    fig.update_yaxes(range=[0, max_tokens_per_s * 1.1 or 1], row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_yaxes(range=[0, max_mem_gb * 1.1 or 1], row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=4, col=1)
    return fig
