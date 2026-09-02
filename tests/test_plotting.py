from llm_bench.benchmark import BenchmarkResult
from llm_bench.plotting import make_figure


def _result(name, n_tokens, mem_gb, util, fan):
    r = BenchmarkResult(model_name=name, duration_s=30, started_at=0)
    r.token_events = [{"t": i * 0.05, "chars": 4} for i in range(n_tokens)]
    for t in range(6):
        for gpu in (0, 1):
            r.gpu_samples.append({
                "t": float(t), "gpu_index": gpu, "util_pct": util,
                "mem_used_gb": mem_gb, "mem_total_gb": 24.0,
                "fan_pct": fan, "power_w": 200.0, "temp_c": 60.0,
            })
    return r


def _figure():
    results = {
        "qwen3.8-27b": _result("qwen3.8-27b", 600, 18.5, 62, 31),
        "gemma-4-e4b": _result("gemma-4-e4b", 900, 4.9, 55, 35),
    }
    return make_figure(results, {})


def test_one_legend_entry_per_model():
    fig = _figure()
    legend_names = [t.name for t in fig.data if t.showlegend]
    assert sorted(legend_names) == ["gemma-4-e4b", "qwen3.8-27b"]


def test_each_model_has_exactly_one_color():
    fig = _figure()
    colors_per_model = {}
    for trace in fig.data:
        colors_per_model.setdefault(trace.legendgroup, set()).add(trace.line.color)
    assert all(len(c) == 1 for c in colors_per_model.values())
    # ...and the two models don't share a color
    used = [next(iter(c)) for c in colors_per_model.values()]
    assert len(set(used)) == len(used)


def test_percentage_axes_pinned_and_others_scaled_to_max():
    fig = _figure()
    assert tuple(fig.layout.yaxis2.range) == (0, 100)   # GPU utilization
    assert tuple(fig.layout.yaxis4.range) == (0, 100)   # fan speed

    # tok/s and memory scale to 1.1x the observed max, always starting at 0
    tok_lo, tok_hi = fig.layout.yaxis.range
    assert tok_lo == 0 and tok_hi > 0
    mem_lo, mem_hi = fig.layout.yaxis3.range
    assert mem_lo == 0
    assert mem_hi == 18.5 * 1.1


def test_empty_results_still_builds_valid_axes():
    fig = make_figure({}, {})
    assert tuple(fig.layout.yaxis.range) == (0, 1)
    assert tuple(fig.layout.yaxis2.range) == (0, 100)


def test_gpus_share_model_color_but_differ_by_dash():
    fig = _figure()
    qwen = [t for t in fig.data if t.legendgroup == "qwen3.8-27b" and t.line.dash]
    assert {t.line.dash for t in qwen} == {"solid", "dash"}
