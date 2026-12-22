"""The "Tool calling" tab of check-llms-app.py."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import streamlit as st

from llm_bench.analysis import assign_color
from llm_bench.benchmark import RESULTS_DIR
from llm_bench.hardware import hardware_summary, short_hardware
from llm_bench.servers import ManagedModelSpec, stop_all_servers
from llm_bench.tool_challenges import CHALLENGES, CHALLENGES_BY_ID, Challenge, total_time_budget_s
from llm_bench.tool_plots import STATUS_STYLE, config_pivot, results_df, results_matrix, solved_bars, summary_df, time_bars, token_bars
from llm_bench.tool_runner import (
    ChallengeResult,
    DIMENSIONS,
    RunConfig,
    ToolBenchRun,
    ToolBenchSession,
    ToolBenchSettings,
    latest_runs_by_config,
    load_sessions,
    run_tool_suite,
    series_names,
    sort_values,
    set_session_important,
)

CURRENT = "current"
COMPARE_VIEW = "Compare models × hardware × reasoning"
VIEWS = ["Sessions", COMPARE_VIEW]


def _state() -> None:
    st.session_state.setdefault("tb_runs", {})            # model name -> ToolBenchRun, this browser session
    st.session_state.setdefault("tb_session_path", None)  # summary file of the latest run


def render(
    chosen_gguf: list[str],
    chosen_ollama: list[str],
    ngl: int,
    placement: str,
    llama_binary: str,
    model_colors: dict[str, str],
    chosen_strata: list[str] = (),
) -> None:
    _state()
    st.caption(
        "Twenty-one agentic tool-calling challenges, from trivial to beyond today's local models, each with mock tools and an "
        "automatic grader. Each model selected in the sidebar is started alone, runs all chosen challenges, "
        "then is shut down. Browse the challenges in the **Challenges** tab below."
    )

    settings, challenges, ctx = _settings_form()
    specs = [
        ManagedModelSpec(name=Path(p).stem, kind="llamacpp", ref=p, ngl=ngl, ctx=ctx, placement=placement,
                         extra_args=["--jinja"])   # tool calling needs the model's own chat template
        for p in chosen_gguf
    ] + [ManagedModelSpec(name=tag, kind="ollama", ref=tag, ctx=ctx, placement=placement) for tag in chosen_ollama] + [
        ManagedModelSpec(name=Path(p).stem, kind="strata", ref=p, ctx=ctx) for p in chosen_strata]

    budget_min = sum(c.time_budget_s for c in challenges) * settings.time_scale / 60
    if specs:
        st.write("**Queued:** " + " · ".join(f"`{s.name}`" for s in specs)
                 + f" — at most {budget_min:.0f} min per model, plus load time")
    else:
        st.info("Pick one or more models in the sidebar to run the challenges.")
    col_label, col_tag, col_run = st.columns([3, 2, 2], vertical_alignment="bottom")
    label = col_label.text_input("Session label (optional)", key="tb_label",
                                 placeholder="e.g. baseline after llama.cpp update")
    important = col_tag.checkbox(
        "★ Important", key="tb_important",
        help="Every run writes a summary file. Only sessions tagged important can be opened again in the app "
             "(under Show results of / Previous sessions); untagged ones stay on disk only. You can also tag "
             "a session right after it finishes.")
    run_clicked = col_run.button("Run tool-calling benchmark", type="primary",
                                 disabled=not specs or not challenges, key="tb_run")

    status_box = st.empty()
    progress_box = st.empty()
    tag_box = st.empty()
    sessions = load_sessions(RESULTS_DIR)
    view = st.radio("Show", VIEWS, horizontal=True, key="tb_view",
                    help="Sessions: whole benchmark runs. Compare: the newest run on disk for every "
                         "model × hardware × reasoning combination, from any session, tagged or not.")
    if view == COMPARE_VIEW:
        sources, configs = [], _config_selector()
    else:
        sources, configs = _source_selector(sessions), []
    tab_dash, tab_inspect, tab_sessions, tab_catalogue = st.tabs(
        ["Dashboard", "Run inspector", "Previous sessions", "Challenges"])
    with tab_dash:
        dash_box = st.empty()
    with tab_sessions:
        _render_sessions(sessions)
    with tab_catalogue:
        _render_catalogue()

    if run_clicked:
        session = ToolBenchSession.new(
            important=important, label=label,
            settings={**asdict(settings), "ctx": ctx, "placement": placement},
            challenge_ids=[c.id for c in challenges],
        )
        st.session_state.tb_session_path = str(RESULTS_DIR / session.filename)
        _run(specs, challenges, settings, session, llama_binary, model_colors, status_box, progress_box, dash_box)
        sources = [CURRENT, *[x for x in sources if x != CURRENT]]   # always show what just ran

    _render_session_tag(tag_box)
    runs = _compare_runs(configs, model_colors) if view == COMPARE_VIEW else _runs_for(sources, model_colors)
    with dash_box.container():
        _render_dashboard(runs, model_colors)
    with tab_inspect:
        _render_inspector(runs)


# --------------------------------------------------------------------------
# settings and running


REASONING_OPTIONS = ["off", "low", "medium", "high"]


def _settings_form() -> tuple[ToolBenchSettings, list[Challenge], int]:
    with st.expander("Benchmark settings", expanded=False):
        col1, col2, col3, col4, col5 = st.columns(5)
        temperature = col1.number_input(
            "Temperature", 0.0, 1.5, 0.3, 0.1, key="tb_temp",
            help="Low but not zero: greedy decoding makes some reasoning models loop. A fixed seed (42) is "
                 "sent too, so reruns are as repeatable as the backend allows.")
        max_tokens = col2.number_input(
            "Max tokens per request", 256, 32768, 4096, 256, key="tb_max_tokens",
            help="Thinking + answer, per model request. A challenge can require more (#21: 16384).")
        ctx = col3.number_input(
            "Context size", 2048, 131072, 16384, 1024, key="tb_ctx",
            help="Tool schemas, results and the model's thinking all accumulate over a challenge; "
                 "16k holds #1-20; selecting #21 raises it to 32k.")
        time_scale = col4.number_input(
            "Time budget ×", 0.25, 4.0, 1.0, 0.25, key="tb_scale",
            help=f"Scales every challenge's time budget (60-300 s, {total_time_budget_s() / 60:.1f} min for "
                 f"all {len(CHALLENGES)}). A challenge that runs out of time counts as not solved.")
        reasoning = col5.selectbox(
            "Reasoning effort", REASONING_OPTIONS, index=REASONING_OPTIONS.index("low"), key="tb_reasoning",
            help="Sent as reasoning_effort on every request. 'off' sends none (the model's own default). "
                 "Models that can't think get it dropped automatically. NemoChonk (Strata) has no medium: "
                 "medium runs as high, and 'off' also means its default, high.")
        ids = st.multiselect(
            "Challenges", options=[c.id for c in CHALLENGES], default=[c.id for c in CHALLENGES],
            format_func=lambda i: CHALLENGES_BY_ID[i].label, key="tb_challenges")
    challenges = [CHALLENGES_BY_ID[i] for i in ids]
    settings = ToolBenchSettings(temperature=float(temperature), max_tokens=int(max_tokens),
                                 time_scale=float(time_scale),
                                 reasoning_effort=None if reasoning == "off" else reasoning)
    return settings, challenges, int(ctx)


def _run(specs, challenges, settings, session, llama_binary, model_colors, status_box, progress_box,
         dash_box) -> None:
    runs: dict[str, ToolBenchRun] = {}
    st.session_state.tb_runs = runs
    total = len(specs) * len(challenges)
    done = [0]
    for spec in specs:
        assign_color(model_colors, spec.name)

    def on_status(message: str) -> None:
        status_box.info(message)

    def on_start(name: str, challenge: Challenge) -> None:
        progress_box.progress(done[0] / total, text=f"{done[0]}/{total} — {name}: {challenge.label}")
        runs.setdefault(name, ToolBenchRun(model_name=name, started_at=0, settings={}))

    def on_result(name: str, result: ChallengeResult) -> None:
        done[0] += 1
        style = STATUS_STYLE[result.status]
        progress_box.progress(done[0] / total, text=f"{done[0]}/{total} — {name}: #{result.number:02d} "
                                                    f"{style['icon']} {style['label']} in {result.elapsed_s:.1f} s")
        runs[name].results.append(result)
        with dash_box.container():
            _render_dashboard(runs, model_colors)

    try:
        finished = run_tool_suite(
            specs, challenges, settings,
            llama_binary=Path(llama_binary) if llama_binary else None, log_dir=RESULTS_DIR,
            on_status=on_status, on_result=on_result, on_start=on_start, session=session,
        )
    finally:
        stop_all_servers()
    for run in finished:
        runs[run.model_name] = run
        if run.error:
            st.error(f"**{run.model_name}** could not be benchmarked: {run.error}")
        if run.gpu_cleanup_warning:
            st.warning(f"**{run.model_name}**: {run.gpu_cleanup_warning}")
    progress_box.empty()
    status_box.success(f"Done. Summary saved as {RESULTS_DIR}/{session.filename}, full traces as "
                       f"toolbench_<model>_<time>.json.")


def _render_session_tag(box) -> None:
    """The latest run's summary file, with a button to (un)tag it."""
    path = st.session_state.tb_session_path
    if not path or not Path(path).exists():
        return
    session = ToolBenchSession.from_dict(json.loads(Path(path).read_text()))
    with box.container():
        col_text, col_button = st.columns([5, 2], vertical_alignment="center")
        state = ("★ tagged important — listed under Previous sessions" if session.important
                 else "not tagged — kept on disk, not listed in the app")
        col_text.caption(f"Latest session summary: `{Path(path).name}` — {state}")
        if col_button.button("Remove ★ tag" if session.important else "★ Tag as important",
                             key=f"tb_tag_{session.session_id}_{session.important}"):
            set_session_important(Path(path), not session.important)
            st.rerun()


def _session_title(session: ToolBenchSession) -> str:
    when = datetime.fromtimestamp(session.started_at).strftime("%Y-%m-%d %H:%M")
    return f"★ {when} — {session.label or 'no label'}"


def _source_selector(sessions: list[tuple[Path, ToolBenchSession]]) -> list[str]:
    """Which results the dashboard and inspector show: this browser session's
    run and/or sessions tagged important. Several can be picked to compare
    models or machines side by side."""
    by_path = {str(path): session for path, session in sessions}

    def label(option: str) -> str:
        if option == CURRENT:
            return "Latest run in this browser session"
        session = by_path[option]
        return f"{_session_title(session)} — {session.hardware} — {session.solved_summary or 'no results'}"

    return st.multiselect(
        "Show results of", options=[CURRENT, *by_path], default=[CURRENT], format_func=label, key="tb_source",
        help="Only sessions tagged ★ important are listed. Pick several to compare them; when the same model "
             "appears in more than one, its name gets the machine (and date) appended.")


DIMENSION_LABELS = {"model": "Models", "hardware": "Hardware", "reasoning": "Reasoning"}


def _config_selector() -> list[RunConfig]:
    """Filters on each dimension, plus a solved/run overview pivoted along two
    of them. Returns the combinations the dashboard and inspector show."""
    available = list(latest_runs_by_config(RESULTS_DIR))
    if not available:
        st.caption("No saved runs yet.")
        return []
    picked: dict[str, list[str]] = {}
    for col, dim in zip(st.columns(3), DIMENSIONS):
        values = sort_values(dim, (getattr(c, dim) for c in available))
        picked[dim] = col.multiselect(DIMENSION_LABELS[dim], options=values, default=values, key=f"tb_dim_{dim}")
    configs = [c for c in available if all(getattr(c, d) in picked[d] for d in DIMENSIONS)]
    with st.expander(f"Overview — {len(configs)} combination(s), solved/run", expanded=True):
        col_rows, col_cols = st.columns(2)
        rows = col_rows.selectbox("Rows", DIMENSIONS, format_func=DIMENSION_LABELS.get, key="tb_pivot_rows")
        others = [d for d in DIMENSIONS if d != rows]
        columns = col_cols.selectbox("Columns", others, index=len(others) - 1, format_func=DIMENSION_LABELS.get,
                                     key="tb_pivot_cols")
        if configs:
            latest = latest_runs_by_config(RESULTS_DIR)
            st.dataframe(config_pivot({c: latest[c] for c in configs}, rows, columns), width="stretch",
                         key="tb_pivot")
            st.caption("Newest run per combination. The dimension not shown is summed in each cell.")
    return configs


def _compare_runs(configs: list[RunConfig], model_colors: dict[str, str]) -> dict[str, ToolBenchRun]:
    latest = latest_runs_by_config(RESULTS_DIR)      # re-read: a run may have just finished
    configs = [c for c in configs if c in latest]
    runs = {name: latest[c] for c, name in series_names(configs).items()}
    for name in runs:
        assign_color(model_colors, name)
    return runs


def _runs_for(sources: list[str], model_colors: dict[str, str]) -> dict[str, ToolBenchRun]:
    picked: list[tuple[str, ToolBenchRun, ToolBenchSession | None]] = []
    for source in dict.fromkeys(sources):         # each source once
        if source == CURRENT:
            picked += [(name, run, None) for name, run in st.session_state.tb_runs.items()]
            continue
        try:
            session = ToolBenchSession.from_dict(json.loads(Path(source).read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            st.warning(f"Could not read {source}.")
            continue
        picked += [(name, run, session) for name, run in session.load_runs(RESULTS_DIR).items()]

    counts: dict[str, int] = {}
    for name, _, _ in picked:
        counts[name] = counts.get(name, 0) + 1
    runs: dict[str, ToolBenchRun] = {}
    for name, run, session in picked:
        if counts[name] > 1:
            meta = run.metadata or (session.metadata if session else None)
            name = f"{name} · {short_hardware(meta)}"
            if name in runs:
                when = session.started_at if session else run.started_at
                name += f" · {datetime.fromtimestamp(when):%m-%d %H:%M}"
        runs[name] = run
    for name in runs:
        assign_color(model_colors, name)
    return runs


def _hardware_lines(meta: dict) -> str:
    """Markdown for one session's machine: date, CPU, GPU(s), memory, OS, backends."""
    if not meta:
        return "_No hardware recorded (session written before metadata was added)._"
    cpu, memory = meta.get("cpu") or {}, meta.get("memory") or {}
    cores = cpu.get("physical_cores")
    if cpu.get("performance_cores"):
        cores = f"{cpu['performance_cores']}P + {cpu['efficiency_cores']}E"
    lines = [f"- **Run at** {meta.get('recorded_at', '?')} on `{meta.get('hostname', '?')}`",
             "- **CPU** " + " · ".join(str(x) for x in (cpu.get("model") or "?", cores and f"{cores} cores",
                                                         cpu.get("ram_gb") and f"{cpu['ram_gb']:g} GB RAM",
                                                         cpu.get("arch")) if x)]
    for gpu in meta.get("gpus") or []:
        details = [f"{gpu['cores']} cores" if gpu.get("cores") else None,
                   f"{gpu['memory_gb']:g} GB VRAM" if gpu.get("memory_type") == "dedicated" and gpu.get("memory_gb")
                   else None,
                   f"driver {gpu['driver']}" if gpu.get("driver") else None,
                   f"CUDA {gpu['cuda']}" if gpu.get("cuda") else None,
                   gpu.get("metal")]
        lines.append(f"- **GPU {gpu.get('index', '')}** {gpu.get('name', '?')} · "
                     + " · ".join(d for d in details if d))
    if not meta.get("gpus"):
        lines.append("- **GPU** none detected")
    if memory.get("type") == "unified":
        lines.append(f"- **Memory** {memory.get('system_ram_gb', '?'):g} GB unified (shared by CPU and GPU)")
    elif memory.get("type") == "dedicated":
        lines.append(f"- **Memory** {memory.get('vram_total_gb', '?'):g} GB dedicated VRAM + "
                     f"{memory.get('system_ram_gb') or 0:g} GB system RAM")
    else:
        lines.append(f"- **Memory** {memory.get('system_ram_gb') or 0:g} GB system RAM, no GPU")
    backends = ", ".join(f"{k} {v}" for k, v in (meta.get("backends") or {}).items() if v)
    lines.append(f"- **OS** {meta.get('os_detail', meta.get('os', '?'))}" + (f" · {backends}" if backends else ""))
    return "\n".join(lines)


def _render_sessions(sessions: list[tuple[Path, ToolBenchSession]]) -> None:
    """Every session tagged important, newest first, in one scrollable list."""
    if not sessions:
        st.caption("No sessions tagged ★ important yet. Tick ★ Important before a run, or tag the latest run "
                   "right after it finishes. Untagged sessions are saved but not listed here.")
        return
    st.caption(f"{len(sessions)} session(s) tagged ★ important, newest first. Pick one or more under **Show "
               "results of** to open them in the dashboard and run inspector, e.g. to compare machines.")
    numbers = [c.number for c in CHALLENGES]
    with st.container(height=720):
        for path, session in sessions:
            with st.container(border=True):
                st.markdown(f"**{_session_title(session)}** — {session.hardware}")
                cfg = session.settings
                st.caption(
                    f"{len(session.models)} model(s) · {len(session.challenge_ids)} challenge(s) · temperature "
                    f"{cfg.get('temperature', '?')} · reasoning {cfg.get('reasoning_effort') or 'off'} · time budget × {cfg.get('time_scale', '?')} · context "
                    f"{cfg.get('ctx', '?')} · `{path.name}`"
                    + ("" if session.finished_at else " · interrupted before the end"))
                rows = []
                for model in session.models:
                    row = {"model": model["model_name"], "solved": f"{model['solved']}/{model['run']}",
                           "time (min)": round(model["total_s"] / 60, 1)}
                    by_number = {c["number"]: c for c in model["challenges"]}
                    for n in numbers:
                        c = by_number.get(n)
                        row[f"#{n:02d}"] = STATUS_STYLE[c["status"]]["icon"] if c else "·"
                    if model.get("error"):
                        row["error"] = model["error"][:80]
                    rows.append(row)
                st.dataframe(rows, hide_index=True, width="stretch", key=f"tb_session_{session.session_id}")
                with st.expander("Hardware and run metadata"):
                    st.markdown(_hardware_lines(session.metadata))


# --------------------------------------------------------------------------
# dashboard


def _render_dashboard(runs: dict[str, ToolBenchRun], model_colors: dict[str, str]) -> None:
    runs = {name: run for name, run in runs.items() if run.results}
    if not runs:
        st.caption("No results yet — run the benchmark, or add saved runs above.")
        return
    # Rendered repeatedly in one script run (live updates); identical charts
    # would otherwise collide on their element ids.
    st.session_state.tb_render_seq = st.session_state.get("tb_render_seq", 0) + 1
    seq = st.session_state.tb_render_seq

    summary = summary_df(runs)
    per_row = 4
    for start in range(0, len(summary), per_row):
        cols = st.columns(per_row)
        for col, (_, row) in zip(cols, summary.iloc[start:start + per_row].iterrows()):
            with col.container(border=True):
                st.metric(row["model"], f"{row['solved']}/{row['run']} solved", f"{row['solve_rate']:.0%}",
                          delta_color="off")
                extra = []
                if row["timeouts"]:
                    extra.append(f"{row['timeouts']} timed out")
                if row["errors"]:
                    extra.append(f"{row['errors']} errors")
                effort = runs[row["model"]].settings.get("reasoning_effort") or "off"
                st.caption(f"{row['total_min']:.1f} min total · {row['avg_s']:.0f} s per challenge · "
                           f"reasoning {effort}"
                           + (" · " + ", ".join(extra) if extra else ""))

    left, right = st.columns([3, 2])
    left.plotly_chart(results_matrix(runs), width="stretch", key=f"tb_matrix_{seq}")
    right.plotly_chart(solved_bars(runs, model_colors), width="stretch", key=f"tb_solved_{seq}")
    with right:
        st.markdown("**Solved by difficulty band**")
        bands = {"1-4 (~2-5B)": range(1, 5), "5-8 (~20B)": range(5, 9), "9-12 (~35B)": range(9, 13),
                 "13-15 (beyond)": range(13, 16), "16-20 (frontier)": range(16, 21),
                 "21 (100B+)": range(21, 22)}
        rows = []
        for name, run in runs.items():
            row = {"model": name}
            for band, numbers in bands.items():
                ran = [r for r in run.results if r.number in numbers]
                row[band] = f"{sum(r.passed for r in ran)}/{len(ran)}" if ran else "—"
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch", key=f"tb_bands_{seq}")
    st.plotly_chart(time_bars(runs, model_colors), width="stretch", key=f"tb_time_{seq}")
    st.plotly_chart(token_bars(runs), width="stretch", key=f"tb_tokens_{seq}")
    st.caption("Thinking vs answer is exact where the server reports reasoning tokens; otherwise each "
               "request's token count is split by the share of thinking text in what the model wrote.")

    with st.expander("All results (table)"):
        df = results_df(runs)
        df["status"] = df["status"].map(lambda s: f"{STATUS_STYLE[s]['icon']} {STATUS_STYLE[s]['label']}")
        st.dataframe(df.drop(columns=["number"]), hide_index=True, width="stretch",
                     column_config={"elapsed_s": st.column_config.NumberColumn("time (s)", format="%.1f"),
                                    "thinking_tokens": st.column_config.NumberColumn("thinking tokens"),
                                    "answer_tokens": st.column_config.NumberColumn("answer tokens")},
                     key=f"tb_table_{seq}")
        st.download_button("Download CSV", df.to_csv(index=False), "toolbench_results.csv", "text/csv",
                           key=f"tb_csv_{seq}")


# --------------------------------------------------------------------------
# inspector


def _render_inspector(runs: dict[str, ToolBenchRun]) -> None:
    runs = {name: run for name, run in runs.items() if run.results}
    if not runs:
        st.caption("Run the benchmark first; then pick a model and a challenge to see every step.")
        return
    col1, col2 = st.columns(2)
    name = col1.selectbox("Model", options=list(runs), key="tb_inspect_model")
    results = {r.challenge_id: r for r in sorted(runs[name].results, key=lambda r: r.number)}

    def label(cid: str) -> str:
        r = results[cid]
        return f"{STATUS_STYLE[r.status]['icon']} #{r.number:02d} {r.title}"

    cid = col2.selectbox("Challenge", options=list(results), format_func=label, key="tb_inspect_challenge")
    result = results[cid]
    challenge = CHALLENGES_BY_ID.get(cid)
    style = STATUS_STYLE[result.status]

    st.markdown(f"### {style['icon']} {style['label']} — #{result.number:02d} {result.title}")
    meta = runs[name].metadata
    if meta:
        st.caption(f"Run at {meta.get('recorded_at', '?')} on {hardware_summary(meta)}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Time", f"{result.elapsed_s:.1f} s",
              help=f"Budget: {challenge.time_budget_s * runs[name].settings.get('time_scale', 1):.0f} s"
              if challenge else None)
    m2.metric("Model requests", result.steps)
    m3.metric("Tool calls", result.tool_calls)
    m4.metric("Completion tokens", f"{result.completion_tokens:,}")
    if result.error:
        st.warning(result.error)

    st.markdown("**Grader checks**")
    for check in result.checks:
        line = f"{'✅' if check['ok'] else '❌'} {check['label']}"
        if check.get("detail") and not check["ok"]:
            line += f"  \n&nbsp;&nbsp;&nbsp;&nbsp;<small>`{check['detail'][:300]}`</small>"
        st.markdown(line, unsafe_allow_html=True)
    if challenge:
        with st.expander("Expected solution"):
            st.markdown(challenge.solution)

    st.markdown("**Conversation**")
    _render_trace(result.trace)


def _render_trace(trace: list[dict]) -> None:
    for step in trace:
        role = step["role"]
        if role == "system":
            with st.chat_message("system", avatar="⚙️"):
                st.caption("System prompt")
                st.text(step["content"])
        elif role == "user":
            with st.chat_message("user"):
                st.markdown(step["content"])
        else:
            with st.chat_message("assistant"):
                meta = f"request at +{step['t_s']:.1f} s · took {step['elapsed_s']:.1f} s"
                if step.get("completion_tokens"):
                    meta += f" · {step['completion_tokens']} tokens"
                if step.get("finish_reason") and step["finish_reason"] not in ("stop", "tool_calls"):
                    meta += f" · finish: {step['finish_reason']}"
                st.caption(meta)
                if step.get("reasoning"):
                    with st.expander(f"Reasoning ({len(step['reasoning']):,} chars)"):
                        st.text(step["reasoning"])
                if step.get("content"):
                    st.markdown(step["content"])
                if step.get("note"):
                    st.warning(step["note"])
                for call in step.get("tool_calls", []):
                    icon = "⚠️" if call["failed"] else "🔧"
                    st.markdown(f"{icon} `{call['name']}`")
                    args = call["arguments"] if call["arguments"] is not None else call["raw_arguments"]
                    st.code(json.dumps(args, indent=2, ensure_ascii=False) if not isinstance(args, str) else args,
                            language="json")
                    st.caption("↳ result")
                    st.code(json.dumps(call["result"], indent=2, ensure_ascii=False), language="json")


# --------------------------------------------------------------------------
# catalogue


def _render_catalogue() -> None:
    st.caption(
        f"Ordered by difficulty. Budgets add up to {total_time_budget_s() / 60:.1f} min per model. "
        "A challenge is solved only if "
        "every grader check passes within its time budget and step limit. Tools are mocks with fixed data, "
        "so results are reproducible and nothing leaves the machine."
    )
    for c in CHALLENGES:
        with st.expander(f"{c.label} — {c.category}"):
            st.markdown(f"**Tests:** {c.tests}")
            st.caption(f"Time budget {c.time_budget_s:.0f} s · at most {c.max_steps} model requests · "
                       f"{len(c.tools)} tool(s)")
            if c.system:
                st.markdown("**System prompt**")
                st.text(c.system)
            st.markdown("**User prompt**")
            st.info(c.prompt)
            for i, followup in enumerate(c.followups, 1):
                st.markdown(f"**Scripted follow-up {i}** (sent when the model replies without a tool call)")
                st.info(followup)
            st.markdown("**Expected solution and traps**")
            st.markdown(c.solution)
            names = ", ".join(f"`{t['function']['name']}`" for t in c.tools)
            st.markdown(f"**Tools:** {names}")
            st.code(json.dumps(c.tools, indent=2), language="json")
