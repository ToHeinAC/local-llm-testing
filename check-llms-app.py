from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import streamlit as st

import toolbench_tab
from llm_bench.analysis import answer_footer, assign_color, reasoning_share, transcript
from llm_bench.benchmark import RESULTS_DIR, BenchmarkResult, run_managed_suite
from llm_bench.mathfix import display_math
from llm_bench.placement import PLACEMENT_MODES
from llm_bench.plotting import make_figure
from llm_bench.prompts import PRESET_PROMPTS, default_ollama_selection
from llm_bench.servers import (
    ManagedModelSpec,
    discover_gguf_models,
    discover_ollama_models,
    find_llama_server,
    stop_all_servers,
)
from llm_bench.strata import discover_strata_packs, find_strata

st.set_page_config(page_title="Check LLMs", layout="wide")

# Shared with LocalWiki: one folder holds every model that is not in Ollama's store.
MODELS_DIR = Path(__file__).resolve().parent.parent / "KB_BS_local-wiki-he" / "models"
LLAMA_BIN_ROOT = Path("llama-cpp-bin")
PLACEMENT_LABELS = {
    "auto": "Auto — one GPU when it fits (recommended)",
    "single": "Force one GPU",
    "split": "Split across all GPUs",
}

if "results" not in st.session_state:
    st.session_state.results = {}
if "model_colors" not in st.session_state:
    st.session_state.model_colors = {}
if "_last_render" not in st.session_state:
    st.session_state._last_render = 0.0


@st.cache_data(ttl=30)
def _discover():
    return (
        [str(p) for p in discover_gguf_models(MODELS_DIR)],
        discover_ollama_models(),
        str(find_llama_server(LLAMA_BIN_ROOT) or ""),
        [str(p) for p in discover_strata_packs(MODELS_DIR)],
    )


gguf_paths, ollama_tags, llama_binary, strata_paths = _discover()

with st.sidebar:
    st.header("Models to benchmark")
    st.caption("Each model is started, benchmarked alone, then shut down — so none share the GPU.")

    chosen_gguf = st.multiselect(
        "GGUF files (llama.cpp)",
        options=gguf_paths,
        format_func=lambda p: f"{Path(p).name}  ({Path(p).stat().st_size / 1e9:.1f} GB)",
        help="Served by llama-server, started and stopped for you.",
    )
    if gguf_paths and not llama_binary:
        st.warning(f"No llama-server binary under {LLAMA_BIN_ROOT}/ — GGUF models can't be served.")

    chosen_ollama = st.multiselect(
        "Ollama models",
        options=ollama_tags,
        default=default_ollama_selection(ollama_tags),
        help=(
            "Discovered from the daemon on :11434, but served by a second daemon the app "
            "starts on a spare port against the same model store — so it can pin the GPU "
            "and match the context size without touching your system service."
        ),
    )
    if not ollama_tags:
        st.caption("Ollama daemon not reachable on :11434.")

    chosen_strata = st.multiselect(
        "Strata packs",
        options=strata_paths,
        format_func=lambda p: f"{Path(p).name}  ({Path(p).stat().st_size / 1e9:.1f} GB)",
        help="Served by `strata serve`. Strata places the model itself: experts that do not fit in VRAM "
             "run from RAM, so GPU placement and -ngl do not apply.",
    )
    if strata_paths and not find_strata():
        st.warning("Strata is not installed — .strata packs can't be served. See bind-models.md.")

    if st.button("Rescan"):
        _discover.clear()
        st.rerun()

    st.divider()
    st.caption("Throughput & GPU tab")
    preset = st.selectbox("Test question", options=list(PRESET_PROMPTS))
    # Keyed per preset: switching presets loads its text, edits stick per preset.
    prompt = st.text_area("Prompt", value=PRESET_PROMPTS[preset], key=f"prompt::{preset}")
    col_duration, col_full = st.columns([3, 2], vertical_alignment="bottom")
    run_to_answer = col_full.checkbox(
        "Run until final answer", value=False,
        help="Ignore the duration: each model generates until its answer is complete. "
             "The time it took is shown at the bottom of the answer.",
    )
    duration_s = col_duration.slider(
        "Duration per model (s)", 5, 300, 30, disabled=run_to_answer,
    )
    poll_interval_s = st.slider("GPU poll interval (s)", 0.2, 5.0, 1.0)
    with st.expander("Server options"):
        placement = st.selectbox(
            "GPU placement",
            options=PLACEMENT_MODES,
            format_func=lambda m: PLACEMENT_LABELS[m],
            help=(
                "Splitting a model across GPUs does not speed up single-stream decoding — "
                "the cards run in sequence and every token crosses PCIe. Auto keeps a model "
                "on one GPU whenever it fits, and splits only when it must. Applies to both "
                "backends."
            ),
        )
        ctx = st.number_input(
            "Context size", value=32768 if run_to_answer else 8192, min_value=512, step=512,
            key=f"ctx::{run_to_answer}",  # each mode keeps its own value
            help="llama.cpp -c, and OLLAMA_CONTEXT_LENGTH on the daemon the app starts. "
                 "Left to itself Ollama uses the model's maximum, which is not comparable. "
                 "Prompt + thinking + answer must fit: a full window cuts the model off, so "
                 "'Run until final answer' defaults to 32768.",
        )
        ngl = st.number_input(
            "GPU layers (-ngl)", value=999, min_value=0,
            help="llama.cpp only. 999 = offload everything.",
        )

    st.divider()
    if st.button("Stop app", type="secondary"):
        stop_all_servers()  # never strand a server holding VRAM
        st.warning("Stopping app...")
        os.kill(os.getpid(), signal.SIGTERM)

specs = [
    ManagedModelSpec(name=Path(p).stem, kind="llamacpp", ref=p, ngl=int(ngl), ctx=int(ctx),
                     placement=placement)
    for p in chosen_gguf
] + [
    ManagedModelSpec(name=tag, kind="ollama", ref=tag, ctx=int(ctx), placement=placement)
    for tag in chosen_ollama
] + [
    ManagedModelSpec(name=Path(p).stem, kind="strata", ref=p, ctx=int(ctx)) for p in chosen_strata
]
for spec in specs:
    assign_color(st.session_state.model_colors, spec.name)

st.title("Check LLMs")
tab_throughput, tab_tools = st.tabs(["Throughput & GPU", "Tool calling"])

with tab_tools:
    toolbench_tab.render(
        chosen_gguf, chosen_ollama, int(ngl), placement, llama_binary, st.session_state.model_colors,
        chosen_strata,
    )

with tab_throughput:
    st.caption(
        "Starts one model at a time, benchmarks it with the GPU to itself, then shuts it down. "
        "See bind-models.md for backend details."
    )

    if specs:
        st.write("**Queued:** " + " · ".join(f"`{s.name}`" for s in specs))

    run_clicked = st.button("Run benchmark", type="primary", disabled=not specs)

    chart_placeholder = st.empty()
    status_placeholder = st.empty()
    answers_placeholder = st.empty()


    def render_answers(results: dict[str, BenchmarkResult], streaming: str | None = None) -> None:
        """Each model's answer; while it has none, its reasoning so far as a
        preliminary result."""
        with answers_placeholder.container():
            if results:
                st.subheader("Answers")
            for name, result in results.items():
                render_answer(name, result, live=name == streaming)


    def _with_footer(answer: str, result: BenchmarkResult, live: bool) -> str:
        """A finished answer ends with its thinking/answer token split, plus its
        generation time in run-until-answer mode."""
        if live:
            return answer
        elapsed = result.elapsed_s if result.run_to_completion else None
        return f"{answer}\n\n---\n\n{answer_footer(result.token_events, elapsed, result.usage)}"


    def _warn_if_cut_off(result: BenchmarkResult) -> None:
        """A model that did not finish on its own: the window filled ("length"),
        or the server shifted context (dropping the prompt) and the stream ended
        without any finish signal."""
        if result.finish_reason == "length":
            st.warning(
                f"Cut off: the context window filled up ({(result.usage or {}).get('total_tokens', '?')} "
                "tokens) before the model finished. Raise **Context size** under Server options."
            )
        elif result.run_to_completion and not result.error and result.finish_reason is None:
            st.warning(
                f"The stream ended without the model finishing ({len(result.token_events):,} tokens). "
                "Usually the context window overflowed and the server dropped earlier context, "
                "including the prompt. Raise **Context size** under Server options."
            )


    def render_answer(name: str, result: BenchmarkResult, live: bool) -> None:
        reasoning, answer = transcript(result.token_events)
        answer = _with_footer(answer, result, live) if answer else answer
        st.markdown(f"**{name}**" + (" — streaming…" if live else ""))
        if not live:
            _warn_if_cut_off(result)
        if answer:
            with st.container(height=400):
                st.markdown(display_math(answer))
            # Copying rendered math duplicates it (θθ); st.code's copy icon gives the source.
            with st.expander("Raw markdown (copy)"):
                st.code(answer, language="markdown", wrap_lines=True)
            if reasoning:
                with st.expander(f"Reasoning ({len(reasoning):,} chars)"):
                    st.text(reasoning)
        elif reasoning:
            st.info("No answer yet — preliminary result: the model's reasoning so far.")
            with st.container(height=400):
                st.text(reasoning)
        else:
            st.caption("No text streamed.")

    if run_clicked:
        st.session_state.results = {}
        st.session_state._last_render = 0.0

        def on_status(message: str) -> None:
            status_placeholder.info(message)

        def on_token_update(name: str, result: BenchmarkResult) -> None:
            now = time.monotonic()
            if now - st.session_state._last_render < 0.5:
                return
            st.session_state._last_render = now
            st.session_state.results[name] = result
            chart_placeholder.plotly_chart(
                make_figure(st.session_state.results, st.session_state.model_colors), width="stretch"
            )
            render_answers(st.session_state.results, streaming=name)

        try:
            results = run_managed_suite(
                specs,
                duration_s=None if run_to_answer else duration_s,
                poll_interval_s=poll_interval_s,
                llama_binary=Path(llama_binary) if llama_binary else None,
                log_dir=RESULTS_DIR,
                prompt=prompt,
                on_token_update=on_token_update,
                on_status=on_status,
            )
        finally:
            stop_all_servers()

        for r in results:
            st.session_state.results[r.model_name] = r
            if r.error:
                st.error(f"**{r.model_name}** failed: {r.error}")
            if r.gpu_cleanup_warning:
                st.warning(
                    f"**{r.model_name}**: {r.gpu_cleanup_warning}. Something outside this run is holding VRAM — "
                    f"treat the next model's memory figure as contaminated."
                )

        for r in results:
            if r.gpu_placement:
                st.caption(f"{r.model_name} — GPU placement: {r.gpu_placement}")

        for r in results:
            share = reasoning_share(r.token_events)
            if share >= 0.99 and not run_to_answer:
                st.warning(
                    f"**{r.model_name}**: every streamed token was *reasoning* — it thought for the whole "
                    f"{duration_s}s window and never reached its answer. That tok/s is thinking throughput; "
                    f"raise the duration to also capture answer tokens."
                )
            elif share > 0:
                st.caption(f"{r.model_name}: {share:.0%} of streamed tokens were reasoning tokens.")

        if not any(r.error for r in results):
            status_placeholder.success(f"Done. Results saved under {RESULTS_DIR}/")
        chart_placeholder.plotly_chart(
            make_figure(st.session_state.results, st.session_state.model_colors), width="stretch"
        )
        render_answers(st.session_state.results)
    elif st.session_state.results:
        chart_placeholder.plotly_chart(
            make_figure(st.session_state.results, st.session_state.model_colors), width="stretch"
        )
        render_answers(st.session_state.results)
