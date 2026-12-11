# Check LLMs — local GPU & throughput benchmark

Benchmarks one or more locally-served LLMs side by side: GPU utilization,
memory used, fan speed (via `nvidia-smi`), and generation throughput
(tokens/s), plotted as time series in a Streamlit app.

## Setup

```bash
pip install -r requirements-llm-bench.txt
```

Needs `nvidia-smi` on `PATH` (for GPU stats). Servers are started by the app
itself, so nothing needs to be running beforehand — put GGUF files in
`models/` and/or have the Ollama daemon available.

## Launch the app

```bash
uv run --no-project --with-requirements requirements-llm-bench.txt streamlit run check-llms-app.py
```

`.streamlit/config.toml` pins the port to `8765` (not Streamlit's default
`8501`), so it opens at `http://localhost:8765`.

In the sidebar:
1. Tick the models to compare. The app discovers them for you:
   - **GGUF files** in `models/` — served with `llama-server` (the binary is
     found automatically under `llama-cpp-bin/`)
   - **Ollama models** — everything in `ollama list`
   "Rescan" refreshes both lists.
2. Set the prompt, duration-per-model, and (optionally) `-ngl`/`-c`/GPU
   placement for llama.cpp.
   Tick **Run until final answer** to ignore the duration and let each model
   finish; its answer then ends with the time it took.
   Every answer ends with its thinking vs answer token split. The total is
   the server's exact count; the split is estimated from the streamed chunks
   (marked `~`), since neither backend reports reasoning tokens separately.
3. "Run benchmark" — the chart updates live as each model runs.

Every request sends `reasoning_effort: "low"`, so reasoning models still
think, but at low effort. What "low" does depends on the model:
- **Qwen3.8 GGUF (llama.cpp)** and **qwen4 (Ollama)**: a real low level.
- **Gemma 4, qwen3.5**: thinking is only on/off, so "low" just turns it on.
- **Models that can't think** (e.g. gemma3): Ollama rejects the field, and
  the app retries without it.

Each model keeps one fixed color across all four chart panels for the rest
of the session. GPU0 vs GPU1 lines for the same model are distinguished by
line style (solid/dashed), not color.

### Why the app manages the servers

**Only one model is ever loaded at a time.** For each model in turn the app
starts its server, waits for `/health`, benchmarks it, shuts the server
down, and waits for GPU memory to fall back to its pre-run baseline before
starting the next one.

That is not a convenience — it is what makes the numbers comparable. Two
servers left running both hold VRAM, and llama.cpp silently reduces the
second one's GPU offload to fit whatever is left. Measured here: with
Qwen3.8-27B holding 35.3 GB, gemma-4-E4B got only 4.44 GB on GPU for a
4.98 GB model, leaving part of it on CPU and roughly halving its throughput
(63.7 tok/s alone vs ~36 while sharing) — plus a much steeper decay with
context, because CPU-side attention scales badly.

Per backend:
- **llama.cpp** — a `llama-server` is spawned on a free port, then
  terminated (SIGTERM, escalating to SIGKILL) when the model is done.
- **Ollama** — the system daemon can't be stopped or reconfigured without
  root, so the app evicts every model it holds (`keep_alive: 0`) and then
  runs its *own* `ollama serve` on a spare port against the same model
  store, killed when the model is done. Equivalent isolation and the same
  GPU/context control as llama.cpp, without touching the service.

Spawned servers are tracked and stopped on exit and via "Stop app", so a
run can't strand one holding tens of GB of VRAM.

Endpoints the app doesn't manage (vLLM, LM Studio, a remote box) aren't in
this flow — see [`bind-models.md`](bind-models.md) for those, and mind that
anything else holding VRAM will skew results.

### One GPU per model, unless it cannot fit

By default the app keeps each llama.cpp model on a **single** GPU. Splitting
layers across cards does not speed up single-stream decoding — the cards run
in sequence, each idle while the other works, and every token crosses PCIe.
Measured here at `-c 8192`: gemma-4-E4B 94 → **170 tok/s** and Qwen3.8-27B
29 → **44 tok/s** when pinned instead of split.

"GPU placement" in the sidebar picks the emptiest card that fits the model's
estimated footprint (weights + KV cache for the chosen context + compute
buffers), and splits only when none does; a pinned server that dies while
loading is retried split automatically. Override with "Force one GPU" or
"Split across all GPUs". Each result JSON records the placement used under
`gpu_placement`. Details and the equivalent `--device` flags are in
[`bind-models.md`](bind-models.md#gpu-placement-one-card-unless-the-model-cannot-fit).

**This covers Ollama too.** Its system service runs as another user under
systemd, so its environment can't be changed without root — and changing it
would disrupt anything else using `:11434`. Instead the app starts its own
`ollama serve` on a spare port against the same model store, pinned with
`CUDA_VISIBLE_DEVICES` and matched to the same context size, and stops it
afterwards; if that daemon can't start it falls back to the shared one and
says so. The exact env and the reason each variable is needed are in
[`bind-models.md`](bind-models.md#ollama-the-app-runs-its-own-daemon).

## Interpreting results

**Tok/s is not one number — it decays with context length.** Every token
generated lengthens the KV cache that attention must read for the *next*
token. How steeply that bites depends on the model:

- A large dense model fully on GPU (Qwen3.8-27B) is dominated by its weight
  matmuls; attention over a few hundred tokens is a rounding error, so its
  curve looks flat over a 30 s window.
- A small model (gemma-4-E4B, ~4B active) does far less weight math per
  token, so attention is a much larger share of its work and the curve
  visibly bends down. It also generates faster, so it reaches long context
  sooner within the same window.

Measured here for gemma-4-E4B: ~50-65 tok/s at ~10 tokens of context, ~36
at ~1.2k, ~26-29 at ~3.5k — with the 3.5k figure slow from the very first
token, which is what proves it is context and not elapsed time.

So: compare models at **matched context**, and read the time series rather
than a single headline number.

**Verifying offload.** The app runs one model at a time so this shouldn't
bite, but if you also have servers running by hand, check where a model
actually sits:

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

If a server's GPU memory is less than its model file, it is partly on CPU
and its numbers are not comparable to a fully-offloaded run.

## Stopping the app

Use the sidebar's "Stop app" button — it sends `SIGTERM` to its own
process. Don't kill it by port; that risks taking down unrelated
forwarded/SSH connections on the same machine.

## Project layout

- `check-llms-app.py` — the Streamlit UI
- `llm_bench/` — library: `gpu_monitor.py` (nvidia-smi polling),
  `llm_runner.py` (streams a chat completion, counts tokens, probes what an
  endpoint actually serves), `benchmark.py` (orchestrates a run/suite, saves
  results), `analysis.py` (turns raw samples into plottable DataFrames,
  assigns per-model colors), `plotting.py` (builds the comparison figure),
  `servers.py` (discovers models, starts/stops both backends' servers),
  `placement.py` (reads GGUF metadata and free VRAM to decide which GPU a
  model goes on)
- `tests/` — unit tests for the above (`pytest -q`)
- `bind-models.md` — backend details and troubleshooting
- `models/` — GGUF files; everything here shows up in the app's picker
- `llama-cpp-bin/` — prebuilt `llama-server`; newest build is auto-selected
- `llm_bench_results/` — one JSON file per benchmark run, named `<model>_<timestamp>.json`

## Caveat

Tokens/s counts streamed SSE chunks, not real tokenizer output — accurate
for llama.cpp, vLLM, and Ollama (they stream one token per chunk), but
would overstate throughput on a server that batches multiple tokens per
chunk.
