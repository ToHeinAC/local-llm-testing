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
streamlit run check-llms-app.py
```

`.streamlit/config.toml` pins the port to `8765` (not Streamlit's default
`8501`), so it opens at `http://localhost:8765`.

In the sidebar:
1. Tick the models to compare. The app discovers them for you:
   - **GGUF files** in `models/` — served with `llama-server` (the binary is
     found automatically under `llama-cpp-bin/`)
   - **Ollama models** — everything in `ollama list`
   "Rescan" refreshes both lists.
2. Set the prompt, duration-per-model, and (optionally) `-ngl`/`-c` for
   llama.cpp.
3. "Run benchmark" — the chart updates live as each model runs.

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
- **Ollama** — the daemon is shared and can't be stopped without root, so
  the app evicts every other loaded model first (`keep_alive: 0`), then
  unloads the benchmarked model afterwards. Equivalent isolation without
  touching the service.

Spawned servers are tracked and stopped on exit and via "Stop app", so a
run can't strand one holding tens of GB of VRAM.

Endpoints the app doesn't manage (vLLM, LM Studio, a remote box) aren't in
this flow — see [`bind-models.md`](bind-models.md) for those, and mind that
anything else holding VRAM will skew results.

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
  `servers.py` (discovers models, starts/stops each backend)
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
