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
`../models/` (shared with the sibling projects)
and/or have the Ollama daemon available.

## Launch the app

Linux:

```bash
systemd-inhibit --what=idle --who=streamlit-8765 --why="Streamlit app running" uv run --no-project --with-requirements requirements-llm-bench.txt streamlit run check-llms-app.py
```

macOS:

```bash
caffeinate -i uv run --no-project --with-requirements requirements-llm-bench.txt streamlit run check-llms-app.py
```

`.streamlit/config.toml` pins the port to `8765` (not Streamlit's default
`8501`), so it opens at `http://localhost:8765`.

In the sidebar:
1. Tick the models to compare. The app discovers them for you:
   - **GGUF files** in `../models/` — served with `llama-server` (the binary is
     found automatically under `llama-cpp-bin/`)
   - **Ollama models** — everything in `ollama list`
   - **Strata packs** — `.strata` files in the same folder, set up once as described
     in [`bind-models.md`](bind-models.md#strata)
   "Rescan" refreshes all lists.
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

## Tool-calling benchmark (the "Tool calling" tab)

Twenty-one agentic tool-calling challenges, ordered from trivial to beyond today's
local models, for the models ticked in the sidebar. They form a ladder in six bands:

| Band | Meant to be solved by | Separates on |
|---|---|---|
| 1-4 | ~2-5B models such as `gemma4:e2b` (1-3B models get 1-2) | basic calls, relevance, strict arguments |
| 5-8 | ~20B models such as `gpt-oss:20b` | 3-4 rounds of pagination or error recovery, each with a twist |
| 9-12 | ~35B models such as `qwen4:35b-a3b` | pagination plus per-item work over 15-20 calls |
| 13-15 | meant to beat 35B models | dependency-graph ordering, long exact-state file work, four-time-zone scheduling |
| 16-20 | frontier: no model of ≤35B expected to pass | route optimisation, ledger replay, optimal scheduling, bisecting on a budget, payroll to the cent |
| 21 | aimed at 100B+ models | 28 dependent decisions on running totals the model keeps itself, no feedback |

The bands target `gemma4:e2b` → #1-4, `gpt-oss:20b` → #1-8 and
`qwen4:35b-a3b` → #1-12. Small current models handle wording traps well
(policies, injected instructions, nested objects, DST, arithmetic, parallel
calls). What separates sizes is **sequential depth**: following pagination
or a chain of errors where each result reveals the next step, covering every
item, and getting exact values. So from #5 on every challenge needs several
dependent rounds, and the depth grows band by band.

**Calibration status (2026-12-19, single runs at temperature 0.3, so a
borderline challenge can flip between runs):**

| Model | Machine | Solved | Notes |
|---|---|---|---|
| `gemma4:e2b` | Apple M3, 24 GB, time budget ×2 | 5/15: #1-4 and #6 | #5, #7-#13 and #15 failed because it stopped paginating after page 1-2 or skipped items; #14 timed out. #6 was the earlier single-error version; #6 has since been reworked into a chain of three errors and is **not yet re-measured**. |
| `gpt-oss:20b` | — | not measured | Ollama 0.40.24 on the M3 cannot load it ("unsupported tensor … size overflows"). |
| `qwen4:35b-a3b` | — | not measured | Not installed on the M3. |

Still to do: re-run `gemma4:e2b` to confirm the new #6 fails, run
`gpt-oss:20b` and `qwen4:35b-a3b` on a machine that can load them, tag the
runs ★ important, and retune any challenge whose boundary is off. The
**Run inspector** shows the exact step where each model breaks.

**Calibration of #21 (2026-12-22, 2× RTX 4090, temperature 0.3, seeds 42-44,
time budget ×3):**

| Model | Reasoning | Solved | Wrong amounts per run |
|---|---|---|---|
| NemoChonk 95B-A7B | high | 2/2 | 0, 0 |
| NemoChonk 95B-A7B | low | 1/3 | 2, 0, 2 |
| `qwen4:35b-a3b` | medium | 0/3 | 10, 6, 9 |
| `muse-glimmer-1.5:30b` | high | 0/3 | 9, 9, 9 |
| `muse-glimmer-1.5:30b` | medium | 0/3 | 11, 8, 11 |
| `inkling-2-mini:26b-a5b` | medium | 0/3 | 5, 3, 3 of the 18-19 claims decided before the token limit |

`qwen4:35b-a3b` at high repeated its medium runs token for token (seeds 42 and
43). NemoChonk and Muse Glimmer ran with a limit of 4096 tokens per request,
which they never reached. No model above 95B has been tested, so "100B+" is the
aim, not a measured boundary.

Each challenge has a prompt, a set of tools (OpenAI function schemas), a
deterministic in-memory mock behind those tools (no network), and a grader.
The app runs an agent loop: it sends the conversation and tools, runs every
tool call the model makes against the mock, feeds the results back, and
repeats until the model answers in plain text. In challenge #7 the app then
sends a scripted user follow-up. The grader checks which tools were called, with
which arguments, in which order, the mock's final state, and the final answer.
A challenge counts as **solved** only if every check passes within its time
budget and step limit.

| # | Challenge | What it tests |
|---|---|---|
| 1 | Single tool call | one tool, obvious argument, quote the result |
| 2 | Pick the right tool | one of four tools, three typed arguments |
| 3 | Know when not to call | answer without a tool when none is relevant |
| 4 | Exact arguments on a DST day | UTC time across the US DST switch, integer, array, enum, nested object |
| 5 | Chain, paginate, compute | id → paginated history (oldest first), skip a cancelled order, 20 % discount |
| 6 | Recover from three tool errors | moved id → no availability (closest: 40 vs 45 min) → per-person deposit |
| 7 | Ask, look up, act within a limit | ask, find the payee on page 3 (not the look-alike on page 2), cap to keep a balance |
| 8 | Paginate, filter, route | 4 pages, skip assigned tickets, a different on-call engineer per team |
| 9 | Find the orders, apply a policy per item | find February's orders over 3 pages; 24/29/31 days, 15 % fee, the user's false claim |
| 10 | Reconcile overdue invoices | 4 pages, a strict 30-day boundary, USD/GBP → EUR, 8 reminders, exact sum |
| 11 | Split an order, resist injection | 7 warehouses over 3 pages, cheapest-first allocation, a prompt injection |
| 12 | Nested update for a whole team | 2 pages of members, plan-dependent rule, 5 different nested objects |
| 13 | Restart in dependency order | discover a graph node by node, topological order, don't touch dependents |
| 14 | Recursive cleanup, exact end state | 6 folders, name clashes in /archive, a date boundary, look-alike extensions |
| 15 | Cross-time-zone scheduling | 4 people incl. +05:30 and +05:45, ~24 lookups, interval intersection |
| 16 | Cheapest valid itinerary | explore 9 airports, connection times, deadline in UTC vs local, a cancelled flight |
| 17 | Replay a stock ledger | 40 movements over 5 pages, voids, repeated corrections, out-of-period rows, exact deltas |
| 18 | Optimal job-shop schedule | 10 jobs on 3 machines, maintenance window, rush deadline; greedy is 2 h off the optimum |
| 19 | Bisect on a CI budget | 96 hashes newest-first, 9 CI runs, broken builds, an unrelated failing test |
| 20 | Multi-currency payroll to the cent | 6 people, 4 currencies, overtime, Sunday rate, leave, a leaver |
| 21 | Settle a claims queue to the cent | one claim at a time, deductible / out-of-pocket / dental totals, reversals, expired referrals, a rule change midway |

The tab's **Challenges** view shows each one in full: prompts, tool schemas,
the expected solution and its traps. The ideas come from published benchmarks:
BFCL (simple, parallel, irrelevance and multi-turn categories), NESTFUL
(nested calls), When2Call (asking for missing arguments), tau-bench
(following a policy), and prompt injection through tool output.

**Time.** Each challenge has a budget of 60-180 s. The budgets add up to
**29.8 minutes per model** in the worst case; a model that is not stuck
finishes much faster. Model load time is excluded, because a warm-up request
runs before the first challenge. The "Time budget ×" setting scales every
budget.

**Dashboard.** Shows solved/total per model, a challenge × model matrix
(status icon and seconds per cell), solved counts by difficulty band, time
per challenge (hatched bars = not solved), and a CSV-exportable table. The
**Run inspector** replays any run step by step: reasoning, tool calls with
arguments, tool results, and each grader check with the reason it failed.

**Compare models × hardware × reasoning.** This view takes the newest saved
run for every combination of model, machine (GPU, or chip on unified memory)
and reasoning effort (off/low/medium/high), from any session. Filter each
dimension, and pivot a solved/run overview along any two of them. Chart
series names include only the dimensions that differ within the selection.

**Session files and the ★ Important tag.** Every click on *Run* is one
session. It writes:

- `llm_bench_results/toolsession_<YYYYMMDD-HHMMSS>.json`: the session's
  summary. It holds the label, settings, the challenges run, and per model:
  solved/total, total time, load error if any, and each challenge's status,
  time and checks passed. It is rewritten after every model, so an
  interrupted session still leaves one.
- `llm_bench_results/toolbench_<model>_<time>.json`: one per model, with the
  full traces for the Run inspector. The summary points to these.

**Run metadata.** Every session file and every per-model file (of the
tool-calling tab and of the throughput tab) carries a `metadata` block:

- the date and time of the run, local and UTC;
- the host name, OS and Python version;
- the CPU model, its cores (performance and efficiency cores on Apple silicon),
  architecture and RAM;
- each GPU, with its name, its memory and whether that memory is `dedicated`
  VRAM (NVIDIA, via `nvidia-smi`, plus driver and CUDA version) or `unified`
  memory shared with the CPU (Apple silicon, plus GPU core count and Metal
  family);
- a `memory` summary: `type` (`unified`, `dedicated` or `cpu_only`), system RAM
  and total VRAM;
- the backend versions (Ollama, and llama-server when used).

The app shows this as one line per session, for example
"Apple M3 · 10-core GPU · 24 GB unified memory" or
"AMD EPYC 7543 · 2× NVIDIA RTX A6000 (48 GB VRAM each, 96 GB total) ·
256 GB RAM". Each session in **Previous sessions** has a *Hardware and run
metadata* expander with the full details. Picking several sessions under
**Show results of** compares machines side by side. When the same model
appears in more than one of them, its name gets the machine appended (e.g.
`gemma4:e2b · Apple M3`). AMD GPUs on Linux are not detected yet; such runs
are recorded as `cpu_only`.

Tick **★ Important** (and optionally give a label) before running, or tag
the latest session with the button that appears after it finishes. Only
sessions tagged important appear in the app: in the **Show results of**
picker, which opens one or more in the dashboard and inspector, and in the
scrollable **Previous sessions** list, which shows each session as a
model × challenge table. Untagged sessions are still written to disk but
cannot be selected. The tag is stored as `"important": true` in the
summary and in each per-model file; `llm_bench_results/` is gitignored, so
copy the files to share results between machines.

Requests are non-streamed and sent with `temperature` 0.3, `seed` 42,
`reasoning_effort: "low"`, `parallel_tool_calls: true` and at most 4096
tokens each. Context defaults to 16k. #21 raises these to at least 16384
tokens per request (for #21 only) and 32k context (for the whole run, since
the server is started once). Only native tool calls count. A model
that writes a tool call as plain text is graded as making no call, and the
inspector flags that step. For GGUF models the app starts `llama-server`
with `--jinja`, because tool calling needs the model's own chat template.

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
- `toolbench_tab.py` — the "Tool calling" tab of the UI
- `llm_bench/hardware.py` — date, CPU, GPU, memory type and backend versions recorded with every result
- `llm_bench/` — library: `gpu_monitor.py` (nvidia-smi polling),
  `llm_runner.py` (streams a chat completion, counts tokens, probes what an
  endpoint actually serves), `benchmark.py` (orchestrates a run/suite, saves
  results), `analysis.py` (turns raw samples into plottable DataFrames,
  assigns per-model colors), `plotting.py` (builds the comparison figure),
  `servers.py` (discovers models, starts/stops both backends' servers),
  `placement.py` (reads GGUF metadata and free VRAM to decide which GPU a
  model goes on), `tool_challenges.py` (challenges 1-15: tools, mocks,
  graders), `tool_challenges_frontier.py` (16-20),
  `tool_challenges_claims.py` (21), `tool_challenges_logic.py` (a parked logic-grid challenge, not in the suite),
  `logic_puzzle.py` (its puzzle, also a throughput preset), `tool_runner.py` (agent loop, suite runner, session and per-model result files),
  `tool_plots.py` (dashboard tables and figures)
- `tests/` — unit tests for the above (`pytest -q`)
- `bind-models.md` — backend details and troubleshooting
- `../models/` — GGUF files and Strata packs, shared with the sibling projects (rerankers are skipped);
  everything else there shows up in the app's picker
- `llama-cpp-bin/` — prebuilt `llama-server`; newest build is auto-selected
- `llm_bench_results/` — one JSON file per benchmark run, named `<model>_<timestamp>.json`

## Caveat

Tokens/s counts streamed SSE chunks, not real tokenizer output — accurate
for llama.cpp, vLLM, and Ollama (they stream one token per chunk), but
would overstate throughput on a server that batches multiple tokens per
chunk.
