# Binding models into check-llms-app.py

`check-llms-app.py` talks to any **OpenAI-compatible** `/v1/chat/completions`
endpoint. Every backend below just needs to expose that, then you add it in
the app's sidebar with:

- **Base URL** — the server root, ending in `/v1`
- **Model id** — whatever string that server expects in the `model` field
- **API key** — usually blank for local servers

All commands below assume your shell is in `local-llm-testing/` (i.e. run
`cd local-llm-testing` first if you're at the repo root).

| Backend | Default base URL | Model id | GPU offload |
|---|---|---|---|
| llama.cpp `llama-server` | `http://localhost:8080/v1` | ignored (loads whatever `-m` points at) | `-ngl 999` |
| Ollama | `http://localhost:11434/v1` | the `ollama list` tag, e.g. `qwen3.8-27b` | automatic |
| Strata | started by the app on a free port | the pack's name | automatic (VRAM + RAM) |
| vLLM | `http://localhost:8000/v1` | the `--served-model-name` / HF repo id | `--tensor-parallel-size N` |
| LM Studio | `http://localhost:1234/v1` | the loaded model's id | automatic (GUI toggle) |

## llama.cpp (`llama-server`)

Used for the GGUF quants downloaded into `../KB_BS_local-wiki-he/models/` (e.g. Qwen3.8-27B).

```bash
cd llama-cpp-bin/llama-b10754
LD_LIBRARY_PATH=. ./llama-server \
  -m ../../../KB_BS_local-wiki-he/models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 999 \
  --host 127.0.0.1 --port 8080
```

- `-ngl 999` offloads every layer to GPU; with 2+ GPUs visible, llama.cpp
  splits layers across them automatically (Vulkan backend here, since no
  CUDA toolkit/cmake is installed — see `llama-cpp-bin/` for the binary).
  **That automatic split is usually the wrong default** — add
  `--device Vulkan1` to keep the model on one card. See
  [GPU placement](#gpu-placement-one-card-unless-the-model-cannot-fit).
- `--host 127.0.0.1` keeps it local-only. Use `0.0.0.0` only if another
  machine needs to reach it, and only if you understand the exposure.
- `model` field is ignored server-side — any id works in the app (e.g.
  `qwen3.8-27b`).
- Sanity check before wiring it into the app:
  ```bash
  curl -s http://localhost:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"hi"}],"max_tokens":20}'
  ```

### One llama-server = one model = one port

`llama-server` loads exactly the file given by `-m` and **ignores the
`model` field** in requests. It has no concept of switching models. So if
you bind two entries to the same `llama-server`, both benchmark the *same*
model and you get two identical curves under two different names — with no
error, because nothing is technically wrong from the server's side.

Wrong — both of these hit whatever is loaded on 8080:

```
qwen3.8-27b   http://localhost:8080/v1
gemma-4-e4b   http://localhost:8080/v1      <-- silently serves qwen
```

Right — one server per model, each on its own port:

```bash
# terminal 1
LD_LIBRARY_PATH=. ./llama-server -m ../../../KB_BS_local-wiki-he/models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 999 --host 127.0.0.1 --port 8080

# terminal 2
LD_LIBRARY_PATH=. ./llama-server -m ../../../KB_BS_local-wiki-he/models/gemma-4-E4B-it-Q4_K_M.gguf \
  -ngl 999 --host 127.0.0.1 --port 8081
```

```
qwen3.8-27b   http://localhost:8080/v1
gemma-4-e4b   http://localhost:8081/v1
```

The app guards against this: it queries `/v1/models` on each endpoint, and
when a single-model endpoint serves two differently-named entries it fails
the run loudly instead of reporting a bogus comparison. After each run,
"What each endpoint actually served" shows the real file per model.

**Running both at once needs the VRAM for both.** At `-c 8192` Qwen3.8-27B
Q4_K_XL holds ~19 GB and gemma-4-E4B ~5.7 GB, so both do fit on the pair —
but only by splitting each one, which is slower than giving each a card to
itself (see below). At the model's full `-c 131072` the Qwen KV cache alone
is ~35 GB and nothing else fits. Either stop one server before benchmarking
the other (sequential, cleanest for memory readings), or give each a
smaller context so both fit.

## GPU placement: one card unless the model cannot fit

Splitting a model across both 4090s does **not** make generation faster. A
layer split runs the cards *sequentially* — each idles while the other
works, and every token crosses PCIe between them. It buys capacity, not
speed. Measured on this box at `-c 8192`, `llama-b10754`, Vulkan:

| Model | Split across both | Pinned to one card |
|---|---|---|
| gemma-4-E4B-it-Q4_K_M | 94 tok/s (2.96 + 2.73 GB, util 52 % + 33 %) | **170 tok/s** (4.2 GB, util 84 %) |
| Qwen3.8-27B-UD-Q4_K_XL | 29 tok/s (9.0 + 10.1 GB, util 61 % + 36 %) | **44 tok/s** (17.6 GB, util 93 %) |

Note what utilization does *not* tell you: the split's two cards sum to
~85 % for gemma and the pinned card sits at 84 %, yet the pinned run is 1.8×
faster. `utilization.gpu` is a duty cycle — the fraction of sampled time
some kernel was resident — not a measure of work done, and in a split much
of that time is one card waiting on the other. Power draw is the better
proxy.

Pinning also *saves* memory (4.2 GB vs 5.7 GB for gemma): a split allocates
compute buffers on both cards.

Pin with `--device`, using the names from `--list-devices`:

```bash
LD_LIBRARY_PATH=. ./llama-server --list-devices
#   Vulkan0: NVIDIA GeForce RTX 4090 (24564 MiB, 22987 MiB free)
#   Vulkan1: NVIDIA GeForce RTX 4090 (24564 MiB, 23163 MiB free)

LD_LIBRARY_PATH=. ./llama-server -m ../../../KB_BS_local-wiki-he/models/gemma-4-E4B-it-Q4_K_M.gguf \
  -ngl 999 -c 8192 --device Vulkan1 --host 127.0.0.1 --port 8081
```

`check-llms-app.py` does this for you. Sidebar → "llama.cpp server options"
→ **GPU placement**, default **Auto**: it reads free VRAM from
`--list-devices`, estimates what the model needs (GGUF weights + f16 KV
cache for the chosen `-c` + ~1 GB of compute buffers), and pins to the
emptiest card that fits with 1 GB to spare. Only when no single card fits
does it fall back to a split. If the estimate is too optimistic and the
pinned server dies while loading, the app retries split automatically and
keeps the failed attempt's log as `<model>.server.pinned-failed.log`. The
placement used is recorded in each run's result JSON as `gpu_placement`.

### Ollama: the app runs its own daemon

The system service runs as `User=ollama` under systemd, so its environment
can only be changed with root — and changing it would disrupt everything
else on `:11434`. Instead the app starts a **second** `ollama serve` on a
spare port (11435+) against the same model store, benchmarks against that,
and kills it afterwards. Same lifecycle it already gives `llama-server`.

The env it sets:

| Variable | Why |
|---|---|
| `OLLAMA_HOST=127.0.0.1:<free port>` | doesn't collide with the system daemon |
| `OLLAMA_MODELS` | the store with the most manifests (here `/usr/share/ollama/.ollama/models`, world-readable, so no copy needed) |
| `CUDA_VISIBLE_DEVICES` | the actual pin, set only when a card was chosen |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | CUDA orders devices *fastest-first* by default, which need not match nvidia-smi's PCI order — without this, index 1 can select GPU 0 |
| `OLLAMA_VULKAN=0` | **required.** Ollama offers each card through CUDA *or* Vulkan. Hiding one from CUDA alone makes it reappear as a Vulkan device and load there |
| `OLLAMA_SCHED_SPREAD=0` | prefer the fewest GPUs |
| `OLLAMA_NUM_PARALLEL=1` | the system daemon runs 4, which divides the KV cache across four slots — not what a single-stream benchmark should measure |
| `OLLAMA_CONTEXT_LENGTH` | matches llama.cpp's `-c`; left alone Ollama uses the model's maximum (131072 for gemma4), which is not comparable |

If that daemon can't start (no `ollama` on `PATH`, port taken), the app says
so and falls back to the shared daemon on `:11434` — unpinned, but the run
still completes. Its log is `<model>.ollama.log` in `llm_bench_results/`.

`OLLAMA_VULKAN=0` does not change which backend gets used in the normal
case: with both cards visible Ollama already picks CUDA (`CUDA0` = PCI
`01:00.0`, `CUDA1` = `02:00.0`). It only stops Vulkan from re-exposing a
card that `CUDA_VISIBLE_DEVICES` was meant to hide.

### Backends compared at matched settings

Once both backends are pinned to one card and run at the same `-c 8192`,
the earlier gap between them almost disappears — it was placement and
context, not CUDA vs Vulkan:

| Setup | tok/s |
|---|---|
| Ollama, shared daemon (split, `num_parallel=4`, ctx 131072) | 149 |
| Ollama, managed daemon (pinned, `num_parallel=1`, ctx 8192) | **164** |
| llama.cpp Vulkan, split across both cards, ctx 8192 | 94 |
| llama.cpp Vulkan, pinned to one card, ctx 8192 | **170** |

So llama.cpp on Vulkan slightly *beats* Ollama on CUDA here for the same
model. A CUDA build of llama.cpp may still be worth having, but it is not
what explained the original difference.

Ollama is the exception — it hosts many models behind one port and *does*
route by model id, so several entries legitimately share
`http://localhost:11434/v1` with different model ids.

## Ollama

If a model isn't published under an Ollama tag yet (true for brand-new
releases), import the **already-downloaded GGUF directly** instead of
pulling it again — Ollama can load any local GGUF via a `Modelfile`:

```bash
cat > /tmp/Modelfile <<'EOF'
FROM /home/he/ai/dev/langgraph/KB_BS_local-wiki-he/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
EOF
ollama create qwen3.8-27b -f /tmp/Modelfile
ollama run qwen3.8-27b   # first run loads it; Ctrl+D to exit the chat
```

Ollama serves its OpenAI-compatible API automatically once the daemon is
running (`ollama serve`, or it's already running as a service):

- Base URL: `http://localhost:11434/v1`
- Model id: exactly the tag you gave `ollama create` (`qwen3.8-27b` above)

For models already on the Ollama registry, skip the Modelfile and just:

```bash
ollama pull <name>:<tag>   # e.g. ollama pull qwen2.5:14b
```

Check `ollama list` for the exact tag string to use as the model id.

### Troubleshooting: `GGML_ASSERT(n_inputs < GGML_SCHED_MAX_SPLIT_INPUTS)`

Seen on this box with Ollama 0.31.1 and the **gemma4** architecture (both
`gemma4:e4b` and `gemma4:e2b`; `gemma3:4b` is unaffected). Ollama's internal
`llama-server` crashes at load and returns HTTP 500 — no tokens are ever
generated.

It's a GPU compute-graph scheduling limit, and it scales with how many
layers get offloaded. Measured thresholds for `gemma4:e4b`:

| `num_gpu` (layers on GPU) | Result | Throughput |
|---|---|---|
| 0 (CPU only) | works | ~14 tok/s |
| 20 | works | ~28 tok/s |
| **22** | **works (max)** | **~30 tok/s** |
| 23, 24, 25, 30, all | crashes | — |

Workaround — bake the layer cap into a derived model, so it applies through
the OpenAI-compatible endpoint too (which has no way to pass Ollama's
`num_gpu` option):

```bash
printf 'FROM gemma4:e4b\nPARAMETER num_gpu 22\n' > Modelfile
ollama create gemma4-e4b-gpu22 -f Modelfile
```

Then bind it with model id `gemma4-e4b-gpu22`. **Interpret its benchmark
results with care**: only 22 layers sit on the GPU, so it is not
apples-to-apples against a fully-offloaded model.

#### Better fix: use the text-only GGUF via llama.cpp instead

The crash is caused by Ollama's *packaging*, not the weights. Ollama's
`gemma4:e4b` blob is a **multimodal bundle** — 2,131 tensors, 9.61 GB, with
the vision (662 tensors) and audio (749 tensors) towers inside the single
GGUF, plus the per-layer embedding table left at BF16 (~5.65 GB).
Unsloth's `gemma-4-E4B-it-Q4_K_M.gguf` is **text-only**: 720 tensors,
4.98 GB, per-layer embeddings quantized to Q5_K. Same base model
(`google/gemma-4-E4B-it`), same architecture, same nominal Q4_K_M.

Mainline llama.cpp only implements the text-only gemma4 graph — it refuses
Ollama's file outright (`wrong number of tensors; expected 2131, got 720`),
which is why those extra 1,411 multimodal tensors only ever hit Ollama's
own code path, where they blow the graph-split limit under multi-GPU.

Measured on this box (both GPUs, llama.cpp b10754, `-ngl 999`):

| Setup | Full GPU offload? | Throughput |
|---|---|---|
| Ollama multimodal bundle | crashes above 22 layers | ~30 tok/s (capped) |
| Ollama, CPU only | n/a | ~14 tok/s |
| **unsloth text-only + llama.cpp** | **yes, split across both GPUs** | **~64 tok/s** |

So for benchmarking, serve the unsloth file with `llama-server` on its own
port and bind that instead — it's both faster and directly comparable to
other fully-offloaded models:

```bash
cd llama-cpp-bin/llama-b10754
LD_LIBRARY_PATH=. ./llama-server \
  -m ../../../KB_BS_local-wiki-he/models/gemma-4-E4B-it-Q4_K_M.gguf \
  -ngl 999 -c 8192 \
  --host 127.0.0.1 --port 8081
```

Bind as base URL `http://localhost:8081/v1` (model id can be anything).
Keep vision/audio only if you need them — that requires Ollama's bundle, or
llama.cpp's separate `mmproj-*.gguf` files.

## Strata

Runs `.strata` packs in `../KB_BS_local-wiki-he/models/`, e.g. Mistral's NemoChonk-Nano-95B-A7B
(47 GiB as *Ultra*). Experts that do not fit in VRAM run from RAM.

One-time setup per pack, after installing Strata itself (this downloads the
model's engine and tokenizer and writes a run config; it starts nothing):

```bash
strata install --family nemochonk --model Ultra --gguf-dir "$PWD/../KB_BS_local-wiki-he/models" \
  --vision none --mtp off --context 32768 --gpu 1 --no-start --no-browser --yes
```

The app finds that config in `~/.local/share/strata/install/` and starts
`strata serve` from a temporary copy with its own context size, port and GPU.
The config names the pack by its full path: after moving a pack, correct the path
there or run `strata install` again.

- **GPU choice:** Strata uses two cards only if *all* experts fit in their
  VRAM. By its own plan, on 2x 24 GB that is true for *Compact*
  (set it up with `--gpus 0,1`) but not for *Ultra*, which runs on one card
  plus about 27 GiB of RAM. The app picks the card with the most free memory.
- **Reasoning:** the model knows low, high and max. `medium` runs as high, and
  sending nothing means high.
- `strata launch --model-path <pack>` rejects the pack; use `strata install`.

## vLLM

Best for the original safetensors weights (BF16/FP8), not GGUF — vLLM's
GGUF support is still experimental. Needs a real CUDA toolkit build of
vLLM (not set up on this box yet).

```bash
vllm serve Qwen/Qwen3.8-27B \
  --tensor-parallel-size 2 \
  --port 8000
```

- Base URL: `http://localhost:8000/v1`
- Model id: the repo id you passed to `vllm serve`, unless overridden with
  `--served-model-name`
- `--tensor-parallel-size 2` splits the model across both GPUs

## LM Studio

Desktop GUI app (Mac/Windows/Linux); has a headless CLI (`lms server
start`) but is generally the odd one out on a headless Linux box — prefer
llama.cpp/Ollama here. If you do run it:

- Base URL: `http://localhost:1234/v1`
- Model id: whatever the LM Studio UI shows as loaded

## Adding one to the app

Sidebar → "Add model": paste the base URL + model id from the table above,
leave API key blank, pick a display name, then "Run benchmark".
