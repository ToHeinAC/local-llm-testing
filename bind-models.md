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
| vLLM | `http://localhost:8000/v1` | the `--served-model-name` / HF repo id | `--tensor-parallel-size N` |
| LM Studio | `http://localhost:1234/v1` | the loaded model's id | automatic (GUI toggle) |

## llama.cpp (`llama-server`)

Used for the GGUF quants downloaded into `models/` (e.g. Qwen3.8-27B).

```bash
cd llama-cpp-bin/llama-b10754
LD_LIBRARY_PATH=. ./llama-server \
  -m ../../models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 999 \
  --host 127.0.0.1 --port 8080
```

- `-ngl 999` offloads every layer to GPU; with 2+ GPUs visible, llama.cpp
  splits layers across them automatically (Vulkan backend here, since no
  CUDA toolkit/cmake is installed — see `llama-cpp-bin/` for the binary).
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
LD_LIBRARY_PATH=. ./llama-server -m ../../models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 999 --host 127.0.0.1 --port 8080

# terminal 2
LD_LIBRARY_PATH=. ./llama-server -m ../../models/gemma-4-E4B-it-Q4_K_M.gguf \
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

**Running both at once needs the VRAM for both.** Qwen3.8-27B Q4_K_XL alone
holds ~37 GB across the pair of 4090s, leaving too little for a second
model at full offload. Either stop one server before benchmarking the
other (sequential, cleanest for memory readings), or give each a smaller
context so both fit.

Ollama is the exception — it hosts many models behind one port and *does*
route by model id, so several entries legitimately share
`http://localhost:11434/v1` with different model ids.

## Ollama

If a model isn't published under an Ollama tag yet (true for brand-new
releases), import the **already-downloaded GGUF directly** instead of
pulling it again — Ollama can load any local GGUF via a `Modelfile`:

```bash
cat > /tmp/Modelfile <<'EOF'
FROM /home/he/ai/dev/langgraph/local-llm-testing/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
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
  -m ../../models/gemma-4-E4B-it-Q4_K_M.gguf \
  -ngl 999 -c 8192 \
  --host 127.0.0.1 --port 8081
```

Bind as base URL `http://localhost:8081/v1` (model id can be anything).
Keep vision/audio only if you need them — that requires Ollama's bundle, or
llama.cpp's separate `mmproj-*.gguf` files.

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
