# colab-neon

One project that runs **the same code** on an A100, an L4, a T4, a G4, a TPU v6e
or a plain CPU, survives Colab session cuts, and exposes **zero network ports**.

- **Target model:** `Qwen/Qwen4-35B-A3B` (MoE, 35B total / 3B active, image-text-to-text).
- **Weights:** pre-quantized GGUF from `unsloth/Qwen4-35B-A3B-GGUF` (real sizes resolved
  from the HF API, not invented): Q6_K_XL 52.21 GB, Q5_K_M 42.38 GB, Q4_K_XL 36.24 GB,
  **Q4_K_M 35.18 GB**, Q3_K_XL 30.88 GB, Q3_XXS 28.74 GB, plus `mmproj-BF16.gguf` 0.90 GB.
- **Runtime:** prebuilt `llama.cpp` nightly binaries, `llama-server` bound to `127.0.0.1` only.
- **UI:** inline `ipywidgets` (no Gradio, no share link, no ngrok, no tunnel, no SSH).

## Boot on each accelerator

```bash
# once, in any runtime
pip install -e ".[test]"          # or: pip install "git+https://github.com/pindo43-tech/colab-neon.git"
export NEON_HOME=/content/colab-neon/state

python -m neon status             # hardware, models, binaries, server — never crashes
python -m neon plan --json        # backend/quant/ctx/ngl/threads + the reason string
python -m neon pull               # resumable GGUF download (Range + sha256 verify)
python -m neon serve --background # llama-server on 127.0.0.1:8090 (cold load ~115 s)
python -m neon chat -p "hello"    # streams tokens (reasoning printed separately)
python -m neon ui                 # or open NEON.ipynb and run cell 4 inline
python -m neon export --out state.zip
```

`NEON.ipynb` is exactly five cells: install/bootstrap, status+plan, pull, inline
UI, export state. Everything the CLI does is the same Python API the notebook calls.

### What the planner picks (size-driven, not a hardcoded table)

| VRAM | Selected quant | Size | Behaviour |
|------|----------------|------|-----------|
| 80–96 GB | Q6_K_XL | 52.21 GB | all layers on GPU |
| 48–79 GB | Q5_K_M | 42.38 GB | all layers on GPU |
| 40 GB (A100-SXM4) | **Q4_K_M** | **35.18 GB** | all layers on GPU, ngl=99, ctx=4096 |
| 20–39 GB (L4 24 GB) | Q3_K_XL | 30.88 GB | partial offload (≈68% resident) |
| 16 GB (T4) | Q3_K_XL | 30.88 GB | partial offload, tight-VRAM warning |
| TPU v6e / CPU | Q3_K_XL | 30.88 GB | CPU fallback, `threads=cpu_count` |

Why the A100 lands on Q4_K_M: budget = `40 GB × 0.92 − 1.0 GB KV/compute reserve`
= 35.8 GB. Q4_K_M (35.18 GB) fits; Q4_K_XL (36.24 GB) and Q5_K_M (42.38 GB) are
rejected, and the plan's `reason` string states exactly that. Vision adds the
0.90 GB `mmproj-BF16.gguf`, still inside 40 GB (est 37.09 GB).

**TPU is honest:** llama.cpp has no TPU backend, so a TPU v6e runtime is detected,
HBM is reported, and the plan *explicitly* falls back to CPU:
`warning="llama.cpp has no TPU backend; running on CPU with N threads"`. It does
not pretend JAX/PyTorch-XLA is being used for inference.

## Costs (CU/hr, measured on Colab)

| Accelerator | CU/hr | Notes |
|---|---|---|
| A100-SXM4-40GB | 8.16 | 40 GB VRAM, 83 GB RAM, 236 GB disk, 12 vCPU |
| L4 | 2.33 | ~24 GB VRAM, slower but much cheaper |
| TPU v6e1 | — | 33.5 GB HBM, 181 GB RAM, 2 vCPU (CPU fallback for llama.cpp) |
| T4 / G4 | region-dependent | 16 GB / RTX PRO 6000 96 GB |

Sessions max out at 12 h (24 h only with Pro+/Ultra background execution).
Everything long-running is a resumable job, so a cut session costs you only the
current item.

## Why these exact llama.cpp flags

Measured on the A100, not guessed:

- **`--fit off` is mandatory.** llama.cpp enables auto-fit by default; with
  `-ngl 99` alone it kept ~23.8 GB resident and produced **1.16 tok/s**. Adding
  `--fit off` gave **69.5 tok/s** at the same residency. `LlamaServer` always
  emits `--fit off`.
- **CUDA 12.8 build, not 13.5.** `llama-...-ubuntu-cuda-13.5-x64` aborts on
  A100/sm_80 inside `ggml_cuda_kernel_can_use_pdl` (PDL is Hopper+). The 12.8
  build plus `cudart-...-cuda-12.8-x64` works on driver 580.82.07.
- **`LD_LIBRARY_PATH` trap.** If `/usr/lib64-nvidia` is missing,
  `libcuda.so.1` stays unresolved, llama.cpp loads **zero backends**,
  `--list-devices` prints `(none)` and it silently runs on CPU (~7 tok/s).
  `ensure_backend()` builds `<llama_dir>:<cudart_dir>:/usr/lib64-nvidia` and
  asserts a `CUDA0:` device before serving; otherwise it raises with a clear
  message instead of silently degrading.
- **`-fa on`** (flash attention) is part of the verified invocation, and
  `--mmproj` is passed whenever vision is planned so image prompts work.
- **Do not set `GGML_CUDA_NO_PDL`** with the 12.8 build: it contains no PDL code,
  so the variable is unnecessary. The 13.5 build is the one with the A100 abort.
- **Reasoning models need headroom.** Qwen4 can fill `reasoning_content` and
  return empty `content` at low `max_tokens`; the client prints reasoning
  separately and defaults to 512 tokens.

## Production cascade: vLLM first, GGUF always available

`neon.provision` is the idempotent `colab new` state machine. It checks
`colab sessions` before **every** attempt (anti-zombie), re-checks after any
failure (a network timeout can fail after the VM was assigned), retries
503/429/quota, aborts a rung on entitlement errors (`not entitled`,
`requires Colab Pro`, ...), and records `active_tier.json`.

| Tier | `colab new` flags | Budget |
|------|-------------------|--------|
| `G4` | `--gpu G4` | 3600 s |
| `A100_80` | `--gpu A100 --high-mem` | 3600 s |
| `A100_40` | `--gpu A100` | 1800 s |

`neon.vllm_stack` builds the serving argv (no execution, no 0.0.0.0):

- **Qwen4Exp is the preferred vLLM target.** `lued/Qwen4-35B-A3B-Heretic-W4A16-EfficientQAT`
  (`model_type=qwen4_exp`, ~22.5 GB of real W4A16 weights) is documented in
  stable vLLM via Engram PLE `disk_offload`. `dealignai/...-NVFP4`
  (`qwen4_moe`) is **maybe-nightly** and is never attempt #1.
- Verified flags: `--language-model-only`,
  `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'` (mandatory for
  Qwen4Exp: the host/mmap PLE lookup cannot live in a monolithic CUDA graph),
  `--disable-extensible-kv-cache` whenever `--kv-cache-dtype fp8` is tried,
  and `--engram-config '{"disk_offload": true}'` on A100-40/RAM-tight tiers.
  KV ladder: `nvfp4 → fp8 (with the disable flag) → auto (bf16)`, recording
  the exact QSA-rejection reason before each hand-off.
- Speculation ladder: DFlash2 (`num_speculative_tokens=7`, block rejection,
  greedy draft, `--speculative-draft-kv-cache-dtype bf16`) → MTP
  (`num_speculative_tokens=3`) → no speculation.
- Env guards: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the
  best-effort `VLLM_QWEN4_NGRAM_BITS` / `VLLM_QWEN4_VISION_ON_HOST` vars are
  inert if vLLM does not know them.

### Isolated vLLM environment (never downgrade Colab's torch)

```bash
python -m neon.vllm_env ensure   # uv venv /tmp/vllm-env --python 3.12
                                 # uv pip install --python ... vllm (wheels only)
python -m neon.vllm_env status
```

The resolve/install step has a hard 240 s budget. Timeout, missing `uv`, or
any install/import failure returns a fallback signal; callers must use
`StackChoice(backend="llama-gguf")`. All vLLM launches use the venv's console
script (`/tmp/vllm-env/bin/vllm`), never `sys.executable`.

### GGUF fallback registry (verified access, no gated repos)

| Tier | Primary | Alt |
|------|---------|-----|
| A100-40 | `AtomicChat/...` `AD-IQ3_S` 31.09 GB | `SC117/...` `UD-IQ4_XS` 32.04 GB |
| A100-80 | `SC117/...` `UD-Q4_K_XL` 36.24 GB | — |
| G4 | `SC117/...` `UD-Q4_K_XL` 36.24 GB | — |

`mmproj` is resolved from the actual HF tree (`neon.gguf_registry.pick_mmproj`),
because the filename differs per repo (`mmproj-BF16.gguf` for SC117 vs
`mmproj-Qwen4-35B-A3B-BF16.gguf` for AtomicChat). `OS-Software/...Heretic-v2`
is HTTP 401 (gated) and only a lineage reference. `ISTA-DASLab/...` lists only
shard 1 of 2 and is marked incomplete, never primary.

### Capacity makes the 1M vs 500K decision

`neon.capacity` parses the real startup lines (`Available KV cache memory`,
`GPU KV cache size`, `Maximum concurrency for ... tokens per request`) and
`/metrics`. `decide_profile` only accepts a **zero-preemption** profile and
then picks the one with the most safe subagents, tie-breaking on TTFT. The
40 GB quick test must launch with `--language-model-only`: if 500K then shows
`num_preemptions_total == 0` and supports ≥2–3 subagents with prefix caching,
500K is the production profile.

## Tunnel is opt-in only (SSH policy)

`neon.tunnel` is **OFF by default** and returns `None` unless
`enabled=True` is explicitly passed to `TunnelConfig` / `enable_tunnel`.
Colab's FAQ permits SSH only when the compute-unit balance is positive; the
free tier bans SSH shells. The primary transports remain `colab exec` and the
`colab url` browser attach.

When opted in, `enable_tunnel()` first patches
`~/.config/colab-cli/settings.json` with `"enable_update_check": false`
(surgical, atomic, idempotent, preserves all other keys), because the
`[colab] A new version …` banner is printed to stdout and corrupts the
`ProxyCommand` binary stream. It then renders an idempotent
`Host colab-qwen4` stanza (`ExitOnForwardFailure yes`, keepalives,
`LocalForward 8000 127.0.0.1:8000`) and a `keep_tunnel.sh` supervisor with a
`curl -sf http://127.0.0.1:8000/v1/models` health gate, timestamped log and
capped backoff. The script is written, never executed.

## Resumability and account portability


- `jobs.py` writes an append-only `manifest.jsonl` plus atomic completion
  markers (`temp file → fsync → os.replace`). Re-runs skip completed items;
  concurrent workers claim jobs with `O_CREAT|O_EXCL` claim files and a TTL.
- Downloads use `.part` files + HTTP Range + size/sha256 verification, so a
  kill mid-download resumes instead of restarting 35 GB.
- `python -m neon export` produces one zip of state + manifest; `import` merges
  it into another account's `NEON_HOME` (models are excluded unless
  `--with-models`).

## ToS-safe by construction

- No `0.0.0.0` bind, no ngrok/Cloudflare tunnel, no Gradio `share=True`. The
  SSH tunnel module is opt-in and off by default; `llama-server --host
  127.0.0.1` only, and `chat`/`ui` talk to localhost.
- No secrets are committed: the HF token (if any) comes from `HF_TOKEN` or
  `huggingface_hub.get_token()`. The Qwen4 GGUF repo is public, so a pull works
  without a token.
- Stop the server (Ctrl+C) before closing a session; Colab reclaims the VM.

## Limitations / risks

- llama.cpp must support `qwen4_moe` (hybrid linear/full attention). Use a
  recent nightly build; if `serve` reports an unknown architecture, update the
  `b<NNNNN>` tag.
- Vision quality depends on the `mmproj` build; text-only works without it
  (`--no-vision`).
- TPU acceleration for this model is not available through llama.cpp today.
- Partial offload on ≤24 GB cards is slow by design (MoE helps, CPU bandwidth
  still dominates).
