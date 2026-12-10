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

- No `0.0.0.0` bind, no ngrok/Cloudflare tunnel, no Gradio `share=True`, no SSH
  daemon. `llama-server --host 127.0.0.1` only; `chat`/`ui` talk to localhost.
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
