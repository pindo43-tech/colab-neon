# BigCodeBench pass@1 — reproducible harness on the Colab VM

Runs the **official** BigCodeBench benchmark (v0.1.4, 1140 tasks) against the
local llama.cpp server, using the official `bigcodebench` 0.2.5 harness to
execute the generated code.

> **Reproduction date:** 2026-12-11 (dataset sha256 pinned below).
>
> **Model:** `Qwen/Qwen4-35B-A3B` (MoE, 35B total / 3B active), served by
> **llama.cpp** with the pre-quantized **Q4_K_XL** GGUF (36.24 GB) and
> **`-c 1048576`** (1,048,576-token context), listening on
> `http://127.0.0.1:8000/v1` (loopback only, no exposed port).
>
> **Public bar:** BigCodeBench **pass@1 3-shot = 60.6** for
> `DeepSeek-V4.1-Flash-Base` (model card).
>
> **Non-comparability:** this harness reports a **Q4 (4-bit) quantized** model
> under **our own single instruct prompt**, sampled at **temperature 0.2 with
> one sample per task** — not the 3-shot full-precision protocol of the bar.
> Report our number **separately** and never present it as matching or beating
> the published 60.6.

## Artifacts

| Item | Value |
| --- | --- |
| Dataset | HF `bigcode/bigcodebench`, `data/v0.1.4-00000-of-00001.parquet` |
| Dataset URL | `https://huggingface.co/datasets/bigcode/bigcodebench/resolve/main/data/v0.1.4-00000-of-00001.parquet` |
| Dataset sha256 (`.parquet`) | `d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267` |
| Rows | exactly **1140**, `BigCodeBench/0` … `BigCodeBench/1139` |
| Columns | `task_id`, `complete_prompt`, `instruct_prompt`, `canonical_solution`, `code_prompt`, `test`, `entry_point` (+ `doc_struct`, `libs`) |
| Official harness | `bigcodebench` **0.2.5** (PyPI), entry points `python -m bigcodebench.generate` / `python -m bigcodebench.evaluate` |
| Harness flags | `--execution local --split instruct --subset full --parallel 8 --pass_k 1 --calibrated True --min_time_limit 1` |
| Sampling | `--n 1 --temp 0.2 --max-tokens 900 --concurrency 16` |
| Thinking | **disabled** via `chat_template_kwargs={"enable_thinking": false}` |

The Parquet file is 2,362,110 bytes; the sha256 above was computed from that
exact download and is verified on every `fetch_dataset.py` run.

## Files

| file | role |
| --- | --- |
| `fetch_dataset.py` | download + sha256 verify + 1140-row/column/task-id guard + jsonl cache |
| `run_bcb.py` | generate completions → `samples.jsonl` (official format) |
| `score_bcb.py` | run `python -m bigcodebench.evaluate`, parse pass@1 → `score.json` |
| `tests/test_bcb.py` | pure-logic tests (no network, no GPU, no model, no pyarrow) |
| `data/` | cache created on the VM by `fetch_dataset.py` (git-ignored) |

There is **no reference implementation and no canonical BigCodeBench solution**
in this directory. The only code sent to the model is the official
`instruct_prompt` field.

## Exact reproduction (on the Colab VM, repo root)

The llama.cpp server must already be running on `127.0.0.1:8000` with the
Q4_K_XL model and `-c 1048576` (for example
`llama-server -m Qwen4-35B-A3B-Q4_K_XL.gguf -c 1048576 --host 127.0.0.1 --port 8000`).
Nothing here starts, stops or reconfigures it.

```bash
# 1) dataset: idempotent; --force to redownload; sha256 + 1140-row guard
python bench/bigcodebench/fetch_dataset.py

# 2) completions (add --resume to continue an interrupted run)
python bench/bigcodebench/run_bcb.py \
  --out /content/bcb/samples.jsonl --n 1 --temp 0.2 \
  --limit 1140 --port 8000 --max-tokens 900 \
  --concurrency 16 --no-thinking

# 3) official harness -> /content/bcb/score.json
python bench/bigcodebench/score_bcb.py \
  --samples /content/bcb/samples.jsonl \
  --out /content/bcb/score.json [--subset full|hard] [--json]
```

`score_bcb.py` prints the exact harness command it ran (also stored in
`score.json` as `command_line`) and installs the harness when missing:

```bash
python3 -m pip install -q bigcodebench==0.2.5
```

The pip install pulls the harness's own dependencies (`datasets`,
`gradio-client`, `e2b`, …); no model is downloaded by this harness.

### Where the 1140-task guard lands

`fetch_dataset.py` refuses to proceed unless the parquet is **exactly** 1140
rows with the official columns, unique contiguous task ids and string values
(1139 or 1141 rows fail with the real count in the message). `score_bcb.py`
does **not** re-guard the parquet: the official evaluator asserts that every
task of the subset is present in the samples, so a `--limit < 1140` samples
file is generated fine but the official CLI refuses to score it. Use a full
run for the official number.

## Prompt contract

One user message per problem:

````
Completa el codigo. Devuelve SOLO un bloque ```python completo y ejecutable.

<problem["instruct_prompt"] verbatim>
````

- The `instruct_prompt` field is passed **verbatim** (Spanish instruction first,
  dataset text second).
- `test`, `canonical_solution` and `entry_point` are never rendered into the
  request. `tests/test_bcb.py` asserts this with sentinels.
- The last ```` ```python ```` fence is extracted; if there is no fence the raw
  text is used. Blank edge lines are trimmed but **code indentation is
  preserved** (a `.strip()` regression already broke completions once).
- If the model echoed the `instruct_prompt` back, the exact echo is removed.
- If the reply contains only an indented body (no top-level `def`/`class`), the
  official `code_prompt` scaffold is prepended so `solution` is a complete
  program. Missing code is never invented.
- One failed request never aborts the run: the sample is written with
  `"solution": ""` plus an `"error"` field, then the run continues.
- A progress line is printed every 20 completed problems.

## Output format (and the full-program choice)

Each line of `samples.jsonl` is exactly:

```json
{"task_id": "BigCodeBench/0", "solution": "<full executable python program>"}
```

An errored sample adds `"error"` (the official loader ignores unknown keys).

**`solution` is the FULL file, not a sanitized continuation.** BigCodeBench
executes `solution + "\n" + test` as one program, so a full program is the
format the evaluator consumes. This differs from the official
`bigcodebench.generate` pipeline in two documented ways:

1. Official generate applies tree-sitter `sanitize()` and keeps only the entry
   point plus reachable definitions; this harness writes what the model actually
   returned (fenced block, indentation preserved). No hidden material is added
   or removed by hand.
2. Official samples rely on the evaluator's calibrated prefix
   (`code_prompt + "\n    pass\n"`). This harness keeps
   `--calibrated True` (the official protocol), and the prefix is safe for a
   full program: it only supplies the required imports/signature and the
   model's own definition redefines the entry point afterwards. The prefix
   compiles for all 1140 tasks (verified locally on canonical code).

For `--n > 1`, `n` lines are written per `task_id` (the official format for
multiple samples) and `--resume` skips only tasks that already have `n`
recorded lines.

## Scoring details

- `pass@1` is taken from the official `<samples>_pass_at_k.json` when present,
  else parsed from the harness output (`pass@1:\t0.606`, ANSI escapes and
  `np.float64(...)` tolerated).
- `passed` is the number of tasks with **at least one passing sample**, read
  from the official `<samples>_eval_results.json`; `total` is the number of
  evaluated tasks (1140 for the full subset). For `--n > 1`, `pass@1` is the
  official unbiased estimator `mean(1 - C(n-c, n) / C(n, n))`, not a raw pass
  fraction.
- `score.json` records `pass@1`, `passed`, `total`, `harness`,
  `harness_version`, the full argv / exact `command_line`, `date_utc`, subset,
  split, calibration, dataset override, `gt_pass_rate`, return code, elapsed
  seconds and output tails.
- **Failures are recorded, never faked.** If the evaluation crashes, the
  harness exits non-zero, or no `pass@1` can be parsed, `score.json` gets
  `"pass@1": null` plus the real `error` and output tails, and the process exits
  non-zero.
- **Timeout:** `--timeout` (default 21600 s = 6 h) limits the whole evaluation
  subprocess. On expiry its process group is killed and the run is reported as
  cut, with no number written. The full 1140-task evaluation on 12 vCPU /
  167 GiB RAM is slow (groundtruth timing is computed and cached first, then
  1140 multiprocessing checks), so 6 h is a deliberate starting point.
- Stale `*_eval_results.json` / `*_pass_at_k.json` files are removed before the
  run: the official CLI would otherwise block on an interactive `input()`
  confirmation. stdin is closed for the same reason.

## Flag adaptation in the official CLI

Checked against `python -m bigcodebench.evaluate --help` at runtime; flags the
installed CLI does not advertise are dropped (required ones are always kept):

| claim / doc | actual 0.2.5 flag | note |
| --- | --- | --- |
| `--calibrate` | **`--calibrated`** | Fire parameter name; `True` matches the official protocol |
| `--timeout` | (none) | wrapper-only wall-clock limit; per-task timeout is `--min_time_limit` |
| `--pass-k` | **`--pass_k`** | Fire parameter name |
| `--subset full` | `--subset full` | also `hard` |
| `--execution local` | `--execution local` | in-process multiprocessing |
| — | `BIGCODEBENCH_TIMEOUT_PER_TASK` | deliberately **unset**: 0.2.5 passes the env string straight into `max(str, float)` and would crash |

The exact command line used is always printed and stored, so a changed flag
layout is visible rather than silent.

## Dataset used by the evaluator

`score_bcb.py` prefers the sha256-verified jsonl cache written by
`fetch_dataset.py`: it exports `BIGCODEBENCH_OVERRIDE_PATH` (honoured by
`bigcodebench` 0.2.5) so evaluation executes the same v0.1.4 rows that were
verified, without another Hugging Face download. Use `--no-local-dataset` to
let the harness download its own copy (the override only applies to
`--subset full`; the `hard` subset is always loaded officially). The effective
choice is recorded as `dataset_override` in `score.json`.

## Safety / scope

- `--host` accepts loopback only (`127.0.0.1`, `localhost`, `::1`).
- Runtime is standard library only; `pyarrow` is used solely to read the Parquet
  dataset, and the official harness runs as a subprocess. No `neon`, no `torch`,
  no `numpy` import in this package.
- Network is used only to download the 2.4 MB dataset (once, sha256 verified)
  and, if needed, to `pip install bigcodebench==0.2.5`.
- The scripts never bind a port, never download models, never start/stop the
  live llama.cpp server, and never write a solution into the harness sources.
