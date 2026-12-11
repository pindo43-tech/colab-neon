# HumanEval pass@1 — reproducible harness on the Colab VM

Runs the **official** OpenAI HumanEval benchmark against the local llama.cpp
server, using the official `human-eval` harness to execute the generated code.

> **Reproduction date:** 2026-12-11 (dataset sha256 pinned below).
>
> **Model:** `Qwen/Qwen4-35B-A3B` (MoE, 35B total / 3B active), served by
> **llama.cpp** with the pre-quantized **Q4_K_XL** GGUF (36.24 GB) and
> **`-c 1048576`** (1,048,576-token context), listening on
> `http://127.0.0.1:8000/v1` (loopback only, no exposed port).
>
> **This reproduces the official HumanEval harness; numbers are pass@1 for
> this quantized 4-bit model under greedy/near-greedy sampling and are NOT
> directly comparable to published full-precision leaderboard numbers.**

## Artifacts

| Item | Value |
| --- | --- |
| Dataset URL | `https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz` |
| Dataset sha256 (`.gz`) | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |
| Problems | exactly **164**, `HumanEval/0` … `HumanEval/163` |
| Official harness | `human-eval` **1.0.3** (PyPI), console script `evaluate_functional_correctness` |
| Harness flags | `--problem_file=<data> --timeout=5 --n_workers=8` |
| Sampling | `--n 1 --temp 0.2 --max-tokens 700 --concurrency 16` |
| Thinking | **disabled** via `chat_template_kwargs={"enable_thinking": false}` |

## Files

| file | role |
| --- | --- |
| `fetch_dataset.py` | download + sha256 verify + gunzip + 164-line/task-id guard |
| `run_humaneval.py` | generate completions → `samples.jsonl` (official format) |
| `score_humaneval.py` | run `evaluate_functional_correctness`, parse pass@1 → `score.json` |
| `tests/test_humaneval.py` | pure-logic tests (no network, no GPU, no model) |
| `data/` | cache created on the VM by `fetch_dataset.py` (git-ignored) |

There is **no reference implementation and no canonical HumanEval solution**
in this directory. The only code in prompts is the official `prompt` field.

## Exact reproduction (on the Colab VM, repo root)

The llama.cpp server must already be running on `127.0.0.1:8000` with the
Q4_K_XL model and `-c 1048576` (for example
`llama-server -m Qwen4-35B-A3B-Q4_K_XL.gguf -c 1048576 --host 127.0.0.1 --port 8000`).
Nothing here starts, stops or reconfigures it.

```bash
# 1) dataset: idempotent; --force to redownload; sha256 + 164-line guard
python bench/humaneval/fetch_dataset.py

# 2) completions (add --resume to continue an interrupted run)
python bench/humaneval/run_humaneval.py \
  --out /content/humaneval/samples.jsonl \
  --n 1 --temp 0.2 --limit 164 --port 8000 \
  --max-tokens 700 --concurrency 16 --no-thinking

# 3) official functional-correctness harness -> /content/humaneval/score.json
python bench/humaneval/score_humaneval.py \
  --samples /content/humaneval/samples.jsonl \
  --data bench/humaneval/data/HumanEval.jsonl.gz --json
```

`score_humaneval.py` prints the exact harness command it ran (also stored in
`score.json` as `command_line`), and installs `human-eval` with
`python -m pip install -q human-eval` if the console script is missing. To pin
the claimed version up front:

```bash
python3 -m pip install -q human-eval==1.0.3
```

### Multiple samples (`--n > 1`)

The official scorer expects one sample file per sample index, so `--n > 1`
writes `samples_0.jsonl`, `samples_1.jsonl`, … next to `--out`. Score each file
separately (each writes its own `score.json`; use `--score-out` to disambiguate):

```bash
python bench/humaneval/run_humaneval.py --out /content/humaneval/samples.jsonl \
  --n 4 --temp 0.2 --limit 164 --port 8000 --max-tokens 700 --concurrency 16

python bench/humaneval/score_humaneval.py \
  --samples /content/humaneval/samples_0.jsonl \
  --score-out /content/humaneval/score_0.json
```

For `n > 1` the official `pass@1` is the unbiased estimator
`mean(1 - C(200-c, n) / C(200, n))`, not a raw pass fraction; `passed` is the
number of tasks with at least one passing sample (read from
`<samples>_results.jsonl`).

## Prompt contract

One user message per problem:

```
Completa el siguiente codigo Python. Devuelve SOLO el bloque de codigo que
continua el prompt, sin repetir la firma. ```python ... ```

<problem["prompt"] verbatim>
```

- The `prompt` field (official signature + docstring) is passed **verbatim**.
- `test` and `canonical_solution` are never rendered into the request.
- The last ```` ```python ```` fence is extracted; if there is no fence the raw
  text is used. If the model echoed the prompt (detected on the
  `def <entry_point>` line), the echo is removed before the official
  `prompt + completion` concatenation.
- One failed request never aborts the run: the sample is recorded with
  `"completion": ""` and an `"error"` field, then the run continues.
- A progress line is printed every 20 completed problems.

Note: the official prompt for `HumanEval/149` itself contains illustrative
`assert list_sort(...) => ...` examples inside its docstring. It is passed
verbatim; that is dataset text, not a leaked test suite (no `def check(` and no
hidden test appears anywhere in a request).

## Output format

Each line of `samples*.jsonl` is exactly what the official harness consumes:

```json
{"task_id": "HumanEval/0", "completion": "    ...code after the prompt..."}
```

An errored sample adds `"error"` (the harness ignores unknown keys). `--resume`
skips task ids already present in the relevant sample file, so a cut Colab
session costs only the in-flight requests.

## Scoring details

- `pass@1` is parsed from the harness output: JSON, Python dict repr
  (`{'pass@1': ...}`, including NumPy 2's `np.float64(...)` wrapper) or a
  table/`key: value` line.
- `total` is the number of unique `task_id`s in the problem file (164).
- `passed` is preferred from the official `<samples>_results.jsonl`
  (tasks with ≥ 1 passing sample); otherwise `round(pass@1 * total)`.
- `score.json` records `pass@1`, `passed`, `total`, the full argv and the
  exact command line, harness version, timeout, workers, UTC timestamp and
  output tails.
- **The official harness asserts that every problem was attempted**, so score a
  full 164-problem samples file. A `--limit < 164` run can be generated (useful
  for smoke tests) but the official CLI will refuse to score it.

## Safety / scope

- `--host` accepts loopback only (`127.0.0.1`, `localhost`, `::1`).
- Runtime is standard library only, except `human-eval`, which is invoked as a
  subprocess. No `datasets`, no `torch`, no `numpy` import in this harness.
- Network is used only to download the 44,877-byte dataset (once, sha256
  verified) and, if needed, to `pip install human-eval`.
- The scripts never bind a port, never download models, and never start or
  stop the live llama.cpp server.
