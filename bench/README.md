# Blind coding benchmark: `interval_map.py`

Measures a model's ability to implement a spec it has never seen tests for.
There is **no reference implementation** in this repository, by design.

## Files

| file | role |
| --- | --- |
| `SPEC_interval_map.md` | the only text the model receives (verbatim) |
| `test_interval_map.py` | 18 hidden pytest cases; loads the module from `BENCH_MODULE_DIR` |
| `run_arm.py` | samples the local OpenAI-compatible endpoint, extracts code, runs the hidden suite |
| `score.py` | comparison table over arm JSON files |

The hidden suite is **not** collected by the repository test run (`testpaths = ["tests"]`),
and `tests/test_bench_runner.py` covers the harness plumbing only.

## Running on the Colab VM

The endpoint is expected at `http://127.0.0.1:8000/v1` (llama.cpp, ctx 8192):

```bash
python bench/run_arm.py --arm qwen --n 4 --temp 0.2 \
    --out /content/bench/qwen.json --port 8000 --label "Qwen solo"
python bench/run_arm.py --arm base --n 4 --temp 0.2 \
    --out /content/bench/base.json --port 8000 --label "Baseline"
python bench/score.py /content/bench/*.json
```

Per-sample records land in `<out>.jsonl`; re-running the same `--out` skips
sample indexes that already finished. Candidates are written to throwaway temp
directories that are always removed, and the runner never binds a port.

## Prompt

One user message: the fixed Spanish instruction "Responde SOLO con un bloque de
codigo Python completo para interval_map.py. Nada de explicaciones." plus the
verbatim spec. No test name, assertion, or fixture hint is included.

## HumanEval

A separate benchmark that runs the **official** OpenAI HumanEval harness against
the local llama.cpp server lives in `bench/humaneval/`; see
[`humaneval/README.md`](humaneval/README.md) for the exact fetch → run → score
reproduction steps.
