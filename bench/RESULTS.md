# Resultados medidos — 2026-12-11

Modelo: **Qwen4-35B-A3B Q4_K_XL** (`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, 4 bits)
Runtime: llama.cpp b13146 (CUDA 12.8), `--fit off -ngl 99`, ctx **1M**, KV `q8_0`
Hardware: Google Colab **A100-SXM4-80GB High-RAM** (81.920 MiB VRAM, 167 GiB host RAM)
Sampling: `temperature=0.2`, `chat_template_kwargs={"enable_thinking": false}`

> `enable_thinking=false` es obligatorio: sin eso el modelo consume todo el
> presupuesto en *reasoning* y devuelve `content` vacío (`finish_reason=length`).
> Cualquier medición sin ese flag es un cero falso.

## Benchmarks

| Benchmark | Resultado medido | Bar publicado | Delta |
|---|---|---|---|
| HumanEval pass@1 (1 muestra) | **0.8780** (144/164) | 0.794 (DeepSeek‑V4.1‑Flash, 0‑shot) | **+0.084** |
| HumanEval pass@1 (n=8, media) | **0.8697** (rango 0.8537–0.8841) | idem | +0.076 |
| HumanEval + reparación (3 rondas) | **0.9695** (159/164) | — (variante non‑standard) | — |
| BigCodeBench pass@1 (instruct, 1‑shot) | **0.477** | 0.606 (DeepSeek‑V4.1‑Flash‑Base, 3‑shot) | **−0.129** |

Detalle HumanEval + reparación: `fixed 18`, `broke 3` (varianza de sampling),
`net +15`; rondas usadas 1→147, 2→9, 3→8.

BigCodeBench: `groundtruth pass rate = 0.906` (el entorno no ejecuta bien ~9% de
las tareas incluso con la solución canónica). `pip -r requirements-eval.txt`
falla en `blake3` (requiere Rust), así que el techo no se pudo subir a 1.0.

## Torneo T040 (repo privado `TESTS`, TurboCart)

Tarea: *Motor de secuencias de recuperación* (`TASK_HUB.md`), ejecutada por
**OpenCode 1.19.6** contra el endpoint local, con tools reales.

| Criterio (DoD) | Resultado |
|---|---|
| `npm --prefix admin test` | **40 archivos / 334 tests verdes** (baseline 39/311) |
| Coverage líneas | **95.21%** (All files) |
| Aislamiento por tienda | 14 tests verdes (`tenant-isolation` + `security`) |
| PII en logs | sin patrones detectados |
| p95 < 50 ms @50 concurrencia | **NO verificado** (`wrangler dev` no respondió en `:8787`) |
| `RESULTADO.md` del agente | ausente (proceso terminado con `rc=143`) |

Diff: **6.867 líneas, 11 archivos**. Nuevos: `admin/src/recovery-sequences.ts`
(20.2 KB), `admin/test/recovery-sequences.spec.ts` (23.6 KB), migración SQL,
`wrangler.toml`, `scripts/e2e/…`, `scripts/load/…`.

## Caveats que impiden comparar de igual a igual

1. **Cuantización 4 bits** vs full precision en los bares publicados.
2. **Sampling propio** (temp 0.2, prompt propio) vs 0‑shot/3‑shot oficiales.
3. BigCodeBench con **entorno degradado** (`groundtruth 0.906`).
4. HumanEval es sintético; no mide ingeniería de repo. Para eso está T040.
5. La variante con reparación **no se debe fusionar** con el pass@1 single‑shot.

## Comandos de reproducción

```bash
# HumanEval plain
python bench/humaneval/fetch_dataset.py
python bench/humaneval/run_humaneval.py --out /content/humaneval/samples.jsonl \
  --n 1 --temp 0.2 --limit 164 --port 8000 --max-tokens 700 --concurrency 16 --no-thinking
python bench/humaneval/score_humaneval.py --samples /content/humaneval/samples.jsonl \
  --data bench/humaneval/data/HumanEval.jsonl.gz --json

# HumanEval + execution feedback
python bench/humaneval/repair_arm.py --out /content/humaneval_repair/ --rounds 3 \
  --temp 0.2 --limit 164 --port 8000 --max-tokens 700 --concurrency 8 --no-thinking \
  --baseline-samples /content/humaneval/samples.jsonl

# BigCodeBench
python bench/bigcodebench/fetch_dataset.py
python bench/bigcodebench/run_bcb.py --out /content/bcb/samples.jsonl --n 1 --temp 0.2 \
  --limit 1140 --port 8000 --max-tokens 900 --concurrency 16 --no-thinking
python3 -m bigcodebench.evaluate --samples=/content/bcb/samples.jsonl --split=instruct \
  --subset=full --execution=local --parallel=16 --pass_k=1,10 --calibrated=False \
  --min_time_limit=5 --max_as_limit=32000 --max_data_limit=32000 --max_stack_limit=1000
```

Notas de operación aprendidas (errores reales encontrados en esta corrida):

- `bigcodebench` interpreta `max_as_limit` en **MB**; `30` = 30 MB y rompe `matplotlib`.
- `--pass_k=1` (int) explota en `for k in passk`; hay que pasar lista (`1,10`).
- `calibrated=True` prependa `code_prompt + "\n    pass\n"`: sólo sirve si el
  sample es **continuación**, no programa completo.
- El evaluador pregunta `[Y/N]` si existe `*_eval_results.json`; borrarlo antes.
- Un tar de macOS mete `._*` (AppleDouble): 686 archivos rompieron vitest con
  `Unexpected "\x00"`. Usar `COPYFILE_DISABLE=1` y excluir `._*`.
- `npm 11` bloquea postinstall: `esbuild` y `rollup` quedan sin binario de
  plataforma. Instalar `@rollup/rollup-linux-x64-gnu` y correr
  `node node_modules/esbuild/install.js`.

> Estado de artefactos: `capacity_report.json`, `score.json` y `diff.patch` de
> T040 vivían en `/content` de la VM y **se perdieron al apagar la sesión**. Los
> números de arriba son los reportados por los logs durante la corrida.
