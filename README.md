# SFT Distillation for Data Engineering Tasks

This study distils a large teacher model into five small open-weight students
(135M to 3B parameters) on three data tasks whose outputs can be verified by a
program: function calling, financial question answering and JSON
restructuring.

## Layout

- `sft/`: package and single CLI (`python -m sft.run`).
- `configs/`: model list, training recipe and per-task settings.
- `prompts/`: teacher and student prompt templates.
- `data/`: generated source pairs/traces and assembled chat datasets.
- `artifacts/`: LoRA adapters and quantized base models.
- `results/`: evaluation results and measurements.
- `figures/`: generated report and slide figures.
- `presentation/`: final talk deck and LaTeX source.
- `old/`: legacy backup (not part of the active pipeline).

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e ".[figures]"
cp .env.example .env   # fill LLM_API_KEY
```

`.env` contains API client settings only (`LLM_BASE_URL`, `LLM_API_KEY`,
`LLM_CONCURRENCY`, `LLM_REASONING_EFFORT`). Model choices live in
`configs/models.json`; the teacher is `deepseek-v4.1-flash`.

## Running the pipeline

All stages use one entry point: `python -m sft.run <command>`.

1. **Generate teacher data (only when regenerating from the API)**

   ```bash
   python -m sft.run generate --task tool-calling
   python -m sft.run generate --task financial-qa
   python -m sft.run generate --task json-restructure
   ```

   Config defaults live in `configs/tasks/<task>.json`. `--limit` caps each
   generation stage; `--calls`, `--per-call`, `--kind` and `--chunk` override
   task defaults.

2. **Build chat datasets**

   ```bash
   python -m sft.run build --task <task> [--traces]
   ```

   By default `build` writes `dataset/` without traces. Add `--traces` to write
   `dataset-trace/` with the teacher trace prepended to the same assistant
   answer. `<task>` is `tool-calling`, `financial-qa` or `json-restructure`.
   Each arm can be built independently; `--traces` recomputes the same split
   from the task sources and does not require `dataset/` to exist first. Every task and student uses the same 2048-token window
   (`max_seq_length: 2048`). Because a dataset file is shared by the five
   students, a row is kept only if it fits 2048 tokens under every student
   tokenizer; this keeps the training rows identical across students and avoids
   silent truncation. With the current data no row is dropped (maximums are
   1421 for SmolLM2 and 1289 for Qwen, across all datasets). Financial-qa's
   trace dataset uses the subset of pairs with an accepted teacher trace;
   tool-calling and json-restructure have traces for every train/valid row.

3. **Train one student adapter**

   ```bash
   python -m sft.run train --task <task> --model <model> [--traces] [--seed N]
   ```

   Models: `smollm2-135m`, `smollm2-360m`, `qwen2.5-0.5b`, `qwen2.5-1.5b`,
   `qwen2.5-3b`. Without flags training uses `dataset/` and adapter `<model>`;
   `--traces` uses `dataset-trace/` and adapter `<model>-trace`. Seed runs
   repeat the configured winning variant: `--seed 1/2` for
   tool-calling/json-restructure and `--traces --seed 1/2` for financial-qa.
   The recipe (`configs/recipe.json`) sets effective batch 8 for every model
   with per-model micro-batches, gradient accumulation, and gradient
   checkpointing for 360M and larger models.

4. **Evaluate the teacher (optional, needs API)**

   ```bash
   python -m sft.run eval-teacher --task tool-calling
   python -m sft.run eval-teacher --task financial-qa
   ```

   In json-restructure the teacher is not evaluated as the dataset is generated from the teacher itself. 

5. **Evaluate a student**

   ```bash
   python -m sft.run eval --task tool-calling --model qwen2.5-0.5b --condition base
   python -m sft.run eval --task financial-qa --model qwen2.5-0.5b --condition trace
   python -m sft.run eval --task financial-qa --model qwen2.5-0.5b \
     --condition trace --seed 1
   ```

   Conditions: `base`, `base4bit`, `sft`, `4bit`, `trace`, `trace4bit`,
   `2bit`, `8bit`, `trace2bit`, `trace8bit`.
   `2bit`/`8bit` repeat the `sft` arm on the 2-bit/8-bit base and
   `trace2bit`/`trace8bit` repeat the `trace` arm, matching the winning arm per
   task. Seed evaluations reuse the winning variant with `--seed 1` or
   `--seed 2`. Add `--no-reuse` to recompute existing result files; `--limit N`
   runs a subset for smoke tests.

6. **Quantization profiles**

   ```bash
   python -m sft.run quantize --model qwen2.5-3b --profile 8bit
   python -m sft.run measure
   ```

   Profiles live in `configs/quantization.json` (`2bit`, `4bit`, `8bit`; all
   affine, group size 64). Quantized bases are stored in
   `artifacts/models-<profile>/<model>-<profile>`, keeping the existing
   `artifacts/models-4bit` layout. `measure` merges new profiles into
   `results/measurements.json` and keeps existing `base`/`4bit` rows; add
   `--force` to re-measure all rows. Speed is measured as 64 fixed generated
   tokens (ignoring EOS), median of 3 runs after a warm-up. The q2/q8
   evaluations cover only the winning arm per task; mixed-bit recipes are left
   as future exploration.

7. **Generate figures**

   ```bash
   python -m sft.run figures
   # or a single task / one side
   python -m sft.run figures --task financial-qa --report-only
   ```

   Report figures go to `figures/report/<task>/`; talk figures go to
   `figures/slides/`.

A full retrain/evaluation loops over the three tasks, the five students, the
four adapters per student (default, `--traces`, and seed 1/2 on the configured
winning variant), the six evaluation conditions, and the two seed evaluations.
The orchestrated run executes those CLI calls sequentially and finishes with
`sft.run figures`.

Save the following as `run_all.py` next to this README; it uses only the
single `sft.run` CLI and the current configs:

```python
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
TASKS = ("tool-calling", "financial-qa", "json-restructure")
MODELS = ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b")
CONDS = ("base", "base4bit", "sft", "4bit", "trace", "trace4bit")


def run(args):
    print("===", " ".join(args), "===", flush=True)
    start = time.time()
    subprocess.run([PYTHON, "-m", "sft.run", *args], cwd=ROOT, check=True)
    print(f"=== DONE {time.time() - start:.1f}s: {' '.join(args)} ===", flush=True)


for task in TASKS:
    cfg = json.loads((ROOT / "configs" / "tasks" / f"{task}.json").read_text())
    seed_arm = cfg["seed_arm"]
    for model in MODELS:
        for arm, seed in (("sft", 0), ("trace", 0), (seed_arm, 1), (seed_arm, 2)):
            cmd = ["train", "--task", task, "--model", model]
            if arm == "trace":
                cmd.append("--traces")
            if seed:
                cmd += ["--seed", str(seed)]
            run(cmd)
        for cond in CONDS:
            run(["eval", "--task", task, "--model", model, "--condition", cond])
        for seed in (1, 2):
            run(["eval", "--task", task, "--model", model,
                 "--condition", seed_arm, "--seed", str(seed)])
    print(f"=== TASK DONE {task} ===", flush=True)

run(["figures"])
print("=== ALL DONE ===", flush=True)
```

Run it from the virtual environment, sequentially:

```bash
.venv/bin/python -u run_all.py > run_all.log 2>&1
# on macOS, prevent idle sleep during the run:
/usr/bin/caffeinate -i .venv/bin/python -u run_all.py > run_all.log 2>&1
```

**Measured time on this machine** (Apple M2 Pro, 16 GB unified memory):

- **Training, non-quantization evaluations and figures: 78 h 41 min**,
  from 2026-12-19 17:17 to 2026-12-23 07:16 (excluding the 4-bit evaluation
  rows, counted in the quantization phase below).
  - `tool-calling`: 13.12 h (train 10.21 h, non-quantization eval 2.91 h)
  - `financial-qa`: 39.98 h (train 31.06 h, non-quantization eval 8.92 h)
  - `json-restructure`: 25.58 h (train 22.45 h, non-quantization eval 3.13 h)
  - `figures`: 4.8 s
- **Quantization study (8/4/2 bits): 14 h 24 min** (all 4-bit evaluations
  plus 2-bit/8-bit conversions, measurements and evaluations; 4-bit
  conversions pre-date the timed run).
- **Total execution time: 93 h 05 min ≈ 3.88 days** (sum of the measured runs;
  excludes teacher API data generation, the gap between phases and manual
  figure/PDF rebuilds).

The scripts print per-command `DONE ...s` and per-task `TASK DONE` markers in
`run_all.log` and `quantization_eval.log` so each phase's wall time can be
measured on other hardware.

## Results

The results, figures and conclusions are in the final presentation:

- [`presentation/presentation.pdf`](presentation/presentation.pdf)
- LaTeX source and the figures used to build it: `presentation/presentation.tex` and
  `presentation/figures/`
- Archived version presented on 16 December 2026:
  `presentation/archive/talk/presentation.pdf`
