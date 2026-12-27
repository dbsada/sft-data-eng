# SFT Distillation for Data Engineering Tasks

**[Diego Besada](https://github.com/dbsada) and [Natalia Corchón](https://github.com/nataliacorchon)**

This study distils a large teacher model into five small open-weight students
(135M to 3B parameters) on three data tasks whose outputs can be verified by a
program: function calling, financial question answering and JSON
restructuring.

![Actors and relationships for the three tasks](figures/actors-black.png#gh-light-mode-only)
![Actors and relationships for the three tasks](figures/actors-white.png#gh-dark-mode-only)

Understand the project:
- [`presentation/presentation.pdf`](presentation/presentation.pdf): for a quick visual overview.

- [`report/sft_distillation.pdf`](report/sft_distillation.pdf): for a detailed report with background, methods, results and discussion.

## Layout

- `sft/`: package and single CLI (`python -m sft.run`).
- `configs/`: model list, training recipe and per-task settings.
- `prompts/`: teacher and student prompt templates.
- `data/`: generated source pairs/traces and assembled chat datasets.
- `results/`: evaluation results and measurements.
- `report/`: final report PDF and LaTeX source.
- `presentation/`: final talk deck and LaTeX source.
- `figures/`: generated report and slide figures.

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

All stages use `python -m sft.run <command>`:

```bash
python -m sft.run generate --task <task>            # teacher data (API)
python -m sft.run build --task <task> [--traces]    # chat datasets
python -m sft.run train --task <task> --model <model> [--traces] [--seed N]
python -m sft.run eval-teacher --task <task>        # tool-calling, financial-qa
python -m sft.run eval --task <task> --model <model> --condition <condition> [--seed N]
python -m sft.run quantize --model <model> --profile 8bit
python -m sft.run measure
python -m sft.run figures
```

- Tasks: `tool-calling`, `financial-qa`, `json-restructure`.
- Models: `smollm2-135m`, `smollm2-360m`, `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-3b`.
- Default training uses no traces; `--traces` builds `dataset-trace/` and trains the trace experiment. `--seed 1/2` repeats the configured winning experiment.
- Evaluation conditions: `base`, `base4bit`, `sft`, `4bit`, `trace`, `trace4bit`, `2bit`, `8bit`, `trace2bit`, `trace8bit`. The 2-bit/8-bit conditions repeat the winning experiment per task.
- Quantization profiles live in `configs/quantization.json` (`2bit`, `4bit`, `8bit`); mixed-bit recipes remain future work. `measure` records size, peak memory and speed (64 fixed tokens, median of 3 runs); add `--force` to re-measure existing rows.
- `--limit N` and `--no-reuse` run subsets or recompute cached results. Full defaults live in `configs/`.
