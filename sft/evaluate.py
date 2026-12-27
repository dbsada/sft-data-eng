"""Evaluate one student condition on one task and store its result file."""

from __future__ import annotations

import argparse

from sft.config import (adapter_dir, eval_label, quantization_profiles,
                        quantized_model_dir, task_config)

CONDITIONS = ("base", "base4bit", "sft", "4bit", "trace", "trace4bit",
              "2bit", "8bit", "trace2bit", "trace8bit")


def resolve(task: str, model: str, condition: str, seed: int = 0):
    """Map a condition to (label, adapter path, quantized base path)."""
    cfg = task_config(task)
    if seed:
        if condition != cfg["seed_arm"]:
            raise SystemExit(f"{task}: seeds repeat the winning arm {cfg['seed_arm']}")
        return eval_label(task, model, condition, seed=seed), adapter_dir(task, model, cfg["seed_arm"], seed), None
    if condition not in cfg["eval_suffix"]:
        raise SystemExit(f"{task}: unknown condition: {condition}")
    label = eval_label(task, model, condition)
    if condition == "base":
        return label, None, None
    if condition == "sft":
        return label, adapter_dir(task, model, "sft"), None
    if condition == "trace":
        return label, adapter_dir(task, model, "trace"), None
    for profile in quantization_profiles():
        if condition == f"base{profile}":
            return label, None, quantized_model_dir(model, profile)
        if condition == profile:
            return label, adapter_dir(task, model, "sft"), quantized_model_dir(model, profile)
        if condition == f"trace{profile}":
            return label, adapter_dir(task, model, "trace"), quantized_model_dir(model, profile)
    raise SystemExit(f"unknown condition: {condition}")


def evaluate(task: str, model: str, condition: str, seed: int = 0, *,
             limit: int = 0, reuse: bool = True):
    label, adapter, model_path = resolve(task, model, condition, seed)
    if task == "tool-calling":
        from sft.tasks.tool_calling import score
        return score.evaluate(model, label, adapter=str(adapter) if adapter else None,
                              model_path=str(model_path) if model_path else None,
                              limit=limit, reuse=reuse)
    if task == "financial-qa":
        from sft.tasks.financial_qa import score
        return score.evaluate(model, label, adapter=str(adapter) if adapter else None,
                              model_path=str(model_path) if model_path else None,
                              limit=limit, reuse=reuse)
    from sft.tasks.json_restructure import score
    return score.evaluate(model, label, adapter=str(adapter) if adapter else None,
                          model_path=str(model_path) if model_path else None,
                          limit=limit, reuse=reuse)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("tool-calling", "financial-qa", "json-restructure"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()
    evaluate(args.task, args.model, args.condition, seed=args.seed,
             limit=args.limit, reuse=not args.no_reuse)


if __name__ == "__main__":
    main()
