"""LoRA training entry point for one student, task arm and seed.

The trainer calls `mlx_lm lora` on Apple Silicon; the exact command is printed before running.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sft.config import (
    ROOT,
    adapter_dir,
    data_dir,
    hf_id,
    recipe,
    task_config,
)


def train(args: argparse.Namespace) -> Path:
    cfg = task_config(args.task)
    rec = recipe()
    arm = "trace" if args.traces else "sft"
    if args.seed and arm != cfg["seed_arm"]:
        raise SystemExit(
            f"{args.task}: seed repeats only on the winning arm {cfg['seed_arm']!r}, got {arm!r}"
        )
    data = Path(args.data) if args.data else data_dir(
        args.task, "dataset-trace" if arm == "trace" else "dataset"
    )
    train_rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()
                  if line.strip()]
    valid_rows = [json.loads(line) for line in (data / "valid.jsonl").read_text().splitlines()
                  if line.strip()]

    lora = rec["lora"]
    batch_size = args.batch_size or rec["batch_size"][args.model]
    if args.grad_accumulation_steps is not None:
        grad_accum = args.grad_accumulation_steps
    elif rec.get("effective_batch_size"):
        target = rec["effective_batch_size"]
        if target % batch_size:
            raise SystemExit(
                f"{args.task}/{args.model}: effective_batch_size {target} is not divisible by batch {batch_size}"
            )
        grad_accum = target // batch_size
    else:
        grad_accum = lora.get("grad_accumulation_steps", 1)
    epochs = args.epochs if args.epochs is not None else lora["epochs"]
    lr = args.learning_rate if args.learning_rate is not None else lora["learning_rate"]
    num_layers = args.num_layers if args.num_layers is not None else lora["num_layers"]
    window = args.max_seq_length or cfg["max_seq_length"]
    grad_checkpoint_cfg = rec.get("grad_checkpoint", False)
    if isinstance(grad_checkpoint_cfg, dict):
        grad_checkpoint_cfg = grad_checkpoint_cfg.get(args.model, False)
    grad_checkpoint = bool(args.grad_checkpoint or grad_checkpoint_cfg)
    updates = max(1, int(epochs * len(train_rows)) // (batch_size * grad_accum))
    iters = args.iters or updates * grad_accum

    adapter = Path(args.adapter) if args.adapter else adapter_dir(
        args.task, args.model, arm, args.seed
    )
    marker = adapter / "trained.json"
    if marker.exists() and not args.force and not args.dry:
        print(f"already trained: {adapter}")
        return adapter

    # Metal's watchdog aborts long command buffers when the display is active.
    os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")
    command = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--train",
        "--model", hf_id(args.model),
        "--data", str(data),
        "--adapter-path", str(adapter),
    ]
    if lora.get("mask_prompt", True):
        command.append("--mask-prompt")
    command += [
        "--num-layers", str(num_layers),
        "--batch-size", str(batch_size),
        "--iters", str(iters),
        "--learning-rate", str(lr),
        "--max-seq-length", str(window),
        "--grad-accumulation-steps", str(grad_accum),
        "--steps-per-report", "10",
        "--steps-per-eval", "100",
        "--save-every", "200",
        "--val-batches", "4",
        "--seed", str(args.seed),
    ]
    if grad_checkpoint:
        command.append("--grad-checkpoint")
    config_path = None
    if "rank" in lora:
        fd, config_path = tempfile.mkstemp(suffix=".yaml")
        with os.fdopen(fd, "w") as handle:
            handle.write(f"lora_parameters:\n  rank: {int(lora['rank'])}\n  dropout: 0.0\n  scale: 20.0\n")
        command += ["--config", config_path]
    try:
        if args.dry:
            print(" ".join(command))
            return adapter
        adapter.mkdir(parents=True, exist_ok=True)
        print(
            f"train {len(train_rows)} | valid {len(valid_rows)} | iters {iters}"
            f" | micro-batch {batch_size} x {grad_accum} = {batch_size * grad_accum}"
            f" | grad_checkpoint {grad_checkpoint}"
        )
        print(" ".join(command))
        subprocess.run(command, check=True)
        if config_path:
            adapter_config = adapter / "adapter_config.json"
            if adapter_config.exists():
                saved = json.loads(adapter_config.read_text())
                saved["config"] = None
                adapter_config.write_text(json.dumps(saved, indent=4) + "\n")
        marker.write_text(json.dumps({
            "task": args.task,
            "model": args.model,
            "arm": arm,
            "seed": args.seed,
            "iters": iters,
            "train": len(train_rows),
            "valid": len(valid_rows),
            "batch_size": batch_size,
            "grad_accumulation_steps": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "grad_checkpoint": grad_checkpoint,
        }), encoding="utf-8")
        return adapter
    finally:
        if config_path:
            os.unlink(config_path)


def build_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--task", required=True, choices=("tool-calling", "financial-qa", "json-restructure"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--traces", action="store_true",
                        help="train on dataset-trace with the trace adapter name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default=None, help="prepared dataset directory")
    parser.add_argument("--adapter", default=None, help="override adapter output directory")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--grad-accumulation-steps", type=int, default=None)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry", action="store_true")
    return parser


def main() -> None:
    train(build_parser(argparse.ArgumentParser(description=__doc__)).parse_args())


if __name__ == "__main__":
    main()
