"""MLX quantization profiles and the shared size/memory/speed measurement."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from sft.config import (QUANTIZATION_PROFILES, ROOT, STUDENTS, hf_id,
                        quantization_profile, quantized_model_dir)

PROMPT = ("You are given a JSON object with a nested address. "
          "Rewrite it as a flat object with prefixed keys.")
DECODE_TOKENS = 64
RUNS = 3


def size_mb(path: str | Path) -> float:
    folder = Path(path)
    total = 0
    for file in folder.rglob("*"):
        if file.is_file() and file.suffix in {".safetensors", ".npz", ".bin", ".json"}:
            total += file.stat().st_size
    return round(total / 1e6, 1)


def convert(model: str, profile: str = "4bit", force: bool = False) -> Path:
    spec = quantization_profile(profile)
    out = quantized_model_dir(model, profile)
    if out.exists() and not force:
        print(f"already converted: {out}")
        return out
    command = [sys.executable, "-m", "mlx_lm", "convert",
               "--model", hf_id(model), "-q",
               "--q-bits", str(spec["bits"]),
               "--q-group-size", str(spec["group_size"]),
               "--q-mode", spec["mode"],
               "--mlx-path", str(out)]
    print(" ".join(command))
    subprocess.run(command, check=True)
    return out


def measure(model_path: str | Path, adapter: str | Path | None = None) -> dict:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from statistics import median

    mx.reset_peak_memory()
    start = time.perf_counter()
    model, tokenizer = load(str(model_path),
                            adapter_path=str(adapter) if adapter else None)
    load_s = time.perf_counter() - start
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT}],
                                           tokenize=True, add_generation_prompt=True,
                                           return_dict=False)

    def run(count: int) -> tuple[int, float]:
        start = time.perf_counter()
        produced = 0
        # Fixed token count ignores EOS so every variant decodes the same number of steps.
        for _ in generate_step(mx.array(prompt), model, max_tokens=count):
            produced += 1
        return produced, time.perf_counter() - start

    run(8)  # warm-up
    mx.reset_peak_memory()
    speeds = []
    produced = 0
    for _ in range(RUNS):
        produced, elapsed = run(DECODE_TOKENS)
        if elapsed:
            speeds.append(produced / elapsed)
    peak = mx.get_peak_memory() / 1e6
    return {"load_s": round(load_s, 2),
            "tokens_per_s": round(median(speeds), 1) if speeds else None,
            "peak_mb": round(peak, 0),
            "output_tokens": produced}


def _base_snapshot(model: str) -> Path | None:
    root = Path.home() / ".cache" / "huggingface" / "hub"
    snapshots = sorted((root / ("models--" + hf_id(model).replace("/", "--"))
                        / "snapshots").glob("*"))
    return snapshots[-1] if snapshots else None


def measure_all(force: bool = False) -> list[dict]:
    out = ROOT / "results" / "measurements.json"
    existing = json.loads(out.read_text()) if out.exists() else []
    rows = {(row["model"], row["variant"]): row for row in existing}
    for model in STUDENTS:
        for variant in ("base", *QUANTIZATION_PROFILES):
            key = (model, variant)
            if key in rows and not force:
                continue
            if variant == "base":
                directory = _base_snapshot(model)
                if directory is None:
                    continue
                path = hf_id(model)
                model_path = path
            else:
                directory = quantized_model_dir(model, variant)
                if not directory.exists():
                    continue
                path = str(directory)
                model_path = directory
            record = {"model": model, "variant": variant, "path": path,
                      "size_mb": size_mb(directory)}
            record.update(measure(model_path))
            rows[key] = record
            print(json.dumps(record), flush=True)
    ordered = [rows[(model, variant)] for model in STUDENTS
               for variant in ("base", *QUANTIZATION_PROFILES)
               if (model, variant) in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ordered, indent=2) + "\n")
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_conv = sub.add_parser("convert")
    p_conv.add_argument("--model", required=True)
    p_conv.add_argument("--profile", default="4bit", choices=QUANTIZATION_PROFILES)
    p_conv.add_argument("--force", action="store_true")
    sub.add_parser("measure").add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.model, args.profile, args.force)
    else:
        measure_all(args.force)


if __name__ == "__main__":
    main()
