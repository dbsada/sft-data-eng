"""Paths, model list, task settings and teacher credentials loaded from JSON and .env."""

from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("tool-calling", "financial-qa", "json-restructure")


def load_json(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return json.loads(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def models() -> dict:
    return load_json("configs/models.json")


@functools.lru_cache(maxsize=None)
def recipe() -> dict:
    return load_json("configs/recipe.json")


@functools.lru_cache(maxsize=None)
def quantization() -> dict:
    return load_json("configs/quantization.json")


def quantization_profiles() -> tuple[str, ...]:
    return tuple(quantization()["profiles"])


QUANTIZATION_PROFILES = quantization_profiles()


def quantization_profile(profile: str) -> dict:
    profiles = quantization()["profiles"]
    if profile not in profiles:
        raise SystemExit(f"unknown profile: {profile} (choose from {', '.join(profiles)})")
    return profiles[profile]


STUDENTS = tuple(m["name"] for m in models()["students"])
STUDENT_INFO = {m["name"]: m for m in models()["students"]}
TEACHER = models()["teacher"]
LABELS = [m["label"] for m in models()["students"]]
PARAMS_B = {m["name"]: m["params_b"] for m in models()["students"]}
HF_IDS = {m["name"]: m["hf"] for m in models()["students"]}


def hf_id(name: str) -> str:
    if name not in HF_IDS:
        raise SystemExit(f"unknown student: {name} (choose from {', '.join(STUDENTS)})")
    return HF_IDS[name]


@functools.lru_cache(maxsize=None)
def student_tokenizers():
    """The five student tokenizers, loaded lazily for shared window filtering."""
    from transformers import AutoTokenizer
    return {name: AutoTokenizer.from_pretrained(hf_id(name)) for name in STUDENTS}


def message_tokens(messages: list[dict]) -> int:
    """Longest token count across the five student chat templates."""
    return max(len(tokenizer.apply_chat_template(messages, return_dict=False))
               for tokenizer in student_tokenizers().values())


@functools.lru_cache(maxsize=None)
def task_config(task: str) -> dict:
    if task not in TASKS:
        raise SystemExit(f"unknown task: {task} (choose from {', '.join(TASKS)})")
    return load_json(f"configs/tasks/{task}.json")


def data_dir(task: str, *parts: str) -> Path:
    path = ROOT / Path(task_config(task)["data_dir"]).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(task: str, *parts: str) -> Path:
    path = ROOT / Path(task_config(task)["results_dir"]).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def adapters_dir(task: str) -> Path:
    path = ROOT / "artifacts" / "adapters" / task
    path.mkdir(parents=True, exist_ok=True)
    return path


def quantized_models_dir(profile: str = "4bit") -> Path:
    quantization_profile(profile)
    path = ROOT / "artifacts" / f"models-{profile}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def quantized_model_dir(model: str, profile: str = "4bit") -> Path:
    return quantized_models_dir(profile) / f"{model}-{profile}"


def prompt(task: str, key: str) -> str:
    rel = task_config(task)["prompts"][key]
    return (ROOT / rel).read_text(encoding="utf-8")


def adapter_name(task: str, model: str, arm: str, seed: int = 0) -> str:
    """Default arm is <model>; a trace arm adds -trace; seed repeats add -seedN."""
    if arm not in ("sft", "trace"):
        raise SystemExit(f"unknown arm: {arm} (choose sft or trace)")
    parts = [model]
    if arm == "trace":
        parts.append("trace")
    if seed:
        parts.append(f"seed{seed}")
    return "-".join(parts)


def adapter_dir(task: str, model: str, arm: str, seed: int = 0) -> Path:
    return adapters_dir(task) / adapter_name(task, model, arm, seed)


def eval_label(task: str, model: str, condition: str, seed: int = 0) -> str:
    cfg = task_config(task)
    if seed:
        if task == "tool-calling":
            return f"{model}-seed{seed}"
        if task == "financial-qa":
            return f"{model}+sft-trace-seed{seed}"
        return f"{model}+sft-seed{seed}"
    return model + cfg["eval_suffix"][condition]


@dataclass(frozen=True)
class TeacherConfig:
    base_url: str
    model: str
    api_key: str
    concurrency: int = 4


def load_env(path: str | Path = ROOT / ".env") -> list[str]:
    """Load KEY=value lines without overriding variables already in the environment."""
    path = Path(path)
    if not path.exists():
        return []
    ignored: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        existing = os.environ.get(key)
        if existing is None:
            os.environ[key] = value
        elif existing != value:
            ignored.append(key)
    return ignored


def teacher_config(model: str | None = None) -> TeacherConfig:
    load_env()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is empty: fill .env (see .env.example)")
    return TeacherConfig(
        base_url=os.environ.get("LLM_BASE_URL", "https://opencode.ai/inference/openai/v1"),
        model=model or TEACHER,
        api_key=api_key,
        concurrency=int(os.environ.get("LLM_CONCURRENCY", "4")),
    )
