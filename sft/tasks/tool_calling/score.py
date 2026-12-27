"""BFCL: loading cases, prompting and official scoring.

The benchmark data ships with the `bfcl-eval` package. This module reads its cases, builds the
prompt from `prompts/tool-calling/student.txt`, parses predictions and scores them with the
benchmark's AST checker (`official`). It does not run the full official inference harness.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

from sft.config import hf_id, results_dir, task_config

def _package_data() -> Path:
    spec = importlib.util.find_spec("bfcl_eval")
    if spec is None or spec.origin is None:
        raise SystemExit("bfcl-eval is not installed: pip install bfcl-eval")
    return Path(spec.origin).parent / "data"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load(category: str) -> list[dict]:
    """Questions with their reference calls, one record per case."""
    data = _package_data()
    questions = _read_jsonl(data / f"BFCL_v4_{category}.json")
    answers = data / "possible_answer" / f"BFCL_v4_{category}.json"
    references: dict[str, list[dict]] = {}
    if answers.exists():
        for item in _read_jsonl(answers):
            truth = item["ground_truth"]
            references[item["id"]] = truth if isinstance(truth, list) else [truth]
    out = []
    for row in questions:
        from_parts = row["question"][0]
        text = " ".join(part.get("content", "") for part in from_parts if part.get("role") == "user")
        out.append({
            "id": row["id"],
            "functions": row["function"],
            "request": text.strip(),
            "reference": references.get(row["id"], []),
        })
    return out


def build_prompt(case: dict, system: str) -> list[dict[str, str]]:
    """The system prompt is passed in, so a variant is a string, not a branch here."""
    user = ("Available functions:\n"
            + json.dumps(case["functions"], ensure_ascii=False)
            + f"\n\nUser request: {case['request']}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse(text: str) -> dict | list | None:
    # A trace-trained model emits <think >...</think > before the call. The greedy brace match
    # would start at the first brace inside the trace, so the trace is stripped first.
    from sft.output import extract_output

    match = re.search(r"\{.*\}|\[.*\]", extract_output(text or ""), re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ---- official checker and evaluation ---------------------------------------

CHECKER_MODEL = "Qwen/Qwen3-0.6B-FC"


def calls_of(prediction) -> list[dict]:
    """BFCL's own representation: a list of {function_name: arguments}."""
    def one(item):
        if not isinstance(item, dict) or not item.get("name"):
            return None
        arguments = item.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            return None
        return {item["name"]: arguments or {}}

    if isinstance(prediction, list):
        return [call for call in (one(item) for item in prediction) if call]
    if not isinstance(prediction, dict):
        return []
    if isinstance(prediction.get("calls"), list):
        return [call for call in (one(item) for item in prediction["calls"]) if call]
    call = one(prediction)
    return [call] if call else []


def official(category: str, case: dict, prediction) -> bool:
    """Verdict of the installed benchmark checker; irrelevance treats any non-call as abstention."""
    if category == "irrelevance":
        return not calls_of(prediction)
    calls = calls_of(prediction)
    if not calls:
        return False
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    verdict = ast_checker(case["functions"], calls, case["reference"], Language.PYTHON,
                          category, CHECKER_MODEL)
    return bool(verdict.get("valid"))


def evaluate(model: str, label: str, adapter: str | None = None,
             model_path: str | None = None, categories: tuple[str, ...] | None = None,
             limit: int = 0, reuse: bool = True) -> dict[str, Path]:
    """Run or reuse predictions per BFCL category and store one result file per category."""
    from mlx_lm import batch_generate, load as load_model
    import mlx.core as mx
    from sft.config import prompt

    cfg = task_config("tool-calling")
    categories = categories or tuple(cfg["evaluation"]["categories"])
    eval_batch = cfg["evaluation"]["batch_size"]
    max_tokens = cfg["evaluation"]["max_tokens"]
    evals = results_dir("tool-calling", "evals")
    system = prompt("tool-calling", "student")
    net, tokenizer = load_model(model_path or hf_id(model), adapter_path=adapter)
    paths_out = {}
    for category in categories:
        all_cases = load(category)
        cases = all_cases[:limit] if limit else all_cases
        by_id = {case["id"]: case for case in cases}
        path = evals / f"{label}_{category}.jsonl"
        rows = []
        if reuse and path.exists():
            loaded = _read_jsonl(path)
            if [row.get("id") for row in loaded] == [case["id"] for case in cases]:
                rows = loaded
                for row in rows:
                    row["ok"] = official(category, by_id[row["id"]], row["prediction"])
        if not rows:
            for start in range(0, len(cases), eval_batch):
                chunk = cases[start:start + eval_batch]
                prompts = [tokenizer.apply_chat_template(build_prompt(case, system),
                                                         tokenize=True, add_generation_prompt=True,
                                                         return_dict=False)
                           for case in chunk]
                texts = batch_generate(net, tokenizer, prompts, max_tokens=max_tokens).texts
                for case, text in zip(chunk, texts):
                    prediction = parse(text)
                    rows.append({"id": case["id"], "ok": official(category, case, prediction),
                                 "prediction": prediction, "raw": text[:300]})
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        hits = sum(bool(r["ok"]) for r in rows)
        print(f"{label} {category}: {hits}/{len(rows)} = {hits / len(rows):.1%}")
        paths_out[category] = path
    mx.clear_cache()
    return paths_out


# ---- teacher evaluation ----------------------------------------------------

def evaluate_teacher(force: bool = False, categories: tuple[str, ...] | None = None,
                     max_token: int | None = None) -> dict[str, Path]:
    """Run the teacher prompt over BFCL and store results/tool-calling/teacher/strict_{cat}.jsonl."""
    from dataclasses import replace
    from sft.config import prompt, teacher_config
    from sft.llm import Teacher

    cfg = task_config("tool-calling").get("teacher_evaluation", {})
    categories = categories or tuple(cfg.get("categories", ("simple_python", "multiple", "irrelevance")))
    max_tokens = max_token or cfg.get("max_tokens", 400)
    out_dir = results_dir("tool-calling", "teacher")
    system = prompt("tool-calling", "student")
    teacher = Teacher(config=replace(teacher_config(), concurrency=16), timeout=120)
    outputs = {}
    for category in categories:
        path = out_dir / f"strict_{category}.jsonl"
        if path.exists() and not force:
            print(f"teacher {category}: cached ({path})")
            outputs[category] = path
            continue
        cases = load(category)
        completions = teacher.complete_many([build_prompt(case, system) for case in cases],
                                            max_tokens=max_tokens)
        if all(c.error for c in completions):
            raise SystemExit(f"teacher {category}: all calls failed: {completions[0].error}")
        rows = []
        for case, completion in zip(cases, completions):
            prediction = None if completion.error else parse(completion.text)
            rows.append({"id": case["id"], "ok": official(category, case, prediction),
                         "prediction": prediction, "error": completion.error})
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        hits = sum(bool(r["ok"]) for r in rows)
        print(f"teacher {category}: {hits}/{len(rows)} = {hits / len(rows):.1%} -> {path}")
        outputs[category] = path
    return outputs
